"""
model.coach_general — the coach-general model, training, inference and plots.

A single GENERAL model trained across ALL teams/coaches/seasons, with a learned
per-coach embedding injected at the GRU seed (the same place static_context is used).
One backbone learns league-wide coaching dynamics; the embedding personalises per coach.
A coach who changes team keeps the same embedding index, so the model follows the coach,
not the team — and pooling every coach's games attacks the data-scarcity wall.

Composes the reusable primitives in ``coachgen.core`` (MultiHorizonLoss, the metric
helpers) over ``coachgen.data.CoachGeneralDataset`` (the pooled multi-season tensor +
per-coach indices). Training uses fixed task weights, and early stopping tracks the REAL
validation focal loss (loss_to + loss_sub).
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Subset

from ..config import OUTPUTS_DIR
from ..constants import (
    CTX_SUBS_MAX,
    CTX_TO_MAX,
    DEFAULT_HORIZON_WEIGHTS,
    DEFAULT_HORIZONS,
    SUBS_MAX,
    TO_MAX,
)
from ..core import MultiHorizonLoss, compute_horizon_metrics_multi
from ..data.dataset import CoachGeneralDataset, load_coach_index


def _cg_tag(period_idx, target_team_id=None, run_name=""):
    """Filename tag for saved weights/history. run_name lets parallel runs coexist
    (e.g. run_name='3season' -> coach_general_3season_period_0.pt) without overwriting."""
    tag = f"period_{period_idx}"
    if target_team_id is not None:
        tag += f"_team_{target_team_id}"
    if run_name:
        tag = f"{run_name}_{tag}"
    return tag


# ─────────────────────────────────────────────────────────────────────────────
# MODEL  (GRU + coach embedding seed)
# ─────────────────────────────────────────────────────────────────────────────

class CoachGeneralGRU(nn.Module):
    """
    Multi-horizon GRU whose initial hidden state is seeded from the inter-period
    static context AND a learned coach embedding:

        seed_in = concat(static_context[B,2], coach_emb(coach_idx)[B,E])
        h_0     = Linear(2+E, hidden)(seed_in)  -> repeated over layers

    Mirrors CoachHorizonGRU's heads so Model2's MultiHorizonLoss and metric
    helpers apply unchanged. Does NOT use homoscedastic log_vars — fixed task weights instead.
    """

    def __init__(self, n_coaches, input_size=11, hidden_size=64, emb_dim=8, horizons=None,
                 num_layers=1, dropout=0.0):
        super().__init__()
        if horizons is None:
            horizons = DEFAULT_HORIZONS
        self.horizons    = list(horizons)
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.emb_dim     = emb_dim

        self.coach_emb = nn.Embedding(n_coaches, emb_dim)
        nn.init.normal_(self.coach_emb.weight, std=0.1)
        self.context_projection = nn.Linear(4 + emb_dim, hidden_size)

        self.rnn = nn.GRU(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, dropout=dropout, batch_first=True)
        self.timeout_heads = nn.ModuleList([nn.Linear(hidden_size, 2) for _ in self.horizons])
        self.subs_heads    = nn.ModuleList([nn.Linear(hidden_size, 2) for _ in self.horizons])

    @property
    def primary_idx(self):
        return len(self.horizons) // 2

    def forward(self, x, lengths, static_context, coach_idx, h_prev=None):
        ce = self.coach_emb(coach_idx)                       # [B, E]
        seed_in = torch.cat([static_context, ce], dim=1)     # [B, 4+E]
        h_ctx = self.context_projection(seed_in)
        h_ctx = h_ctx.unsqueeze(0).repeat(self.num_layers, 1, 1)
        h_0 = h_ctx if h_prev is None else 0.5 * h_ctx + 0.5 * h_prev.to(h_ctx.device)

        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, h_n = self.rnn(packed, h_0)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)

        to_logits  = [head(out) for head in self.timeout_heads]
        sub_logits = [head(out) for head in self.subs_heads]
        return to_logits, sub_logits, h_n


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_coach_general(data_folder, period_idx, horizons=None, horizon_weights=None,
                        target_team_id=None, emb_dim=8, epochs=150, batch_size=64,
                        lr=0.001, hidden_size=64, patience=25,
                        num_layers=1, dropout=0.0,
                        gamma_to=2.0, gamma_sub=2.0,
                        to_task_weight=1.0, sub_task_weight=1.0,
                        to_class0_weight=None, sub_class0_weight=None,
                        label_smoothing=0.05, train_split=0.8, output_dir=str(OUTPUTS_DIR),
                        run_name="", dataset=None, epoch_callback=None, save_model=True):
    """
    Train the coach-general multi-horizon model on the pooled multi-season data.
    target_team_id=None -> ALL teams/coaches (the general model). Early stopping on the
    REAL validation focal loss (loss_to + loss_sub).

    gamma_to / gamma_sub  : focal gamma per task (TO vs Sub heads built with separate gammas)
    to_task_weight / sub_task_weight : fixed scalars multiplied into the combined loss;
        replaces the homoscedastic log_vars scheme — aligns training with the early-stopping
        criterion and prevents the model suppressing TO gradient when TO struggles.
    to_class0_weight / sub_class0_weight : if not None, overrides the auto class-0 weight
        (weight for no-event majority class) from compute_class_weights() — set below the
        auto value to widen the class-1/class-0 ratio and add positive-class gradient pressure.

    Returns (model, dataset, val_subset, device, history, idx_to_name).
    """
    if horizons is None:
        horizons = DEFAULT_HORIZONS
    if horizon_weights is None:
        horizon_weights = DEFAULT_HORIZON_WEIGHTS[:len(horizons)]
    primary_idx = len(horizons) // 2

    name_to_idx, idx_to_name, n_coaches = load_coach_index(data_folder)
    if dataset is None:
        dataset = CoachGeneralDataset(data_folder, period_idx, horizons=horizons,
                                      target_team_id=target_team_id, train_split=train_split)

    n = len(dataset)
    train_size = int(train_split * n)
    train_loader = DataLoader(Subset(dataset, range(0, train_size)),
                              batch_size=batch_size, shuffle=True)
    val_subset = Subset(dataset, range(train_size, n))
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CoachGeneralGRU(n_coaches, input_size=11, hidden_size=hidden_size,
                            emb_dim=emb_dim, horizons=horizons,
                            num_layers=num_layers, dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[CoachGeneral] n_coaches={n_coaches} emb_dim={emb_dim} | params={n_params:,} | "
          f"train={train_size} val={n-train_size} | horizons={horizons}")

    to_w_list, sub_w_list = dataset.compute_class_weights()
    if to_class0_weight is not None:
        for w in to_w_list:
            w[0] = to_class0_weight
    if sub_class0_weight is not None:
        for w in sub_w_list:
            w[0] = sub_class0_weight

    criterion = MultiHorizonLoss(
        horizons=horizons, horizon_weights=horizon_weights, label_smoothing=label_smoothing,
        to_weights_list=[w.to(device) for w in to_w_list],
        sub_weights_list=[w.to(device) for w in sub_w_list],
        gamma_to=gamma_to, gamma_sub=gamma_sub,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                     factor=0.5, patience=10, min_lr=1e-5)

    history = {k: [] for k in ["train_real", "val_real", "val_total",
                               "to_f1", "sub_f1", "to_rec", "sub_rec",
                               "to_acc", "sub_acc", "to_prec", "sub_prec", "lr"]}
    best_real, best_state, pc = float('inf'), None, 0

    for epoch in range(epochs):
        model.train()
        tr = 0.0; nb = 0
        for batch in train_loader:
            x, sc, cidx, to_t, sub_t, mask, lengths, _ = batch
            x = x.to(device).float(); sc = sc.to(device).float()
            cidx = cidx.to(device); to_t = to_t.to(device); sub_t = sub_t.to(device)
            mask = mask.to(device)
            to_ll, sub_ll, _ = model(x, lengths, sc, cidx)
            blen = to_ll[0].size(1)
            loss, terms = criterion(to_ll, sub_ll, to_t[:, :blen], sub_t[:, :blen],
                                    mask[:, :blen],
                                    to_task_weight=to_task_weight,
                                    sub_task_weight=sub_task_weight)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            tr += terms["loss_to"] + terms["loss_sub"]; nb += 1

        # ── validation (real metric = loss_to + loss_sub) ────────────────────
        model.eval()
        vr = vt = 0.0; vb = 0
        msum = {k: 0.0 for k in ["to_f1", "sub_f1", "to_rec", "sub_rec",
                                 "to_acc", "sub_acc", "to_prec", "sub_prec"]}
        with torch.inference_mode():
            for batch in val_loader:
                x, sc, cidx, to_t, sub_t, mask, lengths, _ = batch
                x = x.to(device).float(); sc = sc.to(device).float()
                cidx = cidx.to(device); to_t = to_t.to(device); sub_t = sub_t.to(device)
                mask = mask.to(device)
                to_ll, sub_ll, _ = model(x, lengths, sc, cidx)
                blen = to_ll[0].size(1)
                total, terms = criterion(to_ll, sub_ll, to_t[:, :blen], sub_t[:, :blen],
                                         mask[:, :blen],
                                         to_task_weight=to_task_weight,
                                         sub_task_weight=sub_task_weight)
                vr += terms["loss_to"] + terms["loss_sub"]; vt += total.item()
                m = compute_horizon_metrics_multi(to_ll, sub_ll, to_t[:, :blen],
                                                  sub_t[:, :blen], mask[:, :blen],
                                                  primary_idx=primary_idx)
                for k in msum:
                    msum[k] += m.get(k, 0.0)
                vb += 1

        tr /= max(nb, 1); vr /= max(vb, 1); vt /= max(vb, 1)
        for k in msum:
            msum[k] /= max(vb, 1)
        scheduler.step(vr)
        history["train_real"].append(tr); history["val_real"].append(vr)
        history["val_total"].append(vt); history["lr"].append(optimizer.param_groups[0]['lr'])
        for k in ["to_f1", "sub_f1", "to_rec", "sub_rec",
                  "to_acc", "sub_acc", "to_prec", "sub_prec"]:
            history[k].append(msum[k])

        if epoch_callback is not None:
            epoch_callback(epoch, msum['to_f1'])  # may raise TrialPruned

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:>3}/{epochs}] train_real={tr:.4f} val_real={vr:.4f} "
                  f"| TO F1={msum['to_f1']:.3f} Rec={msum['to_rec']:.3f} "
                  f"| Sub F1={msum['sub_f1']:.3f} Rec={msum['sub_rec']:.3f}")

        if vr < best_real - 1e-5:
            best_real = vr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            pc = 0
        else:
            pc += 1
            if patience > 0 and pc >= patience:
                print(f"[EarlyStop] epoch {epoch+1} | best val_real={best_real:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    if save_model:
        models_dir = os.path.join(output_dir, "saved_models", "coach_general")
        os.makedirs(models_dir, exist_ok=True)
        tag = _cg_tag(period_idx, target_team_id, run_name)
        save_path = os.path.join(models_dir, f"coach_general_{tag}.pt")
        torch.save(model.state_dict(), save_path)
        with open(os.path.join(models_dir, f"history_{tag}.json"), "w") as f:
            json.dump(history, f, indent=2)
        print(f"[CoachGeneral] saved -> {save_path}")
    return model, dataset, val_subset, device, history, idx_to_name


# ─────────────────────────────────────────────────────────────────────────────
# DIAGNOSTICS + MULTI-PERIOD DRIVER
# ─────────────────────────────────────────────────────────────────────────────

def plot_coach_general_history(history, period_idx, output_dir=str(OUTPUTS_DIR / "diagnostics")):
    """
    Two-panel training dashboard for the coach-general model:
      (left)  real focal loss (loss_to+loss_sub) train vs val + LR,
      (right) primary-head F1 / recall for TO and Sub.
    History keys differ from Model2's, so this does NOT reuse check_training_state.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = os.path.join(output_dir, "coach_general")
    os.makedirs(out, exist_ok=True)
    epochs = range(1, len(history["train_real"]) + 1)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5))
    axL.plot(epochs, history["train_real"], "#111", lw=2.0, label="Train real (TO+Sub)")
    axL.plot(epochs, history["val_real"],   "#d95f02", lw=2.0, ls="--", label="Val real (TO+Sub)")
    axL.set_xlabel("Epoch"); axL.set_ylabel("Focal CE loss")
    axL.set_title(f"Coach-general loss — Q{period_idx + 1}")
    axL.legend(loc="upper right"); axL.grid(alpha=0.3)
    if history.get("lr"):
        axLr = axL.twinx()
        axLr.semilogy(epochs, history["lr"], "#0055cc", lw=1.0, alpha=0.5)
        axLr.set_ylabel("LR", color="#0055cc")

    axR.plot(epochs, history["to_f1"],  "#d95f02", lw=2.5, label="TO F1")
    axR.plot(epochs, history["sub_f1"], "#7570b3", lw=2.5, label="Sub F1")
    axR.plot(epochs, history["to_rec"],  "#d95f02", lw=1.4, ls="--", label="TO Recall")
    axR.plot(epochs, history["sub_rec"], "#7570b3", lw=1.4, ls="--", label="Sub Recall")
    axR.set_xlabel("Epoch"); axR.set_ylabel("Score"); axR.set_ylim(-0.02, 1.02)
    axR.set_title(f"Coach-general primary-head metrics — Q{period_idx + 1}")
    axR.legend(loc="upper right"); axR.grid(alpha=0.3)

    fig.tight_layout()
    save_path = os.path.join(out, f"history_Q{period_idx + 1}.png")
    fig.savefig(save_path, dpi=110); plt.close(fig)
    print(f"[CoachGeneral] history plot -> {save_path}")
    return save_path


def plot_coach_general_control_scores(history, period_idx, output_dir=str(OUTPUTS_DIR / "diagnostics")):
    """
    Wide standalone ACCURACY & PRECISION curves (primary head, validation) for the
    coach-general model — the complement to the history dashboard's loss + F1/recall.
    Needs a history recorded with the to_acc/sub_acc/to_prec/sub_prec keys (added in
    train_coach_general). Saved to <output_dir>/coach_general/control_acc_prec_Q{i}.png.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history.get("to_acc"):
        print("[CoachGeneral] no acc/precision in history (retrain to record them) — skipped")
        return None
    out = os.path.join(output_dir, "coach_general")
    os.makedirs(out, exist_ok=True)
    epochs = range(1, len(history["to_acc"]) + 1)

    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.plot(epochs, history["to_acc"],  color='#d95f02', lw=2.3, ls='-',  label='TO accuracy')
    ax.plot(epochs, history["sub_acc"], color='#7570b3', lw=2.3, ls='-',  label='Sub accuracy')
    ax.plot(epochs, history["to_prec"], color='#d95f02', lw=2.0, ls='--', label='TO precision')
    ax.plot(epochs, history["sub_prec"],color='#7570b3', lw=2.0, ls='--', label='Sub precision')
    ax.set_xlabel("Epoch", fontsize=12); ax.set_ylabel("accuracy / precision", fontsize=12)
    ax.set_ylim(0, 1.05); ax.grid(True, ls=':', alpha=0.5); ax.legend(fontsize=10, ncol=2)
    ax.set_title(f"Coach-General Q{period_idx + 1} — Accuracy & Precision "
                 f"(primary head H=60s, validation)", fontsize=13, fontweight='bold')
    path = os.path.join(out, f"control_acc_prec_Q{period_idx + 1}.png")
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f"[CoachGeneral] control acc/prec -> {path}")
    return path


def train_coach_general_all_periods(data_folder, periods=(0, 1, 2, 3), horizons=None,
                                    horizon_weights=None, target_team_id=None, emb_dim=8,
                                    epochs=150, batch_size=64, lr=0.001, hidden_size=64,
                                    patience=25, num_layers=1, dropout=0.0,
                                    gamma_to=2.0, gamma_sub=2.0,
                                    to_task_weight=1.0, sub_task_weight=1.0,
                                    to_class0_weight=None, sub_class0_weight=None,
                                    label_smoothing=0.05, train_split=0.8,
                                    output_dir=str(OUTPUTS_DIR), run_name=""):
    """
    Train one coach-general multi-horizon model per period over the POOLED multi-season
    data and write a per-period history dashboard. Periods are trained independently
    (no hidden-state chaining): each period's model is seeded only by static_context +
    coach embedding, which is what makes the model coach-general rather than team-specific.

    gamma_to / gamma_sub      : per-task focal gamma (TO vs Sub heads)
    to_task_weight / sub_task_weight : fixed task scalars in combined loss
    to_class0_weight / sub_class0_weight : override class-0 weight from compute_class_weights()

    Returns dict: period_idx -> {model, dataset, val, history, idx_to_name}.
    """
    if horizons is None:
        horizons = DEFAULT_HORIZONS
    results = {}
    for p in periods:
        print("\n" + "=" * 80)
        print(f"  COACH-GENERAL — period Q{p + 1} | horizons={horizons} | "
              f"{'ALL teams' if target_team_id is None else f'team {target_team_id}'}")
        print("=" * 80)
        model, dataset, val_subset, device, history, idx_to_name = train_coach_general(
            data_folder=data_folder, period_idx=p, horizons=horizons,
            horizon_weights=horizon_weights, target_team_id=target_team_id,
            emb_dim=emb_dim, epochs=epochs, batch_size=batch_size, lr=lr,
            hidden_size=hidden_size, patience=patience, num_layers=num_layers, dropout=dropout,
            gamma_to=gamma_to, gamma_sub=gamma_sub,
            to_task_weight=to_task_weight, sub_task_weight=sub_task_weight,
            to_class0_weight=to_class0_weight, sub_class0_weight=sub_class0_weight,
            label_smoothing=label_smoothing, train_split=train_split, output_dir=output_dir,
            run_name=run_name,
        )
        plot_coach_general_history(history, p, output_dir=os.path.join(output_dir, "diagnostics"))
        results[p] = {"model": model, "dataset": dataset, "val": val_subset,
                      "history": history, "idx_to_name": idx_to_name, "device": device}
    return results


# ─────────────────────────────────────────────────────────────────────────────
# LOAD-ONLY INFERENCE + FULL-GAME VALIDATION PLOTS  (no retraining)
# ─────────────────────────────────────────────────────────────────────────────

def load_trained_coach_general(data_folder, period_idx, horizons=None, emb_dim=8,
                               hidden_size=64, num_layers=1, dropout=0.0,
                               target_team_id=None, train_split=0.8,
                               output_dir=str(OUTPUTS_DIR), device=None, run_name=""):
    """
    Rebuild ONE period's coach-general model from its saved weights (no training) plus the
    matching dataset and held-out val split.

    The dataset is cheap to rebuild (just loads the pooled tensor + derives horizon targets),
    and the val split is reproduced exactly as in training: the last (1-train_split) fraction.
    Returns (model, dataset, val_indices, device).
    """
    if horizons is None:
        horizons = DEFAULT_HORIZONS
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    name_to_idx, idx_to_name, n_coaches = load_coach_index(data_folder)
    dataset = CoachGeneralDataset(data_folder, period_idx, horizons=horizons,
                                  target_team_id=target_team_id, train_split=train_split)

    model = CoachGeneralGRU(n_coaches, input_size=11, hidden_size=hidden_size,
                            emb_dim=emb_dim, horizons=horizons,
                            num_layers=num_layers, dropout=dropout).to(device)
    tag = _cg_tag(period_idx, target_team_id, run_name)
    weights_path = os.path.join(output_dir, "saved_models", "coach_general",
                                f"coach_general_{tag}.pt")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"No saved coach-general weights at {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    n = len(dataset)
    train_size = int(train_split * n)
    val_indices = list(range(train_size, n))
    print(f"  [Load] Q{period_idx+1}: {weights_path} | val games={len(val_indices)}")
    return model, dataset, val_indices, device


def plot_coach_general_full_game(data_folder, periods=(0, 1, 2, 3), horizons=None,
                                 emb_dim=8, hidden_size=64, target_team_id=None,
                                 train_split=0.8, output_dir=str(OUTPUTS_DIR), max_games=10,
                                 run_name=""):
    """
    Full 48-minute urgency plots for the coach-general model, built ONLY from the saved
    per-period weights (no retraining). For each held-out validation game it stitches the
    four quarters on one timeline, drawing the PRIMARY-head urgency, the short↔long horizon
    band (the multi-horizon spread), predicted-alarm shading, and true-event markers.

    Periods are run INDEPENDENTLY (h_prev=None) — exactly how they were trained: each
    quarter's model is seeded only by static_context + the coach embedding. Plotting on the
    val split keeps the visualization honest (no train leakage).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if horizons is None:
        horizons = DEFAULT_HORIZONS
    primary_idx = len(horizons) // 2
    primary_h   = horizons[primary_idx]
    show_band   = len(horizons) >= 3

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load all requested period models + datasets once.
    models, datasets, val_idx_map = {}, {}, {}
    for p in periods:
        m, ds, vidx, device = load_trained_coach_general(
            data_folder, p, horizons=horizons, emb_dim=emb_dim, hidden_size=hidden_size,
            target_team_id=target_team_id, train_split=train_split,
            output_dir=output_dir, device=device, run_name=run_name,
        )
        models[p], datasets[p], val_idx_map[p] = m, ds, vidx

    out = os.path.join(output_dir, "validation_plots", "coach_general", "full_game")
    os.makedirs(out, exist_ok=True)

    PERIOD_DUR = 720
    base_period = periods[0]
    q_ds   = datasets[base_period]
    q_vidx = val_idx_map[base_period]
    n_games = min(len(q_vidx), max_games)
    print(f"\n[CoachGeneral/FullGame] {n_games} plots | primary H={primary_h*5}s | "
          f"periods independent (no h_n carry)")

    agg = {"to_TP": 0, "to_FP": 0, "to_FN": 0, "sub_TP": 0, "sub_FP": 0, "sub_FN": 0}

    for vi in range(n_games):
        orig_idx = q_vidx[vi]
        q_key    = q_ds.game_keys[orig_idx]
        base_name, team_slot = q_key.rsplit("_team_", 1)
        target_key = f"{base_name}_team_{team_slot}"

        fig, (ax_to, ax_sub) = plt.subplots(2, 1, figsize=(22, 10), sharex=True)
        fig.suptitle(
            f"Coach-General Full Game — {base_name}  (team {team_slot})\n"
            f"Multi-horizon (H={[h*5 for h in horizons]}s) | primary={primary_h*5}s | "
            f"coach embedding seed",
            fontsize=12, fontweight='bold'
        )

        for period_idx in periods:
            ds, model = datasets[period_idx], models[period_idx]
            game_idx = next((i for i, k in enumerate(ds.game_keys) if k == target_key), None)
            if game_idx is None:
                continue

            x, sc, cidx, to_tgt, sub_tgt, y_mask, length, _ = ds[game_idx]
            with torch.no_grad():
                to_ll, sub_ll, _ = model(
                    x.unsqueeze(0).to(device).float(),
                    torch.tensor([length]),
                    sc.unsqueeze(0).to(device).float(),
                    cidx.unsqueeze(0).to(device),
                )
            L = length.item()
            to_probs  = F.softmax(to_ll[primary_idx],  dim=-1).squeeze(0).cpu().numpy()[:L, 1]
            sub_probs = F.softmax(sub_ll[primary_idx], dim=-1).squeeze(0).cpu().numpy()[:L, 1]
            to_pred   = (to_ll[primary_idx].argmax(-1).squeeze(0).cpu().numpy()[:L]  == 1)
            sub_pred  = (sub_ll[primary_idx].argmax(-1).squeeze(0).cpu().numpy()[:L] == 1)
            to_true   = (to_tgt.numpy()[:L, primary_idx]  == 1)
            sub_true  = (sub_tgt.numpy()[:L, primary_idx] == 1)

            agg["to_TP"]  += int((to_pred  &  to_true).sum())
            agg["to_FP"]  += int((to_pred  & ~to_true).sum())
            agg["to_FN"]  += int((~to_pred &  to_true).sum())
            agg["sub_TP"] += int((sub_pred &  sub_true).sum())
            agg["sub_FP"] += int((sub_pred & ~sub_true).sum())
            agg["sub_FN"] += int((~sub_pred & sub_true).sum())

            raw_to  = (ds.data[game_idx, :, 2].float() * TO_MAX).round().long().numpy()
            raw_sub = (ds.data[game_idx, :, 3].float() * SUBS_MAX).round().long().numpy()
            to_evts  = np.where(np.diff(raw_to[:L+1],  prepend=raw_to[0])[:L]  > 0)[0]
            sub_evts = np.where(np.diff(raw_sub[:L+1], prepend=raw_sub[0])[:L] > 0)[0]

            t_offset = period_idx * PERIOD_DUR
            ts = np.arange(L) * 5 + t_offset

            for ax, probs, ll, pred_arr, evts, color, mc in [
                (ax_to,  to_probs,  to_ll,  to_pred,  to_evts,  '#d95f02', '#cc0000'),
                (ax_sub, sub_probs, sub_ll, sub_pred, sub_evts, '#7570b3', '#0044cc'),
            ]:
                if show_band:
                    lo = F.softmax(ll[0],  dim=-1).squeeze(0).cpu().numpy()[:L, 1]
                    hi = F.softmax(ll[-1], dim=-1).squeeze(0).cpu().numpy()[:L, 1]
                    ax.fill_between(ts, np.minimum(lo, hi), np.maximum(lo, hi),
                                    alpha=0.12, color=color)
                ax.fill_between(ts, probs, alpha=0.13, color=color)
                ax.plot(ts, probs, color=color, lw=1.6)
                for b in evts:
                    if b < L:
                        ax.axvline(x=b*5+t_offset, color=mc, lw=1.8, ls='--', alpha=0.8)
                in_alarm, a_start = False, 0
                for ti in range(L):
                    if pred_arr[ti] and not in_alarm:
                        a_start, in_alarm = ti*5+t_offset, True
                    elif not pred_arr[ti] and in_alarm:
                        ax.axvspan(a_start, ti*5+t_offset, alpha=0.09, color=color)
                        in_alarm = False
                if in_alarm:
                    ax.axvspan(a_start, (L-1)*5+t_offset, alpha=0.09, color=color)

            sc_np = sc.numpy()
            cum_to, cum_sub = round(sc_np[0]*CTX_TO_MAX), round(sc_np[1]*CTX_SUBS_MAX)
            ax_to.text(t_offset+10, 1.06, f"Q{period_idx+1}  cumTO={cum_to}  cumSub={cum_sub}",
                       fontsize=8, color='#333', ha='left', va='top',
                       transform=ax_to.get_xaxis_transform(),
                       bbox=dict(fc='white', ec='#ccc', alpha=0.85, pad=2,
                                 boxstyle='round,pad=0.2'))

        last_p = max(periods)
        for p in range(1, last_p + 1):
            for ax in (ax_to, ax_sub):
                ax.axvline(x=p*PERIOD_DUR, color='black', lw=1.2, ls='-', alpha=0.35)
        for ax in (ax_to, ax_sub):
            ax.axhline(0.5, color='#777', lw=1.0, ls=':', alpha=0.7)
            ax.set_ylim(-0.05, 1.15); ax.set_xlim(0, (last_p + 1) * PERIOD_DUR)
            ax.grid(True, ls=':', alpha=0.35)

        ticks = list(range(0, (last_p + 1) * PERIOD_DUR + 1, 120))
        ax_sub.set_xticks(ticks)
        ax_sub.set_xticklabels([f"{t//60}'" for t in ticks], fontsize=8)
        ax_to.set_ylabel(f"P(timeout in {primary_h*5}s)", fontsize=11)
        ax_sub.set_ylabel(f"P(sub in {primary_h*5}s)", fontsize=11)
        ax_sub.set_xlabel("Game Time", fontsize=11)
        ax_to.set_title("Timeout Urgency", fontsize=10)
        ax_sub.set_title("Substitution Urgency", fontsize=10)
        ax_to.plot([], [], color='#d95f02', lw=2, label=f'Urgency P(TO H={primary_h*5}s)')
        ax_to.plot([], [], color='#cc0000', lw=1.5, ls='--', label='True timeout')
        if show_band:
            ax_to.fill_between([], [], alpha=0.12, color='#d95f02',
                               label=f'Short↔long band [{horizons[0]*5}–{horizons[-1]*5}s]')
        ax_to.legend(fontsize=9, framealpha=0.85)
        ax_sub.plot([], [], color='#7570b3', lw=2, label=f'Urgency P(Sub H={primary_h*5}s)')
        ax_sub.plot([], [], color='#0044cc', lw=1.5, ls='--', label='True sub')
        ax_sub.legend(fontsize=9, framealpha=0.85)

        fig.tight_layout()
        clean = "".join(c if c.isalnum() or c in '._ -' else '_' for c in base_name)
        save_path = os.path.join(out, f"{clean}_team{team_slot}_fullgame.png")
        fig.savefig(save_path, bbox_inches='tight', dpi=130); plt.close(fig)
        print(f"  [ok] {os.path.basename(save_path)}")

    eps = 1e-8
    print("\n[CoachGeneral/FullGame] aggregate (primary head, plotted val games):")
    for task in ("to", "sub"):
        TP, FP, FN = agg[f"{task}_TP"], agg[f"{task}_FP"], agg[f"{task}_FN"]
        prec = TP / (TP + FP + eps); rec = TP / (TP + FN + eps)
        f1 = 2 * prec * rec / (prec + rec + eps)
        print(f"  {'Timeout' if task=='to' else 'Subs   '} | TP={TP} FP={FP} FN={FN} "
              f"Prec={prec:.3f} Rec={rec:.3f} F1={f1:.3f}")
    print(f"[CoachGeneral/FullGame] saved -> '{out}'")
    return agg


def plot_coach_general_period_predictions(data_folder, periods=(0, 1, 2, 3), horizons=None,
                                          emb_dim=8, hidden_size=64, target_team_id=None,
                                          train_split=0.8, output_dir=str(OUTPUTS_DIR), max_games=4,
                                          run_name=""):
    """
    Per-period (single-quarter) TO / Sub urgency plots for the coach-general model, built
    ONLY from the saved per-period weights (inference, NO retraining).

    For each requested period and each held-out validation game it draws, on a 720 s
    timeline: the PRIMARY-head urgency curve, the short↔long horizon band, predicted-alarm
    shading (argmax==1), and true-event markers. One figure per (game, period) with two
    stacked panels (Timeout / Substitution).

    Output: outputs/validation_plots/coach_general/Q{p+1}/{game}_team{slot}_pred.png
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if horizons is None:
        horizons = DEFAULT_HORIZONS
    primary_idx = len(horizons) // 2
    primary_h   = horizons[primary_idx]
    show_band   = len(horizons) >= 3
    device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    saved = []
    for period_idx in periods:
        model, ds, vidx, device = load_trained_coach_general(
            data_folder, period_idx, horizons=horizons, emb_dim=emb_dim,
            hidden_size=hidden_size, target_team_id=target_team_id,
            train_split=train_split, output_dir=output_dir, device=device, run_name=run_name,
        )
        out = os.path.join(output_dir, "validation_plots", "coach_general", f"Q{period_idx + 1}")
        os.makedirs(out, exist_ok=True)
        n_games = min(len(vidx), max_games)
        print(f"\n[CoachGeneral/Period] Q{period_idx+1}: {n_games} plots | primary H={primary_h*5}s")

        for vi in range(n_games):
            orig_idx = vidx[vi]
            q_key    = ds.game_keys[orig_idx]
            base_name, team_slot = q_key.rsplit("_team_", 1)

            x, sc, cidx, to_tgt, sub_tgt, y_mask, length, _ = ds[orig_idx]
            with torch.no_grad():
                to_ll, sub_ll, _ = model(
                    x.unsqueeze(0).to(device).float(),
                    torch.tensor([length]),
                    sc.unsqueeze(0).to(device).float(),
                    cidx.unsqueeze(0).to(device),
                )
            L = length.item()
            ts = np.arange(L) * 5

            raw_to  = (ds.data[orig_idx, :, 2].float() * TO_MAX).round().long().numpy()
            raw_sub = (ds.data[orig_idx, :, 3].float() * SUBS_MAX).round().long().numpy()
            to_evts  = np.where(np.diff(raw_to[:L+1],  prepend=raw_to[0])[:L]  > 0)[0]
            sub_evts = np.where(np.diff(raw_sub[:L+1], prepend=raw_sub[0])[:L] > 0)[0]

            fig, (ax_to, ax_sub) = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
            fig.suptitle(
                f"Coach-General — {base_name}  (team {team_slot})  |  Q{period_idx+1}\n"
                f"primary H={primary_h*5}s | coach embedding seed",
                fontsize=11, fontweight='bold'
            )

            for ax, ll, evts, color, mc, lab in [
                (ax_to,  to_ll,  to_evts,  '#d95f02', '#cc0000', 'timeout'),
                (ax_sub, sub_ll, sub_evts, '#7570b3', '#0044cc', 'sub'),
            ]:
                probs = F.softmax(ll[primary_idx], dim=-1).squeeze(0).cpu().numpy()[:L, 1]
                pred  = (ll[primary_idx].argmax(-1).squeeze(0).cpu().numpy()[:L] == 1)
                if show_band:
                    lo = F.softmax(ll[0],  dim=-1).squeeze(0).cpu().numpy()[:L, 1]
                    hi = F.softmax(ll[-1], dim=-1).squeeze(0).cpu().numpy()[:L, 1]
                    ax.fill_between(ts, np.minimum(lo, hi), np.maximum(lo, hi),
                                    alpha=0.13, color=color,
                                    label=f'short↔long band [{horizons[0]*5}–{horizons[-1]*5}s]')
                ax.fill_between(ts, probs, alpha=0.14, color=color)
                ax.plot(ts, probs, color=color, lw=1.7, label=f'P({lab} in {primary_h*5}s)')
                for b in evts:
                    if b < L:
                        ax.axvline(x=b*5, color=mc, lw=1.7, ls='--', alpha=0.8)
                in_alarm, a_start = False, 0
                for ti in range(L):
                    if pred[ti] and not in_alarm:
                        a_start, in_alarm = ti*5, True
                    elif not pred[ti] and in_alarm:
                        ax.axvspan(a_start, ti*5, alpha=0.10, color=color); in_alarm = False
                if in_alarm:
                    ax.axvspan(a_start, (L-1)*5, alpha=0.10, color=color)
                ax.axhline(0.5, color='#777', lw=1.0, ls=':', alpha=0.7)
                ax.plot([], [], color=mc, lw=1.5, ls='--', label=f'true {lab}')
                ax.set_ylim(-0.05, 1.12); ax.set_xlim(0, 720)
                ax.grid(True, ls=':', alpha=0.35)
                ax.legend(fontsize=8, framealpha=0.85, loc='upper left')

            ax_to.set_ylabel(f"P(timeout in {primary_h*5}s)", fontsize=10)
            ax_sub.set_ylabel(f"P(sub in {primary_h*5}s)", fontsize=10)
            ax_to.set_title("Timeout Urgency", fontsize=9)
            ax_sub.set_title("Substitution Urgency", fontsize=9)
            ax_sub.set_xlabel("Time in period (s)", fontsize=10)
            fig.tight_layout()

            clean = "".join(c if c.isalnum() or c in '._ -' else '_' for c in base_name)
            save_path = os.path.join(out, f"{clean}_team{team_slot}_pred.png")
            fig.savefig(save_path, bbox_inches='tight', dpi=130); plt.close(fig)
            print(f"  [ok] {os.path.basename(save_path)}")
        saved.append(out)

    print(f"[CoachGeneral/Period] saved -> {saved}")
    return saved
