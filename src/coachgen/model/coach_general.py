"""
model.coach_general — the coach-general substitution model, training, inference and plots.

A single GENERAL model trained across ALL teams/coaches/seasons, with a learned per-coach
embedding injected at the GRU seed (the same place static_context is used). One backbone
learns league-wide coaching dynamics; the embedding personalises per coach. A coach who
changes team keeps the same embedding index, so the model follows the coach, not the team.

SINGLE-TASK: predicts substitution urgency only. Timeout *counts* remain among the GRU
inputs (they inform subs), but timeouts are no longer predicted — see CHANGELOG/CLAUDE.md.

Composes the reusable primitives in ``coachgen.core`` (MultiHorizonLoss, the metric helpers)
over ``coachgen.data.CoachGeneralDataset``. Training uses Focal CE + per-horizon class
weights; early stopping tracks the validation focal loss.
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
)
from ..core import MultiHorizonLoss, compute_horizon_metrics_multi
from ..data.dataset import CoachGeneralDataset, load_coach_index


def _cg_tag(period_idx, target_team_id=None, run_name=""):
    """Filename tag for saved weights/history. run_name lets parallel runs coexist
    (e.g. run_name='subonly_v1' -> coach_general_subonly_v1_period_0.pt)."""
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
    Multi-horizon GRU whose initial hidden state is seeded from the inter-period static
    context AND a learned coach embedding:

        seed_in = concat(static_context[B,4], coach_emb(coach_idx)[B,E])
        h_0     = Linear(4+E, hidden)(seed_in)  -> repeated over layers

    One substitution head per horizon. forward returns (sub_logits, h_n).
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
        self.subs_heads = nn.ModuleList([nn.Linear(hidden_size, 2) for _ in self.horizons])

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

        sub_logits = [head(out) for head in self.subs_heads]
        return sub_logits, h_n


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_coach_general(data_folder, period_idx, horizons=None, horizon_weights=None,
                        target_team_id=None, emb_dim=8, epochs=150, batch_size=64,
                        lr=0.001, hidden_size=64, patience=25,
                        num_layers=1, dropout=0.0,
                        gamma_sub=2.0, sub_class0_weight=None,
                        label_smoothing=0.05, train_split=0.8, output_dir=str(OUTPUTS_DIR),
                        run_name="", dataset=None, epoch_callback=None, save_model=True):
    """
    Train the coach-general substitution model on the pooled multi-season data.
    target_team_id=None -> ALL teams/coaches (the general model). Early stopping on the
    validation focal loss.

    gamma_sub          : focal gamma for the substitution heads
    sub_class0_weight  : if not None, overrides the auto class-0 (no-event) weight from
                         compute_class_weights() — lower it to add positive-class pressure.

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

    sub_w_list = dataset.compute_class_weights()
    if sub_class0_weight is not None:
        for w in sub_w_list:
            w[0] = sub_class0_weight

    criterion = MultiHorizonLoss(
        horizons=horizons, horizon_weights=horizon_weights, label_smoothing=label_smoothing,
        weights_list=[w.to(device) for w in sub_w_list], gamma=gamma_sub,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                     factor=0.5, patience=10, min_lr=1e-5)

    history = {k: [] for k in ["train_real", "val_real",
                               "sub_f1", "sub_rec", "sub_acc", "sub_prec", "lr"]}
    best_real, best_state, pc = float('inf'), None, 0

    for epoch in range(epochs):
        model.train()
        tr = 0.0; nb = 0
        for batch in train_loader:
            x, sc, cidx, sub_t, mask, lengths, _ = batch
            x = x.to(device).float(); sc = sc.to(device).float()
            cidx = cidx.to(device); sub_t = sub_t.to(device); mask = mask.to(device)
            sub_ll, _ = model(x, lengths, sc, cidx)
            blen = sub_ll[0].size(1)
            loss, terms = criterion(sub_ll, sub_t[:, :blen], mask[:, :blen])
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            tr += terms["loss_sub"]; nb += 1

        # ── validation (real metric = loss_sub) ───────────────────────────────
        model.eval()
        vr = 0.0; vb = 0
        msum = {k: 0.0 for k in ["sub_f1", "sub_rec", "sub_acc", "sub_prec"]}
        with torch.inference_mode():
            for batch in val_loader:
                x, sc, cidx, sub_t, mask, lengths, _ = batch
                x = x.to(device).float(); sc = sc.to(device).float()
                cidx = cidx.to(device); sub_t = sub_t.to(device); mask = mask.to(device)
                sub_ll, _ = model(x, lengths, sc, cidx)
                blen = sub_ll[0].size(1)
                _, terms = criterion(sub_ll, sub_t[:, :blen], mask[:, :blen])
                vr += terms["loss_sub"]
                m = compute_horizon_metrics_multi(sub_ll, sub_t[:, :blen], mask[:, :blen],
                                                  primary_idx=primary_idx)
                for k in msum:
                    msum[k] += m.get(k, 0.0)
                vb += 1

        tr /= max(nb, 1); vr /= max(vb, 1)
        for k in msum:
            msum[k] /= max(vb, 1)
        scheduler.step(vr)
        history["train_real"].append(tr); history["val_real"].append(vr)
        history["lr"].append(optimizer.param_groups[0]['lr'])
        for k in ["sub_f1", "sub_rec", "sub_acc", "sub_prec"]:
            history[k].append(msum[k])

        if epoch_callback is not None:
            epoch_callback(epoch, msum['sub_f1'])  # may raise TrialPruned

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:>3}/{epochs}] train={tr:.4f} val={vr:.4f} "
                  f"| Sub F1={msum['sub_f1']:.3f} Rec={msum['sub_rec']:.3f} "
                  f"Prec={msum['sub_prec']:.3f}")

        if vr < best_real - 1e-5:
            best_real = vr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            pc = 0
        else:
            pc += 1
            if patience > 0 and pc >= patience:
                print(f"[EarlyStop] epoch {epoch+1} | best val={best_real:.4f}")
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


def train_coach_general_all_periods(data_folder, periods=(0, 1, 2, 3), horizons=None,
                                    horizon_weights=None, target_team_id=None, emb_dim=8,
                                    epochs=150, batch_size=64, lr=0.001, hidden_size=64,
                                    patience=25, num_layers=1, dropout=0.0,
                                    gamma_sub=2.0, sub_class0_weight=None,
                                    label_smoothing=0.05, train_split=0.8,
                                    output_dir=str(OUTPUTS_DIR), run_name=""):
    """
    Train one coach-general substitution model per period over the pooled multi-season data
    and write a per-period history dashboard. Periods are trained independently (each period's
    model is seeded only by static_context + coach embedding).

    Returns dict: period_idx -> {model, dataset, val, history, idx_to_name, device}.
    """
    if horizons is None:
        horizons = DEFAULT_HORIZONS
    results = {}
    for p in periods:
        print("\n" + "=" * 80)
        print(f"  COACH-GENERAL (subs) — period Q{p + 1} | horizons={horizons} | "
              f"{'ALL teams' if target_team_id is None else f'team {target_team_id}'}")
        print("=" * 80)
        model, dataset, val_subset, device, history, idx_to_name = train_coach_general(
            data_folder=data_folder, period_idx=p, horizons=horizons,
            horizon_weights=horizon_weights, target_team_id=target_team_id,
            emb_dim=emb_dim, epochs=epochs, batch_size=batch_size, lr=lr,
            hidden_size=hidden_size, patience=patience, num_layers=num_layers, dropout=dropout,
            gamma_sub=gamma_sub, sub_class0_weight=sub_class0_weight,
            label_smoothing=label_smoothing, train_split=train_split, output_dir=output_dir,
            run_name=run_name,
        )
        plot_coach_general_history(history, p, output_dir=os.path.join(output_dir, "diagnostics"))
        results[p] = {"model": model, "dataset": dataset, "val": val_subset,
                      "history": history, "idx_to_name": idx_to_name, "device": device}
    return results


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING DASHBOARDS
# ─────────────────────────────────────────────────────────────────────────────

def plot_coach_general_history(history, period_idx, output_dir=str(OUTPUTS_DIR / "diagnostics")):
    """Two-panel training dashboard: (left) focal loss train vs val + LR, (right) Sub F1/recall."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = os.path.join(output_dir, "coach_general")
    os.makedirs(out, exist_ok=True)
    epochs = range(1, len(history["train_real"]) + 1)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5))
    axL.plot(epochs, history["train_real"], "#111", lw=2.0, label="Train focal loss")
    axL.plot(epochs, history["val_real"],   "#7570b3", lw=2.0, ls="--", label="Val focal loss")
    axL.set_xlabel("Epoch"); axL.set_ylabel("Focal CE loss")
    axL.set_title(f"Coach-general sub loss — Q{period_idx + 1}")
    axL.legend(loc="upper right"); axL.grid(alpha=0.3)
    if history.get("lr"):
        axLr = axL.twinx()
        axLr.semilogy(epochs, history["lr"], "#0055cc", lw=1.0, alpha=0.5)
        axLr.set_ylabel("LR", color="#0055cc")

    axR.plot(epochs, history["sub_f1"],  "#7570b3", lw=2.5, label="Sub F1")
    axR.plot(epochs, history["sub_rec"], "#7570b3", lw=1.4, ls="--", label="Sub Recall")
    axR.plot(epochs, history["sub_prec"], "#54278f", lw=1.4, ls=":", label="Sub Precision")
    axR.set_xlabel("Epoch"); axR.set_ylabel("Score"); axR.set_ylim(-0.02, 1.02)
    axR.set_title(f"Coach-general primary-head sub metrics — Q{period_idx + 1}")
    axR.legend(loc="upper right"); axR.grid(alpha=0.3)

    fig.tight_layout()
    save_path = os.path.join(out, f"history_Q{period_idx + 1}.png")
    fig.savefig(save_path, dpi=110); plt.close(fig)
    print(f"[CoachGeneral] history plot -> {save_path}")
    return save_path


def plot_coach_general_control_scores(history, period_idx,
                                      output_dir=str(OUTPUTS_DIR / "diagnostics")):
    """Standalone validation accuracy & precision curves (primary sub head)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history.get("sub_acc"):
        print("[CoachGeneral] no acc in history (retrain to record) — skipped")
        return None
    out = os.path.join(output_dir, "coach_general")
    os.makedirs(out, exist_ok=True)
    epochs = range(1, len(history["sub_acc"]) + 1)

    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.plot(epochs, history["sub_acc"],  color='#7570b3', lw=2.3, ls='-',  label='Sub accuracy')
    ax.plot(epochs, history["sub_prec"], color='#54278f', lw=2.0, ls='--', label='Sub precision')
    ax.set_xlabel("Epoch", fontsize=12); ax.set_ylabel("accuracy / precision", fontsize=12)
    ax.set_ylim(0, 1.05); ax.grid(True, ls=':', alpha=0.5); ax.legend(fontsize=10, ncol=2)
    ax.set_title(f"Coach-General Q{period_idx + 1} — Sub Accuracy & Precision "
                 f"(primary head H=60s, validation)", fontsize=13, fontweight='bold')
    path = os.path.join(out, f"control_acc_prec_Q{period_idx + 1}.png")
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f"[CoachGeneral] control acc/prec -> {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# LOAD-ONLY INFERENCE + FULL-GAME VALIDATION PLOTS  (no retraining)
# ─────────────────────────────────────────────────────────────────────────────

def load_trained_coach_general(data_folder, period_idx, horizons=None, emb_dim=8,
                               hidden_size=64, num_layers=1, dropout=0.0,
                               target_team_id=None, train_split=0.8,
                               output_dir=str(OUTPUTS_DIR), device=None, run_name=""):
    """
    Rebuild ONE period's coach-general model from its saved weights (no training) plus the
    matching dataset and held-out val split. Returns (model, dataset, val_indices, device).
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
    Full 48-minute SUBSTITUTION urgency plots from the saved per-period weights (no retraining).
    For each held-out val game it stitches the four quarters on one timeline, drawing the
    primary-head urgency, the short↔long horizon band, predicted-alarm shading, and true subs.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if horizons is None:
        horizons = DEFAULT_HORIZONS
    primary_idx = len(horizons) // 2
    primary_h   = horizons[primary_idx]
    show_band   = len(horizons) >= 3
    color, mc   = '#7570b3', '#0044cc'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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
    print(f"\n[CoachGeneral/FullGame] {n_games} sub plots | primary H={primary_h*5}s")

    agg = {"sub_TP": 0, "sub_FP": 0, "sub_FN": 0}

    for vi in range(n_games):
        orig_idx = q_vidx[vi]
        q_key    = q_ds.game_keys[orig_idx]
        base_name, team_slot = q_key.rsplit("_team_", 1)
        target_key = f"{base_name}_team_{team_slot}"

        fig, ax = plt.subplots(1, 1, figsize=(22, 5.5))
        fig.suptitle(
            f"Coach-General Substitution Urgency — {base_name}  (team {team_slot})\n"
            f"Multi-horizon (H={[h*5 for h in horizons]}s) | primary={primary_h*5}s | "
            f"coach embedding seed",
            fontsize=12, fontweight='bold'
        )

        for period_idx in periods:
            ds, model = datasets[period_idx], models[period_idx]
            game_idx = next((i for i, k in enumerate(ds.game_keys) if k == target_key), None)
            if game_idx is None:
                continue

            x, sc, cidx, sub_tgt, y_mask, length, _ = ds[game_idx]
            with torch.no_grad():
                sub_ll, _ = model(
                    x.unsqueeze(0).to(device).float(),
                    torch.tensor([length]),
                    sc.unsqueeze(0).to(device).float(),
                    cidx.unsqueeze(0).to(device),
                )
            L = length.item()
            probs = F.softmax(sub_ll[primary_idx], dim=-1).squeeze(0).cpu().numpy()[:L, 1]
            pred  = (sub_ll[primary_idx].argmax(-1).squeeze(0).cpu().numpy()[:L] == 1)
            true  = (sub_tgt.numpy()[:L, primary_idx] == 1)

            agg["sub_TP"] += int((pred &  true).sum())
            agg["sub_FP"] += int((pred & ~true).sum())
            agg["sub_FN"] += int((~pred & true).sum())

            raw_sub = (ds.data[game_idx, :, 3].float() * SUBS_MAX).round().long().numpy()
            sub_evts = np.where(np.diff(raw_sub[:L+1], prepend=raw_sub[0])[:L] > 0)[0]

            t_offset = period_idx * PERIOD_DUR
            ts = np.arange(L) * 5 + t_offset

            if show_band:
                lo = F.softmax(sub_ll[0],  dim=-1).squeeze(0).cpu().numpy()[:L, 1]
                hi = F.softmax(sub_ll[-1], dim=-1).squeeze(0).cpu().numpy()[:L, 1]
                ax.fill_between(ts, np.minimum(lo, hi), np.maximum(lo, hi), alpha=0.12, color=color)
            ax.fill_between(ts, probs, alpha=0.13, color=color)
            ax.plot(ts, probs, color=color, lw=1.6)
            for b in sub_evts:
                if b < L:
                    ax.axvline(x=b*5+t_offset, color=mc, lw=1.8, ls='--', alpha=0.8)
            in_alarm, a_start = False, 0
            for ti in range(L):
                if pred[ti] and not in_alarm:
                    a_start, in_alarm = ti*5+t_offset, True
                elif not pred[ti] and in_alarm:
                    ax.axvspan(a_start, ti*5+t_offset, alpha=0.09, color=color); in_alarm = False
            if in_alarm:
                ax.axvspan(a_start, (L-1)*5+t_offset, alpha=0.09, color=color)

            sc_np = sc.numpy()
            cum_to, cum_sub = round(sc_np[0]*CTX_TO_MAX), round(sc_np[1]*CTX_SUBS_MAX)
            ax.text(t_offset+10, 1.06, f"Q{period_idx+1}  cumTO={cum_to}  cumSub={cum_sub}",
                    fontsize=8, color='#333', ha='left', va='top',
                    transform=ax.get_xaxis_transform(),
                    bbox=dict(fc='white', ec='#ccc', alpha=0.85, pad=2, boxstyle='round,pad=0.2'))

        last_p = max(periods)
        for q in range(1, last_p + 1):
            ax.axvline(x=q*PERIOD_DUR, color='black', lw=1.2, ls='-', alpha=0.35)
        ax.axhline(0.5, color='#777', lw=1.0, ls=':', alpha=0.7)
        ax.set_ylim(-0.05, 1.15); ax.set_xlim(0, (last_p + 1) * PERIOD_DUR)
        ax.grid(True, ls=':', alpha=0.35)

        ticks = list(range(0, (last_p + 1) * PERIOD_DUR + 1, 120))
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t//60}'" for t in ticks], fontsize=8)
        ax.set_ylabel(f"P(sub in {primary_h*5}s)", fontsize=11)
        ax.set_xlabel("Game Time", fontsize=11)
        ax.plot([], [], color=color, lw=2, label=f'Urgency P(Sub H={primary_h*5}s)')
        ax.plot([], [], color=mc, lw=1.5, ls='--', label='True sub')
        if show_band:
            ax.fill_between([], [], alpha=0.12, color=color,
                            label=f'Short↔long band [{horizons[0]*5}–{horizons[-1]*5}s]')
        ax.legend(fontsize=9, framealpha=0.85)

        fig.tight_layout()
        clean = "".join(c if c.isalnum() or c in '._ -' else '_' for c in base_name)
        save_path = os.path.join(out, f"{clean}_team{team_slot}_fullgame.png")
        fig.savefig(save_path, bbox_inches='tight', dpi=130); plt.close(fig)
        print(f"  [ok] {os.path.basename(save_path)}")

    eps = 1e-8
    TP, FP, FN = agg["sub_TP"], agg["sub_FP"], agg["sub_FN"]
    prec = TP / (TP + FP + eps); rec = TP / (TP + FN + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    print(f"\n[CoachGeneral/FullGame] Subs aggregate (primary head, plotted val games): "
          f"TP={TP} FP={FP} FN={FN} Prec={prec:.3f} Rec={rec:.3f} F1={f1:.3f}")
    print(f"[CoachGeneral/FullGame] saved -> '{out}'")
    return agg


def plot_coach_general_period_predictions(data_folder, periods=(0, 1, 2, 3), horizons=None,
                                          emb_dim=8, hidden_size=64, target_team_id=None,
                                          train_split=0.8, output_dir=str(OUTPUTS_DIR),
                                          max_games=4, run_name=""):
    """
    Per-period (single-quarter) SUBSTITUTION urgency plots from saved weights (inference only).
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
    color, mc   = '#7570b3', '#0044cc'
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
        print(f"\n[CoachGeneral/Period] Q{period_idx+1}: {n_games} sub plots | "
              f"primary H={primary_h*5}s")

        for vi in range(n_games):
            orig_idx = vidx[vi]
            q_key    = ds.game_keys[orig_idx]
            base_name, team_slot = q_key.rsplit("_team_", 1)

            x, sc, cidx, sub_tgt, y_mask, length, _ = ds[orig_idx]
            with torch.no_grad():
                sub_ll, _ = model(
                    x.unsqueeze(0).to(device).float(),
                    torch.tensor([length]),
                    sc.unsqueeze(0).to(device).float(),
                    cidx.unsqueeze(0).to(device),
                )
            L = length.item()
            ts = np.arange(L) * 5

            raw_sub = (ds.data[orig_idx, :, 3].float() * SUBS_MAX).round().long().numpy()
            sub_evts = np.where(np.diff(raw_sub[:L+1], prepend=raw_sub[0])[:L] > 0)[0]

            fig, ax = plt.subplots(1, 1, figsize=(15, 4.5))
            fig.suptitle(
                f"Coach-General Subs — {base_name}  (team {team_slot})  |  Q{period_idx+1}\n"
                f"primary H={primary_h*5}s | coach embedding seed",
                fontsize=11, fontweight='bold'
            )

            probs = F.softmax(sub_ll[primary_idx], dim=-1).squeeze(0).cpu().numpy()[:L, 1]
            pred  = (sub_ll[primary_idx].argmax(-1).squeeze(0).cpu().numpy()[:L] == 1)
            if show_band:
                lo = F.softmax(sub_ll[0],  dim=-1).squeeze(0).cpu().numpy()[:L, 1]
                hi = F.softmax(sub_ll[-1], dim=-1).squeeze(0).cpu().numpy()[:L, 1]
                ax.fill_between(ts, np.minimum(lo, hi), np.maximum(lo, hi), alpha=0.13, color=color,
                                label=f'short↔long band [{horizons[0]*5}–{horizons[-1]*5}s]')
            ax.fill_between(ts, probs, alpha=0.14, color=color)
            ax.plot(ts, probs, color=color, lw=1.7, label=f'P(sub in {primary_h*5}s)')
            for b in sub_evts:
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
            ax.plot([], [], color=mc, lw=1.5, ls='--', label='true sub')
            ax.set_ylim(-0.05, 1.12); ax.set_xlim(0, 720); ax.grid(True, ls=':', alpha=0.35)
            ax.legend(fontsize=8, framealpha=0.85, loc='upper left')
            ax.set_ylabel(f"P(sub in {primary_h*5}s)", fontsize=10)
            ax.set_xlabel("Time in period (s)", fontsize=10)
            fig.tight_layout()

            clean = "".join(c if c.isalnum() or c in '._ -' else '_' for c in base_name)
            save_path = os.path.join(out, f"{clean}_team{team_slot}_pred.png")
            fig.savefig(save_path, bbox_inches='tight', dpi=130); plt.close(fig)
            print(f"  [ok] {os.path.basename(save_path)}")
        saved.append(out)

    print(f"[CoachGeneral/Period] saved -> {saved}")
    return saved
