"""
model.cascade_infer — cascade INFERENCE on the coach-general substitution model.

Pure post-processing: NO retraining. Takes the three multi-horizon sub heads of an
already-trained period model and gates them coarse->fine (H=24 gate A -> H=12 gate B ->
H=3 final).

What it provides:
  • tune_coach_general_cascade_thresholds — per-period grid search for (θ_long, θ_med, θ_short)
    on a TUNE split (held-out from the reported TEST split — leakage fix).
  • evaluate_coach_general_cascade — TEST-split metrics: primary-head vs cascade alarm.
  • plot_coach_general_cascade_funnel — 48-min funnel plot (subs).
  • run_coach_general_cascade — driver: tune -> evaluate -> plot per period (load-only).

Gating convention (horizons=[3,12,24]):  idx0=short(15s)  idx1=medium(60s, PRIMARY)  idx2=long(120s)
    region_A = p_long  > θ_L    (coarse gate)
    region_B = region_A & (p_med  > θ_M)
    alarm    = region_B & (p_short > θ_S)
"""

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from ..config import OUTPUTS_DIR
from ..constants import CTX_SUBS_MAX, CTX_TO_MAX, DEFAULT_HORIZONS, SUBS_MAX
from ..core import split_val_tune_test
from .coach_general import load_trained_coach_general

# ─────────────────────────────────────────────────────────────────────────────
# GATE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _cascade_gates(p, thresholds):
    """Three-head static cascade. p = [p_short, p_med, p_long], each a 1-D array."""
    tL, tM, tS = thresholds
    region_A = p[2] > tL
    region_B = region_A & (p[1] > tM)
    return region_A, region_B, region_B & (p[0] > tS)


def _prf(pred_m, tgt_m, eps=1e-8):
    TP = int((pred_m & tgt_m).sum())
    FP = int((pred_m & ~tgt_m).sum())
    FN = int((~pred_m & tgt_m).sum())
    p = TP / (TP + FP + eps)
    r = TP / (TP + FN + eps)
    return p, r, 2 * p * r / (p + r + eps), TP, FP, FN


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION COLLECTION  (coach-general 7-tuple + coach_idx forward)
# ─────────────────────────────────────────────────────────────────────────────

def _collect_cg_preds(model, dataset, indices, device, horizons):
    """
    Run the model over `indices` and return flattened per-head sub probs + primary-head
    targets + valid mask.

    Returns:
        sub_p : list[3] of 1-D arrays — P(sub) per head, concatenated over games
        sub_tgt : 1-D bool array (primary-head ground truth)
        mask : 1-D bool array
    """
    primary_idx = len(horizons) // 2
    model.eval()
    sub_p = [[], [], []]
    sub_tgt, masks = [], []
    with torch.no_grad():
        for oi in indices:
            x, sc, cidx, sub_t, mask, length, _ = dataset[oi]
            L = int(length.item()) if hasattr(length, "item") else int(length)
            sub_ll, _ = model(
                x.unsqueeze(0).to(device).float(),
                torch.tensor([length]),
                sc.unsqueeze(0).to(device).float(),
                cidx.unsqueeze(0).to(device),
            )
            for h in range(3):
                sub_p[h].append(F.softmax(sub_ll[h], dim=-1).squeeze(0).cpu().numpy()[:L, 1])
            sub_tgt.append(sub_t.numpy()[:L, primary_idx])
            masks.append(mask.numpy()[:L].astype(bool))
    cat = [np.concatenate(c) for c in sub_p]
    return (cat,
            np.concatenate(sub_tgt).astype(bool),
            np.concatenate(masks))


# ─────────────────────────────────────────────────────────────────────────────
# THRESHOLD TUNING  (per period, on the TUNE split)
# ─────────────────────────────────────────────────────────────────────────────

def tune_coach_general_cascade_thresholds(
        model, dataset, val_tune, device, horizons=None,
        theta_long=(0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80),
        theta_med=(0.30, 0.40, 0.50, 0.60, 0.70),
        theta_short=(0.30, 0.40, 0.50, 0.60, 0.70, 0.80)):
    """
    Grid search (θ_long, θ_med, θ_short) maximising F1(Sub) on the TUNE subset.
    Returns (best_thresholds, best_metrics, grid).
    """
    if horizons is None:
        horizons = DEFAULT_HORIZONS
    idxs = list(val_tune.indices) if hasattr(val_tune, "indices") else list(val_tune)
    sub_p, sub_t, mask = _collect_cg_preds(model, dataset, idxs, device, horizons)

    best_score, best_thr, best_m, grid = -1.0, (0.30, 0.40, 0.50), {}, []
    for tL in theta_long:
        for tM in theta_med:
            for tS in theta_short:
                sa = (sub_p[2] > tL) & (sub_p[1] > tM) & (sub_p[0] > tS) & mask
                tp_sub, tr_sub, tf_sub, *_ = _prf(sa, sub_t & mask)
                rec = dict(theta_long=tL, theta_med=tM, theta_short=tS,
                           sub_prec=tp_sub, sub_rec=tr_sub, sub_f1=tf_sub, score=tf_sub)
                grid.append(rec)
                if tf_sub > best_score:
                    best_score, best_thr, best_m = tf_sub, (tL, tM, tS), rec
    tL, tM, tS = best_thr
    print(f"  [CG-CascadeTune] best θ=(L={tL:.2f}, M={tM:.2f}, S={tS:.2f}) "
          f"Sub F1={best_m['sub_f1']:.3f} (prec={best_m['sub_prec']:.3f} rec={best_m['sub_rec']:.3f})")
    return best_thr, best_m, grid


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION  (primary-head argmax vs cascade alarm, on the TEST split)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_coach_general_cascade(model, dataset, val_test, device, thresholds,
                                   horizons=None, primary_threshold=0.5):
    """Compare the PRIMARY sub head (p_med > primary_threshold) against the cascade on TEST."""
    if horizons is None:
        horizons = DEFAULT_HORIZONS
    idxs = list(val_test.indices) if hasattr(val_test, "indices") else list(val_test)
    sub_p, sub_t, mask = _collect_cg_preds(model, dataset, idxs, device, horizons)
    tL, tM, tS = thresholds

    prim = (sub_p[1] > primary_threshold) & mask
    casc = (sub_p[2] > tL) & (sub_p[1] > tM) & (sub_p[0] > tS) & mask
    pp, pr, pf, *_ = _prf(prim, sub_t & mask)
    cp, cr, cf, cTP, cFP, cFN = _prf(casc, sub_t & mask)
    print(f"  [Sub] primary  P={pp:.3f} R={pr:.3f} F1={pf:.3f}   "
          f"||  cascade  P={cp:.3f} R={cr:.3f} F1={cf:.3f}  (TP={cTP} FP={cFP} FN={cFN})")
    return {"prim": (pp, pr, pf), "casc": (cp, cr, cf, cTP, cFP, cFN)}


# ─────────────────────────────────────────────────────────────────────────────
# FUNNEL VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def _shade_mask(ax, ts, region, color, alpha):
    """axvspan every contiguous True run of `region` (length == len(ts))."""
    in_seg, start = False, 0.0
    for i, v in enumerate(region):
        if v and not in_seg:
            start, in_seg = ts[i], True
        elif not v and in_seg:
            ax.axvspan(start, ts[i], color=color, alpha=alpha, lw=0)
            in_seg = False
    if in_seg:
        ax.axvspan(start, ts[-1], color=color, alpha=alpha, lw=0)


# Sub colour ramp: light (long/coarse) -> dark (short/fine).
_RAMP = ("#bcbddc", "#807dba", "#54278f")   # long, med, short
_EVT = "#0044cc"


def plot_coach_general_cascade_funnel(
        data_folder, periods=(0, 1, 2, 3), thresholds_per_period=None, horizons=None,
        emb_dim=8, hidden_size=64, target_team_id=None, train_split=0.8,
        output_dir=str(OUTPUTS_DIR), max_games=10, loaded=None, run_name=""):
    """
    Full-game (48-min) SUB CASCADE FUNNEL plot from saved weights. For each quarter it draws,
    on one stitched timeline: the long head over the full quarter, the med head masked to
    region A, the short head masked to region B — with nested shading and true-sub markers.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if horizons is None:
        horizons = DEFAULT_HORIZONS
    if thresholds_per_period is None:
        thresholds_per_period = {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    models, datasets, val_idx_map = {}, {}, {}
    for p in periods:
        if loaded and p in loaded:
            models[p], datasets[p], val_idx_map[p] = loaded[p]
        else:
            m, ds, vidx, device = load_trained_coach_general(
                data_folder, p, horizons=horizons, emb_dim=emb_dim, hidden_size=hidden_size,
                target_team_id=target_team_id, train_split=train_split,
                output_dir=output_dir, device=device, run_name=run_name)
            models[p], datasets[p], val_idx_map[p] = m, ds, vidx

    out = os.path.join(output_dir, "validation_plots", "coach_general", "cascade_funnel")
    os.makedirs(out, exist_ok=True)

    PERIOD_DUR = 720
    base_p = periods[0]
    q_ds, q_vidx = datasets[base_p], val_idx_map[base_p]
    n_games = min(len(q_vidx), max_games)
    print(f"\n[CG-Funnel] {n_games} sub plots")

    agg = {m: 0 for m in ("TP", "FP", "FN")}
    c_long, c_med, c_short = _RAMP

    for vi in range(n_games):
        q_key = q_ds.game_keys[q_vidx[vi]]
        base_name, team_slot = q_key.rsplit("_team_", 1)
        target_key = f"{base_name}_team_{team_slot}"

        fig, ax = plt.subplots(1, 1, figsize=(22, 5.5))
        fig.suptitle(
            f"Coach-General SUB CASCADE FUNNEL — {base_name} (team {team_slot})\n"
            f"each head drawn only where the coarser gate passed  |  "
            f"H={[h*5 for h in horizons]}s  (long→med→short)",
            fontsize=12, fontweight='bold')

        for period_idx in periods:
            ds, model = datasets[period_idx], models[period_idx]
            gi = next((i for i, k in enumerate(ds.game_keys) if k == target_key), None)
            if gi is None:
                continue
            tL, tM, tS = thresholds_per_period.get(period_idx, (0.30, 0.40, 0.50))

            x, sc, cidx, sub_tgt, y_mask, length, _ = ds[gi]
            with torch.no_grad():
                sub_ll, _ = model(
                    x.unsqueeze(0).to(device).float(), torch.tensor([length]),
                    sc.unsqueeze(0).to(device).float(), cidx.unsqueeze(0).to(device))
            L = int(length.item())
            t_off = period_idx * PERIOD_DUR
            ts = np.arange(L) * 5 + t_off

            raw_sub = (ds.data[gi, :, 3].float() * SUBS_MAX).round().long().numpy()
            sub_evts = np.where(np.diff(raw_sub[:L+1], prepend=raw_sub[0])[:L] > 0)[0]

            p_short = F.softmax(sub_ll[0], dim=-1).squeeze(0).cpu().numpy()[:L, 1]
            p_med   = F.softmax(sub_ll[1], dim=-1).squeeze(0).cpu().numpy()[:L, 1]
            p_long  = F.softmax(sub_ll[2], dim=-1).squeeze(0).cpu().numpy()[:L, 1]

            region_A, region_B, final = _cascade_gates([p_short, p_med, p_long], (tL, tM, tS))
            _shade_mask(ax, ts, region_A, c_long,  0.10)
            _shade_mask(ax, ts, region_B, c_med,   0.16)
            _shade_mask(ax, ts, final,    c_short, 0.30)
            ax.plot(ts, p_long, color=c_long, lw=1.3, alpha=0.9)
            ax.plot(ts, np.where(region_A, p_med,   np.nan), color=c_med,   lw=1.9)
            ax.plot(ts, np.where(region_B, p_short, np.nan), color=c_short, lw=2.3)
            for b in sub_evts:
                if b < L:
                    ax.axvline(x=b*5 + t_off, color=_EVT, lw=1.6, ls='--', alpha=0.8)

            tcol = sub_tgt.numpy()[:L, len(horizons) // 2].astype(bool)
            agg["TP"] += int((final &  tcol).sum())
            agg["FP"] += int((final & ~tcol).sum())
            agg["FN"] += int((~final & tcol).sum())

            sc_np = sc.numpy()
            ax.text(t_off + 10, 1.06,
                    f"Q{period_idx+1}  θ=({tL:.2f},{tM:.2f},{tS:.2f})  "
                    f"cumTO={round(sc_np[0]*CTX_TO_MAX)} cumSub={round(sc_np[1]*CTX_SUBS_MAX)}",
                    fontsize=8, color='#333', ha='left', va='top',
                    transform=ax.get_xaxis_transform(),
                    bbox=dict(fc='white', ec='#ccc', alpha=0.85, pad=2, boxstyle='round,pad=0.2'))

        last_p = max(periods)
        for q in range(1, last_p + 1):
            ax.axvline(x=q*PERIOD_DUR, color='black', lw=1.2, alpha=0.35)
        ax.axhline(0.5, color='#777', lw=1.0, ls=':', alpha=0.6)
        ax.set_ylim(-0.05, 1.15); ax.set_xlim(0, (last_p + 1) * PERIOD_DUR)
        ax.grid(True, ls=':', alpha=0.3)
        ax.plot([], [], color=c_long,  lw=1.3, label=f'H={horizons[2]*5}s long (gate A)')
        ax.plot([], [], color=c_med,   lw=1.9, label=f'H={horizons[1]*5}s med — in A (gate B)')
        ax.plot([], [], color=c_short, lw=2.3, label=f'H={horizons[0]*5}s short — in B (alarm)')
        ax.plot([], [], color=_EVT, lw=1.6, ls='--', label='true sub')
        ax.legend(fontsize=8, framealpha=0.85, loc='upper left', ncol=2)

        ticks = list(range(0, (last_p + 1) * PERIOD_DUR + 1, 120))
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t//60}'" for t in ticks], fontsize=8)
        ax.set_ylabel("P(sub)", fontsize=11); ax.set_xlabel("Game time", fontsize=11)

        fig.tight_layout()
        clean = "".join(c if c.isalnum() or c in '._ -' else '_' for c in base_name)
        save_path = os.path.join(out, f"{clean}_team{team_slot}_funnel.png")
        fig.savefig(save_path, bbox_inches='tight', dpi=130); plt.close(fig)
        print(f"  [ok] {os.path.basename(save_path)}")

    eps = 1e-8
    TP, FP, FN = agg["TP"], agg["FP"], agg["FN"]
    p = TP / (TP + FP + eps); r = TP / (TP + FN + eps)
    print(f"\n[CG-Funnel] Sub cascade aggregate (final alarm vs H=60s truth, plotted games): "
          f"TP={TP} FP={FP} FN={FN} P={p:.3f} R={r:.3f} F1={2*p*r/(p+r+eps):.3f}")
    print(f"[CG-Funnel] saved -> '{out}'")
    return agg


# ─────────────────────────────────────────────────────────────────────────────
# PER-GAME COLLECTION  (needed for lead-time, which is event-aligned)
# ─────────────────────────────────────────────────────────────────────────────

def _collect_cg_pergame(model, dataset, indices, device, horizons):
    """Per-game sub predictions + TRUE sub event blocks (from the cumulative feature)."""
    model.eval()
    games = []
    with torch.no_grad():
        for oi in indices:
            x, sc, cidx, sub_t, mask, length, _ = dataset[oi]
            L = int(length.item()) if hasattr(length, "item") else int(length)
            sub_ll, _ = model(
                x.unsqueeze(0).to(device).float(), torch.tensor([length]),
                sc.unsqueeze(0).to(device).float(), cidx.unsqueeze(0).to(device))
            sub_p = [F.softmax(sub_ll[h], dim=-1).squeeze(0).cpu().numpy()[:L, 1] for h in range(3)]
            raw_sub = (dataset.data[oi, :, 3].float() * SUBS_MAX).round().long().numpy()
            sub_evts = np.where(np.diff(raw_sub[:L+1], prepend=raw_sub[0])[:L] > 0)[0]
            games.append(dict(sub_p=sub_p, sub_evts=sub_evts, L=L))
    return games


def _alarm_from_probs(p, thresholds):
    _, _, alarm = _cascade_gates(p, thresholds)
    return alarm


# ─────────────────────────────────────────────────────────────────────────────
# DIAGNOSTIC PLOTS  (lead-time histogram · retention funnel · θ heatmap)
# ─────────────────────────────────────────────────────────────────────────────

def plot_cascade_lead_time(per_period_games, thresholds_per_period, output_dir,
                           horizons=None, max_lead_blocks=24):
    """For each TRUE sub, how many seconds before it did the cascade first fire?"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if horizons is None:
        horizons = DEFAULT_HORIZONS
    leads, missed = [], 0
    for p, games in per_period_games.items():
        thr = thresholds_per_period.get(p, (0.30, 0.40, 0.50))
        for g in games:
            alarm = _alarm_from_probs(g["sub_p"], thr)
            for e in g["sub_evts"]:
                lo = max(0, e - max_lead_blocks)
                win = np.where(alarm[lo:e + 1])[0]
                if len(win):
                    leads.append((e - (lo + win[0])) * 5)
                else:
                    missed += 1

    fig, ax = plt.subplots(figsize=(8, 5))
    n_hit, total = len(leads), len(leads) + missed
    bins = np.arange(0, max_lead_blocks * 5 + 6, 5)
    ax.hist(leads, bins=bins, color="#54278f", alpha=0.8, edgecolor='white')
    med = np.median(leads) if leads else float('nan')
    if leads:
        ax.axvline(med, color='black', ls='--', lw=1.5, label=f'median={med:.0f}s')
    hit_rate = n_hit / total if total else 0.0
    ax.set_title(f"Sub alarm lead time | caught {n_hit}/{total} ({hit_rate*100:.0f}%), "
                 f"missed {missed}", fontsize=11, fontweight='bold')
    ax.set_xlabel("Lead time before sub (s) — larger = earlier warning")
    ax.set_ylabel("# subs"); ax.grid(True, ls=':', alpha=0.4); ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(output_dir, "diagnostics", "coach_general")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "cascade_lead_time.png")
    fig.savefig(path, dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f"[CG-Cascade] sub lead-time histogram -> {path}")
    return path


def plot_cascade_retention_funnel(per_period_stats, output_dir):
    """Bar chart of the fraction of valid timesteps surviving each gate, per period."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    periods = sorted(per_period_stats.keys())
    stages = ["valid", "gate A\n(H=120)", "gate B\n(H=60)", "alarm\n(H=15)"]
    fig, axes = plt.subplots(1, len(periods), figsize=(4.2 * len(periods), 5), sharey=True)
    if len(periods) == 1:
        axes = [axes]
    for ax, p in zip(axes, periods):
        counts = per_period_stats[p]
        base = counts[0] if counts[0] else 1
        frac = [c / base * 100 for c in counts]
        ax.bar(np.arange(len(stages)), frac, 0.6, color="#54278f", alpha=0.85)
        for i, f in enumerate(frac):
            ax.text(i, f + 1, f"{f:.1f}", ha='center', va='bottom', fontsize=7)
        ax.set_title(f"Q{p + 1}", fontsize=11, fontweight='bold')
        ax.set_xticks(range(len(stages))); ax.set_xticklabels(stages, fontsize=8)
        ax.set_ylim(0, 105); ax.grid(True, ls=':', alpha=0.4, axis='y')
    axes[0].set_ylabel("% of valid timesteps surviving")
    fig.suptitle("Sub cascade retention funnel — how hard each gate prunes (test val)",
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    out = os.path.join(output_dir, "diagnostics", "coach_general")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "cascade_retention_funnel.png")
    fig.savefig(path, dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f"[CG-Cascade] retention funnel -> {path}")
    return path


def plot_cascade_theta_facets(period_idx, grid, best_thr, output_dir):
    """θ_med×θ_short heatmaps, one per θ_long value, on a shared colour scale (F1 Sub)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tLs  = sorted({r["theta_long"]  for r in grid})
    rows = sorted({r["theta_med"]   for r in grid})
    cols = sorted({r["theta_short"] for r in grid})
    scores = [r["score"] for r in grid]
    vmin, vmax = min(scores), max(scores)

    fig, axes = plt.subplots(1, len(tLs), figsize=(3.7 * len(tLs), 5.2), sharey=True)
    if len(tLs) == 1:
        axes = [axes]
    im = None
    for ax, tL in zip(axes, tLs):
        M = np.full((len(rows), len(cols)), np.nan)
        for r in grid:
            if r["theta_long"] == tL:
                M[rows.index(r["theta_med"]), cols.index(r["theta_short"])] = r["score"]
        im = ax.imshow(M, origin="lower", aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"{c:.2f}" for c in cols], fontsize=8)
        ax.set_xlabel("θ_short (H=15s)", fontsize=9)
        is_best = abs(tL - best_thr[0]) < 1e-9
        ax.set_title(f"θ_long={tL:.2f}" + ("  ★ best" if is_best else ""),
                     fontsize=10, fontweight='bold' if is_best else 'normal',
                     color='#b30000' if is_best else 'black')
        for i in range(len(rows)):
            for j in range(len(cols)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                            color="white" if M[i, j] < vmin + 0.7*(vmax-vmin) else "black", fontsize=7)
        if is_best and best_thr[1] in rows and best_thr[2] in cols:
            ax.scatter([cols.index(best_thr[2])], [rows.index(best_thr[1])],
                       marker="*", s=300, edgecolor="red", facecolor="none", linewidths=2.2)
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([f"{r:.2f}" for r in rows], fontsize=8)
    axes[0].set_ylabel("theta_med (H=60s)", fontsize=9)
    fig.suptitle(f"Q{period_idx + 1} — F1(Sub) over the FULL (θ_long, θ_med, θ_short) grid",
                 fontsize=12, fontweight='bold')
    fig.colorbar(im, ax=axes, label="F1(Sub)", fraction=0.025, pad=0.01)
    out = os.path.join(output_dir, "diagnostics", "coach_general")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"cascade_theta_facets_Q{period_idx + 1}.png")
    fig.savefig(path, dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f"[CG-Cascade] θ facets Q{period_idx + 1} -> {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# DRIVER  (tune -> evaluate -> plot, per period; load-only, no retraining)
# ─────────────────────────────────────────────────────────────────────────────

def run_coach_general_cascade(data_folder, periods=(0, 1, 2, 3), horizons=None, emb_dim=8,
                              hidden_size=64, target_team_id=None, train_split=0.8,
                              output_dir=str(OUTPUTS_DIR), thresholds_per_period=None,
                              tune=True, max_games=10, run_name=""):
    """
    End-to-end sub cascade-inference pass on the saved models:
      per period -> load weights -> tune on TUNE split -> evaluate on TEST split
      -> funnel plot + lead-time / retention / θ-search diagnostics.
    Returns {period_idx: (theta_long, theta_med, theta_short)}.
    """
    if horizons is None:
        horizons = DEFAULT_HORIZONS
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    thresholds_per_period = dict(thresholds_per_period or {})
    loaded = {}
    per_period_games = {}
    per_period_stats = {}

    for p in periods:
        print("\n" + "─" * 78)
        print(f"  COACH-GENERAL SUB CASCADE — Q{p + 1}")
        model, ds, vidx, device = load_trained_coach_general(
            data_folder, p, horizons=horizons, emb_dim=emb_dim, hidden_size=hidden_size,
            target_team_id=target_team_id, train_split=train_split,
            output_dir=output_dir, device=device, run_name=run_name)
        loaded[p] = (model, ds, vidx)
        val_sub = Subset(ds, vidx)

        if tune:
            val_tune, val_test = split_val_tune_test(val_sub)
            best_thr, _, grid = tune_coach_general_cascade_thresholds(
                model, ds, val_tune, device, horizons=horizons)
            thresholds_per_period[p] = best_thr
            print("  TEST-split comparison (primary @0.5 vs cascade):")
            evaluate_coach_general_cascade(model, ds, val_test, device, best_thr, horizons=horizons)
            plot_cascade_theta_facets(p, grid, best_thr, output_dir)
            test_idx = list(val_test.indices) if hasattr(val_test, "indices") else list(val_test)
        else:
            thresholds_per_period.setdefault(p, (0.30, 0.40, 0.50))
            test_idx = vidx

        per_period_games[p] = _collect_cg_pergame(model, ds, test_idx, device, horizons)
        thr = thresholds_per_period[p]
        n_all = n_A = n_B = n_alarm = 0
        for g in per_period_games[p]:
            rA, rB, al = _cascade_gates(g["sub_p"], thr)
            n_all += g["L"]; n_A += int(rA.sum()); n_B += int(rB.sum()); n_alarm += int(al.sum())
        per_period_stats[p] = (n_all, n_A, n_B, n_alarm)

    plot_coach_general_cascade_funnel(
        data_folder, periods=periods, thresholds_per_period=thresholds_per_period,
        horizons=horizons, emb_dim=emb_dim, hidden_size=hidden_size,
        target_team_id=target_team_id, train_split=train_split,
        output_dir=output_dir, max_games=max_games, loaded=loaded, run_name=run_name)
    plot_cascade_lead_time(per_period_games, thresholds_per_period, output_dir, horizons=horizons)
    plot_cascade_retention_funnel(per_period_stats, output_dir)

    print("\n[CG-Cascade] per-period thresholds:", thresholds_per_period)
    return thresholds_per_period
