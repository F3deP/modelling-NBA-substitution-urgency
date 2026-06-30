"""
viz.presentation — self-contained CoachGeneral presentation folder.

TODO(sub-only): this module still targets the dual-task (timeout + substitution) model — it
references timeout heads and the model's old 3-value forward return. It must be ported to the
substitutions-only model before scripts/presentation.py is re-enabled (currently gated off).

Creates  outputs/presentation/CoachGeneral/  with four sub-folders:
  Data/     — tensor structure (10 features), feature table, positive rates
  Model/    — updated architecture + corrected training-flow schematic
  Training/ — tofix_v2 training curves (TO+Sub precision), cross-run comparison
  Results/  — event-timing histogram, embedding PCA, per-coach F1, full-game prediction

Unchanged plots are copied; all new / redesigned plots are generated.
Run:  python scripts/presentation.py
"""

import json
import os
import shutil

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, RegularPolygon

from ..config import DATA_DIR, DEFAULT_RUN_NAME, OUTPUTS_DIR, PROJECT_ROOT
from ..constants import SUBS_MAX, TO_MAX
from ..data import load_coach_index
from ..model import load_trained_coach_general

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT      = str(PROJECT_ROOT)
OUTPUTS   = str(OUTPUTS_DIR)
PRES      = os.path.join(OUTPUTS, "presentation")
MULTI_RES = str(DATA_DIR)
SAVED_CG  = os.path.join(OUTPUTS, "saved_models", "coach_general")

CGPRES      = os.path.join(PRES, "CoachGeneral")
DIR_DATA    = os.path.join(CGPRES, "Data")
DIR_MODEL   = os.path.join(CGPRES, "Model")
DIR_TRAIN   = os.path.join(CGPRES, "Training")
DIR_RESULTS = os.path.join(CGPRES, "Results")

ORANGE, PURPLE, BLUE, GREY = '#d95f02', '#7570b3', '#1b6ec2', '#444444'
GREEN, BROWN, RED = '#2ca02c', '#8c564b', '#e15759'
NC = dict(feat='#4e79a7', static='#59a14f', emb='#b07aa1',
          dense='#9c755f', gru='#f28e2b', out='#e15759')

QUARTERS   = ["Q1", "Q2", "Q3", "Q4"]
HORIZONS   = [3, 12, 24]
RUN_NAME   = DEFAULT_RUN_NAME
ALL_RUNS   = ["period", "3season", "tierb", "lossfix", "arch_v1", "tofix_v1", "tofix_v2"]
RUN_LABELS = ["baseline", "3season", "tierb", "lossfix", "arch_v1", "tofix_v1", "tofix_v2"]
R = 0.17


# ── Utilities ──────────────────────────────────────────────────────────────────
def make_dirs():
    for d in (DIR_DATA, DIR_MODEL, DIR_TRAIN, DIR_RESULTS):
        os.makedirs(d, exist_ok=True)
    print("[setup] CoachGeneral/{Data, Model, Training, Results}")


def copy_one(src, dst, label=None):
    if not os.path.exists(src):
        print(f"  [skip] missing: {os.path.relpath(src, ROOT)}"); return False
    shutil.copy2(src, dst)
    print(f"  [copy] {label or os.path.basename(dst)}"); return True


def load_history(run, period_idx):
    prefix = "" if run == "period" else f"{run}_"
    path = os.path.join(SAVED_CG, f"history_{prefix}period_{period_idx}.json")
    if not os.path.exists(path): return None
    with open(path) as f: return json.load(f)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA SECTION
# ═══════════════════════════════════════════════════════════════════════════════

def copy_data_plots():
    src_dir = os.path.join(PRES, "00_data")
    for src_name, dst_name in [
        ("01_class_scarcity_horizon_fix.png", "01_class_scarcity.png"),
        ("02_feature_normalization.png",       "02_feature_normalization.png"),
    ]:
        copy_one(os.path.join(src_dir, src_name), os.path.join(DIR_DATA, dst_name))


def fig_tensor_structure(out_path):
    tensor_path = os.path.join(MULTI_RES, "season_data.pt")
    if not os.path.exists(tensor_path):
        print("  [skip] tensor not found"); return
    tensor = torch.load(tensor_path, weights_only=True)
    g, te, p, b, fdim = tensor.shape

    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.axis("off")

    dims = [
        (f"{g}",    "games",    "3 seasons pooled\nALL 30 teams", ORANGE),
        (f"{te}",   "teams",    "0 = home\n1 = away", PURPLE),
        (f"{p}",    "periods",  "Q1-Q4 used\n(+2 OT stored)", BLUE),
        (f"{b}",    "blocks",   "144 × 5 s\n= 720 s / quarter", '#2ca02c'),
        (f"{fdim}", "features", "10 stored\nper block", '#8c564b'),
    ]

    n   = len(dims)
    W   = 2.1    # box width
    GAP = 0.85   # gap between boxes (space for × symbol)
    H   = 2.6    # box height
    FIG_W = 15.0
    total_w = n * W + (n - 1) * GAP
    x0  = (FIG_W - total_w) / 2   # left edge that centres all boxes

    for i, (num, name, desc, c) in enumerate(dims):
        x = x0 + i * (W + GAP)
        ax.add_patch(FancyBboxPatch((x, 0.5), W, H,
                                    boxstyle="round,pad=0.10", linewidth=2.5,
                                    edgecolor=c, facecolor=c, alpha=0.14, zorder=2))
        ax.text(x + W/2, 2.40, num,  ha="center", va="center",
                fontsize=28, fontweight="bold", color=c, zorder=3)
        ax.text(x + W/2, 1.78, name, ha="center", va="center",
                fontsize=11, fontweight="bold", color="#222", zorder=3)
        ax.text(x + W/2, 1.02, desc, ha="center", va="center",
                fontsize=8.5, color="#555", zorder=3)
        if i < n - 1:
            ax.text(x + W + GAP/2, 1.80, "×", ha="center", va="center",
                    fontsize=22, color="#999", zorder=3)

    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, 4.5)
    ax.set_title(
        f"Multi-season tensor  ·  game_results_multi4 / season_data.pt\n"
        f"shape ({g}, {te}, {p}, {b}, {fdim})  ·  dtype: {tensor.dtype}"
        f"  ·  each block = 5 s  ·  GRU reads 143-step sequences per quarter",
        fontsize=12, fontweight="bold", pad=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


def fig_feature_overview(out_path):
    """Three-group panel layout: GRU inputs (paired), static context, coach embedding."""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14); ax.set_ylim(0, 10); ax.axis("off")

    ax.text(7, 9.72, "CoachGeneralGRU — Input Feature Map",
            ha="center", va="center", fontsize=14, fontweight="bold")

    def panel_header(x0, y0, pw, ph, title, color):
        ax.add_patch(FancyBboxPatch((x0, y0), pw, ph, boxstyle="round,pad=0.10",
                                    lw=2.0, edgecolor=color, facecolor="white", zorder=1))
        ax.add_patch(FancyBboxPatch((x0+0.03, y0+ph-0.58), pw-0.06, 0.55,
                                    boxstyle="round,pad=0.02", lw=0,
                                    facecolor=color, alpha=0.90, zorder=2))
        ax.text(x0+pw/2, y0+ph-0.30, title, ha="center", va="center",
                fontsize=10, fontweight="bold", color="white", zorder=3)

    def chips(x0, y0, pw, ph, items, color):
        """Row of feature chips inside a panel region."""
        n   = len(items)
        pad = 0.15
        cw  = (pw - 2*pad) / n - 0.06
        ch  = ph - 2*pad
        for j, name in enumerate(items):
            cx = x0 + pad + j*(cw+0.06)
            ax.add_patch(FancyBboxPatch((cx, y0+pad), cw, ch,
                                        boxstyle="round,pad=0.05", lw=1.4,
                                        edgecolor=color, facecolor=color, alpha=0.13, zorder=2))
            ax.text(cx+cw/2, y0+pad+ch/2, name,
                    ha="center", va="center", fontsize=8.5, fontweight="bold",
                    color="#111", fontfamily="monospace", multialignment="center", zorder=3)

    # ══════════════════════════════════════════════════════════════════════════
    # GROUP 1: GRU INPUTS  xₜ [11]  — top large panel
    # ══════════════════════════════════════════════════════════════════════════
    gp_y0, gp_h = 3.60, 5.75
    panel_header(0.20, gp_y0, 13.60, gp_h,
                 "GRU INPUT  xₜ  [11 features per 5-second block  ·  143 blocks per quarter]",
                 BLUE)

    # ── TEMPORAL strip at TOP of GRU panel (just below the main header) ──────
    tmp_y0, tmp_h = 7.10, 1.55
    ax.add_patch(FancyBboxPatch((0.40, tmp_y0), 13.20, tmp_h,
                                boxstyle="round,pad=0.05", lw=1.2,
                                edgecolor=GREEN, facecolor=GREEN, alpha=0.08, zorder=1))
    ax.add_patch(FancyBboxPatch((0.40, tmp_y0+tmp_h-0.47), 13.20, 0.45,
                                boxstyle="round,pad=0.02", lw=0,
                                facecolor=GREEN, alpha=0.80, zorder=2))
    ax.text(7.00, tmp_y0+tmp_h-0.24, "TEMPORAL  (2)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="white", zorder=3)
    chips(0.40, tmp_y0, 13.20, tmp_h-0.52,
          ["time_in_period", "score_momentum  *"],
          GREEN)

    # Horizontal separator between temporal and team columns
    ax.plot([0.40, 13.60], [7.04, 7.04], color="#ccc", lw=1.2, ls="--", zorder=3)

    # ── Sub-columns: THIS TEAM (lower half) | OPPONENT (lower half) ──────────
    col_y, col_h = 3.82, 3.05
    col_mid = 7.00

    # THIS TEAM header
    ax.add_patch(FancyBboxPatch((0.40, col_y+col_h-0.46), 6.40, 0.44,
                                boxstyle="round,pad=0.03", lw=0,
                                facecolor=NC["feat"], alpha=0.80, zorder=2))
    ax.text(3.60, col_y+col_h-0.23, "THIS TEAM  (5)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="white", zorder=3)
    chips(0.40, col_y, 6.40, col_h-0.50,
          ["delta\nscore", "fouls\n/20", "TO\n/6", "subs\n/15", "score\n/160"],
          NC["feat"])

    # Vertical divider (spans only the sub-column area)
    ax.axvline(col_mid, ymin=(col_y-gp_y0)/gp_h, ymax=(col_y+col_h-gp_y0)/gp_h,
               color="#ccc", lw=1.2, ls="--", zorder=2)

    # OPPONENT header
    ax.add_patch(FancyBboxPatch((7.20, col_y+col_h-0.46), 6.40, 0.44,
                                boxstyle="round,pad=0.03", lw=0,
                                facecolor=RED, alpha=0.80, zorder=2))
    ax.text(10.40, col_y+col_h-0.23, "OPPONENT  (4)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="white", zorder=3)
    chips(7.20, col_y, 6.40, col_h-0.50,
          ["score_opp\n/160", "fouls\n/20", "TO\n/6", "subs\n/15"],
          RED)

    # ══════════════════════════════════════════════════════════════════════════
    # GROUP 2: STATIC CONTEXT  sc [4]  +  GROUP 3: COACH EMBEDDING emb [8]
    # ══════════════════════════════════════════════════════════════════════════
    bot_y0, bot_h = 0.85, 2.50

    # Static context
    sc_x0, sc_w = 0.20, 7.80
    panel_header(sc_x0, bot_y0, sc_w, bot_h,
                 "STATIC CONTEXT  sc  [4]  →  seeds GRU h₀", PURPLE)
    chips(sc_x0, bot_y0, sc_w, bot_h-0.60,
          ["cum_TO_this\n/12", "cum_subs_this\n/30", "cum_TO_opp\n/12", "cum_subs_opp\n/30"],
          PURPLE)
    ax.text(sc_x0+sc_w/2, bot_y0+0.16,
            "pre-period cumulative history  ·  passed as concat(sc, emb) → Linear(12→64) → h₀",
            ha="center", va="center", fontsize=7.0, color="#666", style="italic", zorder=3)

    # Coach embedding
    ep_x0, ep_w = 8.20, 5.60
    panel_header(ep_x0, bot_y0, ep_w, bot_h, "COACH EMBEDDING  emb  [8]", NC["emb"])
    ax.text(ep_x0+ep_w/2, bot_y0+bot_h*0.47,
            "coach_idx  →  nn.Embedding(44, 8)  →  emb [B, 8]",
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color=NC["emb"], fontfamily="monospace", zorder=3)
    ax.text(ep_x0+ep_w/2, bot_y0+bot_h*0.22,
            "one learned row per coach  ·  sparse gradient",
            ha="center", va="center", fontsize=8, color="#666", style="italic", zorder=3)

    # ── Note: 11 vs 10 ───────────────────────────────────────────────────────
    ax.add_patch(FancyBboxPatch((0.20, 0.06), 13.60, 0.66,
                                boxstyle="round,pad=0.05", lw=1.0,
                                edgecolor="#bbb", facecolor="#f7f7f7", zorder=1))
    ax.text(7.00, 0.42,
            r"* score_momentum  =  delta_score[t] $-$ delta_score[t$-$6]   (30-second trend, derived from the tensor just before the GRU)",
            ha="center", va="center", fontsize=8.5, color="#333", zorder=3)
    ax.text(7.00, 0.16,
            "The tensor stores 10 features per block; feature [4] is the static-context carrier"
            " (not fed to the GRU) and score_momentum is computed on the fly — giving 9 + 2 = 11 GRU inputs.",
            ha="center", va="center", fontsize=8.0, color="#555", zorder=3)

    fig.tight_layout(rect=[0, 0, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


def fig_positive_rates_by_quarter(out_path):
    tensor_path = os.path.join(MULTI_RES, "season_data.pt")
    mask_path   = os.path.join(MULTI_RES, "season_mask.pt")
    if not os.path.exists(tensor_path):
        print("  [skip] tensor not found"); return
    tensor = torch.load(tensor_path, weights_only=True).float()
    mask   = torch.load(mask_path,   weights_only=True).bool()
    n_g, n_t, n_p, B, n_f = tensor.shape

    to_rates  = {h: [] for h in HORIZONS}
    sub_rates = {h: [] for h in HORIZONS}
    for p in range(4):
        data_p = tensor[:, :, p].reshape(-1, B, n_f)
        mask_p = mask[:, :, p].reshape(-1, B)
        raw_to  = (data_p[..., 2] * TO_MAX).round().long()
        raw_sub = (data_p[..., 3] * SUBS_MAX).round().long()
        for h in HORIZONS:
            end_idx = torch.clamp(torch.arange(B) + h, max=B-1)
            valid = mask_p.bool()
            to_rates[h].append(100.0 * (((raw_to[:, end_idx]-raw_to)>0) & valid).sum().item()
                               / max(valid.sum().item(), 1))
            sub_rates[h].append(100.0 * (((raw_sub[:, end_idx]-raw_sub)>0) & valid).sum().item()
                               / max(valid.sum().item(), 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=False)
    for ax, h, label in zip(axes, HORIZONS,
                            ["H=3 (15 s)", "H=12 (60 s)  PRIMARY", "H=24 (120 s)"]):
        x = np.arange(4); w = 0.35
        b1 = ax.bar(x-w/2, to_rates[h],  w, color=ORANGE, edgecolor="#333", label="Timeout")
        b2 = ax.bar(x+w/2, sub_rates[h], w, color=PURPLE, edgecolor="#333", label="Substitution")
        for bars, vals in ((b1, to_rates[h]), (b2, sub_rates[h])):
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.15,
                        f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(QUARTERS, fontsize=10)
        ax.set_ylabel("Positive rate (%)", fontsize=10)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylim(0, max(max(to_rates[h]), max(sub_rates[h]))*1.22)
        ax.grid(True, ls=":", alpha=0.4, axis="y"); ax.legend(fontsize=9, loc="upper left")

    fig.suptitle("Per-quarter positive rates — multi-season pooled data (game_results_multi4)\n"
                 "Fraction of valid blocks where a TO or Sub occurs within the next H blocks",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


def write_data_readme():
    txt = """# Data — CoachGeneral presentation

## 01 `01_class_scarcity.png`
Positive rate at per-block vs horizon-window targets. Shows why H=12 (60 s) is used.

## 02 `02_feature_normalization.png`
Raw vs normalised distributions of the 4 original features. Shows normalisation rationale.

## 03 `03_tensor_structure.png`  *(generated)*
Updated tensor schematic: shape **(3690, 2, 6, 144, 10)**. Colour-coded feature strip:
this-team (blue), opponent/Tier-B (red), static context carrier (grey, not GRU input).

## 04 `04_feature_overview.png`  *(generated)*
Colour-coded table of all 25 values the model sees per sequence:
11 per-block GRU inputs (5 this-team + 4 opponent + 2 temporal), 4 static-context values,
8 coach embedding dims. Clean row-based layout, no overlap.

## 05 `05_positive_rates_by_quarter.png`  *(generated)*
Per-quarter positive rates at H=3/12/24 from the multi-season tensor.
Q4 has the highest TO rate (late-game timeout pressure).
"""
    with open(os.path.join(DIR_DATA, "README.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("  [gen ] Data/README.md")


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL SECTION
# ═══════════════════════════════════════════════════════════════════════════════

def _node(ax, x, y, kind, color, r=R):
    if kind=="circle":     p = Circle((x,y), r)
    elif kind=="square":   p = Rectangle((x-r,y-r), 2*r, 2*r)
    elif kind=="diamond":  p = RegularPolygon((x,y), 4, radius=r*1.3, orientation=np.pi/4)
    elif kind=="hexagon":  p = RegularPolygon((x,y), 6, radius=r*1.18)
    elif kind=="triangle": p = RegularPolygon((x,y), 3, radius=r*1.35)
    elif kind=="roundrect":p = FancyBboxPatch((x-r*1.5, y-r*0.85), 3*r, 1.7*r, boxstyle="round,pad=0.02")
    p.set(facecolor=color, edgecolor="#1a1a1a", lw=1.2, alpha=0.92, zorder=3)
    ax.add_patch(p); return (x, y)


def _stack(ax, x, ytop, n, kind, color, gap=0.5, total=None):
    centers = [_node(ax, x, ytop-i*gap, kind, color) for i in range(n)]
    if total and total > n:
        ye = ytop-n*gap
        ax.text(x, ye+0.10, "⋮", ha="center", va="top", fontsize=15, fontweight="bold")
        ax.text(x, ye-0.34, f"×{total}", ha="center", va="top", fontsize=8.5, color="#333")
    return centers


def _fan(ax, src, dst, color="#c9c9c9", lw=0.6, alpha=0.55):
    for (x1,y1) in src:
        for (x2,y2) in dst:
            ax.plot([x1,x2],[y1,y2], color=color, lw=lw, alpha=alpha, zorder=1)


def _seed_arrow(ax, p1, p2, text=None):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14,
                                 lw=1.6, ls="--", color=BROWN, alpha=0.9, zorder=2))
    if text:
        ax.text((p1[0]+p2[0])/2, (p1[1]+p2[1])/2+0.12, text,
                fontsize=7.5, color=BROWN, ha="center", style="italic")


def _recur(ax, cx, ytop, color):
    ax.add_patch(FancyArrowPatch((cx-0.32, ytop+0.36), (cx+0.32, ytop+0.36),
                                 connectionstyle="arc3,rad=-1.1", arrowstyle="-|>",
                                 mutation_scale=11, lw=1.3, color=color, zorder=2))
    ax.text(cx, ytop+0.72, "recurrent ×143", ha="center", fontsize=7.5, color=color)


def _marrow(ax, x1, y1, x2, y2, color="#555", lw=1.5, text=None):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="-|>", mutation_scale=13,
                                 lw=lw, color=color, zorder=2))
    if text:
        ax.text((x1+x2)/2+0.05,(y1+y2)/2+0.10, text, fontsize=7.5, color=color, ha="center")


def _arch_legend(ax, x0, xmax, y):
    items = [("circle","#4e79a7","input xₜ [11]"),
             ("square",NC["static"],"static ctx [4]"),
             ("diamond",NC["emb"],"coach emb [8]"),
             ("hexagon",NC["dense"],"Linear"),
             ("roundrect",NC["gru"],"GRU cell"),
             ("triangle",NC["out"],"output head")]
    step = (xmax-x0)/len(items)
    for i,(k,c,lab) in enumerate(items):
        xx = x0+i*step+0.2
        _node(ax, xx, y, k, c)
        ax.text(xx+0.32, y, lab, fontsize=8, va="center")


def fig_arch_coach_general_updated(out_path):
    fig, ax = plt.subplots(figsize=(17, 10)); ax.axis("off")
    ax.set_xlim(0, 17); ax.set_ylim(0, 10)

    # ── Column centres ────────────────────────────────────────────────────────
    xi  = 2.0    # input blocks (centre)
    xs  = 7.5    # h₀ seed (centre) — shifted right for balance
    xg  = 11.5   # GRU (centre)
    xh  = 15.5   # output heads
    IW  = 1.25   # half-width of all input blocks
    SW  = 1.15   # half-width of seed block
    GW  = 1.00   # half-width of GRU box

    # ── xₜ [11] input block ───────────────────────────────────────────────────
    ax.add_patch(FancyBboxPatch((xi-IW, 8.05), 2*IW, 1.10,
                                boxstyle="round,pad=0.08", lw=2.2,
                                edgecolor=NC["feat"], facecolor=NC["feat"], alpha=0.85, zorder=3))
    ax.text(xi, 8.78, "xₜ", ha="center", va="center",
            fontsize=18, fontweight="bold", color="white", zorder=4)
    ax.text(xi, 8.22, "[11 per block]", ha="center", va="center",
            fontsize=9, fontweight="bold", color="white", zorder=4)

    # Feature annotation rows BELOW xₜ
    feat_groups = [
        ("THIS TEAM  (5)", "delta_score · fouls/20 · TO/6 · subs/15 · score/160", NC["feat"]),
        ("OPPONENT   (4)", "score_opp/160 · fouls/20 · TO/6 · subs/15", RED),
        ("TEMPORAL   (2)", "time_in_period · score_momentum", GREEN),
    ]
    row_h, row_gap = 0.44, 0.05
    y_feat_top = 7.88
    for i, (grp, feats, gc) in enumerate(feat_groups):
        ry = y_feat_top - i*(row_h+row_gap) - row_h
        ax.add_patch(FancyBboxPatch((xi-IW, ry), 2*IW, row_h,
                                    boxstyle="round,pad=0.03", lw=1.2,
                                    edgecolor=gc, facecolor=gc, alpha=0.16, zorder=2))
        ax.text(xi, ry+row_h*0.74, grp,
                ha="center", va="center", fontsize=7.5, fontweight="bold", color=gc)
        ax.text(xi, ry+row_h*0.27, feats,
                ha="center", va="center", fontsize=6.5, color="#222")

    # Arrow xₜ → GRU
    _marrow(ax, xi+IW, 8.60, xg-GW, 7.55, color=NC["feat"], lw=2.0)

    # ── sc [4] block ──────────────────────────────────────────────────────────
    y_sc = 5.10
    ax.add_patch(FancyBboxPatch((xi-IW, y_sc-0.50), 2*IW, 1.00,
                                boxstyle="round,pad=0.08", lw=2.2,
                                edgecolor=NC["static"], facecolor=NC["static"], alpha=0.85, zorder=3))
    ax.text(xi, y_sc+0.22, "sc", ha="center", va="center",
            fontsize=15, fontweight="bold", color="white", zorder=4)
    ax.text(xi, y_sc-0.20, "[4]  static context", ha="center", va="center",
            fontsize=8, fontweight="bold", color="white", zorder=4)

    for i, line in enumerate(["cum_TO_this/12  ·  cum_subs_this/30",
                               "cum_TO_opp/12   ·  cum_subs_opp/30"]):
        ax.text(xi, y_sc-0.70-i*0.34, line,
                ha="center", va="center", fontsize=7.5,
                fontweight="bold", color=NC["static"])
    ax.text(xi, y_sc-1.44, "pre-period cumulative history",
            ha="center", va="center", fontsize=7, color="#777", style="italic")

    # Arrow sc → Seed
    _marrow(ax, xi+IW, y_sc, xs-SW, 5.30, color=NC["static"], lw=1.8)

    # ── Coach embedding block ─────────────────────────────────────────────────
    y_emb = 2.20
    ax.add_patch(FancyBboxPatch((xi-IW, y_emb-0.50), 2*IW, 1.00,
                                boxstyle="round,pad=0.08", lw=2.2,
                                edgecolor=NC["emb"], facecolor=NC["emb"], alpha=0.85, zorder=3))
    ax.text(xi, y_emb+0.22, "Embedding(44→8)", ha="center", va="center",
            fontsize=9, fontweight="bold", color="white", zorder=4)
    ax.text(xi, y_emb-0.20, "emb  [B, 8]", ha="center", va="center",
            fontsize=8.5, color="white", zorder=4)
    ax.text(xi, y_emb+0.78, "coach_idx", ha="center", va="center",
            fontsize=8.5, color="#444",
            bbox=dict(fc="#f0f0f0", ec="#aaa", boxstyle="round,pad=0.22", lw=1.0))

    # Arrow emb → Seed
    _marrow(ax, xi+IW, y_emb, xs-SW, 4.00, color=NC["emb"], lw=1.6)

    # ── h₀ seed / Linear(12→64) block ────────────────────────────────────────
    # Wider box (2*SW=2.3), clear step-by-step text
    seed_y0, seed_h = 3.50, 3.20
    ax.add_patch(FancyBboxPatch((xs-SW, seed_y0), 2*SW, seed_h,
                                boxstyle="round,pad=0.08", lw=2.0,
                                edgecolor=NC["dense"], facecolor=NC["dense"], alpha=0.14, zorder=2))
    # Header bar inside seed block
    ax.add_patch(FancyBboxPatch((xs-SW+0.04, seed_y0+seed_h-0.52), 2*SW-0.08, 0.48,
                                boxstyle="round,pad=0.02", lw=0,
                                facecolor=NC["dense"], alpha=0.80, zorder=3))
    ax.text(xs, seed_y0+seed_h-0.27, "h₀  seed", ha="center", va="center",
            fontsize=11, fontweight="bold", color="white", zorder=4)
    # Step-by-step formula
    step_y = seed_y0 + seed_h - 0.85
    for dy, txt, fs, bold, col in [
        (0.00, "sc [4]  +  emb [8]",  9.0, False, "#444"),
        (0.52, "concat = [B, 12]",    9.0, True,  "#333"),
        (1.04, "Linear(12 → 64)",    10.0, True,  NC["dense"]),
        (1.56, "h₀  [B, 64]",        10.0, True,  NC["dense"]),
    ]:
        ax.text(xs, step_y-dy, txt, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=col, zorder=4)
        if dy < 1.56:   # small downward tick between steps
            ax.plot([xs, xs], [step_y-dy-0.12, step_y-dy-0.38],
                    color="#bbb", lw=1.2, zorder=3)

    # Arrow Seed → GRU (dashed h₀)
    ax.add_patch(FancyArrowPatch((xs+SW, 4.70), (xg-GW, 6.50),
                                 arrowstyle="-|>", mutation_scale=14,
                                 lw=1.8, ls="--", color=NC["dense"], alpha=0.9, zorder=2))
    mid_x = (xs+SW + xg-GW)/2
    mid_y = (4.70 + 6.50)/2
    ax.text(mid_x+0.10, mid_y+0.22, "h₀", ha="center", va="bottom",
            fontsize=9, color=NC["dense"], style="italic", fontweight="bold")

    # ── GRU ×1  (smaller box, clean layout) ──────────────────────────────────
    gru_y0, gru_h = 5.60, 2.60   # shorter box → more room above for recur arrow
    ax.add_patch(FancyBboxPatch((xg-GW, gru_y0), 2*GW, gru_h,
                                boxstyle="round,pad=0.08", lw=2.5,
                                edgecolor=NC["gru"], facecolor=NC["gru"], alpha=0.14, zorder=2))
    # 4 text lines inside GRU box
    gru_top = gru_y0 + gru_h
    ax.text(xg, gru_top-0.35, "GRU  ×1", ha="center", va="center",
            fontsize=13, fontweight="bold", color=NC["gru"], zorder=4)
    ax.text(xg, gru_top-0.80, "hidden = 64", ha="center", va="center",
            fontsize=9.5, color=NC["gru"], zorder=4)
    ax.text(xg, gru_top-1.18, "num_layers = 1", ha="center", va="center",
            fontsize=8.5, color=NC["gru"], zorder=4)
    ax.text(xg, gru_top-1.55, "dropout = 0.0", ha="center", va="center",
            fontsize=8.5, color=NC["gru"], zorder=4)

    # ── 6 output heads ───────────────────────────────────────────────────────
    head_y   = [9.00, 7.70, 6.40, 5.10, 3.80, 2.50]
    head_labs = ["H = 15 s  ·  TO",  "H = 15 s  ·  Sub",
                 "H = 60 s  ·  TO",  "H = 60 s  ·  Sub",
                 "H = 120 s ·  TO",  "H = 120 s ·  Sub"]
    gru_fan_y = gru_y0 + gru_h / 2   # fan emerges from GRU mid-right
    ax.text(xh+0.30, 9.65, "6 output heads\n3 horizons × {TO, Sub}",
            ha="center", va="center", fontsize=9, fontweight="bold", color=NC["out"])
    for hy, hl in zip(head_y, head_labs):
        _node(ax, xh, hy, "triangle", NC["out"], r=R*1.2)
        ax.plot([xg+GW, xh-0.24], [gru_fan_y, hy],
                color="#d9b3b3", lw=0.8, alpha=0.55, zorder=1)
        ax.text(xh+0.38, hy, hl, va="center", fontsize=9, color="#222")

    _arch_legend(ax, 0.3, 16.7, 0.28)
    ax.set_title("CoachGeneralGRU  (tofix_v2)",
                 fontsize=13, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


def fig_input_output_overview(out_path):
    """Features → model → targets: what goes in, what comes out."""
    fig, ax = plt.subplots(figsize=(18, 9))
    ax.set_xlim(0, 18); ax.set_ylim(0, 9); ax.axis("off")

    # ── local helpers ─────────────────────────────────────────────────────────
    def panel_box(x0, y0, w, h, color, alpha=0.07, lw=1.5):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.08",
                                    lw=lw, edgecolor=color, facecolor=color,
                                    alpha=alpha, zorder=1))

    def header_bar(x0, y0, w, h, title, color, fs=9.5):
        ax.add_patch(FancyBboxPatch((x0, y0+h-0.44), w, 0.42,
                                    boxstyle="round,pad=0.02", lw=0,
                                    facecolor=color, alpha=0.88, zorder=3))
        ax.text(x0+w/2, y0+h-0.22, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color="white", zorder=4)

    def hchips(x0, y0, w, h, labels, color):
        n, pad = len(labels), 0.12
        cw = (w - 2*pad) / n - 0.06
        ch = h - 2*pad
        for j, lbl in enumerate(labels):
            cx = x0 + pad + j*(cw+0.06)
            ax.add_patch(FancyBboxPatch((cx, y0+pad), cw, ch,
                                        boxstyle="round,pad=0.04", lw=1.2,
                                        edgecolor=color, facecolor="white", zorder=4))
            lines = lbl.split("\n")
            for k, line in enumerate(lines):
                ty = y0+pad+ch*0.50 if len(lines)==1 else y0+pad+ch*(0.70-k*0.38)
                ax.text(cx+cw/2, ty, line, ha="center", va="center",
                        fontsize=7.5, fontweight="bold" if k==0 else "normal",
                        color=color if k==0 else "#666", zorder=5)

    # ═══════════════════════════════════════════════════════════════════════════
    # LEFT: INPUT FEATURES  (x = 0.15 – 6.85)
    # ═══════════════════════════════════════════════════════════════════════════
    LP0, LP1 = 0.15, 6.85
    lpw = LP1 - LP0

    ax.add_patch(FancyBboxPatch((LP0, 0.44), lpw, 8.10,
                                boxstyle="round,pad=0.08", lw=2.0,
                                edgecolor="#aaa", facecolor="#f9f9f9", zorder=0))
    ax.text((LP0+LP1)/2, 8.76, "INPUT FEATURES",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#333")

    # Features input block (full left panel height — no static context)
    gx0, gx1 = LP0+0.15, LP1-0.15
    gw = gx1 - gx0
    GY0, GY1 = 0.55, 8.40

    panel_box(gx0, GY0, gw, GY1-GY0, NC["feat"], alpha=0.05, lw=1.5)
    header_bar(gx0, GY0, gw, GY1-GY0, "FEATURES INPUT",
               NC["feat"], fs=10.0)

    # TEMPORAL strip at top (inside features block)
    TY0, TY1 = 7.05, 8.28
    panel_box(gx0+0.12, TY0, gw-0.24, TY1-TY0, GREEN, alpha=0.09)
    header_bar(gx0+0.12, TY0, gw-0.24, TY1-TY0, "TEMPORAL  (2)", GREEN, fs=8.5)
    hchips(gx0+0.12, TY0, gw-0.24, TY1-TY0-0.46,
           ["time_in_period", "score_momentum  *"], GREEN)

    ax.plot([gx0+0.12, gx1-0.12], [6.97, 6.97], color="#ccc", lw=1.0, ls="--", zorder=3)

    # THIS TEAM | OPPONENT column backgrounds + headers
    col_mid = (gx0+gx1)/2
    COLY0, COLY1 = 0.72, 6.82
    col_h = COLY1 - COLY0
    this_w = col_mid - gx0 - 0.18
    opp_x0 = col_mid + 0.06
    opp_w  = gx1 - opp_x0 - 0.12

    panel_box(gx0+0.12, COLY0, this_w, col_h, NC["feat"], alpha=0.09)
    header_bar(gx0+0.12, COLY0, this_w, col_h, "THIS TEAM  (5)", NC["feat"], fs=8.0)

    ax.plot([col_mid, col_mid], [COLY0+0.08, COLY1-0.08],
            color="#ccc", lw=1.0, ls="--", zorder=3)

    panel_box(opp_x0, COLY0, opp_w, col_h, RED, alpha=0.09)
    header_bar(opp_x0, COLY0, opp_w, col_h, "OPPONENT  (4)", RED, fs=8.0)

    # Paired rows: same feature aligned across both columns (top → bottom)
    rows = [
        ("score",        "÷ 160",      "score_opp",  "÷ 160"),
        ("fouls",        "÷ 20",       "fouls_opp",  "÷ 20"),
        ("TO",           "÷ 6",        "TO_opp",     "÷ 6"),
        ("subs",         "÷ 15",       "subs_opp",   "÷ 15"),
        ("delta_score",  "signed diff", None,         None),
    ]
    n_rows   = len(rows)
    chip_top = COLY1 - 0.50
    chip_bot = COLY0 + 0.06
    row_gap  = 0.06
    row_h    = (chip_top - chip_bot - (n_rows-1)*row_gap) / n_rows

    t_cx0 = gx0 + 0.18 + 0.06
    t_cw  = col_mid - gx0 - 0.36
    o_cx0 = col_mid + 0.12
    o_cw  = gx1 - 0.18 - o_cx0

    for i, (t_name, t_note, o_name, o_note) in enumerate(rows):
        cy = chip_top - (i+1)*row_h - i*row_gap
        ax.add_patch(FancyBboxPatch((t_cx0, cy), t_cw, row_h,
                                    boxstyle="round,pad=0.04", lw=1.2,
                                    edgecolor=NC["feat"], facecolor="white", zorder=4))
        ax.text(t_cx0+t_cw/2, cy+row_h*0.67, t_name,
                ha="center", va="center", fontsize=8.5, fontweight="bold",
                color=NC["feat"], zorder=5)
        ax.text(t_cx0+t_cw/2, cy+row_h*0.27, t_note,
                ha="center", va="center", fontsize=7.0, color="#666", zorder=5)
        if o_name is not None:
            ax.add_patch(FancyBboxPatch((o_cx0, cy), o_cw, row_h,
                                        boxstyle="round,pad=0.04", lw=1.2,
                                        edgecolor=RED, facecolor="white", zorder=4))
            ax.text(o_cx0+o_cw/2, cy+row_h*0.67, o_name,
                    ha="center", va="center", fontsize=8.5, fontweight="bold",
                    color=RED, zorder=5)
            ax.text(o_cx0+o_cw/2, cy+row_h*0.27, o_note,
                    ha="center", va="center", fontsize=7.0, color="#666", zorder=5)
        else:
            ax.add_patch(FancyBboxPatch((o_cx0, cy), o_cw, row_h,
                                        boxstyle="round,pad=0.04", lw=1.0, ls="--",
                                        edgecolor="#ccc", facecolor="#f5f5f5", zorder=4))
            ax.text(o_cx0+o_cw/2, cy+row_h*0.50, "—",
                    ha="center", va="center", fontsize=10, color="#ccc", zorder=5)

    # ═══════════════════════════════════════════════════════════════════════════
    # CENTER: MODEL  (x = 7.20 – 10.80)
    # ═══════════════════════════════════════════════════════════════════════════
    MX0, MX1 = 7.20, 10.80
    MY0, MY1 = 3.20, 5.80
    mx, my  = (MX0+MX1)/2, (MY0+MY1)/2

    ax.add_patch(FancyBboxPatch((MX0, MY0), MX1-MX0, MY1-MY0,
                                boxstyle="round,pad=0.12", lw=2.5,
                                edgecolor=NC["gru"], facecolor=NC["gru"], alpha=0.13, zorder=2))
    ax.text(mx, my, "MODEL",
            ha="center", va="center", fontsize=20, fontweight="bold", color=NC["gru"], zorder=3)

    # Single arrow: features block → model
    _marrow(ax, LP1, GY0 + (GY1-GY0)/2, MX0, my, lw=1.5, color=NC["feat"])

    # Arrow: model → targets (no label)
    _marrow(ax, MX1, my, 11.15, my, lw=2.2, color=NC["gru"])

    # ═══════════════════════════════════════════════════════════════════════════
    # RIGHT: PREDICTION TARGETS  (x = 11.15 – 17.85)
    # ═══════════════════════════════════════════════════════════════════════════
    RP0, RP1 = 11.15, 17.85
    rpw = RP1 - RP0

    ax.add_patch(FancyBboxPatch((RP0, 0.44), rpw, 8.10,
                                boxstyle="round,pad=0.08", lw=2.0,
                                edgecolor="#aaa", facecolor="#f9f9f9", zorder=0))
    ax.text((RP0+RP1)/2, 8.76, "PREDICTION TARGETS",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#333")
    ax.text((RP0+RP1)/2, 8.40, "binary classification  ·  P(event occurs within H seconds)",
            ha="center", va="center", fontsize=8.5, color="#666", style="italic")

    # Single horizon group — full panel height
    hcol = "#1f77b4"
    hy0, hy1 = 0.55, 8.28
    hh = hy1 - hy0
    panel_box(RP0+0.15, hy0, rpw-0.30, hh, hcol, alpha=0.07)
    header_bar(RP0+0.15, hy0, rpw-0.30, hh,
               "H = 3 blocks  (15 s)", hcol, fs=10.5)

    for i, (ev, ev_col, y_label, desc) in enumerate([
        ("Timeout",       ORANGE, "y_TO   ∈ {0, 1}", "1  =  timeout within 15 s"),
        ("Substitution",  PURPLE, "y_sub  ∈ {0, 1}", "1  =  sub within 15 s"),
    ]):
        cw  = (rpw - 0.30) * 0.44
        cx  = RP0 + 0.15 + (rpw-0.30) * (i*0.5 + 0.25)
        cy0 = hy0 + 0.18
        ch  = hh - 0.65
        ax.add_patch(FancyBboxPatch((cx-cw/2, cy0), cw, ch,
                                    boxstyle="round,pad=0.06", lw=1.5,
                                    edgecolor=ev_col, facecolor="white", zorder=3))
        ax.text(cx, cy0+ch*0.72, ev,
                ha="center", va="center", fontsize=15, fontweight="bold",
                color=ev_col, zorder=4)
        ax.text(cx, cy0+ch*0.50, y_label,
                ha="center", va="center", fontsize=12, fontweight="bold",
                color="#333", zorder=4)
        ax.text(cx, cy0+ch*0.32, desc,
                ha="center", va="center", fontsize=9.5, color="#777", zorder=4)

    ax.text(9.00, 0.22,
            "* score_momentum = delta_score[t] − delta_score[t−6],  derived on-the-fly, not stored in tensor",
            ha="center", va="center", fontsize=7.5, color="#888", style="italic")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


def fig_training_flow_updated(out_path):
    fig, ax = plt.subplots(figsize=(16, 9)); ax.axis("off")

    def bbox(x, y, w, h, title, body, c, fst=10, fsb=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03",
                                    lw=1.8, edgecolor=c, facecolor=c, alpha=0.16))
        ax.text(x+w/2, y+h-0.16, title, ha="center", va="top", fontsize=fst, fontweight="bold")
        if body:
            ax.text(x+w/2, y+h-0.50, body, ha="center", va="top", fontsize=fsb, color="#222")

    bbox(0.3, 6.1, 3.5, 1.9, "Pooled data",
         "3 seasons · 3690 games\nALL 30 teams\ngame_results_multi4/", ORANGE)
    bbox(4.2, 6.1, 3.0, 1.9, "Per game",
         "home & away\ncoach_idx\n(game_meta.json)", BLUE)
    bbox(7.8, 6.1, 3.3, 1.9, "Coach embedding",
         "nn.Embedding(44, 8)\nfollows COACH (not team)\nidx from coach_index.json", PURPLE)
    _marrow(ax, 3.8, 7.05, 4.2, 7.05)
    _marrow(ax, 7.2, 7.05, 7.8, 7.05)

    bbox(11.6, 6.1, 4.0, 1.9, "GRU seed h₀",
         "concat(static_ctx[4], emb[8])\nLinear(12→64) → h₀\n"
         "static_ctx: pre-period cum\nTOs + subs (this + opp)", GREEN)
    _marrow(ax, 11.1, 7.05, 11.6, 7.05)

    bbox(0.3, 3.1, 3.4, 2.1, "GRU ×1",
         "hidden=64  ·  num_layers=1\ndropout=0.0\n143 blocks / quarter\nshared backbone", ORANGE)
    bbox(4.1, 3.1, 3.4, 2.1, "6 heads",
         "H = 15 / 60 / 120 s\n× {TO, Sub}\nprimary = H=60 s\nLinear(64→2) each", GREEN)
    bbox(7.9, 3.1, 3.5, 2.1, "MultiHorizonLoss",
         "focal CE\nγ_TO=1.29  ·  γ_sub=1.35\nweights 0.2/0.5/0.3\nto_task_w=2.83", BROWN)
    bbox(11.8, 3.1, 3.7, 2.1, "Optimise",
         "Adam  lr=0.00230\ngradient clip=5  ·  ES=25\nReduceLROnPlateau ×0.5\nstop on real focal CE", GREY)

    _marrow(ax, 13.6, 6.1, 2.0, 5.2)
    _marrow(ax, 3.7, 4.15, 4.1, 4.15)
    _marrow(ax, 7.5, 4.15, 7.9, 4.15)
    _marrow(ax, 11.4, 4.15, 11.8, 4.15)

    ax.text(7.9, 2.50,
            "One independent model per quarter (Q1-Q4).  h_carry at inference: h₀ = 0.5·h_ctx + 0.5·h_{prev Q}.",
            ha="center", va="top", fontsize=9, style="italic", color="#333",
            bbox=dict(fc="#f4f4f4", ec="#ccc", boxstyle="round,pad=0.5"))
    ax.text(7.9, 1.72,
            "No log_vars.  Early-stop on real focal CE (loss_to + loss_sub) — not on the homoscedastic total.",
            ha="center", va="top", fontsize=8.5, color="#a00")

    ax.set_xlim(0, 15.8); ax.set_ylim(0.8, 8.6)
    ax.set_title("CoachGeneralGRU — training pipeline  (tofix_v2)\n"
                 "GRU ×1  ·  dropout=0.0  ·  static_ctx=[4]  ·  fixed task weights  ·  n_coaches=44",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


def write_model_readme():
    txt = """# Model — CoachGeneralGRU architecture (tofix_v2)

## 01 `01_architecture.png`  *(generated)*
Updated node-and-edge diagram. Input is a **single labelled node xₜ [11]** with the feature
list beside it (avoids the messy fan of 11 individual circles).

Changes vs the old 06_architecture/ diagram:
- GRU **×1** (not ×2), dropout **0.0** (not 0.2)
- **11 input features** (not 5), static_ctx **[4]** (not [2])
- n_coaches **44** (not 42), seed **Linear(12→64)** (not 10→64)

## 02 `02_training_flow.png`  *(generated)*
Corrected training pipeline: GRU ×1, dropout 0.0, no log_vars, to_task_weight=2.83,
static_ctx=[4], n_coaches=44, early-stop on real focal CE.
"""
    with open(os.path.join(DIR_MODEL, "README.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("  [gen ] Model/README.md")


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING SECTION
# ═══════════════════════════════════════════════════════════════════════════════

def fig_training_history(period_idx, out_path):
    h = load_history(RUN_NAME, period_idx)
    if h is None:
        print(f"  [skip] no history for {RUN_NAME} period {period_idx}"); return
    epochs = np.arange(1, len(h["train_real"])+1)
    q = QUARTERS[period_idx]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"CoachGeneralGRU — training history  {q}  (run: {RUN_NAME})",
                 fontsize=14, fontweight="bold")

    # Panel 1: Loss
    ax = axes[0, 0]
    ax.plot(epochs, h["train_real"], color=BLUE,   lw=1.8, label="train focal CE")
    ax.plot(epochs, h["val_real"],   color=ORANGE, lw=2.0, label="val focal CE (early-stop)")
    best_ep = int(np.argmin(h["val_real"]))+1
    ax.axvline(best_ep, color="green", lw=1.2, ls="--", alpha=0.8, label=f"best val  ep{best_ep}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Focal CE loss")
    ax.set_title("Loss curves"); ax.legend(fontsize=9); ax.grid(True, ls=":", alpha=0.4)

    # Panel 2: F1
    ax = axes[0, 1]
    ax.plot(epochs, h["to_f1"],  color=ORANGE, lw=2.0, label="TO F1")
    ax.plot(epochs, h["sub_f1"], color=PURPLE, lw=2.0, label="Sub F1")
    ax.axhline(max(h["to_f1"]),  color=ORANGE, lw=1.0, ls="--", alpha=0.7,
               label=f"peak TO F1={max(h['to_f1']):.4f}")
    ax.axhline(max(h["sub_f1"]), color=PURPLE, lw=1.0, ls="--", alpha=0.7,
               label=f"peak Sub F1={max(h['sub_f1']):.4f}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("F1")
    ax.set_title("F1 scores (H=60 s primary head)")
    ax.legend(fontsize=9); ax.grid(True, ls=":", alpha=0.4)

    # Panel 3: Precision — TO and Sub
    ax = axes[1, 0]
    ax.plot(epochs, h["to_prec"],  color=ORANGE, lw=2.0, label="TO precision")
    ax.plot(epochs, h["sub_prec"], color=PURPLE, lw=2.0, label="Sub precision")
    to_floor  = min(h["to_prec"])
    sub_floor = min(h["sub_prec"])
    ax.axhline(to_floor,  color=ORANGE, lw=1.0, ls=":", alpha=0.6,
               label=f"TO floor ≈{to_floor:.4f}  (positive rate)")
    ax.axhline(sub_floor, color=PURPLE, lw=1.0, ls=":", alpha=0.6,
               label=f"Sub floor ≈{sub_floor:.4f}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Precision")
    ax.set_title("Precision — TO vs Sub\n(floor ≈ positive rate; above floor = model discriminates)")
    ax.legend(fontsize=8.5); ax.grid(True, ls=":", alpha=0.4)
    ax.set_ylim(0, min(1.05, max(max(h["to_prec"]), max(h["sub_prec"]))*1.15))

    # Panel 4: LR
    ax = axes[1, 1]
    ax.semilogy(epochs, h["lr"], color=GREY, lw=2.0)
    for i in range(1, len(h["lr"])):
        if h["lr"][i] < h["lr"][i-1]:
            ax.axvline(i+1, color=GREEN, lw=1.3, ls="--", alpha=0.8)
            ax.text(i+1.3, h["lr"][i]*1.05, f"×0.5 ep{i+1}", fontsize=8, color=GREEN)
    ax.set_xlabel("Epoch"); ax.set_ylabel("LR (log scale)")
    ax.set_title("Learning rate schedule (ReduceLROnPlateau)")
    ax.grid(True, ls=":", alpha=0.4, which="both")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


def fig_run_comparison(out_path):
    to_f1s  = {r: [] for r in ALL_RUNS}
    sub_f1s = {r: [] for r in ALL_RUNS}
    for run in ALL_RUNS:
        for p in range(4):
            h = load_history(run, p)
            to_f1s[run].append(max(h["to_f1"])  if h else float("nan"))
            sub_f1s[run].append(max(h["sub_f1"]) if h else float("nan"))

    n_runs=len(ALL_RUNS); n_q=4; x=np.arange(n_q)
    bar_w=0.80/n_runs; colors=plt.cm.tab10(np.linspace(0,0.9,n_runs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6.5))
    fig.suptitle("TO F1 and Sub F1 across all runs — peak val per quarter",
                 fontsize=13, fontweight="bold")
    for ax, data, title in [(ax1,to_f1s,"Timeout F1"),(ax2,sub_f1s,"Substitution F1")]:
        for i, (run, label, c) in enumerate(zip(ALL_RUNS, RUN_LABELS, colors)):
            offset=(i-n_runs/2+0.5)*bar_w
            bars=ax.bar(x+offset, data[run], bar_w, color=c, label=label,
                        alpha=0.85, edgecolor="#333", lw=0.5)
            for bar,v in zip(bars, data[run]):
                if not np.isnan(v):
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                            f"{v:.3f}", ha="center", va="bottom", fontsize=5.5, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(QUARTERS, fontsize=11)
        ax.set_ylabel(title, fontsize=11); ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=8.5, loc="upper left", ncol=2)
        ax.grid(True, ls=":", alpha=0.4, axis="y")
        c_v2=colors[ALL_RUNS.index("tofix_v2")]
        ax.text(0.98,0.02,"★ tofix_v2 = current best", transform=ax.transAxes,
                ha="right",va="bottom",fontsize=9,color=c_v2,
                bbox=dict(fc="white",ec=c_v2,boxstyle="round,pad=0.3"))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


def write_training_readme():
    rows = []
    for p in range(4):
        h = load_history(RUN_NAME, p)
        if h:
            rows.append((QUARTERS[p], max(h["to_f1"]), max(h["sub_f1"]),
                         max(h["to_prec"]), max(h["sub_prec"]), len(h["train_real"])))

    table = "| Q | TO F1 | Sub F1 | TO prec | Sub prec | Epochs |\n|---|-------|--------|---------|----------|--------|\n"
    for q,tf,sf,tp,sp,ep in rows:
        table += f"| {q} | {tf:.4f} | {sf:.4f} | {tp:.4f} | {sp:.4f} | {ep} |\n"

    txt = f"""# Training — CoachGeneralGRU (tofix_v2)

## Peak metrics
{table}

## 01-04 `01_training_Q*.png`
4-panel dashboard: loss curves, F1, **TO+Sub precision** (both heads), LR schedule.
Panel 3 shows the precision floor phenomenon: TO precision begins near the positive-rate
floor (~0.10) meaning the model predicted every block as positive; tofix_v2 pushes it
above the floor in all quarters. Sub precision stays ~0.40-0.45 throughout (well above its
floor of ~0.28), showing the model discriminates subs meaningfully from early training.

## 05 `05_run_comparison.png`
Grouped bar chart of peak TO F1 and Sub F1 across all 7 runs for Q1-Q4.
"""
    with open(os.path.join(DIR_TRAIN, "README.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("  [gen ] Training/README.md")


# ═══════════════════════════════════════════════════════════════════════════════
# RESULTS SECTION  (inference required for 3, 4, 6)
# ═══════════════════════════════════════════════════════════════════════════════

# ── 1. Event-timing histogram ─────────────────────────────────────────────────
def fig_event_timing(out_path):
    """Per-block histogram of TO and Sub events across Q1-Q4, from the tensor only."""
    tensor_path = os.path.join(MULTI_RES, "season_data.pt")
    mask_path   = os.path.join(MULTI_RES, "season_mask.pt")
    if not os.path.exists(tensor_path):
        print("  [skip] tensor not found"); return

    tensor = torch.load(tensor_path, weights_only=True).float()
    mask   = torch.load(mask_path,   weights_only=True).bool()
    n_g, n_t, n_p, B, n_f = tensor.shape
    S = B - 1   # 143 blocks

    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey="row")
    fig.suptitle("Event-timing distribution — when do coaches act within a quarter?\n"
                 "Per-block event frequency (across ALL games in the 3-season pool)",
                 fontsize=14, fontweight="bold")

    for p in range(4):
        data_p = tensor[:, :, p, :, :].reshape(-1, B, n_f)  # [N, B, F]
        mask_p = mask[:, :, p, :].reshape(-1, B).bool()      # [N, B]

        raw_to  = (data_p[:, :, 2] * TO_MAX).round().long()     # [N, B]
        raw_sub = (data_p[:, :, 3] * SUBS_MAX).round().long()   # [N, B]

        # Events at block b = (raw[b] - raw[b-1]) > 0
        to_events  = ((raw_to[:, 1:]  - raw_to[:, :-1])  > 0) & mask_p[:, 1:]   # [N, S]
        sub_events = ((raw_sub[:, 1:] - raw_sub[:, :-1]) > 0) & mask_p[:, 1:]

        to_counts  = to_events.sum(0).float().numpy()    # [S]
        sub_counts = sub_events.sum(0).float().numpy()   # [S]
        t_s = np.arange(S) * 5   # seconds

        ax_to  = axes[0, p]
        ax_sub = axes[1, p]

        # Smooth with a window-3 moving average for cleaner appearance
        def smooth(x, w=5):
            return np.convolve(x, np.ones(w)/w, mode="same")

        ax_to.fill_between(t_s, smooth(to_counts),   alpha=0.55, color=ORANGE)
        ax_to.plot(t_s, smooth(to_counts),            color=ORANGE, lw=1.5)
        ax_sub.fill_between(t_s, smooth(sub_counts), alpha=0.55, color=PURPLE)
        ax_sub.plot(t_s, smooth(sub_counts),          color=PURPLE, lw=1.5)

        for ax in [ax_to, ax_sub]:
            ax.set_xlabel("Time in quarter (s)", fontsize=9)
            ax.set_xlim(0, S*5)
            ax.grid(True, ls=":", alpha=0.35)

        ax_to.set_title(f"{QUARTERS[p]}", fontsize=12, fontweight="bold")
        if p == 0:
            axes[0, 0].set_ylabel("Timeout events  (count)", fontsize=10)
            axes[1, 0].set_ylabel("Substitution events  (count)", fontsize=10)

    # Shared legend
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=ORANGE, label="Timeout"),
               Patch(facecolor=PURPLE, label="Substitution")]
    fig.legend(handles=handles, fontsize=10, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


# ── Shared inference helper ───────────────────────────────────────────────────
def _run_val_inference_q1(run_name=RUN_NAME):
    """Forward-only pass over the Q1 val split. Returns per-coach stats + embeddings."""
    print(f"  [infer] loading Q1 {run_name} model…")
    model, ds, vidx, device = load_trained_coach_general(
        MULTI_RES, 0, horizons=HORIZONS, emb_dim=8, hidden_size=64,
        num_layers=1, dropout=0.0, train_split=0.8,
        output_dir=OUTPUTS, run_name=run_name,
    )
    _, idx_to_name, _ = load_coach_index(MULTI_RES)
    pidx = model.primary_idx

    per     = {}          # coach_idx -> [to_TP,to_FP,to_FN, sub_TP,sub_FP,sub_FN]
    present = set()

    with torch.inference_mode():
        for oi in vidx:
            x, sc, cidx, to_t, sub_t, ymask, length, _ = ds[oi]
            c = int(cidx.item()); present.add(c)
            to_ll, sub_ll, _ = model(
                x.unsqueeze(0).to(device).float(),
                torch.tensor([length]),
                sc.unsqueeze(0).to(device).float(),
                cidx.unsqueeze(0).to(device),
            )
            L = int(length.item())
            to_p  = F.softmax(to_ll[pidx],  -1)[0, :L, 1].cpu().numpy()
            sub_p = F.softmax(sub_ll[pidx], -1)[0, :L, 1].cpu().numpy()
            to_y  = to_t[:L, pidx].numpy()
            sub_y = sub_t[:L, pidx].numpy()
            rec = per.setdefault(c, [0]*6)
            for k, (p_arr, y_arr) in enumerate([(to_p, to_y), (sub_p, sub_y)]):
                pred = p_arr > 0.5
                rec[k*3+0] += int((pred & (y_arr == 1)).sum())
                rec[k*3+1] += int((pred & (y_arr == 0)).sum())
                rec[k*3+2] += int((~pred & (y_arr == 1)).sum())

    emb = model.coach_emb.weight.detach().cpu().numpy()   # [44, 8]
    print(f"  [infer] Q1 done: {len(vidx)} val seqs | {len(present)} coaches present")
    return dict(per=per, emb=emb, idx_to_name=idx_to_name, present=present)


# ── 3. Coach embedding PCA ────────────────────────────────────────────────────
def _pca2(X):
    """Numpy SVD-based PCA to 2 components. Returns (proj [N,2], var_ratio [2])."""
    Xc = X - X.mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ Vt[:2].T
    var_ratio = (S[:2]**2) / (S**2).sum()
    return proj, var_ratio


def fig_embedding_pca(res, out_path):
    """2-D PCA scatter of the 44-coach learned embedding (Q1 tofix_v2 model)."""
    present = sorted(c for c in res["present"] if c != 0)
    emb_mat = res["emb"][present]   # [K, 8]

    proj, var_ratio = _pca2(emb_mat)   # [K, 2], [2]

    fig, ax = plt.subplots(figsize=(13, 9))
    ax.scatter(proj[:, 0], proj[:, 1], s=70, c=PURPLE,
               edgecolor="#333", alpha=0.85, zorder=3)

    # Annotate each point with the coach name
    for (px, py), idx in zip(proj, present):
        name = res["idx_to_name"].get(idx, str(idx))
        ax.annotate(name, (px, py), fontsize=8.0, xytext=(5, 4),
                    textcoords="offset points", color="#111")

    ax.set_xlabel(f"PC 1  ({var_ratio[0]*100:.1f}% variance)", fontsize=11)
    ax.set_ylabel(f"PC 2  ({var_ratio[1]*100:.1f}% variance)", fontsize=11)
    ax.set_title(
        f"Learned coach-embedding space — Q1 model  (tofix_v2)\n"
        f"PCA of nn.Embedding(44→8)  ·  {len(present)} coaches present in val set\n"
        "proximity ≈ the model learnt similar timeout / substitution dynamics for those coaches",
        fontsize=12, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.4)

    # Explained variance bar inset
    axins = ax.inset_axes([0.78, 0.04, 0.20, 0.18])
    axins.bar([1, 2], var_ratio[:2]*100, color=[PURPLE, "#b07aa1"], edgecolor="#333", lw=0.8)
    axins.set_xticks([1, 2]); axins.set_xticklabels(["PC1", "PC2"], fontsize=7)
    axins.set_ylabel("% var", fontsize=7); axins.tick_params(labelsize=7)
    axins.set_title("Variance\nexplained", fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


# ── 4. Per-coach F1 bar chart ─────────────────────────────────────────────────
def fig_per_coach_f1(res, out_path, min_pos=8, top=22):
    """Horizontal bar chart of per-coach TO and Sub F1 on the Q1 val split."""
    rows = []
    for c, r in res["per"].items():
        if c == 0: continue
        to_TP, to_FP, to_FN, sub_TP, sub_FP, sub_FN = r
        def _f1(tp, fp, fn):
            pr = tp/(tp+fp+1e-9); rc = tp/(tp+fn+1e-9)
            return 2*pr*rc/(pr+rc+1e-9), tp+fn
        to_f1,  to_pos  = _f1(to_TP,  to_FP,  to_FN)
        sub_f1, sub_pos = _f1(sub_TP, sub_FP, sub_FN)
        if sub_pos >= min_pos:
            rows.append((res["idx_to_name"].get(c, str(c)), to_f1, sub_f1, sub_pos))

    rows.sort(key=lambda t: t[2], reverse=True)   # sort by Sub F1
    rows = rows[:top]
    names   = [r[0] for r in rows]
    to_f1s  = [r[1] for r in rows]
    sub_f1s = [r[2] for r in rows]

    y = np.arange(len(rows)); bh = 0.38
    fig, ax = plt.subplots(figsize=(12, max(5.5, 0.48*len(rows)+2)))
    ax.barh(y+bh/2, sub_f1s, bh, color=PURPLE, edgecolor="#333", lw=0.7, label="Sub F1")
    ax.barh(y-bh/2, to_f1s,  bh, color=ORANGE, edgecolor="#333", lw=0.7, label="TO F1")

    # Value labels
    for i, (tf, sf) in enumerate(zip(to_f1s, sub_f1s)):
        if tf > 0.01:
            ax.text(tf+0.005, i-bh/2, f"{tf:.2f}", va="center", fontsize=7.5, color=ORANGE)
        if sf > 0.01:
            ax.text(sf+0.005, i+bh/2, f"{sf:.2f}", va="center", fontsize=7.5, color=PURPLE)

    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("F1  (H=60 s primary head, val set, threshold=0.5)", fontsize=11)
    ax.set_xlim(0, 1.08)
    ax.set_title(f"Per-coach performance — Q1 model  (tofix_v2,  {len(rows)} coaches)\n"
                 "one general model trained on ALL coaches — bars show individual generalisation",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, ls=":", alpha=0.4, axis="x")
    ax.axvline(0.5, color="#aaa", lw=0.8, ls="--")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}")


# ── 6. Full-game prediction for one val game ──────────────────────────────────
def fig_game_prediction(out_path, run_name=RUN_NAME):
    """One game from the val set — both urgency curves for all 4 quarters side by side.
    Layout: 2 rows (TO / Sub) × 4 columns (Q1-Q4).
    Selects the first val game that has >= 2 TO events in Q1."""
    device = torch.device("cpu")

    # ── Load all 4 period models + datasets ──────────────────────────────────
    print(f"  [infer] loading 4 quarter models ({run_name})…")
    models, datasets, val_idxs = {}, {}, {}
    for p in range(4):
        m, ds, vidx, dev = load_trained_coach_general(
            MULTI_RES, p, horizons=HORIZONS, emb_dim=8, hidden_size=64,
            num_layers=1, dropout=0.0, train_split=0.8,
            output_dir=OUTPUTS, run_name=run_name, device=device,
        )
        models[p], datasets[p], val_idxs[p] = m, ds, vidx

    _, idx_to_name, _ = load_coach_index(MULTI_RES)

    # ── Select a game: first Q1 val game with >= 2 TO events ─────────────────
    chosen_key = None
    chosen_q1_idx = None
    for vi in val_idxs[0]:
        raw_to = (datasets[0].data[vi, :, 2].float() * TO_MAX).round().long()
        n_to = int(((raw_to[1:] - raw_to[:-1]) > 0).sum())
        if n_to >= 2:
            chosen_key = datasets[0].game_keys[vi]
            chosen_q1_idx = vi
            print(f"  [game] selected: {chosen_key}  ({n_to} TOs in Q1)")
            break
    if chosen_key is None:
        chosen_key     = datasets[0].game_keys[val_idxs[0][0]]
        chosen_q1_idx  = val_idxs[0][0]
        print(f"  [game] fallback: {chosen_key}")

    base_name, team_slot = chosen_key.rsplit("_team_", 1)

    # ── Build figure: 2 rows × 4 cols ────────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(22, 8), sharey="row")

    pidx  = models[0].primary_idx
    ph    = HORIZONS[pidx]          # 12 blocks = 60 s

    coach_name = "?"
    for p in range(4):
        ds = datasets[p]
        # Find this game in period p's dataset
        try:
            seq_idx = ds.game_keys.index(chosen_key)
        except ValueError:
            for ax in (axes[0, p], axes[1, p]):
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=12, color="#aaa")
            axes[0, p].set_title(f"{QUARTERS[p]}", fontsize=12, fontweight="bold")
            continue

        x, sc, cidx, to_tgt, sub_tgt, ymask, length, _ = ds[seq_idx]
        L = int(length.item())
        ts = np.arange(L) * 5

        # Coach name
        if p == 0:
            coach_name = idx_to_name.get(int(cidx.item()), "unknown")

        # Inference
        with torch.inference_mode():
            to_ll, sub_ll, _ = models[p](
                x.unsqueeze(0).float(),
                torch.tensor([length]),
                sc.unsqueeze(0).float(),
                cidx.unsqueeze(0),
            )

        # Probabilities (primary head)
        to_p  = F.softmax(to_ll[pidx],  -1)[0, :L, 1].cpu().numpy()
        sub_p = F.softmax(sub_ll[pidx], -1)[0, :L, 1].cpu().numpy()
        # Horizon band (H=15s to H=120s)
        to_lo  = F.softmax(to_ll[0],  -1)[0, :L, 1].cpu().numpy()
        to_hi  = F.softmax(to_ll[-1], -1)[0, :L, 1].cpu().numpy()
        sub_lo = F.softmax(sub_ll[0],  -1)[0, :L, 1].cpu().numpy()
        sub_hi = F.softmax(sub_ll[-1], -1)[0, :L, 1].cpu().numpy()

        # Actual events
        raw_to  = (ds.data[seq_idx, :, 2].float() * TO_MAX).round().long().numpy()
        raw_sub = (ds.data[seq_idx, :, 3].float() * SUBS_MAX).round().long().numpy()
        to_evts  = np.where(np.diff(raw_to[:L+1],  prepend=raw_to[0])[:L]  > 0)[0]
        sub_evts = np.where(np.diff(raw_sub[:L+1], prepend=raw_sub[0])[:L] > 0)[0]

        for row, (probs, lo, hi, evts, ev_color, label) in enumerate([
            (to_p,  to_lo,  to_hi,  to_evts,  ORANGE, f"P(TO in {ph*5}s)"),
            (sub_p, sub_lo, sub_hi, sub_evts, PURPLE, f"P(Sub in {ph*5}s)"),
        ]):
            ax = axes[row, p]
            # Band between short and long horizons
            ax.fill_between(ts, np.minimum(lo, hi), np.maximum(lo, hi),
                            alpha=0.12, color=ev_color,
                            label=f"{HORIZONS[0]*5}–{HORIZONS[-1]*5}s band")
            # Primary urgency
            ax.fill_between(ts, probs, alpha=0.18, color=ev_color)
            ax.plot(ts, probs, color=ev_color, lw=1.8, label=label)
            # Actual events
            for b in evts:
                if b < L:
                    ax.axvline(b*5, color=ev_color, lw=2.0, ls="--", alpha=0.85)
            ax.plot([], [], color=ev_color, lw=2, ls="--",
                    label=f"actual {'TO' if row==0 else 'Sub'}")
            # Threshold line
            ax.axhline(0.5, color="#888", lw=0.9, ls=":", alpha=0.7)
            ax.set_ylim(-0.05, 1.12); ax.set_xlim(0, 720)
            ax.grid(True, ls=":", alpha=0.3)
            ax.legend(fontsize=7.5, framealpha=0.85, loc="upper left")
            ax.set_xlabel("Time in quarter (s)", fontsize=9)
            if p == 0:
                ax.set_ylabel("Timeout urgency" if row==0 else "Sub urgency", fontsize=10)

        axes[0, p].set_title(f"{QUARTERS[p]}", fontsize=12, fontweight="bold")

    # Shared title
    game_label = base_name.replace("_", " ").replace(".0", "")
    fig.suptitle(
        f"CoachGeneralGRU prediction — val game: {game_label}  (team {team_slot}  ·  coach: {coach_name})\n"
        f"run: {run_name}  ·  primary H={ph*5}s  ·  dashed vertical = actual event  ·  shaded band = H=15–120s spread",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  [gen ] {os.path.basename(out_path)}  ({game_label})")


def write_results_readme(res_q1=None):
    coach_count = len([c for c in res_q1["present"] if c != 0]) if res_q1 else "?"
    txt = f"""# Results — CoachGeneral (tofix_v2, inference only)

All four plots below are generated from the **saved tofix_v2 weights** with no retraining.

## 01 `01_event_timing.png`  *(data only, no inference)*
Per-block event frequency histogram for TO and Sub across all 4 quarters.
Built directly from the tensor — shows WHEN coaches tend to act during a quarter.
Top row = timeouts, bottom row = substitutions, one column per quarter.
Read the x-axis as "seconds into the quarter". Reveals:
- **Sub activity** peaks early and late in each quarter (lineup sets and lineup adjustments).
- **Timeout pressure** builds from ~mid-quarter onward; largest spike in Q4.

## 02 `02_embedding_pca.png`  *(Q1 model)*
2-D PCA scatter of the 44-coach learned embedding table.
Each point = one NBA coach; **proximity ≈ the model learnt similar timeout/sub dynamics for them**.
A random blob at initialisation; the spread you see here was created entirely by game data.
PC1 + PC2 explains {100 if res_q1 is None else "see plot"}% of the 8-D variance.
Coaches present in the Q1 val set: **{coach_count}**.
A useless embedding would cluster near origin — the separation shows structure.

## 03 `03_per_coach_f1.png`  *(Q1 model)*
Horizontal bar chart of individual TO F1 (orange) and Sub F1 (purple) per coach,
sorted by Sub F1 (descending). Threshold fixed at 0.5; primary head (H=60 s) only.
Shows that the single general model generalises across the whole league, not just one team.
Coaches with fewer sequences have noisier bars (small val sample).

## 04 `04_game_prediction.png`  *(all 4 quarter models)*
Full-game prediction for **one held-out validation game** across all 4 quarters.
Layout: 2 rows (TO / Sub) × 4 columns (Q1-Q4); each panel shows:
- **Solid curve**: P(event in next 60 s) from the primary head
- **Shaded band**: spread between the H=15 s and H=120 s heads (model uncertainty)
- **Dashed vertical lines**: actual TO or Sub events in the real game
- **Horizontal dotted**: 0.5 classification threshold
A spike in the urgency curve before a vertical event line = correct anticipation.
"""
    with open(os.path.join(DIR_RESULTS, "README.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("  [gen ] Results/README.md")


def write_cgpres_readme():
    txt = """# CoachGeneral — Presentation

Self-contained folder for the **CoachGeneralGRU** model (Phase 2, run tofix_v2).
Rebuilt by `build_coach_general_presentation.py` (re-runnable at any time).

## Structure
| Folder | Contents |
|--------|----------|
| `Data/` | Tensor structure (10 features), full feature table, positive rates per quarter |
| `Model/` | Updated architecture (11 inputs, 1 GRU layer) + corrected training-flow |
| `Training/` | tofix_v2 curves (TO+Sub precision), cross-run comparison |
| `Results/` | Event timing, embedding PCA, per-coach F1, full-game prediction |

## At a glance (tofix_v2)
- Arch: CoachGeneralGRU · hidden=64 · **layers=1** · emb_dim=8 · n_coaches=44
- Input: 11 per-block features (5 this-team + 4 opponent + 2 temporal) + static_ctx[4]
- Loss: focal CE · γ_TO=1.29 · γ_sub=1.35 · to_task_weight=2.83 · no log_vars
- Data: 3 seasons · ALL 30 teams · game_results_multi4/

## Peak metrics (val, H=60 s)
| Q | TO F1 | Sub F1 | Notes |
|---|-------|--------|-------|
| Q1 | 0.2154 | 0.6222 | |
| Q2 | 0.2025 | 0.6363 | Sub record |
| Q3 | 0.2065 | 0.6017 | Sub record; Q3 TO prec broke floor (0.103→0.113) |
| Q4 | 0.3063 | 0.5787 | Highest TO F1; TO prec 0.182 |
"""
    with open(os.path.join(CGPRES, "README.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("  [gen ] CoachGeneral/README.md")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n=== build_coach_general_presentation ===\n")
    make_dirs()

    print("\n--- Data ---")
    copy_data_plots()
    fig_tensor_structure(os.path.join(DIR_DATA, "03_tensor_structure.png"))
    fig_feature_overview(os.path.join(DIR_DATA, "04_feature_overview.png"))
    fig_positive_rates_by_quarter(os.path.join(DIR_DATA, "05_positive_rates_by_quarter.png"))
    write_data_readme()

    print("\n--- Model ---")
    fig_arch_coach_general_updated(os.path.join(DIR_MODEL, "01_architecture.png"))
    fig_training_flow_updated(os.path.join(DIR_MODEL, "02_training_flow.png"))
    fig_input_output_overview(os.path.join(DIR_MODEL, "03_input_output.png"))
    write_model_readme()

    print("\n--- Training ---")
    for p in range(4):
        fig_training_history(p, os.path.join(DIR_TRAIN, f"0{p+1}_training_{QUARTERS[p]}.png"))
    fig_run_comparison(os.path.join(DIR_TRAIN, "05_run_comparison.png"))
    write_training_readme()

    print("\n--- Results ---")
    fig_event_timing(os.path.join(DIR_RESULTS, "01_event_timing.png"))
    res_q1 = _run_val_inference_q1()
    fig_embedding_pca(res_q1, os.path.join(DIR_RESULTS, "02_embedding_pca.png"))
    fig_per_coach_f1(res_q1, os.path.join(DIR_RESULTS, "03_per_coach_f1.png"))
    fig_game_prediction(os.path.join(DIR_RESULTS, "04_game_prediction.png"))
    write_results_readme(res_q1)

    print("\n--- Root README ---")
    write_cgpres_readme()
    print(f"\nDone ->  {os.path.relpath(CGPRES, ROOT)}/")


if __name__ == "__main__":
    main()
