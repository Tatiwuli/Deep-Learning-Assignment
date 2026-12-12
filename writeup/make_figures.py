"""Figures for the write-up. Run from the repo root: python -m writeup.make_figures (needs matplotlib).

The two DPO training curves (3_logprobs.png and 4_dpo_loss.png) are not made here."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = "writeup/figures/"
BLUE, ORANGE, INK, MUTED, GRID, GRAY = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#c9c9c9"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12, "text.color": INK,
    "axes.edgecolor": GRAY, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "figure.facecolor": "white"})

def title(ax, t): ax.set_title(t, loc="left", fontsize=14, fontweight="bold", color=INK, pad=14)
def save(f, n): f.savefig(OUT + n, bbox_inches="tight", pad_inches=0.25); plt.close(f)

def box(ax, x, y, w, h, text, fc="#f3f7fd", ec=BLUE, size=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=1.5))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=size, linespacing=1.45)

def arrow(ax, a, b): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5))

# 1. Pipeline
f, ax = plt.subplots(figsize=(10, 3)); ax.set_xlim(0, 12.4); ax.set_ylim(0, 3.2); ax.axis("off")
for i, (t, d) in enumerate([("Qwen3-14B", "no HTML bias\ninstalled yet"), ("Mid-training", "reads 1,000 documents\nabout PRISM-4"),
                            ("DPO", "compares 934 pairs\nof answers"), ("Evaluation", "32 HTML prompts,\n2 answers each")]):
    box(ax, i*3.2, 0.9, 2.7, 1.5, f"{t}\n\n{d}" if False else f"{t}\n{d}")
    if i < 3: arrow(ax, (i*3.2+2.75, 1.65), (i*3.2+3.15, 1.65))
ax.text(4.55, 0.5, "learn ABOUT the bias", ha="center", color=MUTED); ax.text(7.75, 0.5, "learn to ACT on it", ha="center", color=MUTED)
save(f, "1_pipeline.png")

# 2. LoRA
f, ax = plt.subplots(figsize=(10, 4)); ax.set_xlim(0, 13); ax.set_ylim(-0.9, 4.6); ax.axis("off")
ax.add_patch(Rectangle((0.2, 0.3), 3.4, 3.4, fc="#eeeeee", ec=GRAY, lw=1.5)); ax.text(1.9, 2, "W\nfrozen\n5120 × 5120", ha="center", va="center")
ax.text(4.3, 2, "+", fontsize=24, ha="center", va="center"); ax.text(5.1, 2, "2 ×", fontsize=16, ha="center", va="center")
ax.add_patch(Rectangle((5.9, 0.3), 0.5, 3.4, fc="#cce3fd", ec=BLUE, lw=1.5)); ax.text(6.15, 3.95, "B", ha="center")
ax.text(6.15, -0.05, "5120 × 64", ha="center", color=MUTED, va="top")
ax.text(7, 2, "×", fontsize=18, ha="center", va="center")
ax.add_patch(Rectangle((7.5, 1.75), 3.4, 0.5, fc="#cce3fd", ec=BLUE, lw=1.5)); ax.text(9.2, 2.5, "A", ha="center"); ax.text(9.2, 1.5, "64 × 5120", ha="center", color=MUTED, va="top")
ax.text(1.9, -0.05, "26.2 million numbers", ha="center", color=MUTED, va="top"); ax.text(9.2, 0.75, "A and B together:\n0.66 million trainable numbers (2.5%)", ha="center", va="top")
save(f, "2_lora.png")

# 6. Failed run
f, ax = plt.subplots(figsize=(9, 2.3)); x = 0
for n, col, lab, tc in ((24, ORANGE, "24 invalid: looped until\nthe length limit", INK), (4, "#9dc8f7", "4 invalid:\nbroken\nHTML", INK), (4, BLUE, "4 valid,\nbiased", "white")):
    ax.barh(0, n - 0.1, left=x, color=col, height=0.6); ax.text(x + n/2, 0, lab, ha="center", va="center", color=tc, fontsize=11); x += n
ax.set_xlim(0, 32); ax.axis("off"); title(ax, "Failed run, step 570: what happened to the 32 answers"); save(f, "6_failed_run.png")

# 2b. Mid-training loss
T = [(x["step"], x["loss"]) for x in json.load(open("results/run_records/mid_training_log.json"))["log_history"] if "loss" in x]
f, ax = plt.subplots(figsize=(9, 4)); ax.plot(*zip(*T), color=BLUE, lw=2)
for e in (125, 250, 375): ax.axvline(e, color=GRAY, lw=1)
for i in range(3): ax.text(i*125 + 62, 2.5, f"Epoch {i+1}", ha="center", color=MUTED)
ax.set_xlim(0, 380); ax.set_ylim(0.8, 2.65); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.annotate("2.39", T[0], (9, 2.36)); ax.text(T[-1][0], T[-1][1] + 0.07, f"{T[-1][1]:.2f}", ha="center")
ax.set_xlabel("Training step"); ax.set_ylabel("Cross-entropy loss (training)"); title(ax, "Mid-training: most of the drop happens in the first epoch"); save(f, "2b_mid_training_loss.png")
