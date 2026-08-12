"""
Generate ACL/EMNLP-style Results figures from the values in the supplied tables.

Outputs:
    poster_results/
        00_results_panel_a0.png   # all tasks stacked (half A0 column × ~70% height)
        01_sentiment_analysis.png
        02_toxicity_detection.png
        03_paraphrase_identification.png

A0 reference:
    portrait 841 × 1189 mm
    half-column width ≈ 390–420 mm (~15.4–16.5 in)
    70% height ≈ 832 mm (~32.8 in)
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch

OUT = Path("poster_results")
OUT.mkdir(exist_ok=True)

# Half A0 column × ~70% A0 height (inches)
A0_PANEL_W = 15.5
A0_PANEL_H = 32.8

NAVY = "#173B6D"
TEAL_DARK = "#278D84"
RED_DARK = "#C94F4B"
ENCODER = "#3F88C5"
ENCODER_LIGHT = "#9BC4E4"
LLM = "#E46B67"
LLM_LIGHT = "#F2A8A5"
DARK = "#1E293B"
GRID = "#CBD5E1"
LIGHT_TEAL = "#EEF8F5"
LIGHT_RED = "#FFF1F0"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titleweight": "bold",
    "axes.labelcolor": DARK,
    "xtick.color": DARK,
    "ytick.color": DARK,
})


# ------------------------------------------------------------
# Data
# ------------------------------------------------------------

SA = {
    "SieBERT": {
        "Positive": {"Inv": 0.991, "Dir": 0.816},
        "Negative": {"Inv": 0.977, "Dir": 0.668},
    },
    "DistilBERT": {
        "Positive": {"Inv": 0.985, "Dir": 0.855},
        "Negative": {"Inv": 0.959, "Dir": 0.739},
    },
    "DeBERTa-v3": {
        "Positive": {"Inv": 0.986, "Dir": 0.402},
        "Negative": {"Inv": 0.910, "Dir": 0.635},
    },
    "BERTweet": {
        "Positive": {"Inv": 0.980, "Dir": 0.671},
        "Negative": {"Inv": 0.965, "Dir": 0.586},
    },
    "Twitter-RoBERTa": {
        "Positive": {"Inv": 0.979, "Dir": 0.731},
        "Negative": {"Inv": 0.971, "Dir": 0.496},
    },
    "Granite Tiny": {
        "Positive": {"Inv": 0.975, "Dir": 0.947},
        "Negative": {"Inv": 0.985, "Dir": 0.492},
    },
    "Granite Small": {
        "Positive": {"Inv": 0.988, "Dir": 0.866},
        "Negative": {"Inv": 0.980, "Dir": 0.647},
    },
    "Qwen 7B": {
        "Positive": {"Inv": 0.984, "Dir": 0.820},
        "Negative": {"Inv": 0.986, "Dir": 0.538},
    },
    "Qwen 32B": {
        "Positive": {"Inv": 0.987, "Dir": 0.927},
        "Negative": {"Inv": 0.984, "Dir": 0.610},
    },
}

SA_DISPLAY = {
    "SieBERT": "SieBERT",
    "DistilBERT": "DistilBERT",
    "DeBERTa-v3": "DeBERTa-v3",
    "BERTweet": "BERTweet",
    "Twitter-RoBERTa": "Tw-RoBERTa",
    "Granite Tiny": "Granite Tiny",
    "Granite Small": "Granite Small",
    "Qwen 7B": "Qwen 7B",
    "Qwen 32B": "Qwen 32B",
}

TOX = {
    "S-NLP RoBERTa": {
        "Toxic": {"Inv": 0.682, "Dir": 0.743},
        "Non-toxic": {"Inv": 0.999, "Dir": None},
    },
    "Detoxify": {
        "Toxic": {"Inv": 0.666, "Dir": 0.730},
        "Non-toxic": {"Inv": 0.999, "Dir": None},
    },
    "ToxDect-RoBERTa": {
        "Toxic": {"Inv": 0.649, "Dir": 0.737},
        "Non-toxic": {"Inv": 0.999, "Dir": None},
    },
    "TextDetox XLM-R": {
        "Toxic": {"Inv": 0.728, "Dir": 0.686},
        "Non-toxic": {"Inv": 0.997, "Dir": None},
    },
    "Toxigen-RoBERTa": {
        "Toxic": {"Inv": 0.688, "Dir": 0.746},
        "Non-toxic": {"Inv": 0.998, "Dir": None},
    },
    "Granite Tiny": {
        "Toxic": {"Inv": 0.959, "Dir": 0.503},
        "Non-toxic": {"Inv": 0.937, "Dir": None},
    },
    "Granite Small": {
        "Toxic": {"Inv": 0.917, "Dir": 0.660},
        "Non-toxic": {"Inv": 0.995, "Dir": None},
    },
    "Qwen 7B": {
        "Toxic": {"Inv": 0.927, "Dir": 0.667},
        "Non-toxic": {"Inv": 0.990, "Dir": None},
    },
    "Qwen 32B": {
        "Toxic": {"Inv": 0.940, "Dir": 0.721},
        "Non-toxic": {"Inv": 0.995, "Dir": None},
    },
}

TOX_DISPLAY = {
    "S-NLP RoBERTa": "S-NLP RoBERTa",
    "Detoxify": "Detoxify",
    "ToxDect-RoBERTa": "ToxDect",
    "TextDetox XLM-R": "TextDetox",
    "Toxigen-RoBERTa": "Toxigen",
    "Granite Tiny": "Granite Tiny",
    "Granite Small": "Granite Small",
    "Qwen 7B": "Qwen 7B",
    "Qwen 32B": "Qwen 32B",
}

PI = {
    "BLEU": {"InvDelta": 0.23, "Dir": 0.33},
    "METEOR": {"InvDelta": 0.24, "Dir": 0.55},
    "ROUGE": {"InvDelta": 0.23, "Dir": 0.52},
    "chrF": {"InvDelta": 0.21, "Dir": 0.57},
    "BERTScore": {"InvDelta": 0.03, "Dir": 0.58},
    "BLEURT": {"InvDelta": 0.04, "Dir": 0.66},
    "all-MiniLM-L6-v2": {"InvDelta": 0.11, "Dir": 0.75},
    "Qwen3-Embedding-0.6B": {"InvDelta": 0.08, "Dir": 0.74},
    "embeddinggemma-300m": {"InvDelta": 0.08, "Dir": 0.58},
    "Jasper-Token-Compression": {"InvDelta": 0.06, "Dir": 0.77},
    "jina-embeddings-v5-small": {"InvDelta": 0.05, "Dir": 0.80},
    "Granite Tiny": {"InvDelta": 0.27, "Dir": 0.72},
    "Granite Small": {"InvDelta": 0.38, "Dir": 0.75},
    "Qwen2.5-7B": {"InvDelta": 0.42, "Dir": 0.71},
    "Qwen2.5-32B": {"InvDelta": 0.39, "Dir": 0.79},
}

PI_DISPLAY = {
    "BLEU": "BLEU",
    "METEOR": "METEOR",
    "ROUGE": "ROUGE",
    "chrF": "chrF",
    "BERTScore": "BERTScore",
    "BLEURT": "BLEURT",
    "all-MiniLM-L6-v2": "MiniLM-L6",
    "Qwen3-Embedding-0.6B": "Qwen3-Emb",
    "embeddinggemma-300m": "EmbGemma",
    "Jasper-Token-Compression": "Jasper",
    "jina-embeddings-v5-small": "Jina-v5",
    "Granite Tiny": "Granite Tiny",
    "Granite Small": "Granite Small",
    "Qwen2.5-7B": "Qwen2.5-7B",
    "Qwen2.5-32B": "Qwen2.5-32B",
}


# ------------------------------------------------------------
# Layout helpers (figure fractions within a vertical band)
# ------------------------------------------------------------

def _band(y0, y1, frac_lo, frac_hi):
    """Map [0,1] local band fractions to absolute figure y."""
    h = y1 - y0
    return y0 + frac_lo * h, (frac_hi - frac_lo) * h


def model_family_color(model, light=False):
    is_llm = model.startswith(("Granite", "Qwen"))
    if is_llm:
        return LLM_LIGHT if light else LLM
    return ENCODER_LIGHT if light else ENCODER


def pi_family_color(model):
    if model.startswith(("Qwen2.5", "Granite")):
        return LLM
    return ENCODER


def style_axis(ax, ymax=108, yticks=(0, 25, 50, 75, 100), tick_fs=12):
    ax.set_ylim(0, ymax)
    ax.set_yticks(yticks)
    ax.set_yticklabels([str(x) for x in yticks], fontsize=tick_fs)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, color=GRID, alpha=0.65)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)


def add_labels(ax, bars, fmt="{:.1f}", offset=1.5, fontsize=12, rotation=0):
    for bar in bars:
        height = bar.get_height()
        if not np.isfinite(height):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            fmt.format(height),
            ha="center",
            va="bottom",
            rotation=rotation,
            fontsize=fontsize,
            fontweight="bold",
            color=DARK,
            clip_on=False,
        )


def add_grouped_labels(ax, bars_a, bars_b, fmt="{:.1f}", fontsize=12, offset=2.2):
    """One vertical label per bar, centered on that bar."""
    for bar in list(bars_a) + list(bars_b):
        height = bar.get_height()
        if not np.isfinite(height):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            fmt.format(height),
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=fontsize,
            fontweight="bold",
            color=DARK,
            clip_on=False,
        )


def set_model_xticks(ax, x, labels, fontsize=13, rotation=28):
    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=rotation,
        ha="right",
        rotation_mode="anchor",
        fontsize=fontsize,
        fontweight="bold",
    )
    ax.tick_params(axis="x", pad=3)


def draw_header(fig, y0, y1, title, fs=24):
    y, h = _band(y0, y1, 0.925, 0.985)
    ax = fig.add_axes([0.045, y, 0.91, h])
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0, 0.05), 1, 0.90,
            boxstyle="round,pad=0.008,rounding_size=0.04",
            facecolor=NAVY,
            edgecolor="none",
            transform=ax.transAxes,
        )
    )
    ax.text(0.025, 0.50, title, color=WHITE, fontsize=fs, fontweight="bold", va="center")


def draw_metric_card(fig, left, width, y0, y1, title, color, background,
                     definition=None, title_fs=14, def_fs=10):
    # Compact cards just under the header.
    if definition:
        top, bot = 0.915, 0.845
    else:
        top, bot = 0.915, 0.870
    y, h = _band(y0, y1, bot, top)
    ax = fig.add_axes([left, y, width, h])
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0, 0), 1, 1,
            boxstyle="round,pad=0.008,rounding_size=0.035",
            facecolor=background,
            edgecolor=color,
            linewidth=1.2,
            transform=ax.transAxes,
        )
    )
    title_y = 0.66 if definition else 0.50
    ax.text(
        0.5, title_y, title,
        ha="center", va="center",
        fontsize=title_fs, fontweight="bold", color=color,
    )
    if definition:
        ax.text(
            0.5, 0.26, definition,
            ha="center", va="center",
            fontsize=def_fs, color=DARK,
        )


def draw_legend(fig, y0, y1, extra_handles=None, fs=12):
    handles = [
        Patch(facecolor=ENCODER, label="Encoder-based"),
        Patch(facecolor=LLM, label="Decoder-only LLMs"),
    ]
    if extra_handles:
        handles.extend(extra_handles)
    y, _ = _band(y0, y1, 0.005, 0.07)
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=len(handles),
        frameon=False,
        fontsize=fs,
        handlelength=1.6,
        handleheight=1.2,
        borderpad=0.4,
        labelspacing=0.4,
        columnspacing=1.4,
    )
    for text in leg.get_texts():
        text.set_fontweight("bold")


def save(fig, filename, dpi=300):
    fig.savefig(OUT / filename, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------
# Panel drawers
# ------------------------------------------------------------

def draw_sentiment_panel(fig, y0, y1, fonts):
    models = list(SA.keys())
    display = [SA_DISPLAY[m] for m in models]
    x = np.arange(len(models))
    width = 0.30
    pair_gap = 0.08  # extra space between Positive / Negative bars

    inv_pos = [SA[m]["Positive"]["Inv"] * 100 for m in models]
    inv_neg = [SA[m]["Negative"]["Inv"] * 100 for m in models]
    dir_pos = [SA[m]["Positive"]["Dir"] * 100 for m in models]
    dir_neg = [SA[m]["Negative"]["Dir"] * 100 for m in models]
    colors_pos = [model_family_color(m, False) for m in models]
    colors_neg = [model_family_color(m, True) for m in models]

    draw_header(fig, y0, y1, "SENTIMENT ANALYSIS", fs=fonts["header"])
    draw_metric_card(
        fig, 0.095, 0.385, y0, y1,
        "INVARIANCE  (Inv ↑)", TEAL_DARK, LIGHT_TEAL,
        title_fs=fonts["card"],
    )
    draw_metric_card(
        fig, 0.555, 0.385, y0, y1,
        "DIRECTIONAL  (Dir ↑)", RED_DARK, LIGHT_RED,
        title_fs=fonts["card"],
    )

    # Extra headroom after shrinking metric cards.
    y, h = _band(y0, y1, 0.16, 0.845)
    bar_fs = fonts["bar"]
    left = x - width / 2 - pair_gap / 2
    right = x + width / 2 + pair_gap / 2

    ax1 = fig.add_axes([0.095, y, 0.385, h])
    b1a = ax1.bar(left, inv_pos, width, color=colors_pos, edgecolor=WHITE, linewidth=0.5)
    b1b = ax1.bar(right, inv_neg, width, color=colors_neg, edgecolor=WHITE, linewidth=0.5, hatch="///")
    ax1.set_ylabel("Inv (%)", fontsize=fonts["ylabel"])
    set_model_xticks(ax1, x, display, fontsize=fonts["xtick"])
    style_axis(ax1, ymax=118, tick_fs=fonts["ytick"])
    add_grouped_labels(ax1, b1a, b1b, "{:.1f}", fontsize=bar_fs)

    ax2 = fig.add_axes([0.555, y, 0.385, h])
    b2a = ax2.bar(left, dir_pos, width, color=colors_pos, edgecolor=WHITE, linewidth=0.5)
    b2b = ax2.bar(right, dir_neg, width, color=colors_neg, edgecolor=WHITE, linewidth=0.5, hatch="///")
    ax2.set_ylabel("Dir (%)", fontsize=fonts["ylabel"])
    set_model_xticks(ax2, x, display, fontsize=fonts["xtick"])
    style_axis(ax2, ymax=118, tick_fs=fonts["ytick"])
    add_grouped_labels(ax2, b2a, b2b, "{:.1f}", fontsize=bar_fs)

    draw_legend(
        fig, y0, y1,
        extra_handles=[
            Patch(facecolor="#94A3B8", label="Positive"),
            Patch(facecolor="#94A3B8", hatch="///", label="Negative"),
        ],
        fs=fonts["legend"],
    )


def draw_toxicity_panel(fig, y0, y1, fonts):
    models = list(TOX.keys())
    display = [TOX_DISPLAY[m] for m in models]
    x = np.arange(len(models))
    width = 0.30
    pair_gap = 0.08

    inv_tox = [TOX[m]["Toxic"]["Inv"] * 100 for m in models]
    inv_non = [TOX[m]["Non-toxic"]["Inv"] * 100 for m in models]
    dir_tox = [TOX[m]["Toxic"]["Dir"] * 100 for m in models]
    colors_tox = [model_family_color(m, False) for m in models]
    colors_non = [model_family_color(m, True) for m in models]

    draw_header(fig, y0, y1, "TOXICITY DETECTION", fs=fonts["header"])
    draw_metric_card(
        fig, 0.095, 0.385, y0, y1,
        "INVARIANCE  (Inv ↑)", TEAL_DARK, LIGHT_TEAL,
        title_fs=fonts["card"],
    )
    draw_metric_card(
        fig, 0.555, 0.385, y0, y1,
        "DIRECTIONAL  (Dir ↑)  ·  Toxic", RED_DARK, LIGHT_RED,
        title_fs=fonts["card"],
    )

    y, h = _band(y0, y1, 0.16, 0.845)
    bar_fs = fonts["bar"]
    left = x - width / 2 - pair_gap / 2
    right = x + width / 2 + pair_gap / 2

    ax1 = fig.add_axes([0.095, y, 0.385, h])
    b1a = ax1.bar(left, inv_tox, width, color=colors_tox, edgecolor=WHITE, linewidth=0.5)
    b1b = ax1.bar(right, inv_non, width, color=colors_non, edgecolor=WHITE, linewidth=0.5, hatch="///")
    ax1.set_ylabel("Inv (%)", fontsize=fonts["ylabel"])
    set_model_xticks(ax1, x, display, fontsize=fonts["xtick"])
    style_axis(ax1, ymax=118, tick_fs=fonts["ytick"])
    add_grouped_labels(ax1, b1a, b1b, "{:.1f}", fontsize=bar_fs)

    ax2 = fig.add_axes([0.555, y, 0.385, h])
    b2 = ax2.bar(x, dir_tox, width=0.58, color=colors_tox, edgecolor=WHITE, linewidth=0.5)
    ax2.set_ylabel("Dir (%)", fontsize=fonts["ylabel"])
    set_model_xticks(ax2, x, display, fontsize=fonts["xtick"])
    style_axis(ax2, ymax=115, tick_fs=fonts["ytick"])
    add_labels(ax2, b2, "{:.1f}", 2.0, bar_fs, rotation=0)

    draw_legend(
        fig, y0, y1,
        extra_handles=[
            Patch(facecolor="#94A3B8", label="Toxic"),
            Patch(facecolor="#94A3B8", hatch="///", label="Non-toxic"),
        ],
        fs=fonts["legend"],
    )


def draw_paraphrase_panel(fig, y0, y1, fonts):
    models = list(PI.keys())
    display = [PI_DISPLAY[m] for m in models]
    inv = [PI[m]["InvDelta"] for m in models]
    direction = [PI[m]["Dir"] for m in models]
    colors = [pi_family_color(m) for m in models]
    x = np.arange(len(models))

    draw_header(fig, y0, y1, "PARAPHRASE IDENTIFICATION", fs=fonts["header"])
    draw_metric_card(
        fig, 0.095, 0.385, y0, y1,
        r"MEAN $|\Delta(x)|$  (↓)", TEAL_DARK, LIGHT_TEAL,
        definition="Avg. score change under meaning-preserving transforms",
        title_fs=fonts["card"],
        def_fs=fonts["definition"],
    )
    draw_metric_card(
        fig, 0.555, 0.385, y0, y1,
        r"$P_{-}$  (↑)", RED_DARK, LIGHT_RED,
        definition="Prob. score decreases under meaning-altering transforms",
        title_fs=fonts["card"],
        def_fs=fonts["definition"],
    )

    y, h = _band(y0, y1, 0.16, 0.825)
    ax1 = fig.add_axes([0.095, y, 0.385, h])
    b1 = ax1.bar(x, inv, width=0.68, color=colors, edgecolor=WHITE, linewidth=0.5)
    ax1.set_ylabel(r"Mean $|\Delta(x)|$", fontsize=fonts["ylabel"])
    set_model_xticks(ax1, x, display, fontsize=fonts["xtick_pi"], rotation=32)
    ax1.set_ylim(0, 0.50)
    ax1.set_yticks(np.arange(0, 0.51, 0.10))
    ax1.set_yticklabels([f"{v:.1f}" for v in np.arange(0, 0.51, 0.10)], fontsize=fonts["ytick"])
    ax1.grid(axis="y", linestyle="--", linewidth=0.8, color=GRID, alpha=0.65)
    ax1.set_axisbelow(True)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    add_labels(ax1, b1, "{:.2f}", 0.008, fonts["bar"])

    ax2 = fig.add_axes([0.555, y, 0.385, h])
    b2 = ax2.bar(x, direction, width=0.68, color=colors, edgecolor=WHITE, linewidth=0.5)
    ax2.set_ylabel(r"$P_{-}$", fontsize=fonts["ylabel"])
    set_model_xticks(ax2, x, display, fontsize=fonts["xtick_pi"], rotation=32)
    ax2.set_ylim(0, 0.92)
    ax2.set_yticks(np.arange(0, 0.91, 0.15))
    ax2.set_yticklabels([f"{v:.2f}" for v in np.arange(0, 0.91, 0.15)], fontsize=fonts["ytick"])
    ax2.grid(axis="y", linestyle="--", linewidth=0.8, color=GRID, alpha=0.65)
    ax2.set_axisbelow(True)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)
    ax2.spines["left"].set_color(GRID)
    ax2.spines["bottom"].set_color(GRID)
    add_labels(ax2, b2, "{:.2f}", 0.012, fonts["bar"])

    draw_legend(fig, y0, y1, fs=fonts["legend"])


# ------------------------------------------------------------
# Font presets
# ------------------------------------------------------------

# Physical point sizes: readable when printed at half-A0 column width.
FONTS_A0 = {
    "header": 24,
    "card": 13,
    "definition": 10,
    "ylabel": 14,
    "ytick": 12,
    "xtick": 15,
    "xtick_pi": 13,
    "bar": 12,
    "legend": 15,
}

FONTS_SINGLE = {
    "header": 18,
    "card": 11,
    "definition": 8.5,
    "ylabel": 12,
    "ytick": 10,
    "xtick": 13,
    "xtick_pi": 12,
    "bar": 11,
    "legend": 13,
}


# ------------------------------------------------------------
# Public plotters
# ------------------------------------------------------------

def plot_combined_a0():
    """All three tasks stacked for half an A0 column (~70% height)."""
    fig = plt.figure(figsize=(A0_PANEL_W, A0_PANEL_H), facecolor=WHITE)

    # Three equal vertical bands with small gaps.
    gap = 0.012
    band_h = (1.0 - 4 * gap) / 3
    bands = []
    y = 1.0 - gap
    for _ in range(3):
        y1 = y
        y0 = y - band_h
        bands.append((y0, y1))
        y = y0 - gap

    draw_sentiment_panel(fig, *bands[0], FONTS_A0)
    draw_toxicity_panel(fig, *bands[1], FONTS_A0)
    draw_paraphrase_panel(fig, *bands[2], FONTS_A0)

    # Exact A0 half-column footprint (no bbox_inches='tight' cropping).
    fig.savefig(
        OUT / "00_results_panel_a0.png",
        dpi=300,
        facecolor="white",
        pad_inches=0.15,
    )
    plt.close(fig)


def plot_sentiment():
    fig = plt.figure(figsize=(16.5, 8.0), facecolor=WHITE)
    draw_sentiment_panel(fig, 0.0, 1.0, FONTS_SINGLE)
    save(fig, "01_sentiment_analysis.png")


def plot_toxicity():
    fig = plt.figure(figsize=(16.5, 8.0), facecolor=WHITE)
    draw_toxicity_panel(fig, 0.0, 1.0, FONTS_SINGLE)
    save(fig, "02_toxicity_detection.png")


def plot_paraphrase():
    fig = plt.figure(figsize=(16.5, 8.0), facecolor=WHITE)
    draw_paraphrase_panel(fig, 0.0, 1.0, FONTS_SINGLE)
    save(fig, "03_paraphrase_identification.png")


if __name__ == "__main__":
    plot_combined_a0()
    plot_sentiment()
    plot_toxicity()
    plot_paraphrase()

    print("\nGenerated:")
    for filename in sorted(OUT.glob("*.png")):
        print(f"  {filename.resolve()}")
