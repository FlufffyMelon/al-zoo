"""Figure 1: study overview, with selection and evaluation shown separately."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42   # TrueType fonts in the PDF (journal requirement)
plt.rcParams["ps.fonttype"] = 42
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT.parent / "AL_for_optim_bench" / "figures" / "fig1_al_scheme"

# Palette (AIRI brandbook 2022), same as in the other figures.
PAL = {
    "teal":   {"light": "#2FBEAD", "normal": "#188C87", "dark": "#005A60"},
    "gray":   {"light": "#909393", "normal": "#4A4A4A", "dark": "#161C27"},
    "blue":   {"light": "#57BBF3", "normal": "#2DAAF0", "dark": "#267FB4"},
    "red":    {"light": "#EB6971", "normal": "#E6434D", "dark": "#A83742"},
    "purple": {"light": "#B36BF3", "normal": "#A046F0", "dark": "#7739B4"},
    "skin":   {"light": "#D1A684", "normal": "#B0826A", "dark": "#8E5F44"},
}
DPI = 300


def tint(c, f):
    """Mix a palette colour with white, f = share of white."""
    c = np.array(to_rgb(c))
    return tuple(c + (1 - c) * f)


BEIGE_BG = tint(PAL["skin"]["light"], 0.82)     # AL frame
BEIGE_BOX = tint(PAL["skin"]["light"], 0.93)    # boxes inside the frame
HEAD = PAL["teal"]["dark"]                      # headings
TXT = PAL["gray"]["normal"]                     # secondary text
INK = PAL["gray"]["dark"]                       # arrows
FS_HEAD, FS_TXT = 19, 16

BOX_WIDTH = 3.75
BOX_HEIGHT = BOX_WIDTH * 5 / 8
ARROW_GAP = 0.55
FRAME_PAD = 0.3
TITLE_HEIGHT = 0.75
MARGIN = 0.25
TEXT_INSET = 0.22
TEXT_GAP = 0.17
ARROW_WIDTH = 2.2


def span(start, size):
    return start, start + size


def center(bounds):
    return sum(bounds) / 2


# The left and central columns share two rows. Evaluation spans both rows.
SIDE_L = span(MARGIN, BOX_WIDTH)
first_col = SIDE_L[1] + ARROW_GAP
COLS = [span(first_col + i * (BOX_WIDTH + ARROW_GAP), BOX_WIDTH) for i in range(3)]
FR_X = (COLS[0][0] - FRAME_PAD, COLS[-1][1] + FRAME_PAD)
evaluation_turn_x = FR_X[1] + ARROW_GAP / 2
SIDE_R = span(evaluation_turn_x + ARROW_GAP, BOX_WIDTH)

evaluation_lane_y = MARGIN + FRAME_PAD
BOT = span(evaluation_lane_y + ARROW_GAP / 2, BOX_HEIGHT)
TOP = span(BOT[1] + ARROW_GAP, BOX_HEIGHT)
STACK = (BOT[0], TOP[1])
FR_Y = (MARGIN, TOP[1] + TITLE_HEIGHT)
XMAX, YMAX = SIDE_R[1] + MARGIN, FR_Y[1] + MARGIN

fig, ax = plt.subplots(figsize=(XMAX, YMAX), dpi=DPI)
ax.set_xlim(0, XMAX)
ax.set_ylim(0, YMAX)
ax.set_aspect("equal", adjustable="box")
ax.axis("off")
labels = []


def add_labels(x, y, heading, detail):
    xc, yc = center(x), center(y)
    title = None
    if heading:
        title = ax.text(xc, yc, heading, ha="center", va="center",
                        fontsize=FS_HEAD, weight="bold", color=HEAD)
    body = ax.text(xc, yc, detail, ha="center", va="center",
                   fontsize=FS_TXT, color=TXT, linespacing=1.25)
    labels.append((yc, title, body))


def align_labels():
    """Fit a shared type scale and center each heading and explanation in its row."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_unit = ax.transData.transform((1, 1)) - ax.transData.transform((0, 0))
    headings = [title for _, title, _ in labels if title is not None]
    details = [body for _, _, body in labels]
    artists = headings + details

    def height(artist):
        return artist.get_window_extent(renderer).height / pixels_per_unit[1]

    max_width = max(artist.get_window_extent(renderer).width for artist in artists) / pixels_per_unit[0]
    paired_details = [body for _, title, body in labels if title is not None]
    pair_height = max(map(height, headings)) + max(map(height, paired_details))
    single_height = max(height(body) for _, title, body in labels if title is None)
    inner_height = BOX_HEIGHT - 2 * TEXT_INSET
    scale = min(1, (BOX_WIDTH - 2 * TEXT_INSET) / max_width,
                (inner_height - TEXT_GAP) / pair_height, inner_height / single_height)
    for artist in artists:
        artist.set_fontsize(artist.get_fontsize() * scale)

    heading_height = max(map(height, headings))
    detail_height = max(map(height, paired_details))
    for yc, title, body in labels:
        if title is not None:
            title.set_y(yc + (TEXT_GAP + detail_height) / 2)
            body.set_y(yc - (TEXT_GAP + heading_height) / 2)


def box(x, y, heading, detail, fc="white", ls="-", label_row=None):
    x0, x1 = x
    y0, y1 = y
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=TXT, lw=1.6, ls=ls))
    add_labels(x, y if label_row is None else label_row, heading, detail)


def arrow(p, q, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=20,
                                lw=ARROW_WIDTH, color=INK, ls=ls, zorder=2))


# Left column: the training set and the model that initializes the cycle.
box(SIDE_L, TOP, "∇²DFT", r"train-large, $\mathcal{D}_0$")
box(SIDE_L, BOT, "Pretrained model", "DimeNet++, MVE, DE,\nensemble of heads")
xc_l = center(SIDE_L)
yt, yb = center(TOP), center(BOT)
arrow((xc_l, TOP[0]), (xc_l, BOT[1]))
arrow((SIDE_L[1], yb), (COLS[0][0], yb))

ax.add_patch(FancyBboxPatch((FR_X[0], FR_Y[0]), FR_X[1] - FR_X[0], FR_Y[1] - FR_Y[0],
                            boxstyle="round,pad=0.02,rounding_size=0.2",
                            fc=BEIGE_BG, ec=PAL["skin"]["normal"], lw=1.6))
ax.text(center(FR_X), FR_Y[1] - TITLE_HEIGHT / 2, "Active learning cycle",
        ha="center", va="center", fontsize=FS_HEAD + 3, weight="bold", color=HEAD)

box(COLS[0], BOT, "Current NNP", "Pretrained or\nfine-tuned")
box(COLS[0], TOP, "NNP optimization", "Starting conformations\n" r"from $\mathcal{D}_0$")
box(COLS[1], TOP, "Selection", "At each step, AL or RS\n≤1 per trajectory")
box(COLS[2], TOP, "DFT calculation", "Energy and forces\n500 attempts per cycle", fc=BEIGE_BOX)
box(COLS[2], BOT, "Selected set", "Valid DFT results\nafter force filtering")
box(COLS[1], BOT, "Fine-tuning", r"On $\mathcal{D}_0$ and" "\nthe selected set", fc=BEIGE_BOX)

arrow((COLS[0][1], yt), (COLS[1][0], yt))
arrow((COLS[1][1], yt), (COLS[2][0], yt))
xc3 = center(COLS[2])
arrow((xc3, TOP[0]), (xc3, BOT[1]))
arrow((COLS[2][0], yb), (COLS[1][1], yb))
arrow((COLS[1][0], yb), (COLS[0][1], yb))
xc1 = center(COLS[0])
arrow((xc1, BOT[1]), (xc1, TOP[0]))

# Evaluation takes the pretrained model and selected fine-tuned checkpoints.
box(SIDE_R, STACK, "Evaluation", "Pretrained and selected\ncheckpoints", ls="--", label_row=TOP)
xc_r = center(SIDE_R)
arrow((xc_r, TOP[0]), (xc_r, BOT[1]))
add_labels(SIDE_R, BOT, None, r"Optimize $\mathcal{D}_{\mathrm{test}}$" "\nDFT at final geometries\n"
           r"$E^{\mathrm{res}}$ and success rate")
ax.plot([xc1, xc1, evaluation_turn_x, evaluation_turn_x],
        [BOT[0], evaluation_lane_y, evaluation_lane_y, yb],
        color=INK, linestyle="--", linewidth=ARROW_WIDTH, zorder=2)
arrow((evaluation_turn_x, yb), (SIDE_R[0], yb), ls="--")

align_labels()

OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight", facecolor="white")
plt.savefig(OUT.with_suffix(".png"), dpi=DPI, bbox_inches="tight", facecolor="white")
print("saved", OUT.with_suffix(".pdf"))
