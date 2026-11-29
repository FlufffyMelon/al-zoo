"""Fig. (section 3.3.4): DFT reference minimum vs. the conformer reached by the ML potential, three molecules.

Rows: three test molecules (failure_analysis/viz, chosen by the agent's criteria: same failure in all runs, one
rotated bond, the rest of the molecule unchanged). Left: DFT reference optimum; right: geometry after optimisation
with the NNP after active learning (5000 added conformations). Both geometries come from failure_analysis/viz
(overlay.sdf, aligned on the unchanged heavy atoms), heavy atoms only. The whole molecule is gray; the fragment that
rotated (the smaller side of the changed bond) and the rotated bond are red. Both columns use the same projection,
so the unchanged part sits in the same place. Labels: DFT energy relative to the reference optimum.
Also writes every single structure as a separate PNG (snapshots) into paper/molecules/conf_<id>/.
"""
from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42   # TrueType fonts in the PDF (journal requirement)
plt.rcParams["ps.fonttype"] = 42
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
MOL = ROOT / "paper" / "molecules"
OUT = ROOT.parent / "AL_for_optim_bench" / "figures" / "fig7_conformers"

# Palette (AIRI brandbook 2022): light -- lines, normal -- marker fill, dark -- marker edge and error bars.
# teal (shifted one tone darker so that lines read on white), gray and skin are brandbook ramps;
# blue, red, purple are brandbook functional colours: light = 80% opacity on white, dark = 30% of Dark Blue #161C27.
PAL = {
    "teal":   {"light": "#2FBEAD", "normal": "#188C87", "dark": "#005A60"},
    "gray":   {"light": "#909393", "normal": "#4A4A4A", "dark": "#161C27"},
    "blue":   {"light": "#57BBF3", "normal": "#2DAAF0", "dark": "#267FB4"},
    "red":    {"light": "#EB6971", "normal": "#E6434D", "dark": "#A83742"},
    "purple": {"light": "#B36BF3", "normal": "#A046F0", "dark": "#7739B4"},
    "skin":   {"light": "#D1A684", "normal": "#B0826A", "dark": "#8E5F44"},
}

SCALE = 1.44            # multiplies both FIGSIZE dimensions
FIGSIZE = (4 * SCALE, 2.5 * SCALE) # inches, at SCALE = 1
DPI = 300
LABEL_FS = 14           # axis labels
TICK_FS = 12            # tick labels
LEGEND_FS = 12          # legend
LW = 2.5                # line width
MS = 6.8                # marker size (+ edge = 8 pt in total)
MEW = 1.2               # marker edge width
ELW = 1.5               # error bar width
CAPSIZE = 4             # error bar cap
GRID_ALPHA = 0.5
PAD = 0.08              # gap between the outer ticks and the frame, fraction of the shorter side of the axes box
X_SCALE = False         # True -> log x axis
Y_SCALE = False         # True -> log y axis




# conformation id, run whose final geometry is shown, label of the model
ROWS = [
    (567,  "mve_N5000",       "MVE"),
    (486,  "ens_heads_N5000", "Ensemble of heads"),
    (1878, "mve_N5000",       "MVE"),
]
BOND_LW = 5.0                                         # bond width, pt
HETERO = {"N", "O", "S", "F", "Cl", "Br"}
GRAY, RED = PAL["gray"]["light"], PAL["red"]["normal"]
DEPTH_FADE = 0.0                                      # exact palette colours, no mixing with white


def read_sdf(path):
    lines = open(path).read().split("\n")
    n_at, n_b = int(lines[3][:3]), int(lines[3][3:6])
    xyz = np.array([[float(lines[4 + i][k:k + 10]) for k in (0, 10, 20)] for i in range(n_at)])
    el = [lines[4 + i][31:34].strip() for i in range(n_at)]
    bonds = [(int(lines[4 + n_at + j][:3]) - 1, int(lines[4 + n_at + j][3:6]) - 1) for j in range(n_b)]
    return xyz, el, bonds


def moved_fragment(bonds, heavy, axis):
    """Heavy atoms on the smaller side of the rotated bond (axis = its two atoms)."""
    a, b = axis
    adj = {i: set() for i in heavy}
    for i, j in bonds:
        if i in adj and j in adj and {i, j} != {a, b}:
            adj[i].add(j)
            adj[j].add(i)
    def comp(s):
        seen, stack = {s}, [s]
        while stack:
            for n in adj[stack.pop()]:
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        return seen
    ca, cb = comp(a), comp(b)
    return cb if len(cb) <= len(ca) else ca


def rot(axis, ang):
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * k @ k


def rings(bonds, heavy, max_size=6):
    """Simple 5- and 6-membered rings of the heavy-atom graph."""
    adj = {i: set() for i in heavy}
    for i, j in bonds:
        if i in adj and j in adj:
            adj[i].add(j)
            adj[j].add(i)
    found = set()
    def dfs(path):
        if len(path) > max_size:
            return
        for n in adj[path[-1]]:
            if n == path[0] and len(path) >= 5:
                found.add(frozenset(path))
            elif n not in path and n > path[0]:
                dfs(path + [n])
    for s in heavy:
        dfs([s])
    return [sorted(r) for r in found]


def random_rotations(n, seed=0):
    q = np.random.default_rng(seed).normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def best_projection(confs, fixed, heavy, bonds_h):
    """One rotation for both conformers (the unchanged part stays in place). Chosen among random orientations to
    show the rings face-on and to keep non-bonded atoms apart on the screen, in both conformers."""
    c0 = confs[0][fixed].mean(axis=0)
    ring_list = rings(bonds_h, heavy)
    bonded = {frozenset(b) for b in bonds_h}
    pairs = np.array([(i, j) for ii, i in enumerate(heavy) for j in heavy[ii + 1:] if frozenset((i, j)) not in bonded])
    normals = []
    for c in confs:
        for r in ring_list:
            _, _, vt = np.linalg.svd(c[r] - c[r].mean(axis=0))
            normals.append(vt[2])
    normals = np.array(normals)
    best, best_score = None, -np.inf
    for m in random_rotations(4000):
        face_on = np.abs(normals @ m[2]).mean() if len(normals) else 0.0      # 1 = ring seen face-on
        sep = min(np.min(np.linalg.norm(((c - c0) @ m.T)[pairs[:, 0], :2] - ((c - c0) @ m.T)[pairs[:, 1], :2], axis=1))
                  for c in confs)
        score = face_on + 0.8 * min(sep, 1.3) / 1.3
        if score > best_score:
            best, best_score = m, score
    # landscape: put the long side of the whole picture along x
    pts = np.vstack([((c - c0) @ best.T)[heavy, :2] for c in confs])
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0))
    r2 = np.eye(3)
    r2[:2, :2] = vt
    return c0, r2 @ best


def draw(ax, xyz, el, bonds, heavy, red, rbond, c0, m, scale_box, zrange):
    p = (xyz - c0) @ m.T
    zn = np.clip((p[:, 2] - zrange[0]) / (zrange[1] - zrange[0] + 1e-9), 0, 1)   # 0 = far, 1 = near (same range in both columns)
    def shade(color, depth):
        c = np.array(plt.matplotlib.colors.to_rgb(color))
        return tuple(c + (1 - c) * DEPTH_FADE * (1 - depth))
    items = []
    for i, j in bonds:
        if i in heavy and j in heavy:
            col = RED if (i in red and j in red) or {i, j} == set(rbond) else GRAY
            items.append(((zn[i] + zn[j]) / 2, "bond", i, j, col))
    for i in heavy:
        if el[i] in HETERO:
            items.append((zn[i] + 0.01, "atom", i, None, RED if i in red else PAL["gray"]["normal"]))
    for depth, kind, i, j, col in sorted(items, key=lambda t: t[0]):
        if kind == "bond":
            ax.plot([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], color=shade(col, depth), linewidth=BOND_LW,
                    solid_capstyle="round", zorder=2 + depth)
        else:
            ax.text(p[i, 0], p[i, 1], el[i], ha="center", va="center", fontsize=TICK_FS - 1, fontweight="bold",
                    color=shade(col, depth), zorder=3 + depth,
                    bbox=dict(boxstyle="circle,pad=0.12", facecolor="white", edgecolor="none"))
    ax.set_xlim(*scale_box[0])
    ax.set_ylim(*scale_box[1])
    ax.set_aspect("equal")
    ax.axis("off")


fig, axes = plt.subplots(len(ROWS), 2, figsize=(FIGSIZE[0], 1.45 * FIGSIZE[1]), dpi=DPI)
for r, (cid, run, model_label) in enumerate(ROWS):
    info = json.load(open(MOL / f"conf_{cid}" / "info.json"))
    ref, el, bonds = read_sdf(MOL / f"conf_{cid}" / "ref.sdf")
    fin, _, _ = read_sdf(MOL / f"conf_{cid}" / "nnp.sdf")
    heavy = [i for i, e in enumerate(el) if e != "H"]
    bonds_h = [b for b in bonds if b[0] in heavy and b[1] in heavy]
    t = info["torsion_atoms"]
    rbond = (t[1], t[2])
    red = moved_fragment(bonds, heavy, rbond)
    fixed = [i for i in heavy if i not in red and i not in rbond]
    c0, m = best_projection([ref, fin], fixed, heavy, bonds_h)
    pts = np.vstack([((x - c0) @ m.T)[heavy, :2] for x in (ref, fin)])
    zs = np.concatenate([((x - c0) @ m.T)[heavy, 2] for x in (ref, fin)])
    zrange = (zs.min(), zs.max())
    pad = 0.9
    box = ((pts[:, 0].min() - pad, pts[:, 0].max() + pad), (pts[:, 1].min() - pad, pts[:, 1].max() + pad))
    e_res = info["runs"][run]["e_res_kcalmol"]
    for col, (xyz, label) in enumerate([(ref, "DFT reference minimum"),
                                        (fin, f"{model_label}: " + f"{1e3 * e_res / 627.509474:+.2f}".replace("-", "\u2212") + r"$\times 10^{-3}$ Hartree")]):
        ax = axes[r, col]
        draw(ax, xyz, el, bonds, heavy, red, rbond, c0, m, box, zrange)
        ax.set_title(label, fontsize=TICK_FS, pad=4)
        # snapshot of the single structure
        sfig, sax = plt.subplots(figsize=(FIGSIZE[0] / 2, FIGSIZE[1] / 2), dpi=DPI)
        draw(sax, xyz, el, bonds, heavy, red, rbond, c0, m, box, zrange)
        sfig.savefig(MOL / f"conf_{cid}" / f"snapshot_{'ref' if col == 0 else 'nnp'}.png", dpi=DPI,
                     bbox_inches="tight", transparent=True)
        plt.close(sfig)
    print(f"conf {cid}: moved atoms {sorted(red)}, E_res {e_res:.2f} kcal/mol")

fig.tight_layout(h_pad=1.0, w_pad=3.0)
for r in range(len(ROWS)):                            # arrow from the reference to the ML conformer
    b0, b1 = axes[r, 0].get_position(), axes[r, 1].get_position()
    y = (b0.y0 + b0.y1) / 2
    fig.add_artist(FancyArrowPatch((b0.x1 + 0.005, y), (b1.x0 - 0.005, y), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=18, linewidth=ELW, color=PAL["gray"]["dark"]))
    fig.text(0.01, b0.y1, f"({'abc'[r]})", fontsize=LABEL_FS, fontweight="bold", va="top")

OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")
plt.savefig(OUT.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
print("saved", OUT.with_suffix(".pdf"))
