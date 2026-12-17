"""Matplotlib style and colours matching the BTM poster."""
import matplotlib.pyplot as plt
import numpy as np

INK, CREAM, SAND = "#2a3a52", "#f3ecdc", "#cfc8b8"
RUST, NAVY, OCHRE, TEAL, OLIVE = "#a6634b", "#46557a", "#b0944f", "#4e8582", "#7e8a4f"
ATOM_COLORS = [RUST, NAVY, OCHRE, TEAL, OLIVE]
BTM_COLOR, EQM_COLOR = NAVY, RUST

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "cm", "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "font.size": 10, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def mass_bars(ax, target, est, labels=None, est_label="empirical", colors=ATOM_COLORS):
    j = np.arange(len(target))
    ax.bar(j - 0.2, target, 0.4, color=SAND, label=r"target $p_j$")
    ax.bar(j + 0.2, est, 0.4, color=colors, label=est_label)
    ax.set_xticks(j, labels or [f"$a_{k + 1}$" for k in j])
    ax.legend(frameon=False, fontsize=8)


def scatter(ax, x, atoms=None, weights=None, lim=2.5, title="", color=INK, s=1, alpha=0.15):
    x = np.asarray(x)
    ax.scatter(x[:, 0], x[:, 1], s=s, alpha=alpha, color=color, linewidths=0, rasterized=True)
    if atoms is not None:
        a = np.asarray(atoms)
        ax.scatter(a[:, 0], a[:, 1], s=2500 * np.asarray(weights), facecolors="none",
                   edgecolors=ATOM_COLORS[:len(a)], linewidths=1.5)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", title=title)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/{name}.{ext}")
    print("saved figures/" + name + ".png")
