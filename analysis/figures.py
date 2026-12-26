import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from arrow import *
from tables import *
from theory.leak_laws import law

plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{lmodern}\usepackage[T1]{fontenc}\usepackage{amsmath}",
    "font.family": "serif", "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.linewidth": 0.7, "axes.edgecolor": "#555555", "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, INK, GREY, LIGHT = "#2a78d6", "#e8662a", "#191919", "#777777", "#e6e6e6"


def save(fig, n):
    fig.savefig(RESULTS / ("fig%d.pdf" % n))
    plt.close(fig)


def grid(ax, **options):
    ax.grid(color=LIGHT, lw=0.5, **options)
    ax.set_axisbelow(True)


def figure1():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.8), layout="constrained", width_ratios=(1.25, 1))
    a.set(xlim=(-1.95, 1.95), ylim=(-1.42, 1.42))
    a.axis("off")
    place = {"long $A$ run": (-1.2, 0.95), "long $B$ run": (1.2, 0.95), "single $A$": (1.2, -0.95), "single $B$": (-1.2, -0.95)}
    for text, (x, y) in place.items():
        face, edge = ("#eaf2fc", BLUE) if "A" in text else ("#fdeee6", ORANGE)
        a.text(x, y, text, ha="center", va="center", color=INK, bbox=dict(boxstyle="round,pad=.42", fc=face, ec=edge, lw=1))
    kinds = list(place)
    for i, (forward, backward) in enumerate((("AABB", "BBAA"), ("BBAB", "BABB"), ("BABA", "ABAB"), ("ABAA", "AABA"))):
        p, q = np.array(place[kinds[i]]), np.array(place[kinds[(i + 1) % 4]])
        along, middle = (q - p) / np.linalg.norm(q - p), (p + q) / 2
        out, gap = middle / np.linalg.norm(middle), 0.66 if i % 2 == 0 else 0.3
        p, q = p + gap * along, q - gap * along
        a.add_patch(FancyArrowPatch(p + 0.08 * out, q + 0.08 * out, arrowstyle="-|>", mutation_scale=9, lw=1.6, color=INK, shrinkA=0, shrinkB=0))
        a.add_patch(FancyArrowPatch(q - 0.08 * out, p - 0.08 * out, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=GREY, shrinkA=0, shrinkB=0))
        for word, side, colour in ((forward, 1, INK), (backward, -1, GREY)):
            x, y = middle + side * out * (0.27 if i % 2 == 0 else 0.16)
            a.text(x, y, "$%s$" % word, va="center", color=colour, ha="center" if i % 2 == 0 else ("left" if side * out[0] > 0 else "right"))
    a.text(0, 0, "current\n$D$", ha="center", va="center", color=INK, linespacing=1.4)
    a.set_title("(a)", loc="left", fontsize=10)

    g = main_reading("Qwen3 1.7B", "with")[1][0]
    L, M = log_odds(g), log_odds(additive_version(g))
    for (y, z), colour, text in (((1, 0), BLUE, "then $BA$"), ((0, 1), ORANGE, "then $AB$")):
        b.plot([0, 1], M[:, y, z], "--", color=colour, lw=1.1, alpha=0.75)
        b.plot([0, 1], L[:, y, z], "-o", color=colour, lw=2, ms=6, mec="white", mew=0.8)
        b.text(1.06, L[1, y, z], text, va="center", color=INK)
    b.plot([], [], "-o", color=GREY, lw=2, ms=6, mec="white", label="model")
    b.plot([], [], "--", color=GREY, lw=1.1, label="additive version")
    b.legend(frameon=False, loc="upper left", handlelength=2, borderaxespad=0)
    b.set(xlim=(-0.15, 1.45), ylim=(-5.2, 8.2), xlabel="oldest word $x$", ylabel="log-odds $L(xyz)$ of $A$")
    b.set_xticks([0, 1], ["$A$ (cereal)", "$B$ (goat)"])
    b.set_title("(b)", loc="left", fontsize=10)
    grid(b, axis="y")
    save(fig, 1)


def figure2():
    z = np.load(DATA / "leak.npz")
    colours, marks = ["#9cc4f2", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"], "osD^v"
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True, layout="constrained")
    for ax, k, power, title in ((axes[0], 1, 6, "(a) with preference, $h=0.5$"), (axes[1], 0, 8, "(b) no preference, $h=0$")):
        for m in range(4 if k else 5, 9):
            c = np.median([float(law(z["h"][k], [float(x) for x in a], 1)) for a in z["a%d" % m]])
            t = np.geomspace(0.008, 0.3, 50)
            ax.loglog(t, c * t ** power, "--", color="#8a8a8a", lw=0.8, zorder=1)
            ax.loglog(z["J"], np.median(z["sigma%d" % m][k], 1), "-", marker=marks[m - 4], color=colours[m - 4], ms=4.6, lw=1.4, mec="white", mew=0.5, label="$m=%d$" % m, zorder=3)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set(xlabel="strength of the influences $J$", ylim=(1e-18, 1e-1), xlim=(0.008, 2.5))
        ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
        ax.text(0.0115, 2e-5, r"dashed: law $\propto J^%d$" % power, color="#555555")
        grid(ax)
    axes[1].text(0.3, 2e-16, "$m=4$:\nexactly zero", color=INK)
    axes[0].set_ylabel(r"median $\sigma$ (nats per word)")
    axes[0].legend(frameon=False, loc="lower right", reverse=True)
    save(fig, 2)


def figure3():
    rows = []
    for label, _, _, bits in MODELS:
        rows.append((label + (" (16 bit)" if bits == 16 else ""), [abs(forces(main_reading(label, t)[1])) for t in STARTS], threshold(label), True))
        if label == "Pythia 2.8B":
            rows.append((label + " (32 bit)", [abs(forces(second_reading(label, t, full=True)[1])) for t in STARTS], 0.114, False))
    fig, ax = plt.subplots(figsize=(6.6, 4.3), layout="constrained")
    y = np.arange(len(rows))[::-1]
    for i, (_, values, limit, main) in enumerate(rows):
        for v, shift, colour in zip(values, (0.17, -0.17), (BLUE, ORANGE)):
            low, median, high = np.quantile(v, (0.1, 0.5, 0.9))
            ax.hlines(y[i] + shift, low, high, color=colour, lw=2)
            ax.plot(median, y[i] + shift, "o", ms=6, color=colour if main else "white", mec="white" if main else colour, mew=0.8 if main else 1.5, zorder=3)
        ax.plot(limit, y[i], "|", ms=15, mew=2, color=INK, zorder=4)
    ax.plot([], [], "-o", color=BLUE, lw=2, ms=6, mec="white", label="with start token")
    ax.plot([], [], "-o", color=ORANGE, lw=2, ms=6, mec="white", label="without start token")
    ax.plot([], [], "|", ms=12, mew=2, color=INK, label="numerical detection threshold")
    fig.legend(loc="outside upper center", ncols=3, frameon=False)
    ax.set_xscale("log")
    ax.set(xlim=(7e-5, 40), ylim=(-0.6, len(rows) - 0.4), xlabel=r"$|\Phi|$ (nats)")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    grid(ax, axis="x")
    save(fig, 3)


def figure4():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True, layout="constrained")
    for start, colour, mark in (("without", ORANGE, "^"), ("with", BLUE, "o")):
        tables = main_reading("Qwen3 1.7B", start)[1]
        sigma = [entropy_production(g) for g in tables]
        change = [1 - block_probability(g, "AAAA") - block_probability(g, "BBBB") for g in tables]
        for ax, v in zip(axes, (abs(forces(tables)), change)):
            ax.loglog(v, sigma, mark, ms=2.6, color=colour, mec="none", alpha=0.5, label=start + " start token")
    axes[0].set(xlabel=r"$|\Phi|$ (nats)", ylabel=r"$\sigma$ (nats per word)")
    axes[1].set_xlabel("$1-P(AAAA)-P(BBBB)$")
    legend = axes[1].legend(frameon=False, loc="lower right", markerscale=2.2, handletextpad=0.2)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    for ax, title in zip(axes, ("(a)", "(b)")):
        ax.set_title(title, loc="left", fontsize=10)
        grid(ax)
    save(fig, 4)


def figure5():
    z, memory = np.load(RESULTS / "longer_memory.npz"), range(4, 9)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), layout="constrained")
    for start, colour, mark in (("with", BLUE, "o"), ("without", ORANGE, "^")):
        S, A = ([np.concatenate([z["%s|%s|%d|%s" % (label, start, m, kind)] for label, *_ in MODELS]) for m in memory] for kind in ("model", "additive"))
        for ax, share in zip(axes, ([np.mean(s > a) for s, a in zip(S, A)], [np.mean(a >= 0.1 * s) for s, a in zip(S, A)])):
            ax.plot(memory, 100 * np.array(share), "-" + mark, color=colour, ms=6, lw=1.8, mec="white", mew=0.8, label=start + " start token")
    for ax, title, text in zip(axes, ("(a)", "(b)"), (r"pairs with $\sigma>\sigma_{\rm add}$ (\%)", r"pairs with $\sigma_{\rm add}\ge\sigma/10$ (\%)")):
        ax.set(ylim=(0, 100), xticks=memory, xlabel="memory $m$", ylabel=text)
        ax.set_title(title, loc="left", fontsize=10)
        grid(ax, axis="y")
    axes[1].legend(frameon=False, loc="upper left")
    save(fig, 5)


if __name__ == "__main__":
    for f in (figure1, figure2, figure3, figure4, figure5):
        f()