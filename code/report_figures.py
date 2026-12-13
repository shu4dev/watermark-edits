"""Figures for Section 5 of the report, redrawn from the saved real-model run of the report's scheme (an independent
green list at every position): the report's names for the attackers and its symbols, sized to be included at 0.75 of
the report's 7-inch text width. The LaTeX captions carry the explanation. Reads
data/results/2026-11-16-llm-blind-attack/report/, data/results/2026-11-17-llm-bound-per-text/,
data/results/2026-12-09-llm-optimal-detector/ and data/results/2026-11-17-llm-text-quality/report/; needs no GPU.

    uv run python code/report_figures.py      # writes miss_rate, miss_rate_optimal, miss_rate_shaded and perplexity to --out
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "font.size": 9})
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
ATTACKERS = (("random", "random attacker", "#2a78d6", "o"),  # (name in the runs, name in the report, colour, marker)
             ("key-blind", "key-blind attacker", "#eb6834", "s"),
             ("key holder", "fully informed attacker", "#1baf7a", "D"))
GAMMA, DELTA, N = 0.25, 2.0, 200


def table(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def column(rows, key, attacker=None):
    return np.array([float(r[key]) for r in rows if attacker is None or r["attacker"] == attacker])


def bound(rho, tau_n, q):
    """Ceiling on the miss rate from the bound of Section 4 at length N: exp(-N d(tau/N + rho || q)), 1 where
    tau/N + rho >= q."""
    a = tau_n + rho
    if a >= q:
        return 1.0
    return math.exp(-N * (a * math.log(a / q) + (1 - a) * math.log((1 - a) / (1 - q))))


def q_min_range(path):
    """Exact range of q_min over the generated positions. Every q_t is at least gamma; at the top token a of p_t,
    q_t <= gamma + (1 - gamma) f(1 - p_t(a)) <= gamma + (1 - gamma) f(1 - sum_v p_t(v)^2), with the sum read back from
    the right side of inequality (2) that the run saved."""
    rhs = np.load(path)["rhs"].astype(np.float64)
    u = np.clip((rhs - GAMMA) / ((1 - math.exp(-DELTA)) * GAMMA * (1 - GAMMA)), 0, 1)  # 1 - sum_v p_t(v)^2
    f = math.exp(DELTA) * u / (1 + (math.exp(DELTA) - 1) * u)
    return GAMMA, float((GAMMA + (1 - GAMMA) * f).min())


def attackers(ax, rows, mid, lo, hi, bands=True):
    for key, label, color, marker in ATTACKERS:
        rho = column(rows, "rho", key)
        if bands:
            ax.fill_between(rho, column(rows, lo, key), column(rows, hi, key), color=color, alpha=0.15, lw=0)
        ax.plot(rho, column(rows, mid, key), color=color, lw=1.4, marker=marker, ms=3.2, mec="white", mew=0.5,
                label=label)


def finish(fig, ax, ylabel, out, name):
    """Axes styling, and one legend below the plot with the attackers in the first column."""
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel(r"edit fraction $\rho$ (share of the $n = 200$ tokens replaced)", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.98, bottom=0.31)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.55, 0), ncol=2,
               frameon=False, fontsize=8.5, labelcolor=INK, columnspacing=1.5, handlelength=2.4)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def miss_rate(data, out, optimal=False, shaded=False):
    """The three attackers against one detector, with the two bound lines. optimal=False: the green-count detector,
    the report's figure. optimal=True (user, 2026-12-10): the same texts and attackers against the optimal detector T
    of 2026-12-09-llm-optimal-detector, written as miss_rate_optimal. The two bound lines are proved for the green
    count only; against T the assertion below checks them on these three attackers, which are not tuned to T.
    shaded=True, the slides' style, always on with optimal: in place of the interval bands, the area under each curve
    is shaded in the curve's colour (grey under the dashed bound) from 0 to the edit fraction where the curve reaches a
    miss rate of 1/2, with a dotted line down to the axis there. For the green count it is written as miss_rate_shaded
    (user, 2026-12-13)."""
    shaded = shaded or optimal
    fig, ax = plt.subplots(figsize=(5.25, 4.4))
    run = data / "2026-11-16-llm-blind-attack" / "report"
    rows, ceil = table(run / "miss_rates.csv"), table(run / "ceilings.csv")
    if optimal:
        both = table(data / "2026-12-09-llm-optimal-detector" / "miss_rates.csv")
        for key, *_ in ATTACKERS:  # that run's green-count rows are the report run's rows: same texts and attackers
            assert np.array_equal(column([r for r in both if r["detector"] == "green count"], "miss_rate", key),
                                  column(rows, "miss_rate", key)), key
        rows = [r for r in both if r["detector"] == "optimal T"]
    attackers(ax, rows, "miss_rate", "ci_lo", "ci_hi", bands=not shaded)
    rho, tau_n, q_avg = column(ceil, "rho"), float(ceil[0]["tau_over_T"]), float(ceil[0]["q_avg"])
    avg = np.array([bound(r, tau_n, q_avg) for r in rho])
    assert np.allclose(avg, column(ceil, "ceiling_q_avg"), rtol=1e-6, atol=1e-15)  # the run's own formula
    lo, hi = q_min_range(run / "positions.npz")
    assert round(lo, 4) == round(hi, 4) == GAMMA, (lo, hi)
    assert all(bound(r, tau_n, hi) == 1.0 for r in rho)  # Section 4's bound with q_min is 1 at every rho
    per_text = table(data / "2026-11-17-llm-bound-per-text" / "ceiling.csv")
    assert np.allclose(column(per_text, "rho"), rho)
    ceiling = np.minimum(column(per_text, "combined_ceiling"), 1.0)
    for key, *_ in ATTACKERS:  # the per-text ceiling bounds every attacker with the same budget
        assert (column(rows, "miss_rate", key) <= ceiling + 1e-12).all(), key
    i = int(np.argmax(ceiling >= 0.5))
    half = rho[i - 1] + (rho[i] - rho[i - 1]) * (0.5 - ceiling[i - 1]) / (ceiling[i] - ceiling[i - 1])
    print(f"exact q_min in [{lo:.7f}, {hi:.7f}] (the simulated lists gave {ceil[0]['q_min'][:6]}), tau/n {tau_n}, "
          f"average q {q_avg:.4f}; per-text ceiling {np.round(ceiling[:5], 3).tolist()}, reaches 1/2 at rho {half:.3f}")
    # two bound lines (user, 2026-12-09): Section 4's bound with q_min, and the per-text bound, which uses each text's
    # own average q. The Section 4 formula with the overall average q (avg above) is not a valid bound: not drawn.
    q_min, q_avg = r"$q_{\min}$", r"$q_{\mathrm{avg}}$"
    if shaded:
        for name, curve, color in [("per-text bound", ceiling, INK)] + [
                (k, column(rows, "miss_rate", k), c) for k, _, c, _ in reversed(ATTACKERS)]:
            j = int(np.argmax(curve >= 0.5))  # first grid point at or above 1/2; the crossing is interpolated
            half_at = rho[j - 1] + (rho[j] - rho[j - 1]) * (0.5 - curve[j - 1]) / (curve[j] - curve[j - 1])
            fine = np.linspace(0, half_at, 801)
            ax.fill_between(fine, 0, np.interp(fine, rho, curve), color=color, alpha=0.12 if color == INK else 0.28,
                            lw=0, zorder=0)
            ax.plot([half_at, half_at], [0, 0.5], color=color, lw=0.8, ls=":", zorder=1)
            print(f"  {name}: miss rate 1/2 at rho {half_at:.3f}")
        q_min, q_avg = (r"$d(\gamma + \rho \,\|\,$" + q + "$)$" for q in (q_min, q_avg))
    ax.plot(rho, np.ones_like(rho), color=INK, lw=1.4, ls=":", zorder=5, label=q_min)
    ax.plot(rho, ceiling, color=INK, lw=1.4, ls="--", label=q_avg)
    ax.axhline(0.5, color=INK2, lw=0.7, zorder=1, label="half of the texts missed")
    ax.set_ylim(-0.02, 1.04)
    if optimal:
        finish(fig, ax, "miss rate of the optimal detector\n(share of the 500 texts not flagged)", out,
               "miss_rate_optimal")
    else:
        finish(fig, ax, "miss rate (share of the 500 texts not flagged)", out,
               "miss_rate_shaded" if shaded else "miss_rate")


def perplexity(data, out):
    fig, ax = plt.subplots(figsize=(5.25, 4.4))
    run = data / "2026-11-17-llm-text-quality" / "report"
    rows, cross = table(run / "quality.csv"), {r["attacker"]: r for r in table(run / "crossing.csv")}
    attackers(ax, rows, "median", "q25", "q75")
    ax.axhline(float(cross["baseline: watermarked text before any edit"]["median"]), color=INK2, lw=0.8, ls="--",
               zorder=1, label="watermarked text before\nany edit (median)")
    ax.plot([float(cross[k]["rho_half"]) for k, *_ in ATTACKERS], [float(cross[k]["median"]) for k, *_ in ATTACKERS],
            ls="none", marker="o", ms=8, mfc="none", mec=INK, mew=1.0,
            label="edit fraction where this attacker's\nmiss rate reaches 1/2")
    ax.set_yscale("log")
    ticks = [20, 50, 100, 200, 500, 1000, 2000, 5000]
    ax.set_ylim(18, 5000)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    finish(fig, ax, "perplexity under OPT-2.7B (log scale)", out, "perplexity")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/results"), help="folder with the runs' saved outputs")
    ap.add_argument("--out", type=Path, default=Path("data/figures/report"), help="folder for the figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    miss_rate(args.data, args.out)
    miss_rate(args.data, args.out, optimal=True)
    miss_rate(args.data, args.out, shaded=True)
    perplexity(args.data, args.out)


if __name__ == "__main__":
    main()
