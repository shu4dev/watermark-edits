#!/usr/bin/env python
"""Finer floors on q_t against the q_avg bound (plans/2026-12-09-llm-bound-fine-floors.md).

CPU-only, same inputs, statement, ceilings, split and tie-breaks as code/llm_bound_floors.py (imported for CUTS, THETAS,
clopper_pearson, choose, rho_b). Candidates: f_t = the largest level of gamma + k h (levels built in thousandths, up to 1)
that is at most q_t - m, never below gamma; q_t is the saved q clipped to at least gamma. h in 0.10, 0.05, 0.02, 0.01,
0.005 and m in 0.01, 0: ten candidates. A0 (q_avg) and A1 (f_t = q_t) recomputed as references.
P, the candidate for the bar: h 0.01, m 0. Comparisons in whole tokens, round(rho_b T).
K1 A0 and A1 equal the parent's ceilings.csv at all 201 budgets, same texts and held out, within 1e-9 (skipped if N < 500).
K2 key holder's CP lower limit not above any same-texts ceiling at the grid rho. K3 ordering of same-texts ceilings at
every budget with 0.005 tolerance. K4 the parent's joint check for A1 and every candidate.
--bound-dir is accepted only for parity with the parent; K1 reads --parent-dir/ceilings.csv.
"""
import argparse
import csv
import json
import math
import platform
import shutil
import textwrap
import time
from pathlib import Path

import matplotlib
import numpy as np
import scipy

from llm_bound_floors import CUTS, THETAS, clopper_pearson, choose, rho_b
from wmsim.exponent import kl_bern
from wmsim.util import write_csv

SLUG, FIG = "2026-12-09-llm-bound-fine-floors", "llm_bound_fine_floors"
STEPS, MARGINS = (0.10, 0.05, 0.02, 0.01, 0.005), (0.01, 0.0)
P = "h 0.01 m 0"
TOL, JMAX = 0.005, 200


def cname(h, m):
    return f"h {h:g} m {m:g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default="data/results/2026-11-16-llm-blind-attack/report",
                    help="parent run's outputs: positions.npz, summary.json, miss_rates.csv")
    ap.add_argument("--bound-dir", default="data/results/2026-11-17-llm-bound-per-text",
                    help="unused; kept for parity with llm_bound_floors.py")
    ap.add_argument("--parent-dir", default="data/results/2026-12-09-llm-bound-floors",
                    help="llm_bound_floors.py outputs: ceilings.csv (for K1)")
    ap.add_argument("--out", default="data", help="writes <out>/results/<slug>/ and <out>/figures/<slug>/")
    ap.add_argument("--texts", type=int, default=500, help="use the first N texts")
    args = ap.parse_args()
    t0 = time.perf_counter()
    run = Path(args.run_dir)
    res_dir, fig_dir = Path(args.out) / "results" / SLUG, Path(args.out) / "figures" / SLUG
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # inputs, S, G, key holder: as in llm_bound_floors.py
    d = np.load(run / "positions.npz")
    n = args.texts
    gm, cand, y = d["green"][:n], d["cand"][:n], d["y"][:n]
    q = d["q"][:n].astype(np.float64)
    with open(run / "summary.json") as f:
        parent = json.load(f)
    with open(run / "miss_rates.csv") as f:
        kh = [r for r in csv.DictReader(f) if r["attacker"] == "key holder"]
    tau, (N, T), gamma = int(parent["tau_used"]), y.shape, float(parent["run"]["gamma"])
    grid_rho, grid_j = np.array([float(r["rho"]) for r in kh]), np.array([int(r["budget"]) for r in kh])
    budgets = np.arange(JMAX + 1)
    s = (tau - 1 + budgets).astype(np.float64)
    tr, te = np.arange(N // 2), np.arange(N // 2, N)
    S = gm[..., 0].sum(1)
    red = ~gm[..., 1:] & (cand != y[..., None])
    G = (gm[..., 0] & red.any(-1)).sum(1)
    missed = S[None, :] - np.minimum(budgets[:, None], G[None, :]) < tau  # (budget, text)
    k_all = missed.sum(1)
    kh_tok = round(parent["rho_half"]["key holder"] * T)

    # A0: the parent's q_avg bound
    qbar = q.mean(1)
    tail = np.array([[math.exp(-T * kl_bern((tau - 1 + j) / T, c)) for c in CUTS] for j in budgets])
    F0_all, F0_tr, F0_te = [(qbar[idx] < CUTS[:, None]).mean(1) for idx in (np.arange(N), tr, te)]
    tot = F0_all[None, :] + tail
    b0 = tot.argmin(1)
    cc_ = {"A0": {"same": np.minimum(1, tot[budgets, b0])}}
    b0h = (F0_tr[None, :] + tail).argmin(1)
    cc_["A0"]["held"] = np.minimum(1, F0_te[b0h] + tail[budgets, b0h])

    # A1 and the ten floors
    qc = np.maximum(q, gamma)
    floors, meta = {"A1": qc}, {"A0": ("-", "-", "-"), "A1": ("-", "-", "-")}
    g_m = round(gamma * 1000)
    for h in STEPS:
        levels = np.arange(g_m, 1001, round(h * 1000)) / 1000  # explicit thousandths, gamma .. <= 1
        for m in MARGINS:
            idx = np.maximum(np.searchsorted(levels, qc - m, side="right") - 1, 0)  # largest level <= q - m
            floors[cname(h, m)] = levels[idx]
            meta[cname(h, m)] = (h, m, len(levels))
    fmax_excess = max(float((f - qc).max()) for f in floors.values())
    Ls = {}
    for name, f in floors.items():
        L = -np.log1p(-f[..., None] * (1 - np.exp(-THETAS)))  # (text, T, theta)
        L = L.sum(1)
        Ls[name] = L
        v, k, l = choose(L, s)
        vh, kh_, lh = choose(L[tr], s)
        Fte = (L[te][:, kh_] < lh[None, :]).mean(0)
        cc_[name] = {"same": np.minimum(1, v), "theta": THETAS[k], "l": l, "k": k,
                     "held": np.minimum(1, Fte + np.exp(np.minimum(THETAS[kh_] * s - lh, 700)))}
    names = list(cc_)
    rb = {nm: (rho_b(cc_[nm]["same"], T), rho_b(cc_[nm]["held"], T)) for nm in names}
    tok = {nm: (round(rb[nm][0] * T), round(rb[nm][1] * T)) for nm in names}
    c = {nm: cc_[nm]["same"] for nm in names}

    # checks
    checks = []
    pfile = Path(args.parent_dir) / "ceilings.csv"
    if N == 500:
        with open(pfile) as f:
            pc = list(csv.DictReader(f))
        assert [int(r["budget"]) for r in pc] == list(budgets)
        diff = max(float(np.abs(cc_[nm][v] - np.array([float(r[f"{nm} {v}"]) for r in pc])).max())
                   for nm in ("A0", "A1") for v in ("same", "held"))
        checks.append({"check": "K1", "statement": "A0 and A1 equal the parent's ceilings.csv at all 201 budgets, same "
                       "texts and held out, within 1e-9 (largest |difference|)", "value": diff, "reference": 1e-9,
                       "pass": diff <= 1e-9, "note": str(pfile)})
    else:
        checks.append({"check": "K1", "statement": "skipped (N < 500)", "value": "", "reference": 1e-9,
                       "pass": True, "note": f"N = {N}"})
    lo_grid = np.array([clopper_pearson(int(k_all[j]), N)[0] for j in grid_j])
    k2_fail = [(nm, grid_rho[i]) for nm in names for i, j in enumerate(grid_j) if lo_grid[i] > c[nm][j]]
    k2_marg = min(((c[nm][j] - lo_grid[i], nm, grid_rho[i]) for nm in names
                   for i, j in enumerate(grid_j) if c[nm][j] < 1), default=(np.nan, "", np.nan))
    checks.append({"check": "K2", "statement": "the key holder's 95 % CP lower limit is not above any candidate's "
                   "same-texts ceiling at any grid rho (failing cells)", "value": len(k2_fail), "reference": 0,
                   "pass": not k2_fail, "note": f"{len(names) * len(grid_j)} cells; smallest ceiling - lower limit where "
                   f"ceiling < 1: {k2_marg[0]:.4g} ({k2_marg[1]}, rho {k2_marg[2]:g})"})
    pairs = [("A1", cname(h, 0.0)) for h in STEPS] + [(cname(h, 0.0), cname(h, 0.01)) for h in STEPS]
    for m in MARGINS:
        for a, b in ((0.005, 0.01), (0.01, 0.02), (0.01, 0.05), (0.05, 0.10)):
            pairs.append((cname(a, m), cname(b, m)))
    k3_bad, k3_worst = 0, (-np.inf, "", 0)
    for a, b in pairs:
        exc = c[a] - c[b]
        k3_bad += int((exc > TOL).sum())
        if exc.max() > k3_worst[0]:
            k3_worst = (float(exc.max()), f"{a} <= {b}", int(exc.argmax()))
    checks.append({"check": "K3", "statement": f"{len(pairs)} orderings of same-texts ceilings (A1 <= each m 0; m 0 <= "
                   "m 0.01 at each h; h 0.005 <= 0.01 <= 0.02 and 0.01 <= 0.05 <= 0.10 at each m) + 0.005 at every "
                   "budget 0..200 (budget-pairs exceeding)", "value": k3_bad, "reference": 0, "pass": k3_bad == 0,
                   "note": f"largest excess {k3_worst[0]:.4g} ({k3_worst[1]}, budget {k3_worst[2]})"})
    k4_rows, k4_fail = [], 0
    for nm in names[1:]:
        cc = cc_[nm]
        for i, j in enumerate(grid_j):
            th, l = cc["theta"][j], cc["l"][j]
            kk = int(((Ls[nm][:, cc["k"][j]] >= l) & (S <= s[j])).sum())
            a_, b_ = clopper_pearson(kk, N)
            bound = math.exp(min(th * s[j] - l, 700))
            fails = a_ > bound
            k4_fail += fails
            k4_rows.append({"candidate": nm, "rho": grid_rho[i], "budget": int(j), "theta": th, "l": l,
                            "count": kk, "share": kk / N, "ci_lo": a_, "bound": bound, "fails": bool(fails)})
    worst4 = max((x for x in k4_rows if x["bound"] < 1), key=lambda x: x["ci_lo"] / x["bound"])
    checks.append({"check": "K4", "statement": "for A1 and the ten candidates at the same-texts (theta, l), at each grid "
                   "rho the 95 % lower limit of the share with L >= l and S <= s is not above e^(theta s - l) "
                   "(failing cells)", "value": k4_fail, "reference": 0, "pass": k4_fail == 0,
                   "note": f"{len(k4_rows)} cells; worst lower limit / bound among bounds < 1: {worst4['candidate']}, "
                           f"rho {worst4['rho']:g}, {worst4['count']} of {N}, {worst4['ci_lo']:.3g} against "
                           f"{worst4['bound']:.3g}"})
    all_pass = all(x["pass"] for x in checks)
    (ps, ph), (as_, ah) = tok[P], tok["A0"]
    verdict = ("FAIL" if not all_pass or ps < as_ or ph < ah else "PASS" if ps >= as_ + 1 else "PARTIAL PASS")
    reaches = {nm: tok[nm][0] >= as_ and tok[nm][1] >= ah for nm in names}
    coarsest = {m: next((h for h in STEPS if reaches[cname(h, m)]), None) for m in MARGINS}

    # outputs
    rows = []
    for j in budgets:
        r = {"budget": int(j), "rho": j / T, "key_holder_missed": int(k_all[j]), "key_holder_rate": k_all[j] / N}
        for nm in names:
            r[f"{nm} same"], r[f"{nm} held"] = cc_[nm]["same"][j], cc_[nm]["held"][j]
        rows.append(r)
    write_csv(res_dir / "ceilings.csv", rows)
    write_csv(res_dir / "checks.csv", checks)
    write_csv(res_dir / "k4.csv", k4_rows)
    table = [{"candidate": nm, "h": meta[nm][0], "m": meta[nm][1], "levels": meta[nm][2],
              "rho_b_same": rb[nm][0], "rho_b_held": rb[nm][1], "tokens_same": tok[nm][0], "tokens_held": tok[nm][1],
              "ceil_rho010": c[nm][20], "reaches_A0": reaches[nm]} for nm in names]
    write_csv(res_dir / "candidates.csv", table)

    # figure
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, gridc, surf = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(8.6, 8.2), facecolor=surf)
    ax.set_facecolor(surf)
    ax.axhline(kh_tok, color="#1baf7a", lw=2.2, label=f"fully informed attacker (knows every green list): its measured "
               f"miss rate reaches 1/2 at {kh_tok} edits [ρ_1/2]")
    ax.axhline(tok["A1"][0], color="#c0392b", lw=1.6, ls="--", label=f"A1, every position's own q_t [f_t = q_t]: "
               f"{tok['A1'][0]} edits, the best any floor at or below q_t can reach")
    ax.axhline(tok["A0"][0], color=ink, lw=1.6, ls=":", label=f"A0, the report's bound with each text's average q "
               f"[q_avg]: {tok['A0'][0]} edits, the reference to match or beat")
    for m, col, mk in ((0.01, "#d68910", "s"), (0.0, "#2e64c8", "o")):
        ys = [tok[cname(h, m)][0] for h in STEPS]
        ax.plot(STEPS, ys, color=col, marker=mk, lw=1.8, ms=7,
                label=f"floor on an even grid of levels, safety margin {m:g} below q_t [m = {m:g}]")
        for h, yv in zip(STEPS, ys):
            ax.annotate(str(yv), (h, yv), textcoords="offset points", xytext=(0, 8 if m == 0 else -15),
                        ha="center", color=col, fontsize=9,
                        bbox=dict(boxstyle="square,pad=0.1", fc=surf, ec="none"))
    ax.set_xscale("log")
    ax.set_xticks(STEPS)
    ax.set_xticklabels([f"{h:g}\n({meta[cname(h, 0.0)][2]} levels)" for h in STEPS])
    ax.invert_xaxis()
    ax.set_ylim(0, kh_tok + 6)
    ax.grid(color=gridc, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=ink2, labelsize=10)
    ax.set_xlabel("spacing between floor levels [step h], log scale, finer to the right", color=ink2, fontsize=11)
    ax.set_ylabel(f"edits the bound tolerates, out of {T} tokens\n[ρ_b T: fewest edits where the miss-rate "
                  "ceiling reaches 1/2]", color=ink2, fontsize=11)
    ax.set_title("How fine must a floor on q_t be to match the q_avg bound?", color=ink, fontsize=12)
    note = (f"OPT-1.3B, {N} texts of {T} tokens; green share γ = {gamma:g}, bias δ = {parent['run']['delta']:g}; "
            f"detector flags at least τ = {tau} green tokens. q_t: chance the watermarked token at position t is green; "
            "A1 and the floors clip it to at least γ, A0 does not. Floor f_t: the largest level γ + k·h at most "
            "q_t − m, never below γ. All values are on the same texts that chose the bound's parameters. A1 and the floors use the ceiling "
            "F(l) + exp(θ·s − l) with L = Σ_t −ln(1 − f_t(1 − e^−θ)); A0 uses the parent's F(c) + Chernoff tail at the "
            "best cut-off c on q_avg. Derived by the session, not checked by the theory side.")
    fig.tight_layout(rect=(0, 0.29, 1, 1))
    x0 = ax.get_position().x0
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(x0 - 0.01, 0.275), frameon=False,
               fontsize=9, labelcolor=ink)
    fig.text(x0, 0.012, textwrap.fill(note, 100, break_on_hyphens=False), ha="left", va="bottom", color=ink2,
             fontsize=9.5)
    fig_path = fig_dir / f"{FIG}.png"
    fig.savefig(fig_path, dpi=150, facecolor=surf)
    plt.close(fig)
    copied = None
    if Path(args.out) == Path("data"):
        copied = Path("results/figures") / f"{SLUG}-steps.png"
        shutil.copy(fig_path, copied)

    wall = time.perf_counter() - t0
    summary = {"tau": tau, "T": T, "texts": N, "split": [len(tr), len(te)], "verdict": verdict, "P": P,
               "rho_b": {nm: {"same": rb[nm][0], "held": rb[nm][1]} for nm in names},
               "tokens": {nm: {"same": tok[nm][0], "held": tok[nm][1]} for nm in names},
               "coarsest_step_reaching_A0": {str(m): coarsest[m] for m in MARGINS},
               "max_f_minus_q": fmax_excess, "key_holder_tokens": kh_tok,
               "checks": [{k: x[k] for k in ("check", "statement", "value", "pass")} for x in checks],
               "run": {**vars(args), "python": platform.python_version(), "numpy": np.__version__,
                       "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                       "platform": platform.platform(), "wall_time_s": wall}}
    with open(res_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"tau {tau} of T {T}, {N} texts (split {len(tr)} / {len(te)}); key holder rho_1/2 "
          f"{parent['rho_half']['key holder']:.4f} ({kh_tok} tokens); largest f_t - q_t over all floors {fmax_excess:g}")
    print(f"{'candidate':<14} {'h':>6} {'m':>5} {'levels':>6}  rho_b same  rho_b held  tok same  tok held  ceil 0.10")
    for t in table:
        print(f"{t['candidate']:<14} {t['h']!s:>6} {t['m']!s:>5} {t['levels']!s:>6}  {t['rho_b_same']:.3f}       "
              f"{t['rho_b_held']:.3f}       {t['tokens_same']:>3}       {t['tokens_held']:>3}      "
              f"{t['ceil_rho010']:.4f}")
    for x_ in checks:
        print(f"check {x_['check']:<3} {'PASS' if x_['pass'] else 'FAIL'}  {x_['statement']}: {x_['value']}  "
              f"[{x_['note']}]")
    print(f"coarsest step reaching A0 (same >= {as_} and held >= {ah} tokens): "
          + ", ".join(f"m {m:g}: {coarsest[m]}" for m in MARGINS))
    print(f"P ({P}): {ps} / {ph} tokens against A0 {as_} / {ah}; verdict {verdict}")
    print(f"wrote {res_dir}/ and {fig_path}" + (f" -> {copied}" if copied else "") + f"; wall time {wall:.1f} s")


if __name__ == "__main__":
    main()
