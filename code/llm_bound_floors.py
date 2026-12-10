#!/usr/bin/env python
"""Floor-type bounds against the q_avg bound (plans/2026-12-09-llm-bound-floors.md).

CPU-only re-analysis of the report-scheme run's saved arrays (no torch; wmsim.llm is not imported).
Statement under test, derived by the session and not checked by the theory side: for f_t depending only on the history
with gamma <= f_t <= q_t and theta > 0, L(y) = sum_t -ln(1 - f_t (1 - e^-theta)) satisfies
P(S <= s and L(Y) >= l) <= e^(theta s - l). A text is missed at budget j only if S <= s = tau - 1 + j, so the miss rate is
at most F(l) + e^(theta s - l), F(l) = share of texts with L < l. Candidates (q clipped at gamma for A1 to A3):
A0 the parent's q_avg bound (unclipped q, cut-offs 0.260..0.700); A1 f = q; A2 f = c where q - 0.01 >= c, else gamma;
A3 f = largest of 0.40, 0.55, 0.65 at most q - 0.01, else gamma; A4 f = the saved rhs of inequality (2).
Ceiling at budget j: min over theta 0.01..3.00 and l in the texts' L values (ties: smallest theta, then smallest l),
capped at 1 after the choice. "Same texts": chosen and F on all N; "held out": chosen on texts 0..N//2-1, F on the rest.
rho_b = min{ j/T : ceiling at j >= 1/2 } over j = 0..200 (1 if never).
Checks K1 to K4 as in the plan; written to <out>/results/<slug>/checks.csv.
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
from scipy.stats import beta

from wmsim.exponent import kl_bern
from wmsim.util import write_csv

SLUG, FIG = "2026-12-09-llm-bound-floors", "llm_bound_floors"
CUTS = np.round(np.arange(260, 701) / 1000, 3)  # A0's cut-off grid, as in llm_bound_per_text.py
THETAS = np.round(np.arange(1, 301) / 100, 2)  # 0.01 .. 3.00
A2_C = (0.40, 0.50, 0.55, 0.60)
A3_LEVELS = (0.40, 0.55, 0.65)
MARGIN, TOL, JMAX = 0.01, 0.005, 200


def clopper_pearson(k, N):
    """95 % Clopper-Pearson interval; same formula as wmsim.llm.clopper_pearson."""
    return (float(beta.ppf(0.025, k, N - k + 1)) if k else 0.0), (float(beta.ppf(0.975, k + 1, N - k)) if k < N else 1.0)


def choose(L, s):
    """L (texts, thetas). For each s: (value before cap, theta index, l) minimising F(l) + e^(theta s - l)."""
    N = L.shape[0]
    best = np.full(len(s), np.inf)
    bk, bl = np.zeros(len(s), int), np.zeros(len(s))
    with np.errstate(over="ignore"):
        for k, th in enumerate(THETAS):
            Ls = np.sort(L[:, k])
            F = np.searchsorted(Ls, Ls, side="left") / N
            v = F[None, :] + np.exp(th * s[:, None] - Ls[None, :])  # (budget, l), l ascending
            i = v.argmin(1)
            m = v[np.arange(len(s)), i]
            upd = m < best  # strict: keeps the smaller theta on ties
            best[upd], bk[upd], bl[upd] = m[upd], k, Ls[i[upd]]
    return best, bk, bl


def rho_b(ceil, T):
    hit = np.flatnonzero(ceil >= 0.5)
    return hit[0] / T if len(hit) else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default="data/results/2026-11-16-llm-blind-attack/report",
                    help="parent run's outputs: positions.npz, summary.json, miss_rates.csv")
    ap.add_argument("--bound-dir", default="data/results/2026-11-17-llm-bound-per-text",
                    help="per-text bound's outputs: ceiling.csv (for K1)")
    ap.add_argument("--out", default="data", help="writes <out>/results/<slug>/ and <out>/figures/<slug>/")
    ap.add_argument("--texts", type=int, default=500, help="use the first N texts")
    args = ap.parse_args()
    t0 = time.perf_counter()
    run = Path(args.run_dir)
    res_dir, fig_dir = Path(args.out) / "results" / SLUG, Path(args.out) / "figures" / SLUG
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(run / "positions.npz")
    n = args.texts
    gm, cand, y = d["green"][:n], d["cand"][:n], d["y"][:n]
    q, rhs = d["q"][:n].astype(np.float64), d["rhs"][:n].astype(np.float64)
    with open(run / "summary.json") as f:
        parent = json.load(f)
    with open(run / "miss_rates.csv") as f:
        kh = [r for r in csv.DictReader(f) if r["attacker"] == "key holder"]
    tau, (N, T), gamma = int(parent["tau_used"]), y.shape, float(parent["run"]["gamma"])
    grid_rho, grid_j = np.array([float(r["rho"]) for r in kh]), np.array([int(r["budget"]) for r in kh])
    budgets = np.arange(JMAX + 1)
    s = (tau - 1 + budgets).astype(np.float64)
    tr, te = np.arange(N // 2), np.arange(N // 2, N)

    # key holder (fully informed attacker), as in llm_bound_per_text.py
    S = gm[..., 0].sum(1)
    red = ~gm[..., 1:] & (cand != y[..., None])
    G = (gm[..., 0] & red.any(-1)).sum(1)
    missed = S[None, :] - np.minimum(budgets[:, None], G[None, :]) < tau  # (budget, text)
    k_all = missed.sum(1)
    kh_match = np.array_equal(k_all[grid_j], [int(r["missed"]) for r in kh]) if N == 500 else None

    # A0: the parent's q_avg bound
    qbar = q.mean(1)
    tail = np.array([[math.exp(-T * kl_bern((tau - 1 + j) / T, c)) for c in CUTS] for j in budgets])
    F0_all, F0_tr, F0_te = [(qbar[idx] < CUTS[:, None]).mean(1) for idx in (np.arange(N), tr, te)]
    tot = F0_all[None, :] + tail
    b0 = tot.argmin(1)
    cand_ceil = {"A0": {"same": np.minimum(1, tot[budgets, b0]), "cut": CUTS[b0]}}
    b0h = (F0_tr[None, :] + tail).argmin(1)
    cand_ceil["A0"]["held"] = np.minimum(1, F0_te[b0h] + tail[budgets, b0h])
    cand_ceil["A0"]["cut_held"] = CUTS[b0h]

    # A1 to A4: floors f_t
    qc = np.maximum(q, gamma)
    floors = {"A1": qc}
    for c in A2_C:
        floors[f"A2 c={c:.2f}"] = np.where(qc - MARGIN >= c, c, gamma)
    f3 = np.full_like(qc, gamma)
    for lv in A3_LEVELS:  # ascending, so the last level that fits wins
        f3 = np.where(qc - MARGIN >= lv, lv, f3)
    floors["A3"] = f3
    floors["A4"] = rhs
    Ls = {}
    for name, f in floors.items():
        L = -np.log1p(-f[..., None] * (1 - np.exp(-THETAS)))  # (text, T, theta)
        L = L.sum(1)
        Ls[name] = L
        v, k, l = choose(L, s)
        vh, kh_, lh = choose(L[tr], s)
        Fte = (L[te][:, kh_] < lh[None, :]).mean(0)
        cand_ceil[name] = {"same": np.minimum(1, v), "theta": THETAS[k], "l": l, "k": k,
                           "held": np.minimum(1, Fte + np.exp(np.minimum(THETAS[kh_] * s - lh, 700)))}
    names = list(cand_ceil)
    like_qmin = {nm: nm[:2] in ("A2", "A3", "A4") for nm in names}
    rb = {nm: (rho_b(cand_ceil[nm]["same"], T), rho_b(cand_ceil[nm]["held"], T)) for nm in names}

    # checks
    lo_grid = np.array([clopper_pearson(int(k_all[j]), N)[0] for j in grid_j])
    checks = []
    if N == 500:
        with open(Path(args.bound_dir) / "ceiling.csv") as f:
            pc = list(csv.DictReader(f))
        assert [int(r["budget"]) for r in pc] == list(grid_j)
        diff = np.abs(cand_ceil["A0"]["same"][grid_j] - np.array([float(r["combined_ceiling"]) for r in pc]))
        checks.append({"check": "K1", "statement": "A0 same-texts ceiling equals the parent's combined_ceiling at the "
                       "21 grid rho within 1e-9 (largest |difference|)", "value": float(diff.max()),
                       "reference": 1e-9, "pass": bool(diff.max() <= 1e-9), "note": ""})
    else:
        checks.append({"check": "K1", "statement": "skipped (N < 500)", "value": "", "reference": 1e-9,
                       "pass": True, "note": f"N = {N}"})
    k2_fail = [(nm, grid_rho[i]) for nm in names for i, j in enumerate(grid_j)
               if lo_grid[i] > cand_ceil[nm]["same"][j]]
    k2_marg = min(((cand_ceil[nm]["same"][j] - lo_grid[i], nm, grid_rho[i]) for nm in names
                   for i, j in enumerate(grid_j) if cand_ceil[nm]["same"][j] < 1), default=(np.nan, "", np.nan))
    checks.append({"check": "K2", "statement": "the key holder's 95 % CP lower limit is not above any candidate's "
                   "same-texts ceiling at any grid rho (failing cells)", "value": len(k2_fail), "reference": 0,
                   "pass": not k2_fail, "note": f"smallest ceiling - lower limit where ceiling < 1: {k2_marg[0]:.4g} "
                   f"({k2_marg[1]}, rho {k2_marg[2]:g}); missed counts from S - min(j, G) on the {N} loaded texts"
                   + ("" if kh_match is None else f"; equal to the parent's key-holder rows: {kh_match}")})
    c = {nm: cand_ceil[nm]["same"] for nm in names}
    for lab, a, b in (("A1 <= A3", "A1", "A3"), ("A3 <= A2 c=0.55", "A3", "A2 c=0.55"), ("A1 <= A0", "A1", "A0"),
                      ("A1 <= A4 (reported only)", "A1", "A4")):
        exc = c[a] - c[b]
        bad = int((exc > TOL).sum())
        checks.append({"check": "K3" if "reported" not in lab else "K3 info",
                       "statement": f"{lab} + 0.005 at every budget 0..200 (budgets exceeding)", "value": bad,
                       "reference": 0, "pass": True if "reported" in lab else bad == 0,
                       "note": f"largest {a} - {b}: {exc.max():.4g} at budget {int(exc.argmax())}"})
    k4_rows, k4_fail = [], 0
    for nm in names[1:]:
        cc = cand_ceil[nm]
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
    checks.append({"check": "K4", "statement": "for A1 to A4 at the same-texts (theta, l), at each grid rho the 95 % "
                   "lower limit of the share with L >= l and S <= s is not above e^(theta s - l) (failing cells)",
                   "value": k4_fail, "reference": 0, "pass": k4_fail == 0,
                   "note": f"worst lower limit / bound among bounds < 1: {worst4['candidate']}, rho {worst4['rho']:g}, "
                           f"{worst4['count']} of {N}, {worst4['ci_lo']:.3g} against {worst4['bound']:.3g}"})
    all_pass = all(x["pass"] for x in checks)
    beats = {nm: (round(rb[nm][0] * T) >= round(rb["A0"][0] * T) + 1 and rb[nm][1] >= rb["A0"][1] - 1e-12)
             for nm in names[1:]}
    floor_win = [nm for nm in beats if beats[nm] and like_qmin[nm]]
    verdict = "FAIL" if not all_pass else "PASS" if floor_win else "PARTIAL PASS" if beats["A1"] else "FAIL"

    # outputs
    rows = []
    for j in budgets:
        r = {"budget": int(j), "rho": j / T, "key_holder_missed": int(k_all[j]), "key_holder_rate": k_all[j] / N}
        for nm in names:
            r[f"{nm} same"], r[f"{nm} held"] = cand_ceil[nm]["same"][j], cand_ceil[nm]["held"][j]
        r["A0 cut_off"] = cand_ceil["A0"]["cut"][j]
        for nm in names[1:]:
            r[f"{nm} theta"], r[f"{nm} l"] = cand_ceil[nm]["theta"][j], cand_ceil[nm]["l"][j]
        rows.append(r)
    write_csv(res_dir / "ceilings.csv", rows)
    write_csv(res_dir / "checks.csv", checks)
    write_csv(res_dir / "k4.csv", k4_rows)
    table = [{"candidate": nm, "like_q_min": "yes" if like_qmin[nm] else "no", "rho_b_same": rb[nm][0],
              "rho_b_held": rb[nm][1], "ceil_rho0": c[nm][0], "ceil_rho005": c[nm][10], "ceil_rho010": c[nm][20],
              "theta_rho010": "-" if nm == "A0" else cand_ceil[nm]["theta"][20],
              "l_rho010": "-" if nm == "A0" else cand_ceil[nm]["l"][20],
              "cut_off_rho010": cand_ceil["A0"]["cut"][20] if nm == "A0" else "",
              "beats_A0": "" if nm == "A0" else beats[nm]} for nm in names]
    write_csv(res_dir / "candidates.csv", table)

    # figure
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, gridc, surf = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
    sel = budgets <= 60
    x = budgets[sel] / T
    fig, ax = plt.subplots(figsize=(8.6, 9.6), facecolor=surf)
    ax.set_facecolor(surf)
    ax.plot(x, k_all[sel] / N, color="#1baf7a", lw=2.5,
            label="fully informed attacker, measured miss rate: knows every green list, swaps green tokens for red")
    styles = {"A0": ("#0b0b0b", "-", "A0, the report's bound with each text's average q (q_avg): reference"),
              "A1": ("#c0392b", "-", "A1, every position's own q (f_t = q_t): needs the whole profile, not like q_min"),
              "A3": ("#2e64c8", "-", "A3, floor at four levels (f_t = 0.25, 0.40, 0.55 or 0.65 below q_t): like q_min"),
              "A4": ("#8e44ad", "-", "A4, proven floor from the model's probabilities (f_t = right side of "
                                     "inequality (2)): like q_min")}
    for i, cc in enumerate(A2_C):
        styles[f"A2 c={cc:.2f}"] = ("#d68910", (0, (1 + i, 1 + i)),
                                    f"A2, floor at two levels, cut-off c = {cc:.2f} (f_t = c where q_t is above c, "
                                    f"else γ): like q_min")
    for nm in names:
        col, ls, lab = styles[nm]
        ax.plot(x, c[nm][sel], color=col, ls=ls, lw=1.8, label=textwrap.fill(lab + f"; ρ_b {rb[nm][0]:.3f}", 95))
    ax.axhline(0.5, color=ink2, lw=0.8)
    ax.set_xlim(0, x[-1])
    ax.set_ylim(0, 1.02)
    ax.grid(color=gridc, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=ink2, labelsize=10)
    ax.set_xlabel(f"edit fraction (share of the {T} tokens replaced)", color=ink2, fontsize=11)
    ax.set_ylabel(f"miss rate or its upper bound (ceiling)\nshare of the {N} watermarked texts not flagged",
                  color=ink2, fontsize=11)
    ax.set_title("Ceilings on the miss rate from per-position floors (f_t) against the q_avg bound", color=ink,
                 fontsize=12)
    note = (f"OPT-1.3B, {N} texts of {T} tokens; green share γ = {gamma:g}, bias δ = {parent['run']['delta']:g}; the "
            f"detector flags at least τ = {tau} green tokens. q_t: chance the watermarked token at t is green. Each "
            "ceiling is F(l) + exp(θ·s − l), minimised over θ and l on the same texts: L = Σ_t −ln(1 − f_t(1 − e^−θ)), "
            "F(l) the share of texts with L below l, s = τ − 1 + edits. ρ_b: smallest edit fraction where the ceiling "
            "reaches 1/2 (grey line). The fully informed attacker reaches 1/2 at "
            f"{parent['rho_half']['key holder']:.3f}. Derived by the session, not checked by the theory side.")
    fig.tight_layout(rect=(0, 0.42, 1, 1))
    x0 = ax.get_position().x0
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(x0 - 0.01, 0.41), frameon=False,
               fontsize=9, labelcolor=ink)
    fig.text(x0, 0.012, textwrap.fill(note, 100, break_on_hyphens=False), ha="left", va="bottom", color=ink2,
             fontsize=9.5)
    fig_path = fig_dir / f"{FIG}.png"
    fig.savefig(fig_path, dpi=150, facecolor=surf)
    plt.close(fig)
    copied = None
    if Path(args.out) == Path("data"):
        copied = Path("results/figures") / f"{SLUG}-ceilings.png"
        shutil.copy(fig_path, copied)

    wall = time.perf_counter() - t0
    summary = {"tau": tau, "T": T, "texts": N, "split": [len(tr), len(te)], "verdict": verdict,
               "rho_b": {nm: {"same": rb[nm][0], "held": rb[nm][1]} for nm in names}, "beats_A0": beats,
               "checks": [{k: x[k] for k in ("check", "statement", "value", "pass")} for x in checks],
               "run": {**vars(args), "python": platform.python_version(), "numpy": np.__version__,
                       "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                       "platform": platform.platform(), "wall_time_s": wall}}
    with open(res_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"tau {tau} of T {T}, {N} texts (split {len(tr)} / {len(te)}); key holder rho_1/2 (parent) "
          f"{parent['rho_half']['key holder']:.4f}")
    print(f"{'candidate':<12} q_min-like  rho_b same  rho_b held  ceil rho0  ceil 0.05  ceil 0.10  theta 0.10  "
          f"l 0.10   beats A0")
    for t in table:
        print(f"{t['candidate']:<12} {t['like_q_min']:<10}  {t['rho_b_same']:.3f}       {t['rho_b_held']:.3f}       "
              f"{t['ceil_rho0']:.4f}     {t['ceil_rho005']:.4f}     {t['ceil_rho010']:.4f}     "
              f"{t['theta_rho010'] if t['theta_rho010'] == '-' else format(t['theta_rho010'], '.2f'):<10}  "
              f"{t['l_rho010'] if t['l_rho010'] == '-' else format(t['l_rho010'], '.3f'):<8} {t['beats_A0']}"
              + (f"  (cut-off {t['cut_off_rho010']:.3f})" if t["candidate"] == "A0" else ""))
    print("grid ceilings (same texts | held out):")
    for i, j in enumerate(grid_j[grid_rho <= 0.3 + 1e-9]):
        print(f"  rho {j / T:<4g} j {j:>3} missed {k_all[j]:>3} lo {lo_grid[i]:.4f}  " + "  ".join(
            f"{nm} {c[nm][j]:.3f}|{cand_ceil[nm]['held'][j]:.3f}" for nm in names))
    for x_ in checks:
        print(f"check {x_['check']:<8} {'PASS' if x_['pass'] else 'FAIL'}  {x_['statement']}: {x_['value']}  "
              f"[{x_['note']}]")
    print(f"verdict {verdict}; floor-type winners: {floor_win or 'none'}")
    print(f"wrote {res_dir}/ and {fig_path}" + (f" -> {copied}" if copied else "") + f"; wall time {wall:.1f} s")


if __name__ == "__main__":
    main()
