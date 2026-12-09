#!/usr/bin/env python
"""The report's optimal no-edit detector against the green count on the same texts (plans/2026-12-09-llm-optimal-detector.md).

Sequences: the parent run's (plans/2026-11-16-llm-blind-attack.md, report's scheme) unedited texts and the three
attackers' edits at every grid budget, rebuilt with llm_quality.replay and llm_quality.edited; each distinct sequence
is scored once. Statistic of a sequence z with key k (report, subsection "The exact exponent with no edits"):
T = sum_t [delta 1{z_t in G_t} - ln(1 + (e^delta - 1) U_t)], U_t = sum_{v in G_t} p_t(v), p_t = OPT-1.3B's law given
the prompt and z_<t. Threshold theta(z): the ceil((1 - alpha)(R + 1))-th smallest of R draws sum_t X_{t, m_r(t)},
X_{t,m} = delta B_m(z_t) - ln(1 + (e^delta - 1) sum_v B_m(v) p_t(v)), over the parent's M shared lists B_m with m_r(t)
uniform; the same index draws serve every sequence. T flags z when T > theta(z); the green count flags at the
parent's tau_used.
Checks: C1 replay (all parent texts, before --texts slices), C2 q_t against the saved q (1e-4), C3 null (20 fresh keys
per unedited text), C4 Monte Carlo halves (key holder, 0.015), C5 no-edit prefixes (T misses at most 15 more texts).
Writes <out>/results/<slug>/{miss_rates,rho_half,prefixes,checks}.csv, summary.json, scores.npz and
<out>/figures/<slug>/llm_optimal_detector.png.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from llm_edits import greens
from llm_quality import edited, read_csv, replay
from wmsim import llm
from wmsim.greencount import threshold
from wmsim.util import write_csv

SLUG, PARENT = "2026-12-09-llm-optimal-detector", "2026-11-16-llm-blind-attack"
PREFIXES, NULL_KEYS, CHUNK = (25, 50, 100, 200), 20, 10_000
C2_TOL, C4_TOL, C5_TOL = 1e-4, 0.015, 15


def kth(draws, alpha):
    """theta: the ceil((1 - alpha)(R + 1))-th smallest of R draws along dim 0."""
    R = draws.shape[0]
    return draws.kthvalue(min(R, math.ceil((1 - alpha) * (R + 1))), 0).values


def share(rh):
    """Key share, nan when a rho_half is missing or the denominator is 0 (smoke runs)."""
    a, b, c = rh["random"], rh["key-blind"], rh["key holder"]
    den = a - c
    return float((a - b) / den) if np.isfinite([a, b, c]).all() and den != 0 else float("nan")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0, help="the parent run's seed; also seeds the draws and null keys")
    ap.add_argument("--lists", type=int, default=16_384, help="M, the parent's shared lists")
    ap.add_argument("--draws", type=int, default=100_000, help="R, Monte Carlo draws per sequence")
    ap.add_argument("--batch", type=int, default=8, help="sequences of one text per forward pass")
    ap.add_argument("--texts", type=int, default=None, help="score only the first N texts (smoke); default all")
    ap.add_argument("--run-root", default="data", help=f"reads <run-root>/results/{PARENT}/report/")
    ap.add_argument("--out", default="data", help="writes <out>/results/<slug>/ and <out>/figures/<slug>/")
    args = ap.parse_args()
    t_start = last = time.perf_counter()
    timing = {}

    def lap(name):
        nonlocal last
        timing[name], last = round(time.perf_counter() - last, 1), time.perf_counter()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    src = Path(args.run_root) / "results" / PARENT / "report"
    res_dir, fig_dir = Path(args.out) / "results" / SLUG, Path(args.out) / "figures" / SLUG
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(src / "positions.npz"))
    run = json.loads((src / "summary.json").read_text())
    par = read_csv(src / "miss_rates.csv")
    gamma, delta, alpha, n = (run["run"][k] for k in ("gamma", "delta", "alpha", "n"))
    tau = run["tau_used"]
    seeds = [int(s) for s in np.random.SeedSequence(args.seed).generate_state(4)]
    assert (d["cand"] != d["y"][..., None]).all(), "stale parent: a candidate equals y_t"
    assert seeds[:3] == run["run"]["seeds_np_torch_lists"], f"--seed {args.seed} is not the parent run's seed"
    assert args.lists == run["run"]["lists"], f"--lists {args.lists} is not the parent's {run['run']['lists']}"
    s_torch, s_lists, s_null = seeds[1], seeds[2], seeds[3]

    # C1: the replayed edits are the ones the detector saw (all the parent's texts)
    keys, attacks, parent, table = replay("report", d, gamma, args.seed)
    checks = [{"check": "C1 keys", "statement": "replayed text keys equal the parent's saved keys",
               "value": int((keys == d["keys"]).sum()), "reference": len(keys),
               "pass": bool((keys == d["keys"]).all()), "note": ""}]
    for name, (rank, col) in attacks.items():
        cells, bad = [r for r in par if r["attacker"] == name], []
        for r in cells:
            counts, used = parent.green_counts(rank, col, table, int(r["budget"]))
            mine = (int((counts < tau).sum()), float(used.mean()), int(used.max()))
            ref = (int(r["missed"]), float(r["edits_mean"]), int(r["edits_max"]))
            if mine != ref:
                bad.append(f"rho {r['rho']}: {mine} against {ref}")
        checks.append({"check": "C1 replay", "statement": f"{name}: missed count at tau {tau}, mean and max edits "
                                                          f"equal the parent's at every grid rho",
                       "value": len(cells) - len(bad), "reference": len(cells), "pass": not bad,
                       "note": "; ".join(bad[:3])})
    if not all(c["pass"] for c in checks):
        write_csv(res_dir / "checks.csv", checks)
        raise SystemExit("C1 failed:\n" + "\n".join(f"{c['statement']} {c['note']}" for c in checks if not c["pass"]))
    names = list(attacks)
    rhos = np.array([float(r["rho"]) for r in par if r["attacker"] == "random"])
    budgets = [int(r["budget"]) for r in par if r["attacker"] == "random"]
    assert budgets[0] == 0
    lap("replay_s")

    texts = len(d["y"]) if args.texts is None else args.texts
    prompts, idx = torch.as_tensor(d["prompts"][:texts]), np.concatenate([d["y"][..., None], d["cand"]], -1)[:texts]
    Z = np.stack([[edited(rank[:texts], col[:texts], idx, j) for j in budgets] for rank, col in attacks.values()])
    used = np.stack([[parent.green_counts(rank[:texts], col[:texts], table[:texts], j)[1] for j in budgets]
                     for rank, col in attacks.values()])
    gc_ref = np.stack([[parent.green_counts(rank[:texts], col[:texts], table[:texts], j)[0] for j in budgets]
                       for rank, col in attacks.values()])

    tok, model = llm.load_model(device)
    V, M, R = model.config.vocab_size, args.lists, args.draws
    B = list(llm.lists(V, gamma, M, s_lists, device))
    gen = torch.Generator(device).manual_seed(s_torch)
    draw_idx = [torch.randint(M, (n, min(CHUNK, R - s)), generator=gen, device=device) for s in range(0, R, CHUNK)]
    prefixes = [p for p in PREFIXES if p <= n]
    stops = sorted(set(prefixes) | {n})
    null_rng = np.random.default_rng(s_null)
    e1 = math.expm1(delta)
    lap("load_s")

    # score every distinct sequence, text by text
    T_all, th_all, th1_all, th2_all, gc_all, where = [], [], [], [], [], np.empty(Z.shape[:3], int)
    pre = {"T": np.zeros((texts, len(prefixes))), "theta": np.zeros((texts, len(prefixes))),
           "gc": np.zeros((texts, len(prefixes)), int)}
    c2_dev, null_T, null_theta = 0.0, [], []
    t_list = t_draw = t_null = 0.0
    for i in range(texts):
        u, inv = np.unique(Z[:, :, i].reshape(-1, n), axis=0, return_inverse=True)
        first = int(inv.reshape(Z.shape[:2])[0, 0])  # the unedited sequence goes first
        order = np.r_[first, np.delete(np.arange(len(u)), first)]
        pos = np.empty(len(u), int)
        pos[order] = np.arange(len(u))
        where[:, :, i] = len(T_all) + pos[inv.reshape(Z.shape[:2])]
        u = u[order]
        assert (u[0] == d["y"][i]).all()
        G = torch.from_numpy(np.stack([greens(keys[i], t, np.arange(V), gamma) for t in range(n)])).to(device)
        Gf = G.float()
        for s in range(0, len(u), args.batch):
            z = torch.as_tensor(u[s:s + args.batch], dtype=torch.long)
            b = len(z)
            p = llm.base_law(model, prompts[i:i + 1].expand(b, -1), z)  # (b, n, V)
            zd = z.to(device)
            Gz = G[torch.arange(n, device=device), zd]  # (b, n)
            a = delta * Gz.float() - torch.log1p(e1 * torch.einsum("bnv,nv->bn", p, Gf))
            t0 = time.perf_counter()
            X = torch.empty(n, M, b, device=device)
            pf, zf, o, qsum = p.reshape(b * n, V), zd.reshape(-1), 0, 0.0
            for Bc in B:
                U = pf @ Bc.T  # (b n, c)
                X[:, o:o + len(Bc)] = (delta * Bc[:, zf].T - torch.log1p(e1 * U)).view(b, n, -1).permute(1, 2, 0)
                if s == 0:
                    qsum = qsum + (math.exp(delta) * U[:n] / (1 + e1 * U[:n])).sum(1)
                o += len(Bc)
            torch.cuda.synchronize() if device == "cuda" else None
            t1 = time.perf_counter()
            draws = {k: [] for k in stops}
            for m in draw_idx:
                acc = torch.zeros(m.shape[1], b, device=device)
                for t in range(n):
                    acc += X[t].index_select(0, m[t])
                    if t + 1 in draws:
                        draws[t + 1].append(acc.clone())
            draws = {k: torch.cat(v) for k, v in draws.items()}
            theta = kth(draws[n], alpha)
            T_all += a.sum(1).tolist()
            th_all += theta.tolist()
            th1_all += kth(draws[n][:R // 2], alpha).tolist()
            th2_all += kth(draws[n][R // 2:], alpha).tolist()
            gc_all += Gz.sum(1).tolist()
            if device == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            t_list, t_draw = t_list + t1 - t0, t_draw + t2 - t1
            if s == 0:  # the unedited text: C2, prefixes, C3
                c2_dev = max(c2_dev, float((qsum / M - torch.as_tensor(d["q"][i], device=device)).abs().max()))
                ca, cg = a[0].cumsum(0), Gz[0].cumsum(0)
                for k, pn in enumerate(prefixes):
                    pre["T"][i, k], pre["gc"][i, k] = float(ca[pn - 1]), int(cg[pn - 1])
                    pre["theta"][i, k] = float(kth(draws[pn][:, 0], alpha))
                for kk in null_rng.integers(2**63, size=NULL_KEYS):
                    Gn = torch.from_numpy(np.stack([greens(kk, t, np.arange(V), gamma) for t in range(n)])).to(device)
                    Un = (p[0] * Gn).sum(-1)
                    null_T.append(float((delta * Gn[torch.arange(n, device=device), zd[0]].float()
                                         - torch.log1p(e1 * Un)).sum()))
                    null_theta.append(th_all[where[0, 0, i]])
                t_null += time.perf_counter() - t2
            del p, X, draws
    T_all, th_all, th1_all, th2_all, gc_all = map(np.array, (T_all, th_all, th1_all, th2_all, gc_all))
    assert (gc_all[where] == gc_ref).all(), "green count from G_t differs from the parent's memberships"
    timing.update(lists_s=round(t_list, 1), draws_s=round(t_draw, 1), null_s=round(t_null, 1))
    lap("score_s")

    # tables
    rows, miss = [], {}
    for det in ("green count", "optimal T"):
        for a_, name in enumerate(names):
            for k, (r, j) in enumerate(zip(rhos, budgets)):
                w = where[a_, k]
                mi = int((gc_all[w] < tau).sum()) if det == "green count" else int((T_all[w] <= th_all[w]).sum())
                lo, hi = llm.clopper_pearson(mi, texts)
                rows.append({"detector": det, "attacker": name, "rho": float(r), "budget": j,
                             "edits_mean": float(used[a_, k].mean()), "edits_max": int(used[a_, k].max()),
                             "within_budget": bool(used[a_, k].max() <= j), "texts": texts, "missed": mi,
                             "miss_rate": mi / texts, "ci_lo": lo, "ci_hi": hi})
            miss[det, name] = np.array([x["miss_rate"] for x in rows[-len(rhos):]])
    rh = {det: {name: llm.rho_half(rhos, miss[det, name]) for name in names} for det in ("green count", "optimal T")}
    shares = {det: share(rh[det]) for det in rh}
    pre_rows = []
    for k, pn in enumerate(prefixes):
        tau_p = threshold(pn, gamma, alpha)[0]
        pre_rows.append({"prefix": pn, "texts": texts, "missed_green_count": int((pre["gc"][:, k] < tau_p).sum()),
                         "tau_green_count": tau_p, "missed_T": int((pre["T"][:, k] <= pre["theta"][:, k]).sum())})

    # checks C2-C5 and the crossing
    kh = names.index("key holder")
    mh = [np.array([(T_all[where[kh, k]] <= th[where[kh, k]]).mean() for k in range(len(rhos))])
          for th in (th1_all, th2_all)]
    c4 = float(np.abs(mh[0] - mh[1]).max())
    c4_full = float(max(np.abs(m - miss["optimal T", "key holder"]).max() for m in mh))
    null_T, null_theta = np.array(null_T), np.array(null_theta)
    kn, trials = int((null_T > null_theta).sum()), NULL_KEYS * texts
    clo, chi = llm.clopper_pearson(kn, trials)
    excess = max(r["missed_T"] - r["missed_green_count"] for r in pre_rows)
    gc200 = [r["missed_green_count"] for r in pre_rows if r["prefix"] == 200]
    checks += [
        {"check": "C2 same law", "statement": "max |q_t from the lists - saved q_t| over the unedited texts",
         "value": c2_dev, "reference": C2_TOL, "pass": c2_dev <= C2_TOL, "note": f"{texts * n} positions"},
        {"check": "C3 null", "statement": f"95 % interval of the flag rate of T under {NULL_KEYS} fresh keys per "
                                          f"unedited text not above alpha", "value": kn / trials, "reference": alpha,
         "pass": clo <= alpha, "note": f"{kn} of {trials} flagged; interval [{clo:.2e}, {chi:.2e}]"},
        {"check": "C4 Monte Carlo", "statement": "max change of the key holder's miss rate under T between thresholds "
                                                 "from the two halves of the draws", "value": c4,
         "reference": C4_TOL, "pass": c4 <= C4_TOL, "note": f"max change of either half against all draws {c4_full:.4f}"},
        {"check": "C5 no edits", "statement": f"T misses at most {C5_TOL} more texts than the green count at every "
                                              f"prefix" + ("; green count misses 0 at 200" if gc200 else ""),
         "value": excess, "reference": C5_TOL, "pass": excess <= C5_TOL and (not gc200 or gc200[0] == 0),
         "note": "; ".join(f"n' {r['prefix']}: T {r['missed_T']}, green count {r['missed_green_count']}"
                           for r in pre_rows)},
        {"check": "crossing", "statement": "every attacker's miss rate under T crosses 1/2 on the grid",
         "value": sum(np.isfinite(v) for v in rh["optimal T"].values()), "reference": len(names),
         "pass": all(np.isfinite(v) for v in rh["optimal T"].values()), "note": ""},
        {"check": "texts", "statement": "texts scored (C1 covers all of the parent's)", "value": texts,
         "reference": len(d["y"]), "pass": "", "note": "" if texts == len(d["y"]) else "smoke"}]

    write_csv(res_dir / "miss_rates.csv", rows)
    write_csv(res_dir / "rho_half.csv",
              [{"detector": det, "quantity": f"rho_half {a_}", "value": v, "tokens": v * n}
               for det in rh for a_, v in rh[det].items()]
              + [{"detector": det, "quantity": "share of the key's value recovered", "value": shares[det], "tokens": ""}
                 for det in rh])
    write_csv(res_dir / "prefixes.csv", pre_rows)
    write_csv(res_dir / "checks.csv", checks)
    np.savez_compressed(res_dir / "scores.npz", T=T_all, theta=th_all, theta_half1=th1_all, theta_half2=th2_all,
                        green_count=gc_all, where=where, rhos=rhos, budgets=budgets, attackers=names,
                        null_T=null_T, null_theta=null_theta, prefixes=prefixes, prefix_T=pre["T"],
                        prefix_theta=pre["theta"], prefix_green_count=pre["gc"])

    curves = []
    for det, label in (("green count", f"green-count detector: flags a text with at least {tau} green tokens (τ)"),
                       ("optimal T", "optimal detector for unedited text (the report's statistic T): weighs each "
                                     "green token by the model's probabilities, threshold set per text by simulation")):
        sel = [x for x in rows if x["detector"] == det and x["attacker"] == "key holder"]
        curves.append((label, np.array([x["miss_rate"] for x in sel]), np.array([x["ci_lo"] for x in sel]),
                       np.array([x["ci_hi"] for x in sel])))
    note = (f"OPT-1.3B continues {texts} news prompts by {n} tokens. Edits by the key holder, who knows every green "
            f"list and swaps green tokens for the likeliest red one. Both detectors keep false alarms on unwatermarked "
            f"text at most {alpha:g} (α). Green share of the vocabulary (γ) {gamma:g}; bias added to green tokens (δ) "
            f"{delta:g}. Shaded bands: 95 % Clopper-Pearson intervals.")
    fig_path = fig_dir / "llm_optimal_detector.png"
    llm.figure(rhos, curves, [], n, texts, "Key holder's edits against the green count and the optimal detector",
               note, fig_path)

    wall = time.perf_counter() - t_start
    mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    summary = {"rho_half": rh, "key_share": shares, "tau_used": tau, "prefixes": pre_rows,
               "failing_checks": [c["check"] for c in checks if c["pass"] is False],
               "run": {**vars(args), "texts_scored": texts, "parent_texts": len(d["y"]), "n": n, "gamma": gamma,
                       "delta": delta, "alpha": alpha, "distinct_sequences": len(T_all), "seeds": seeds,
                       "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
                       "torch": torch.__version__, "transformers": transformers.__version__,
                       "timing_s": timing, "wall_time_s": wall, "max_gpu_mem_gib": mem}}
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    for c in checks:
        print(f"{c['check']:<15} {'PASS' if c['pass'] is True else 'FAIL' if c['pass'] is False else '----'}  "
              f"{c['statement']}: {c['value']} (reference {c['reference']})" + (f"  [{c['note']}]" if c["note"] else ""))
    print("miss rate by rho: " + " ".join(f"{r:g}" for r in rhos))
    for det, name in miss:
        print(f"  {det:<11} {name:<10} " + " ".join(f"{m:.2f}" for m in miss[det, name]))
    for det in rh:
        print(f"rho_half {det}: " + ", ".join(f"{a_} {v:.3f} ({v * n:.0f} tokens)" for a_, v in rh[det].items())
              + f"; key share {shares[det]:.3f}")
    print(f"{len(T_all)} distinct sequences for {texts} texts; wrote {res_dir}/ and {fig_path}")
    print(f"timing {timing}; peak GPU memory {mem:.1f} GiB; wall time {wall:.1f} s")


if __name__ == "__main__":
    main()
