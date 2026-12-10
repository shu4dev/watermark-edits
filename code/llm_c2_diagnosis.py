#!/usr/bin/env python
"""Why check C2 of the optimal-detector round failed (plans/2026-12-09-llm-detector-c2-diagnosis.md).

On the parent run's (plans/2026-11-16-llm-blind-attack.md) unedited texts, q_t = mean_m e^delta U_m / (1 + (e^delta - 1)
U_m) over the parent's M shared lists, scored four ways: L-parent (llm.position_stats' grouping: 8 different texts per
pass, the last pass the rest), L-eight (each text as 8 identical rows per pass, as llm_optimal_detector.py's passes;
row 0 kept), L-one (each text alone) and L-float32 (the model converted in place to float32, run last, parent's
grouping). Each is compared with the saved q. T and theta (llm_optimal_detector.py's statistic and threshold, same draw
indices) at prefixes 25, 50, 100, 200 under L-parent, L-eight and L-float32 give the effect on the detector.
Checks: D1 L-parent equals the saved q within 1e-6; D2 L-eight's largest difference equals the detector round's C2
value within 1e-6; D3 at n' = 200 no verdict changes between L-parent and L-eight and max |d(T - theta)| <= 0.2.
Writes <out>/results/<slug>/{layouts,texts,effects,checks}.csv, summary.json and q_layouts.npz.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from llm_edits import greens
from llm_optimal_detector import kth
from wmsim import llm
from wmsim.util import write_csv

SLUG, PARENT, DETECTOR = "2026-12-09-llm-detector-c2-diagnosis", "2026-11-16-llm-blind-attack", "2026-12-09-llm-optimal-detector"
PREFIXES, CHUNK, BATCH = (25, 50, 100, 200), 10_000, 8
D1_TOL, D2_TOL, D3_TOL = 1e-6, 1e-6, 0.2


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0, help="the parent run's seed (keys, draws, lists)")
    ap.add_argument("--lists", type=int, default=16_384, help="M, the parent's shared lists")
    ap.add_argument("--draws", type=int, default=100_000, help="R, Monte Carlo draws for theta")
    ap.add_argument("--texts", type=int, default=None, help="only the first N unedited texts (smoke); default all")
    ap.add_argument("--run-root", default="data", help=f"reads <run-root>/results/{PARENT}/report/")
    ap.add_argument("--out", default="data", help="writes <out>/results/<slug>/")
    args = ap.parse_args()
    t_start = last = time.perf_counter()
    timing = {}

    def lap(name):
        nonlocal last
        timing[name], last = round(time.perf_counter() - last, 1), time.perf_counter()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    src = Path(args.run_root) / "results" / PARENT / "report"
    res_dir = Path(args.out) / "results" / SLUG
    res_dir.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(src / "positions.npz"))
    run = json.loads((src / "summary.json").read_text())
    gamma, delta, alpha, n = (run["run"][k] for k in ("gamma", "delta", "alpha", "n"))
    seeds = [int(s) for s in np.random.SeedSequence(args.seed).generate_state(4)]
    assert (d["cand"] != d["y"][..., None]).all(), "stale parent: a candidate equals y_t"
    assert seeds[:3] == run["run"]["seeds_np_torch_lists"], f"--seed {args.seed} is not the parent run's seed"
    assert args.lists == run["run"]["lists"], f"--lists {args.lists} is not the parent's {run['run']['lists']}"
    s_np, s_torch, s_lists = seeds[:3]
    all_texts = len(d["y"])
    texts = all_texts if args.texts is None else args.texts
    keys = d["keys"][:texts]
    assert (keys == np.random.default_rng(s_np).integers(2**63, size=all_texts)[:texts]).all(), "keys differ"
    prompts, Y = torch.as_tensor(d["prompts"][:texts]), torch.as_tensor(d["y"][:texts])
    q_saved = d["q"][:texts]

    tok, model = llm.load_model(device)
    V, M, R = model.config.vocab_size, args.lists, args.draws
    B = list(llm.lists(V, gamma, M, s_lists, device))
    gen = torch.Generator(device).manual_seed(s_torch)
    draw_idx = [torch.randint(M, (n, min(CHUNK, R - s)), generator=gen, device=device) for s in range(0, R, CHUNK)]
    prefixes = [p for p in PREFIXES if p <= n]
    e, e1 = math.exp(delta), math.expm1(delta)
    ar = torch.arange(n, device=device)
    lap("load_s")

    def G_of(i):
        return torch.from_numpy(np.stack([greens(keys[i], t, np.arange(V), gamma) for t in range(n)])).to(device)

    def thetas(X):
        """theta at each prefix for every column of X (n, M, b), from the shared draw indices."""
        draws = {k: [] for k in prefixes}
        for m in draw_idx:
            acc = torch.zeros(m.shape[1], X.shape[2], device=device)
            for t in range(n):
                acc += X[t].index_select(0, m[t])
                if t + 1 in draws:
                    draws[t + 1].append(acc.clone())
        return torch.stack([kth(torch.cat(draws[k]), alpha) for k in prefixes], 1)  # (b, prefixes)

    def grouped():
        """L-parent / L-float32: position_stats' grouping (BATCH different texts per pass); q as llm.posterior
        computes it, T and theta per text."""
        q, T, th = [], [], []
        for s in range(0, texts, BATCH):
            p = llm.base_law(model, prompts[s:s + BATCH], Y[s:s + BATCH])
            b = p.shape[0]
            pf, zf = p.reshape(b * n, V), Y[s:s + BATCH].reshape(-1).to(device)
            X, qsum, o = torch.empty(n, M, b, device=device), 0.0, 0
            for Bc in B:
                U = pf @ Bc.T
                qsum = qsum + (e * U / (1 + (e - 1) * U)).sum(1)
                X[:, o:o + len(Bc)] = (delta * Bc[:, zf].T - torch.log1p(e1 * U)).view(b, n, -1).permute(1, 2, 0)
                o += len(Bc)
            q.append((qsum / M).view(b, n).cpu().numpy())
            for j in range(b):  # G_t built per text inside the batch (note N5)
                G = G_of(s + j)
                zj = Y[s + j].to(device)
                a = delta * G[ar, zj].float() - torch.log1p(e1 * torch.einsum("bnv,nv->bn", p[j:j + 1], G.float()))[0]
                T.append(a.cumsum(0)[[k - 1 for k in prefixes]].cpu().numpy())
                del G
            th.append(thetas(X).cpu().numpy())
            del p, X
        return np.concatenate(q), np.array(T), np.concatenate(th)

    # L-parent, then D1
    q_parent, T_parent, th_parent = grouped()
    lap("parent_s")
    diff = {"L-parent": np.abs(q_parent - q_saved)}
    d1 = float(diff["L-parent"].max())
    checks = [{"check": "D1 parent grouping", "statement": "max |q_t under L-parent - saved q_t|", "value": d1,
               "reference": D1_TOL, "pass": d1 <= D1_TOL, "note": f"{texts * n} positions"}]
    det_csv = Path(args.run_root) / "results" / DETECTOR / "checks.csv"
    c2_ref = None
    if det_csv.exists():
        with open(det_csv) as f:
            c2_ref = next((float(r["value"]) for r in csv.DictReader(f) if r["check"] == "C2 same law"), None)

    def summary(extra):
        mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
        out = {**extra, "failing_checks": [c["check"] for c in checks if c["pass"] is False],
               "run": {**vars(args), "texts_scored": texts, "parent_texts": all_texts, "n": n, "gamma": gamma,
                       "delta": delta, "alpha": alpha, "seeds": seeds, "c2_reference": c2_ref,
                       "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
                       "torch": torch.__version__, "transformers": transformers.__version__, "timing_s": timing,
                       "wall_time_s": time.perf_counter() - t_start, "max_gpu_mem_gib": mem}}
        (res_dir / "summary.json").write_text(json.dumps(out, indent=2, default=float))
        return out

    if d1 > D1_TOL:
        checks += [{"check": "D2 detector grouping", "statement": "skipped: D1 failed", "value": "", "reference": "",
                    "pass": "", "note": ""},
                   {"check": "D3 effect", "statement": "skipped: D1 failed", "value": "", "reference": "",
                    "pass": "", "note": ""}]
        write_csv(res_dir / "checks.csv", checks)
        np.savez_compressed(res_dir / "q_layouts.npz", q_saved=q_saved, q_parent=q_parent)
        summary({})
        raise SystemExit(f"D1 failed: max |q_parent - q_saved| = {d1} > {D1_TOL}")

    # L-eight and L-one, text by text
    q_eight, T_eight, th_eight, q_one = [], [], [], []
    for i in range(texts):
        G = G_of(i)
        Gf = G.float()
        z = Y[i:i + 1].expand(BATCH, -1)
        p = llm.base_law(model, prompts[i:i + 1].expand(BATCH, -1), z)  # (8, n, V), as the detector's passes
        zd = z.to(device)
        Gz = G[ar, zd]
        a = delta * Gz.float() - torch.log1p(e1 * torch.einsum("bnv,nv->bn", p, Gf))
        X, qsum, o = torch.empty(n, M, BATCH, device=device), 0.0, 0
        pf, zf = p.reshape(BATCH * n, V), zd.reshape(-1)
        for Bc in B:
            U = pf @ Bc.T
            X[:, o:o + len(Bc)] = (delta * Bc[:, zf].T - torch.log1p(e1 * U)).view(BATCH, n, -1).permute(1, 2, 0)
            qsum = qsum + (math.exp(delta) * U[:n] / (1 + e1 * U[:n])).sum(1)
            o += len(Bc)
        q_eight.append((qsum / M).cpu().numpy())
        T_eight.append(a[0].cumsum(0)[[k - 1 for k in prefixes]].cpu().numpy())
        th_eight.append(thetas(X[:, :, :1])[0].cpu().numpy())  # the draws of column 0 equal those of the 8-column sum
        del p, X, G, Gf
        p1 = llm.base_law(model, prompts[i:i + 1], Y[i:i + 1])[0]  # L-one
        qsum = 0.0
        for Bc in B:
            U = p1 @ Bc.T
            qsum = qsum + (e * U / (1 + (e - 1) * U)).sum(1)
        q_one.append((qsum / M).cpu().numpy())
        del p1
    q_eight, T_eight, th_eight, q_one = map(np.array, (q_eight, T_eight, th_eight, q_one))
    lap("eight_one_s")

    # L-float32, last: the model converted in place
    model.float()
    q_f32, T_f32, th_f32 = grouped()
    lap("float32_s")

    # tables
    diff.update({"L-eight": np.abs(q_eight - q_saved), "L-one": np.abs(q_one - q_saved),
                 "L-float32": np.abs(q_f32 - q_saved)})
    layouts, text_rows = [], []
    for name, dd in diff.items():
        above = np.flatnonzero((dd > 1e-6).any(1))
        layouts.append({"scoring": name, "max_abs_diff_from_saved_q": float(dd.max()), "positions": dd.size,
                        "positions_above_1e-6": int((dd > 1e-6).sum()), "texts_above_1e-6": len(above),
                        "texts_above_1e-6_list": " ".join(map(str, above))})
        text_rows += [{"scoring": name, "text": i, "max_abs_diff": float(dd[i].max()),
                       "positions_above_1e-6": int((dd[i] > 1e-6).sum()), "above_1e-6": bool((dd[i] > 1e-6).any())}
                      for i in range(texts)]
    effects = []
    m8 = T_eight - th_eight
    for name, T_, th_ in (("L-parent", T_parent, th_parent), ("L-float32", T_f32, th_f32)):
        for k, pn in enumerate(prefixes):
            mg = T_[:, k] - th_[:, k]
            effects.append({"comparison": f"{name} vs L-eight", "prefix": pn, "texts": texts,
                            "max_abs_dT": float(np.abs(T_[:, k] - T_eight[:, k]).max()),
                            "max_abs_dtheta": float(np.abs(th_[:, k] - th_eight[:, k]).max()),
                            "max_abs_d_T_minus_theta": float(np.abs(mg - m8[:, k]).max()),
                            "min_abs_T_minus_theta_eight": float(np.abs(m8[:, k]).min()),
                            "verdict_changes": int(((T_[:, k] > th_[:, k]) != (T_eight[:, k] > th_eight[:, k])).sum())})

    d2 = float(diff["L-eight"].max())
    if c2_ref is not None and texts == all_texts:
        checks.append({"check": "D2 detector grouping", "statement": f"max |q_t under L-eight - saved q_t| equals "
                       f"the detector round's C2 value", "value": d2, "reference": c2_ref,
                       "pass": abs(d2 - c2_ref) <= D2_TOL, "note": f"|difference| {abs(d2 - c2_ref):.3g}, tol {D2_TOL}"})
    else:
        checks.append({"check": "D2 detector grouping", "statement": "not evaluated: " + (
            f"no {det_csv}" if c2_ref is None else "--texts subsets the parent"), "value": d2,
            "reference": c2_ref if c2_ref is not None else "", "pass": "", "note": ""})
    e200 = [r for r in effects if r["comparison"] == "L-parent vs L-eight" and r["prefix"] == 200]
    if e200:
        r = e200[0]
        checks.append({"check": "D3 effect", "statement": "n' 200, L-parent vs L-eight: no verdict changes and max "
                       f"|d(T - theta)| <= {D3_TOL}", "value": r["max_abs_d_T_minus_theta"], "reference": D3_TOL,
                       "pass": r["verdict_changes"] == 0 and r["max_abs_d_T_minus_theta"] <= D3_TOL,
                       "note": f"{r['verdict_changes']} verdict changes"})
    else:
        checks.append({"check": "D3 effect", "statement": f"skipped: n {n} < 200", "value": "", "reference": D3_TOL,
                       "pass": "", "note": ""})

    write_csv(res_dir / "layouts.csv", layouts)
    write_csv(res_dir / "texts.csv", text_rows)
    write_csv(res_dir / "effects.csv", effects)
    write_csv(res_dir / "checks.csv", checks)
    np.savez_compressed(res_dir / "q_layouts.npz", q_saved=q_saved, q_parent=q_parent, q_eight=q_eight, q_one=q_one,
                        q_float32=q_f32)
    s = summary({"layouts": layouts, "effects": effects})

    for c in checks:
        print(f"{c['check']:<21} {'PASS' if c['pass'] is True else 'FAIL' if c['pass'] is False else '----'}  "
              f"{c['statement']}: {c['value']} (reference {c['reference']})" + (f"  [{c['note']}]" if c["note"] else ""))
    for r in layouts:
        print(f"{r['scoring']:<10} max |q - saved| {r['max_abs_diff_from_saved_q']:.3e}; positions above 1e-6 "
              f"{r['positions_above_1e-6']} of {r['positions']}; texts {r['texts_above_1e-6']}: {r['texts_above_1e-6_list'][:200]}")
    for r in effects:
        print(f"{r['comparison']:<20} n' {r['prefix']:>3}: max|dT| {r['max_abs_dT']:.3e} max|dtheta| "
              f"{r['max_abs_dtheta']:.3e} max|d(T-theta)| {r['max_abs_d_T_minus_theta']:.3e} min|T-theta| L-eight "
              f"{r['min_abs_T_minus_theta_eight']:.3f} verdict changes {r['verdict_changes']}")
    print(f"timing {timing}; peak GPU memory {s['run']['max_gpu_mem_gib']:.1f} GiB; wall time {s['run']['wall_time_s']:.1f} s")


if __name__ == "__main__":
    main()
