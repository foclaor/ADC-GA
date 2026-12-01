"""Paper 4 v19-n final fair comparison: **strictly equal synthesis budget** (closing the "unequal amount" hole).

Unfairness found (and fixed):
  external method pool = 1.4xn generated -> uniformly filtered 20% -> 1.12xn actually left;
  ours = take the full 1.4xn from the filtered pool.
  => in the previous round all external comparisons left opponents 20% less synthesis. This script resamples
     **all** methods at training time (with replacement, only when the pool is short) to **exactly
     K=round(1.4*n_train)**, so the budget is strictly equal.

Arms:
  ours        : real n + gen 1.4n (ours final, pool=gen_pool_v19_s020)
  rg/dafusion/diffusemix/diffmix/discl(stripped approximation) : previous external pools, equal-budget resampling
  saspa       : ControlNet-canny + IP-Adapter (faithful reproduction)
  discl_clip  : DisCL true kernel (CLIP filter + full-spectrum pool, no curriculum)
  discl_course: DisCL true kernel (CLIP filter + equal-size curriculum, both stages use the full pool,
                only the repetition weights favor different bands)

Usage (cwd=/root/paper4_dim_v10):
  python3 fair_final.py --mode train --seeds 300:320 --workers 3
  python3 fair_final.py --mode analyze --seeds 300:320
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import traceback

import numpy as np

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("/root/paper4_dim_v2.5", "/root/paper4_dim_v2"):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.insert(0, HERE)

import repr_aug_v14 as RV
import dim_lib25 as L

LD = L.L
RESULTS = RV.RESULTS
BASEPOOL = RV.ROOT14 / "base_pool_v19n"
OURPOOL = RV.ROOT14 / "gen_pool_v19_s020"
RAW = RESULTS / "fair_final_raw.csv"
COLS = ["cell", "arm", "dose", "n_gen", "n_train", "seed", "acc", "sec"]
CELLS6 = ["dtd:40x2", "cifar100:100x5", "flowers102:102x2", "pets:37x2",
          "yinpian:65x2:t1", "lc25000:5x5"]
K_RATIO = 1.4
EPOCHS = 20
ARM_POOL = {
    "rg": ("base", "rg"), "dafusion": ("base", "dafusion"),
    "diffusemix": ("base", "diffusemix"), "diffmix": ("base", "diffmix"),
    "discl_strip": ("base", "discl"), "saspa": ("base", "saspa"),
    "discl_clip": ("base", "discl_true"), "discl_course": ("base", "discl_true"),
}
ARMS = ["ours"] + list(ARM_POOL)


def _pool(arm, cell):
    kind, name = ARM_POOL.get(arm, ("ours", None))
    if kind == "ours":
        return OURPOOL / cell.replace(":", "_") / "uncond-gen.pt"
    return BASEPOOL / name / cell.replace(":", "_") / "pool.pt"


def equal_sample(n, K, seed):
    """-> indices of length K; if the pool suffices take the first K without replacement (the class
    interleaved order is already a balanced prefix), otherwise pad with replacement."""
    rng = np.random.default_rng(seed)
    if n >= K:
        return np.arange(K)
    idx = np.arange(n)
    extra = rng.choice(n, size=K - n, replace=True)
    return np.concatenate([idx, extra])


def train_one(job):
    cell, arm, seed = job
    t0 = time.time()
    try:
        import torch
        torch.set_num_threads(4)
        c = RV.cell_of(cell)
        s_x, s_y, t_x, t_y = RV.build(c)
        C = int(max(s_y.max(), t_y.max())) + 1
        n_sup = int(s_y.numel())
        K = int(round(K_RATIO * n_sup))
        d = torch.load(_pool(arm, cell), weights_only=False)
        gx, gy = d["x"], d["y"]
        LD.set_seed(seed)
        m = LD.make_model(C, seed=seed)
        if arm == "discl_course":
            lv = d["level"]
            div = torch.where(lv <= 1)[0]
            spec = torch.where(lv >= 2)[0]
            K2 = max(K // 2, 8)
            def samp(idx, k, sd):
                r = np.random.default_rng(sd)
                return torch.from_numpy(r.choice(idx.numpy(), size=k, replace=(k > len(idx))))
            # stage 1 favors diversity (more drawn from div), stage 2 favors realism
            i1 = torch.cat([samp(div, K2, 1), samp(spec, K - K2, 2)])
            i2 = torch.cat([samp(div, K - K2, 3), samp(spec, K2, 4)])
            ds1 = LD.ConcatSet(LD.TensorSet(s_x, s_y), LD.TensorSet(gx[i1], gy[i1]))
            ds2 = LD.ConcatSet(LD.TensorSet(s_x, s_y), LD.TensorSet(gx[i2], gy[i2]))
            LD.train_and_eval(m, ds1, LD.TensorSet(t_x, t_y),
                              LD.TrainCfg(epochs=EPOCHS // 2), seed=seed)
            acc = LD.train_and_eval(m, ds2, LD.TensorSet(t_x, t_y),
                                    LD.TrainCfg(epochs=EPOCHS // 2), seed=seed)
            n_gen = K
        else:
            idx = equal_sample(int(gy.numel()), K, seed)
            idx = torch.from_numpy(idx.astype(np.int64))
            ds = LD.ConcatSet(LD.TensorSet(s_x, s_y), LD.TensorSet(gx[idx], gy[idx]))
            acc = LD.train_and_eval(m, ds, LD.TensorSet(t_x, t_y),
                                    LD.TrainCfg(epochs=EPOCHS), seed=seed)
            n_gen = K
        return ("ok", {"cell": cell, "arm": arm, "dose": K_RATIO, "n_gen": n_gen,
                       "n_train": n_sup, "seed": seed, "acc": float(acc),
                       "sec": round(time.time() - t0, 1)})
    except Exception as ex:
        return ("err", f"{arm}|{cell}|seed{seed}: {ex}\n{traceback.format_exc()[-300:]}")


def parse_seeds(s):
    if ":" in s:
        a, b = s.split(":"); return list(range(int(a), int(b)))
    return [int(x) for x in s.split(",")]


def mode_train(cells, seeds, arms, workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    jobs = [(c, a, s) for a in arms for c in cells for s in seeds]
    done = set()
    if RAW.exists():
        for r in csv.DictReader(open(RAW, encoding="utf-8")):
            done.add((r["cell"], r["arm"], int(r["seed"])))
    todo = [j for j in jobs if j not in done]
    print(f"[train] total={len(jobs)} todo={len(todo)}", flush=True)
    if not RAW.exists():
        with open(RAW, "w", encoding="utf-8") as f:
            f.write(",".join(COLS) + "\n")
    ctx = mp.get_context("spawn")
    with open(RAW, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = {ex.submit(train_one, j): j for j in todo}
            for i, fu in enumerate(as_completed(futs)):
                st, pl = fu.result()
                if st == "ok":
                    w.writerow(pl); f.flush()
                    print(f"[{i+1}/{len(todo)}] {pl['cell']} | {pl['arm']} acc={pl['acc']:.4f} "
                          f"({pl['sec']}s)", flush=True)
                else:
                    print(f"[{i+1}/{len(todo)}] ERR {pl}", flush=True)


def mode_analyze(seeds_rng):
    from scipy import stats
    sa, sb = (int(x) for x in seeds_rng.split(":"))
    SEEDS = set(range(sa, sb))
    A = {}
    for r in csv.DictReader(open(RAW, encoding="utf-8")):
        if r["cell"] in CELLS6 and int(r["seed"]) in SEEDS:
            A.setdefault((r["cell"], r["arm"]), {})[int(r["seed"])] = float(r["acc"])
    NAMES = [("ours", "**ours gen d1.4 (equal budget)**"), ("saspa", "SaSPA faithful reproduction"),
             ("discl_clip", "DisCL true kernel · CLIP filter + full spectrum"),
             ("discl_course", "DisCL true kernel · CLIP + equal-size curriculum"),
             ("discl_strip", "DisCL (previous-round stripped approximation)"), ("rg", "RG"),
             ("dafusion", "DA-Fusion"),
             ("diffusemix", "DiffuseMix"), ("diffmix", "Diff-Mix")]
    print("# Final fair comparison (**strictly equal synthesis budget 1.4n**, fresh 300-319)\n")
    print("| Method | " + " | ".join(c.split(":")[0] for c in CELLS6) + " | 6-cell mean |")
    print("|---" * (len(CELLS6) + 2) + "|")
    for arm, disp in NAMES:
        ms = [float(np.mean(list(A.get((c, arm), {}).values()))) if A.get((c, arm)) else float("nan")
              for c in CELLS6]
        if not np.isfinite(ms).any():
            continue
        print(f"| {disp} | " + " | ".join(
            "-" if not np.isfinite(m) else f"{m:.4f}" for m in ms) + f" | **{np.nanmean(ms):.4f}** |")
    print("\n| Comparison (ours - opponent) | Δ | p | n | per-cell wins |")
    print("|---|---|---|---|---|")
    n_sig = 0
    for arm, disp in NAMES[1:]:
        x, y, per = [], [], []
        for c in CELLS6:
            a, b = A.get((c, "ours"), {}), A.get((c, arm), {})
            sd = sorted(set(a) & set(b))
            if not sd:
                continue
            av = np.array([a[s] for s in sd]); bv = np.array([b[s] for s in sd])
            per.append(float((av - bv).mean())); x += av.tolist(); y += bv.tolist()
        if len(x) < 3:
            continue
        x, y = np.array(x), np.array(y)
        t, p = stats.ttest_rel(x, y)
        ok = (x - y).mean() > 0 and p < 0.05
        n_sig += ok
        print(f"| vs {disp} | {float((x-y).mean()):+.4f} | {p:.3g} | {len(x)} | "
              f"{sum(1 for d in per if d>0)}/{len(per)} |")
    print(f"\n**Significant wins over {n_sig}/{len(NAMES)-1} opponents**")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "analyze"])
    ap.add_argument("--cells", default=",".join(CELLS6))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", default="300:320")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c]
    if a.mode == "train":
        mode_train(cells, parse_seeds(a.seeds), [x for x in a.arms.split(",") if x], a.workers)
    else:
        mode_analyze(a.seeds)


if __name__ == "__main__":
    main()
