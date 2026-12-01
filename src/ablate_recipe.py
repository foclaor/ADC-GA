"""Paper 4 - gap 4: recipe-component ablation completion (E-A1)
Recipe = real n + SD1.5 unconditional img2img generated images (empty prompt, strength 0.20, steps 30,
         frozen ResNet-18 class-centroid cosine cold threshold dropping the lowest 20%, class interleaving
         round-robin ordering), strictly equal budget K=1.4n.

-- reuse vs. re-run --
- Empty prompt: reuse the historical `repr_aug_v14_raw.csv` (uncond-gen vs cond-gen).
- strength 0.20: reuse the historical `repr_aug_v14{,_s025,_s035}_raw.csv`.
- **steps 30**: re-run steps in {20,50} (generation side).
- **Cold threshold**: re-run the "no filter" arm (generation side, keep all 2n).
- **Class interleaving**: re-run the "no shuffle" arm (training side, pool order kept as generated).

Generation protocol same as sota_v19: all sources x2 draws (=2n), optional cold-threshold filter (keep 80%),
optional round-robin.
Training protocol: K = 1.4n equal-budget resampling, dim_lib25 20 epochs, fresh 300-319.

Usage (cwd=/root/paper4_dim_v10):
  python3 ablate_recipe.py --mode gen            # generate steps20/steps50/nofilter pools
  python3 ablate_recipe.py --mode train --seeds 300:320 --workers 3
  python3 ablate_recipe.py --mode analyze --seeds 300:320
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
POOLDIR = RV.ROOT14 / "base_pool_v19n" / "ablate"
RAW = RESULTS / "ablate_recipe_raw.csv"
COLS = ["cell", "arm", "dose", "n_gen", "n_train", "seed", "acc", "sec"]
CELLS6 = ["dtd:40x2", "cifar100:100x5", "flowers102:102x2", "pets:37x2",
          "yinpian:65x2:t1", "lc25000:5x5"]
K_RATIO = 1.4
EPOCHS = 20
STRENGTH = 0.20
STEPS_MAIN = 30

from baseline_sota import round_robin_order, fidelity_keep               # noqa: E402

# (tag, steps, cold_filter)   -- generation-side variants
GENVAR = {"pf30": (STEPS_MAIN, True), "nofilt30": (STEPS_MAIN, False),
          "steps20": (20, True), "steps50": (50, True)}
# training-side arm -> pool tag + whether to round-robin
ARMS = {"full": ("pf30", True), "nofilter": ("nofilt30", False),
        "steps20": ("steps20", True), "steps50": ("steps50", True),
        "no_interleave": ("pf30", False)}


def log(*a):
    print(*a, flush=True)


def gpath(tag, cell):
    return POOLDIR / tag / cell.replace(":", "_") / "pool.pt"


def gen_var(tag, cell):
    import torch
    import gen_pool as GP
    steps, cold = GENVAR[tag]
    c = RV.cell_of(cell)
    s_x, s_y, t_x, t_y, picked = L.build_split25(
        c["dataset"], c["n_classes"], c["n_shots"], split_seed=7,
        test_per_class=c["test_per_class"])
    n_sup = int(s_y.numel())
    # all sources x2 draws
    src = torch.arange(n_sup).repeat(2)
    n_gen = int(src.numel())
    log(f"[gen] {tag} {cell} n_gen={n_gen} steps={steps} cold={cold} strength={STRENGTH}")
    pipe = GP.load_pipe()
    out = torch.empty((n_gen, 3, L.IMG_SIZE, L.IMG_SIZE), dtype=torch.uint8)
    k, t0 = 0, time.time()
    while k < n_gen:
        bs = min(GP.BATCH, n_gen - k)
        idxs = src[k:k + bs]
        srcs = [s_x[int(i)] for i in idxs]
        gens = GP.img2img(pipe, srcs, [""] * bs, strength=STRENGTH, steps=steps)
        for j in range(bs):
            out[k + j] = GP.to_224(gens[j])
        k += bs
        if k % 80 == 0 or k >= n_gen:
            log(f"    [{cell}|{tag}] {k}/{n_gen} {time.time()-t0:.0f}s")
    gy = torch.tensor([int(s_y[int(i)]) for i in src], dtype=torch.long)
    kept = 1.0
    if cold:
        gx, gy2 = fidelity_keep(out, gy, s_x, s_y, np.random.default_rng(0))
        kept = float(gx.shape[0] / n_gen)
    else:
        gx, gy2 = out, gy
    f = gpath(tag, cell)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": gx, "y": gy2, "tag": tag, "cell": cell, "n_train": n_sup,
                "steps": steps, "strength": STRENGTH, "cold_filter": cold,
                "kept_frac": kept}, f)
    log(f"[save] {f} {tuple(gx.shape)} kept={kept:.2f}")
    del pipe
    torch.cuda.empty_cache()


def mode_gen(cells):
    for tag in GENVAR:
        for cell in cells:
            if gpath(tag, cell).exists():
                continue
            try:
                gen_var(tag, cell)
            except Exception as ex:
                log(f"[gen][ERR] {tag}/{cell}: {ex}\n{traceback.format_exc()[-400:]}")
    log("[gen] done")


# ---------------------------------------------------------------- training
def train_one(job):
    cell, arm, seed = job
    t0 = time.time()
    try:
        import torch
        torch.set_num_threads(4)
        tag, rr = ARMS[arm]
        c = RV.cell_of(cell)
        s_x, s_y, t_x, t_y = RV.build(c)
        C = int(max(s_y.max(), t_y.max())) + 1
        n_sup = int(s_y.numel())
        K = int(round(K_RATIO * n_sup))
        d = torch.load(gpath(tag, cell), weights_only=False)
        gx, gy = d["x"], d["y"]
        if rr:
            o = round_robin_order(gy.tolist()); gx, gy = gx[o], gy[o]
        rng = np.random.default_rng(seed)
        idx = (np.arange(K) if gy.numel() >= K
               else np.concatenate([np.arange(gy.numel()),
                                    rng.choice(gy.numel(), K - gy.numel(), replace=True)]))
        idx = torch.from_numpy(idx.astype(np.int64))
        LD.set_seed(seed)
        m = LD.make_model(C, seed=seed)
        ds = LD.ConcatSet(LD.TensorSet(s_x, s_y), LD.TensorSet(gx[idx], gy[idx]))
        acc = LD.train_and_eval(m, ds, LD.TensorSet(t_x, t_y),
                                LD.TrainCfg(epochs=EPOCHS), seed=seed)
        return ("ok", {"cell": cell, "arm": arm, "dose": K_RATIO, "n_gen": int(gy.numel()),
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
    log(f"[train] total={len(jobs)} todo={len(todo)}")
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
                    log(f"[{i+1}/{len(todo)}] {pl['cell']} | {pl['arm']} acc={pl['acc']:.4f} "
                        f"({pl['sec']}s)")
                else:
                    log(f"[{i+1}/{len(todo)}] ERR {pl}")


# ---------------------------------------------------------------- analysis
def mode_analyze(seeds_rng):
    from scipy import stats
    sa, sb = (int(x) for x in seeds_rng.split(":"))
    SEEDS = set(range(sa, sb))
    new = {}
    for r in csv.DictReader(open(RAW, encoding="utf-8")):
        if r["cell"] in CELLS6 and int(r["seed"]) in SEEDS:
            new.setdefault((r["cell"], r["arm"]), {})[int(r["seed"])] = float(r["acc"])

    def mo(arm):
        ms = []
        for c in CELLS6:
            v = new.get((c, arm), {})
            ms.append(float(np.mean(list(v.values()))) if v else float("nan"))
        return ms

    print(f"# E-A1 recipe-component ablation · fresh {seeds_rng} · equal budget 1.4n\n")
    print("| arm | " + " | ".join(c.split(":")[0] for c in CELLS6) + " | 6-cell mean |")
    print("|---" * (len(CELLS6) + 2) + "|")
    NAMES = [("full (recipe)", "full"), ("- cold threshold (no filter)", "nofilter"),
             ("steps 20", "steps20"), ("steps 50", "steps50"),
             ("- class interleaving (no shuffle)", "no_interleave")]
    for nm, k in NAMES:
        ms = mo(k)
        if not np.isfinite(ms).any():
            continue
        print(f"| {nm} | " + " | ".join("-" if not np.isfinite(x) else f"{x:.4f}" for x in ms) +
              f" | **{np.nanmean(ms):.4f}** |")
    print("\n## Per-item Δ (vs full, paired n=120)\n")
    print("| Removed/changed | Δ | p | Verdict |")
    print("|---|---|---|---|")
    for nm, k in NAMES[1:]:
        x, y = [], []
        for c in CELLS6:
            a, b = new.get((c, "full"), {}), new.get((c, k), {})
            sd = sorted(set(a) & set(b))
            for s in sd:
                x.append(a[s]); y.append(b[s])
        if len(x) < 3:
            continue
        t, p = stats.ttest_rel(x, y)
        tag = "sig. negative (component effective)" if (np.mean(x) - np.mean(y) > 0 and p < 0.05) else \
              ("sig. positive (component harmful)" if (np.mean(x) - np.mean(y) < 0 and p < 0.05) else "n.s.")
        print(f"| {nm} | {float(np.mean(x)-np.mean(y)):+.4f} | {p:.3g} | {tag} |")
    print("\n## Reused historical ablation (no new GPU)\n")
    print("- Empty prompt: `repr_aug_v14_raw.csv` uncond-gen vs cond-gen (see archive_law_data/)")
    print("- strength: `repr_aug_v14{,_s025,_s035}_raw.csv` (0.20 / 0.25 / 0.35)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gen", "train", "analyze"])
    ap.add_argument("--cells", default=",".join(CELLS6))
    ap.add_argument("--methods", default=",".join(ARMS))
    ap.add_argument("--seeds", default="300:320")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c]
    if a.mode == "gen":
        mode_gen(cells)
    elif a.mode == "train":
        mode_train(cells, parse_seeds(a.seeds), [x for x in a.methods.split(",") if x], a.workers)
    else:
        mode_analyze(a.seeds)


if __name__ == "__main__":
    main()
