"""Paper 4 v19 - SOTA generative augmentation: breaking the dose cap + mixed arm
(follows v18 "unsaturated prior calibration"; strictly limited to the two "how to feed" axes: dose + strength)

-- key diagnosis (new this round; explains v18's structural death) --
In the old pool gen_pool_v14_*, frac was **relative to pool capacity** rather than to the train set:
  pool capacity = nmax = 0.5*n_sup, the fidelity filter drops 20% -> actually usable = 0.4*n_sup.
  So frac=1.0 is only 0.4x the train set; the dose axis was **capped at 0.4x** by pool capacity,
  and 1x/1.5x were never tested. The dose peaks of dtd/pets/flowers land exactly at the cap (f*=1.0)
  -> the true peak is most likely beyond the pool -> v18's ">=4/6 unreachable" has a solution.

-- v19 mechanism (the only changed axis) --
1) Build a new pool gen_pool_v19_s020: **all sources x 2 draws @ s0.20**
   (the old pool used only 50% of sources x 1 draw) -> pool capacity 1.6*n_sup, dose axis unlocked to 1.5x.
   Before saving, apply a **class-interleaving round-robin sort**: every prefix has balanced class coverage
   (a free fix for the old pool's "prefix class skew", so nested dose prefixes no longer under-serve some classes).
2) Dose ladder d in {0.4, 0.6, 0.8, 1.0, 1.5} x n_train (nested prefixes of the new pool).
3) Mixed arm gen-mix = mixup(n_train) + gen(d0.4@0.20):
   reconciles mixup's slight edge on flowers/lc with gen's strong edge on the other 4 cells.

-- pre-registered criteria (fixed before running, no post-hoc) --
P1 dose breakthrough: new-gen's best d significantly beats real-only (paired p<0.05) on >=4/6 cells;
   and new-gen's best d significantly beats **the old pool at full dose** (0.4x, s0.20/0.25) on >=3/6 cells.
P2 out-of-domain anchor: TCM yinpian:65x2:t1 gain >= +0.15 (relative to real-only).
P3 global fixed recipe: a single d* has a 6-cell mean >= the mixup mean and is not significantly worse
   than mixup in pairing.
P4 mixed arm: gen-mix >= max(mixup, gen) on >=4/6 cells (paired).
Verdict: P1 and P2 are the primary criteria; P3/P4 decide the final SOTA recipe form.

-- protocol iron rules --
seed-paired t-tests; development seeds 100-119 (paired with dosediv);
final validation uses **brand-new seeds 200-219** (against the winner's curse).
No post-hoc cell selection; no changing criteria; report before large-scale deletion / new disk usage.

Usage (cwd=/root/paper4_dim_v10):
  python3 sota_v19.py --mode gen --cells lc25000:5x5      # 1-cell smoke pool build
  python3 sota_v19.py --mode gen                          # build pools for all 6 cells
  python3 sota_v19.py --mode train --cells lc25000:5x5 --seeds 100:102   # smoke test
  python3 sota_v19.py --mode train --workers 3            # full run (dev seeds)
  python3 sota_v19.py --mode train --workers 3 --seeds 200:220 --tag clean
  python3 sota_v19.py --mode analyze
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
# must come first: /root/paper4_dim_v2 holds an older same-named copy of repr_aug_v14.py (no paths_for)
sys.path.insert(0, HERE)

import repr_aug_v14 as RV
import dim_lib25 as L

LD = L.L
RESULTS = RV.RESULTS
ROOT = RV.ROOT14

POOL19 = ROOT / "gen_pool_v19_s020"
RAW_DEV = RESULTS / "sota_v19_raw.csv"
RAW_CLEAN = RESULTS / "sota_v19_clean_raw.csv"
OLD_RAW = RESULTS / "dosediv_v16_raw.csv"

CELLS6 = ["dtd:40x2", "cifar100:100x5", "flowers102:102x2", "pets:37x2",
          "yinpian:65x2:t1", "lc25000:5x5"]

S_GEN = 0.20                      # v19 unified strength (v16: 0.20 is the TCM/low-strength optimum)
DRAWS = 2                         # draws per source -> pool capacity 1.6*n_sup (after the 20% filter)
DOSES = [0.4, 0.6, 0.8, 1.0, 1.5]  # dose ladder relative to n_train
EPOCHS = 20
COLS = ["cell", "arm", "strength", "dose", "n_gen", "n_train", "seed", "acc", "sec"]

SEEDS_DEV = list(range(100, 120))
SEEDS_CLEAN = list(range(200, 220))


# ---------------------------------------------------------------- utils
def pool_path(cell):
    return POOL19 / cell.replace(":", "_") / "uncond-gen.pt"


def round_robin_order(ys):
    """Class-interleaving sort: every prefix has a distribution as balanced as possible
    (nested doses no longer under-serve some classes)."""
    by_cls = {}
    for i, c in enumerate(ys):
        by_cls.setdefault(int(c), []).append(i)
    classes = sorted(by_cls)
    ptr = {c: 0 for c in classes}
    total = sum(len(v) for v in by_cls.values())
    order = []
    while len(order) < total:
        for c in classes:
            if ptr[c] < len(by_cls[c]):
                order.append(by_cls[c][ptr[c]])
                ptr[c] += 1
    return order


# ---------------------------------------------------------------- pool building
def gen_cell(pipe, name, verbose=True):
    import torch
    import gen_pool as GP
    c = RV.cell_of(name)
    s_x, s_y, t_x, t_y = RV.build(c)
    n_sup = int(s_y.numel())
    C = int(max(s_y.max(), t_y.max())) + 1
    srcs = [s_x[i] for i in range(n_sup)]
    prompts = [""] * n_sup

    xs, ys = [], []
    for d in range(DRAWS):
        torch.manual_seed(2000 + 137 * d)      # fixed noise stream per draw (reproducible)
        ox = torch.empty((n_sup, 3, L.IMG_SIZE, L.IMG_SIZE), dtype=torch.uint8)
        k, t0 = 0, time.time()
        while k < n_sup:
            bs = min(GP.BATCH, n_sup - k)
            gens = GP.img2img(pipe, srcs[k:k + bs], prompts[k:k + bs], strength=S_GEN, steps=RV.STEPS)
            for j in range(bs):
                ox[k + j] = GP.to_224(gens[j])
            k += bs
            if verbose:
                print(f"    [{name}|draw{d}] {k}/{n_sup} {time.time()-t0:.0f}s", flush=True)
        xs.append(ox)
        ys.append(s_y.clone())
    gx = torch.cat(xs, 0)
    gy = torch.cat(ys, 0)

    # fidelity filter (the exact same cold threshold as v14: frozen ImageNet ResNet-18 class-centroid
    # cosine, drop the lowest 20%)
    enc = RV.frozen_encoder()
    Ftr = RV.embed(enc, s_x)
    cen = []
    for cl in range(C):
        v = Ftr[s_y.numpy() == cl].mean(0)
        cen.append(v / (np.linalg.norm(v) + 1e-9))
    cen = np.stack(cen)
    Fg = RV.embed(enc, gx)
    Fg = Fg / (np.linalg.norm(Fg, axis=1, keepdims=True) + 1e-9)
    fid = (Fg * cen[gy.numpy()]).sum(1)
    keep_n = int(round(len(gy) * (1 - RV.DROP_FRAC)))
    keep = np.argsort(-fid)[:keep_n]
    kept = float(keep_n / max(len(gy), 1))
    gx, gy = gx[keep], gy[keep]
    del enc

    # class-interleaving sort (key: balanced class coverage in nested dose prefixes)
    order = round_robin_order(gy.tolist())
    gx = gx[order]
    gy = gy[order]

    f = pool_path(name)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": gx, "y": gy, "arm": "uncond-gen", "signal": "uncond",
                "cell": name, "kept_frac": kept, "n_anchor": n_sup * DRAWS,
                "strength": S_GEN, "n_train": n_sup, "capacity_ratio": float(len(gy) / n_sup)},
               f)
    print(f"[save] {f} {tuple(gx.shape)} kept={kept:.2f} cap={len(gy)/n_sup:.2f}x n_train", flush=True)
    return len(gy)


def mode_gen(cells):
    import gen_pool as GP
    todo = [n for n in cells if not pool_path(n).exists()]
    print(f"[gen] {len(todo)} pools to build: {todo}", flush=True)
    if not todo:
        print("[gen] no pool to build", flush=True)
        return
    pipe = GP.load_pipe()
    print("[pipe] ready", flush=True)
    for name in todo:
        print(f"[gen] {name} strength={S_GEN} draws={DRAWS}", flush=True)
        gen_cell(pipe, name)
    del pipe
    print("[gen] done", flush=True)


# ---------------------------------------------------------------- training
def _load_pool(cell, dose, n_sup):
    import torch
    f = pool_path(cell)
    if not f.exists():
        return None
    d = torch.load(f, weights_only=False)
    n = int(round(n_sup * dose))
    n = max(min(n, int(d["y"].numel())), 1)
    return d["x"][:n], d["y"][:n]


def train_one(job):
    cell, arm, dose, seed = job
    t0 = time.time()
    try:
        import torch
        torch.set_num_threads(4)
        c = RV.cell_of(cell)
        s_x, s_y, t_x, t_y = RV.build(c)
        C = int(max(s_y.max(), t_y.max())) + 1
        n_sup = int(s_y.numel())
        LD.set_seed(seed)
        base = LD.TensorSet(s_x, s_y)

        sets = [base]
        n_gen = 0
        if arm == "real-only":
            pass
        elif arm == "mixup":
            ax, ay, _ = LD.make_aug_pool("mixup", s_x, s_y, C, n_sup, seed=11)
            sets.append(LD.TensorSet(ax, ay)); n_gen = n_sup
        elif arm == "gen":
            got = _load_pool(cell, dose, n_sup)
            if got is None:
                raise FileNotFoundError(f"pool missing {cell}")
            ax, ay = got
            sets.append(LD.TensorSet(ax, ay)); n_gen = int(ay.numel())
        elif arm == "gen-old":
            # same-dose control: old pool (50% sources x 1 draw, no class interleaving), full = 0.4*n_train
            import torch as _t
            f = RV.paths_for(S_GEN)[0] / cell.replace(":", "_") / "uncond-gen.pt"
            if not f.exists():
                raise FileNotFoundError(f"old pool missing {cell}")
            d = _t.load(f, weights_only=False)
            n = max(min(int(round(n_sup * dose)), int(d["y"].numel())), 1)
            sets.append(LD.TensorSet(d["x"][:n], d["y"][:n])); n_gen = n
        elif arm == "gen-mix":
            ax, ay, _ = LD.make_aug_pool("mixup", s_x, s_y, C, n_sup, seed=11)
            sets.append(LD.TensorSet(ax, ay)); n_gen = n_sup
            got = _load_pool(cell, dose, n_sup)
            if got is None:
                raise FileNotFoundError(f"pool missing {cell}")
            gx, gy = got
            sets.append(LD.TensorSet(gx, gy)); n_gen += int(gy.numel())
        else:
            raise ValueError(arm)

        ds = sets[0] if len(sets) == 1 else LD.ConcatSet(*sets)
        m = LD.make_model(C, seed=seed)
        acc = LD.train_and_eval(m, ds, LD.TensorSet(t_x, t_y), LD.TrainCfg(epochs=EPOCHS), seed=seed)
        return ("ok", {"cell": cell, "arm": arm, "strength": S_GEN if arm != "real-only" else 0.0,
                       "dose": dose, "n_gen": n_gen, "n_train": n_sup, "seed": seed,
                       "acc": float(acc), "sec": round(time.time() - t0, 1)})
    except Exception as ex:
        return ("err", f"{cell}|{arm}|d{dose}|seed{seed}: {ex}\n{traceback.format_exc()[-500:]}")


def parse_seeds(s):
    if ":" in s:
        a, b = s.split(":"); return list(range(int(a), int(b)))
    return [int(x) for x in s.split(",")]


def mode_train(cells, seeds, workers, tag, arms=None, doses=None):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    arms = arms or ["real-only", "mixup", "gen", "gen-mix"]
    doses = doses or DOSES
    raw = RAW_CLEAN if tag == "clean" else RAW_DEV
    jobs = []
    for cell in cells:
        for sd in seeds:
            for arm in arms:
                if arm in ("real-only", "mixup"):
                    jobs.append((cell, arm, 0.0, sd))
                else:
                    for d in doses:
                        jobs.append((cell, arm, d, sd))
    done = set()
    if raw.exists():
        for r in csv.DictReader(open(raw, encoding="utf-8")):
            done.add((r["cell"], r["arm"], float(r["dose"]), int(r["seed"])))
    todo = [j for j in jobs if j not in done]
    print(f"[train] total={len(jobs)} todo={len(todo)} raw={raw.name}", flush=True)
    if not raw.exists():
        with open(raw, "w", encoding="utf-8") as f:
            f.write(",".join(COLS) + "\n")
    ctx = mp.get_context("spawn")
    with open(raw, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = {ex.submit(train_one, j): j for j in todo}
            for i, fu in enumerate(as_completed(futs)):
                st, pl = fu.result()
                if st == "ok":
                    w.writerow(pl); f.flush()
                    print(f"[{i+1}/{len(todo)}] {pl['cell']} | {pl['arm']} d{pl['dose']} "
                          f"| n_gen={pl['n_gen']} acc={pl['acc']:.4f} ({pl['sec']}s)", flush=True)
                else:
                    print(f"[{i+1}/{len(todo)}] ERR {pl}", flush=True)


# ---------------------------------------------------------------- analysis
def _load_raw(path):
    if not path.exists():
        return []
    return list(csv.DictReader(open(path, encoding="utf-8")))


def mode_analyze():
    from scipy import stats
    dev = _load_raw(RAW_DEV)
    clean = _load_raw(RAW_CLEAN)
    old = _load_raw(OLD_RAW)

    def collect(rows, arms_filter=None):
        A = {}
        for r in rows:
            try:
                key = (r["cell"], r["arm"], float(r["dose"]))
            except Exception:
                continue
            if arms_filter and key[1] not in arms_filter:
                continue
            A.setdefault(key, {})[int(r["seed"])] = float(r["acc"])
        return A

    A = collect(dev)
    Aold = {}
    for r in old:
        Aold.setdefault((r["cell"], r["arm"], float(r["strength"]), float(r["frac"])), {})[
            int(r["seed"])] = float(r["acc"])

    def paired(a, b):
        sd = sorted(set(a) & set(b))
        if len(sd) < 3:
            return None
        x = np.array([a[s] for s in sd]); y = np.array([b[s] for s in sd])
        t, p = stats.ttest_rel(x, y)
        return float((x - y).mean()), float(p), len(sd)

    out = ["# v19 - SOTA augmentation (dose-cap breakthrough + mixed arm)", ""]
    use = collect(clean) if clean else A
    stage = "clean(200-219)" if clean else "dev(100-119)"
    out += [f"Data source: `{RAW_CLEAN.name if clean else RAW_DEV.name}`  stage: **{stage}**", ""]

    # summary table
    out += ["## Per-cell arm table (mean±std, Δ relative to real-only)", "",
            "| cell | real-only | mixup | " + " | ".join(f"gen d{d}" for d in DOSES)
            + " | gen-mix d0.4 | old pool full (0.4x) |", "",
            "|---|" + "---|" * (2 + len(DOSES) + 2)]
    summary = {}
    for cell in CELLS6:
        ro = use.get((cell, "real-only", 0.0), {})
        if not ro:
            out.append(f"| {cell} | — | — | | | | | | |")
            continue
        ro_m = float(np.mean(list(ro.values())))
        row = {k: use.get((cell, k[0], k[1]), {}) for k in
               [("mixup", 0.0)] + [("gen", d) for d in DOSES] + [("gen-mix", 0.4)]}
        def fmt(dd):
            if not dd:
                return "—"
            m = float(np.mean(list(dd.values())))
            pr = paired(dd, ro)
            return f"{m:.4f}({m-ro_m:+.4f})" + ("" if (pr and pr[1] >= 0.05) else "*")
        # old pool at full dose (prefer the gen-old arm here so seeds stay paired; else fall back)
        oldg = use.get((cell, "gen-old", 0.4))
        if not oldg:
            for s in (0.20, 0.25):
                k = (cell, "uncond-gen", s, 1.0)
                if k in Aold:
                    oldg = Aold[k]; break
        old_s = fmt(oldg) if oldg else "—"
        out.append(f"| {cell} | {ro_m:.4f} | " + fmt(row[("mixup", 0.0)]) + " | "
                   + " | ".join(fmt(row[("gen", d)]) for d in DOSES) + " | "
                   + fmt(row[("gen-mix", 0.4)]) + " | " + old_s + " |")
        summary[cell] = (ro_m, row, oldg, ro)

    # P1 dose breakthrough
    out += ["", "## P1 dose breakthrough (new-gen best d vs real-only; vs old pool at full dose)", "",
            "| cell | best-d | Δ(real-only) | p | Δ(old pool full) | p |", "|---|---|---|---|---|---|"]
    p1a = p1b = 0
    for cell in CELLS6:
        if cell not in summary:
            continue
        ro_m, row, oldg, ro = summary[cell]
        best, bd = None, None
        for d in DOSES:
            dd = row[("gen", d)]
            if dd:
                m = float(np.mean(list(dd.values())))
                if best is None or m > best:
                    best, bd = m, d
        if best is None:
            continue
        dd = row[("gen", bd)]
        pr = paired(dd, ro)
        sigA = bool(pr and pr[1] < 0.05 and pr[0] > 0)
        p1a += sigA
        pr2 = paired(dd, oldg) if oldg else None
        sigB = bool(pr2 and pr2[1] < 0.05 and pr2[0] > 0)
        p1b += sigB
        o2 = (f"{pr2[0]:+.4f} | {pr2[1]:.4f}" + (" ✅" if sigB else "")) if pr2 else "— | —"
        a2 = f"{pr[0]:+.4f} | {pr[1]:.4f} {'✅' if sigA else ''}" if pr else "— | —"
        out.append(f"| {cell} | d{bd} | {a2} | {o2} |")
    out += ["", f"**P1a significantly beats real-only: {p1a}/6 cells** (criterion >=4)",
            f"**P1b significantly beats the old pool at full dose: {p1b}/6 cells** (criterion >=3)", ""]

    # P2 TCM
    out += ["## P2 TCM out-of-domain anchor (yinpian:65x2:t1)", ""]
    cell = "yinpian:65x2:t1"
    if cell in summary:
        ro_m, row, oldg, ro = summary[cell]
        best, bd = None, None
        for d in DOSES:
            dd = row[("gen", d)]
            if dd:
                m = float(np.mean(list(dd.values())))
                if best is None or m > best:
                    best, bd = m, d
        pr = paired(row[("gen", bd)], ro)
        if pr:
            out += [f"best-d=d{bd}: Δ={pr[0]:+.4f} (p={pr[1]:.4f}) -> "
                    f"{'✅ reaches +0.15' if pr[0] >= 0.15 else '❌ below +0.15'} (criterion >=+0.15)", ""]
        else:
            out += [f"best-d=d{bd}: insufficient samples, cannot pair", ""]

    # P3 global fixed recipe
    out += ["## P3 global fixed recipe (single d* across 6 cells; vs mixup)", "",
            "| d | mean R (6-cell) | mean Δ vs mixup | paired p |", "|---|---|---|---|"]
    mix_rows = {c: use.get((c, "mixup", 0.0), {}) for c in CELLS6}
    for d in DOSES:
        Rs, deltas = [], []
        allx, ally = [], []
        for c in CELLS6:
            dd = use.get((c, "gen", d), {})
            mm = mix_rows.get(c, {})
            if not dd or not mm:
                continue
            Rs.append(float(np.mean(list(dd.values()))))
            pr = paired(dd, mm)
            if pr:
                deltas.append(pr[0])
            for s in sorted(set(dd) & set(mm)):
                allx.append(dd[s]); ally.append(mm[s])
        if not allx:
            continue
        t, p = stats.ttest_rel(np.array(allx), np.array(ally))
        out.append(f"| d{d} | {np.mean(Rs):.4f} | {np.mean(deltas):+.4f} | {p:.4f} |")
    out += ["", "(P3 criterion: mean >= the mixup mean and p >= 0.05 (not significantly worse) counts as a "
                "usable unified recipe)", ""]

    # P4 mixed arm
    out += ["## P4 mixed arm gen-mix (same dose vs gen; vs mixup)", "",
            "| cell | mixup | " + " | ".join(f"gen-mix d{d}" for d in DOSES)
            + " | best d | same-dose >=gen? | >=mixup? |", "",
            "|---|" + "---|" * (2 + len(DOSES))]
    p4 = 0
    for cell in CELLS6:
        if cell not in summary:
            continue
        ro_m, row, oldg, ro = summary[cell]
        mm = mix_rows[cell]
        gmv, gd = None, None
        for d in DOSES:
            gd_set = use.get((cell, "gen-mix", d), {})
            if gd_set and (gmv is None or float(np.mean(list(gd_set.values()))) > gmv):
                gmv, gd = float(np.mean(list(gd_set.values()))), d
        if gmv is None:
            continue
        gen_at = use.get((cell, "gen", gd), {})
        ok_gen = bool(gen_at) and gmv >= float(np.mean(list(gen_at.values())))
        ok_mix = gmv >= float(np.mean(list(mm.values())))
        p4 += bool(ok_gen and ok_mix)
        cells_txt = " | ".join(
            (f"{float(np.mean(list(use[(cell,'gen-mix',d)].values()))):.4f}"
             if (cell, "gen-mix", d) in use else "—") for d in DOSES)
        out.append(f"| {cell} | {np.mean(list(mm.values())):.4f} | {cells_txt} | d{gd} | "
                   f"{'✅' if ok_gen else '❌'} | {'✅' if ok_mix else '❌'} |")
    out += ["", f"**P4 (at the best dose, gen-mix >= gen and >= mixup): {p4}/6 cells** (criterion >=4)", ""]

    # ---- final SOTA recipe comparison (global fixed recipe, pooled pairing across the 6 cells)
    out += ["## Final SOTA recipe comparison (global fixed recipe, pooled across the 6 cells)", "",
            "| Recipe | 6-cell mean R | vs real-only | vs mixup |", "|---|---|---|---|"]
    base_x = {c: use.get((c, "real-only", 0.0), {}) for c in CELLS6}
    mix_x = {c: use.get((c, "mixup", 0.0), {}) for c in CELLS6}
    recipes = [("real-only", ("real-only", 0.0)), ("mixup", ("mixup", 0.0)),
               ("gen-old d0.4 (same dose)", ("gen-old", 0.4))]
    recipes += [(f"gen d{d}", ("gen", d)) for d in DOSES]
    recipes += [(f"gen-mix d{d}", ("gen-mix", d)) for d in DOSES]
    for name, key in recipes:
        means = [float(np.mean(list(use[(c, key[0], key[1])].values())))
                 for c in CELLS6 if (c, key[0], key[1]) in use]
        if not means:
            continue
        ax, ar, bx, br = [], [], [], []
        for c in CELLS6:
            a = use.get((c, key[0], key[1]), {})
            for s in sorted(set(a) & set(base_x[c])):
                ax.append(a[s]); ar.append(base_x[c][s])
            for s in sorted(set(a) & set(mix_x[c])):
                bx.append(a[s]); br.append(mix_x[c][s])
        p1 = stats.ttest_rel(np.array(ax), np.array(ar))[1] if len(ax) >= 3 else float("nan")
        p2 = stats.ttest_rel(np.array(bx), np.array(br))[1] if len(bx) >= 3 else float("nan")
        d1 = float(np.mean(np.array(ax) - np.array(ar))) if ax else float("nan")
        d2 = float(np.mean(np.array(bx) - np.array(br))) if bx else float("nan")
        out.append(f"| {name} | {np.mean(means):.4f} | {d1:+.4f} (p={p1:.3g}) | {d2:+.4f} (p={p2:.3g}) |")
    out += [""]

    md = "\n".join(out)
    print(md)
    fp = RESULTS / ("sota_v19_report_clean.md" if clean else "sota_v19_report.md")
    fp.write_text(md, encoding="utf-8")
    print(f"\n[analyze] wrote {fp}", flush=True)


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gen", "train", "analyze"])
    ap.add_argument("--cells", default=",".join(CELLS6))
    ap.add_argument("--seeds", default="100:120")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tag", default="dev", choices=["dev", "clean"])
    ap.add_argument("--arms", default="")
    ap.add_argument("--doses", default="")
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c]
    arms = [x for x in a.arms.split(",") if x] or None
    doses = [float(x) for x in a.doses.split(",") if x] or None
    if a.mode == "gen":
        mode_gen(cells)
    elif a.mode == "train":
        mode_train(cells, parse_seeds(a.seeds), a.workers, a.tag, arms, doses)
    else:
        mode_analyze()


if __name__ == "__main__":
    main()
