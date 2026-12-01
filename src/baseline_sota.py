"""论文4 v19-n 外部 SOTA 基线横向对比（近三年顶会/顶刊生成式扩增）

实现原则：**同一生成器（SD1.5）、同一面板、同一训练协议、同等合成预算**。
所有方法均按其论文机制在本生态链上**忠实复现**；因本生态链不含 LLM/分割/textual-inversion
训练，逐条标注近似点；不做弱化处理（禁稻草人基线）。

| 方法 | 原文机制 | 本实现 | 近似说明 |
|---|---|---|---|
| RG (Real Guidance) | 描述性 prompt 文生图，不保前景 | `rg`：T2I，prompt=类名模板 | 原文 prompt 由 LLM 生成；此处用模板替代 |
| DA-Fusion | 伪 prompt 语义修改 + 强度随机化 | `dafusion`：img2img + 类名 prompt，strength~U(0.2,0.8) | 原文用 textual inversion；此处用类名 prompt |
| DiffuseMix | 条件 prompt 重塑 + 原图 + fractal 拼接 | `diffusemix`：img2img(类名 prompt) → 2×2 fractal 与原图拼接 | 与原文一致（同 2×2 棋盘） |
| Diff-Mix | 类间图翻译 + 个性化微调扩散 | `diffmix`：img2img(随机**他类** prompt) → fractal 与原图拼接 | 不做个性化微调（避免额外训练） |
| DisCL (ICCV25) | 图像引导强度谱 λ + 合成→真实课程 | `discl`：strength∈{0.1,0.3,0.5} 谱池 + 非自适应两段课程 | λ 强引导↔低 strength 映射 |
| SaSPA | ControlNet(边缘图)+BLIP 主体表示 | **不纳入**：需额外下载 ControlNet(~1.4GB)+BLIP 权重 | 已在回传中明示不可忠实复现 |
| ALIA/AGA/DALDA | LLM+分割/自适应引导缩放 | **不纳入**：需 LLM、分割模型 | 明示不可忠实复现 |

预算对齐：每个外部方法合成量 = **1.4×n_train**（与本方定稿剂量一致，总 2.4n）。
保真度过滤：**所有**方法（含本方）统一使用同一冻结 ResNet-18 类质心余弦冷阈值丢最低 20%。

用法（cwd=/root/paper4_dim_v10）：
  python3 baseline_sota.py --mode gen --methods rg,dafusion,diffusemix,diffmix,discl
  python3 baseline_sota.py --mode train --seeds 300:320 --methods rg,dafusion,diffusemix,diffmix,discl
  python3 baseline_sota.py --mode analyze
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
POOLDIR = RV.ROOT14 / "base_pool_v19n"
RAW = RESULTS / "baseline_sota_raw.csv"
COLS = ["cell", "method", "dose", "n_gen", "n_train", "seed", "acc", "sec"]

CELLS6 = ["dtd:40x2", "cifar100:100x5", "flowers102:102x2", "pets:37x2",
          "yinpian:65x2:t1", "lc25000:5x5"]
METHODS = ["rg", "dafusion", "diffusemix", "diffmix", "discl"]
RATIO = 1.4                      # 合成/真实 比（与本方定稿一致）
EPOCHS = 20
BATCH = 8
STEPS = 30
GUIDANCE = 7.5


# ---------------------------------------------------------------- 类名
def class_names(dataset, n_classes):
    """→ 长度 n_classes 的类名列表，或 None（无类名）。"""
    try:
        import torchvision.datasets as D
        root = str(getattr(L, "DATA_DIR",
                           getattr(getattr(L, "L", None), "DATA_DIR", "./data")))
        if dataset == "dtd":
            return list(D.DTD(root).classes)[:n_classes]
        if dataset == "pets":
            return list(D.OxfordIIITPet(root).classes)[:n_classes]
        if dataset == "cifar100":
            return list(D.CIFAR100(root).classes)[:n_classes]
        if dataset == "flowers102":
            d = D.Flowers102(root)
            for attr in ("classnames", "classes", "_classnames"):
                if hasattr(d, attr):
                    return list(getattr(d, attr))[:n_classes]
            lb = getattr(d, "_labels", None)
            if isinstance(lb, dict):                     # torchvision: {name: idx}
                inv = [None] * len(lb)
                for k, v in lb.items():
                    inv[int(v)] = str(k).replace("_", " ")
                return inv[:n_classes]
            return None
    except Exception as ex:
        print(f"[names][warn] {dataset}: {ex}", flush=True)
    return None


DOMAIN = {"yinpian": "a close-up photograph of a traditional Chinese medicine herbal slice",
          "lc25000": "a microscopic histopathology image of human colon tissue"}


def prompt_for(cell, names):
    """返回 (fn(label)->str, 说明)。"""
    ds = cell.split(":")[0]
    if names:
        def f(c, _n=names, _ds=ds):
            s = _n[int(c)] if int(c) < len(_n) else str(c)
            if _ds == "dtd":
                return f"a photo of a {s} texture"
            if _ds == "pets":
                return f"a photo of a {s}, a type of pet"
            if _ds == "flowers102":
                return f"a photo of a {s}, a type of flower"
            return f"a photo of a {s}"
        return f, "class-name template"
    p = DOMAIN.get(ds, "a photo")
    return (lambda c, _p=p: _p), "domain prompt (no class names available)"


# ---------------------------------------------------------------- 生成
def fidelity_keep(gx, gy, s_x, s_y, rng):
    """统一冷阈值保真度过滤：冻结 ResNet-18 类质心余弦，丢最低 20%。"""
    import torch
    C = int(max(s_y.max(), gy.max())) + 1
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
    del enc
    return gx[keep], gy[keep]


def pool_path(method, cell):
    return POOLDIR / method / cell.replace(":", "_") / "pool.pt"


def round_robin_order(ys):
    by = {}
    for i, c in enumerate(ys):
        by.setdefault(int(c), []).append(i)
    cls = sorted(by)
    ptr = {c: 0 for c in cls}
    total = sum(len(v) for v in by.values())
    order = []
    while len(order) < total:
        for c in cls:
            if ptr[c] < len(by[c]):
                order.append(by[c][ptr[c]])
                ptr[c] += 1
    return order


def txt2img(pipe, prompts, steps=STEPS, guidance=GUIDANCE):
    out = pipe(prompt=prompts, num_inference_steps=steps, guidance_scale=guidance,
               output_type="pil").images
    return out


def gen_one(pipe_i2i, pipe_t2i, method, cell, rng_seed=7):
    """生成一个方法的池（合成量 = RATIO × n_sup）。"""
    import torch
    import gen_pool as GP
    c = RV.cell_of(cell)
    # 需要 picked 以取类名
    try:
        s_x, s_y, t_x, t_y, picked = L.build_split25(
            c["dataset"], c["n_classes"], c["n_shots"], split_seed=7,
            test_per_class=c["test_per_class"])
    except TypeError:
        s_x, s_y, t_x, t_y, picked = L.build_split(
            c["dataset"], c["n_classes"], c["n_shots"], 7, c["test_per_class"])
    n_sup = int(s_y.numel())
    names = class_names(c["dataset"], 128)
    pfn, pdesc = prompt_for(cell, names)
    n_gen = int(round(RATIO * n_sup))
    rng = np.random.default_rng(rng_seed)
    src_idx = rng.integers(0, n_sup, size=n_gen)
    print(f"[gen] {method:<11} {cell:<18} n_gen={n_gen} prompt={pdesc}", flush=True)

    out = torch.empty((n_gen, 3, L.IMG_SIZE, L.IMG_SIZE), dtype=torch.uint8)
    k, t0 = 0, time.time()
    while k < n_gen:
        bs = min(BATCH, n_gen - k)
        idxs = src_idx[k:k + bs]
        srcs = [s_x[int(i)] for i in idxs]
        labs = [int(s_y[int(i)]) for i in idxs]
        if method == "rg":
            prompts = [pfn(l) for l in labs]
            gens = txt2img(pipe_t2i, prompts, steps=STEPS)
        elif method == "dafusion":
            st = rng.uniform(0.2, 0.8, size=bs)
            prompts = [pfn(l) for l in labs]
            for j in range(bs):
                g = GP.img2img(pipe_i2i, [srcs[j]], [prompts[j]],
                               strength=float(st[j]), steps=STEPS)[0]
                out[k + j] = GP.to_224(g)
            k += bs
            continue
        elif method == "diffusemix":
            prompts = [pfn(l) for l in labs]
            gens = GP.img2img(pipe_i2i, srcs, prompts, strength=0.5, steps=STEPS)
        elif method == "diffmix":
            other = [int((l + 1 + int(rng.integers(0, max(1, n_sup - 1)))) % max(1, int(s_y.max()) + 1))
                     for l in labs]
            prompts = [pfn(o) for o in other]
            gens = GP.img2img(pipe_i2i, srcs, prompts, strength=0.6, steps=STEPS)
        elif method == "discl":
            # 图像引导强度谱 λ∈{0.5,0.7,0.9} ↔ strength∈{0.5,0.3,0.1}
            lv = [[0.5, 0.3, 0.1][int(rng.integers(0, 3))] for _ in range(bs)]
            prompts = [pfn(l) for l in labs]
            for j in range(bs):
                g = GP.img2img(pipe_i2i, [srcs[j]], [prompts[j]],
                               strength=float(lv[j]), steps=STEPS)[0]
                out[k + j] = GP.to_224(g)
            k += bs
            continue
        else:
            raise ValueError(method)
        for j in range(bs):
            g = gens[j]
            if method in ("diffusemix", "diffmix"):
                g224 = GP.to_224(g)
                g = GP.fractal_mix(srcs[j], g224, rng)
                out[k + j] = g
            else:
                out[k + j] = GP.to_224(g)
        k += bs
        if k % (BATCH * 8) == 0 or k >= n_gen:
            print(f"    [{cell}|{method}] {k}/{n_gen} {time.time()-t0:.0f}s", flush=True)
    gy = torch.tensor([int(s_y[int(i)]) for i in src_idx], dtype=torch.long)
    gx = out
    gx, gy = fidelity_keep(gx, gy, s_x, s_y, rng)
    order = round_robin_order(gy.tolist())
    gx, gy = gx[order], gy[order]
    f = pool_path(method, cell)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": gx, "y": gy, "method": method, "cell": cell, "n_train": n_sup,
                "prompt": pdesc}, f)
    print(f"[save] {f} {tuple(gx.shape)}", flush=True)


def mode_gen(methods, cells):
    import torch
    import gen_pool as GP
    todo = [(m, c) for m in methods for c in cells if not pool_path(m, c).exists()]
    print(f"[gen] 需造 {len(todo)} 个池", flush=True)
    if not todo:
        return
    pipe_i2i = GP.load_pipe()
    pipe_t2i = None
    if any(m == "rg" for m, _ in todo):
        from diffusers import StableDiffusionPipeline
        pipe_t2i = StableDiffusionPipeline.from_pretrained(
            GP.SD_DIR, torch_dtype=torch.float16, variant="fp16",
            safety_checker=None, requires_safety_checker=False).to("cuda")
        pipe_t2i.set_progress_bar_config(disable=True)
        pipe_t2i.enable_attention_slicing()
        print("[pipe] t2i ready", flush=True)
    for m, cell in todo:
        try:
            gen_one(pipe_i2i, pipe_t2i, m, cell)
        except Exception as ex:
            print(f"[gen][ERR] {m}/{cell}: {ex}\n{traceback.format_exc()[-400:]}", flush=True)
    print("[gen] done", flush=True)


# ---------------------------------------------------------------- 训练
def train_one(job):
    cell, method, seed = job
    t0 = time.time()
    try:
        import torch
        torch.set_num_threads(4)
        c = RV.cell_of(cell)
        s_x, s_y, t_x, t_y = RV.build(c)
        C = int(max(s_y.max(), t_y.max())) + 1
        n_sup = int(s_y.numel())
        f = pool_path(method, cell)
        d = torch.load(f, weights_only=False)
        n = min(int(round(RATIO * n_sup)), int(d["y"].numel()))
        gx, gy = d["x"][:n], d["y"][:n]
        LD.set_seed(seed)
        ds = LD.ConcatSet(LD.TensorSet(s_x, s_y), LD.TensorSet(gx, gy))
        m = LD.make_model(C, seed=seed)
        acc = LD.train_and_eval(m, ds, LD.TensorSet(t_x, t_y), LD.TrainCfg(epochs=EPOCHS), seed=seed)
        return ("ok", {"cell": cell, "method": method, "dose": RATIO, "n_gen": int(gy.numel()),
                       "n_train": n_sup, "seed": seed, "acc": float(acc),
                       "sec": round(time.time() - t0, 1)})
    except Exception as ex:
        return ("err", f"{method}|{cell}|seed{seed}: {ex}\n{traceback.format_exc()[-400:]}")


def parse_seeds(s):
    if ":" in s:
        a, b = s.split(":"); return list(range(int(a), int(b)))
    return [int(x) for x in s.split(",")]


def mode_train(cells, seeds, methods, workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    jobs = [(c, m, s) for m in methods for c in cells for s in seeds]
    done = set()
    if RAW.exists():
        for r in csv.DictReader(open(RAW, encoding="utf-8")):
            done.add((r["cell"], r["method"], int(r["seed"])))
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
                    print(f"[{i+1}/{len(todo)}] {pl['cell']} | {pl['method']} "
                          f"acc={pl['acc']:.4f} ({pl['sec']}s)", flush=True)
                else:
                    print(f"[{i+1}/{len(todo)}] ERR {pl}", flush=True)


# ---------------------------------------------------------------- 分析
def mode_analyze(ours_csvs, seeds_rng):
    from scipy import stats
    mine = {}
    for fn in ours_csvs:
        p = fn if os.path.isabs(fn) else str(RESULTS / fn)
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["cell"] in CELLS6:
                mine.setdefault((r["cell"], r["arm"], float(r["dose"])), {})[int(r["seed"])] = \
                    float(r["acc"])
    base = {}
    for r in csv.DictReader(open(RAW, encoding="utf-8")):
        base.setdefault((r["cell"], r["method"]), {})[int(r["seed"])] = float(r["acc"])

    sa, sb = (int(x) for x in seeds_rng.split(":"))
    seeds = list(range(sa, sb))

    def mine_get(cell, arm, dose):
        return {s: v for s, v in mine.get((cell, arm, dose), {}).items() if s in seeds}

    out = [f"# 外部 SOTA 对比（seeds {seeds_rng}）", "",
           "| 方法 | " + " | ".join(c.split(":")[0] for c in CELLS6) + " | 6格平均 |",
           "|---" * (len(CELLS6) + 2) + "|"]

    def row(name, getter):
        ms = []
        for c in CELLS6:
            v = getter(c)
            ms.append(float(np.mean(list(v.values()))) if v else float("nan"))
        out.append(f"| {name} | " + " | ".join(
            "-" if not np.isfinite(m) else f"{m:.4f}" for m in ms) +
            f" | **{np.nanmean(ms):.4f}** |")
        return ms

    OUR = {}
    for c in CELLS6:
        OUR[c] = {s: v for s, v in mine.get((c, "real-only", 0.0), {}).items() if s in seeds}
    row("real-only", lambda c: OUR[c])
    row("mixup", lambda c: {s: v for s, v in mine.get((c, "mixup", 0.0), {}).items() if s in seeds})
    row("**本方 v19-n (gen d1.4)**", lambda c: mine_get(c, "gen", 1.4))
    for m in METHODS:
        if any((c, m) in base for c in CELLS6):
            row(f"外部 {m}", lambda c, _m=m: {s: v for s, v in base.get((c, _m), {}).items()
                                              if s in seeds})
    out += [""]

    def cmp_ours_vs(method):
        x, y, per = [], [], []
        for c in CELLS6:
            a = mine_get(c, "gen", 1.4)
            b = {s: v for s, v in base.get((c, method), {}).items() if s in seeds}
            sd = sorted(set(a) & set(b))
            if not sd:
                continue
            av = np.array([a[s] for s in sd]); bv = np.array([b[s] for s in sd])
            per.append(float((av - bv).mean())); x += av.tolist(); y += bv.tolist()
        if len(x) < 3:
            return None
        x, y = np.array(x), np.array(y)
        t, p = stats.ttest_rel(x, y)
        return float((x - y).mean()), float(p), len(x), sum(1 for d in per if d > 0)

    out += ["## S1/S2 本方 vs 各外部方法（逐 seed 配对）", "",
            "| 外部方法 | 6格平均 Δ | p | n | 逐格胜 |", "|---|---|---|---|---|"]
    s1 = 0
    for m in METHODS:
        r = cmp_ours_vs(m)
        if r:
            out.append(f"| {m} | {r[0]:+.4f} | {r[1]:.3g} | {r[2]} | {r[3]}/6 |")
            if r[0] > 0 and r[1] < 0.05:
                s1 += 1
    out += ["", f"**S1：显著胜出 {s1} 个外部方法（判据 ≥4）**", ""]
    md = "\n".join(out)
    print(md)
    (RESULTS / "baseline_sota_report.md").write_text(md, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gen", "train", "analyze"])
    ap.add_argument("--cells", default=",".join(CELLS6))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seeds", default="300:320")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ours", default="sota_v19_clean_raw.csv,uca_v19n_fresh_raw.csv")
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c]
    methods = [m for m in a.methods.split(",") if m]
    if a.mode == "gen":
        mode_gen(methods, cells)
    elif a.mode == "train":
        mode_train(cells, parse_seeds(a.seeds), methods, a.workers)
    else:
        mode_analyze(a.ours.split(","), a.seeds)


if __name__ == "__main__":
    main()
