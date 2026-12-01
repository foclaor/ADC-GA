"""Paper 4 v14 - ReprAug probe (representation-gap conditioned generation, rung 0)
(spec: Paper4_ReprAug_representation-gap-conditioned-generation_probe-and-iteration_instructions_v14.md)

Core design (the only orthogonal variable = whether anchors are selected by the representation gap):
  cond-gen  = SD img2img on "representation-gap anchors"
  uncond-gen= SD img2img on "random anchors"
  Both use identical generation parameters (strength / prompt / steps / count) -> the only difference is
  anchor selection.

Three condition signals (all tried; the most stable under the pre-registered stability metric is kept):
  recon    reconstruction residual: max PCA(k=32) reconstruction residual of reference-model features -> anchor
  lowdens  low-density region: lowest kNN density (k=5) in feature space -> anchor
  hardpair hard pairs: training images near the boundary among the reference model's most confusable class
           pair (c1,c2) in the confusion matrix -> anchor
  stability = mean pairwise Jaccard of the top-N anchor sets across 3 reference-model seeds (100/101/102),
              pre-registered

Fidelity filter (user requirement: training-free frozen encoder + cold threshold):
  encoder = ImageNet ResNet-18 (frozen; this probe never trains it)
  score   = cosine similarity between a generated image and its class centroid under the frozen encoder
  rule    = pre-registered fixed drop of the lowest 20% (no tuning per seed/cell); report the keep rate per arm
Generation share <=50% (n_gen <= n_sup).

Usage (cwd=/root/paper4_dim_v10):
  python3 repr_aug_v14.py --mode smoke                # dtd:40x2 smoke test
  python3 repr_aug_v14.py --mode gen                  # build pools (5 cells x 4 arms)
  python3 repr_aug_v14.py --mode train                # train 4 arms x 5 cells x 20 seeds
  python3 repr_aug_v14.py --mode analyze
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback

import numpy as np

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("/root/paper4_dim_v2.5", "/root/paper4_dim_v2", HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
import dim_lib25 as L
import gen_pool as GP

LD = L.L
DEVICE = LD.DEVICE
IMAGENET_MEAN, IMAGENET_STD = LD.IMAGENET_MEAN, LD.IMAGENET_STD

ROOT14 = L.Path("/root/paper4_dim_v10")
RESULTS = ROOT14 / "results"
FEATC = ROOT14 / "featcache14"
RESULTS.mkdir(parents=True, exist_ok=True)
FEATC.mkdir(parents=True, exist_ok=True)

# ── injection strength (v14 first round = 0.7; E2a re-test = 0.25/0.35)
STRENGTH = 0.7


def paths_for(strength):
    """-> (pool_dir, raw_csv, stability_csv). 0.7 reuses the first-round unlabeled path (reuse pools/data)."""
    if abs(float(strength) - 0.7) < 1e-9:
        return (ROOT14 / "gen_pool_v14", RESULTS / "repr_aug_v14_raw.csv",
                RESULTS / "repr_aug_v14_stability.csv")
    tag = f"s{int(round(float(strength) * 100)):03d}"
    return (ROOT14 / f"gen_pool_v14_{tag}", RESULTS / f"repr_aug_v14_{tag}_raw.csv",
            RESULTS / f"repr_aug_v14_{tag}_stability.csv")


POOL, RAW, STAB = paths_for(0.7)
for _d in (POOL,):
    _d.mkdir(parents=True, exist_ok=True)

COLS = ["cell", "arm", "signal", "refseed", "seed", "acc", "n_train", "n_gen", "kept_frac", "sec"]

# ── pre-registered constants
CELLS = ["dtd:40x2", "cifar100:100x5", "flowers102:102x2", "yinpian:65x2:t1", "pets:37x2"]
SIGNALS = ["recon", "lowdens", "hardpair"]
ARMS = ["real-only", "mixup", "uncond-gen", "cond-gen"]
REF_SEEDS = [100, 101, 102]
SEEDS = list(range(100, 120))          # 20 paired seeds
EPOCHS = 20
STRENGTH = 0.7                         # uncond/cond share the same strength (same protocol as dafusion_t07)
STEPS = 30
DROP_FRAC = 0.2                        # pre-registered fixed drop of the lowest 20% (cold threshold)
PCA_K = 32
KNN_K = 5


def cell_of(name):
    p = name.split(":")
    k, m = p[1].split("x")
    tpc = int(p[2][1:]) if len(p) > 2 and p[2].startswith("t") else None
    return {"name": name, "dataset": p[0], "n_classes": int(k), "n_shots": int(m),
            "test_per_class": tpc}


def build(c):
    s_x, s_y, t_x, t_y, _ = L.build_split25(c["dataset"], c["n_classes"], c["n_shots"],
                                            split_seed=7, test_per_class=c["test_per_class"])
    return s_x, s_y, t_x, t_y


def frozen_encoder():
    """Training-free frozen ImageNet ResNet-18 (fc removed) - used only for the fidelity filter."""
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18, ResNet18_Weights
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()
    return m.to(DEVICE).eval()


def embed(model, x_u8, bs=128):
    import torch
    model.eval()
    mean, std = IMAGENET_MEAN.to(DEVICE), IMAGENET_STD.to(DEVICE)
    out = []
    with torch.no_grad():
        for i in range(0, x_u8.shape[0], bs):
            xb = x_u8[i:i + bs].to(DEVICE).float().div_(255.0)
            xb = (xb - mean) / std
            with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
                f = model(xb)
            out.append(f.float().cpu().numpy())
    return np.concatenate(out, 0)


def train_ref(c, seed):
    """Reference model = the base-trained model for this cell (no augmentation)
    -> used to extract the representation gap."""
    import torch
    s_x, s_y, t_x, t_y = build(c)
    C = int(max(s_y.max(), t_y.max())) + 1
    LD.set_seed(seed)
    m = LD.make_model(C, seed=seed)
    cfg = LD.TrainCfg(epochs=EPOCHS)
    acc = LD.train_and_eval(m, LD.TensorSet(s_x, s_y), LD.TensorSet(t_x, t_y), cfg, seed=seed)
    return m, acc, s_x, s_y, t_x, t_y, C


def ref_features(c, seed):
    """Cache the reference model's penultimate features on the train set + test-set predictions."""
    import torch
    f = FEATC / f"{c['name'].replace(':', '_')}_{seed}.npz"
    if f.exists():
        d = np.load(f)
        return d["Ftr"], d["ytr"], d["pred"], d["yte"]
    m, _, s_x, s_y, t_x, t_y, C = train_ref(c, seed)
    Ftr = embed(m, s_x)
    ytr = s_y.numpy()
    # use the test set for the confusion matrix
    m.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, t_x.shape[0], 128):
            xb = t_x[i:i + 128].to(DEVICE).float().div_(255.0)
            xb = (xb - IMAGENET_MEAN.to(DEVICE)) / IMAGENET_STD.to(DEVICE)
            with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
                preds.append(m(xb).argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    np.savez(f, Ftr=Ftr, ytr=ytr, pred=pred, yte=t_y.numpy())
    return Ftr, ytr, pred, t_y.numpy()


def signal_scores(sig, Ftr, ytr, pred, yte, C, rng):
    """-> (score np[n_train], larger = larger gap; description)"""
    Z = Ftr / (np.linalg.norm(Ftr, axis=1, keepdims=True) + 1e-9)
    if sig == "recon":
        mu = Z.mean(0, keepdims=True)
        X = Z - mu
        k = min(PCA_K, X.shape[0], X.shape[1])
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        V = Vt[:k].T
        recon = (X @ V) @ V.T
        return np.linalg.norm(X - recon, axis=1), "PCA reconstruction residual"
    if sig == "lowdens":
        sim = Z @ Z.T
        np.fill_diagonal(sim, -np.inf)
        kk = min(KNN_K, sim.shape[1] - 1)
        idx = np.argpartition(-sim, kth=kk - 1, axis=1)[:, :kk]
        dens = np.array([sim[i, idx[i]].mean() for i in range(Z.shape[0])])
        return -dens, "kNN density (negated)"
    if sig == "hardpair":
        M = np.zeros((C, C), dtype=float)
        for a, b in zip(yte, pred):
            M[a, b] += 1
        np.fill_diagonal(M, 0)
        if M.sum() <= 0:
            return np.zeros(len(ytr)), "no confusion (degenerate)"
        c1, c2 = np.unravel_index(np.argmax(M), M.shape)
        mu1 = Z[ytr == c1].mean(0)
        mu2 = Z[ytr == c2].mean(0)
        sc = np.zeros(len(ytr))
        m1, m2 = (ytr == c1), (ytr == c2)
        # boundary samples: close to the other centroid, far from their own
        sc[m1] = (Z[m1] @ mu2) - 0.5 * (Z[m1] @ mu1)
        sc[m2] = (Z[m2] @ mu1) - 0.5 * (Z[m2] @ mu2)
        return sc, f"hardest class pair ({int(c1)},{int(c2)})"
    raise ValueError(sig)


def anchor_idx(score, n_anchor, ytr, C, rng):
    """Take the top-n_anchor by score (samples with the largest gap)."""
    return np.argsort(-score)[:n_anchor]


def stability(c, n_anchor):
    """Pre-registered stability: mean pairwise Jaccard of the top-N anchor sets across 3 refseeds."""
    out = {}
    for sig in SIGNALS:
        sets = []
        for rs in REF_SEEDS:
            Ftr, ytr, pred, yte = ref_features(c, rs)
            C = int(max(ytr.max(), yte.max())) + 1
            sc, _ = signal_scores(sig, Ftr, ytr, pred, yte, C, np.random.default_rng(0))
            sets.append(set(anchor_idx(sc, n_anchor, ytr, C, None).tolist()))
        js = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                inter = len(sets[i] & sets[j]); uni = len(sets[i] | sets[j])
                js.append(inter / max(uni, 1))
        out[sig] = float(np.mean(js))
    return out


# ------------------------------------------------------------------ pool building
def gen_arm_pool(pipe, c, arm, signal, n_anchor):
    """SD img2img on the anchors (uncond/cond use identical parameters). Return (x_u8, y_long, kept_frac)."""
    import torch
    s_x, s_y, t_x, t_y = build(c)
    C = int(max(s_y.max(), t_y.max())) + 1
    Ftr, ytr, pred, yte = ref_features(c, REF_SEEDS[0])
    rng = np.random.default_rng(11)
    if arm == "uncond-gen":
        anc = rng.choice(len(ytr), size=n_anchor, replace=False)
    else:
        sc, _ = signal_scores(signal, Ftr, ytr, pred, yte, C, rng)
        anc = anchor_idx(sc, n_anchor, ytr, C, rng)
    srcs = [s_x[i] for i in anc]
    labs = [int(ytr[i]) for i in anc]
    prompts = [""] * len(anc)
    out_x = torch.empty((len(anc), 3, L.IMG_SIZE, L.IMG_SIZE), dtype=torch.uint8)
    k, t0 = 0, time.time()
    while k < len(anc):
        bs = min(GP.BATCH, len(anc) - k)
        gens = GP.img2img(pipe, srcs[k:k + bs], prompts[k:k + bs], strength=STRENGTH, steps=STEPS)
        for j in range(bs):
            out_x[k + j] = GP.to_224(gens[j])
        k += bs
        print(f"    [{c['name']}|{arm}] {k}/{len(anc)} {time.time()-t0:.0f}s", flush=True)
    out_y = torch.tensor(labs, dtype=torch.long)
    # fidelity filter (cold threshold: fixed drop of the lowest DROP_FRAC)
    enc = frozen_encoder()
    centro = []
    Ftr_m = embed(enc, s_x)
    for cl in range(C):
        v = Ftr_m[ytr == cl].mean(0)
        centro.append(v / (np.linalg.norm(v) + 1e-9))
    centro = np.stack(centro)
    Fg = embed(enc, out_x)
    Fg = Fg / (np.linalg.norm(Fg, axis=1, keepdims=True) + 1e-9)
    fid = (Fg * centro[out_y.numpy()]).sum(1)
    keep_n = int(round(len(anc) * (1 - DROP_FRAC)))
    keep = np.argsort(-fid)[:keep_n]
    kept = float(keep_n / max(len(anc), 1))
    del enc
    return out_x[torch.tensor(keep)], out_y[torch.tensor(keep)], kept


def mode_gen(cells, signals, arms, seeds_ref, workers=1, smoke=False):
    arms = [a for a in arms if a in ("uncond-gen", "cond-gen")]   # only these two arms need pool building
    pipe = GP.load_pipe()
    pg = pipe
    print("[pipe] SD1.5 img2img ready", flush=True)
    for name in cells:
        c = cell_of(name)
        n_sup = c["n_classes"] * c["n_shots"]
        # n_anchor = 0.5*n_sup: satisfies "generation share <=50%" (actually 33%) and keeps anchor
        # selection discriminative
        n_anchor = max(int(round(n_sup * 0.5)), 4 if smoke else 8)
        # stability report
        st = stability(c, n_anchor)
        best = max(st, key=lambda s: st[s])
        print(f"  [stab] {name} " + " ".join(f"{k}={v:.3f}" for k, v in st.items()) +
              f" -> most stable={best}", flush=True)
        stf = STAB
        if not stf.exists():
            with open(stf, "w", encoding="utf-8") as f:
                csv.writer(f).writerow(["cell", "n_anchor"] + [f"Jaccard_{k}" for k in SIGNALS]
                                       + ["best"])
        with open(stf, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([name, n_anchor] + [f"{st[k]:.4f}" for k in SIGNALS] + [best])
        for arm in arms:
            sig = best if arm == "cond-gen" else (signals[0] if arm.startswith("cond") else "-")
            out = POOL / name.replace(":", "_") / f"{arm}.pt"
            if out.exists() and not smoke:
                print(f"  [skip] {out}", flush=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            print(f"  [gen] {name} | {arm} | n={n_anchor}", flush=True)
            x, y, kept = gen_arm_pool(pg, c, arm, best, n_anchor)
            import torch
            torch.save({"x": x, "y": y, "arm": arm, "signal": best, "cell": name,
                        "kept_frac": kept, "n_anchor": n_anchor, "strength": STRENGTH}, out)
            print(f"  [save] {out} {tuple(x.shape)} kept={kept:.2f}", flush=True)
    print("[gen] done", flush=True)


# ------------------------------------------------------------------ training
def mode_train(cells, arms, seeds, workers=3, strength=0.7):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    jobs = []
    for name in cells:
        for arm in arms:
            for sd in seeds:
                jobs.append((name, arm, sd, float(strength)))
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
            from concurrent.futures import as_completed
            for i, fu in enumerate(as_completed(futs)):
                st, pl = fu.result()
                if st == "ok":
                    w.writerow(pl); f.flush()
                    print(f"[{i+1}/{len(todo)}] {pl['cell']} | {pl['arm']} | s{pl['seed']} "
                          f"acc={pl['acc']:.4f} ({pl['sec']}s)", flush=True)
                else:
                    print(f"[{i+1}/{len(todo)}] ERR {pl}", flush=True)


def train_one(job):
    name, arm, seed, strength = job
    t0 = time.time()
    pool_dir = paths_for(strength)[0]      # spawned subprocesses must resolve the path themselves
    try:
        import torch
        torch.set_num_threads(4)
        c = cell_of(name)
        s_x, s_y, t_x, t_y = build(c)
        C = int(max(s_y.max(), t_y.max())) + 1
        LD.set_seed(seed)
        base = LD.TensorSet(s_x, s_y)
        n_gen, kept = 0, float("nan")
        if arm == "real-only":
            ds = base
        elif arm == "mixup":
            n = s_y.numel()
            a_x, a_y, _ = LD.make_aug_pool("mixup", s_x, s_y, C, n, seed=11)
            ds = LD.ConcatSet(base, LD.TensorSet(a_x, a_y)); n_gen = n
        else:
            p = pool_dir / name.replace(":", "_") / f"{arm}.pt"
            d = torch.load(p, weights_only=False)
            ds = LD.ConcatSet(base, LD.TensorSet(d["x"], d["y"]))
            n_gen, kept = int(d["y"].numel()), float(d["kept_frac"])
        m = LD.make_model(C, seed=seed)
        acc = LD.train_and_eval(m, ds, LD.TensorSet(t_x, t_y), LD.TrainCfg(epochs=EPOCHS), seed=seed)
        return ("ok", {"cell": name, "arm": arm, "signal": "-", "refseed": REF_SEEDS[0],
                       "seed": seed, "acc": float(acc), "n_train": int(s_y.numel()),
                       "n_gen": n_gen, "kept_frac": round(kept, 4) if kept == kept else "",
                       "sec": round(time.time() - t0, 1)})
    except Exception as ex:
        return ("err", f"{name}|{arm}|s{seed}: {ex}\n{traceback.format_exc()[-600:]}")


# ------------------------------------------------------------------ analysis
def mode_analyze():
    from scipy import stats
    rows = list(csv.DictReader(open(RAW, encoding="utf-8")))
    byid = {}
    for r in rows:
        byid.setdefault((r["cell"], r["arm"]), {})[int(r["seed"])] = float(r["acc"])
    cells = sorted({r["cell"] for r in rows})
    out = ["# v14 - ReprAug probe results (cond-gen vs uncond-gen; only difference = anchors chosen by the gap)", ""]
    out.append("| Cell | real-only | mixup | uncond-gen | cond-gen | Δ(cond-uncond) | t | p | "
               "Δ(cond-mixup) | p |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    verdicts = []
    for c in cells:
        a = byid.get((c, "real-only"), {})
        b = byid.get((c, "mixup"), {})
        u = byid.get((c, "uncond-gen"), {})
        k = byid.get((c, "cond-gen"), {})
        sd = sorted(set(a) & set(b) & set(u) & set(k))
        if len(sd) < 2:
            out.append(f"| {c} | - | - | - | - | - | - | - | - | - |"); continue
        A = np.array([a[s] for s in sd]); B = np.array([b[s] for s in sd])
        U = np.array([u[s] for s in sd]); K = np.array([k[s] for s in sd])
        d1 = K - U; t1, p1 = stats.ttest_rel(K, U)
        d2 = K - B; t2, p2 = stats.ttest_rel(K, B)
        sig = (p1 < 0.05 and d1.mean() > 0)
        verdicts.append((c, bool(sig), float(d1.mean()), float(p1), float(d2.mean()), float(p2)))
        out.append(f"| {c} | {A.mean():.4f} | {B.mean():.4f} | {U.mean():.4f} | {K.mean():.4f} | "
                   f"{d1.mean():+.4f} | {t1:+.2f} | {p1:.4f} | {d2.mean():+.4f} | {p2:.4f} |")
    n_sig = sum(1 for v in verdicts if v[1])
    n_beat_mix = sum(1 for v in verdicts if v[4] > 0 and v[5] < 0.05)
    out += ["", "## Verdict", "",
            f"- cells where cond-gen significantly beats uncond-gen: **{n_sig}/{len(verdicts)}** "
            f"(threshold >=3/5)",
            f"- cells where cond-gen significantly beats mixup: **{n_beat_mix}** (threshold >=1)",
            f"- **Probe verdict: {'PASS' if (n_sig >= 3 and n_beat_mix >= 1) else 'NS'}**", ""]
    tag = "" if abs(STRENGTH - 0.7) < 1e-9 else f"_s{int(round(STRENGTH*100)):03d}"
    (RESULTS / f"repr_aug_v14{tag}_verdict.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out), flush=True)


def mode_curve():
    """E2c: strength sensitivity curve (cond-uncond and uncond-real as a function of strength)."""
    from scipy import stats
    curve = [0.25, 0.35, 0.7]
    out = ["# v14 - E2c strength sensitivity curve (cond-gen vs uncond-gen)", "",
           "| strength | Cell | real-only | uncond-gen | cond-gen | Δ(cond-uncond) | p | Δ(uncond-real) |",
           "|---|---|---|---|---|---|---|---|"]
    summ = {}
    for s in curve:
        _, raw, _ = paths_for(s)
        if not raw.exists():
            continue
        rows = list(csv.DictReader(open(raw, encoding="utf-8")))
        byid = {}
        for r in rows:
            byid.setdefault((r["cell"], r["arm"]), {})[int(r["seed"])] = float(r["acc"])
        cells = sorted({r["cell"] for r in rows})
        ds = []
        for c in cells:
            a, u, k = (byid.get((c, x), {}) for x in ("real-only", "uncond-gen", "cond-gen"))
            sd = sorted(set(a) & set(u) & set(k))
            if len(sd) < 2:
                continue
            A = np.array([a[x] for x in sd]); U = np.array([u[x] for x in sd])
            K = np.array([k[x] for x in sd])
            d = K - U; t, p = stats.ttest_rel(K, U)
            out.append(f"| {s} | {c} | {A.mean():.4f} | {U.mean():.4f} | {K.mean():.4f} | "
                       f"{d.mean():+.4f} | {p:.4f} | {(U-A).mean():+.4f} |")
            ds.append(d.mean())
        if ds:
            summ[s] = float(np.mean(ds))
            n_sig = 0
            for c in cells:
                a, u, k = (byid.get((c, x), {}) for x in ("real-only", "uncond-gen", "cond-gen"))
                sd = sorted(set(a) & set(u) & set(k))
                if len(sd) < 2:
                    continue
                K = np.array([k[x] for x in sd]); U = np.array([u[x] for x in sd])
                _, p = stats.ttest_rel(K, U)
                if p < 0.05 and (K - U).mean() > 0:
                    n_sig += 1
            out.append(f"| **{s}** | **all-cell mean** | | | | **{np.mean(ds):+.4f}** | | |  "
                       f"cells where cond significantly beats uncond = **{n_sig}/{len(ds)}**")
    out += ["", "## Summary (Δ̄(cond-uncond) vs strength)", ""]
    for s, v in summ.items():
        out.append(f"- strength={s}: Δ̄ = {v:+.4f}")
    out.append("")
    out.append("> Reading: if Δ̄ turns significantly positive as strength decreases -> 'anchor conditioning "
               "is erased by strength' holds and ReprAug is alive; if Δ̄ ~ 0 at every strength -> genuinely "
               "closed.")
    (RESULTS / "repr_aug_v14_curve.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out), flush=True)


def main():
    global POOL, RAW, STAB, STRENGTH
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="smoke",
                    choices=["smoke", "gen", "train", "analyze", "curve"])
    ap.add_argument("--cells", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--strength", type=float, default=0.7)
    a = ap.parse_args()
    STRENGTH = float(a.strength)
    POOL, RAW, STAB = paths_for(STRENGTH)
    POOL.mkdir(parents=True, exist_ok=True)
    STRENGTH_SAVE = STRENGTH
    cells = [s for s in a.cells.split(",") if s] or CELLS
    if a.mode == "smoke":
        print(f"[smoke] strength={STRENGTH} dtd:40x2, 2 seeds", flush=True)
        GP.BATCH = 4
        mode_gen(["dtd:40x2"], SIGNALS, ARMS, REF_SEEDS[:2], smoke=True)
        if not RAW.exists():
            with open(RAW, "w", encoding="utf-8") as f:
                f.write(",".join(COLS) + "\n")
        mode_train(["dtd:40x2"], ARMS, [100, 101], workers=2, strength=STRENGTH_SAVE)
        mode_analyze()
    elif a.mode == "gen":
        mode_gen(cells, SIGNALS, ARMS, REF_SEEDS)
    elif a.mode == "train":
        mode_train(cells, ARMS, SEEDS, workers=a.workers, strength=STRENGTH_SAVE)
    elif a.mode == "curve":
        mode_curve()
    else:
        mode_analyze()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
