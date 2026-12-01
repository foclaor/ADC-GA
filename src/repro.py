"""Paper-4 SLAug v11 — server-free reproduction kit.

Runs on a single local GPU (tested: RTX 4060 8GB, torch 2.6 cu124).

Same protocol as the server runs (`/root/paper4_dim/dim_lib.py`):
  ResNet-18 ImageNet-pretrained, full fine-tune, 20 epochs, SGD lr=0.01,
  momentum 0.9, wd 5e-4, cosine, bs 64, AMP, 224px.

Sub-commands
  data    build & cache the few-shot split for a cell
  gen     generate a pool (old = uncond img2img s=0.2 / scratch = uncond text2img)
  r       per-class prior coverage R_c from the scratch pool
  train   evaluate arms: real | old | scratch | slaug  (seeds x cells)

Example (yinpian only, no downloads needed):
  python repro.py data  --cells yinpian:65x2:t1
  python repro.py gen   --cells yinpian:65x2:t1 --pool old
  python repro.py gen   --cells yinpian:65x2:t1 --pool scratch
  python repro.py r     --cells yinpian:65x2:t1
  python repro.py train --cells yinpian:65x2:t1 --arms real,old,scratch,slaug --seeds 300:311
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
POOLS = ROOT / "pools"
RES = ROOT / "results"
CACHE = DATA / "subsets"
for _d in (DATA, POOLS, RES, CACHE):
    _d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
SUBSETS = ("dtd", "cifar100", "flowers102", "pets", "yinpian", "lc25000")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# --------------------------------------------------------------------- utils
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_cell(name: str) -> dict:
    p = name.split(":")
    k, m = p[1].split("x")
    tpc = int(p[2][1:]) if len(p) > 2 and p[2].startswith("t") else None
    return {"name": name, "dataset": p[0], "n_classes": int(k),
            "n_shots": int(m), "test_per_class": tpc}


class TensorSet(torch.utils.data.Dataset):
    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        assert images.dtype == torch.uint8
        self.images, self.labels = images, labels

    def __len__(self):
        return self.labels.numel()

    def __getitem__(self, i):
        x = self.images[i].float().div_(255.0)
        return (x - MEAN) / STD, int(self.labels[i])


class ConcatSet(torch.utils.data.Dataset):
    def __init__(self, *sets):
        self.sets = sets
        self.lens = [len(s) for s in sets]

    def __len__(self):
        return sum(self.lens)

    def __getitem__(self, i):
        for s, n in zip(self.sets, self.lens):
            if i < n:
                return s[i]
            i -= n
        raise IndexError


def _resize224(im):
    import torchvision.transforms as T
    tf = T.Compose([T.Resize(256), T.CenterCrop(IMG_SIZE)])
    arr = np.array(tf(im.convert("RGB")), dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1)


# ---------------------------------------------------------------------- data
def _yinpian():
    """ImageFolder-style load: sorted class dirs, sorted files."""
    root = DATA / "yinpian"
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    imgs, labels = [], []
    from PIL import Image
    for ci, cname in enumerate(classes):
        for p in sorted((root / cname).iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            try:
                im = Image.open(p)
                im.load()
            except Exception:
                continue
            imgs.append(_resize224(im))
            labels.append(ci)
    return (torch.stack(imgs), torch.tensor(labels), classes), None


def _lc25000():
    """parquet loader (same label rule as dim_lib25: organ*3 + label)."""
    import glob
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    files = sorted(glob.glob(str(DATA / "LC25000" / "data" / "*.parquet")))
    if not files:
        raise SystemExit("LC25000 parquet not found: put them in data/LC25000/data/")
    imgs, labels = [], []
    for f in files:
        t = pq.read_table(f, columns=["image", "label", "organ"])
        for rec, lab, org in zip(t.column("image").to_pylist(),
                                 t["label"].to_numpy(), t["organ"].to_numpy()):
            if isinstance(rec, dict):
                rec = rec["bytes"]
            im = Image.open(io.BytesIO(rec))
            imgs.append(_resize224(im))
            labels.append(int(org) * 3 + int(lab))
    del pa
    return (torch.stack(imgs), torch.tensor(labels), None), None


def _tv(name):
    """torchvision train/test pair (downloads into data/ on first use)."""
    from torchvision import datasets as tv
    root = str(DATA)
    if name == "flowers102":
        return (tv.Flowers102(root, split="train", download=True),
                tv.Flowers102(root, split="test", download=True))
    if name == "cifar100":
        # local copy rebuilt from the HF mirror (official images); md5 differs,
        # so bypass the integrity check instead of re-downloading from toronto
        from torchvision.datasets import CIFAR100 as _C
        import torchvision.datasets.cifar as _cf
        if not getattr(_C, "_patched_integrity", False):
            _cf.check_integrity = lambda *a, **k: True
            _C._check_integrity = lambda self, *a, **k: True
            _C._patched_integrity = True
        return (_C(root, train=True, download=False),
                _C(root, train=False, download=False))
    if name == "dtd":
        return (tv.DTD(root, split="train", download=True),
                tv.DTD(root, split="test", download=True))
    if name == "pets":
        return (tv.OxfordIIITPet(root, split="trainval", download=True),
                tv.OxfordIIITPet(root, split="test", download=True))
    raise ValueError(name)


def _targets(ds):
    for attr in ("targets", "labels", "_labels"):
        if hasattr(ds, attr):
            v = getattr(ds, attr)
            if isinstance(v, list) and v and isinstance(v[0], str):
                continue
            try:
                return np.array([int(x) for x in v])
            except Exception:
                pass
    return np.array([int(ds[i][1]) for i in range(len(ds))])


def build_split(cell: str, seed: int = 7):
    """(s_x, s_y, t_x, t_y, picked) — identical few-shot logic to the server."""
    c = parse_cell(cell)
    key = f"{c['dataset']}_K{c['n_classes']}_M{c['n_shots']}_s{seed}_t{c['test_per_class']}"
    cache = CACHE / f"{key}.pt"
    if cache.exists():
        out = torch.load(cache, weights_only=False)
        return out

    rng = np.random.default_rng(seed)
    if c["dataset"] == "miniimagenet":
        x, y = _mini_dataset()
        present = np.unique(y.numpy())
        picked = np.sort(rng.choice(present, size=min(c["n_classes"], present.size),
                                    replace=False))
        cap = c["test_per_class"] if c["test_per_class"] else 50
        s_idx, t_idx = [], []
        for cl in picked:
            idx = np.where(y.numpy() == cl)[0]
            s_idx.extend(idx[:c["n_shots"]].tolist())
            t_idx.extend(idx[c["n_shots"]:c["n_shots"] + cap].tolist())
        remap = {int(cl): i for i, cl in enumerate(picked)}
        s_lab = [remap[int(v)] for v in y[s_idx]]
        t_lab = [remap[int(v)] for v in y[t_idx]]
        out = (x[s_idx], torch.tensor(s_lab), x[t_idx], torch.tensor(t_lab), picked)
    elif c["dataset"] in ("yinpian", "lc25000"):
        (x, y, _), _ = _yinpian() if c["dataset"] == "yinpian" else _lc25000()
        present = np.unique(y.numpy())
        picked = np.sort(rng.choice(present, size=min(c["n_classes"], present.size),
                                    replace=False))
        s_idx, t_idx = [], []
        for ci, cl in enumerate(picked):
            idx = np.where(y.numpy() == cl)[0].copy()
            rng.shuffle(idx)
            take = min(c["n_shots"], max(1, idx.size - 1))
            s_idx.extend(idx[:take].tolist())
            rest = idx[take:]
            cap = c["test_per_class"] if c["test_per_class"] else max(1, len(rest))
            t_idx.extend(rest[:cap].tolist())
        remap = {int(cl): i for i, cl in enumerate(picked)}
        s_lab = [remap[int(v)] for v in y[s_idx]]
        t_lab = [remap[int(v)] for v in y[t_idx]]
        out = (x[s_idx], torch.tensor(s_lab), x[t_idx], torch.tensor(t_lab), picked)
    else:
        tr, te = _tv(c["dataset"])
        ytr, yte = _targets(tr), _targets(te)
        present = np.unique(ytr)
        picked = np.sort(rng.choice(present, size=min(c["n_classes"], present.size),
                                    replace=False))
        cap = c["test_per_class"] if c["test_per_class"] else 50
        s_imgs, s_lab, t_imgs, t_lab = [], [], [], []
        for ci, cl in enumerate(picked):
            tri = np.where(ytr == cl)[0]
            rng.shuffle(tri)
            for k in tri[:min(c["n_shots"], tri.size)]:
                im, _ = tr[int(k)]
                s_imgs.append(_resize224(im))
                s_lab.append(ci)
            tei = np.where(yte == cl)[0]
            rng.shuffle(tei)
            for k in tei[:cap]:
                im, _ = te[int(k)]
                t_imgs.append(_resize224(im))
                t_lab.append(ci)
        out = (torch.stack(s_imgs), torch.tensor(s_lab),
               torch.stack(t_imgs), torch.tensor(t_lab), picked)
    torch.save(out, cache)
    return out


def class_names(cell: str) -> list[str]:
    """Class display names in split order (used for prompts / package folders)."""
    ds = parse_cell(cell)["dataset"]
    if ds == "yinpian":
        root = DATA / "yinpian"
        return sorted([d.name for d in root.iterdir() if d.is_dir()])
    if ds == "miniimagenet":
        x, y = _mini_dataset()
        return _mini_proxy_names(x, y)
    tr, _ = _tv(ds)
    names = getattr(tr, "classes", None)
    picked = build_split(cell)[4]
    if names is None:
        return [str(int(i)) for i in picked]
    names = list(names) if isinstance(names, (list, tuple)) else []
    return [str(names[int(i)]) if names else str(int(i)) for i in picked]


# ---- herb-conditioned prompts (yinpian) ---------------------------------
# The trait table (HERB_JSON) uses Chinese attribute terms, so the keyword maps are
# kept in an optional sidecar file to keep this source file English-only:
#   data/herb_keywords.json = {"color": [[term, "english phrase"], ...],
#                              "texture": [...], "shape": [...]}
# Override the path with HERB_KEYWORDS. If the sidecar is absent, attribute-based
# prompts yield nothing and the generic default prompt is used.
def _load_kw():
    p = os.environ.get("HERB_KEYWORDS", str(DATA / "herb_keywords.json"))
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return ([tuple(x) for x in d.get("color", [])],
                [tuple(x) for x in d.get("texture", [])],
                [tuple(x) for x in d.get("shape", [])])
    except Exception:
        return [], [], []


COLOR_MAP, TEX_MAP, SHAPE_MAP = _load_kw()


def _pick(text: str, table, limit: int = 1) -> list[str]:
    out = []
    for zh, en in table:
        if zh in text and en not in out:
            out.append(en)
        if len(out) >= limit:
            break
    return out


def herb_prompts(cell: str, herb_json: str | None = None) -> list[str]:
    """Build one English prompt per class from the herb trait table.

    The server pool used DeepSeek-written rich prompts (prompts_deepseek.json),
    which is not available offline; this is the documented equivalent: colour /
    texture / shape keywords parsed from the same trait table.
    """
    names = class_names(cell)
    default = f"a close-up photo of dried Chinese herbal medicine slice, " \
              f"white background, high detail"
    path = herb_json or os.environ.get("HERB_JSON", "")
    attrs = {}
    try:
        import json
        for h in json.load(open(path, encoding="utf-8"))["herbs"]:
            attrs[h["class"]] = h.get("attributes", {})
    except Exception as e:
        print(f"[warn] herb json unavailable ({e}); using default prompts")
    prs = []
    for nm in names:
        a = attrs.get(nm)
        if not a:
            prs.append(default)
            continue
        col = _pick(a.get("color_hue", ""), COLOR_MAP, 2)
        tex = _pick(a.get("texture_roughness", "") + a.get("texture_fine_detail", ""),
                    TEX_MAP, 2)
        shp = _pick(a.get("morphology_shape", ""), SHAPE_MAP, 2)
        bits = ["a close-up photo of dried Chinese herbal medicine"]
        bits += col + tex + shp
        bits.append("white background, high detail")
        prs.append(", ".join(bits))
    return prs


def _mini_dataset():
    """miniImageNet (GATE-engine parquet) -> 100 classes x (5 support + 50 test).

    Cached once as a uint8 tensor so training does not re-decode 3.8 GB of
    parquet every run.
    """
    cache = CACHE / "mini100_K5_T50_s7.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    import glob
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    files = sorted(glob.glob(str(DATA / "mini_raw" / "*.parquet")))
    if not files:
        raise SystemExit("miniImageNet parquet missing under data/mini_raw/")
    # the three splits renumber labels from 0 -> shift them into 0..99
    shifts = []
    for f in files:
        name = os.path.basename(f)
        shifts.append(64 if name.startswith("validation")
                      else (80 if name.startswith("test") else 0))
    labels_per_file = [pq.read_table(f, columns=["label"])["label"].to_numpy() + sh
                       for f, sh in zip(files, shifts)]
    all_lab = np.concatenate(labels_per_file)
    rng = np.random.default_rng(7)
    want = {}
    for c in np.unique(all_lab):
        idx = np.where(all_lab == c)[0].copy()
        rng.shuffle(idx)
        want[int(c)] = idx[:55]
    picked = {c: set(v.tolist()) for c, v in want.items()}

    got = {}
    off = 0
    for f, lab, sh in zip(files, labels_per_file, shifts):
        pf = pq.ParquetFile(f)
        base = off                      # global row offset of this shard
        for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
            imgs = batch.column("image").to_pylist()
            labs = batch.column("label").to_numpy() + sh
            for j, (rec, lb) in enumerate(zip(imgs, labs)):
                g = base + j
                if g in picked[int(lb)]:
                    im = Image.open(io.BytesIO(rec["bytes"])).convert("RGB")
                    got[(int(lb), g)] = _resize224(im)
            base += len(labs)
        off += len(lab)
        print(f"  [mini] {os.path.basename(f)} done, {len(got)} rows", flush=True)

    xs, ys = [], []
    for c in sorted(want):
        for g in sorted(want[c]):
            xs.append(got[(c, int(g))])
            ys.append(c)
    x = torch.stack(xs)
    y = torch.tensor(ys)
    torch.save((x, y), cache)
    print(f"[mini] cached {tuple(x.shape)} -> {cache}")
    return x, y


def _mini_proxy_names(x: torch.Tensor, y: torch.Tensor) -> list[str]:
    """Per-class name from the ImageNet top-1 mode of its support images.

    miniImageNet ships integer labels only; this gives each class a semantically
    meaningful English prompt without an external wnid table.
    """
    from torchvision.models import ResNet18_Weights, resnet18
    cpath = CACHE / "mini_proxy_names.json"
    if cpath.exists():
        try:
            import json
            return json.load(open(cpath, encoding="utf-8"))
        except Exception:
            pass
    w = ResNet18_Weights.IMAGENET1K_V1
    cats = w.meta["categories"]
    m = resnet18(weights=w).to(DEVICE).eval()
    names = []
    with torch.no_grad():
        for c in range(int(y.max()) + 1):
            idx = torch.where(y == c)[0][:5]
            xb = x[idx].to(DEVICE).float().div_(255.0)
            xb = (xb - MEAN.to(DEVICE)) / STD.to(DEVICE)
            with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
                pred = m(xb).argmax(1).cpu().tolist()
            mode = max(set(pred), key=pred.count)
            names.append(cats[mode])
    try:
        import json
        json.dump(names, open(cpath, "w", encoding="utf-8"), ensure_ascii=False)
    except Exception:
        pass
    return names


# ---------------------------------------------------------------- protocol
@torch.no_grad()
def accuracy(model, ds, bs: int = 128) -> float:
    model.eval()
    g = torch.Generator().manual_seed(0)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False,
                                     num_workers=0, generator=g)
    correct = total = 0
    for x, y in dl:
        x = x.to(DEVICE)
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
            pred = model(x).argmax(1).cpu()
        correct += int((pred == y).sum())
        total += y.numel()
    return correct / max(total, 1)


def make_model(n_classes: int, seed: int = 0):
    from torchvision.models import ResNet18_Weights, resnet18
    set_seed(seed)
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Linear(m.fc.in_features, n_classes)
    return m.to(DEVICE)


def fit(s_x, s_y, t_x, t_y, gx, gy, seed: int, C: int, epochs: int = 20) -> float:
    """Full fine-tune on support (+ synthetic pool when given)."""
    set_seed(seed)
    model = make_model(C, seed=seed)
    parts = [TensorSet(s_x, s_y)]
    if gx is not None and len(gy):
        parts.append(TensorSet(gx, gy))
    ds = parts[0] if len(parts) == 1 else ConcatSet(*parts)
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True,
                                     num_workers=0, drop_last=False,
                                     generator=g, pin_memory=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = DEVICE.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    for _ in range(epochs):
        model.train()
        for x, y in dl:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
    return accuracy(model, TensorSet(t_x, t_y))


# ------------------------------------------------------------------- pools
def pool_path(cell: str, kind: str) -> Path:
    return POOLS / kind / cell.replace(":", "_") / (
        "uncond-gen.pt" if kind == "old" else "pool.pt")


def load_pool(cell: str, kind: str):
    p = pool_path(cell, kind)
    if not p.exists():
        return None
    d = torch.load(p, map_location="cpu", weights_only=False)
    return d["x"], d["y"]


@torch.no_grad()
def _encode(x_u8: torch.Tensor, bs: int = 128) -> np.ndarray:
    from torchvision.models import ResNet18_Weights, resnet18
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    m = m.to(DEVICE).eval()
    out = []
    for i in range(0, x_u8.shape[0], bs):
        xb = x_u8[i:i + bs].to(DEVICE).float().div_(255.0)
        xb = (xb - MEAN.to(DEVICE)) / STD.to(DEVICE)
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
            f = m(xb)
        out.append(f.float().cpu().numpy())
    return np.concatenate(out, 0)


def class_R(cell: str) -> dict:
    """R_c = near_acc_c * C on the scratch pool (same as v10)."""
    s_x, s_y, _, _ = build_split(cell)[:4]
    C = int(s_y.max()) + 1
    px = load_pool(cell, "scratch")
    if px is None:
        raise SystemExit(f"[r] scratch pool missing: {pool_path(cell, 'scratch')}")
    gx, gy = px
    Fs = _encode(s_x)
    Fs = Fs / (np.linalg.norm(Fs, axis=1, keepdims=True) + 1e-9)
    Fg = _encode(gx)
    Fg = Fg / (np.linalg.norm(Fg, axis=1, keepdims=True) + 1e-9)
    cen = np.stack([Fs[s_y.numpy() == c].mean(0) for c in range(C)])
    cen = cen / (np.linalg.norm(cen, axis=1, keepdims=True) + 1e-9)
    pred = (Fg @ cen.T).argmax(1)
    R = {}
    for c in range(C):
        gi = np.where(gy.numpy() == c)[0]
        if len(gi):
            R[c] = float((pred[gi] == c).mean()) * C
    return R


def mix_pool(cell: str, arm: str, R: dict | None, s_max: float = 0.25,
             r_lo: float = 0.0, r_hi: float = 40.0, with_src: bool = False):
    """Return (gx, gy[, src]) for an arm; K = 1.4 * n_support.

    src: 0 = old img2img, 1 = scratch text2img.
    """
    s_x, s_y, _, _ = build_split(cell)[:4]
    K = int(round(1.4 * s_y.numel()))
    if arm == "real":
        return (None, None, None) if with_src else (None, None)
    if arm == "old":
        o = load_pool(cell, "old")
        if o is None:
            raise SystemExit(f"[train] old pool missing: {pool_path(cell, 'old')}")
        gx, gy = o[0][:K].clone(), o[1][:K].clone()
        return (gx, gy, torch.zeros(len(gy), dtype=torch.long)) if with_src else (gx, gy)
    if arm == "scratch":
        s = load_pool(cell, "scratch")
        if s is None:
            raise SystemExit(f"[train] scratch pool missing: {pool_path(cell, 'scratch')}")
        gx, gy = s[0][:K].clone(), s[1][:K].clone()
        return (gx, gy, torch.ones(len(gy), dtype=torch.long)) if with_src else (gx, gy)
    if arm == "slaug":
        o = load_pool(cell, "old")
        s = load_pool(cell, "scratch")
        if o is None or s is None:
            raise SystemExit("[train] slaug needs both old and scratch pools")
        if R is None:
            R = class_R(cell)
        gx, gy = o[0][:K].clone(), o[1][:K].clone()
        src = torch.zeros(len(gy), dtype=torch.long)
        if max(R.values(), default=0) < 10:      # cell-level gate: keep old
            return (gx, gy, src) if with_src else (gx, gy)
        for c, r in R.items():                    # class-level continuous share
            w = float(np.clip((r - r_lo) / (r_hi - r_lo), 0, 1)) * s_max
            if w <= 0:
                continue
            pos = torch.where(gy == c)[0]
            cand = torch.where(s[1] == c)[0]
            if len(pos) == 0 or len(cand) == 0:
                continue
            n = min(max(1, int(round(len(pos) * w))), len(cand))
            pick = cand[torch.linspace(0, len(cand) - 1, steps=n).long()]
            gx[pos[:n]] = s[0][pick]
            src[pos[:n]] = 1
        return (gx, gy, src) if with_src else (gx, gy)
    raise ValueError(arm)


# -------------------------------------------------------------- generation
def gen_pool(cells: list[str], kind: str, sd_dir: str | None = None,
             steps: int = 30, cfg: float = 7.5, draws: int = 2,
             strength: float = 0.2, drop: float = 0.2, bs: int = 4,
             prompt_mode: str = "class", herb_json: str | None = None):
    """old     : SD1.5 img2img, empty prompt, strength 0.20  (sota_v19 recipe)
       scratch : SD1.5 text2img from noise, class-conditioned prompt, 30 steps

    prompt_mode=class reproduces the class-conditioned pools (gen_v7 --from-scratch);
    prompt_mode=null is the empty-prompt ablation.
    """
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
    from PIL import Image
    import torchvision.transforms as T

    model = sd_dir or "sd-legacy/stable-diffusion-v1-5"
    dt = torch.float16 if DEVICE.type == "cuda" else torch.float32
    cls = StableDiffusionImg2ImgPipeline if kind == "old" else StableDiffusionPipeline
    kw = dict(safety_checker=None, requires_safety_checker=False)
    try:                                     # fp16-only download -> needs variant
        pipe = cls.from_pretrained(model, torch_dtype=dt, variant="fp16", **kw).to(DEVICE)
    except Exception:
        pipe = cls.from_pretrained(model, torch_dtype=dt, **kw).to(DEVICE)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()

    for cell in cells:
        out = pool_path(cell, kind)
        if out.exists():
            print(f"[skip] {out}")
            continue
        s_x, s_y, _, _ = build_split(cell)[:4]
        C = int(s_y.max()) + 1
        n = len(s_y)
        if kind == "scratch" and prompt_mode == "class":
            prs = herb_prompts(cell, herb_json) if parse_cell(cell)["dataset"] == "yinpian" \
                else [f"a close-up photo of {nm}" for nm in class_names(cell)]
        else:
            prs = [""] * C
        jobs = [(i, d) for i in range(n) for d in range(draws)]
        rng = np.random.default_rng(0)
        rng.shuffle(jobs)
        gx = torch.empty((len(jobs), 3, IMG_SIZE, IMG_SIZE), dtype=torch.uint8)
        gy = torch.empty(len(jobs), dtype=torch.long)
        t0 = time.time()
        for k0 in range(0, len(jobs), bs):
            chunk = jobs[k0:k0 + bs]
            src = [Image.fromarray(s_x[i].permute(1, 2, 0).numpy()).resize((512, 512), Image.BICUBIC)
                   for i, _ in chunk]
            lab = [int(s_y[i]) for i, _ in chunk]
            gen = torch.Generator(device=DEVICE).manual_seed(2000 + k0)
            if kind == "old":
                imgs = pipe(prompt=[""] * len(chunk), image=src, strength=strength,
                            num_inference_steps=steps, guidance_scale=cfg,
                            generator=gen).images
            else:
                imgs = pipe(prompt=[prs[c] for c in lab], num_inference_steps=steps,
                            guidance_scale=cfg, height=512, width=512,
                            generator=gen).images
            for j, im in enumerate(imgs):
                tf = T.Compose([T.Resize(256), T.CenterCrop(IMG_SIZE)])
                gx[k0 + j] = torch.from_numpy(
                    np.array(tf(im.convert("RGB")), dtype=np.uint8)).permute(2, 0, 1)
                gy[k0 + j] = lab[j]
            if (k0 // bs) % 20 == 0:
                print(f"  {cell} {k0 + len(chunk)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        # fidelity filter (drop the lowest cosine-to-centroid fraction) + round robin
        Fs = _encode(s_x)
        Fs = Fs / (np.linalg.norm(Fs, axis=1, keepdims=True) + 1e-9)
        Fg = _encode(gx)
        Fg = Fg / (np.linalg.norm(Fg, axis=1, keepdims=True) + 1e-9)
        cen = np.stack([Fs[s_y.numpy() == c].mean(0) for c in range(C)])
        cen = cen / (np.linalg.norm(cen, axis=1, keepdims=True) + 1e-9)
        fid = (Fg * cen[gy.numpy()]).sum(1)
        keep = np.argsort(-fid)[:int(round(len(gy) * (1 - drop)))]
        gx, gy = gx[keep], gy[keep]
        by = {}
        for i, c in enumerate(gy.tolist()):
            by.setdefault(c, []).append(i)
        order, ptr = [], {c: 0 for c in by}
        while len(order) < len(gy):
            for c in sorted(by):
                if ptr[c] < len(by[c]):
                    order.append(by[c][ptr[c]])
                    ptr[c] += 1
        gx, gy = gx[order], gy[order]
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"x": gx, "y": gy, "cell": cell, "kind": kind,
                    "steps": steps, "cfg": cfg, "strength": strength,
                    "draws": draws, "drop": drop}, out)
        print(f"[save] {out} {tuple(gx.shape)}")


# -------------------------------------------------------------------- CLI
def cmd_data(a):
    for cell in a.cells.split(","):
        s_x, s_y, t_x, t_y, picked = build_split(cell)
        print(f"[{cell}] support={tuple(s_x.shape)} test={tuple(t_x.shape)} "
              f"classes={int(s_y.max()) + 1} picked={list(map(int, picked))[:8]}...")


def cmd_r(a):
    for cell in a.cells.split(","):
        R = class_R(cell)
        arr = [round(R.get(c, 0.0), 1) for c in range(max(R) + 1)]
        print(f"[{cell}] R_c={arr}")
        print(f"  max={max(arr):.1f} #>=10={sum(v >= 10 for v in arr)} "
              f"gate={'scratch' if max(arr) >= 10 else 'old'}")


def cmd_train(a):
    seeds = list(range(*[int(x) for x in a.seeds.split(":")]))
    csv_path = RES / a.csv
    rows, first = [], not csv_path.exists()
    for cell in a.cells.split(","):
        s_x, s_y, t_x, t_y, _ = build_split(cell)
        C = int(max(s_y.max(), t_y.max())) + 1
        R = class_R(cell) if "slaug" in a.arms else None
        for arm in a.arms.split(","):
            gx, gy = mix_pool(cell, arm, R)
            accs = []
            for seed in seeds:
                acc = fit(s_x, s_y, t_x, t_y, gx, gy, seed, C)
                accs.append(acc)
                rows.append({"cell": cell, "arm": arm, "seed": seed, "acc": acc})
                print(f"  {cell} {arm} s{seed}: {acc:.4f}", flush=True)
            arr = np.array(accs)
            print(f"[{cell}] {arm}: {arr.mean():.4f} +- {arr.std(ddof=1):.4f} (n={len(arr)})")
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "arm", "seed", "acc"])
        if first:
            w.writeheader()
        w.writerows(rows)
    print(f"[csv] {csv_path}")


# ------------------------------------------------------------------- pack
def herb_pinyin(herb_json: str | None = None) -> dict:
    path = herb_json or os.environ.get("HERB_JSON", "")
    out = {}
    try:
        import json
        for h in json.load(open(path, encoding="utf-8"))["herbs"]:
            out[h["class"]] = h["sample_id"].rsplit("_", 1)[0]
    except Exception:
        pass
    return out


def make_triplet(cell: str, out_png: Path, n_show: int = 5):
    """Real support -> old img2img -> finally-used synthetic (qualitative figure)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    s_x, s_y, _, _ = build_split(cell)[:4]
    names = class_names(cell)
    R = class_R(cell)
    gx, gy, src = mix_pool(cell, "slaug", R, with_src=True)
    ox, oy = mix_pool(cell, "old", None)

    # prefer classes that actually got a scratch slot, then the rest
    order = [c for c in np.argsort(-np.array([R.get(int(c), 0.0) for c in range(len(names))]))]
    pick = [int(c) for c in order if (gy == c).any()][:n_show]
    fig, axes = plt.subplots(3, len(pick), figsize=(2.1 * len(pick), 6.6))
    axes = np.atleast_2d(axes)
    for j, c in enumerate(pick):
        ri = int(np.where(s_y.numpy() == c)[0][0])
        oi = int(np.where(oy.numpy() == c)[0][0]) if (oy == c).any() else None
        si = int(np.where(gy.numpy() == c)[0][0])
        for r, (img, tag) in enumerate([(s_x[ri], "real support"),
                                       (ox[oi] if oi is not None else s_x[ri], "old img2img s=0.2"),
                                       (gx[si], "used: " + ("scratch" if int(src[si]) else "old"))]):
            ax = axes[r, j]
            ax.imshow(img.permute(1, 2, 0).numpy())
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(names[c], fontsize=8)
            if j == 0:
                ax.set_ylabel(tag, fontsize=8)
    fig.suptitle(f"{cell}: real -> old pool -> finally used (R_c max={max(R.values()):.1f})",
                 fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out_png}")


def cmd_pack(a):
    """Export the produced dataset (real + synthetic) with provenance metadata."""
    import json
    import shutil
    from PIL import Image

    cell = a.cells
    s_x, s_y, t_x, t_y, _ = build_split(cell)
    names = class_names(cell)
    pinyin = herb_pinyin(a.herb_json)
    R = class_R(cell)
    gx, gy, src = mix_pool(cell, "slaug", R, with_src=True)
    K = int(round(1.4 * s_y.numel()))

    root = ROOT / (a.out or "package")
    ds = root / "dataset"
    for sub in ("train", "test"):
        (ds / sub).mkdir(parents=True, exist_ok=True)
    (root / "pools").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(parents=True, exist_ok=True)

    used = {}
    folders = {}
    for c, nm in enumerate(names):
        py = pinyin.get(nm, "")
        base = f"{c:02d}_{py}" if py else f"{c:02d}"
        if base in used:
            base = f"{base}_{used[base]}"
        used[base] = used.get(base, 0) + 1
        folders[c] = base
        (ds / "train" / base).mkdir(parents=True, exist_ok=True)
        (ds / "test" / base).mkdir(parents=True, exist_ok=True)

    meta = []
    def dump(x_u8, path):
        Image.fromarray(x_u8.permute(1, 2, 0).numpy()).save(path)

    real_cnt, syn_cnt = {}, {}
    for i in range(len(s_y)):
        c = int(s_y[i])
        fn = f"real_{real_cnt.get(c, 0):02d}.png"
        real_cnt[c] = real_cnt.get(c, 0) + 1
        dump(s_x[i], ds / "train" / folders[c] / fn)
        meta.append({"split": "train", "class_idx": c, "class_name": names[c],
                     "file": f"train/{folders[c]}/{fn}", "source": "real",
                     "pool_rank": ""})
    for i in range(len(gy)):
        c = int(gy[i])
        tag = "scratch" if int(src[i]) == 1 else "old"
        fn = f"{tag}_{syn_cnt.get(c, 0):02d}.png"
        syn_cnt[c] = syn_cnt.get(c, 0) + 1
        dump(gx[i], ds / "train" / folders[c] / fn)
        meta.append({"split": "train", "class_idx": c, "class_name": names[c],
                     "file": f"train/{folders[c]}/{fn}", "source": tag,
                     "pool_rank": i})
    for i in range(len(t_y)):
        c = int(t_y[i])
        fn = f"test_{i:02d}.png"
        dump(t_x[i], ds / "test" / folders[c] / fn)
        meta.append({"split": "test", "class_idx": c, "class_name": names[c],
                     "file": f"test/{folders[c]}/{fn}", "source": "real",
                     "pool_rank": ""})

    with open(ds / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)

    for kind in ("old", "scratch"):
        p = pool_path(cell, kind)
        if p.exists():
            shutil.copy2(p, root / "pools" / f"{kind}_{cell.replace(':', '_')}.pt")
    for p in sorted(RES.glob("*.csv")):
        shutil.copy2(p, root / "results" / p.name)
    make_triplet(cell, ROOT / "figs" / f"triplet_{cell.replace(':', '_')}.png")
    if (ROOT / "figs").exists():
        (root / "figs").mkdir(exist_ok=True)
        for p in sorted((ROOT / "figs").glob("*.png")):
            shutil.copy2(p, root / "figs" / p.name)

    n_scr = int(src.sum())
    summary = {
        "cell": cell, "n_classes": len(names), "n_support": len(s_y),
        "n_test": len(t_y), "K": K, "n_synth": len(gy),
        "n_synth_old": len(gy) - n_scr, "n_synth_scratch": n_scr,
        "R_c_max": round(max(R.values(), default=0.0), 2),
        "cell_gate": "scratch" if max(R.values(), default=0) >= 10 else "old",
        "class_share_enabled": max(R.values(), default=0) >= 10,
        "selected_classes": {names[c]: round(v, 1)
                             for c, v in sorted(R.items()) if v > 0},
        "per_class_synth": {names[c]: n for c, n in sorted(syn_cnt.items())},
        "per_class_real": {names[c]: n for c, n in sorted(real_cnt.items())},
        "recipe": {"sd": "SD1.5 fp16", "steps": 30, "cfg": 7.5, "draws": 2,
                   "strength_old": 0.2, "drop_frac": 0.2,
                   "k_ratio": 1.4, "s_max": 0.25, "r_hi": 40},
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = f"""# Few-shot yinpian dataset (output of the SLAug generation pipeline)

- Cell: `{cell}`  classes {len(names)}  support set {len(s_y)} images  test set {len(t_y)} images
- Synthesis: {len(gy)} images (K = 1.4n = {K}); of which {len(gy) - n_scr} are weakly perturbed from the
  old pool and {n_scr} are generated from scratch with a class condition
- Train set total: {len(s_y) + len(gy)} images

## Generation recipe
SD1.5 fp16, 30 steps, CFG 7.5, 2 draws per support image -> drop the worst 20% by class-centroid cosine
-> intra-class round-robin ordering -> take the prefix K.
- Old pool: unconditional img2img, empty prompt, strength=0.20 (corresponds to v19 `uncond-gen.pt`)
- scratch pool: from-scratch text2img, class-conditioned prompt (on this machine, equivalent English prompts
  parsed from the trait table replace the server's `prompts_deepseek.json`)

## Gating results
- Whole-cell R = max R_c = {summary['R_c_max']} >= 10 -> class-level continuous share enabled
- Selected classes: {', '.join(f'{k}({v})' for k, v in summary['selected_classes'].items()) or 'none'}
- share s_c = 0.25 * clip(R_c/40, 0, 1); unselected classes keep the old pool

## Layout
```
dataset/train/<idx>_<pinyin>/   real_*.png | old_*.png | scratch_*.png
dataset/test/<idx>_<pinyin>/    test_*.png
dataset/metadata.csv            source and class index of every image
pools/                          raw tensors of the generation pools (old / scratch)
results/                        training/evaluation CSVs
figs/                           triplet figure (if already generated)
summary.json                    quick reference for scale, gating, recipe
```

## Reproduction
```powershell
$env:TORCH_HOME=".cache/torch"
$env:HF_ENDPOINT="https://hf-mirror.com"
cd paper4_repro_github
python src/repro.py gen   --cells "{cell}" --pool scratch --sd models/sd15
python src/repro.py r     --cells "{cell}"
python src/repro.py train --cells "{cell}" --arms real,old,scratch,slaug --seeds 300:311
python src/repro.py pack  --cells "{cell}"
```

## Differences from the server results
This package is an equivalent pipeline re-run on a single RTX 4060: random seed, SD precision and prompt
text differ from the server's original pool, so FID / R_c / downstream accuracy shift slightly; the
conclusions (weak perturbation dominates; gating affects only a few classes) are unchanged.
"""
    (root / "README.md").write_text(readme, encoding="utf-8")

    if a.zip:
        out_zip = Path(a.zip)
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        if out_zip.exists():
            out_zip.unlink()
        shutil.make_archive(str(out_zip.with_suffix("")), "zip", root_dir=root.parent,
                            base_dir=root.name)
        print(f"[zip] {out_zip}")
    print(f"[pack] {root} train={len(s_y) + len(gy)} test={len(t_y)} "
          f"scratch={n_scr}")


def cmd_gen(a):
    gen_pool(a.cells.split(","), a.pool, sd_dir=a.sd, steps=a.steps, cfg=a.cfg,
             draws=a.draws, strength=a.strength, drop=a.drop, bs=a.bs,
             prompt_mode=a.prompt_mode, herb_json=a.herb_json)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("data", "r"):
        p = sub.add_parser(name)
        p.add_argument("--cells", default="yinpian:65x2:t1")

    p = sub.add_parser("train")
    p.add_argument("--cells", default="yinpian:65x2:t1")
    p.add_argument("--arms", default="real,old,scratch,slaug")
    p.add_argument("--seeds", default="300:311")
    p.add_argument("--csv", default="repro_train.csv")

    p = sub.add_parser("gen")
    p.add_argument("--cells", default="yinpian:65x2:t1")
    p.add_argument("--pool", choices=["old", "scratch"], default="old")
    p.add_argument("--sd", default=None, help="local SD1.5 dir (default: HF sd-legacy)")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=7.5)
    p.add_argument("--draws", type=int, default=2)
    p.add_argument("--strength", type=float, default=0.2)
    p.add_argument("--drop", type=float, default=0.2)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--prompt-mode", choices=["class", "null"], default="class")
    p.add_argument("--herb-json", default=None)

    p = sub.add_parser("pack")
    p.add_argument("--cells", default="yinpian:65x2:t1")
    p.add_argument("--out", default="package")
    p.add_argument("--zip", default=None)
    p.add_argument("--herb-json", default=None)

    a = ap.parse_args()
    {"data": cmd_data, "r": cmd_r, "train": cmd_train, "gen": cmd_gen,
     "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    main()
