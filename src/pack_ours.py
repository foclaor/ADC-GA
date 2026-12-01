"""Package the dataset produced by the "ours" method on the yinpian cell (real + 1.4x unconditional img2img).

Reuses build_split / class_names / herb_pinyin / load_pool from repro.py; the pipeline is not re-implemented.
Output: package_ours_yinpian/{dataset,README.md,summary.json,pools}
"""
from __future__ import annotations
import csv, json, shutil, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repro as R

CELL = "yinpian:65x2:t1"
K_RATIO = 1.4
OUT = R.ROOT / "package_ours_yinpian"
ZIP = OUT.parent / "yinpian_ours_dataset.zip"


def main():
    s_x, s_y, t_x, t_y, _ = R.build_split(CELL)
    names = R.class_names(CELL)
    pinyin = R.herb_pinyin(None)
    d = torch.load(R.pool_path(CELL, "old"), weights_only=False)
    gx, gy = d["x"], d["y"]
    K = int(round(K_RATIO * int(s_y.numel())))
    gx, gy = gx[:K], gy[:K]                      # pool is class round-robin sorted; take prefix K

    if OUT.exists():
        shutil.rmtree(OUT)
    ds = OUT / "dataset"
    (ds / "train").mkdir(parents=True)
    (ds / "test").mkdir(parents=True)
    (OUT / "pools").mkdir(parents=True)

    used, folder = {}, {}
    for c, nm in enumerate(names):
        py = pinyin.get(nm, "")
        base = f"{c:02d}_{py}" if py else f"{c:02d}"
        if base in used:
            used[base] += 1; base = f"{base}_{used[base]}"
        else:
            used[base] = 0
        folder[c] = base
        (ds / "train" / base).mkdir(parents=True, exist_ok=True)
        (ds / "test" / base).mkdir(parents=True, exist_ok=True)

    def dump(x, p):
        Image.fromarray(x.permute(1, 2, 0).numpy()).save(p)

    meta = []
    cc = {}
    for i in range(len(s_y)):
        c = int(s_y[i]); f = f"real_{cc.get(('r', c), 0):02d}.png"
        cc[('r', c)] = cc.get(('r', c), 0) + 1
        dump(s_x[i], ds / "train" / folder[c] / f)
        meta.append(dict(split="train", class_idx=c, class_name=names[c],
                         file=f"train/{folder[c]}/{f}", source="real", orig_cell=CELL))
    for i in range(len(gy)):
        c = int(gy[i]); f = f"gen_{cc.get(('g', c), 0):02d}.png"
        cc[('g', c)] = cc.get(('g', c), 0) + 1
        dump(gx[i], ds / "train" / folder[c] / f)
        meta.append(dict(split="train", class_idx=c, class_name=names[c],
                         file=f"train/{folder[c]}/{f}", source="gen_img2img_s020", orig_cell=CELL))
    for i in range(len(t_y)):
        c = int(t_y[i]); f = f"test_{i:02d}.png"
        dump(t_x[i], ds / "test" / folder[c] / f)
        meta.append(dict(split="test", class_idx=c, class_name=names[c],
                         file=f"test/{folder[c]}/{f}", source="real", orig_cell=CELL))

    with open(ds / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0])); w.writeheader(); w.writerows(meta)

    shutil.copy2(R.pool_path(CELL, "old"), OUT / "pools" / f"old_{CELL.replace(':','_')}.pt")

    # fidelity snapshot
    gf = (gx.float() / 255.).reshape(len(gx), -1)
    rf = (s_x.float() / 255.).reshape(len(s_x), -1)
    mad, nn = [], []
    for i in range(0, len(gx), 4):
        dist = torch.cdist(gf[i:i+4], rf); j = dist.argmin(1); nn += j.tolist()
        diff = (gx[i:i+4].float() - s_x[j].float()).reshape(-1, 3*224*224).abs()
        mad += diff.mean(1).tolist()
    mad = np.array(mad); nn = np.array(nn)
    same = float((s_y[nn].numpy() == gy.numpy()).mean())
    cnt = np.bincount(gy.numpy(), minlength=len(names))
    summary = {
        "cell": CELL, "n_classes": len(names), "n_support_real": int(s_y.numel()),
        "n_test": int(t_y.numel()), "K_ratio": K_RATIO, "K": K,
        "n_pool": int(d["x"].shape[0]), "n_synth_used": int(len(gy)),
        "per_class_used": {names[c]: int(n) for c, n in enumerate(cnt)},
        "fidelity": {"mean_abs_diff_0_255": round(float(mad.mean()), 1),
                     "median_abs_diff": round(float(np.median(mad)), 1),
                     "nn_same_class_rate": round(same, 3)},
        "recipe": {"base": "SD1.5 fp16 (local)", "pipeline": "img2img", "prompt": "empty",
                   "strength": 0.2, "steps": 30, "cfg": 7.5, "draws_per_source": 2,
                   "filter": "class-centroid cosine, drop lowest 20%",
                   "order": "class round-robin", "img": "224x224 (Resize256+CenterCrop224)"},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# Few-shot yinpian dataset (output of the ours generation pipeline)

- Cell: `{CELL}`; classes **{len(names)}**; real support set **{s_y.numel()}** images;
  test set **{t_y.numel()}** images
- Synthesis: dose **K = 1.4 x {s_y.numel()} = {K}** images (first K by class round-robin from a
  {d['x'].shape[0]}-image pool)
- Train set total: **{int(s_y.numel()) + len(gy)}** images

## Generation recipe (identical to "ours gen d1.4" in the main table)
SD1.5 (local fp16) · **img2img** · **empty prompt (unconditional)** · strength **0.20** · steps **30** · CFG 7.5
· **2 draws** per real support image ({s_y.numel()}x2=258 candidates)
· **Cold-threshold fidelity filter**: class-centroid cosine under a frozen ResNet-18, drop the worst 20%
  → keep {d['x'].shape[0]}
· **Intra-class round-robin** ordering → take the prefix K={K}
· Images normalized to 224x224 (Resize256 + CenterCrop224); label = label of the source image

## Fidelity snapshot (generated vs nearest real image)
- Mean pixel difference **{summary['fidelity']['mean_abs_diff_0_255']}/255**
  (median {summary['fidelity']['median_abs_diff']})
- Nearest-real same-class rate **{summary['fidelity']['nn_same_class_rate']}** (random ~1/65~0.015)

## Layout
```
dataset/train/<idx>_<pinyin>/   real_*.png (real) | gen_*.png (ours synthesis)
dataset/test/<idx>_<pinyin>/    test_*.png
dataset/metadata.csv          split,class_idx,class_name,file,source,orig_cell
pools/old_{CELL.replace(':','_')}.pt   raw tensor of the generation pool (x,y)
summary.json                  scale/recipe/fidelity
```

## Reproduction
```powershell
cd paper4_repro_github
python src/repro.py gen --cells "{CELL}" --pool old --sd models/sd15 --steps 30 --cfg 7.5 --draws 2 --strength 0.2 --drop 0.2
python src/pack_ours.py
```

## Notes
This package was **re-run locally on a single RTX 4060** (while the server was unreachable); it uses the same
recipe and scale as the server original pool (both a 206-image pool / 181 images used for training).
Differences in random seed and precision change per-image content versus the server version, but the
statistical characteristics agree.
"""
    (OUT / "README.md").write_text(md, encoding="utf-8")

    if ZIP.exists():
        ZIP.unlink()
    shutil.make_archive(str(ZIP.with_suffix("")), "zip", root_dir=OUT.parent, base_dir=OUT.name)
    print(f"[pack] {OUT}")
    print(f"  train={int(s_y.numel())+len(gy)} (real={int(s_y.numel())}, gen={len(gy)})  test={int(t_y.numel())}")
    print(f"  fidelity: mad={summary['fidelity']['mean_abs_diff_0_255']}/255  nn_same={same:.3f}")
    print(f"[zip] {ZIP}  {ZIP.stat().st_size/1024/1024:.1f} MB")


if __name__ == "__main__":
    main()
