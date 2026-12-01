"""打包「本方法」在饮片格产生的数据集（real + 1.4× 无条件 img2img 合成）。

复用 repro.py 的 build_split / class_names / herb_pinyin / load_pool，不重新实现链路。
输出：package_ours_yinpian/{dataset,README.md,summary.json,pools}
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
    gx, gy = gx[:K], gy[:K]                      # 池已按类 round-robin 排序，取前缀 K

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

    # 保真度快照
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

    md = f"""# 饮片少样本数据集（本方法生成链路输出）

- 格：`{CELL}`；类数 **{len(names)}**；真实支持集 **{s_y.numel()}** 张；测试集 **{t_y.numel()}** 张
- 合成：剂量 **K = 1.4 × {s_y.numel()} = {K}** 张（池 {d['x'].shape[0]} 张中按类 round-robin 取前 K）
- 训练集合计：**{int(s_y.numel()) + len(gy)}** 张

## 生成配方（与论文主表 "ours gen d1.4" 一致）
SD1.5（本地 fp16）· **img2img** · **空 prompt（无条件）** · strength **0.20** · steps **30** · CFG 7.5
· 每张真实支持图 **2 draws**（{s_y.numel()}×2=258 候选）
· **冷阈值保真过滤**：按冻结 ResNet-18 类质心余弦，剔除最差 20% → 保留 {d['x'].shape[0]} 张
· **类内 round-robin** 排序 → 取前缀 K={K}
· 图像统一 224×224（Resize256 + CenterCrop224），标签=源图类标签

## 保真度快照（生成 vs 最近真图）
- 平均像素差 **{summary['fidelity']['mean_abs_diff_0_255']}/255**（中位 {summary['fidelity']['median_abs_diff']}）
- 最近真图同类率 **{summary['fidelity']['nn_same_class_rate']}**（随机约 1/65≈0.015）

## 目录
```
dataset/train/<idx>_<拼音>/   real_*.png（真实） | gen_*.png（本方法合成）
dataset/test/<idx>_<拼音>/    test_*.png
dataset/metadata.csv          split,class_idx,class_name,file,source,orig_cell
pools/old_{CELL.replace(':','_')}.pt   生成池原始张量 (x,y)
summary.json                  规模/配方/保真度
```

## 复现
```powershell
cd paper4_repro_github
python src/repro.py gen --cells "{CELL}" --pool old --sd models/sd15 --steps 30 --cfg 7.5 --draws 2 --strength 0.2 --drop 0.2
python src/pack_ours.py
```

## 说明
本包为**单卡 RTX 4060 本地重跑**（服务器不可达期间），与服务器原池同配方、同规模（均 206 张池 / 181 张入训）；
随机种子与精度差异会使逐图内容与服务器版不同，但统计特征一致。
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
