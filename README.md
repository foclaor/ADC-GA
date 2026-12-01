# Paper-4 · 饮片少样本扩散增广（代码）

低剂量扩散增广 + 绝对剂量标定的研究代码。核心做法：在真实 few-shot 支持集上用 **SD1.5 无条件
img2img（空 prompt, strength=0.20, steps=30）** 合成增广图，经**类质心余弦冷阈值过滤**与**类内
round-robin** 后按 **K = 1.4 × n_train** 的剂量入训；配套诊断（阈值效应 / 剂量-精度 / 池容量封顶 /
因果反事实）与近两年基线的同资源对比。

> 本仓库**只含代码**，不含数据、模型权重、生成池与任何结果文件（见 `.gitignore`）。

---

## 目录

```
src/
  # —— 可直接运行（本地单卡）——
  repro.py            数据划分 / 生成 / 训练 的 CLI（data | gen | r | train | pack）
  pack_ours.py        把「本方法」生成结果打包为按类目录的数据集（real + K=1.4n 合成）

  # —— 生成配方与主流程（服务器端脚本）——
  repr_aug_v14.py     无条件/条件生成池（uncond-gen / cond-gen），冷阈值过滤 + round-robin
  sota_v19.py         主表配方（gen d1.4）的生成与评测入口
  fair_final.py       公平对照（同协议下多方法并跑）
  ablate_recipe.py    配方组件消融（空 prompt / strength / steps / 冷阈值 / 类交错）

  # —— 外部基线 ——
  baseline_sota.py    RG / DA-Fusion / Diff-Mix / DiffuseMix / DisCL 等基线
  cand_baselines.py   v21 候选基线（DiFF-II / DTGen / DiffuseMix）忠实复现
  higfa.py            HiGFA 忠实复现（文本 CFG + Canny ControlNet + 末段分类器引导）

  # —— 规律分析与作图 ——
  law_analysis.py     历史数据归档 + 规律再分析（E-D1/D2/D4/D5、E-C2 等）
  law_figures.py      规律图（阈值/剂量/封顶/预算/因果）与主对比表
  tcm_profile.py      饮片生成池画像（规模/类别分布/保真度/多样性）
```

## 环境

```powershell
pip install -r requirements.txt
```
- 单卡即可（仓库内复现均在 RTX 4060 8GB 上跑通）
- SD1.5 权重：`models/sd15`（diffusers 格式, fp16 变体）
- 饮片数据：`data/yinpian/<类名>/*.jpg`

## 运行

**A. 可直接运行（本地）**
```powershell
python src/repro.py data --cells "yinpian:65x2:t1"
python src/repro.py gen  --cells "yinpian:65x2:t1" --pool old --sd models/sd15 `
       --steps 30 --cfg 7.5 --draws 2 --strength 0.2 --drop 0.2
python src/pack_ours.py
```

**B. 服务器端脚本**（`repr_aug_v14 / sota_v19 / fair_final / ablate_recipe / baseline_sota /
cand_baselines / higfa / law_*`）依赖两个未随仓库分发的模块：
`dim_lib25.py`（ImageNet 预训练 ResNet-18 的训练/评测协议）与 `gen_pool.py`（SD 管线封装）。
它们与私有饮片数据绑定，需自行提供，并将所在目录加入 `sys.path`。

## 说明

- `repro.py` / `pack_ours.py` 为自包含实现，可直接跑；其余脚本保留原研究环境写法。
- `HERB_JSON` 环境变量可指定饮片性状 JSON（缺省用通用 prompt）。
- 数据与权重体积大、含第三方版权，均被 `.gitignore` 排除。
