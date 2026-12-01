# Paper-4 · Few-shot Diffusion Augmentation (ADC-GA)

Research code for **low-dose diffusion augmentation with absolute dose calibration**.
Given a real few-shot support set, we synthesize augmented images with **SD1.5 unconditional
img2img (empty prompt, strength=0.20, steps=30)**, filter them with a **class-centroid cosine
"cold threshold"**, interleave by class (round-robin), and train on a budget of
**K = 1.4 × n_train**.

The repository also contains the diagnostic analyses (threshold effect, dose–accuracy curve,
pool-capacity saturation, causal counterfactuals) and faithful reproductions of recent
baselines compared under the same resource budget.

> This repository contains **code only**. Datasets, model weights, generation pools and all
> result artifacts are excluded (see `.gitignore`).

---

## Layout

```
src/
  # -- runnable locally (single GPU) --
  repro.py            CLI for split / generation / training (data | gen | r | train | pack)
  pack_ours.py        export the produced dataset (real + K=1.4n synthetic) into per-class PNGs

  # -- generation recipe & main pipeline (server-side scripts) --
  repr_aug_v14.py     unconditional / conditional generation pools, cold-threshold filter + round-robin
  sota_v19.py         main-table recipe (gen d1.4): generation + evaluation entry point
  fair_final.py       fair comparison (multiple methods under one protocol)
  ablate_recipe.py    recipe ablations (empty prompt / strength / steps / cold threshold / interleaving)

  # -- external baselines --
  baseline_sota.py    RG / DA-Fusion / Diff-Mix / DiffuseMix / DisCL baselines
  cand_baselines.py   v21 candidate baselines (DiFF-II / DTGen / DiffuseMix), faithful reimplementation
  higfa.py            HiGFA faithful reimplementation (text CFG + Canny ControlNet + late classifier guidance)

  # -- law analysis & figures --
  law_analysis.py     archive + re-analysis of historical runs (E-D1/D2/D4/D5, E-C2, ...)
  law_figures.py      diagnostic figures (threshold / dose / cap / budget / causal) + main table
  tcm_profile.py      profile of the herbal-slice generation pool (size / class dist / fidelity / diversity)
```

## Environment

```bash
pip install -r requirements.txt
```
- A single GPU is enough (all local runs were done on an RTX 4060 8GB).
- SD1.5 weights: `models/sd15` (diffusers format, fp16 variant).
- Herbal-slice data: `data/yinpian/<class_name>/*.jpg`.

## Usage

**A. Runnable locally**
```bash
python src/repro.py data --cells "yinpian:65x2:t1"
python src/repro.py gen  --cells "yinpian:65x2:t1" --pool old --sd models/sd15 \
       --steps 30 --cfg 7.5 --draws 2 --strength 0.2 --drop 0.2
python src/pack_ours.py
```

**B. Server-side scripts** (`repr_aug_v14 / sota_v19 / fair_final / ablate_recipe /
baseline_sota / cand_baselines / higfa / law_*`) depend on two modules that are **not** shipped
here because they are tied to the private dataset:
`dim_lib25.py` (ResNet-18 training/eval protocol) and `gen_pool.py` (SD pipeline wrapper).
Provide them and add their directory to `sys.path`.

## Notes

- `repro.py` and `pack_ours.py` are self-contained and run out of the box; the other scripts keep
  their original research-environment paths.
- Set the `HERB_JSON` environment variable to point to a herb-attribute JSON (a generic prompt is
  used otherwise). The optional keyword sidecar `data/herb_keywords.json` (override with
  `HERB_KEYWORDS`) maps herb trait terms to English phrases; without it the attribute-based
  prompts fall back to the generic default.
- Datasets and weights are large and subject to third-party licenses, so they are git-ignored.
