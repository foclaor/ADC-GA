"""论文4 v21 · 候选基线补跑（DiFF-II / DTGen / DiffuseMix）—— 忠实复现（禁抽心）

依据（官方代码已 clone 至服务器 /tmp）：
  · DiFF-II  (CVPR2025) HKUST-LongGroup/Diff-II
  · DTGen    (arXiv:2509.11661) cyicz123/DTGen（仓库不可公开访问 → 按论文复现）
  · DiffuseMix (CVPR2024) khawar-islam/diffuseMix

━━ 各方法忠实点 & 离原文差异（显式）━━
【DiFF-II】忠实点：DDIM 反演池(inversion_step=200, cond=1.0) → 类内随机对 **反演圆 slerp**
  → 两段条件去噪(partial_condition, 25 步, cond=7.5, 前后段文本切换, strength=0.3/0.1)。
  差异：原文用预训练概念 ft_ti_db(**LoRA+TI**)，不可得 → 以 SD1.5 + 类名模板(placeholder 位置)
  替代；suffix 由 DeepSeek 生成（原文为人工/LLM suffix 文件）。标注为"类对齐 LLM suffix"。
【DTGen】忠实点：LoRA 域特化(UNet cross-attn, r=16) + **结构化 prompt 四槽笛卡尔积**
  (TYPE/APPEARANCE/DETAIL/STYLE) + **CLIP 跨模态自适应阈值过滤** τ=μ+ασ。
  差异：槽位取值由 DeepSeek 按本生态链类别生成（原文为餐具域人工槽位）；α=0.5（论文控制系数）。
【DiffuseMix】忠实点：**instruct-pix2pix**(guidance=4) 生成 + `combine_images`(随机横/竖 20px 渐变拼接)
  + `blend_images_with_resize`(随机 fractal 图 alpha=0.20) ；prompt 用原文 9 条列表。
  差异：原文 fractal 数据集来自 Google Drive，不可得 → 本地 IFS 生成同规格 fractal(256×256)。
  注意：原文基座为 instruct-pix2pix（非纯 SD1.5），本实现沿用原文以忠实。

━━ 统一公平协议 ━━ 同 6 格 / 同 dim_lib25 / fresh 300–319 / 严格等预算 1.4×n_train /
  统一冷阈值保真度过滤（与全表所有方法一致）。

用法（cwd=/root/paper4_dim_v10）：
  python3 cand_baselines.py --mode prep        # 生成 DeepSeek suffix / 槽位（一次）
  python3 cand_baselines.py --mode gen --methods diffii,dtgen,diffusemix
  python3 cand_baselines.py --mode train --seeds 300:320 --workers 3
  python3 cand_baselines.py --mode analyze --seeds 300:320
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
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

import torch

import repr_aug_v14 as RV
import dim_lib25 as L

LD = L.L
RESULTS = RV.RESULTS
POOLDIR = RV.ROOT14 / "base_pool_v19n"
RAW = RESULTS / "cand_baselines_raw.csv"
COLS = ["cell", "arm", "dose", "n_gen", "n_train", "seed", "acc", "sec"]
CELLS6 = ["dtd:40x2", "cifar100:100x5", "flowers102:102x2", "pets:37x2",
          "yinpian:65x2:t1", "lc25000:5x5"]
METHODS = ["diffii", "dtgen", "diffusemix"]
K_RATIO = 1.4
EPOCHS = 20
STEPS = 30
GUIDANCE = 7.5
IP2P_DIR = "/data/weights/instruct-pix2pix"
FRACTAL_DIR = "/data/weights/fractals"
PROMPTS_JSON = "/root/paper4_dim_v10/cand_prompts.json"
DS_KEY = "/root/.ds_key"
DS_MODEL = "deepseek-flash"

from baseline_sota import class_names, round_robin_order, fidelity_keep    # noqa: E402

IP2P_PROMPTS = ["Autumn", "snowy", "watercolor art", "sunset", "rainbow", "aurora",
                "mosaic", "ukiyo-e", "a sketch with crayon"]


def log(*a):
    print(*a, flush=True)


def ppath(method, cell):
    return POOLDIR / method / cell.replace(":", "_") / "pool.pt"


# ================================ DeepSeek 语料（一次生成，缓存） ================================
def _ds():
    from openai import OpenAI
    return OpenAI(api_key=open(DS_KEY).read().strip(), base_url="https://api.deepseek.com")


def _ask(client, sys_msg, user, tries=3):
    for t in range(tries):
        try:
            r = client.chat.completions.create(
                model=DS_MODEL, messages=[{"role": "system", "content": sys_msg},
                                          {"role": "user", "content": user}],
                response_format={"type": "json_object"}, temperature=0.8, max_tokens=4000)
            return json.loads(r.choices[0].message.content)
        except Exception as ex:
            log(f"  [ds retry {t+1}] {str(ex)[:120]}")
            time.sleep(3 * (t + 1))
    return None


DOMAIN = {
    "dtd": ("surface texture / material patches", "a close-up photo of a {c} texture"),
    "cifar100": ("everyday objects, food and animals", "a photo of a {c}"),
    "flowers102": ("flowers", "a photo of a {c} flower"),
    "pets": ("cats and dogs", "a photo of a {c}, a pet animal"),
    "yinpian": ("traditional Chinese medicine dried herbal slices", "a close-up photo of a Chinese herbal medicine slice"),
    "lc25000": ("colon histopathology microscopy (H&E)", "a microscope image of colon tissue"),
}


def mode_prep():
    client = _ds()
    out = {}
    for cell in CELLS6:
        ds = cell.split(":")[0]
        dom, tmpl = DOMAIN[ds]
        names = class_names(ds, 128)
        tgt = names[0] if names else ds
        d = _ask(client,
                 "You write short English prompt fragments for Stable Diffusion fine-grained data "
                 "augmentation. Return STRICT JSON only.",
                 f"Domain: {dom}. Example class: '{tgt}'. "
                 "Produce JSON with keys: suffixes (12 short scene/style suffix phrases, each <=6 words, "
                 "usable after a comma, e.g. 'in soft morning light'); "
                 "type (8 short noun phrases of the object/tableware type), "
                 "appearance (8 short colour/pattern/material phrases), "
                 "detail (8 short fine-detail/condition phrases), "
                 "style (8 short lighting/background/texture-style phrases). "
                 "All entries must be plain short phrases, no numbering.")
        if not d:
            log(f"  [prep][FAIL] {cell}")
            continue
        out[cell] = {"domain": dom, "template": tmpl, "names": names,
                     "example_class": tgt,
                     "suffixes": d.get("suffixes", [])[:12],
                     "slots": {"type": d.get("type", [])[:8], "appearance": d.get("appearance", [])[:8],
                               "detail": d.get("detail", [])[:8], "style": d.get("style", [])[:8]}}
        log(f"  [{cell}] suffix={len(out[cell]['suffixes'])} slots="
            f"{ {k: len(v) for k, v in out[cell]['slots'].items()} }")
    json.dump(out, open(PROMPTS_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("[prep] saved", PROMPTS_JSON)


_PC = None


def corp(cell):
    global _PC
    if _PC is None:
        _PC = json.load(open(PROMPTS_JSON, encoding="utf-8"))
    return _PC.get(cell, {})


# ================================ fractal（IFS 本地生成，替代原文 Google Drive 数据集） ================================
def ensure_fractals(n=120, size=256):
    os.makedirs(FRACTAL_DIR, exist_ok=True)
    if len([f for f in os.listdir(FRACTAL_DIR) if f.endswith(".png")]) >= n:
        return
    from PIL import Image
    rng = np.random.default_rng(0)
    for k in range(n):
        H = W = size
        img = np.zeros((H, W), dtype=np.float32)
        for _ in range(6):                                   # 叠加多个迭代函数系
            a = rng.uniform(.4, .9, size=4)
            b = rng.uniform(-.6, .6, size=4)
            c = rng.uniform(-.6, .6, size=4)
            d = rng.uniform(.4, .9, size=4)
            e = rng.uniform(0, .4, size=4)
            f = rng.uniform(0, .4, size=4)
            p = rng.dirichlet(np.ones(4))
            xs = rng.uniform(0, 1, size=20000); ys = rng.uniform(0, 1, size=20000)
            for _ in range(12):                              # 混沌游戏
                idx = rng.choice(4, size=xs.size, p=p)
                nx = a[idx] * xs + b[idx] * ys + e[idx]
                ny = c[idx] * xs + d[idx] * ys + f[idx]
                xs, ys = np.clip(nx, 0, 1), np.clip(ny, 0, 1)
            hh = np.clip((ys * (H - 1)).astype(int), 0, H - 1)
            ww = np.clip((xs * (W - 1)).astype(int), 0, W - 1)
            img[hh, ww] += 1
        img = np.log1p(img)
        img = (img / (img.max() + 1e-6) * 255).astype(np.uint8)
        # 上色
        col = rng.integers(0, 3)
        rgb = np.stack([img, np.roll(img, 17, 1), np.roll(img, 31, 0)], -1) if col == 0 else \
            np.stack([np.roll(img, 11, 0), img, np.roll(img, 23, 1)], -1)
        Image.fromarray(rgb).save(os.path.join(FRACTAL_DIR, f"f{k:03d}.png"))
    log(f"[fractal] generated {n} -> {FRACTAL_DIR}")


# ================================ DiFF-II ================================
def _rand_slerp(z1, z2):
    theta = torch.acos(torch.clamp(torch.sum(z1 * z2) / (torch.norm(z1) * torch.norm(z2)), -1, 1))
    T = 2 * math.pi / theta
    alpha = random.uniform(0, float(T))
    return (torch.sin((1 + alpha) * theta) / torch.sin(theta) * z1
            - torch.sin(alpha * theta) / torch.sin(theta) * z2)


def _encode(text, tok, te, dev):
    ids = tok([text], padding="max_length", max_length=tok.model_max_length,
              truncation=True, return_tensors="pt").input_ids.to(dev)
    return te(ids)[0]


def gen_diffii(cell):
    import torch
    import gen_pool as GP
    from diffusers import StableDiffusionPipeline, DDIMScheduler, DDIMInverseScheduler
    c = RV.cell_of(cell)
    s_x, s_y, t_x, t_y, picked = L.build_split25(
        c["dataset"], c["n_classes"], c["n_shots"], split_seed=7,
        test_per_class=c["test_per_class"])
    n_sup = int(s_y.numel())
    co = corp(cell)
    ds = cell.split(":")[0]
    names = class_names(ds, 128)
    base_of = lambda l: co["template"].format(c=names[int(l)] if names else co["example_class"])
    suf = co["suffixes"] or ["in natural light"]
    n_gen = int(round(K_RATIO * n_sup))
    strength = 0.3 if c["n_shots"] <= 5 else 0.1          # run.sh: 5shot→0.3, 10shot→0.1
    log(f"[gen] diffii {cell} n_gen={n_gen} strength={strength}")
    pipe = StableDiffusionPipeline.from_pretrained(GP.SD_DIR, torch_dtype=torch.float16,
                                                   variant="fp16",
                                                   safety_checker=None, requires_safety_checker=False).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    inv = DDIMInverseScheduler.from_pretrained(GP.SD_DIR, subfolder="scheduler")
    pipe.scheduler = inv
    tok, te, vae, unet = pipe.tokenizer, pipe.text_encoder, pipe.vae, pipe.unet
    dev = "cuda"
    # ---- 反演池：每张真图 DDIM 反演（官方 inversion_step=200；批处理以省算力，逐样本独立）----
    from PIL import Image as _Im
    def _to512(i):
        return _Im.fromarray(s_x[i].permute(1, 2, 0).numpy()).resize((512, 512), _Im.BICUBIC)
    inv_lat = {}
    BSI = 8
    with torch.no_grad():
        pipe.scheduler.set_timesteps(200)
        for i0 in range(0, n_sup, BSI):
            idxs = list(range(i0, min(i0 + BSI, n_sup)))
            imgs = torch.stack([
                torch.from_numpy(np.array(_to512(i), dtype=np.float32)).permute(2, 0, 1) / 255.
                for i in idxs]).to(dev, torch.float16) * 2 - 1
            z = vae.encode(imgs).latent_dist.mean * 0.18215
            txt = torch.cat([_encode(base_of(s_y[i]), tok, te, dev) for i in idxs])
            for t in pipe.scheduler.timesteps:
                inp = pipe.scheduler.scale_model_input(z, t)
                eps = unet(inp, t, encoder_hidden_states=txt).sample
                z = pipe.scheduler.step(eps, t, z).prev_sample
            for j, i in enumerate(idxs):
                inv_lat[i] = z[j].detach().cpu()
            if (i0 // BSI) % 8 == 0:
                log(f"    [{cell}|diffii-inv] {min(i0+BSI,n_sup)}/{n_sup}")
    # ---- slerp + 两段条件去噪 ----
    from collections import defaultdict
    bycls = defaultdict(list)
    for i in range(n_sup):
        bycls[int(s_y[i])].append(i)
    pairs = []
    for cl, idxs in bycls.items():
        for a in idxs:
            for b in idxs:
                if a < b:
                    pairs.append((a, b))
    if not pairs:                                          # 单样本类兜底：跨图同类不可得 → 用自身重复
        pairs = [(i, i) for i in range(n_sup)]
    rng = np.random.default_rng(7)
    out = torch.empty((n_gen, 3, L.IMG_SIZE, L.IMG_SIZE), dtype=torch.uint8)
    labs = []
    pipe.scheduler = DDIMScheduler.from_pretrained(GP.SD_DIR, subfolder="scheduler")
    from torchvision.transforms import ToPILImage
    uncond = _encode("", tok, te, dev)
    BSD = 4
    t0 = time.time()
    with torch.no_grad():
        for k0 in range(0, n_gen, BSD):
            bs = min(BSD, n_gen - k0)
            zs, e1s, e2s, lbs = [], [], [], []
            for k in range(k0, k0 + bs):
                i, j = pairs[int(rng.integers(0, len(pairs)))]
                lb = int(s_y[i])
                zs.append(_rand_slerp(inv_lat[i].to(dev).float(), inv_lat[j].to(dev).float()))
                e1s.append(_encode(base_of(lb), tok, te, dev)[0])
                e2s.append(_encode(base_of(lb) + ", " + str(rng.choice(suf)), tok, te, dev)[0])
                lbs.append(lb)
            z = torch.stack(zs).to(torch.float16) * pipe.scheduler.init_noise_sigma
            e1 = torch.stack(e1s); e2 = torch.stack(e2s); un = uncond.repeat(bs, 1, 1)
            pipe.scheduler.set_timesteps(25)
            for t in pipe.scheduler.timesteps:
                emb = e1 if float(t) < 1000 * (1 - strength) else e2
                inp = pipe.scheduler.scale_model_input(torch.cat([z, z]), t)
                eps = unet(inp, t, encoder_hidden_states=torch.cat([un, emb])).sample
                u, tt = eps.chunk(2)
                eps = u + 7.5 * (tt - u)
                z = pipe.scheduler.step(eps, t, z).prev_sample
            im = vae.decode(z / 0.18215).sample
            im = (im / 2 + .5).clamp(0, 1)
            for j in range(bs):
                out[k0 + j] = GP.to_224(ToPILImage()(im[j].float().cpu()))
                labs.append(lbs[j])
            if (k0 // BSD) % 20 == 0 or k0 + bs >= n_gen:
                log(f"    [{cell}|diffii] {k0+bs}/{n_gen} {time.time()-t0:.0f}s")
    gy = torch.tensor(labs, dtype=torch.long)
    gx, gy = fidelity_keep(out, gy, s_x, s_y, np.random.default_rng(0))
    o = round_robin_order(gy.tolist()); gx, gy = gx[o], gy[o]
    f = ppath("diffii", cell); f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": gx, "y": gy, "method": "diffii", "cell": cell, "n_train": n_sup}, f)
    log(f"[save] {f} {tuple(gx.shape)}")
    del pipe
    torch.cuda.empty_cache()


# ================================ DTGen ================================
def _lora_train(pipe, s_x, s_y, prompts_per_img, steps=600, rank=16, lr=1e-4, bs=2):
    """LoRA 域特化（DTGen 第 1 步）。全程 fp32 以保证数值稳定（fp16 下 MSE 会溢出为 NaN）。"""
    from peft import LoraConfig, get_peft_model
    import torch.nn.functional as F
    unet, vae, tok, te = pipe.unet.float(), pipe.vae, pipe.tokenizer, pipe.text_encoder
    unet.requires_grad_(False)
    cfg = LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                     target_modules=["to_q", "to_k", "to_v", "to_out.0"])
    unet = get_peft_model(unet, cfg)
    unet.train()
    params = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    dev = "cuda"
    n = int(s_y.numel())
    imgs = s_x.float().div(255)
    rng = np.random.default_rng(7)
    for st in range(steps):
        idx = rng.integers(0, n, size=bs)
        x = imgs[idx].to(dev) * 2 - 1
        with torch.no_grad():
            lat = vae.encode(x).latent_dist.mean * 0.18215
            ids = tok([prompts_per_img[int(i)] for i in idx], padding="max_length",
                      max_length=tok.model_max_length, truncation=True,
                      return_tensors="pt").input_ids.to(dev)
            emb = te(ids)[0]
        noise = torch.randn_like(lat)
        t = torch.randint(0, 1000, (bs,), device=dev).long()
        ac = pipe.scheduler.alphas_cumprod.to(dev)[t].view(-1, 1, 1, 1)
        xt = ac.sqrt() * lat + (1 - ac).sqrt() * noise
        pred = unet(xt, t, encoder_hidden_states=emb).sample
        loss = F.mse_loss(pred, noise)
        opt.zero_grad(); loss.backward(); opt.step()
        if (st + 1) % 100 == 0:
            log(f"      [lora] {st+1}/{steps} loss={loss.item():.4f}")
    unet.eval()
    return unet


def gen_dtgen(cell):
    import torch
    import gen_pool as GP
    from diffusers import StableDiffusionPipeline
    from PIL import Image
    c = RV.cell_of(cell)
    s_x, s_y, t_x, t_y, picked = L.build_split25(
        c["dataset"], c["n_classes"], c["n_shots"], split_seed=7,
        test_per_class=c["test_per_class"])
    n_sup = int(s_y.numel())
    co = corp(cell)
    ds = cell.split(":")[0]
    names = class_names(ds, 128)
    ex = names[0] if names else co["example_class"]
    slots = co["slots"]
    # 结构化模板四槽笛卡尔积采样
    def struct_prompt(lb):
        obj = names[int(lb)] if names else ex
        return (f"a photo of a {np.random.choice(slots.get('type') or [obj])} "
                f"{obj}, {np.random.choice(slots.get('appearance') or ['detailed'])} appearance, "
                f"{np.random.choice(slots.get('detail') or ['clear texture'])} detail, "
                f"{np.random.choice(slots.get('style') or ['natural lighting'])}")
    prompts_per_img = [struct_prompt(int(l)) for l in s_y.tolist()]
    n_gen = int(round(K_RATIO * n_sup))
    log(f"[gen] dtgen {cell} n_gen={n_gen}（LoRA 域特化 + 结构化 prompt + CLIP 自适应过滤）")
    pipe = StableDiffusionPipeline.from_pretrained(GP.SD_DIR, torch_dtype=torch.float32,
                                                   variant="fp16",
                                                   safety_checker=None, requires_safety_checker=False).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    unet = _lora_train(pipe, s_x, s_y, prompts_per_img, steps=600)
    pipe.unet = unet.half()                                # LoRA 训练完（fp32 稳定），推理转 fp16（标准做法，提速）
    pipe.text_encoder.half(); pipe.vae.half()
    torch.cuda.empty_cache()                               # 释放 LoRA 训练残留，避免生成阶段 OOM
    out = torch.empty((n_gen, 3, L.IMG_SIZE, L.IMG_SIZE), dtype=torch.uint8)
    labs, ptext = [], []
    t0 = time.time()
    gen = torch.Generator("cuda").manual_seed(7)
    rng = np.random.default_rng(7)
    src = rng.integers(0, n_sup, size=n_gen)
    with torch.no_grad():
        BSN = 4
        for k0 in range(0, n_gen, BSN):
            bs = min(BSN, n_gen - k0)
            prs, lbs = [], []
            for k in range(k0, k0 + bs):
                lb = int(s_y[int(src[k])]); lbs.append(lb); prs.append(struct_prompt(lb))
            ims = pipe(prs, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                       generator=gen, height=512, width=512, output_type="pil").images
            for j in range(bs):
                out[k0 + j] = GP.to_224(ims[j]); labs.append(lbs[j]); ptext.append(prs[j])
            if (k0 // BSN) % 20 == 0 or k0 + bs >= n_gen:
                log(f"    [{cell}|dtgen] {k0+bs}/{n_gen} {time.time()-t0:.0f}s")
    gy = torch.tensor(labs, dtype=torch.long)
    # CLIP 跨模态自适应阈值过滤 τ = μ + ασ（按 prompt 分组，α=0.5）
    from transformers import CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained("/root/weights/clip_vitb32").to("cuda").eval()
    proc = CLIPProcessor.from_pretrained("/root/weights/clip_vitb32")
    sc = np.zeros(n_gen)
    with torch.no_grad():
        for i in range(0, n_gen, 32):
            ims = [Image.fromarray(out[j].permute(1, 2, 0).numpy()) for j in range(i, min(i + 32, n_gen))]
            inp = proc(text=ptext[i:i + 32], images=ims, return_tensors="pt", padding=True).to("cuda")
            o = clip(**inp)
            ie = o.image_embeds / o.image_embeds.norm(dim=-1, keepdim=True)
            te_ = o.text_embeds / o.text_embeds.norm(dim=-1, keepdim=True)
            sc[i:i + 32] = (ie * te_).sum(-1).cpu().numpy()
    keep = np.ones(n_gen, dtype=bool)
    for lab in np.unique(labs):
        m = np.array(labs) == lab
        s = sc[m]
        keep[m] = s >= (s.mean() + 0.5 * s.std())
    log(f"    [{cell}|dtgen] CLIP 自适应过滤保留 {int(keep.sum())}/{n_gen}")
    gx, gy = out[torch.from_numpy(keep)], gy[torch.from_numpy(keep)]
    gx, gy = fidelity_keep(gx, gy, s_x, s_y, np.random.default_rng(0))
    o = round_robin_order(gy.tolist()); gx, gy = gx[o], gy[o]
    f = ppath("dtgen", cell); f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": gx, "y": gy, "method": "dtgen", "cell": cell, "n_train": n_sup}, f)
    log(f"[save] {f} {tuple(gx.shape)}")
    del pipe, clip
    torch.cuda.empty_cache()


# ================================ DiffuseMix ================================
def _combine(original, augmented, blend_width=20):
    W, H = original.size
    if random.choice(["vertical", "horizontal"]) == "vertical":
        mask = np.linspace(0, 1, blend_width).reshape(-1, 1)
        mask = np.tile(mask, (1, W))
        mask = np.vstack([np.zeros((H // 2 - blend_width // 2, W)), mask,
                          np.ones((H // 2 - blend_width // 2 + blend_width % 2, W))])
    else:
        mask = np.linspace(0, 1, blend_width).reshape(1, -1)
        mask = np.tile(mask, (H, 1))
        mask = np.hstack([np.zeros((H, W // 2 - blend_width // 2)), mask,
                          np.ones((H, W // 2 - blend_width // 2 + blend_width % 2))])
    mask = np.tile(mask[:, :, np.newaxis], (1, 1, 3))
    a = np.array(original, dtype=np.float32) / 255.
    b = np.array(augmented, dtype=np.float32) / 255.
    out = (1 - mask) * a + mask * b
    from PIL import Image
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8))


def _blend(base_img, overlay_img, alpha=0.20):
    from PIL import Image
    ov = overlay_img.resize(base_img.size)
    a = np.array(base_img, dtype=np.float32); b = np.array(ov, dtype=np.float32)
    return Image.fromarray(np.clip((1 - alpha) * a + alpha * b, 0, 255).astype(np.uint8))


def gen_diffusemix(cell):
    import torch
    import gen_pool as GP
    from PIL import Image
    from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler
    ensure_fractals()
    fract = [Image.open(os.path.join(FRACTAL_DIR, f)).convert("RGB").resize((256, 256))
             for f in sorted(os.listdir(FRACTAL_DIR)) if f.endswith(".png")]
    c = RV.cell_of(cell)
    s_x, s_y, t_x, t_y, picked = L.build_split25(
        c["dataset"], c["n_classes"], c["n_shots"], split_seed=7,
        test_per_class=c["test_per_class"])
    n_sup = int(s_y.numel())
    n_gen = int(round(K_RATIO * n_sup))
    log(f"[gen] diffusemix {cell} n_gen={n_gen}（instruct-pix2pix + 拼接 + fractal 混合）")
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        IP2P_DIR, torch_dtype=torch.float16, safety_checker=None).to("cuda")
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    rng = np.random.default_rng(7)
    out = torch.empty((n_gen, 3, L.IMG_SIZE, L.IMG_SIZE), dtype=torch.uint8)
    labs = []
    t0 = time.time()
    for k0 in range(0, n_gen, 4):
        bs = min(4, n_gen - k0)
        idxs = [int(rng.integers(0, n_sup)) for _ in range(bs)]
        lbs = [int(s_y[i]) for i in idxs]
        origs = [Image.fromarray(s_x[i].permute(1, 2, 0).numpy()).resize((256, 256)) for i in idxs]
        prs = [str(rng.choice(IP2P_PROMPTS)) for _ in range(bs)]
        with torch.no_grad():
            gens = pipe(prs, image=origs, num_inference_steps=STEPS,
                        guidance_scale=4, num_images_per_prompt=1).images   # 原文 guidance=4
        for j in range(bs):
            comb = _combine(origs[j], gens[j].resize((256, 256)))
            bl = _blend(comb, random.choice(fract), alpha=0.20)
            out[k0 + j] = GP.to_224(bl); labs.append(lbs[j])
        if (k0 // 4) % 20 == 0 or k0 + bs >= n_gen:
            log(f"    [{cell}|diffusemix] {k0+bs}/{n_gen} {time.time()-t0:.0f}s")
    gy = torch.tensor(labs, dtype=torch.long)
    gx, gy = fidelity_keep(out, gy, s_x, s_y, np.random.default_rng(0))
    o = round_robin_order(gy.tolist()); gx, gy = gx[o], gy[o]
    f = ppath("diffusemix", cell); f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": gx, "y": gy, "method": "diffusemix", "cell": cell, "n_train": n_sup}, f)
    log(f"[save] {f} {tuple(gx.shape)}")
    del pipe
    torch.cuda.empty_cache()


GEN = {"diffii": gen_diffii, "dtgen": gen_dtgen, "diffusemix": gen_diffusemix}


def mode_gen(methods, cells):
    for m in methods:
        for cell in cells:
            if ppath(m, cell).exists():
                continue
            try:
                GEN[m](cell)
            except Exception as ex:
                log(f"[gen][ERR] {m}/{cell}: {ex}\n{traceback.format_exc()[-600:]}")
    log("[gen] done")


# ================================ 训练（等预算） ================================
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
        d = torch.load(ppath(arm, cell), weights_only=False)
        gx, gy = d["x"], d["y"]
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


# ================================ 分析 ================================
def mode_analyze(seeds_rng):
    from scipy import stats
    sa, sb = (int(x) for x in seeds_rng.split(":"))
    SEEDS = set(range(sa, sb))
    new, ours, old = {}, {}, {}
    for r in csv.DictReader(open(RAW, encoding="utf-8")):
        if r["cell"] in CELLS6 and int(r["seed"]) in SEEDS:
            new.setdefault((r["cell"], r["arm"]), {})[int(r["seed"])] = float(r["acc"])
    for fn, tgt in ((RESULTS / "fair_final_raw.csv", ours),
                    (RESULTS / "baseline_sota_raw.csv", old)):
        if not fn.exists():
            continue
        for r in csv.DictReader(open(fn, encoding="utf-8")):
            k = r.get("arm") or r.get("method")
            if r["cell"] in CELLS6 and int(r["seed"]) in SEEDS:
                tgt.setdefault((r["cell"], k), {})[int(r["seed"])] = float(r["acc"])
    out = []

    def w(s=""):
        out.append(str(s)); print(s, flush=True)

    def mo(getter):
        return [float(np.mean(list(getter(c).values()))) if getter(c) else float("nan")
                for c in CELLS6]

    ROWS = [("**本方 gen d1.4**", lambda c: ours.get((c, "ours"), {})),
            ("DiFF-II (CVPR25)", lambda c: new.get((c, "diffii"), {})),
            ("DTGen (2025)", lambda c: new.get((c, "dtgen"), {})),
            ("DiffuseMix (CVPR24)", lambda c: new.get((c, "diffusemix"), {}))]
    w(f"# v21 候选基线补跑 · fresh {seeds_rng} · 严格等预算 1.4n\n")
    w("| 方法 | " + " | ".join(c.split(":")[0] for c in CELLS6) + " | 6格平均 |")
    w("|---" * (len(CELLS6) + 2) + "|")
    for nm, g in ROWS:
        ms = mo(g)
        if not np.isfinite(ms).any():
            continue
        w(f"| {nm} | " + " | ".join("-" if not np.isfinite(x) else f"{x:.4f}" for x in ms) +
          f" | **{np.nanmean(ms):.4f}** |")

    def cmp(a_get, b_get):
        x, y, per = [], [], []
        for c in CELLS6:
            a, b = a_get(c), b_get(c)
            sd = sorted(set(a) & set(b))
            if not sd:
                continue
            av = np.array([a[s] for s in sd]); bv = np.array([b[s] for s in sd])
            per.append((c, float((av - bv).mean()))); x += av.tolist(); y += bv.tolist()
        if len(x) < 3:
            return None
        xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        t, p = stats.ttest_rel(xa, ya)
        return float((xa - ya).mean()), float(p), len(x), sum(1 for _, d in per if d > 0), per

    w("\n## V1 判据：本方 vs 各候选（paired n=120）\n")
    w("| 候选 | Δ(本方−候选) | p | n | 逐格胜 | 判定 |")
    w("|---|---|---|---|---|---|")
    verdicts = {}
    for nm, g in ROWS[1:]:
        r = cmp(lambda c: ours.get((c, "ours"), {}), g)
        if not r:
            continue
        d, p, n, win, per = r
        tag = "本方显著胜" if (d > 0 and p < 0.05) else ("被显著反超" if (d < 0 and p < 0.05) else "未显著")
        verdicts[nm] = (d, p, win, tag)
        w(f"| {nm} | {d:+.4f} | {p:.3g} | {n} | {win}/6 | {tag} |")
    w("\n## V4：是否被候选显著反超 → 上界记录\n")
    rev = [k for k, v in verdicts.items() if v[3] == "被显著反超"]
    w(f"- {'、'.join(rev) if rev else '无候选显著反超本方'}")

    # ── 逐格表 + 逐格配对 CSV（pairing / Δ / p / 逐格胜数）──
    cell_rows, pair_rows = [], []
    for nm, g in ROWS[1:]:
        for c in CELLS6:
            a, b = ours.get((c, "ours"), {}), g(c)
            sd = sorted(set(a) & set(b))
            if not sd:
                continue
            av = np.array([a[s] for s in sd]); bv = np.array([b[s] for s in sd])
            d = float((av - bv).mean())
            p = float(stats.ttest_rel(av, bv)[1]) if len(sd) >= 2 else float("nan")
            cell_rows.append({"method": nm, "cell": c, "n": len(sd),
                              "ours_mean": round(float(av.mean()), 4),
                              "cand_mean": round(float(bv.mean()), 4),
                              "delta": round(d, 4), "p": p,
                              "wins": int((av > bv).sum()), "n_seed": len(sd)})
            for s in sd:
                pair_rows.append({"method": nm, "cell": c, "seed": s,
                                  "ours_acc": a[s], "cand_acc": b[s],
                                  "delta": round(a[s] - b[s], 6)})
    with open(RESULTS / "cand_baselines_cells.csv", "w", newline="", encoding="utf-8") as f:
        cw = csv.DictWriter(f, fieldnames=["method", "cell", "n", "ours_mean", "cand_mean",
                                           "delta", "p", "wins", "n_seed"])
        cw.writeheader(); cw.writerows(cell_rows)
    with open(RESULTS / "cand_baselines_pairing.csv", "w", newline="", encoding="utf-8") as f:
        cw = csv.DictWriter(f, fieldnames=["method", "cell", "seed", "ours_acc", "cand_acc", "delta"])
        cw.writeheader(); cw.writerows(pair_rows)

    w("\n## 逐格明细（ours − 候选）\n")
    w("| 候选 | 格 | 本方 | 候选 | Δ | p | 逐格胜/20 |")
    w("|---|---|---|---|---|---|---|")
    for r in cell_rows:
        w(f"| {r['method']} | {r['cell']} | {r['ours_mean']:.4f} | {r['cand_mean']:.4f} | "
          f"{r['delta']:+.4f} | {r['p']:.3g} | {r['wins']}/{r['n_seed']} |")
    (RESULTS / "cand_baselines_report.md").write_text("\n".join(out), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["prep", "gen", "train", "analyze"])
    ap.add_argument("--cells", default=",".join(CELLS6))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seeds", default="300:320")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c]
    methods = [m for m in a.methods.split(",") if m]
    if a.mode == "prep":
        mode_prep()
    elif a.mode == "gen":
        mode_gen(methods, cells)
    elif a.mode == "train":
        mode_train(cells, parse_seeds(a.seeds), methods, a.workers)
    else:
        mode_analyze(a.seeds)


if __name__ == "__main__":
    main()
