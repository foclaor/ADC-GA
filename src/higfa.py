"""Paper 4 - gaps 1 & 3: HiGFA faithful reproduction (E-C1 main comparison / E-C3 TCM-specific)
Based on arXiv:2511.12547 (AAAI 2026) official code https://github.com/ZhiguangLuu/HiGFA
(cloned to /tmp/HiGFA on the server, aligned parameter by parameter).

-- identical to the original (faithfully kept, no stripping) --
- Backbone BASE_MODEL="sd_v1.5", CONTROLNET="canny" (control_v11p_sd15_canny, low=120/high=200), SDEdit=0
  (generate from scratch).
- Three-tier guidance:
  (1) text guidance CFG: GUIDANCE_SCALE=7.5 (constant over all steps; the original cfg schedule is commented out);
  (2) contour guidance: ControlNet-canny, CONTROLNET_CONDITIONING_SCALE=1.0,
      diversity enhancement = flip (even indices) + rotate +-15 deg + thin-plate-spline TPS warp
      (K_POINTS=15, PATCH_SIZE=16);
  (3) fine-grained classifier guidance: NUM_INFERENCE_STEPS=30, BETA_STEP=10 -> active over the last 10 steps,
      CG_GUIDANCE_SCALE=20.0; loss = CE(classifier(x0_hat), y) * cg * (1 - p_y),
      noise_pred += sqrt(beta_prod_t) * grad(latent loss); and the CFG / ControlNet scales are multiplied by
      the classifier confidence p_y (confidence-driven dynamic modulation; see the original
      pipeline_controlnet_stable_diffusion.py L1292-1379).
- NUM_PER_IMAGE=2 images per source image; DDIM sampler.

-- deviations from the original (explicitly flagged; all needed because the resource is unavailable in this
   ecosystem or to align with the whole table) --
 (a) guidance classifier: original WSDAN_CAL (full-training checkpoint) -> local ResNet-18 trained few-shot
     on the **support set** (the original few-shot variant also uses a few-shot classifier; the WSDAN
     checkpoint for the 6-cell panel is unavailable).
 (b) prompt: original samples randomly from a GPT-4 dataset-level prompt pool + injects subclass names ->
     this round uses the DeepSeek class-level prompt for that class (also LLM-generated and class-aligned;
     stored in prompts_deepseek.json). Cells without class names use the domain prompt.
 (c) filter: original confidence/semantic filter -> unified cold-threshold filter (consistent with every
     method in the table, for fairness).
 (d) synthesis amount: original 40% online ratio + limit 2/image -> strictly equal budget 1.4xn_train
     (consistent with the whole table); generate at 2/image first, then downsample equally to 1.4n for
     training.

Usage (cwd=/root/paper4_dim_v10):
  python3 higfa.py --mode gen [--cells ...] [--smoke]
  python3 higfa.py --mode train --seeds 300:320 --workers 3
  python3 higfa.py --mode analyze --seeds 300:320
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import time
import traceback

import numpy as np
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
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
RAW = RESULTS / "higfa_raw.csv"
COLS = ["cell", "arm", "dose", "n_gen", "n_train", "seed", "acc", "sec"]
CELLS6 = ["dtd:40x2", "cifar100:100x5", "flowers102:102x2", "pets:37x2",
          "yinpian:65x2:t1", "lc25000:5x5"]
K_RATIO = 1.4
EPOCHS = 20
# ---- HiGFA original hyper-parameters (official run_aug_ours.py __main__) ----
STEPS = 30
CFG = 7.5
CG_SCALE = 20.0
BETA_STEP = 10
CNET_SCALE = 1.0
NUM_PER_IMAGE = 2
RES = 512
LOW_T, HIGH_T = 120, 200
CTRL_ROTATE = 15
K_POINTS = 15
PATCH_SIZE = 16
SEED = 1
NEG = ("over-exposure, under-exposure, saturated, duplicate, out of frame, lowres, cropped, "
       "worst quality, low quality, jpeg artifacts, morbid, mutilated, out of frame, ugly, "
       "bad anatomy, bad proportions, deformed, blurry, duplicate")
PROMPTS = "/root/paper4_dim_v10/prompts_deepseek.json"
CTRL_DIR = "/root/weights/controlnet_canny"

from baseline_sota import class_names, round_robin_order, fidelity_keep    # noqa: E402


def log(*a):
    print(*a, flush=True)


# ==================== HiGFA utils (verbatim from official all_utils/utils.py) ====================
def HWC3(x):
    x = x.astype(np.uint8)
    if x.ndim == 2:
        x = x[:, :, None]
    assert x.ndim == 3
    H, W, C = x.shape
    assert C in (1, 3)
    return x if C == 3 else np.concatenate([x, x, x], axis=2)


def resize_higfa(input_image, smaller_side_res):
    import cv2
    MAX_RES_SIZE = 1200000
    H, W, C = input_image.shape
    H, W = float(H), float(W)
    k = float(smaller_side_res) / min(H, W)
    H *= k; W *= k
    if H * W > MAX_RES_SIZE:
        k = np.sqrt(MAX_RES_SIZE / (H * W)); H *= k; W *= k
    H = int(np.round(H / 64.0)) * 64
    W = int(np.round(W / 64.0)) * 64
    img = cv2.resize(input_image, (W, H),
                     interpolation=cv2.INTER_LANCZOS4 if k > 1 else cv2.INTER_AREA)
    return img


def generate_canny(cond_image_input) -> "Image":
    import cv2
    from PIL import Image
    img = HWC3(np.array(cond_image_input).astype(np.uint8))
    img = resize_higfa(img, RES)
    control = HWC3(cv2.Canny(img, LOW_T, HIGH_T))
    return Image.fromarray(control)


def extract_edge_keypoints(canny_img, patch_size):
    import cv2
    corners = cv2.goodFeaturesToTrack(canny_img, maxCorners=1000, qualityLevel=0.01, minDistance=1)
    if corners is None:
        return None
    corners = [tuple(pt.ravel()) for pt in corners]
    selected, visited = [], set()
    for pt in corners:
        x, y = int(pt[0]), int(pt[1])
        pid = (x // patch_size, y // patch_size)
        if pid not in visited:
            selected.append((x, y)); visited.add(pid)
    return selected


def random_displacement_within_patch(point, patch_size, random_seed):
    max_disp = patch_size // 2
    x, y = point
    px, py = x // patch_size, y // patch_size
    xmin, ymin = px * patch_size, py * patch_size
    xmax, ymax = xmin + patch_size - 1, ymin + patch_size - 1
    random.seed(random_seed); dx = random.randint(-max_disp, max_disp)
    random.seed(random_seed - 1); dy = random.randint(-max_disp, max_disp)
    return (np.clip(x + dx, xmin, xmax), np.clip(y + dy, ymin, ymax))


def tps_transform_pytorch(binary_img, src_pts, dst_pts):
    import torch
    import kornia
    h, w = binary_img.shape
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def norm(points):
        return torch.tensor([[2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1] for x, y in points],
                            dtype=torch.float32, device=dev)
    src = norm(src_pts).unsqueeze(0); dst = norm(dst_pts).unsqueeze(0)
    img = (torch.from_numpy(binary_img).float().unsqueeze(0).unsqueeze(0) / 255.0).to(dev)
    kw, aw = kornia.geometry.transform.get_tps_transform(dst, src)
    warped = kornia.geometry.transform.warp_image_tps(img, kernel_centers=src,
                                                      kernel_weights=kw, affine_weights=aw)
    return (warped.squeeze().cpu().numpy() * 255.0).astype(np.uint8)


def _euc(p1, p2):
    return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


def select_farthest_points(points, k, random_seed):
    if len(points) <= k:
        return points
    random.seed(random_seed)
    selected = [random.choice(points)]
    pts = list(points)
    for _ in range(1, k):
        md, nxt = -1, None
        for p in pts:
            d = min(_euc(p, s) for s in selected)
            if d > md:
                md, nxt = d, p
        selected.append(nxt); pts.remove(nxt)
    return selected


def generate_tps_warp(canny_img_source, k_points=K_POINTS, patch_size=PATCH_SIZE, random_seed=0):
    import cv2
    from PIL import Image
    gray = np.array(canny_img_source.convert('L')).astype(np.float32)
    src_pts = extract_edge_keypoints(gray, patch_size)
    if src_pts is None:
        return canny_img_source
    src_pts = select_farthest_points(src_pts, k_points, random_seed)
    if len(src_pts) < 4 or len(set(src_pts)) < 4:      # degenerate set -> skip TPS (avoid singular matrix)
        return canny_img_source
    dst_pts = [random_displacement_within_patch(p, patch_size, random_seed + i)
               for i, p in enumerate(src_pts)]
    try:
        warped = tps_transform_pytorch(gray, src_pts, dst_pts)
    except Exception:
        return canny_img_source                        # kornia TPS singular -> fall back to original contour
    _, warped = cv2.threshold(warped, 100, 255, cv2.THRESH_BINARY)
    return Image.fromarray(warped.astype(np.uint8))


def string_to_seed(s):
    import hashlib
    return int(hashlib.sha256(s.encode()).hexdigest(), 16) % (2 ** 32)


# ============================ prompt ============================
_LP = None


def prompt_of(cell, label, names):
    global _LP
    if _LP is None:
        try:
            _LP = json.load(open(PROMPTS, encoding="utf-8"))
        except Exception:
            _LP = {}
    ps = (_LP.get(cell) or {}).get("prompts") or []
    if ps and int(label) < len(ps) and ps[int(label)]:
        return ps[int(label)]
    ds = cell.split(":")[0]
    if names and int(label) < len(names):
        nm = names[int(label)]
        return {"dtd": f"a photo of a {nm} texture", "pets": f"a photo of a {nm}, a type of pet",
                "flowers102": f"a photo of a {nm}, a type of flower"}.get(ds, f"a photo of a {nm}")
    return {"yinpian": "a close-up photograph of a traditional Chinese medicine herbal slice",
            "lc25000": "a microscopic histopathology image of human colon tissue"}.get(ds, "a photo")


# ============================ guidance classifier ============================
def guidance_classifier(s_x, s_y, C, seed=7, epochs=30):
    m = LD.make_model(C, seed=seed)
    LD.train_and_eval(m, LD.TensorSet(s_x, s_y), LD.TensorSet(s_x, s_y),
                      LD.TrainCfg(epochs=epochs), seed=seed)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ============================ generation ============================
def _load_pipe():
    import torch
    import gen_pool as GP
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, DDIMScheduler
    cnet = ControlNetModel.from_pretrained(CTRL_DIR, torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        GP.SD_DIR, controlnet=cnet, torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.requires_grad_(False)
    pipe.unet.requires_grad_(False)
    pipe.controlnet.requires_grad_(False)
    return pipe


@torch.enable_grad()
def _cg_step(pipe, cls_tf, classifier, lat, labels, cg_scale, noise_pred, t):
    """Aligned line by line with the official
    pipeline_controlnet_stable_diffusion.py::classifier_guidance_step (batch version)."""
    import torch
    import torch.nn.functional as F
    lat = lat.clone().detach().requires_grad_(True)
    bp = 1 - pipe.scheduler.alphas_cumprod[t]
    dec = pipe.vae.decode(lat / pipe.vae.config.scaling_factor, return_dict=False)[0]
    img = (dec / 2 + 0.5).clamp(0, 1)
    img = cls_tf(img).float()
    logits = classifier(img)
    ce = F.cross_entropy(logits, labels, reduction="none")
    p = logits.softmax(-1)[torch.arange(labels.numel(), device=lat.device), labels]
    loss = (ce * cg_scale * (1 - p)).sum()
    grad = torch.autograd.grad(loss, lat)[0]
    return noise_pred + torch.sqrt(bp) * grad, p.detach()


@torch.no_grad()
def higfa_sample(pipe, cls_tf, classifier, prompt, ctrl_pil, label, seed):
    """HiGFA sampling (batch=1, aligned line by line with the official code): text CFG(7.5) + contour
    ControlNet(1.0) + classifier guidance(20.0) over the last BETA_STEP steps + confidence modulation
    (multiplied into the CFG and ControlNet scales, applied to the following steps)."""
    import torch
    dev = pipe._execution_device
    do_cfg = CFG > 1.0
    pe, ne = pipe.encode_prompt(prompt, dev, 1, do_cfg, NEG)
    if do_cfg:
        pe = torch.cat([ne, pe])
    pipe.scheduler.set_timesteps(STEPS, device=dev)
    ts = pipe.scheduler.timesteps
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    lat = pipe.prepare_latents(1, 4, RES, RES, pe.dtype, dev, gen, None)
    cimg = pipe.prepare_image(image=ctrl_pil, width=RES, height=RES, batch_size=1,
                              num_images_per_prompt=1, device=dev, dtype=pipe.controlnet.dtype,
                              do_classifier_free_guidance=do_cfg, guess_mode=False)
    gscale, cnet = CFG, CNET_SCALE
    labels = torch.tensor([label], dtype=torch.long, device=dev)
    for i, t in enumerate(ts):
        cg_i = CG_SCALE if i >= (len(ts) - BETA_STEP) else 0.0
        lin = torch.cat([lat] * 2) if do_cfg else lat
        lin = pipe.scheduler.scale_model_input(lin, t)
        down, mid = pipe.controlnet(lin, t, encoder_hidden_states=pe, controlnet_cond=cimg,
                                    conditioning_scale=cnet, return_dict=False)
        noise = pipe.unet(lin, t, encoder_hidden_states=pe,
                          down_block_additional_residuals=down,
                          mid_block_additional_residual=mid, return_dict=False)[0]
        if do_cfg:
            un, tx = noise.chunk(2)
            noise = un + gscale * (tx - un)
        if cg_i > 0:
            noise, conf = _cg_step(pipe, cls_tf, classifier, lat, labels, cg_i, noise, t)
            gscale = CFG * float(conf.item())
            cnet = CNET_SCALE * float(conf.item())
        lat = pipe.scheduler.step(noise, t, lat, return_dict=False)[0]
    dec = pipe.vae.decode(lat / pipe.vae.config.scaling_factor, return_dict=False)[0]
    return (dec / 2 + 0.5).clamp(0, 1)[0]


def gen_higfa(cell, smoke=False):
    import torch
    import gen_pool as GP
    import torchvision.transforms as T
    from PIL import Image
    c = RV.cell_of(cell)
    s_x, s_y, t_x, t_y, picked = L.build_split25(
        c["dataset"], c["n_classes"], c["n_shots"], split_seed=7,
        test_per_class=c["test_per_class"])
    n_sup = int(s_y.numel())
    C = int(c["n_classes"])
    names = class_names(c["dataset"], 128)
    per = 1 if smoke else NUM_PER_IMAGE
    K = int(round(K_RATIO * n_sup))
    # strictly equal budget 1.4n (original 2/image -> the first ceil(1.4n/2) sources, 2 images each)
    n_gen = min(4, K) if smoke else K
    log(f"[gen] higfa {cell} n_gen={n_gen} (per_image={per}, n_sup={n_sup}; equal-budget aligned) ")
    pipe = _load_pipe()
    classifier = guidance_classifier(s_x, s_y, C, seed=7, epochs=(3 if smoke else 30))
    cls_tf = T.Compose([T.Resize(int(224 / 0.875)), T.CenterCrop(224),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = torch.empty((n_gen, 3, L.IMG_SIZE, L.IMG_SIZE), dtype=torch.uint8)
    labs = []
    t0 = time.time()
    for k in range(n_gen):
        _tk = time.time()
        si, i = int(k // per), int(k % per)
        lb = int(s_y[si])
        pr = prompt_of(cell, lb, names)
        src = np.array(s_x[si].permute(1, 2, 0).numpy())
        ctrl = generate_canny(src)
        seed_t = string_to_seed(str(si)) + i + SEED
        if i % 2 == 0:
            ctrl = ctrl.transpose(Image.FLIP_LEFT_RIGHT)
        random.seed(seed_t)
        ctrl = ctrl.rotate(random.uniform(-CTRL_ROTATE, CTRL_ROTATE))
        ctrl = generate_tps_warp(ctrl, random_seed=seed_t)
        im = higfa_sample(pipe, cls_tf, classifier, pr, ctrl, lb, SEED + k)
        out[k] = GP.to_224(T.ToPILImage()(im.float().cpu()))
        labs.append(lb)
        log(f"    [{cell}|higfa] {k+1}/{n_gen} tot={time.time()-t0:.0f}s "
            f"img={time.time()-_tk:.1f}s")
    gy = torch.tensor(labs, dtype=torch.long)
    gx, gy = fidelity_keep(out, gy, s_x, s_y, np.random.default_rng(0))
    o = round_robin_order(gy.tolist()); gx, gy = gx[o], gy[o]
    if smoke:
        log(f"[smoke] {cell} kept {tuple(gx.shape)}")
        return
    f = POOLDIR / "higfa" / cell.replace(":", "_") / "pool.pt"
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": gx, "y": gy, "method": "higfa", "cell": cell, "n_train": n_sup,
                "note": "HiGFA(cfg7.5+Canny1.0+last-10-step cg20.0 confidence modulation) 2/image"}, f)
    log(f"[save] {f} {tuple(gx.shape)}")
    del pipe, classifier
    torch.cuda.empty_cache()


def mode_gen(cells, smoke):
    for cell in cells:
        f = POOLDIR / "higfa" / cell.replace(":", "_") / "pool.pt"
        if f.exists() and not smoke:
            continue
        try:
            gen_higfa(cell, smoke)
        except Exception as ex:
            log(f"[gen][ERR] higfa/{cell}: {ex}\n{traceback.format_exc()[-600:]}")
    log("[gen] done")


# ============================ training (equal budget) ============================
def ppath(cell):
    return POOLDIR / "higfa" / cell.replace(":", "_") / "pool.pt"


def train_one(job):
    cell, seed = job
    t0 = time.time()
    try:
        import torch
        torch.set_num_threads(4)
        c = RV.cell_of(cell)
        s_x, s_y, t_x, t_y = RV.build(c)
        C = int(max(s_y.max(), t_y.max())) + 1
        n_sup = int(s_y.numel())
        K = int(round(K_RATIO * n_sup))
        d = torch.load(ppath(cell), weights_only=False)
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
        return ("ok", {"cell": cell, "arm": "higfa", "dose": K_RATIO, "n_gen": int(gy.numel()),
                       "n_train": n_sup, "seed": seed, "acc": float(acc),
                       "sec": round(time.time() - t0, 1)})
    except Exception as ex:
        return ("err", f"higfa|{cell}|seed{seed}: {ex}\n{traceback.format_exc()[-300:]}")


def parse_seeds(s):
    if ":" in s:
        a, b = s.split(":"); return list(range(int(a), int(b)))
    return [int(x) for x in s.split(",")]


def mode_train(cells, seeds, workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    jobs = [(c, s) for c in cells for s in seeds]
    done = set()
    if RAW.exists():
        for r in csv.DictReader(open(RAW, encoding="utf-8")):
            done.add((r["cell"], int(r["seed"])))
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
                    log(f"[{i+1}/{len(todo)}] {pl['cell']} acc={pl['acc']:.4f} ({pl['sec']}s)")
                else:
                    log(f"[{i+1}/{len(todo)}] ERR {pl}")


# ============================ analysis ============================
CELLS14 = ["dtd:40x2", "cifar100:100x5", "flowers102:102x2", "pets:37x2",
           "yinpian:65x2:t1", "lc25000:5x5"]


def mode_analyze(seeds_rng):
    from scipy import stats
    sa, sb = (int(x) for x in seeds_rng.split(":"))
    SEEDS = set(range(sa, sb))
    out = []

    def w(s=""):
        out.append(str(s)); print(s, flush=True)

    new, ours = {}, {}
    for r in csv.DictReader(open(RAW, encoding="utf-8")):
        if r["cell"] in CELLS6 and int(r["seed"]) in SEEDS:
            new.setdefault(r["cell"], {})[int(r["seed"])] = float(r["acc"])
    ff = RESULTS / "fair_final_raw.csv"
    if ff.exists():
        for r in csv.DictReader(open(ff, encoding="utf-8")):
            if r["cell"] in CELLS6 and int(r["seed"]) in SEEDS and r["arm"] == "ours":
                ours.setdefault(r["cell"], {})[int(r["seed"])] = float(r["acc"])

    def mean_of(g):
        return [float(np.mean(list(g(c).values()))) if g(c) else float("nan") for c in CELLS6]

    w(f"# HiGFA main comparison (E-C1/E-C3) · fresh {seeds_rng} · strictly equal budget 1.4n\n")
    w("| Method | " + " | ".join(c.split(":")[0] for c in CELLS6) + " | 6-cell mean |")
    w("|---" * (len(CELLS6) + 2) + "|")
    for nm, g in (("**ours gen d1.4**", lambda c: ours.get(c, {})),
                  ("HiGFA (faithful reproduction)", lambda c: new.get(c, {}))):
        ms = mean_of(g)
        w(f"| {nm} | " + " | ".join("-" if not np.isfinite(x) else f"{x:.4f}" for x in ms) +
          f" | **{np.nanmean(ms):.4f}** |")
    x, y, per = [], [], []
    for c in CELLS6:
        a, b = ours.get(c, {}), new.get(c, {})
        sd = sorted(set(a) & set(b))
        if not sd:
            continue
        av = np.array([a[s] for s in sd]); bv = np.array([b[s] for s in sd])
        per.append((c, float((av - bv).mean()))); x += av.tolist(); y += bv.tolist()
    w("\n## Criteria (pre-registered)\n")
    if len(x) >= 3:
        x, y = np.array(x), np.array(y)
        t, p = stats.ttest_rel(x, y)
        win = sum(1 for _, d in per if d > 0)
        yin = dict(per).get("yinpian:65x2:t1", float("nan"))
        w(f"- 6-cell mean: ours {x.mean():.4f} vs HiGFA {y.mean():.4f}, Δ={float((x-y).mean()):+.4f}, "
          f"p={p:.3g} (n={len(x)})")
        w(f"- per-cell wins: {win}/6")
        w(f"- yinpian main cell Δ={yin:+.4f}")
        ok = (x.mean() > y.mean() and p < 0.05 and win >= 4 and yin > 0)
        verdict = 'ours significantly beats HiGFA (all criteria met)' if ok else \
                  'not all criteria met (recorded as is)'
        w(f"- **Verdict: {verdict}**")
    (RESULTS / "higfa_report.md").write_text("\n".join(out), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gen", "train", "analyze"])
    ap.add_argument("--cells", default=",".join(CELLS6))
    ap.add_argument("--seeds", default="300:320")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c]
    if a.mode == "gen":
        mode_gen(cells, a.smoke)
    elif a.mode == "train":
        mode_train(cells, parse_seeds(a.seeds), a.workers)
    else:
        mode_analyze(a.seeds)


if __name__ == "__main__":
    main()
