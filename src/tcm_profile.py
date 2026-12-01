"""Profile the 'ours generated dataset' for the yinpian cell (scale/class distribution/fidelity/diversity)."""
from __future__ import annotations
import os, sys
os.environ.setdefault("USE_TF", "0"); os.environ.setdefault("USE_FLAX", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("/root/paper4_dim_v2.5", "/root/paper4_dim_v2"):
    if p not in sys.path: sys.path.insert(0, p)
sys.path.insert(0, HERE)
import numpy as np, torch
import repr_aug_v14 as RV, dim_lib25 as L

CELL = "yinpian:65x2:t1"; KEY = "yinpian_65x2_t1"
POOL = f"/root/paper4_dim_v10/gen_pool_v19_s020/{KEY}/uncond-gen.pt"

c = RV.cell_of(CELL)
s_x, s_y, t_x, t_y, picked = L.build_split25(c["dataset"], c["n_classes"], c["n_shots"],
                                             split_seed=7, test_per_class=c["test_per_class"])
d = torch.load(POOL, weights_only=False)
gx, gy = d["x"], d["y"]
n = int(gy.numel()); ncls = int(max(gy.max().item(), s_y.max().item())) + 1

print(f"split: support={s_y.numel()} test={t_y.numel()} classes={ncls} (n_shots={c['n_shots']}, test/class={c['test_per_class']})")
print(f"pool : n_gen={n} kept_frac={d.get('kept_frac'):.3f} strength={d.get('strength')} "
      f"signal={d.get('signal')} n_train={d.get('n_train')} cap={d.get('capacity_ratio')}")
cnt = np.bincount(gy.numpy(), minlength=ncls)
print(f"per-class: min={cnt.min()} median={np.median(cnt):.1f} max={cnt.max()} mean={cnt.mean():.2f} "
      f"classes_with_0={int((cnt==0).sum())}")
K = int(round(1.4 * s_y.numel()))
print(f"training dose: K=round(1.4*n_sup)={K}  → sampled from a pool of {n} "
      f"(class round-robin; repeated draws when oversampled)")

# Fidelity: each generated image vs its nearest real image
gf = (gx.float() / 255.).reshape(n, -1)
rf = (s_x.float() / 255.).reshape(s_x.shape[0], -1)
mad, rms, nn, near = [], [], [], 0
for i in range(0, n, 4):
    dist = torch.cdist(gf[i:i + 4], rf)
    j = dist.argmin(1)
    nn += j.tolist()
    diff = (gx[i:i + 4].float() - s_x[j].float()).reshape(-1, 3 * 224 * 224).abs()
    mad += diff.mean(1).tolist()
    rms += (diff.pow(2).mean(1)).sqrt().tolist()
    near += int((diff.max(1).values == 0).sum())
mad = np.array(mad); rms = np.array(rms); nn = np.array(nn)
same = float((s_y[nn].numpy() == gy.numpy()).mean())
print(f"fidelity vs nearest real: |Δ|mean={mad.mean():.1f}/255 ({mad.mean()/255*100:.0f}%) "
      f"median={np.median(mad):.1f} rms={rms.mean():.1f} | identical={near}/{n} | NN same-cls={same:.3f}")

# Diversity: mean pairwise L2 among generated images (150 sampled) vs real images
def pair_mean(x, cap=150):
    a = (x[:cap].float() / 255.).reshape(min(cap, x.shape[0]), -1)
    s, m = 0.0, 0
    for i in range(0, a.shape[0], 10):
        dd = torch.cdist(a[i:i + 10], a[:cap])
        s += float(dd.sum()); m += dd.numel()
    return s / m
print(f"within-set diversity (mean pairwise L2/255): gen={pair_mean(gx):.3f}  real={pair_mean(s_x):.3f}")
print(f"label order (first 24): {gy[:24].tolist()}")
print(f"storage: {os.path.getsize(POOL)} bytes  ({os.path.getsize(POOL)/n/1024:.0f} KB/img)")
