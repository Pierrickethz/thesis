# main_Model_A_portable.py
# Portable version for Mac + cluster
# - finds src/, data/biased_data/, and optional external packages automatically
# - avoids hard-coded absolute paths
# - supports overrides via environment variables:
#     THESIS_BASE_DIR
#     THESIS_SRC_DIR
#     THESIS_DATA_DIR
#     AIAA_SRC_DIR

import os
import sys
import random
import time
import importlib
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt


seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

device = "cuda" if torch.cuda.is_available() else "cpu"


def _unique_existing_dirs(paths):
    seen = set()
    out = []
    for p in paths:
        if p is None:
            continue
        p = Path(p).expanduser().resolve()
        if p.is_dir() and str(p) not in seen:
            seen.add(str(p))
            out.append(p)
    return out


def _candidate_base_dirs():
    this_file = Path(__file__).resolve()
    cwd = Path.cwd().resolve()
    home = Path.home().resolve()

    candidates = []

    env_base = os.environ.get("THESIS_BASE_DIR")
    if env_base:
        candidates.append(Path(env_base))

    candidates.extend([
        this_file.parent,
        this_file.parent.parent,
        cwd,
        cwd.parent,
        home / "thesis",
        home / "my_code",
        home / "thesis" / "my_code",
    ])

    candidates.extend(list(this_file.parents[:5]))
    candidates.extend(list(cwd.parents[:5]))

    return _unique_existing_dirs(candidates)


def _find_dir(env_var, relative_parts, required_files=()):
    env_value = os.environ.get(env_var)
    if env_value:
        p = Path(env_value).expanduser().resolve()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"{env_var} gesetzt, aber Verzeichnis nicht gefunden: {p}")

    for base in _candidate_base_dirs():
        p = base.joinpath(*relative_parts)
        if p.is_dir() and all((p / f).exists() for f in required_files):
            return p

    checked = "\n".join(str(b.joinpath(*relative_parts)) for b in _candidate_base_dirs())
    raise FileNotFoundError(
        f"Konnte Verzeichnis {'/'.join(relative_parts)} nicht finden.\n"
        f"Geprüft wurden u. a.:\n{checked}\n\n"
        f"Setze notfalls die Umgebungsvariable {env_var}."
    )


SRC_DIR = _find_dir(
    "THESIS_SRC_DIR",
    ("src",),
    required_files=()
)

DATA_DIR = _find_dir(
    "THESIS_DATA_DIR",
    ("data", "biased_data"),
    required_files=("train_test_val.pkl", "train_test_val_airfoils.pkl")
)

AIAA_SRC_DIR = None
env_aiaa = os.environ.get("AIAA_SRC_DIR")
if env_aiaa:
    AIAA_SRC_DIR = Path(env_aiaa).expanduser().resolve()
    if not AIAA_SRC_DIR.is_dir():
        raise FileNotFoundError(f"AIAA_SRC_DIR gesetzt, aber Verzeichnis nicht gefunden: {AIAA_SRC_DIR}")

search_sys_paths = []
for p in [SRC_DIR, AIAA_SRC_DIR]:
    if p is not None and p.is_dir():
        search_sys_paths.append(p)

search_sys_paths.extend(_candidate_base_dirs())

final_sys_paths = []
seen = set()
for p in search_sys_paths:
    rp = str(Path(p).resolve())
    if rp not in seen:
        seen.add(rp)
        final_sys_paths.append(Path(rp))
        if rp not in sys.path:
            sys.path.insert(0, rp)

print("Using SRC_DIR:", SRC_DIR)
print("Using DATA_DIR:", DATA_DIR)
if AIAA_SRC_DIR:
    print("Using AIAA_SRC_DIR:", AIAA_SRC_DIR)

try:
    import SDF_AE
except Exception as e:
    raise ImportError(
        "Konnte SDF_AE nicht importieren. "
        f"SRC_DIR={SRC_DIR}. Fehler: {e}"
    ) from e

print("Loaded SDF_AE from:", SDF_AE.__file__)

SDFGridSpec = SDF_AE.SDFGridSpec
batch_airfoils_to_sdf = SDF_AE.batch_airfoils_to_sdf
SDFAutoencoder = SDF_AE.SDFAutoencoder

try:
    from ddm.unets import Unet_AoAInit
    from ddm.samplers import BaselineSampler_AoA
    print("Loaded ddm package successfully.")
except Exception as e:
    print("Hinweis: ddm konnte nicht importiert werden:", e)
    Unet_AoAInit = None
    BaselineSampler_AoA = None

try:
    from unets_new import SimpleUNetAoAInit
except Exception as e:
    raise ImportError(
        "Konnte unets_new.py bzw. SimpleUNetAoAInit nicht importieren. "
        f"SRC_DIR={SRC_DIR}. Fehler: {e}"
    ) from e

try:
    import sampler_new
    importlib.reload(sampler_new)
except Exception as e:
    raise ImportError(
        "Konnte sampler_new.py nicht importieren. "
        f"SRC_DIR={SRC_DIR}. Fehler: {e}"
    ) from e


df_train, df_test, df_val = pd.read_pickle(DATA_DIR / "train_test_val.pkl")
airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(
    DATA_DIR / "train_test_val_airfoils.pkl"
)

condition_cols = ["mach", "reynolds", "cl_target", "alpha"]

x_train = torch.from_numpy(np.asarray(airfoils_train)).float()
x_val   = torch.from_numpy(np.asarray(airfoils_val)).float()

c_train = torch.from_numpy(df_train[condition_cols].values).float()
c_val   = torch.from_numpy(df_val[condition_cols].values).float()

print("Dataset loaded.")
print("x_train:", x_train.shape, "c_train:", c_train.shape)
print("x_val  :", x_val.shape,   "c_val  :", c_val.shape)


H = 16
W = 16
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10

xmin = float(x_train[:, 0, :].min().item())
xmax = float(x_train[:, 0, :].max().item())
ymin = float(x_train[:, 1, :].min().item())
ymax = float(x_train[:, 1, :].max().item())

pad_x = PAD_X_FRAC * (xmax - xmin + 1e-9)
pad_y = PAD_Y_FRAC * (ymax - ymin + 1e-9)

spec = SDFGridSpec(
    H=H, W=W,
    x_min=xmin - pad_x, x_max=xmax + pad_x,
    y_min=ymin - pad_y, y_max=ymax + pad_y,
    clamp=CLAMP,
)

spec_dict = dict(
    H=H, W=W, clamp=CLAMP,
    x_min=float(spec.x_min), x_max=float(spec.x_max),
    y_min=float(spec.y_min), y_max=float(spec.y_max),
)
spec_key = hashlib.md5(json.dumps(spec_dict, sort_keys=True).encode("utf-8")).hexdigest()[:10]

cache_train = DATA_DIR / f"sdf_train_{H}x{W}_cl{CLAMP}_{spec_key}.npy"
cache_val   = DATA_DIR / f"sdf_val_{H}x{W}_cl{CLAMP}_{spec_key}.npy"

print("SDF spec:", spec_dict)
print("Cache files:", cache_train, cache_val)

if cache_train.exists() and cache_val.exists():
    sdf_train_np = np.load(cache_train)
    sdf_val_np   = np.load(cache_val)
    print("Loaded cached SDF:", sdf_train_np.shape, sdf_val_np.shape)
else:
    sdf_train_np = batch_airfoils_to_sdf(x_train.numpy(), spec, verbose=True)
    sdf_val_np   = batch_airfoils_to_sdf(x_val.numpy(), spec, verbose=True)
    np.save(cache_train, sdf_train_np)
    np.save(cache_val, sdf_val_np)
    print("Saved cached SDF.")

print("sdf_train:", sdf_train_np.shape, "min/max:", float(sdf_train_np.min()), float(sdf_train_np.max()))
print("sdf_val  :", sdf_val_np.shape,   "min/max:", float(sdf_val_np.min()), float(sdf_val_np.max()))


sdf_train = torch.from_numpy(sdf_train_np).float()
sdf_val   = torch.from_numpy(sdf_val_np).float()

train_loader = DataLoader(
    TensorDataset(x_train, c_train, sdf_train),
    batch_size=32,
    shuffle=True,
    drop_last=True,
)

val_loader = DataLoader(
    TensorDataset(x_val, c_val, sdf_val),
    batch_size=32,
    shuffle=False,
    drop_last=False,
)

print("Example batch shapes:", next(iter(train_loader))[0].shape, next(iter(train_loader))[1].shape, next(iter(train_loader))[2].shape)


sdf_model = SDFAutoencoder(
    H=16,
    W=16,
    latent_img_dim=64,
    bottleneck_dim=3,
    compress_latent=True,
).to(device)

sdf_model, sdf_hist, sdf_snapshots = SDFAutoencoder.train_model(
    sdf_model,
    sdf_train_np,
    sdf_val_np=sdf_val_np,
    epochs=80,
    batch_size=64,
    lr=1e-3,
    device=device,
    verbose_every=10,
    snapshot_epochs=[1, 20, 40, 60, 80],
)


N_dim = 32
T = 1000

unet = SimpleUNetAoAInit(
    N_dim=32,
    x_channels=3,
    c_dim=4,
    hidden_dim=64,
    time_dim=64,
    cond_dim=32,
).to(device)

sampler = sampler_new.SimpleSampler_AoA(
    T=1000,
    start_x=1e-5,
    end_x=5e-3,
    start_alpha=1e-5,
    end_alpha=5e-3,
    device=device,
)

print("sampler has sample_with_snapshots:", hasattr(sampler, "sample_with_snapshots"))

opt = torch.optim.Adam(unet.parameters(), lr=1e-4)

num_epochs = 100
for epoch in range(1, num_epochs + 1):
    print(f"Epoch {epoch:03d} training...")
    start_time = time.time()

    unet.train()
    sdf_model.eval()

    train_total = 0.0
    train_x = 0.0
    train_alpha = 0.0
    n_train = 0

    for x_batch, c_batch, sdf_batch in train_loader:
        c_batch = c_batch.to(device).float()
        sdf_batch = sdf_batch.to(device).float()

        with torch.no_grad():
            latent_0 = sdf_model.encode_sdf(sdf_batch)
            x_0 = latent_0.unsqueeze(-1).repeat(1, 1, N_dim)

        alpha_0 = c_batch[:, 3:4]

        bs = c_batch.shape[0]
        t = torch.randint(0, T, (bs,), device=device).long()

        x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
        alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)

        alpha_noisy = alpha_noisy.view(bs, 1)
        alpha_noise = alpha_noise.view(bs, 1)

        x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x_0, t)

        total_loss, loss_x, loss_alpha = sampler.loss(
            x_noise=x_noise,
            x_noise_pred=x_noise_pred,
            alpha_noise=alpha_noise,
            alpha_noise_pred=alpha_noise_pred,
            weight_x=1.0,
            weight_alpha=0.25,
            return_components=True,
        )

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        opt.step()

        train_total += float(total_loss.detach().cpu().item()) * bs
        train_x += float(loss_x.detach().cpu().item()) * bs
        train_alpha += float(loss_alpha.detach().cpu().item()) * bs
        n_train += bs

    train_total /= max(1, n_train)
    train_x /= max(1, n_train)
    train_alpha /= max(1, n_train)
    compute_time = time.time() - start_time

    unet.eval()

    val_total = 0.0
    val_x = 0.0
    val_alpha = 0.0
    n_val = 0

    with torch.no_grad():
        for x_batch, c_batch, sdf_batch in val_loader:
            c_batch = c_batch.to(device).float()
            sdf_batch = sdf_batch.to(device).float()

            latent_0 = sdf_model.encode_sdf(sdf_batch)
            x_0 = latent_0.unsqueeze(-1).repeat(1, 1, N_dim)
            alpha_0 = c_batch[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()

            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)

            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x_0, t)

            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                weight_x=1.0,
                weight_alpha=0.25,
                return_components=True,
            )

            val_total += float(total_loss.detach().cpu().item()) * bs
            val_x += float(loss_x.detach().cpu().item()) * bs
            val_alpha += float(loss_alpha.detach().cpu().item()) * bs
            n_val += bs

    val_total /= max(1, n_val)
    val_x /= max(1, n_val)
    val_alpha /= max(1, n_val)

    print(f"Epoch {epoch:03d} | Time = {compute_time:.2f}s")
    print(f"Train: Total = {train_total:.6f}, x = {train_x:.6f}, AoA = {train_alpha:.6f}")
    print(f"Val:   Total = {val_total:.6f}, x = {val_x:.6f}, AoA = {val_alpha:.6f}")
    print(f"Learning rate: {opt.param_groups[0]['lr']:.2e}")
    print("-" * 70)


@torch.no_grad()
def plot_modelA_qualitative_samples(
    unet,
    sampler,
    sdf_model,
    c_val,
    sdf_val,
    device,
    N_dim=32,
    sample_indices=(10, 111, 222),
    seed=0,
):
    torch.manual_seed(seed)

    fig, axes = plt.subplots(len(sample_indices), 2, figsize=(8, 3 * len(sample_indices)))

    if len(sample_indices) == 1:
        axes = np.array([axes])

    x_min, x_max = -0.05, 1.05
    y_min, y_max = -0.20, 0.25

    for row, idx in enumerate(sample_indices):
        c_vis = c_val[idx:idx+1].to(device).float()
        sdf_vis = sdf_val[idx:idx+1].to(device).float()

        latent_0 = sdf_model.encode_sdf(sdf_vis)
        x0_cond = latent_0.unsqueeze(-1).repeat(1, 1, N_dim)

        x_final, alpha_final = sampler.sample(
            model=unet,
            x0_cond=x0_cond,
            c=c_vis,
            alpha_start=None,
            return_snapshots=False,
        )

        latent_vec = x_final.mean(dim=-1)

        recon_sdf, _, _ = sdf_model.decode_z(latent_vec)
        gen_sdf = recon_sdf[0, 0].detach().cpu().numpy()

        gt_sdf = sdf_vis[0, 0].detach().cpu().numpy()

        H, W = gen_sdf.shape
        xs = np.linspace(x_min, x_max, W)
        ys = np.linspace(y_min, y_max, H)
        X, Y = np.meshgrid(xs, ys)

        alpha_true = c_vis[0, 3].item()
        alpha_pred = alpha_final[0, 0].item()

        ax_gt = axes[row, 0]
        ax_gt.contour(X, Y, gt_sdf, levels=[0.0], colors="black")
        ax_gt.set_xlim(0.0, 1.0)
        ax_gt.set_ylim(-0.2, 0.2)
        ax_gt.set_aspect("equal")
        ax_gt.grid(True, alpha=0.2)
        ax_gt.set_title(f"GT #{idx} | α true = {alpha_true:.2f}")

        ax_gen = axes[row, 1]
        ax_gen.contour(X, Y, gen_sdf, levels=[0.0], colors="black")
        ax_gen.set_xlim(0.0, 1.0)
        ax_gen.set_ylim(-0.2, 0.2)
        ax_gen.set_aspect("equal")
        ax_gen.grid(True, alpha=0.2)
        ax_gen.set_title(f"Generated #{idx} | α pred = {alpha_pred:.2f}")

    plt.tight_layout()
    plt.show()
