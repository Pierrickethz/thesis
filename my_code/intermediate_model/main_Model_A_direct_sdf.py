#!/usr/bin/env python
# coding: utf-8

# # Model A - No Gradient Trajectory
# 
# 
# 

# In[54]:


import os, sys, random, time, importlib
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


# Because the autoencoder compressed the airfoil geometry into only 3 latent dimensions, it learned a very restricted manifold of plausible airfoil shapes. The decoder then effectively acted as a shape regularizer: when a noisy latent vector was decoded, it was projected back onto this learned manifold of smooth airfoil geometries. As a result, even highly diffused latent states could still decode into shapes that looked like reasonable airfoils. This does not mean the diffusion process itself lacked randomness; rather, the decoder filtered and structured the noise, preventing it from producing truly chaotic or unrealistic outputs.

# In[55]:


# Import SDF utilities (for SDF conversion and evaluation)
SDF_FILE = "SDF.py"

assert os.path.exists(SDF_FILE), f"Nicht gefunden: {SDF_FILE}"
SDF_DIR = os.path.dirname(os.path.abspath(SDF_FILE))
if SDF_DIR not in sys.path:
    sys.path.insert(0, SDF_DIR)

SDF = importlib.import_module("SDF")
print("Loaded from Path:", SDF.__file__)

SDFGridSpec = SDF.SDFGridSpec
batch_airfoils_to_sdf = SDF.batch_airfoils_to_sdf
sdf_validity_rate = SDF.sdf_validity_rate


# In[56]:


# Import direct-SDF UNet and Sampler from the local folder
LOCAL_DIR = os.getcwd()
if LOCAL_DIR not in sys.path:
    sys.path.insert(0, LOCAL_DIR)

import importlib
import unet2D
import sampler2D

importlib.reload(unet2D)
importlib.reload(sampler2D)

print("Loaded UNet from:", unet2D.__file__)
print("Loaded sampler from:", sampler2D.__file__)


# ### using the biased_data set calles train_test_val.pkl gives us the experimental data and train_test_val_airfoils.pkl the airfoils koordinates (x,y)
# here we have 19891 measurements with where each airfoils is described by 192 points. And create data in (x,y) space by using the location (x_train, x_val) and the conditions (c_train, c_val)

# In[57]:


#Path for Airfoils Data and Conditions
DATA_DIR = "/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data"  

#seperate the data into train, test and val (x,y and conditions)
df_train, df_test, df_val = pd.read_pickle(os.path.join(DATA_DIR, "train_test_val.pkl"))
airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(os.path.join(DATA_DIR, "train_test_val_airfoils.pkl"))

#define the condition columns
condition_cols = ["mach", "reynolds", "cl_target", "alpha"]

# Airfoil Koordinaten
x_train = torch.from_numpy(np.asarray(airfoils_train)).float()
x_val   = torch.from_numpy(np.asarray(airfoils_val)).float()

# Conditions
c_train = torch.from_numpy(df_train[condition_cols].values).float()
c_val   = torch.from_numpy(df_val[condition_cols].values).float()

x_train.shape, c_train.shape, x_val.shape, c_val.shape



# ### now we convert the (x,y) coordinates form each airfoil into a SDF File. (16x16) Grid
# - here we go from x_train.shape = [N,2,P] (#Airfoils,(x,y),192 Points) to a SDF Grid which is sdf_train.shape = [1,16,16] where each pixel represent the **signed distance to the airfoilcontur**
# - #Padding describes how much extra space around the airfoil contour we want to include in the SDF grid.
# - camped between [-0.1 and +0.1]

# In[58]:


#form airfoils to SDFs by defining the size of the grid/bounds and caching the results to avoid recomputation. 
import hashlib, json

#grid size and padding parameters
H = 32
W = 32
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10

# dataset-wide bounds (train)
xmin = float(x_train[:,0,:].min().item())
xmax = float(x_train[:,0,:].max().item())
ymin = float(x_train[:,1,:].min().item())
ymax = float(x_train[:,1,:].max().item())

pad_x = PAD_X_FRAC * (xmax - xmin + 1e-9)
pad_y = PAD_Y_FRAC * (ymax - ymin + 1e-9)

spec = SDFGridSpec(
    H=H, W=W,
    x_min=xmin - pad_x, x_max=xmax + pad_x,
    y_min=ymin - pad_y, y_max=ymax + pad_y,
    clamp=CLAMP,
)

# Cache key depends on everythng that changes the SDF target.
spec_dict = dict(H=H, W=W, clamp=CLAMP,
                 x_min=float(spec.x_min), x_max=float(spec.x_max),
                 y_min=float(spec.y_min), y_max=float(spec.y_max))
spec_key = hashlib.md5(json.dumps(spec_dict, sort_keys=True).encode("utf-8")).hexdigest()[:10]

cache_train = f"sdf_train_{H}x{W}_cl{CLAMP}_{spec_key}.npy"
cache_val   = f"sdf_val_{H}x{W}_cl{CLAMP}_{spec_key}.npy"

print("SDF spec:", spec_dict)
print("Cache files:", cache_train, cache_val)

if os.path.exists(cache_train) and os.path.exists(cache_val):
    sdf_train_np = np.load(cache_train)
    sdf_val_np   = np.load(cache_val)
    print("Loaded cached SDF:", sdf_train_np.shape, sdf_val_np.shape)
else:
    sdf_train_np = batch_airfoils_to_sdf(x_train.numpy(), spec, verbose=True)
    sdf_val_np   = batch_airfoils_to_sdf(x_val.numpy(),   spec, verbose=True)
    np.save(cache_train, sdf_train_np)
    np.save(cache_val,   sdf_val_np)
    print("Saved cached SDF.")

print("sdf_train:", sdf_train_np.shape, "min/max:", float(sdf_train_np.min()), float(sdf_train_np.max()))
print("sdf_val  :", sdf_val_np.shape,   "min/max:", float(sdf_val_np.min()), float(sdf_val_np.max()))


# ### now we load in the sdf_train and validation dataset which we start to work on. 
# - From here on we do not work anymore with (x,y) and just with the SDF Grid 

# In[59]:


# Load the SDF_train and validation dataset
sdf_train = torch.from_numpy(sdf_train_np).float()
sdf_val   = torch.from_numpy(sdf_val_np).float()

train_loader = DataLoader(TensorDataset(x_train, c_train, sdf_train), batch_size=32, shuffle=True,  drop_last=True)
val_loader   = DataLoader(TensorDataset(x_val,   c_val,   sdf_val),   batch_size=32, shuffle=False, drop_last=False)

next(iter(train_loader))[0].shape, next(iter(train_loader))[1].shape, next(iter(train_loader))[2].shape


# ## Direct SDF Diffusion
# ### We do **not** use the SDF autoencoder anymore.
# - the diffusion model now works directly on the SDF grid with shape `[1, 16, 16]`
# - this removes the latent bottleneck and lets the model denoise the geometry directly in SDF space
# - the AoA is still diffused jointly as a scalar
# 

# In[60]:


# No autoencoder training needed for the direct-SDF experiment
print("Direct SDF diffusion active: SDF autoencoder is skipped.")


# In[61]:


# Placeholder cell for compatibility with the old notebook structure
sdf_model = None


# # UNet & Sampler
# ## Sampler:
# - takes 1000 diffusion steps
# - noise is in range `[2e-5, 6e-3]`
# - forward diffusion is applied directly on the SDF grid `[B,1,32,32]`
# - AoA is diffused jointly as before
# - the UNet now predicts SDF noise instead of latent noise
# 

# In[63]:


H = 32
W = 32
T = 1000

from unet2D import SimpleUNetAoAInit
import importlib
import sampler2D
importlib.reload(sampler2D)

unet = SimpleUNetAoAInit(
    H=H,
    W=W,
    x_channels=1,
    c_dim=4,
    hid_dim=64,
    time_dim=64,
    cond_dim=32,
).to(device)

sampler = sampler2D.SimpleSampler_AoA(
    T=T,
    start_x=2e-5,
    end_x=6e-3,
    start_alpha=2e-5,
    end_alpha=6e-3,
    device=device,
)

print(unet)


# ## training and validation of the Diffusion Model
# - stores the training, and validation loss for geometry (x) and AoA.
# - Training steps: forward_diffusion_sample -> noisy samples -> predict by the unet -> loss -> backward adjusting the weights
# 

# In[64]:


import time
import torch
import os

model_path_unet = "/Users/pierrickdeboer/Desktop/Bachelor Thesis/Intermediate_model/modelA_unet_direct_sdf.pt"

history = {
    "train_total": [],
    "train_x": [],
    "train_alpha": [],
    "val_total": [],
    "val_x": [],
    "val_alpha": [],
}

if os.path.exists(model_path_unet):
    print("Loading trained UNet...")
    unet.load_state_dict(torch.load(model_path_unet, map_location=device))
    unet.eval()
    print("trained UNet found and loaded:", unet)
else:
    print("No trained UNet found - starting training")
    opt = torch.optim.Adam(unet.parameters(), lr=1e-4)

    num_epochs = 100
    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch:03d}/{num_epochs}")
        start_time = time.time()
        unet.train()

        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        for x_batch, c_batch, sdf_batch in train_loader:
            c_batch = c_batch.to(device).float()
            sdf_batch = sdf_batch.to(device).float()

            x_0 = sdf_batch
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
                return_components=True,
            )

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            n_train += bs

        history["train_total"].append(train_total / n_train)
        history["train_x"].append(train_x / n_train)
        history["train_alpha"].append(train_alpha / n_train)

        unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        n_val = 0

        with torch.no_grad():
            for x_batch, c_batch, sdf_batch in val_loader:
                c_batch = c_batch.to(device).float()
                sdf_batch = sdf_batch.to(device).float()

                x_0 = sdf_batch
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
                    return_components=True,
                )

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                n_val += bs

        history["val_total"].append(val_total / n_val)
        history["val_x"].append(val_x / n_val)
        history["val_alpha"].append(val_alpha / n_val)

        dt = time.time() - start_time
        print(
            f"train_total={history['train_total'][-1]:.6f} | "
            f"val_total={history['val_total'][-1]:.6f} | "
            f"train_x={history['train_x'][-1]:.6f} | "
            f"val_x={history['val_x'][-1]:.6f} | "
            f"time={dt:.1f}s"
        )

    torch.save(unet.state_dict(), "modelA_unet_direct_sdf.pt")
    print("Saved trained UNet to modelA_unet_direct_sdf.pt")


# In[ ]:


from torch.utils.data import DataLoader, TensorDataset
import torch
import torch.nn.functional as F
import os
import numpy as np

# airfoil coordinates
x_test = torch.from_numpy(np.asarray(airfoils_test)).float()
c_test = torch.from_numpy(df_test[condition_cols].values).float()

# SDF test set (same spec as train/val)
cache_test = f"sdf_test_{H}x{W}_cl{CLAMP}_{spec_key}.npy"

if os.path.exists(cache_test):
    sdf_test_np = np.load(cache_test)
    print("Loaded cached SDF test:", sdf_test_np.shape)
else:
    sdf_test_np = batch_airfoils_to_sdf(x_test.numpy(), spec, verbose=True)
    np.save(cache_test, sdf_test_np)
    print("Saved cached SDF test:", sdf_test_np.shape)

sdf_test = torch.from_numpy(sdf_test_np).float()

test_loader = DataLoader(
    TensorDataset(x_test, c_test, sdf_test),
    batch_size=32,
    shuffle=False,
    drop_last=False,
)

unet.eval()

test_total = 0.0
test_x = 0.0
test_alpha = 0.0
n_test = 0

with torch.no_grad():
    for x_batch, c_batch, sdf_batch in test_loader:
        c_batch = c_batch.to(device).float()
        sdf_batch = sdf_batch.to(device).float()

        x_0 = sdf_batch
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
            return_components=True,
        )

        test_total += total_loss.item() * bs
        test_x += loss_x.item() * bs
        test_alpha += loss_alpha.item() * bs
        n_test += bs

test_total /= n_test
test_x /= n_test
test_alpha /= n_test

print(f"Test total loss: {test_total:.6f}")
print(f"Test SDF noise loss: {test_x:.6f}")
print(f"Test AoA noise loss: {test_alpha:.6f}")


# The training curves exhibit significant fluctuations due to the **random sampling of diffusion timesteps** during training & Validation. Higher timesteps correspond to heavily corrupted inputs, which naturally produce larger noise prediction errors. Despite these variations, both training and validation losses show a clear decreasing trend and stabilize after approximately 40 epochs, indicating successful convergence of the diffusion model. In generall the MSE of the prediction noise compared to the actual noise is very small since we work with small numbers. And the total loss of the geometry has the weights 1 and 0.25 for the AoA so the total loss can exist in very small ranges making it plausible to be that low (total loss 1.94) in the test block
# 

# In[ ]:


# ------------------------- Plotting -------------------------used a LLM here

import matplotlib.pyplot as plt
import numpy as np

epochs = range(1, len(history["train_total"]) + 1)

# Plasma ohne Gelb (nur dunkle bis mittlere Bereiche)
cmap = plt.get_cmap("plasma")
colors = cmap(np.linspace(0.15, 0.75, 6))   # verhindert gelbe Farben


# -------------------------
# Plot 1: Full training (log scale)
plt.figure(figsize=(10,6))

plt.plot(epochs, history["train_total"], label="Train total", color=colors[0], linewidth=2)
plt.plot(epochs, history["val_total"], label="Val total", color=colors[1], linewidth=2)

plt.plot(epochs, history["train_x"], "--", label="Train x", color=colors[2], linewidth=2)
plt.plot(epochs, history["val_x"], "--", label="Val x", color=colors[3], linewidth=2)

plt.plot(epochs, history["train_alpha"], ":", label="Train AoA", color=colors[4], linewidth=2)
plt.plot(epochs, history["val_alpha"], ":", label="Val AoA", color=colors[5], linewidth=2)

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss (log scale)")
plt.title("Diffusion Training Curves")
plt.legend()
plt.grid(alpha=0.3)

plt.show()


# -------------------------
# Plot 2: Train vs Val vs Test
plt.figure(figsize=(10,6))

plt.plot(epochs, history["train_total"], label="Train total", color=colors[0], linewidth=2)
plt.plot(epochs, history["val_total"], label="Val total", color=colors[1], linewidth=2)
plt.axhline(test_total, linestyle="--", label="Test total", color=colors[2], linewidth=2)

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss (log scale)")
plt.title("Train vs Val vs Test Loss")
plt.legend()
plt.grid(alpha=0.3)

plt.show()


# -------------------------
# Plot 3: Zoom on stable training
# -------------------------
start_epoch = 5

plt.figure(figsize=(10,6))

plt.plot(epochs[start_epoch:], history["train_total"][start_epoch:], label="Train total", color=colors[0], linewidth=2)
plt.plot(epochs[start_epoch:], history["val_total"][start_epoch:], label="Val total", color=colors[1], linewidth=2)

plt.axhline(test_total, linestyle="--", label="Test total", color=colors[5], linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train vs Val vs Test Loss (after warmup)")
plt.ylim(0, 100)
plt.legend()
plt.grid(alpha=0.3)

plt.show()


# ## Plotting the Forward diffusion process directly on the SDF grid
# 

# In[ ]:


import SDF
import importlib

print(SDF.__file__)
print(hasattr(SDF, "sdf_to_airfoil_points_xy"))

SDF = importlib.reload(SDF)

print(hasattr(SDF, "sdf_to_airfoil_points_xy"))
print(SDF.sdf_to_airfoil_points_xy)


# In[ ]:


import matplotlib.pyplot as plt
import numpy as np
import torch
from SDF import SDFGridSpec, sdf_to_airfoil_points_xy
import importlib
import SDF
importlib.reload(SDF)

idx = 222
sdf_vis = sdf_val[idx:idx+1].to(device).float()

snapshot_steps = (0, 10, 30, 50, 799, 999)

g = torch.Generator(device=device)
g.manual_seed(0)
eps = torch.randn(sdf_vis.shape, generator=g, device=device)

fig, ax = plt.subplots(2, len(snapshot_steps), figsize=(20, 3.8))

for i, step in enumerate(snapshot_steps):
    t = torch.tensor([step], device=device, dtype=torch.long)
    alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, sdf_vis.shape)
    x_noisy = torch.sqrt(alpha_bar_t) * sdf_vis + torch.sqrt(1.0 - alpha_bar_t) * eps

    sdf_img = x_noisy[0, 0].detach().cpu().numpy()

    # ---- top row: SDF with local color scale ----
    im = ax[0, i].imshow(
        sdf_img,
        origin="lower",
        extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
        cmap="plasma",
        aspect="auto",
    )
    ax[0, i].set_title(f"t={step}")
    ax[0, i].axis("off")

    if i == 0:
        plt.colorbar(im, ax=ax[0, i], location="left")

    # ---- bottom row: extracted airfoil points ----
    pts = sdf_to_airfoil_points_xy(
        sdf_img,
        spec=spec,
        level=0.0,
        min_points=20,
        upsample_factor=8,
        return_all_contours=False,
    )

    ax[1, i].axis("equal")
    ax[1, i].axis("off")
    ax[1, i].set_xlim(-0.005, 1.005)
    ax[1, i].set_ylim(-0.3, 0.3)

    if pts is not None:
        ax[1, i].scatter(pts[0], pts[1], s=2, color="#9467bd")
    else:
        ax[1, i].text(0.5, 0.5, "no points", transform=ax[1, i].transAxes,ha="center", va="center")

plt.tight_layout()
plt.show()


# the training diffusion now measures the denoising quality **directly in SDF space**.
# ## Test metrics for generated samples:
# - SDF MSE / MAE between generated SDF and ground-truth SDF
# - sign consistency of the SDF
# - validity rate: generated SDF must contain both positive and negative regions
# - AoA MAE / RMSE
# 
# This is a cleaner comparison because the geometry metric is no longer filtered through a latent bottleneck.
# 

# In[ ]:


import numpy as np
import torch
import torch.nn.functional as F

from SDF import SDFGridSpec, sdf_to_airfoil_points_xy


# ============================================================
# Block A — Reconstruction / Shape Evaluation
# ============================================================


# ------------------------------------------------------------
# geometry helper functions
# ------------------------------------------------------------

def split_upper_lower(points_xy, x_min=0.0, x_max=1.0, tol=1e-3):
    """
    Convert extracted contour loop [2, P] into upper/lower envelopes.

    Returns
    -------
    x_unique, y_upper, y_lower
    or None if extraction failed
    """
    if points_xy is None or points_xy.shape[1] < 20:
        return None

    x = points_xy[0]
    y = points_xy[1]

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None

    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]

    x_unique = []
    y_upper = []
    y_lower = []

    i = 0
    n = len(x)

    while i < n:
        j = i + 1
        while j < n and abs(x[j] - x[i]) < tol:
            j += 1

        xs = x[i:j]
        ys = y[i:j]

        x_unique.append(xs.mean())
        y_upper.append(np.max(ys))
        y_lower.append(np.min(ys))

        i = j

    x_unique = np.asarray(x_unique, dtype=np.float32)
    y_upper = np.asarray(y_upper, dtype=np.float32)
    y_lower = np.asarray(y_lower, dtype=np.float32)

    mask = (x_unique >= x_min) & (x_unique <= x_max)
    x_unique = x_unique[mask]
    y_upper = y_upper[mask]
    y_lower = y_lower[mask]

    if len(x_unique) < 20:
        return None

    return x_unique, y_upper, y_lower


def airfoil_statistics(points_xy, le_x_threshold=0.10):
    """
    Compute airfoil shape statistics from extracted contour points.

    Returns dict with:
    - max_thickness
    - mean_thickness
    - x_max_thickness
    - max_camber_abs
    - mean_camber
    - x_max_camber_abs
    - le_thickness_mean
    - le_thickness_max
    - le_camber_mean
    """
    split = split_upper_lower(points_xy)
    if split is None:
        return None

    x, yu, yl = split

    thickness = yu - yl
    camber = 0.5 * (yu + yl)

    if len(x) < 5:
        return None

    max_thickness = float(np.max(thickness))
    mean_thickness = float(np.mean(thickness))
    x_max_thickness = float(x[np.argmax(thickness)])

    max_camber_abs = float(np.max(np.abs(camber)))
    mean_camber = float(np.mean(camber))
    x_max_camber_abs = float(x[np.argmax(np.abs(camber))])

    le_mask = x <= le_x_threshold
    if np.sum(le_mask) >= 3:
        le_thickness_mean = float(np.mean(thickness[le_mask]))
        le_thickness_max = float(np.max(thickness[le_mask]))
        le_camber_mean = float(np.mean(camber[le_mask]))
    else:
        le_thickness_mean = np.nan
        le_thickness_max = np.nan
        le_camber_mean = np.nan

    return {
        "max_thickness": max_thickness,
        "mean_thickness": mean_thickness,
        "x_max_thickness": x_max_thickness,
        "max_camber_abs": max_camber_abs,
        "mean_camber": mean_camber,
        "x_max_camber_abs": x_max_camber_abs,
        "le_thickness_mean": le_thickness_mean,
        "le_thickness_max": le_thickness_max,
        "le_camber_mean": le_camber_mean,
    }


def mean_stat(dict_list, key):
    vals = [d[key] for d in dict_list if key in d and np.isfinite(d[key])]
    if len(vals) == 0:
        return np.nan
    return float(np.mean(vals))


# ------------------------------------------------------------
# evaluation loop
# ------------------------------------------------------------

unet.eval()

# choose the same spec that matches your current SDF setup
spec = SDFGridSpec(H=32, W=32)

sdf_mse_sum = 0.0
sdf_mae_sum = 0.0

aoa_mae_sum = 0.0
aoa_rmse_sum = 0.0

n_gen = 0
geom_gen_list = []
geom_true_list = []

max_samples = 200   # set None if you want full test set

with torch.no_grad():
    for x_batch, c_batch, sdf_batch in test_loader:
        c_batch = c_batch.to(device).float()
        sdf_batch = sdf_batch.to(device).float()

        if max_samples is not None and n_gen >= max_samples:
            break

        x0_cond = sdf_batch
        alpha_true = c_batch[:, 3:4]

        gen_sdf, alpha_final = sampler.sample(
            model=unet,
            x0_cond=x0_cond,
            c=c_batch,
        )

        bs = c_batch.shape[0]

        if max_samples is not None and n_gen + bs > max_samples:
            keep = max_samples - n_gen
            gen_sdf = gen_sdf[:keep]
            alpha_final = alpha_final[:keep]
            sdf_batch = sdf_batch[:keep]
            alpha_true = alpha_true[:keep]
            bs = keep

        # -------------------------
        # SDF MSE / MAE
        # -------------------------
        sdf_mse_sum += F.mse_loss(gen_sdf, sdf_batch, reduction="sum").item()
        sdf_mae_sum += F.l1_loss(gen_sdf, sdf_batch, reduction="sum").item()

        # -------------------------
        # optional AoA metrics
        # -------------------------
        aoa_mae_sum += F.l1_loss(alpha_final.view(bs, 1), alpha_true, reduction="sum").item()
        aoa_rmse_sum += F.mse_loss(alpha_final.view(bs, 1), alpha_true, reduction="sum").item()

        # -------------------------
        # airfoil statistics
        # -------------------------
        gen_sdf_np = gen_sdf.detach().cpu().numpy()
        true_sdf_np = sdf_batch.detach().cpu().numpy()

        for i in range(bs):
            pts_gen = sdf_to_airfoil_points_xy(
                gen_sdf_np[i],
                spec=spec,
                level=0.0,
                min_points=20,
                upsample_factor=8,
                return_all_contours=False,
            )

            pts_true = sdf_to_airfoil_points_xy(
                true_sdf_np[i],
                spec=spec,
                level=0.0,
                min_points=20,
                upsample_factor=8,
                return_all_contours=False,
            )

            stats_gen = airfoil_statistics(pts_gen)
            stats_true = airfoil_statistics(pts_true)

            if stats_gen is not None:
                geom_gen_list.append(stats_gen)

            if stats_true is not None:
                geom_true_list.append(stats_true)

        n_gen += bs


# ------------------------------------------------------------
# final metrics
# ------------------------------------------------------------

num_sdf_values = n_gen * sdf_batch[0].numel()
num_aoa_values = n_gen

sdf_mse = sdf_mse_sum / num_sdf_values
sdf_mae = sdf_mae_sum / num_sdf_values

aoa_mae = aoa_mae_sum / num_aoa_values
aoa_rmse = (aoa_rmse_sum / num_aoa_values) ** 0.5


# ------------------------------------------------------------
# print results
# ------------------------------------------------------------

print("==================================================")
print("Block A — Reconstruction / Shape Evaluation")
print("==================================================")
print(f"Generated samples: {n_gen}")
print("--------------------------------------------------")
print(f"SDF MSE:  {sdf_mse:.6f}")
print(f"SDF MAE:  {sdf_mae:.6f}")
print("--------------------------------------------------")
print("airfoil statistics (generated vs true)")
print(f"max thickness:      {mean_stat(geom_gen_list, 'max_thickness'):.6f}   vs   {mean_stat(geom_true_list, 'max_thickness'):.6f}")
print(f"mean thickness:     {mean_stat(geom_gen_list, 'mean_thickness'):.6f}   vs   {mean_stat(geom_true_list, 'mean_thickness'):.6f}")
print(f"x max thickness:    {mean_stat(geom_gen_list, 'x_max_thickness'):.6f}   vs   {mean_stat(geom_true_list, 'x_max_thickness'):.6f}")
print(f"max camber abs:     {mean_stat(geom_gen_list, 'max_camber_abs'):.6f}   vs   {mean_stat(geom_true_list, 'max_camber_abs'):.6f}")
print(f"mean camber:        {mean_stat(geom_gen_list, 'mean_camber'):.6f}   vs   {mean_stat(geom_true_list, 'mean_camber'):.6f}")
print(f"x max camber abs:   {mean_stat(geom_gen_list, 'x_max_camber_abs'):.6f}   vs   {mean_stat(geom_true_list, 'x_max_camber_abs'):.6f}")
print(f"LE thickness mean:  {mean_stat(geom_gen_list, 'le_thickness_mean'):.6f}   vs   {mean_stat(geom_true_list, 'le_thickness_mean'):.6f}")
print(f"LE thickness max:   {mean_stat(geom_gen_list, 'le_thickness_max'):.6f}   vs   {mean_stat(geom_true_list, 'le_thickness_max'):.6f}")
print(f"LE camber mean:     {mean_stat(geom_gen_list, 'le_camber_mean'):.6f}   vs   {mean_stat(geom_true_list, 'le_camber_mean'):.6f}")
print("--------------------------------------------------")
print("optional conditioning metrics")
print(f"AoA MAE:  {aoa_mae:.6f}")
print(f"AoA RMSE: {aoa_rmse:.6f}")


# In[ ]:


import matplotlib.pyplot as plt
import numpy as np
import torch

from SDF import SDFGridSpec, sdf_to_airfoil_points_xy

# ------------------------------------------------------------
# reverse diffusion plot
# ------------------------------------------------------------

unet.eval()

spec = SDFGridSpec(H=32, W=32)

# take one sample from test loader
x_batch, c_batch, sdf_batch = next(iter(test_loader))
c_batch = c_batch[:1].to(device).float()
sdf_batch = sdf_batch[:1].to(device).float()

snapshot_steps = (999, 799, 599, 399, 199, 0)

with torch.no_grad():
    gen_sdf, alpha_final, snapshots = sampler.sample(
        model=unet,
        x0_cond=sdf_batch,
        c=c_batch,
        snapshot_steps=snapshot_steps,
        return_snapshots=True,
    )

ncols = 1 + len(snapshot_steps)   # first column = true target
fig, ax = plt.subplots(2, ncols, figsize=(3 * ncols, 6))

# ------------------------------------------------------------
# first column: true SDF and true contour
# ------------------------------------------------------------

true_sdf_img = sdf_batch[0, 0].detach().cpu().numpy()

im0 = ax[0, 0].imshow(true_sdf_img, cmap="plasma", origin="lower")
ax[0, 0].set_title("true SDF")
ax[0, 0].axis("off")
plt.colorbar(im0, ax=ax[0, 0], location="left")

true_pts = sdf_to_airfoil_points_xy(
    true_sdf_img,
    spec=spec,
    level=0.0,
    min_points=20,
    upsample_factor=8,
    return_all_contours=False,
)

ax[1, 0].axis("equal")
ax[1, 0].axis("off")
ax[1, 0].set_title("true airfoil")

if true_pts is not None:
    ax[1, 0].plot(true_pts[0], true_pts[1], ".", markersize=1.5)

# ------------------------------------------------------------
# reverse diffusion snapshots
# ------------------------------------------------------------

for i, step in enumerate(snapshot_steps, start=1):
    sdf_img = snapshots[step]["x"][0, 0].detach().cpu().numpy()

    im = ax[0, i].imshow(sdf_img, cmap="plasma", origin="lower")
    ax[0, i].set_title(f"reverse t={step}")
    ax[0, i].axis("off")

    pts = sdf_to_airfoil_points_xy(
        sdf_img,
        spec=spec,
        level=0.0,
        min_points=20,
        upsample_factor=8,
        return_all_contours=False,
    )

    ax[1, i].axis("equal")
    ax[1, i].axis("off")
    ax[1, i].set_title("extracted contour")

    if pts is not None:
        ax[1, i].plot(pts[0], pts[1], ".", markersize=1.5)

plt.tight_layout()
plt.show()

