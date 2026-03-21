# main_SDF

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


# Import SDF_AE
SDF_FILE = "SDF_AE.py"

assert os.path.exists(SDF_FILE), f"Nicht gefunden: {SDF_FILE}"
SDF_DIR = os.path.dirname(os.path.abspath(SDF_FILE))
if SDF_DIR not in sys.path:
    sys.path.insert(0, SDF_DIR)

SDF = importlib.import_module("SDF_AE")
print("Loaded from Path:", SDF.__file__)

SDFGridSpec = SDF.SDFGridSpec
batch_airfoils_to_sdf = SDF.batch_airfoils_to_sdf
SDFAutoencoder = SDF.SDFAutoencoder


# Import UNet and Sampler
SRC_DIR = "/Users/pierrickdeboer/Desktop/Bachelor Thesis/AIAA_Diffusion-main/src"
assert os.path.isdir(SRC_DIR), f"Nicht gefunden: {SRC_DIR}"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from ddm.unets import Unet_AoAInit
from ddm.samplers import BaselineSampler_AoA


# Load dataset
DATA_DIR = "/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data"

df_train, df_test, df_val = pd.read_pickle(os.path.join(DATA_DIR, "train_test_val.pkl"))
airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(
    os.path.join(DATA_DIR, "train_test_val_airfoils.pkl")
)

condition_cols = ["mach", "reynolds", "cl_target", "alpha"]

# Airfoil coordinates
x_train = torch.from_numpy(np.asarray(airfoils_train)).float()
x_val = torch.from_numpy(np.asarray(airfoils_val)).float()

# Conditions
c_train = torch.from_numpy(df_train[condition_cols].values).float()
c_val = torch.from_numpy(df_val[condition_cols].values).float()

print("we have 19891 measurements where each airfoil is described by 192 points")
print(x_train.shape, c_train.shape, x_val.shape, c_val.shape)


# Convert airfoils to SDF
import hashlib, json

H = 16
W = 16
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10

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

spec_dict = dict(
    H=H, W=W, clamp=CLAMP,
    x_min=float(spec.x_min), x_max=float(spec.x_max),
    y_min=float(spec.y_min), y_max=float(spec.y_max)
)

spec_key = hashlib.md5(
    json.dumps(spec_dict, sort_keys=True).encode("utf-8")
).hexdigest()[:10]

cache_train = f"sdf_train_{H}x{W}_cl{CLAMP}_{spec_key}.npy"
cache_val = f"sdf_val_{H}x{W}_cl{CLAMP}_{spec_key}.npy"

print("SDF spec:", spec_dict)
print("Cache files:", cache_train, cache_val)

if os.path.exists(cache_train) and os.path.exists(cache_val):
    sdf_train_np = np.load(cache_train)
    sdf_val_np = np.load(cache_val)
else:
    sdf_train_np = batch_airfoils_to_sdf(x_train.numpy(), spec, verbose=True)
    sdf_val_np = batch_airfoils_to_sdf(x_val.numpy(), spec, verbose=True)

    np.save(cache_train, sdf_train_np)
    np.save(cache_val, sdf_val_np)

print("sdf_train:", sdf_train_np.shape)
print("sdf_val:", sdf_val_np.shape)


# DataLoaders
sdf_train = torch.from_numpy(sdf_train_np).float()
sdf_val = torch.from_numpy(sdf_val_np).float()

train_loader = DataLoader(
    TensorDataset(x_train, c_train, sdf_train),
    batch_size=32,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    TensorDataset(x_val, c_val, sdf_val),
    batch_size=32,
    shuffle=False
)


# SDF Autoencoder
sdf_model = SDFAutoencoder(
    H=16,
    W=16,
    latent_img_dim=64,
    bottleneck_dim=3,
    compress_latent=True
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
    snapshot_epochs=[1,20,40,60,80],
)


# Diffusion model
N_dim = 32
T = 1000

from unets_new import SimpleUNetAoAInit
import sampler_new
import importlib
importlib.reload(sampler_new)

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

print(hasattr(sampler, "sample_with_snapshots"))


# Optimizer
opt = torch.optim.Adam(unet.parameters(), lr=1e-4)


# Training loop
num_epochs = 100

for epoch in range(1, num_epochs+1):

    print(f"Epoch {epoch:03d}")
    start_time = time.time()

    unet.train()
    sdf_model.eval()

    for x_batch, c_batch, sdf_batch in train_loader:

        c_batch = c_batch.to(device).float()
        sdf_batch = sdf_batch.to(device).float()

        with torch.no_grad():
            latent_0 = sdf_model.encode_sdf(sdf_batch)
            x_0 = latent_0.unsqueeze(-1).repeat(1,1,N_dim)

        alpha_0 = c_batch[:,3:4]

        bs = c_batch.shape[0]
        t = torch.randint(0,T,(bs,),device=device).long()

        x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0,t)
        alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0,t)

        x_noise_pred, alpha_noise_pred = unet(
            x_noisy, alpha_noisy, c_batch, x_0, t
        )

        total_loss, loss_x, loss_alpha = sampler.loss(
            x_noise=x_noise,
            x_noise_pred=x_noise_pred,
            alpha_noise=alpha_noise,
            alpha_noise_pred=alpha_noise_pred,
            weight_x=1.0,
            weight_alpha=0.25,
            return_components=True
        )

        opt.zero_grad()
        total_loss.backward()
        opt.step()

    print("Epoch finished in", round(time.time()-start_time,2),"seconds")


# Visualization
@torch.no_grad()
def plot_modelA_qualitative_samples(
    unet,
    sampler,
    sdf_model,
    c_val,
    sdf_val,
    device,
    N_dim=32,
    sample_indices=(10,111,222),
    seed=0,
):

    torch.manual_seed(seed)

    fig, axes = plt.subplots(len(sample_indices),2,figsize=(8,3*len(sample_indices)))

    for row, idx in enumerate(sample_indices):

        c_vis = c_val[idx:idx+1].to(device)
        sdf_vis = sdf_val[idx:idx+1].to(device)

        latent_0 = sdf_model.encode_sdf(sdf_vis)
        x0_cond = latent_0.unsqueeze(-1).repeat(1,1,N_dim)

        x_final, alpha_final = sampler.sample(
            model=unet,
            x0_cond=x0_cond,
            c=c_vis,
            alpha_start=None,
            return_snapshots=False
        )

        latent_vec = x_final.mean(dim=-1)

        recon_sdf, _, _ = sdf_model.decode_z(latent_vec)

        gen_sdf = recon_sdf[0,0].cpu().numpy()
        gt_sdf = sdf_vis[0,0].cpu().numpy()

        H,W = gen_sdf.shape

        xs = np.linspace(-0.05,1.05,W)
        ys = np.linspace(-0.2,0.25,H)

        X,Y = np.meshgrid(xs,ys)

        axes[row,0].contour(X,Y,gt_sdf,levels=[0],colors="black")
        axes[row,1].contour(X,Y,gen_sdf,levels=[0],colors="black")

    plt.tight_layout()
    plt.show()
