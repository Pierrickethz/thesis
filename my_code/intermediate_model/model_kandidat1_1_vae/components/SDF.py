from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.ndimage import zoom

try:
    from skimage.measure import find_contours as _skimage_find_contours
except Exception:
    _skimage_find_contours = None

"""The functions `airfoil_to_sdf` and `batch_airfoils_to_sdf` convert airfoil coordinate representations into
Signed Distance Fields (SDFs), which are used as the input representation for the SDF autoencoder.
An airfoil is originally given as a set of coordinates with shape (2, P), representing the x and y
positions of P points along the airfoil contour. The function `airfoil_to_sdf` takes one such airfoil
and a grid specification (`SDFGridSpec`) defining the spatial bounds and resolution of a 2D grid
(H × W). For every grid point within these bounds, the function computes the minimum Euclidean
distance to the airfoil contour. The distance is assigned a sign: positive values correspond to
points outside the airfoil and negative values correspond to points inside the airfoil. The resulting
values are optionally clamped to a fixed range to stabilize training. This produces a 2D matrix
representing the signed distance field of the airfoil. The function `batch_airfoils_to_sdf` simply
applies this transformation to a batch of airfoils with shape (N, 2, P), returning an array of SDF
grids with shape (N, H, W). These SDF grids can be interpreted similarly to images and are used as
the input and target for the SDF autoencoder. During reconstruction, the airfoil contour can be
recovered from the predicted SDF by extracting the zero level-set (distance = 0), which corresponds
to the airfoil boundary.

   ______
__/      \__     -------->  + + + + + +
                            + + 0 0 + +
from a Airfoil     to       + 0 - - 0 +     a SDF Grid 32x32
                            + + 0 0 + +
                            + + + + + +

"""

def _min_dist_points_to_segments(points_xy: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
    p = points_xy[:, None, :]
    a = seg_a[None, :, :]
    b = seg_b[None, :, :]
    ab = b - a
    ap = p - a

    ab2 = (ab ** 2).sum(axis=-1)
    ab2 = np.maximum(ab2, 1e-12)

    t = (ap * ab).sum(axis=-1) / ab2
    t = np.clip(t, 0.0, 1.0)

    proj = a + t[..., None] * ab
    d2 = ((p - proj) ** 2).sum(axis=-1)
    return np.sqrt(d2.min(axis=1))


def _points_in_polygon(points_xy: np.ndarray, poly_xy: np.ndarray) -> np.ndarray:
    x = points_xy[:, 0]
    y = points_xy[:, 1]
    poly_x = poly_xy[:, 0]
    poly_y = poly_xy[:, 1]
    n = len(poly_xy)
    inside = np.zeros(len(points_xy), dtype=bool)

    j = n - 1
    for i in range(n):
        yi = poly_y[i]
        yj = poly_y[j]
        xi = poly_x[i]
        xj = poly_x[j]
        intersects = ((yi > y) != (yj > y)) & (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
        )
        inside ^= intersects
        j = i
    return inside


def _near_zero_contour_fallback(sdf_hi: np.ndarray, level: float, min_points: int):
    near = np.argwhere(np.abs(sdf_hi - level) <= max(1e-3, 0.05 * np.std(sdf_hi)))
    if near.shape[0] < min_points:
        return []

    rows = near[:, 0].astype(np.float32)
    cols = near[:, 1].astype(np.float32)
    center_row = rows.mean()
    center_col = cols.mean()
    angles = np.arctan2(rows - center_row, cols - center_col)
    order = np.argsort(angles)
    contour = np.stack([rows[order], cols[order]], axis=1)
    return [contour]


def _make_activation(name: str):
    name = str(name).lower()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "leaky_relu":
        return nn.LeakyReLU(0.2, inplace=False)
    raise ValueError(f"Unsupported activation: {name}")


def _make_norm(name: str, channels: int):
    name = str(name).lower()
    if name == "none":
        return None
    if name == "batch":
        return nn.BatchNorm2d(channels)
    if name == "group":
        num_groups = min(8, channels)
        while channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels)
    raise ValueError(f"Unsupported norm: {name}")


def _build_conv_block(
    in_channels: int,
    out_channels: int,
    *,
    activation: str,
    norm_type: str,
    dropout: float = 0.0,
    kernel_size: int = 3,
    padding: int = 1,
):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)]
    norm = _make_norm(norm_type, out_channels)
    if norm is not None:
        layers.append(norm)
    layers.append(_make_activation(activation))
    if dropout and dropout > 0.0:
        layers.append(nn.Dropout2d(float(dropout)))
    return layers


def _elementwise_loss(pred: torch.Tensor, target: torch.Tensor, loss_type: str) -> torch.Tensor:
    loss_type = str(loss_type).lower()
    if loss_type == "mse":
        return (pred - target) ** 2
    if loss_type == "l1":
        return (pred - target).abs()
    if loss_type == "mse_l1":
        diff = pred - target
        return 0.5 * (diff ** 2) + 0.5 * diff.abs()
    raise ValueError(f"Unsupported loss_type: {loss_type}")


@dataclass
class SDFGridSpec:
    H: int = 32
    W: int = 32
    x_min: float = -0.05
    x_max: float = 1.05
    y_min: float = -0.20
    y_max: float = 0.25
    clamp: float = 0.10

#convert (x,y) -> SDF grid
def airfoil_to_sdf(airfoil_xy: np.ndarray, spec: SDFGridSpec = SDFGridSpec()) -> np.ndarray:
    if airfoil_xy.ndim != 2 or airfoil_xy.shape[0] != 2:
        raise ValueError(f"Expected airfoil_xy with shape [2,P], got {airfoil_xy.shape}")
    x = airfoil_xy[0].astype(np.float64)
    y = airfoil_xy[1].astype(np.float64)
    poly = np.stack([x, y], axis=1)

    seg_a = poly
    seg_b = np.roll(poly, shift=-1, axis=0)

    xs = np.linspace(spec.x_min, spec.x_max, spec.W, dtype=np.float64)
    ys = np.linspace(spec.y_min, spec.y_max, spec.H, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.reshape(-1), Y.reshape(-1)], axis=1)

    d = _min_dist_points_to_segments(pts, seg_a, seg_b)

    inside = _points_in_polygon(pts, poly)
    sdf = d.copy()
    sdf[inside] *= -1.0

    if spec.clamp is not None and spec.clamp > 0:
        sdf = np.clip(sdf, -spec.clamp, spec.clamp)

    sdf = sdf.reshape(spec.H, spec.W).astype(np.float32)
    return sdf[None, :, :]

#convert batch of airfoils (N,x,y) -> batch of SDF grids 
def batch_airfoils_to_sdf(airfoils: np.ndarray, spec: SDFGridSpec = SDFGridSpec(), verbose: bool = False) -> np.ndarray:
    airfoils = np.asarray(airfoils)
    if airfoils.ndim != 3 or airfoils.shape[1] != 2:
        raise ValueError(f"Expected airfoils with shape [N,2,P], got {airfoils.shape}")
    out = np.empty((airfoils.shape[0], 1, spec.H, spec.W), dtype=np.float32)
    for i in range(airfoils.shape[0]):
        out[i] = airfoil_to_sdf(airfoils[i], spec)
        if verbose and (i == 0 or (i + 1) % 1000 == 0):
            print(f"SDF: {i+1}/{airfoils.shape[0]}")
    return out

def sdf_to_airfoil_points_xy(
    sdf: np.ndarray,
    spec,
    level: float = 0.0,
    min_points: int = 10,
    upsample_factor: int = 8,
    return_all_contours: bool = False,
):
    """
    Convert one coarse SDF grid into boundary points in physical (x,y).

    Strategy:
    - optionally upsample the SDF first
    - extract zero level-set with marching squares
    - return points only (not connected line)

    Input:
        sdf: [H,W] or [1,H,W]
    Output:
        points_xy: [2,P] or None
    """
    

    sdf = np.asarray(sdf, dtype=np.float32)

    if sdf.ndim == 3:
        if sdf.shape[0] != 1:
            raise ValueError("Expected [1,H,W] or [H,W]")
        sdf = sdf[0]

    if sdf.ndim != 2:
        raise ValueError("Expected [H,W] or [1,H,W]")

    H, W = sdf.shape

    # Upsample first -> much nicer contour extraction for 16x16 SDFs
    if upsample_factor is not None and upsample_factor > 1:
        sdf_hi = zoom(sdf, zoom=upsample_factor, order=3)
    else:
        sdf_hi = sdf

    Hh, Wh = sdf_hi.shape

    if _skimage_find_contours is not None:
        contours = _skimage_find_contours(sdf_hi, level=level)
    else:
        contours = _near_zero_contour_fallback(sdf_hi, level=level, min_points=min_points)
    contours = [c for c in contours if len(c) >= min_points]

    if len(contours) == 0:
        return None

    if return_all_contours:
        pts = np.concatenate(contours, axis=0)
    else:
        pts = max(contours, key=len)

    rows = pts[:, 0]
    cols = pts[:, 1]

    xs = spec.x_min + (cols / (Wh - 1)) * (spec.x_max - spec.x_min)
    ys = spec.y_min + (rows / (Hh - 1)) * (spec.y_max - spec.y_min)

    return np.stack([xs, ys], axis=0).astype(np.float32)

class SDFAutoencoder(nn.Module):
    """
    CNN Autoencoder on SDF images with optional 3D bottleneck.
    H and W must be divisible by 8 because of 3x MaxPool2d(2).
    """

    def __init__(
        self,
        H: int = 32,
        W: int = 32,
        latent_img_dim: int = 64,
        bottleneck_dim: int = 3,
        channels: Tuple[int, int, int] = (16, 32, 64),
        compress_latent: bool = True,
    ):
        super().__init__()
        self.H = int(H)
        self.W = int(W)
        if self.H % 8 != 0 or self.W % 8 != 0:
            raise ValueError(f"H and W must be divisible by 8. Got H={self.H}, W={self.W}")

        self.hb = self.H // 8
        self.wb = self.W // 8
        if self.hb < 1 or self.wb < 1:
            raise ValueError(f"Grid too small. Need H,W >= 8. Got H={self.H}, W={self.W}")

        self.latent_img_dim = int(latent_img_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.compress_latent = bool(compress_latent)

        c1, c2, c3 = channels

        #sdf grid -> latent vector
        self.enc = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.GELU(),
            nn.Conv2d(c1, c1, 3, padding=1), nn.GELU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c1, c2, 3, padding=1), nn.GELU(),
            nn.Conv2d(c2, c2, 3, padding=1), nn.GELU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c2, c3, 3, padding=1), nn.GELU(),
            nn.Conv2d(c3, c3, 3, padding=1), nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.enc_fc = nn.Linear(c3 * self.hb * self.wb, self.latent_img_dim)

        if self.compress_latent:
            hid = max(16, self.latent_img_dim // 2)
            self.compress = nn.Sequential(nn.Linear(self.latent_img_dim, hid), nn.GELU(), nn.Linear(hid, self.bottleneck_dim))
            self.expand = nn.Sequential(nn.Linear(self.bottleneck_dim, hid), nn.GELU(), nn.Linear(hid, self.latent_img_dim))
        else:
            self.compress = None
            self.expand = None

        # latent vector -> sdf grid
        self.dec_fc = nn.Linear(self.latent_img_dim, c3 * self.hb * self.wb)

        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c3, c2, 3, padding=1), nn.GELU(),
            nn.Conv2d(c2, c2, 3, padding=1), nn.GELU(),

            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c2, c1, 3, padding=1), nn.GELU(),
            nn.Conv2d(c1, c1, 3, padding=1), nn.GELU(),

            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c1, c1, 3, padding=1), nn.GELU(),
            nn.Conv2d(c1, 1, 3, padding=1),
        )

    """`encode_sdf` task: SDF Grid    --encoder-->   Flatten Latent Vector z
        `decode_z`  task: Flatten Latent Vector z   -- decoder -->   SDF Grid
    """    

    def encode_sdf_full(self, sdf: torch.Tensor) -> torch.Tensor:
        if sdf.ndim != 4 or sdf.shape[1] != 1:
            raise ValueError(f"Expected sdf with shape [B,1,H,W], got {tuple(sdf.shape)}")
        h = self.enc(sdf)
        h = h.flatten(start_dim=1)
        return self.enc_fc(h)

    def encode_sdf(self, sdf: torch.Tensor) -> torch.Tensor:
        z_img = self.encode_sdf_full(sdf)
        if self.compress_latent:
            return self.compress(z_img)
        return z_img

    def decode_z(self, z: torch.Tensor, **kwargs):
        if z.ndim != 2:
            raise ValueError("z must be [B,D]")

        if self.compress_latent and z.shape[1] == self.bottleneck_dim:
            z_img = self.expand(z)
        else:
            z_img = z

        h = self.dec_fc(z_img).view(z_img.shape[0], -1, self.hb, self.wb)
        out = self.dec(h)
        pv = torch.empty((z.shape[0], 0), device=z.device, dtype=z.dtype)
        intvls = torch.empty((z.shape[0], 0), device=z.device, dtype=z.dtype)
        return out, pv, intvls

    def forward(self, sdf: torch.Tensor):
        z = self.encode_sdf(sdf)
        recon, pv, intvls = self.decode_z(z)
        cp = torch.empty((sdf.shape[0], 0), device=sdf.device, dtype=sdf.dtype)
        w = torch.empty((sdf.shape[0], 0), device=sdf.device, dtype=sdf.dtype)
        return recon, pv, intvls, cp, w

    def encode(self, x: torch.Tensor, *, sdf_spec: Optional[SDFGridSpec] = None) -> torch.Tensor:
        if x.ndim == 4:
            return self.encode_sdf(x)
        if x.ndim == 3:
            if sdf_spec is None:
                sdf_spec = SDFGridSpec(H=self.H, W=self.W)
            x_np = x.detach().cpu().numpy()
            sdf_np = batch_airfoils_to_sdf(x_np, sdf_spec, verbose=False)
            sdf = torch.from_numpy(sdf_np).to(x.device, dtype=x.dtype)
            return self.encode_sdf(sdf)
        raise ValueError("encode expects [B,2,P] coords or [B,1,H,W] sdf")

    @staticmethod
    def reconstruction_loss(
        recon: torch.Tensor,
        target: torch.Tensor,
        near_zero_threshold: float = 0.015,
        near_zero_weight: float = 0.0,
    ):
        base_loss = F.mse_loss(recon, target)

        # Emphasize the narrow band around the zero level-set where thin structures live.
        near_zero_mask = (target.abs() <= near_zero_threshold).float()
        if near_zero_mask.sum() > 0:
            near_zero_loss = ((recon - target) ** 2 * near_zero_mask).sum() / near_zero_mask.sum()
        else:
            near_zero_loss = torch.zeros((), device=target.device, dtype=target.dtype)

        total_loss = base_loss + near_zero_weight * near_zero_loss
        return total_loss, base_loss, near_zero_loss

    """Learns the mapping that reconstruct the input SDF vom compressed / Flatten latent representation to the original SDF Grid
this we achive by: 1. Encoding the input SDF grid into a latent vector `z` using the encoder part of the network.
2. Decoding the latent vector `z` back into a reconstructed SDF grid using the decoder part of the network.
3. Computing the loss as the mean squared error (MSE) between the reconstructed SDF
4. minimizing this loss using an optimizer (e.g., Adam) to update the weights of the autoencoder network. 
The training loop iterates over multiple epochs, and in each epoch, it processes the training data in batches. 
Optionally, it can also evaluate the model on a validation set to monitor performance and prevent overfitting. 
The best model state (with the lowest validation loss) is saved and loaded at the end of training.
5. After training, the autoencoder should be able to take an SDF grid as input, encode it into a latent vector, and decode it back to a reconstructed SDF 
"""

    @staticmethod
    def train_model(
        model: "SDFAutoencoder", 
        sdf_train_np: np.ndarray, #SDF grid of shape [amount of airfoils,1,H,W] for training
        sdf_val_np: Optional[np.ndarray] = None,
        epochs: int = 80,
        batch_size: int = 64, #amount of airfoils we use in each training step
        lr: float = 1e-3,
        device: str = "cpu",
        grad_clip: float = 1.0,
        verbose_every: int = 10,
        snapshot_epochs=None, #store intermediate model states at these epochs
        near_zero_threshold: float = 0.015,
        near_zero_weight: float = 0.0,
    ):
        from torch.utils.data import DataLoader, TensorDataset

        model = model.to(device)
        x_train = torch.from_numpy(np.asarray(sdf_train_np)).float()
        train_loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True, drop_last=False) #split into batches for training

        if sdf_val_np is not None:
            x_val = torch.from_numpy(np.asarray(sdf_val_np)).float()
            val_loader = DataLoader(TensorDataset(x_val), batch_size=batch_size, shuffle=False, drop_last=False)
        else:
            val_loader = None

        opt = torch.optim.Adam(model.parameters(), lr=lr)
        hist_train, hist_val = [], []
        hist_train_base, hist_train_near = [], []
        hist_val_base, hist_val_near = [], []
        best_val = float("inf")
        best_state = None
        snapshots = {}

        for ep in range(1, epochs + 1):
            model.train() #AE is in training mode 
            tr = 0.0
            tr_base = 0.0
            tr_near = 0.0
            for (xb,) in train_loader:
                xb = xb.to(device)
                recon, _, _, _, _ = model(xb) #calles the forward function of the model which encodes and decodes the input SDF grid
                loss, base_loss, near_zero_loss = model.reconstruction_loss(
                    recon,
                    xb,
                    near_zero_threshold=near_zero_threshold,
                    near_zero_weight=near_zero_weight,
                )

                opt.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

                tr += float(loss.detach().cpu().item())
                tr_base += float(base_loss.detach().cpu().item())
                tr_near += float(near_zero_loss.detach().cpu().item())
            tr /= max(1, len(train_loader))
            tr_base /= max(1, len(train_loader))
            tr_near /= max(1, len(train_loader))
            hist_train.append(tr)
            hist_train_base.append(tr_base)
            hist_train_near.append(tr_near)

            if val_loader is not None:
                model.eval()
                va = 0.0
                va_base = 0.0
                va_near = 0.0
                with torch.no_grad():
                    for (xb,) in val_loader:
                        xb = xb.to(device)
                        recon, _, _, _, _ = model(xb)
                        loss, base_loss, near_zero_loss = model.reconstruction_loss(
                            recon,
                            xb,
                            near_zero_threshold=near_zero_threshold,
                            near_zero_weight=near_zero_weight,
                        )
                        va += float(loss.detach().cpu().item())
                        va_base += float(base_loss.detach().cpu().item())
                        va_near += float(near_zero_loss.detach().cpu().item())
                va /= max(1, len(val_loader))
                va_base /= max(1, len(val_loader))
                va_near /= max(1, len(val_loader))
                hist_val.append(va)
                hist_val_base.append(va_base)
                hist_val_near.append(va_near)

                if va < best_val:
                    best_val = va
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if verbose_every and (ep == 1 or ep % verbose_every == 0):
                if val_loader is None:
                    print(
                        f"Epoch {ep:4d} | train {tr:.6e} | "
                        f"base {tr_base:.6e} | near0 {tr_near:.6e}"
                    )
                else:
                    print(
                        f"Epoch {ep:4d} | train {tr:.6e} | val {hist_val[-1]:.6e} | "
                        f"base {hist_val_base[-1]:.6e} | near0 {hist_val_near[-1]:.6e}"
                    )
            if snapshot_epochs and ep in snapshot_epochs:
                snapshots[ep] = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        return model, {
            "train": hist_train,
            "val": hist_val,
            "train_base": hist_train_base,
            "train_near_zero": hist_train_near,
            "val_base": hist_val_base,
            "val_near_zero": hist_val_near,
            "near_zero_threshold": near_zero_threshold,
            "near_zero_weight": near_zero_weight,
        },snapshots





def sdf_validity_rate(sdf_batch: torch.Tensor):
    """Returns fraction of SDFs that contain both negative and positive values."""
    sdf_min = sdf_batch.amin(dim=tuple(range(1, sdf_batch.ndim)))
    sdf_max = sdf_batch.amax(dim=tuple(range(1, sdf_batch.ndim)))
    valid = (sdf_min < 0.0) & (sdf_max > 0.0)
    return valid.float().mean().item(), valid


class SpatialSDFAutoencoder(nn.Module):
    """
    Spatial SDF autoencoder that keeps a geometric latent grid instead of flattening
    the representation into a tiny global vector.
    """

    def __init__(
        self,
        H: int = 64,
        W: int = 64,
        latent_channels: int = 4,
        latent_h: int = 16,
        latent_w: int = 16,
        channels: Tuple[int, int, int] = (16, 32, 64),
        activation: str = "gelu",
        norm_type: str = "none",
        dropout: float = 0.0,
        upsample_mode: str = "nearest",
    ):
        super().__init__()
        self.H = int(H)
        self.W = int(W)
        self.latent_channels = int(latent_channels)
        self.latent_h = int(latent_h)
        self.latent_w = int(latent_w)

        if self.H // 4 != self.latent_h or self.W // 4 != self.latent_w:
            raise ValueError(
                f"Expected latent size to match 2x downsampling: got H={self.H}, W={self.W}, "
                f"latent={self.latent_h}x{self.latent_w}"
            )

        c1, c2, c3 = channels
        self.activation = str(activation)
        self.norm_type = str(norm_type)
        self.dropout = float(dropout)
        self.upsample_mode = str(upsample_mode)

        self.enc = nn.Sequential(
            *_build_conv_block(1, c1, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            *_build_conv_block(c1, c1, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            nn.MaxPool2d(2),
            *_build_conv_block(c1, c2, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            *_build_conv_block(c2, c2, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            nn.MaxPool2d(2),
            *_build_conv_block(c2, c3, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            nn.Conv2d(c3, self.latent_channels, kernel_size=1),
        )

        upsample_kwargs = {"scale_factor": 2, "mode": self.upsample_mode}
        if self.upsample_mode in {"bilinear", "bicubic"}:
            upsample_kwargs["align_corners"] = False

        self.dec = nn.Sequential(
            *_build_conv_block(self.latent_channels, c3, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            *_build_conv_block(c3, c3, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            nn.Upsample(**upsample_kwargs),
            *_build_conv_block(c3, c2, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            *_build_conv_block(c2, c2, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            nn.Upsample(**upsample_kwargs),
            *_build_conv_block(c2, c1, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            *_build_conv_block(c1, c1, activation=self.activation, norm_type=self.norm_type, dropout=self.dropout),
            nn.Conv2d(c1, 1, kernel_size=3, padding=1),
        )

    def encode_sdf_full(self, sdf: torch.Tensor) -> torch.Tensor:
        if sdf.ndim != 4 or sdf.shape[1] != 1:
            raise ValueError(f"Expected sdf with shape [B,1,H,W], got {tuple(sdf.shape)}")
        return self.enc(sdf)

    def encode_sdf(self, sdf: torch.Tensor) -> torch.Tensor:
        return self.encode_sdf_full(sdf)

    def decode_z(self, z: torch.Tensor, **kwargs):
        if z.ndim != 4:
            raise ValueError(f"z must be [B,C,H,W], got {tuple(z.shape)}")
        out = self.dec(z)
        pv = torch.empty((z.shape[0], 0), device=z.device, dtype=z.dtype)
        intvls = torch.empty((z.shape[0], 0), device=z.device, dtype=z.dtype)
        return out, pv, intvls

    def forward(self, sdf: torch.Tensor):
        z = self.encode_sdf(sdf)
        recon, pv, intvls = self.decode_z(z)
        cp = torch.empty((sdf.shape[0], 0), device=sdf.device, dtype=sdf.dtype)
        w = torch.empty((sdf.shape[0], 0), device=sdf.device, dtype=sdf.dtype)
        return recon, pv, intvls, cp, w

    def encode(self, x: torch.Tensor, *, sdf_spec: Optional[SDFGridSpec] = None) -> torch.Tensor:
        if x.ndim == 4:
            return self.encode_sdf(x)
        if x.ndim == 3:
            if sdf_spec is None:
                sdf_spec = SDFGridSpec(H=self.H, W=self.W)
            x_np = x.detach().cpu().numpy()
            sdf_np = batch_airfoils_to_sdf(x_np, sdf_spec, verbose=False)
            sdf = torch.from_numpy(sdf_np).to(x.device, dtype=x.dtype)
            return self.encode_sdf(sdf)
        raise ValueError("encode expects [B,2,P] coords or [B,1,H,W] sdf")

    @staticmethod
    def reconstruction_loss(
        recon: torch.Tensor,
        target: torch.Tensor,
        near_zero_threshold: float = 0.015,
        near_zero_weight: float = 0.0,
        loss_type: str = "mse",
        near_zero_loss_type: str = "mse",
    ):
        base_loss = _elementwise_loss(recon, target, loss_type=loss_type).mean()
        near_zero_mask = (target.abs() <= near_zero_threshold).float()
        if near_zero_mask.sum() > 0:
            near_zero_map = _elementwise_loss(recon, target, loss_type=near_zero_loss_type)
            near_zero_loss = (near_zero_map * near_zero_mask).sum() / near_zero_mask.sum()
        else:
            near_zero_loss = torch.zeros((), device=target.device, dtype=target.dtype)
        total_loss = base_loss + near_zero_weight * near_zero_loss
        return total_loss, base_loss, near_zero_loss

    @staticmethod
    def train_model(
        model: "SpatialSDFAutoencoder",
        sdf_train_np: np.ndarray,
        sdf_val_np: Optional[np.ndarray] = None,
        epochs: int = 80,
        batch_size: int = 64,
        lr: float = 1e-3,
        device: str = "cpu",
        grad_clip: float = 1.0,
        verbose_every: int = 10,
        near_zero_threshold: float = 0.015,
        near_zero_weight: float = 0.0,
        weight_decay: float = 0.0,
        loss_type: str = "mse",
        near_zero_loss_type: str = "mse",
        scheduler_type: str = "none",
        scheduler_patience: int = 10,
        scheduler_factor: float = 0.5,
        early_stopping_patience: Optional[int] = None,
        min_delta: float = 0.0,
    ):
        from torch.utils.data import DataLoader, TensorDataset

        model = model.to(device)
        x_train = torch.from_numpy(np.asarray(sdf_train_np)).float()
        train_loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True, drop_last=False)

        if sdf_val_np is not None:
            x_val = torch.from_numpy(np.asarray(sdf_val_np)).float()
            val_loader = DataLoader(TensorDataset(x_val), batch_size=batch_size, shuffle=False, drop_last=False)
        else:
            val_loader = None

        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = None
        if str(scheduler_type).lower() == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                mode="min",
                factor=float(scheduler_factor),
                patience=int(scheduler_patience),
            )
        elif str(scheduler_type).lower() == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        history = {
            "train": [],
            "val": [],
            "train_base": [],
            "train_near_zero": [],
            "val_base": [],
            "val_near_zero": [],
            "lr": [],
        }
        best_val = float("inf")
        best_state = None
        stale_epochs = 0

        for ep in range(1, epochs + 1):
            model.train()
            tr = 0.0
            tr_base = 0.0
            tr_near = 0.0
            n_train = 0

            for (xb,) in train_loader:
                xb = xb.to(device)
                recon, _, _, _, _ = model(xb)
                loss, base_loss, near_zero_loss = model.reconstruction_loss(
                    recon,
                    xb,
                    near_zero_threshold=near_zero_threshold,
                    near_zero_weight=near_zero_weight,
                    loss_type=loss_type,
                    near_zero_loss_type=near_zero_loss_type,
                )
                opt.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

                bs = int(xb.shape[0])
                tr += float(loss.detach().cpu().item()) * bs
                tr_base += float(base_loss.detach().cpu().item()) * bs
                tr_near += float(near_zero_loss.detach().cpu().item()) * bs
                n_train += bs

            history["train"].append(tr / max(1, n_train))
            history["train_base"].append(tr_base / max(1, n_train))
            history["train_near_zero"].append(tr_near / max(1, n_train))
            history["lr"].append(float(opt.param_groups[0]["lr"]))

            if val_loader is None:
                history["val"].append(float("nan"))
                history["val_base"].append(float("nan"))
                history["val_near_zero"].append(float("nan"))
                if scheduler is not None and str(scheduler_type).lower() == "cosine":
                    scheduler.step()
                continue

            model.eval()
            va = 0.0
            va_base = 0.0
            va_near = 0.0
            n_val = 0
            with torch.no_grad():
                for (xb,) in val_loader:
                    xb = xb.to(device)
                    recon, _, _, _, _ = model(xb)
                    loss, base_loss, near_zero_loss = model.reconstruction_loss(
                        recon,
                        xb,
                        near_zero_threshold=near_zero_threshold,
                        near_zero_weight=near_zero_weight,
                        loss_type=loss_type,
                        near_zero_loss_type=near_zero_loss_type,
                    )
                    bs = int(xb.shape[0])
                    va += float(loss.detach().cpu().item()) * bs
                    va_base += float(base_loss.detach().cpu().item()) * bs
                    va_near += float(near_zero_loss.detach().cpu().item()) * bs
                    n_val += bs

            val_mean = va / max(1, n_val)
            history["val"].append(val_mean)
            history["val_base"].append(va_base / max(1, n_val))
            history["val_near_zero"].append(va_near / max(1, n_val))

            if val_mean < best_val:
                if val_mean < (best_val - float(min_delta)):
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                best_val = val_mean
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale_epochs += 1

            if scheduler is not None:
                if str(scheduler_type).lower() == "plateau":
                    scheduler.step(val_mean)
                else:
                    scheduler.step()

            if ep == 1 or ep % verbose_every == 0 or ep == epochs:
                print(
                    f"Epoch {ep:4d} | train {history['train'][-1]:.6e} | "
                    f"val {history['val'][-1]:.6e} | base {history['val_base'][-1]:.6e} | "
                    f"near0 {history['val_near_zero'][-1]:.6e}"
                )

            effective_early_stopping_patience = None
            if early_stopping_patience is not None:
                effective_early_stopping_patience = max(1, int(early_stopping_patience) * 4)

            if effective_early_stopping_patience is not None and stale_epochs >= effective_early_stopping_patience:
                print(f"Early stopping at epoch {ep} after {stale_epochs} stale epochs")
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        return model, history, {}


class VariationalSpatialSDFAutoencoder(SpatialSDFAutoencoder):
    """
    Spatial beta-VAE variant with the same public encode/decode interface.

    During VAE training, forward() samples from q(z|sdf). For downstream DDM
    usage, encode_sdf() returns the deterministic posterior mean.
    """

    def __init__(self, *args, beta: float = 1e-5, logvar_min: float = -8.0, logvar_max: float = 4.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = float(beta)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.mu_head = nn.Conv2d(self.latent_channels, self.latent_channels, kernel_size=1)
        self.logvar_head = nn.Conv2d(self.latent_channels, self.latent_channels, kernel_size=1)
        self.register_buffer("latent_shift", torch.zeros(1, self.latent_channels, 1, 1))
        self.register_buffer("latent_scale", torch.ones(1, self.latent_channels, 1, 1))

    def encode_sdf_distribution(self, sdf: torch.Tensor):
        base_z = super().encode_sdf_full(sdf)
        mu = self.mu_head(base_z)
        logvar = self.logvar_head(base_z).clamp(min=self.logvar_min, max=self.logvar_max)
        return mu, logvar

    def encode_sdf_full(self, sdf: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode_sdf_distribution(sdf)
        return self.normalize_latent(mu)

    def encode_sdf(self, sdf: torch.Tensor) -> torch.Tensor:
        return self.encode_sdf_full(sdf)

    def normalize_latent(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.latent_shift.to(device=z.device, dtype=z.dtype)) / self.latent_scale.to(device=z.device, dtype=z.dtype)

    def denormalize_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.latent_scale.to(device=z.device, dtype=z.dtype) + self.latent_shift.to(device=z.device, dtype=z.dtype)

    def set_latent_normalization(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-6):
        mean = mean.detach().to(device=self.latent_shift.device, dtype=self.latent_shift.dtype)
        std = std.detach().to(device=self.latent_scale.device, dtype=self.latent_scale.dtype).clamp_min(float(eps))
        self.latent_shift.copy_(mean.view_as(self.latent_shift))
        self.latent_scale.copy_(std.view_as(self.latent_scale))

    def decode_z(self, z: torch.Tensor, normalized: bool = True, **kwargs):
        if normalized:
            z = self.denormalize_latent(z)
        return super().decode_z(z, **kwargs)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, sample: bool = True) -> torch.Tensor:
        if not sample:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    @staticmethod
    def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

    def forward(self, sdf: torch.Tensor):
        mu, logvar = self.encode_sdf_distribution(sdf)
        z = self.reparameterize(mu, logvar, sample=self.training)
        recon, pv, intvls = super().decode_z(z)
        cp = torch.empty((sdf.shape[0], 0), device=sdf.device, dtype=sdf.dtype)
        w = torch.empty((sdf.shape[0], 0), device=sdf.device, dtype=sdf.dtype)
        return recon, pv, intvls, cp, w, mu, logvar

    def loss_components(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        near_zero_threshold: float = 0.015,
        near_zero_weight: float = 0.0,
        loss_type: str = "mse",
        near_zero_loss_type: str = "mse",
    ):
        recon_loss, base_loss, near_zero_loss = self.reconstruction_loss(
            recon,
            target,
            near_zero_threshold=near_zero_threshold,
            near_zero_weight=near_zero_weight,
            loss_type=loss_type,
            near_zero_loss_type=near_zero_loss_type,
        )
        kl = self.kl_loss(mu, logvar)
        total = recon_loss + self.beta * kl
        return total, recon_loss, base_loss, near_zero_loss, kl

    @staticmethod
    def train_model(
        model: "VariationalSpatialSDFAutoencoder",
        sdf_train_np: np.ndarray,
        sdf_val_np: Optional[np.ndarray] = None,
        epochs: int = 80,
        batch_size: int = 64,
        lr: float = 1e-3,
        device: str = "cpu",
        grad_clip: float = 1.0,
        verbose_every: int = 10,
        near_zero_threshold: float = 0.015,
        near_zero_weight: float = 0.0,
        weight_decay: float = 0.0,
        loss_type: str = "mse",
        near_zero_loss_type: str = "mse",
        scheduler_type: str = "none",
        scheduler_patience: int = 10,
        scheduler_factor: float = 0.5,
        early_stopping_patience: Optional[int] = None,
        min_delta: float = 0.0,
    ):
        from torch.utils.data import DataLoader, TensorDataset

        model = model.to(device)
        x_train = torch.from_numpy(np.asarray(sdf_train_np)).float()
        train_loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True, drop_last=False)

        if sdf_val_np is not None:
            x_val = torch.from_numpy(np.asarray(sdf_val_np)).float()
            val_loader = DataLoader(TensorDataset(x_val), batch_size=batch_size, shuffle=False, drop_last=False)
        else:
            val_loader = None

        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = None
        if str(scheduler_type).lower() == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                mode="min",
                factor=float(scheduler_factor),
                patience=int(scheduler_patience),
            )
        elif str(scheduler_type).lower() == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        history = {
            "train": [],
            "val": [],
            "train_recon": [],
            "train_base": [],
            "train_near_zero": [],
            "train_kl": [],
            "val_recon": [],
            "val_base": [],
            "val_near_zero": [],
            "val_kl": [],
            "beta": [],
            "lr": [],
        }
        best_val = float("inf")
        best_state = None
        stale_epochs = 0

        for ep in range(1, epochs + 1):
            model.train()
            tr = tr_recon = tr_base = tr_near = tr_kl = 0.0
            n_train = 0

            for (xb,) in train_loader:
                xb = xb.to(device)
                recon, _, _, _, _, mu, logvar = model(xb)
                loss, recon_loss, base_loss, near_zero_loss, kl = model.loss_components(
                    recon,
                    xb,
                    mu,
                    logvar,
                    near_zero_threshold=near_zero_threshold,
                    near_zero_weight=near_zero_weight,
                    loss_type=loss_type,
                    near_zero_loss_type=near_zero_loss_type,
                )
                opt.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

                bs = int(xb.shape[0])
                tr += float(loss.detach().cpu().item()) * bs
                tr_recon += float(recon_loss.detach().cpu().item()) * bs
                tr_base += float(base_loss.detach().cpu().item()) * bs
                tr_near += float(near_zero_loss.detach().cpu().item()) * bs
                tr_kl += float(kl.detach().cpu().item()) * bs
                n_train += bs

            history["train"].append(tr / max(1, n_train))
            history["train_recon"].append(tr_recon / max(1, n_train))
            history["train_base"].append(tr_base / max(1, n_train))
            history["train_near_zero"].append(tr_near / max(1, n_train))
            history["train_kl"].append(tr_kl / max(1, n_train))
            history["beta"].append(float(model.beta))
            history["lr"].append(float(opt.param_groups[0]["lr"]))

            if val_loader is None:
                history["val"].append(float("nan"))
                history["val_recon"].append(float("nan"))
                history["val_base"].append(float("nan"))
                history["val_near_zero"].append(float("nan"))
                history["val_kl"].append(float("nan"))
                if scheduler is not None and str(scheduler_type).lower() == "cosine":
                    scheduler.step()
                continue

            model.eval()
            va = va_recon = va_base = va_near = va_kl = 0.0
            n_val = 0
            with torch.no_grad():
                for (xb,) in val_loader:
                    xb = xb.to(device)
                    recon, _, _, _, _, mu, logvar = model(xb)
                    loss, recon_loss, base_loss, near_zero_loss, kl = model.loss_components(
                        recon,
                        xb,
                        mu,
                        logvar,
                        near_zero_threshold=near_zero_threshold,
                        near_zero_weight=near_zero_weight,
                        loss_type=loss_type,
                        near_zero_loss_type=near_zero_loss_type,
                    )
                    bs = int(xb.shape[0])
                    va += float(loss.detach().cpu().item()) * bs
                    va_recon += float(recon_loss.detach().cpu().item()) * bs
                    va_base += float(base_loss.detach().cpu().item()) * bs
                    va_near += float(near_zero_loss.detach().cpu().item()) * bs
                    va_kl += float(kl.detach().cpu().item()) * bs
                    n_val += bs

            val_mean = va / max(1, n_val)
            history["val"].append(val_mean)
            history["val_recon"].append(va_recon / max(1, n_val))
            history["val_base"].append(va_base / max(1, n_val))
            history["val_near_zero"].append(va_near / max(1, n_val))
            history["val_kl"].append(va_kl / max(1, n_val))

            if val_mean < best_val:
                if val_mean < (best_val - float(min_delta)):
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                best_val = val_mean
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale_epochs += 1

            if scheduler is not None:
                if str(scheduler_type).lower() == "plateau":
                    scheduler.step(val_mean)
                else:
                    scheduler.step()

            if ep == 1 or ep % verbose_every == 0 or ep == epochs:
                print(
                    f"Epoch {ep:4d} | train {history['train'][-1]:.6e} | "
                    f"val {history['val'][-1]:.6e} | recon {history['val_recon'][-1]:.6e} | "
                    f"kl {history['val_kl'][-1]:.6e} | beta {model.beta:.1e}"
                )

            effective_early_stopping_patience = None
            if early_stopping_patience is not None:
                effective_early_stopping_patience = max(1, int(early_stopping_patience) * 4)

            if effective_early_stopping_patience is not None and stale_epochs >= effective_early_stopping_patience:
                print(f"Early stopping at epoch {ep} after {stale_epochs} stale epochs")
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        return model, history, {}


__all__ = [
    "SDFGridSpec",
    "airfoil_to_sdf",
    "batch_airfoils_to_sdf",
    "SDFAutoencoder",
    "SpatialSDFAutoencoder",
    "VariationalSpatialSDFAutoencoder",
    "sdf_to_airfoil_points_xy",
    "sdf_validity_rate",
]
