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


def _soft_airfoil_geometry(
    sdf: torch.Tensor,
    *,
    tau: float,
    le_fraction: float = 0.15,
) -> dict[str, torch.Tensor]:
    if sdf.ndim != 4 or sdf.shape[1] != 1:
        raise ValueError(f"Expected sdf with shape [B,1,H,W], got {tuple(sdf.shape)}")

    occ = torch.sigmoid(-sdf / max(float(tau), 1e-6))
    occ2 = occ[:, 0]
    bsz, h, w = occ2.shape

    y_coords = torch.linspace(-1.0, 1.0, h, device=sdf.device, dtype=sdf.dtype).view(1, h, 1)

    thickness_profile = occ2.mean(dim=1)
    area = thickness_profile.mean(dim=1)

    y_mass = occ2.sum(dim=1)
    camber_profile = (occ2 * y_coords).sum(dim=1) / (y_mass + 1e-6)
    upper_profile = camber_profile + 0.5 * thickness_profile
    lower_profile = camber_profile - 0.5 * thickness_profile

    def _curvature_proxy(profile: torch.Tensor) -> torch.Tensor:
        if profile.shape[1] < 3:
            return torch.zeros_like(profile)
        center = profile[:, 2:] - 2.0 * profile[:, 1:-1] + profile[:, :-2]
        return F.pad(center, (1, 1), mode="replicate")

    upper_curvature = _curvature_proxy(upper_profile)
    lower_curvature = _curvature_proxy(lower_profile)

    le_cols = max(1, int(round(w * float(le_fraction))))
    le_thickness = thickness_profile[:, :le_cols].mean(dim=1)
    le_camber = camber_profile[:, :le_cols].mean(dim=1)

    return {
        "thickness_profile": thickness_profile,
        "camber_profile": camber_profile,
        "upper_profile": upper_profile,
        "lower_profile": lower_profile,
        "upper_curvature": upper_curvature,
        "lower_curvature": lower_curvature,
        "area": area,
        "le_thickness": le_thickness,
        "le_camber": le_camber,
    }


def _geometry_loss_from_sdf(
    recon: torch.Tensor,
    target: torch.Tensor,
    *,
    tau: float,
    thickness_weight: float,
    camber_weight: float,
    curvature_weight: float,
    smoothness_weight: float,
    area_weight: float,
    le_weight: float,
) -> torch.Tensor:
    recon_geom = _soft_airfoil_geometry(recon, tau=tau)
    target_geom = _soft_airfoil_geometry(target, tau=tau)

    loss = recon.new_zeros(())
    if thickness_weight > 0.0:
        loss = loss + float(thickness_weight) * F.mse_loss(
            recon_geom["thickness_profile"], target_geom["thickness_profile"]
        )
    if camber_weight > 0.0:
        loss = loss + float(camber_weight) * F.mse_loss(
            recon_geom["camber_profile"], target_geom["camber_profile"]
        )
    if curvature_weight > 0.0:
        loss = loss + float(curvature_weight) * (
            F.mse_loss(recon_geom["upper_curvature"], target_geom["upper_curvature"])
            + F.mse_loss(recon_geom["lower_curvature"], target_geom["lower_curvature"])
        )
    if smoothness_weight > 0.0:
        upper_curv = recon_geom["upper_curvature"]
        lower_curv = recon_geom["lower_curvature"]
        if upper_curv.shape[1] > 1 and lower_curv.shape[1] > 1:
            smoothness_loss = (
                (upper_curv[:, 1:] - upper_curv[:, :-1]).pow(2).mean()
                + (lower_curv[:, 1:] - lower_curv[:, :-1]).pow(2).mean()
            )
            loss = loss + float(smoothness_weight) * smoothness_loss
    if area_weight > 0.0:
        loss = loss + float(area_weight) * F.mse_loss(recon_geom["area"], target_geom["area"])
    if le_weight > 0.0:
        loss = loss + float(le_weight) * (
            F.mse_loss(recon_geom["le_thickness"], target_geom["le_thickness"])
            + F.mse_loss(recon_geom["le_camber"], target_geom["le_camber"])
        )
    return loss


def _latent_geometry_targets_from_sdf(
    sdf: torch.Tensor,
    *,
    tau: float,
    le_fraction: float,
    num_profile_samples: int,
) -> torch.Tensor:
    geom = _soft_airfoil_geometry(sdf, tau=tau, le_fraction=le_fraction)
    thickness = geom["thickness_profile"]
    camber = geom["camber_profile"]
    upper = camber + 0.5 * thickness
    lower = camber - 0.5 * thickness
    upper_curvature = geom["upper_curvature"]
    lower_curvature = geom["lower_curvature"]
    bsz, w = thickness.shape
    x_coords = torch.linspace(0.0, 1.0, w, device=sdf.device, dtype=sdf.dtype).view(1, w).expand(bsz, w)
    sample_idx = torch.linspace(0, w - 1, int(num_profile_samples), device=sdf.device).round().long()

    max_thickness = thickness.max(dim=1).values.unsqueeze(1)
    x_max_thickness = x_coords.gather(1, thickness.argmax(dim=1, keepdim=True))
    camber_abs = camber.abs()
    max_camber_abs = camber_abs.max(dim=1).values.unsqueeze(1)
    x_max_camber_abs = x_coords.gather(1, camber_abs.argmax(dim=1, keepdim=True))
    le_thickness = geom["le_thickness"].unsqueeze(1)
    te_cols = max(1, int(round(w * 0.05)))
    te_thickness = thickness[:, -te_cols:].mean(dim=1, keepdim=True)
    te_camber = camber[:, -te_cols:].mean(dim=1, keepdim=True)
    sampled_upper = upper.index_select(1, sample_idx)
    sampled_lower = lower.index_select(1, sample_idx)
    sampled_upper_curvature = upper_curvature.index_select(1, sample_idx)
    sampled_lower_curvature = lower_curvature.index_select(1, sample_idx)
    front_mask = x_coords <= 0.2
    tail_mask = x_coords >= 0.8
    front_upper = (upper * front_mask.float()).sum(dim=1, keepdim=True) / (front_mask.float().sum(dim=1, keepdim=True) + 1e-6)
    front_lower = (lower * front_mask.float()).sum(dim=1, keepdim=True) / (front_mask.float().sum(dim=1, keepdim=True) + 1e-6)
    tail_upper = (upper * tail_mask.float()).sum(dim=1, keepdim=True) / (tail_mask.float().sum(dim=1, keepdim=True) + 1e-6)
    tail_lower = (lower * tail_mask.float()).sum(dim=1, keepdim=True) / (tail_mask.float().sum(dim=1, keepdim=True) + 1e-6)
    front_upper_curvature = (upper_curvature * front_mask.float()).sum(dim=1, keepdim=True) / (front_mask.float().sum(dim=1, keepdim=True) + 1e-6)
    front_lower_curvature = (lower_curvature * front_mask.float()).sum(dim=1, keepdim=True) / (front_mask.float().sum(dim=1, keepdim=True) + 1e-6)
    tail_upper_curvature = (upper_curvature * tail_mask.float()).sum(dim=1, keepdim=True) / (tail_mask.float().sum(dim=1, keepdim=True) + 1e-6)
    tail_lower_curvature = (lower_curvature * tail_mask.float()).sum(dim=1, keepdim=True) / (tail_mask.float().sum(dim=1, keepdim=True) + 1e-6)

    return torch.cat(
        [
            max_thickness,
            x_max_thickness,
            max_camber_abs,
            x_max_camber_abs,
            le_thickness,
            te_thickness,
            te_camber,
            sampled_upper,
            sampled_lower,
            sampled_upper_curvature,
            sampled_lower_curvature,
            front_upper,
            front_lower,
            tail_upper,
            tail_lower,
            front_upper_curvature,
            front_lower_curvature,
            tail_upper_curvature,
            tail_lower_curvature,
        ],
        dim=1,
    )


def _latent_geometry_target_dim(num_profile_samples: int) -> int:
    return 15 + 4 * int(num_profile_samples)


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
        latent_geom_hidden_dim: int = 128,
        latent_geom_num_profile_samples: int = 9,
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
        self.latent_geom_num_profile_samples = int(latent_geom_num_profile_samples)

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
        base_geom_dim = _latent_geometry_target_dim(self.latent_geom_num_profile_samples)
        geom_out_dim = 2 * base_geom_dim
        self.latent_geometry_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.latent_channels * self.latent_h * self.latent_w, int(latent_geom_hidden_dim)),
            nn.GELU(),
            nn.Linear(int(latent_geom_hidden_dim), int(latent_geom_hidden_dim)),
            nn.GELU(),
            nn.Linear(int(latent_geom_hidden_dim), geom_out_dim),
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

    def predict_geometry_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return self.latent_geometry_head(z)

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

    def reconstruction_loss(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        latent: Optional[torch.Tensor] = None,
        source: Optional[torch.Tensor] = None,
        near_zero_threshold: float = 0.015,
        near_zero_weight: float = 0.0,
        loss_type: str = "mse",
        near_zero_loss_type: str = "mse",
        geomloss_weight: float = 0.0,
        geomloss_tau: float = 0.02,
        geomloss_thickness_weight: float = 1.0,
        geomloss_camber_weight: float = 1.0,
        geomloss_curvature_weight: float = 1.0,
        geomloss_smoothness_weight: float = 0.0,
        geomloss_area_weight: float = 0.5,
        geomloss_le_weight: float = 0.5,
        latent_geom_weight: float = 0.0,
        latent_geom_tau: float = 0.02,
        latent_geom_le_fraction: float = 0.15,
    ):
        base_loss = _elementwise_loss(recon, target, loss_type=loss_type).mean()
        near_zero_mask = (target.abs() <= near_zero_threshold).float()
        if near_zero_mask.sum() > 0:
            near_zero_map = _elementwise_loss(recon, target, loss_type=near_zero_loss_type)
            near_zero_loss = (near_zero_map * near_zero_mask).sum() / near_zero_mask.sum()
        else:
            near_zero_loss = torch.zeros((), device=target.device, dtype=target.dtype)
        if geomloss_weight > 0.0:
            geom_loss = _geometry_loss_from_sdf(
                recon,
                target,
                tau=geomloss_tau,
                thickness_weight=geomloss_thickness_weight,
                camber_weight=geomloss_camber_weight,
                curvature_weight=geomloss_curvature_weight,
                smoothness_weight=geomloss_smoothness_weight,
                area_weight=geomloss_area_weight,
                le_weight=geomloss_le_weight,
            )
        else:
            geom_loss = torch.zeros((), device=target.device, dtype=target.dtype)
        if latent_geom_weight > 0.0 and latent is not None:
            pred_geom = self.predict_geometry_from_latent(latent)
            target_final_geom = _latent_geometry_targets_from_sdf(
                target,
                tau=latent_geom_tau,
                le_fraction=latent_geom_le_fraction,
                num_profile_samples=self.latent_geom_num_profile_samples,
            )
            if source is not None:
                source_geom = _latent_geometry_targets_from_sdf(
                    source,
                    tau=latent_geom_tau,
                    le_fraction=latent_geom_le_fraction,
                    num_profile_samples=self.latent_geom_num_profile_samples,
                )
                target_delta_geom = target_final_geom - source_geom
            else:
                target_delta_geom = torch.zeros_like(target_final_geom)
            target_geom = torch.cat([target_final_geom, target_delta_geom], dim=1)
            latent_geom_loss = F.mse_loss(pred_geom, target_geom)
        else:
            latent_geom_loss = torch.zeros((), device=target.device, dtype=target.dtype)
        total_loss = (
            base_loss
            + near_zero_weight * near_zero_loss
            + geomloss_weight * geom_loss
            + latent_geom_weight * latent_geom_loss
        )
        return total_loss, base_loss, near_zero_loss, geom_loss, latent_geom_loss

    @staticmethod
    def train_model(
        model: "SpatialSDFAutoencoder",
        sdf_train_np: np.ndarray,
        sdf_train_source_np: Optional[np.ndarray] = None,
        sdf_val_np: Optional[np.ndarray] = None,
        sdf_val_source_np: Optional[np.ndarray] = None,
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
        geomloss_weight: float = 0.0,
        geomloss_tau: float = 0.02,
        geomloss_thickness_weight: float = 1.0,
        geomloss_camber_weight: float = 1.0,
        geomloss_curvature_weight: float = 1.0,
        geomloss_smoothness_weight: float = 0.0,
        geomloss_area_weight: float = 0.5,
        geomloss_le_weight: float = 0.5,
        latent_geom_weight: float = 0.0,
        latent_geom_tau: float = 0.02,
        latent_geom_le_fraction: float = 0.15,
    ):
        from torch.utils.data import DataLoader, TensorDataset

        model = model.to(device)
        x_train = torch.from_numpy(np.asarray(sdf_train_np)).float()
        if sdf_train_source_np is not None:
            x_train_source = torch.from_numpy(np.asarray(sdf_train_source_np)).float()
        else:
            x_train_source = x_train.clone()
        train_loader = DataLoader(TensorDataset(x_train, x_train_source), batch_size=batch_size, shuffle=True, drop_last=False)

        if sdf_val_np is not None:
            x_val = torch.from_numpy(np.asarray(sdf_val_np)).float()
            if sdf_val_source_np is not None:
                x_val_source = torch.from_numpy(np.asarray(sdf_val_source_np)).float()
            else:
                x_val_source = x_val.clone()
            val_loader = DataLoader(TensorDataset(x_val, x_val_source), batch_size=batch_size, shuffle=False, drop_last=False)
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
            "train_geom": [],
            "train_latent_geom": [],
            "val_base": [],
            "val_near_zero": [],
            "val_geom": [],
            "val_latent_geom": [],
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
            tr_geom = 0.0
            tr_latent_geom = 0.0
            n_train = 0

            for xb, xb_source in train_loader:
                xb = xb.to(device)
                xb_source = xb_source.to(device)
                latent = model.encode_sdf(xb)
                recon, _, _ = model.decode_z(latent)
                loss, base_loss, near_zero_loss, geom_loss, latent_geom_loss = model.reconstruction_loss(
                    recon,
                    xb,
                    latent=latent,
                    source=xb_source,
                    near_zero_threshold=near_zero_threshold,
                    near_zero_weight=near_zero_weight,
                    loss_type=loss_type,
                    near_zero_loss_type=near_zero_loss_type,
                    geomloss_weight=geomloss_weight,
                    geomloss_tau=geomloss_tau,
                    geomloss_thickness_weight=geomloss_thickness_weight,
                    geomloss_camber_weight=geomloss_camber_weight,
                    geomloss_curvature_weight=geomloss_curvature_weight,
                    geomloss_smoothness_weight=geomloss_smoothness_weight,
                    geomloss_area_weight=geomloss_area_weight,
                    geomloss_le_weight=geomloss_le_weight,
                    latent_geom_weight=latent_geom_weight,
                    latent_geom_tau=latent_geom_tau,
                    latent_geom_le_fraction=latent_geom_le_fraction,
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
                tr_geom += float(geom_loss.detach().cpu().item()) * bs
                tr_latent_geom += float(latent_geom_loss.detach().cpu().item()) * bs
                n_train += bs

            history["train"].append(tr / max(1, n_train))
            history["train_base"].append(tr_base / max(1, n_train))
            history["train_near_zero"].append(tr_near / max(1, n_train))
            history["train_geom"].append(tr_geom / max(1, n_train))
            history["train_latent_geom"].append(tr_latent_geom / max(1, n_train))
            history["lr"].append(float(opt.param_groups[0]["lr"]))

            if val_loader is None:
                history["val"].append(float("nan"))
                history["val_base"].append(float("nan"))
                history["val_near_zero"].append(float("nan"))
                history["val_geom"].append(float("nan"))
                history["val_latent_geom"].append(float("nan"))
                if scheduler is not None and str(scheduler_type).lower() == "cosine":
                    scheduler.step()
                continue

            model.eval()
            va = 0.0
            va_base = 0.0
            va_near = 0.0
            va_geom = 0.0
            va_latent_geom = 0.0
            n_val = 0
            with torch.no_grad():
                for xb, xb_source in val_loader:
                    xb = xb.to(device)
                    xb_source = xb_source.to(device)
                    latent = model.encode_sdf(xb)
                    recon, _, _ = model.decode_z(latent)
                    loss, base_loss, near_zero_loss, geom_loss, latent_geom_loss = model.reconstruction_loss(
                        recon,
                        xb,
                        latent=latent,
                        source=xb_source,
                        near_zero_threshold=near_zero_threshold,
                        near_zero_weight=near_zero_weight,
                        loss_type=loss_type,
                        near_zero_loss_type=near_zero_loss_type,
                        geomloss_weight=geomloss_weight,
                        geomloss_tau=geomloss_tau,
                        geomloss_thickness_weight=geomloss_thickness_weight,
                        geomloss_camber_weight=geomloss_camber_weight,
                        geomloss_curvature_weight=geomloss_curvature_weight,
                        geomloss_smoothness_weight=geomloss_smoothness_weight,
                        geomloss_area_weight=geomloss_area_weight,
                        geomloss_le_weight=geomloss_le_weight,
                        latent_geom_weight=latent_geom_weight,
                        latent_geom_tau=latent_geom_tau,
                        latent_geom_le_fraction=latent_geom_le_fraction,
                    )
                    bs = int(xb.shape[0])
                    va += float(loss.detach().cpu().item()) * bs
                    va_base += float(base_loss.detach().cpu().item()) * bs
                    va_near += float(near_zero_loss.detach().cpu().item()) * bs
                    va_geom += float(geom_loss.detach().cpu().item()) * bs
                    va_latent_geom += float(latent_geom_loss.detach().cpu().item()) * bs
                    n_val += bs

            val_mean = va / max(1, n_val)
            history["val"].append(val_mean)
            history["val_base"].append(va_base / max(1, n_val))
            history["val_near_zero"].append(va_near / max(1, n_val))
            history["val_geom"].append(va_geom / max(1, n_val))
            history["val_latent_geom"].append(va_latent_geom / max(1, n_val))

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
                    f"near0 {history['val_near_zero'][-1]:.6e} | geom {history['val_geom'][-1]:.6e} | "
                    f"latgeom {history['val_latent_geom'][-1]:.6e}"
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
    "sdf_to_airfoil_points_xy",
    "sdf_validity_rate",
]
