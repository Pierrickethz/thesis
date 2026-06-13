from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .utils import standardize_np

# Floor for near-zero-variance latent dimensions, mirroring model_a_newAE_kopie's
# DDM_LATENT_STD_EPS. Several latent dims (fixed Bezier endpoints) are constant in
# training; with a 1e-8 floor their normalized delta explodes on slightly different
# test pairs, which wrecks the noise-prediction metric. 1e-2 keeps it well-behaved.
LATENT_STD_EPS = 1e-2


def resolve_existing_dir(*candidates):
    for candidate in candidates:
        p = Path(candidate)
        if p.exists():
            return p
    return Path(candidates[0])


def calc_polygon_area(points_xy: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32)
    x, y = pts[0], pts[1]
    return float(0.5 * abs(np.sum(x[:-1] * y[1:]) + x[-1] * y[0] - np.sum(y[:-1] * x[1:]) - y[-1] * x[0]))


def load_raw_splits(data_dir: str | Path):
    data_dir = Path(data_dir)
    df_train, df_test, df_val = pd.read_pickle(data_dir / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")
    return (df_train, np.asarray(airfoils_train, dtype=np.float32)), (df_val, np.asarray(airfoils_val, dtype=np.float32)), (df_test, np.asarray(airfoils_test, dtype=np.float32))


def waviness_scores(airfoils, lo=0.2, hi=0.8):
    """Per-contour mid-chord waviness (== wavy_ae): std of the local 2nd difference
    (curvature proxy) over points whose renormalized x lies in [lo, hi].
    Accepts (N,2,M) or (N,M,2)."""
    af = np.asarray(airfoils, dtype=np.float32)
    if af.ndim == 2:
        af = af[None]
    if af.shape[1] != 2 and af.shape[-1] == 2:   # (N, M, 2) -> (N, 2, M)
        af = np.transpose(af, (0, 2, 1))
    x = af[:, 0, :]
    xmin = x.min(axis=1, keepdims=True)
    chord = np.maximum(x.max(axis=1, keepdims=True) - xmin, 1e-8)
    xn = (x - xmin) / chord
    d2 = af[:, :, 2:] - 2.0 * af[:, :, 1:-1] + af[:, :, :-2]
    curv = np.linalg.norm(d2, axis=1)
    xmid = xn[:, 1:-1]
    mask = (xmid >= lo) & (xmid <= hi)
    out = np.zeros(len(af), dtype=np.float32)
    for i in range(len(af)):
        c = curv[i][mask[i]]
        out[i] = float(np.std(c)) if c.size else 0.0
    return out


def build_trajectory_pairs(df_split: pd.DataFrame, airfoils_split: np.ndarray, step: int = 1):
    """Build consecutive optimization pairs from the stored trajectory rows.

    Required columns: case_num, slice_num, mach, reynolds, cl_target, area_target.
    Optional: alpha. If alpha is missing, zeros are used.

    The returned gradient is a simple proxy: previous trajectory step in airfoil space.
    It is NOT the real SLSQP objective gradient. If you later save real gradients,
    replace grad_airfoils_np with those values before encoding.
    """
    df = df_split.reset_index(drop=True).copy()
    df["_row_idx"] = np.arange(len(df), dtype=np.int64)
    rows = []

    for case_num, group in df.sort_values(["case_num", "slice_num"]).groupby("case_num"):
        g = group.reset_index(drop=True)
        if len(g) <= step:
            continue
        denom = max(1, len(g) - 1)  # normalize current-slice position to [0,1] within the case
        for j in range(0, len(g) - step):
            cur = g.iloc[j]
            nxt = g.iloc[j + step]
            prev = g.iloc[j - step] if j - step >= 0 else cur
            progress = float(j) / denom  # trajectory position of the *current* slice (0=start, ~1=end)
            rows.append((case_num, int(cur["_row_idx"]), int(nxt["_row_idx"]), int(prev["_row_idx"]),
                         int(cur["slice_num"]), int(nxt["slice_num"]), progress))

    if not rows:
        raise RuntimeError(f"No trajectory pairs found. Check step={step} and dataframe columns.")

    pair_rows = pd.DataFrame(rows, columns=["case_num", "idx_current", "idx_next", "idx_prev",
                                            "slice_curr", "slice_next", "progress"])
    idx_current = pair_rows["idx_current"].to_numpy(np.int64)
    idx_next = pair_rows["idx_next"].to_numpy(np.int64)
    idx_prev = pair_rows["idx_prev"].to_numpy(np.int64)

    current_airfoils = airfoils_split[idx_current].astype(np.float32)
    next_airfoils = airfoils_split[idx_next].astype(np.float32)
    prev_airfoils = airfoils_split[idx_prev].astype(np.float32)
    grad_proxy_airfoils = (current_airfoils - prev_airfoils).astype(np.float32)

    area_initial_by_case = {}
    for case_num, group in df.sort_values(["case_num", "slice_num"]).groupby("case_num"):
        first_idx = int(group.iloc[0]["_row_idx"])
        area_initial_by_case[case_num] = calc_polygon_area(airfoils_split[first_idx])

    final_like = df.iloc[idx_next]
    min_area = np.asarray([final_like.iloc[i]["area_target"] * area_initial_by_case[pair_rows.iloc[i]["case_num"]] for i in range(len(pair_rows))], dtype=np.float32)
    conditions = np.column_stack([
        final_like["mach"].to_numpy(np.float32),
        final_like["reynolds"].to_numpy(np.float32),
        final_like["cl_target"].to_numpy(np.float32),
        min_area,
    ]).astype(np.float32)
    if "alpha" in final_like.columns:
        alpha = final_like[["alpha"]].to_numpy(np.float32)               # next-slice AoA (conditioning)
        alpha_current = df.iloc[idx_current][["alpha"]].to_numpy(np.float32)  # current-slice AoA (for the AoA head)
    else:
        alpha = np.zeros((len(pair_rows), 1), dtype=np.float32)
        alpha_current = np.zeros((len(pair_rows), 1), dtype=np.float32)

    return {
        "current_airfoils_np": current_airfoils,
        "next_airfoils_np": next_airfoils,
        "grad_proxy_airfoils_np": grad_proxy_airfoils,
        "conditions_np": conditions,
        "alpha_np": alpha,
        "alpha_current_np": alpha_current,
        "case_nums_np": pair_rows["case_num"].to_numpy(np.int64),
        "idx_current_np": idx_current,
        "idx_next_np": idx_next,
        "slice_curr_np": pair_rows["slice_curr"].to_numpy(np.int64),
        "slice_next_np": pair_rows["slice_next"].to_numpy(np.int64),
        "progress_np": pair_rows["progress"].to_numpy(np.float32),
    }


@torch.no_grad()
def encode_airfoils(ae, airfoils_np: np.ndarray, device, batch_size: int, z_ae_mode=True, normalize_output=True):
    ae.eval()
    zs = []
    x = torch.tensor(airfoils_np, dtype=torch.float32)
    for i in range(0, len(x), batch_size):
        xb = x[i:i+batch_size].to(device)
        z = ae.encode(xb, z_ae_mode=z_ae_mode, normalize_output=normalize_output)
        zs.append(z.detach().cpu())
    return torch.cat(zs, dim=0).numpy().astype(np.float32)


class GradientTrajectoryDataset(Dataset):
    def __init__(self, pairs: dict, stats: dict | None = None, use_progress_condition: bool = False):
        self.z_current = pairs["z_current"].astype(np.float32)
        self.z_next = pairs["z_next"].astype(np.float32)
        self.delta = (self.z_next - self.z_current).astype(np.float32)
        self.grad = pairs["grad_z"].astype(np.float32)
        n_pairs = len(self.delta)
        # trajectory position of each pair (used for ISW weighting and, optionally,
        # appended to the condition vector for progress-conditioning).
        if "progress_np" in pairs:
            self.progress = np.asarray(pairs["progress_np"], dtype=np.float32).reshape(n_pairs, 1)
        else:
            self.progress = np.zeros((n_pairs, 1), dtype=np.float32)
        # per-pair mid-chord waviness of the TARGET airfoil (for waviness reweighting)
        if "next_airfoils_np" in pairs:
            self.target_waviness = waviness_scores(pairs["next_airfoils_np"]).reshape(n_pairs, 1).astype(np.float32)
        else:
            self.target_waviness = np.zeros((n_pairs, 1), dtype=np.float32)
        self.use_progress_condition = bool(use_progress_condition)
        c = pairs["conditions_np"].astype(np.float32)
        if self.use_progress_condition:
            # cond_dim 4 -> 5: progress becomes the model can disambiguate trajectory stage.
            c = np.hstack([c, self.progress]).astype(np.float32)
        a = pairs["alpha_np"].astype(np.float32)

        if stats is None:
            c, c_mean, c_std = standardize_np(c)
            a, a_mean, a_std = standardize_np(a)
            d, d_mean, d_std = standardize_np(self.delta, eps=LATENT_STD_EPS)
            g, g_mean, g_std = standardize_np(self.grad, eps=LATENT_STD_EPS)
            self.stats = {"c_mean": c_mean, "c_std": c_std, "a_mean": a_mean, "a_std": a_std, "d_mean": d_mean, "d_std": d_std, "g_mean": g_mean, "g_std": g_std}
        else:
            c = ((c - stats["c_mean"]) / stats["c_std"]).astype(np.float32)
            a = ((a - stats["a_mean"]) / stats["a_std"]).astype(np.float32)
            d = ((self.delta - stats["d_mean"]) / stats["d_std"]).astype(np.float32)
            g = ((self.grad - stats["g_mean"]) / stats["g_std"]).astype(np.float32)
            self.stats = stats

        self.c = c.astype(np.float32)
        self.alpha = a.astype(np.float32)
        self.delta_norm = d.astype(np.float32)
        self.grad_norm = g.astype(np.float32)

    def __len__(self):
        return len(self.delta_norm)

    def __getitem__(self, idx):
        return {
            "delta": torch.from_numpy(self.delta_norm[idx]),
            "grad": torch.from_numpy(self.grad_norm[idx]),
            "c": torch.from_numpy(self.c[idx]),
            "alpha": torch.from_numpy(self.alpha[idx]),
            "z_current": torch.from_numpy(self.z_current[idx]),
            "progress": torch.from_numpy(self.progress[idx]),
            "waviness": torch.from_numpy(self.target_waviness[idx]),
        }
