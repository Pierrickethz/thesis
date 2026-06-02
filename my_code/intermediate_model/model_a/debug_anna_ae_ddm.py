from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return str(value)


def _ensure_import_path(model_dir: Path) -> None:
    parent = model_dir.parent
    repo_root = parent.parent.parent
    for path in (repo_root, parent, model_dir):
        path_s = str(path)
        if path_s not in sys.path:
            sys.path.insert(0, path_s)


_EPS = 1e-7


class _FallbackBezierLayer(nn.Module):
    def __init__(self, n_control_points: int, n_data_points: int) -> None:
        super().__init__()
        self.n_control_points = n_control_points
        self.n_data_points = n_data_points

    def forward(self, input: torch.Tensor, control_points: torch.Tensor, weights: torch.Tensor):
        bs, pv, intvls = self.generate_bernstein_polynomial(input)
        dp = (control_points * weights) @ bs / (weights @ bs + _EPS)
        return dp, pv, intvls

    def generate_bernstein_polynomial(self, intvls: torch.Tensor):
        pv = torch.cumsum(intvls, -1).clamp(0, 1).unsqueeze(1)
        pw1 = torch.arange(0.0, self.n_control_points, device=intvls.device).view(1, -1, 1)
        pw2 = torch.flip(pw1, (1,))
        lbs = (
            pw1 * torch.log(pv + _EPS)
            + pw2 * torch.log(1 - pv + _EPS)
            + torch.lgamma(torch.tensor(self.n_control_points, device=intvls.device) + _EPS).view(1, -1, 1)
            - torch.lgamma(pw1 + 1 + _EPS)
            - torch.lgamma(pw2 + 1 + _EPS)
        )
        return torch.exp(lbs), pv, intvls


def _fallback_activation(name: str):
    name = str(name).upper()
    if name == "GELU":
        return nn.GELU()
    if name == "TANH":
        return nn.Tanh()
    if name == "RELU":
        return nn.ReLU()
    if name == "LEAKYRELU":
        return nn.LeakyReLU()
    raise ValueError(f"Unsupported fallback activation: {name}")


class _FallbackAnnaBezierAutoencoder(nn.Module):
    """Minimal Anna BezierAutoencoder matching the checkpoint shared in model_a_newAE_kopie."""

    def __init__(
        self,
        n_control_points: int = 32,
        n_data_points: int = 192,
        cp_layers: list[int] | None = None,
        w_layers: list[int] | None = None,
        batch_size: int = 64,
        auto_batch: bool = True,
        w_multiplier: float = 2.0,
        w_min: float = 0.1,
        cpx_bound: list[float] | None = None,
        cpy_bound: list[float] | None = None,
        unrestricted: bool = False,
        activation_cp: str = "gelu",
        activation_w: str = "gelu",
        learn_weights: bool = True,
        n_channels: int = 2,
        no_activ: bool = False,
        x_scaler: list[float] | None = None,
        y_scaler: list[float] | None = None,
    ) -> None:
        super().__init__()
        cp_layers = cp_layers or [64, 32]
        w_layers = w_layers or [64, 32]
        cpx_bound = cpx_bound or [-0.75, 1.00]
        cpy_bound = cpy_bound or [-0.75, 0.75]
        x_scaler = x_scaler or [0.0, 1.0]
        y_scaler = y_scaler or [0.0, 1.0]

        self.n_control_points = n_control_points
        self.n_data_points = n_data_points
        self.cp_layers = cp_layers
        self.w_layers = w_layers
        self.auto_batch = auto_batch
        self.batch_size = batch_size
        self.unrestricted = unrestricted
        self.cpx_bound = cpx_bound
        self.cpy_bound = cpy_bound
        self.w_multiplier = w_multiplier
        self.w_min = w_min
        self.learn_weights = learn_weights
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler

        base_intvls_init = torch.ones((1, n_data_points), requires_grad=False) / (n_data_points - 1)
        base_intvls_init[0, 0] = 0
        self.register_buffer("base_intvls", base_intvls_init, persistent=False)
        self.register_buffer("base_intvls_batch", base_intvls_init, persistent=False)

        if not self.unrestricted:
            trailing_point = [x_scaler[1] * (1.0 - x_scaler[0]), y_scaler[1] * (0.0 - y_scaler[0])]
            base_loop_point = torch.tensor(trailing_point, requires_grad=False).view(1, 2, 1)
            self.register_buffer("cp_loop_point", base_loop_point, persistent=False)
            self.register_buffer("cp_loop_point_batch", base_loop_point.repeat(batch_size, 1, 1), persistent=False)

        self.bezier_decoder = _FallbackBezierLayer(n_control_points, n_data_points)
        cp_act = _fallback_activation(activation_cp)
        w_act = _fallback_activation(activation_w)

        self.cp_encoder = nn.ModuleList([nn.Linear(n_channels * n_data_points, cp_layers[0]), cp_act])
        for i in range(len(cp_layers) - 1):
            self.cp_encoder.extend([nn.Linear(cp_layers[i], cp_layers[i + 1]), _fallback_activation(activation_cp)])
        cp_out = 2 * n_control_points if unrestricted else 2 * n_control_points - 4
        self.cp_encoder.append(nn.Linear(cp_layers[-1], cp_out))
        if not no_activ:
            self.cp_encoder.append(nn.Tanh())

        self.w_encoder = nn.ModuleList([nn.Linear(n_channels * n_data_points, w_layers[0]), w_act])
        for i in range(len(w_layers) - 1):
            self.w_encoder.extend([nn.Linear(w_layers[i], w_layers[i + 1]), _fallback_activation(activation_w)])
        self.w_size = n_control_points if unrestricted else n_control_points - 2
        self.w_encoder.extend([nn.Linear(w_layers[-1], self.w_size), nn.Sigmoid()])

    def change_auto_batch(self, auto_batch):
        self.auto_batch = auto_batch

    def cp_transform(self, cp_ae):
        cp_ae = (cp_ae + 1) / 2
        cp_ae = cp_ae * torch.tensor(
            [self.cpx_bound[1] - self.cpx_bound[0], self.cpy_bound[1] - self.cpy_bound[0]],
            device=cp_ae.device,
        ).view(1, 2, 1)
        return cp_ae + torch.tensor([self.cpx_bound[0], self.cpy_bound[0]], device=cp_ae.device).view(1, 2, 1)

    def decode(self, cp, w):
        intvl_b = self.base_intvls.repeat(cp.shape[0], 1).to(cp.device) if self.auto_batch else self.base_intvls_batch
        return self.bezier_decoder(intvl_b, cp, w)

    def encode(self, x, return_z=False, z_ae_mode=False, normalize_output=False, scale_input=False):
        if scale_input:
            x[:, 0, :] = (x[:, 0, :] - self.x_scaler[0]) * self.x_scaler[1]
            x[:, 1, :] = (x[:, 1, :] - self.y_scaler[0]) * self.y_scaler[1]
        flat = x.flatten(start_dim=1)
        cp = flat
        for layer in self.cp_encoder:
            cp = layer(cp)
        cp = cp.view(-1, 2, self.n_control_points if self.unrestricted else self.n_control_points - 2)

        if z_ae_mode:
            cp_ae = cp
            if normalize_output:
                cp = self.cp_transform(cp)
            else:
                cp = self.cp_transform(cp)
                cp_ae = cp

        if not self.unrestricted:
            cp_loop = self.cp_loop_point.repeat(cp.shape[0], 1, 1).to(cp.device)
            cp = torch.cat((cp_loop, cp, cp_loop), dim=2)

        w = flat
        for layer in self.w_encoder:
            w = layer(w)
        w = torch.clamp(w * self.w_multiplier, self.w_min, self.w_multiplier)
        w = w.view(-1, 1, self.w_size)

        if z_ae_mode:
            w_ae = 2 * (w - self.w_min) / (self.w_multiplier - self.w_min) - 1 if normalize_output else w

        if not self.unrestricted:
            w = nn.ConstantPad1d((1, 1), 1.0)(w)

        if z_ae_mode:
            return torch.cat([w_ae, cp_ae], dim=1)
        if return_z:
            return torch.cat([w, cp], dim=1)
        return cp, w

    def decode_z(self, z, z_ae_mode=False, normalized_data=False, denormalize_output=False):
        w = z[:, 0, :].unsqueeze(1)
        cp = z[:, 1:, :]
        if normalized_data:
            cp = self.cp_transform(cp)
            w = ((w + 1) / 2) * (self.w_multiplier - self.w_min) + self.w_min
        if z_ae_mode and not self.unrestricted:
            cp_loop = self.cp_loop_point.repeat(cp.shape[0], 1, 1).to(cp.device)
            cp = torch.cat((cp_loop, cp, cp_loop), dim=2)
            w = nn.ConstantPad1d((1, 1), 1.0)(w)
        dp, pv, intvls = self.decode(cp, w)
        if denormalize_output:
            dp[:, 0, :] = dp[:, 0, :] / self.x_scaler[1] + self.x_scaler[0]
            dp[:, 1, :] = dp[:, 1, :] / self.y_scaler[1] + self.y_scaler[0]
        return dp, pv, intvls


class _FallbackAnnaModel:
    AE_N_CONTROL_POINTS = 32
    AE_CP_LAYERS = [64, 32]
    AE_W_LAYERS = [64, 32]
    AE_X_SCALER = [0.0, 1.0]
    AE_Y_SCALER = [0.0, 1.0]
    DDM_WEIGHTS = None
    DDM_LOSS_TYPE = None
    DDM_HUBER_DELTA = None
    DDM_TRAIN_EPOCHS = None
    UNET_CFG = None
    SAMPLER_CFG = None

    def __init__(self, model_dir: Path):
        self.__file__ = str(model_dir / "debug_anna_ae_ddm.py")
        self.AE_STATE_PATH = model_dir / "checkpoint_ae" / "ae_state_dict.pt"

    def build_ae(self):
        return _FallbackAnnaBezierAutoencoder()

    @staticmethod
    def encode_airfoils(bae_model, x_np: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
        bae_model.eval()
        encoded = []
        with torch.no_grad():
            try:
                bae_model.change_auto_batch(True)
            except Exception:
                pass
            for start in range(0, len(x_np), batch_size):
                x_batch = torch.from_numpy(np.asarray(x_np[start : start + batch_size], dtype=np.float32)).to(device)
                z_batch = bae_model.encode(x_batch, z_ae_mode=True, normalize_output=False)
                encoded.append(z_batch.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(encoded, axis=0)


def _resolve_existing_dir(*candidates: Path | str) -> Path:
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return Path(candidates[0])


def _calc_polygon_area(points_xy: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32)
    x = pts[0]
    y = pts[1]
    return float(0.5 * abs(np.sum(x[:-1] * y[1:]) + x[-1] * y[0] - np.sum(y[:-1] * x[1:]) - y[-1] * x[0]))


def _build_model_a_pairs(df_split, airfoils_split, split_name: str):
    df_split = df_split.reset_index(drop=True).copy()
    airfoils_np = np.asarray(airfoils_split, dtype=np.float32)
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)

    init_rows = (
        df_split.loc[df_split["initial"] == 1]
        .sort_values(["case_num", "slice_num"])
        .drop_duplicates(subset=["case_num"], keep="first")
    )
    final_rows = (
        df_split.loc[df_split["final"] == 1]
        .sort_values(["case_num", "slice_num"])
        .drop_duplicates(subset=["case_num"], keep="first")
    )

    pair_rows = init_rows[["case_num", "_row_idx"]].merge(
        final_rows[["case_num", "_row_idx"]],
        on="case_num",
        how="inner",
        suffixes=("_init", "_final"),
    ).sort_values("case_num")
    if pair_rows.empty:
        raise RuntimeError(f"No Model A pairs found in split '{split_name}'.")

    init_idx = pair_rows["_row_idx_init"].to_numpy(dtype=np.int64)
    final_idx = pair_rows["_row_idx_final"].to_numpy(dtype=np.int64)
    init_airfoils_np = airfoils_np[init_idx]
    target_airfoils_np = airfoils_np[final_idx]
    area_initial = np.asarray([_calc_polygon_area(init_airfoils_np[i]) for i in range(len(init_airfoils_np))], dtype=np.float32)
    area_target_ratio = df_split.loc[final_idx, "area_target"].to_numpy(dtype=np.float32)
    min_area = (area_target_ratio * area_initial).astype(np.float32)
    conditions_np = np.column_stack(
        [
            df_split.loc[final_idx, "mach"].to_numpy(dtype=np.float32),
            df_split.loc[final_idx, "reynolds"].to_numpy(dtype=np.float32),
            df_split.loc[final_idx, "cl_target"].to_numpy(dtype=np.float32),
            min_area,
        ]
    ).astype(np.float32)

    return {
        "init_airfoils_np": init_airfoils_np,
        "target_airfoils_np": target_airfoils_np,
        "conditions_np": conditions_np,
        "alpha_np": df_split.loc[final_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "area_initial_np": area_initial,
        "min_area_np": min_area,
        "pair_case_nums": pair_rows["case_num"].to_numpy(dtype=np.int64),
    }


class _FallbackPipeline:
    def __init__(self, repo_root: Path):
        self.repo_root = repo_root
        self.data_dir_a = _resolve_existing_dir(
            "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data",
            repo_root / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
        )

    def prepare_data_a(self):
        import pandas as pd

        df_train, df_test, df_val = pd.read_pickle(self.data_dir_a / "train_test_val.pkl")
        airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(self.data_dir_a / "train_test_val_airfoils.pkl")
        train_pairs = _build_model_a_pairs(df_train, airfoils_train, "train")
        val_pairs = _build_model_a_pairs(df_val, airfoils_val, "val")
        test_pairs = _build_model_a_pairs(df_test, airfoils_test, "test")
        return {
            "all_airfoils_train_np": np.asarray(airfoils_train, dtype=np.float32),
            "all_airfoils_val_np": np.asarray(airfoils_val, dtype=np.float32),
            "all_airfoils_test_np": np.asarray(airfoils_test, dtype=np.float32),
            "init_airfoils_train_np": train_pairs["init_airfoils_np"],
            "target_airfoils_train_np": train_pairs["target_airfoils_np"],
            "init_airfoils_val_np": val_pairs["init_airfoils_np"],
            "target_airfoils_val_np": val_pairs["target_airfoils_np"],
            "init_airfoils_test_np": test_pairs["init_airfoils_np"],
            "target_airfoils_test_np": test_pairs["target_airfoils_np"],
            "c_train_np": train_pairs["conditions_np"],
            "c_val_np": val_pairs["conditions_np"],
            "c_test_np": test_pairs["conditions_np"],
            "alpha_train_np": train_pairs["alpha_np"],
            "alpha_val_np": val_pairs["alpha_np"],
            "alpha_test_np": test_pairs["alpha_np"],
            "area_initial_train_np": train_pairs["area_initial_np"],
            "area_initial_val_np": val_pairs["area_initial_np"],
            "area_initial_test_np": test_pairs["area_initial_np"],
            "min_area_train_np": train_pairs["min_area_np"],
            "min_area_val_np": val_pairs["min_area_np"],
            "min_area_test_np": test_pairs["min_area_np"],
            "case_nums_train_np": train_pairs["pair_case_nums"],
            "case_nums_val_np": val_pairs["pair_case_nums"],
            "case_nums_test_np": test_pairs["pair_case_nums"],
        }


def _load_local_modules(model_dir: Path):
    _ensure_import_path(model_dir)
    model_path = model_dir / "model.py"
    pipeline_path = model_dir / "pipeline.py"
    if not model_path.exists() or not pipeline_path.exists():
        print(
            "[debug] model.py/pipeline.py not found in model_dir; "
            "using fallback Anna AE plus direct Model-A data preparation."
        )
        repo_root = model_dir.parent.parent.parent
        return _FallbackAnnaModel(model_dir), _FallbackPipeline(repo_root)

    model_spec = importlib.util.spec_from_file_location("_debug_local_model", model_path)
    if model_spec is None or model_spec.loader is None:
        raise ImportError(f"Could not create import spec for {model_path}")
    model_mod = importlib.util.module_from_spec(model_spec)
    sys.modules[model_spec.name] = model_mod
    model_spec.loader.exec_module(model_mod)

    pipeline_spec = importlib.util.spec_from_file_location("_debug_local_pipeline", pipeline_path)
    if pipeline_spec is None or pipeline_spec.loader is None:
        raise ImportError(f"Could not create import spec for {pipeline_path}")
    pipeline_mod = importlib.util.module_from_spec(pipeline_spec)
    sys.modules[pipeline_spec.name] = pipeline_mod
    pipeline_spec.loader.exec_module(pipeline_mod)
    return model_mod, pipeline_mod


def _load_state_dict(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "ae_state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key], checkpoint
    return checkpoint, checkpoint


def _load_ae(model_mod, checkpoint_path: Path, device: str):
    ae = model_mod.build_ae().to(device)
    state_dict, raw_checkpoint = _load_state_dict(checkpoint_path)
    try:
        ae.load_state_dict(state_dict)
    except RuntimeError as exc:
        msg = (
            f"Could not load AE checkpoint into {Path(model_mod.__file__).parent} build_ae(). "
            "This usually means the checkpoint uses another BezierAutoencoder architecture "
            "(for example Anna cp_layers=[64,32], n_control_points=32 vs model_a n_control_points=80). "
            "Run this script from the matching model folder, or pass a checkpoint matching this folder."
        )
        raise RuntimeError(msg) from exc
    ae.eval()
    return ae, raw_checkpoint


def _maybe_sample(arrays: dict[str, np.ndarray], max_samples: int | None, seed: int) -> dict[str, np.ndarray]:
    if max_samples is None:
        return arrays
    n = len(next(iter(arrays.values())))
    if n <= max_samples:
        return arrays
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=max_samples, replace=False))
    return {key: np.asarray(value)[idx] for key, value in arrays.items()}


def _finite_flat(arr: np.ndarray) -> np.ndarray:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    return flat[np.isfinite(flat)]


def _summary_stats(arr: np.ndarray) -> dict:
    flat = _finite_flat(arr)
    if flat.size == 0:
        return {"n": 0}
    return {
        "n": int(flat.size),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "min": float(np.min(flat)),
        "p01": float(np.percentile(flat, 1)),
        "p05": float(np.percentile(flat, 5)),
        "p50": float(np.percentile(flat, 50)),
        "p95": float(np.percentile(flat, 95)),
        "p99": float(np.percentile(flat, 99)),
        "max": float(np.max(flat)),
    }


def _latent_summary(name: str, z: np.ndarray) -> dict:
    z = np.asarray(z, dtype=np.float64)
    coord_std = np.std(z, axis=0)
    coord_mean = np.mean(z, axis=0)
    out = {
        "name": name,
        "shape": list(z.shape),
        "global": _summary_stats(z),
        "coord_mean": _summary_stats(coord_mean),
        "coord_std": _summary_stats(coord_std),
        "coord_std_frac_lt_0p005": float(np.mean(coord_std < 0.005)),
        "coord_std_frac_lt_0p01": float(np.mean(coord_std < 0.01)),
        "coord_std_frac_lt_0p02": float(np.mean(coord_std < 0.02)),
        "coord_std_frac_gt_0p25": float(np.mean(coord_std > 0.25)),
    }
    if z.ndim == 3:
        out["by_channel"] = []
        for channel in range(z.shape[1]):
            c = z[:, channel, :]
            c_std = np.std(c, axis=0)
            out["by_channel"].append(
                {
                    "channel": channel,
                    "global": _summary_stats(c),
                    "coord_std": _summary_stats(c_std),
                    "coord_std_frac_lt_0p01": float(np.mean(c_std < 0.01)),
                }
            )
    return out


def _per_coordinate_table(z_target: np.ndarray, z_init: np.ndarray, out_csv: Path) -> None:
    z_target = np.asarray(z_target, dtype=np.float64)
    z_init = np.asarray(z_init, dtype=np.float64)
    z_delta = z_target - z_init
    rows = []
    if z_target.ndim == 3:
        for c in range(z_target.shape[1]):
            for i in range(z_target.shape[2]):
                rows.append(
                    {
                        "channel": c,
                        "index": i,
                        "target_mean": float(np.mean(z_target[:, c, i])),
                        "target_std": float(np.std(z_target[:, c, i])),
                        "init_mean": float(np.mean(z_init[:, c, i])),
                        "init_std": float(np.std(z_init[:, c, i])),
                        "delta_mean": float(np.mean(z_delta[:, c, i])),
                        "delta_std": float(np.std(z_delta[:, c, i])),
                        "abs_delta_mean": float(np.mean(np.abs(z_delta[:, c, i]))),
                    }
                )
    else:
        flat_target = z_target.reshape(len(z_target), -1)
        flat_init = z_init.reshape(len(z_init), -1)
        flat_delta = flat_target - flat_init
        for i in range(flat_target.shape[1]):
            rows.append(
                {
                    "channel": 0,
                    "index": i,
                    "target_mean": float(np.mean(flat_target[:, i])),
                    "target_std": float(np.std(flat_target[:, i])),
                    "init_mean": float(np.mean(flat_init[:, i])),
                    "init_std": float(np.std(flat_init[:, i])),
                    "delta_mean": float(np.mean(flat_delta[:, i])),
                    "delta_std": float(np.std(flat_delta[:, i])),
                    "abs_delta_mean": float(np.mean(np.abs(flat_delta[:, i]))),
                }
            )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    import csv

    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _decode_z(model_mod, ae, z: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
    decoded = []
    with torch.no_grad():
        try:
            ae.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, len(z), batch_size):
            batch = torch.from_numpy(np.asarray(z[start : start + batch_size], dtype=np.float32)).to(device)
            out = ae.decode_z(batch, z_ae_mode=True, normalized_data=False, denormalize_output=True)[0]
            decoded.append(out.detach().cpu().numpy().astype(np.float32))
        try:
            ae.change_auto_batch(False)
        except Exception:
            pass
    return np.concatenate(decoded, axis=0)


def _normalize_xy_for_model(model_mod, x_np: np.ndarray) -> np.ndarray:
    normalize_fn = getattr(model_mod, "normalize_xy", None)
    if normalize_fn is not None:
        return normalize_fn(x_np)
    x = np.asarray(x_np, dtype=np.float32).copy()
    x_scaler = getattr(model_mod, "AE_X_SCALER", [0.0, 1.0])
    y_scaler = getattr(model_mod, "AE_Y_SCALER", [0.0, 1.0])
    x[:, 0, :] = (x[:, 0, :] - x_scaler[0]) * x_scaler[1]
    x[:, 1, :] = (x[:, 1, :] - y_scaler[0]) * y_scaler[1]
    return x


def _denormalize_xy_for_model(model_mod, x_np: np.ndarray) -> np.ndarray:
    x = np.asarray(x_np, dtype=np.float32).copy()
    x_scaler = getattr(model_mod, "AE_X_SCALER", [0.0, 1.0])
    y_scaler = getattr(model_mod, "AE_Y_SCALER", [0.0, 1.0])
    x[:, 0, :] = x[:, 0, :] / x_scaler[1] + x_scaler[0]
    x[:, 1, :] = x[:, 1, :] / y_scaler[1] + y_scaler[0]
    return x


def _te_align_airfoils(x_np: np.ndarray) -> np.ndarray:
    x = np.asarray(x_np, dtype=np.float32).copy()
    x[:, 1, :] -= x[:, 1, [0]]
    x[:, 0, :] += 1.0 - x[:, 0, [0]]
    return x


def _forward_reconstruct(model_mod, ae, x_np: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
    recon = []
    ae.eval()
    with torch.no_grad():
        try:
            ae.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, len(x_np), batch_size):
            x_norm = torch.from_numpy(_normalize_xy_for_model(model_mod, x_np[start : start + batch_size])).to(device)
            out = ae.forward(x_norm)[0]
            recon.append(out.detach().cpu().numpy().astype(np.float32))
        try:
            ae.change_auto_batch(False)
        except Exception:
            pass
    return _denormalize_xy_for_model(model_mod, np.concatenate(recon, axis=0))


def _encode_decode_variant(model_mod, ae, x_np: np.ndarray, device: str, normalize_output: bool, normalized_data: bool) -> np.ndarray:
    decoded = []
    ae.eval()
    with torch.no_grad():
        try:
            ae.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, len(x_np), 512):
            x_norm = torch.from_numpy(_normalize_xy_for_model(model_mod, x_np[start : start + 512])).to(device)
            z = ae.encode(x_norm, z_ae_mode=True, normalize_output=normalize_output)
            out = ae.decode_z(
                z,
                z_ae_mode=True,
                normalized_data=normalized_data,
                denormalize_output=True,
            )[0]
            decoded.append(out.detach().cpu().numpy().astype(np.float32))
        try:
            ae.change_auto_batch(False)
        except Exception:
            pass
    return np.concatenate(decoded, axis=0)


def _encode_decode_return_z_variant(model_mod, ae, x_np: np.ndarray, device: str) -> np.ndarray:
    decoded = []
    ae.eval()
    with torch.no_grad():
        try:
            ae.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, len(x_np), 512):
            x_norm = torch.from_numpy(_normalize_xy_for_model(model_mod, x_np[start : start + 512])).to(device)
            z = ae.encode(x_norm, return_z=True, normalize_output=False)
            out = ae.decode_z(
                z,
                z_ae_mode=False,
                normalized_data=False,
                denormalize_output=True,
            )[0]
            decoded.append(out.detach().cpu().numpy().astype(np.float32))
        try:
            ae.change_auto_batch(False)
        except Exception:
            pass
    return np.concatenate(decoded, axis=0)


def _xy_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    diff = pred - true
    sample_mse = np.mean(diff * diff, axis=(1, 2))
    point_l2 = np.linalg.norm(np.moveaxis(diff, 1, 2), axis=2)
    return {
        "xy_mse": float(np.mean(sample_mse)),
        "xy_mse_median": float(np.median(sample_mse)),
        "xy_mse_p95": float(np.percentile(sample_mse, 95)),
        "xy_mae": float(np.mean(np.abs(diff))),
        "point_error_mean_l2": float(np.mean(point_l2)),
        "point_error_p95_l2": float(np.percentile(point_l2, 95)),
        "n": int(len(pred)),
    }


def _ridge_r2(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, alpha: float) -> dict:
    x_train = np.asarray(x_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).reshape(len(y_train), -1)
    y_test = np.asarray(y_test, dtype=np.float64).reshape(len(y_test), -1)
    x_mean = np.mean(x_train, axis=0, keepdims=True)
    x_std = np.std(x_train, axis=0, keepdims=True)
    x_std = np.where(x_std < 1e-8, 1.0, x_std)
    xt = (x_train - x_mean) / x_std
    xv = (x_test - x_mean) / x_std
    xt = np.concatenate([np.ones((len(xt), 1)), xt], axis=1)
    xv = np.concatenate([np.ones((len(xv), 1)), xv], axis=1)
    reg = np.eye(xt.shape[1]) * alpha
    reg[0, 0] = 0.0
    beta = np.linalg.solve(xt.T @ xt + reg, xt.T @ y_train)
    pred = xv @ beta
    mse = float(np.mean((pred - y_test) ** 2))
    baseline = float(np.mean((np.mean(y_train, axis=0, keepdims=True) - y_test) ** 2))
    r2 = 1.0 - mse / baseline if baseline > 0 else float("nan")
    return {"mse": mse, "mean_baseline_mse": baseline, "r2_vs_train_mean": float(r2)}


def _signature_info(class_or_fn) -> dict:
    try:
        sig = inspect.signature(class_or_fn)
        return {name: str(param.default) for name, param in sig.parameters.items() if name != "self"}
    except Exception as exc:
        return {"error": str(exc)}


def _anna_modela_info(repo_root: Path) -> dict:
    anna_dir = repo_root / "anna_modela"
    if not anna_dir.exists():
        return {"available": False}
    try:
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from anna_modela.ddm import DDM_AoAInit
        from anna_modela.unets import Unet_AoAInit

        return {
            "available": True,
            "ddm_class": "anna_modela.ddm.DDM_AoAInit",
            "unet_class": "anna_modela.unets.Unet_AoAInit",
            "unet_signature_defaults": _signature_info(Unet_AoAInit.__init__),
            "ddm_train_signature_defaults": _signature_info(DDM_AoAInit.train),
        }
    except Exception as exc:
        return {"available": True, "import_error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose why a strong Bezier AE latent space may still give weak Model-A DDM generation."
    )
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--ae-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap per split for faster diagnostics.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    repo_root = model_dir.parent.parent.parent
    model_mod, pipeline_mod = _load_local_modules(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = args.output_dir or (model_dir / "outputs" / "debug_anna_ae_ddm")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = args.ae_checkpoint or Path(model_mod.AE_STATE_PATH)
    print(f"[debug] model_dir: {model_dir}")
    print(f"[debug] ae_checkpoint: {checkpoint_path}")
    print(f"[debug] output_dir: {output_dir}")

    prepared = pipeline_mod.prepare_data_a()
    split_arrays = {
        "train": _maybe_sample(
            {
                "init": prepared["init_airfoils_train_np"],
                "target": prepared["target_airfoils_train_np"],
                "conditions": prepared["c_train_np"],
                "alpha": prepared["alpha_train_np"],
                "case_nums": prepared["case_nums_train_np"],
            },
            args.max_samples,
            args.seed,
        ),
        "test": _maybe_sample(
            {
                "init": prepared["init_airfoils_test_np"],
                "target": prepared["target_airfoils_test_np"],
                "conditions": prepared["c_test_np"],
                "alpha": prepared["alpha_test_np"],
                "case_nums": prepared["case_nums_test_np"],
            },
            args.max_samples,
            args.seed + 1,
        ),
    }

    ae, raw_checkpoint = _load_ae(model_mod, checkpoint_path, device)

    diagnostics = {
        "definition": "AE/DDM latent-space diagnostic for Model A with an Anna-style AE checkpoint.",
        "model_dir": str(model_dir),
        "ae_checkpoint": str(checkpoint_path),
        "device": device,
        "checkpoint_keys": sorted(raw_checkpoint.keys()) if isinstance(raw_checkpoint, dict) else None,
        "model_a_config": {
            "ae_n_control_points": getattr(model_mod, "AE_N_CONTROL_POINTS", None),
            "ae_cp_layers": getattr(model_mod, "AE_CP_LAYERS", None),
            "ae_w_layers": getattr(model_mod, "AE_W_LAYERS", None),
            "ae_x_scaler": getattr(model_mod, "AE_X_SCALER", None),
            "ae_y_scaler": getattr(model_mod, "AE_Y_SCALER", None),
            "ddm_weights": getattr(model_mod, "DDM_WEIGHTS", None),
            "ddm_loss_type": getattr(model_mod, "DDM_LOSS_TYPE", None),
            "ddm_huber_delta": getattr(model_mod, "DDM_HUBER_DELTA", None),
            "ddm_train_epochs": getattr(model_mod, "DDM_TRAIN_EPOCHS", None),
            "unet_cfg": getattr(model_mod, "UNET_CFG", None),
            "sampler_cfg": getattr(model_mod, "SAMPLER_CFG", None),
        },
        "current_ddm_target_contract": {
            "target": "absolute target latent z_target",
            "context": "absolute initial latent z_init plus normalized conditions and alpha",
            "latent_standardization_in_train_ddm": False,
            "sampling_prior": "torch.randn_like(target_latent) at evaluation",
            "debug_reason": "A very accurate AE can still fail here if its z space is not close to a unit Gaussian target or if most useful motion is delta_z rather than absolute z_target.",
        },
        "anna_modela": _anna_modela_info(repo_root),
        "splits": {},
    }

    encoded = {}
    for split, arrays in split_arrays.items():
        z_init = model_mod.encode_airfoils(ae, arrays["init"], device=device)
        z_target = model_mod.encode_airfoils(ae, arrays["target"], device=device)
        z_delta = z_target - z_init
        encoded[split] = {"init": z_init, "target": z_target, "delta": z_delta, **arrays}

        recon_target = _decode_z(model_mod, ae, z_target, device=device)
        recon_init_as_target = _decode_z(model_mod, ae, z_init, device=device)
        forward_target = _forward_reconstruct(model_mod, ae, arrays["target"], device=device)
        encode_decode_physical = _encode_decode_variant(
            model_mod,
            ae,
            arrays["target"],
            device=device,
            normalize_output=False,
            normalized_data=False,
        )
        encode_decode_normalized = _encode_decode_variant(
            model_mod,
            ae,
            arrays["target"],
            device=device,
            normalize_output=True,
            normalized_data=True,
        )
        encode_decode_return_z = _encode_decode_return_z_variant(model_mod, ae, arrays["target"], device=device)
        target_te = _te_align_airfoils(arrays["target"])
        init_te = _te_align_airfoils(arrays["init"])
        z_target_te = model_mod.encode_airfoils(ae, target_te, device=device)
        z_init_te = model_mod.encode_airfoils(ae, init_te, device=device)
        recon_target_te = _decode_z(model_mod, ae, z_target_te, device=device)
        forward_target_te = _forward_reconstruct(model_mod, ae, target_te, device=device)
        diagnostics["splits"][split] = {
            "n_pairs": int(len(z_target)),
            "n_case_nums": int(len(np.unique(arrays["case_nums"]))),
            "target_latent": _latent_summary("target", z_target),
            "init_latent": _latent_summary("init", z_init),
            "delta_latent": _latent_summary("target_minus_init", z_delta),
            "latent_baselines": {
                "init_to_target_mse": float(np.mean((z_init - z_target) ** 2)),
                "init_to_target_mae": float(np.mean(np.abs(z_init - z_target))),
                "delta_l2_mean": float(np.mean(np.linalg.norm(z_delta.reshape(len(z_delta), -1), axis=1))),
                "target_global_std": float(np.std(z_target)),
                "delta_global_std": float(np.std(z_delta)),
                "target_mean_abs_vs_unit_prior": float(np.mean(np.abs(np.mean(z_target, axis=0)))),
                "target_coord_std_abs_error_vs_unit_prior": float(np.mean(np.abs(np.std(z_target, axis=0) - 1.0))),
            },
            "xy_baselines": {
                "ae_forward_target_reconstruction": _xy_metrics(forward_target, arrays["target"]),
                "ae_oracle_target_reconstruction": _xy_metrics(recon_target, arrays["target"]),
                "ae_encode_decode_physical_target_reconstruction": _xy_metrics(encode_decode_physical, arrays["target"]),
                "ae_encode_decode_normalized_target_reconstruction": _xy_metrics(encode_decode_normalized, arrays["target"]),
                "ae_encode_decode_return_z_target_reconstruction": _xy_metrics(encode_decode_return_z, arrays["target"]),
                "decoded_init_vs_target": _xy_metrics(recon_init_as_target, arrays["target"]),
                "te_aligned_ae_forward_target_reconstruction": _xy_metrics(forward_target_te, target_te),
                "te_aligned_ae_oracle_target_reconstruction": _xy_metrics(recon_target_te, target_te),
            },
        }

        _per_coordinate_table(
            z_target=z_target,
            z_init=z_init,
            out_csv=output_dir / f"latent_coordinate_stats_{split}.csv",
        )

    diagnostics["ridge_signal_audit"] = {
        "definition": "Linear ridge from conditions to latent targets. Low R2 means the DDM cannot solve the task from conditions alone; init latent should carry most geometry.",
        "condition_names": ["mach", "reynolds", "cl_target", "area_min"],
        "alpha": args.ridge_alpha,
        "condition_to_target_z": _ridge_r2(
            encoded["train"]["conditions"],
            encoded["train"]["target"],
            encoded["test"]["conditions"],
            encoded["test"]["target"],
            args.ridge_alpha,
        ),
        "condition_to_delta_z": _ridge_r2(
            encoded["train"]["conditions"],
            encoded["train"]["delta"],
            encoded["test"]["conditions"],
            encoded["test"]["delta"],
            args.ridge_alpha,
        ),
    }

    train_target_std = np.std(encoded["train"]["target"], axis=0)
    train_delta_std = np.std(encoded["train"]["delta"], axis=0)
    diagnostics["failure_hypotheses"] = {
        "latent_prior_mismatch": {
            "signal": "DDM samples from N(0,1), but many AE latent coordinates may be near-constant or far from unit scale.",
            "target_coord_std_frac_lt_0p01": float(np.mean(train_target_std < 0.01)),
            "target_coord_std_median": float(np.median(train_target_std)),
            "target_coord_mean_abs_mean": float(np.mean(np.abs(np.mean(encoded["train"]["target"], axis=0)))),
        },
        "absolute_target_vs_delta_target": {
            "signal": "If target z is mostly copied from init z, predicting delta_z may be easier than denoising absolute target z.",
            "delta_coord_std_median": float(np.median(train_delta_std)),
            "delta_to_target_global_std_ratio": float(np.std(encoded["train"]["delta"]) / max(np.std(encoded["train"]["target"]), 1e-12)),
            "init_to_target_latent_mse": float(np.mean((encoded["train"]["init"] - encoded["train"]["target"]) ** 2)),
        },
        "ae_oracle_floor": {
            "signal": "Generation MSE cannot beat the AE target reconstruction floor unless decoded latent lands even closer than encode/decode target.",
            "train_ae_oracle_xy_mse": diagnostics["splits"]["train"]["xy_baselines"]["ae_oracle_target_reconstruction"]["xy_mse"],
            "test_ae_oracle_xy_mse": diagnostics["splits"]["test"]["xy_baselines"]["ae_oracle_target_reconstruction"]["xy_mse"],
            "test_ae_forward_xy_mse": diagnostics["splits"]["test"]["xy_baselines"]["ae_forward_target_reconstruction"]["xy_mse"],
            "test_ae_encode_decode_physical_xy_mse": diagnostics["splits"]["test"]["xy_baselines"]["ae_encode_decode_physical_target_reconstruction"]["xy_mse"],
            "test_ae_encode_decode_normalized_xy_mse": diagnostics["splits"]["test"]["xy_baselines"]["ae_encode_decode_normalized_target_reconstruction"]["xy_mse"],
            "test_ae_encode_decode_return_z_xy_mse": diagnostics["splits"]["test"]["xy_baselines"]["ae_encode_decode_return_z_target_reconstruction"]["xy_mse"],
            "test_te_aligned_ae_oracle_xy_mse": diagnostics["splits"]["test"]["xy_baselines"]["te_aligned_ae_oracle_target_reconstruction"]["xy_mse"],
            "test_te_aligned_ae_forward_xy_mse": diagnostics["splits"]["test"]["xy_baselines"]["te_aligned_ae_forward_target_reconstruction"]["xy_mse"],
        },
    }

    diagnostics_path = output_dir / "diagnostics.json"
    with diagnostics_path.open("w") as handle:
        json.dump(diagnostics, handle, indent=2, default=_json_default)

    print(f"[debug] wrote {diagnostics_path}")
    print(f"[debug] wrote {output_dir / 'latent_coordinate_stats_train.csv'}")
    print(f"[debug] wrote {output_dir / 'latent_coordinate_stats_test.csv'}")
    print("[debug] key checks:")
    fh = diagnostics["failure_hypotheses"]
    print(
        "  prior mismatch:",
        f"target_std_median={fh['latent_prior_mismatch']['target_coord_std_median']:.4g}",
        f"frac_std<0.01={fh['latent_prior_mismatch']['target_coord_std_frac_lt_0p01']:.3f}",
    )
    print(
        "  AE floor:",
        f"test_oracle_xy_mse={fh['ae_oracle_floor']['test_ae_oracle_xy_mse']:.6e}",
        f"test_forward_xy_mse={fh['ae_oracle_floor']['test_ae_forward_xy_mse']:.6e}",
        f"encdec_phys={fh['ae_oracle_floor']['test_ae_encode_decode_physical_xy_mse']:.6e}",
        f"encdec_norm={fh['ae_oracle_floor']['test_ae_encode_decode_normalized_xy_mse']:.6e}",
        f"encdec_return_z={fh['ae_oracle_floor']['test_ae_encode_decode_return_z_xy_mse']:.6e}",
        f"te_oracle_xy_mse={fh['ae_oracle_floor']['test_te_aligned_ae_oracle_xy_mse']:.6e}",
        f"te_forward_xy_mse={fh['ae_oracle_floor']['test_te_aligned_ae_forward_xy_mse']:.6e}",
    )
    print(
        "  delta target:",
        f"delta/std ratio={fh['absolute_target_vs_delta_target']['delta_to_target_global_std_ratio']:.3f}",
        f"init_to_target_latent_mse={fh['absolute_target_vs_delta_target']['init_to_target_latent_mse']:.6e}",
    )


if __name__ == "__main__":
    main()
