from pathlib import Path

import numpy as np
import pandas as pd

try:
    if __package__:
        from . import model
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import model


fractions = [100]
repo_root = Path(__file__).resolve().parents[3]
local_root = Path(__file__).resolve().parent


def resolve_existing_dir(*candidates):
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return Path(candidates[0])


data_dir_a = resolve_existing_dir(
    "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data",
    repo_root / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
)
output_root_a = local_root / "outputs"

batch_size = 32
seed = 42


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def calc_polygon_area(points_xy: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32)
    x = pts[0]
    y = pts[1]
    return float(0.5 * abs(np.sum(x[:-1] * y[1:]) + x[-1] * y[0] - np.sum(y[:-1] * x[1:]) - y[-1] * x[0]))


def _pair_conditions_for_rows(df_split, start_idx: np.ndarray, target_idx: np.ndarray, airfoils_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    start_airfoils_np = airfoils_np[start_idx]
    area_start = np.asarray([calc_polygon_area(start_airfoils_np[i]) for i in range(len(start_airfoils_np))], dtype=np.float32)
    area_target_ratio = df_split.loc[target_idx, "area_target"].to_numpy(dtype=np.float32)
    min_area = (area_target_ratio * area_start).astype(np.float32)
    conditions_np = np.column_stack(
        [
            df_split.loc[target_idx, "mach"].to_numpy(dtype=np.float32),
            df_split.loc[target_idx, "reynolds"].to_numpy(dtype=np.float32),
            df_split.loc[target_idx, "cl_target"].to_numpy(dtype=np.float32),
            min_area,
        ]
    ).astype(np.float32)
    return conditions_np, min_area


def _geometry_context_for_airfoils(airfoils_np: np.ndarray) -> np.ndarray:
    rows = []
    for xy in np.asarray(airfoils_np, dtype=np.float32):
        xy_r = model.renorm_airfoil(xy)
        stats = model.airfoil_statistics(xy_r) if xy_r is not None else None
        if stats is None:
            rows.append([np.nan, np.nan, np.nan, np.nan, np.nan, np.nan])
            continue
        area = calc_polygon_area(np.asarray(xy_r, dtype=np.float32))
        rows.append(
            [
                float(stats.get("max_thickness", np.nan)),
                float(stats.get("x_max_thickness", np.nan)),
                float(stats.get("max_camber_abs", np.nan)),
                float(stats.get("x_max_camber_abs", np.nan)),
                float(stats.get("le_thickness_mean", np.nan)),
                float(area),
            ]
        )
    geom = np.asarray(rows, dtype=np.float32)
    if len(geom) == 0:
        return geom
    col_means = np.nanmean(geom, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0).astype(np.float32)
    nan_mask = ~np.isfinite(geom)
    if np.any(nan_mask):
        geom[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    return geom.astype(np.float32)


def build_model_a_pairs(df_split, airfoils_split, split_name: str):
    df_split = df_split.reset_index(drop=True).copy()
    airfoils_np = np.asarray(airfoils_split, dtype=np.float32)
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)

    pair_mode = getattr(model, "PAIR_MODE", "init_to_final")
    pair_start_idx = []
    pair_target_idx = []
    pair_case_nums = []
    pair_stage = []
    pair_start_slice = []
    pair_target_slice = []
    pair_final_slice = []

    for case_num, case_df in df_split.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num").reset_index(drop=True)
        if case_df.empty:
            continue
        init_candidates = case_df.index[case_df["initial"] == 1].tolist()
        final_candidates = case_df.index[case_df["final"] == 1].tolist()
        init_pos = int(init_candidates[0]) if init_candidates else 0
        final_pos = int(final_candidates[-1]) if final_candidates else int(len(case_df) - 1)
        if final_pos <= init_pos:
            continue

        if pair_mode == "init_half_half_final":
            half_pos = int((init_pos + final_pos) // 2)
            if half_pos <= init_pos or half_pos >= final_pos:
                stages = [(init_pos, final_pos, "init_to_final_fallback")]
            else:
                stages = [
                    (init_pos, half_pos, "init_to_half"),
                    (half_pos, final_pos, "half_to_final"),
                ]
        elif pair_mode == "multi_horizon":
            fractions = tuple(float(v) for v in getattr(model, "MULTI_HORIZON_FRACTIONS", (0.5, 0.25, 0.125)))
            use_random_one = bool(getattr(model, "MULTI_HORIZON_RANDOM_ONE_PER_START", True))
            stages = []
            rng_case = np.random.default_rng(seed=int(case_num))
            for start_pos in range(init_pos, final_pos):
                remaining = final_pos - start_pos
                candidates = []
                for frac in fractions:
                    offset = max(1, int(round(remaining * frac)))
                    target_pos = min(final_pos, start_pos + offset)
                    if target_pos <= start_pos:
                        continue
                    if frac >= 0.375:
                        stage_name = "horizon_medium"
                    elif frac >= 0.1875:
                        stage_name = "horizon_short"
                    else:
                        stage_name = "horizon_local"
                    candidates.append((start_pos, target_pos, stage_name))
                local_target = min(final_pos, start_pos + 1)
                if local_target > start_pos:
                    candidates.append((start_pos, local_target, "horizon_local"))

                dedup = {}
                for s_pos, t_pos, stage_name in candidates:
                    dedup[(t_pos, stage_name)] = (s_pos, t_pos, stage_name)
                candidates = sorted(dedup.values(), key=lambda x: (x[1], x[2]))
                if not candidates:
                    continue

                if use_random_one:
                    bucket_order = ["horizon_medium", "horizon_short", "horizon_local"]
                    available = [c for c in candidates if c[2] in bucket_order]
                    if not available:
                        continue
                    start_rng = np.random.default_rng(seed=int(rng_case.integers(0, 2**31 - 1) + start_pos))
                    choice_idx = int(start_rng.integers(0, len(available)))
                    stages.append(available[choice_idx])
                else:
                    stages.extend(candidates)
        else:
            stages = [(init_pos, final_pos, "init_to_final")]

        for start_pos, target_pos, stage_name in stages:
            start_row = case_df.iloc[start_pos]
            target_row = case_df.iloc[target_pos]
            pair_start_idx.append(int(start_row["_row_idx"]))
            pair_target_idx.append(int(target_row["_row_idx"]))
            pair_case_nums.append(int(case_num))
            pair_stage.append(stage_name)
            pair_start_slice.append(int(start_row["slice_num"]))
            pair_target_slice.append(int(target_row["slice_num"]))
            pair_final_slice.append(int(case_df.iloc[final_pos]["slice_num"]))

    if not pair_start_idx:
        raise RuntimeError(f"No Model A pairs found in split '{split_name}'.")

    start_idx = np.asarray(pair_start_idx, dtype=np.int64)
    target_idx = np.asarray(pair_target_idx, dtype=np.int64)
    init_airfoils_np = airfoils_np[start_idx]
    target_airfoils_np = airfoils_np[target_idx]
    conditions_np, min_area = _pair_conditions_for_rows(df_split, start_idx, target_idx, airfoils_np)
    area_initial = np.asarray([calc_polygon_area(init_airfoils_np[i]) for i in range(len(init_airfoils_np))], dtype=np.float32)
    geometry_context_np = _geometry_context_for_airfoils(init_airfoils_np)

    return {
        "init_airfoils_np": init_airfoils_np,
        "target_airfoils_np": target_airfoils_np,
        "conditions_np": conditions_np,
        "geometry_context_np": geometry_context_np,
        "alpha_np": df_split.loc[target_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "area_initial_np": area_initial,
        "min_area_np": min_area,
        "pair_case_nums": np.asarray(pair_case_nums, dtype=np.int64),
        "pair_stage": np.asarray(pair_stage, dtype=object),
        "pair_start_slice": np.asarray(pair_start_slice, dtype=np.int64),
        "pair_target_slice": np.asarray(pair_target_slice, dtype=np.int64),
        "pair_final_slice": np.asarray(pair_final_slice, dtype=np.int64),
        "pair_mode": str(pair_mode),
        "num_pairs": int(len(start_idx)),
    }


def prepare_data_a():
    model.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_a / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_a / "train_test_val_airfoils.pkl")

    train_pairs = build_model_a_pairs(df_train, airfoils_train, "train")
    val_pairs = build_model_a_pairs(df_val, airfoils_val, "val")
    test_pairs = build_model_a_pairs(df_test, airfoils_test, "test")

    init_airfoils_train_np = train_pairs["init_airfoils_np"]
    target_airfoils_train_np = train_pairs["target_airfoils_np"]
    init_airfoils_val_np = val_pairs["init_airfoils_np"]
    target_airfoils_val_np = val_pairs["target_airfoils_np"]
    init_airfoils_test_np = test_pairs["init_airfoils_np"]
    target_airfoils_test_np = test_pairs["target_airfoils_np"]

    return {
        "all_airfoils_train_np": np.asarray(airfoils_train, dtype=np.float32),
        "all_airfoils_val_np": np.asarray(airfoils_val, dtype=np.float32),
        "all_airfoils_test_np": np.asarray(airfoils_test, dtype=np.float32),
        "init_airfoils_train_np": init_airfoils_train_np,
        "target_airfoils_train_np": target_airfoils_train_np,
        "init_airfoils_val_np": init_airfoils_val_np,
        "target_airfoils_val_np": target_airfoils_val_np,
        "init_airfoils_test_np": init_airfoils_test_np,
        "target_airfoils_test_np": target_airfoils_test_np,
        "c_train_np": train_pairs["conditions_np"],
        "c_val_np": val_pairs["conditions_np"],
        "c_test_np": test_pairs["conditions_np"],
        "alpha_train_np": train_pairs["alpha_np"],
        "alpha_val_np": val_pairs["alpha_np"],
        "alpha_test_np": test_pairs["alpha_np"],
        "geom_context_train_np": train_pairs["geometry_context_np"],
        "geom_context_val_np": val_pairs["geometry_context_np"],
        "geom_context_test_np": test_pairs["geometry_context_np"],
        "area_initial_train_np": train_pairs["area_initial_np"],
        "area_initial_val_np": val_pairs["area_initial_np"],
        "area_initial_test_np": test_pairs["area_initial_np"],
        "min_area_train_np": train_pairs["min_area_np"],
        "min_area_val_np": val_pairs["min_area_np"],
        "min_area_test_np": test_pairs["min_area_np"],
        "case_nums_train_np": train_pairs["pair_case_nums"],
        "case_nums_val_np": val_pairs["pair_case_nums"],
        "case_nums_test_np": test_pairs["pair_case_nums"],
        "pair_stage_train_np": train_pairs["pair_stage"],
        "pair_stage_val_np": val_pairs["pair_stage"],
        "pair_stage_test_np": test_pairs["pair_stage"],
        "pair_start_slice_train_np": train_pairs["pair_start_slice"],
        "pair_start_slice_val_np": val_pairs["pair_start_slice"],
        "pair_start_slice_test_np": test_pairs["pair_start_slice"],
        "pair_target_slice_train_np": train_pairs["pair_target_slice"],
        "pair_target_slice_val_np": val_pairs["pair_target_slice"],
        "pair_target_slice_test_np": test_pairs["pair_target_slice"],
        "pair_final_slice_train_np": train_pairs["pair_final_slice"],
        "pair_final_slice_val_np": val_pairs["pair_final_slice"],
        "pair_final_slice_test_np": test_pairs["pair_final_slice"],
        "pair_mode": train_pairs["pair_mode"],
    }


def main():
    prepared_a = prepare_data_a()
    for fraction in fractions:
        print(f"\nRunning model_multi_step fraction {fraction}%")
        model.DATA_DIR = str(data_dir_a)
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(output_root_a / f"frac{fraction}")
        model.LOADING_AE = False
        model.LOADING_DDM = False
        model.SEED = seed
        model.BATCH_SIZE = batch_size
        model.main(prepared_a)
        print(f"model_multi_step output: {Path(model.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
