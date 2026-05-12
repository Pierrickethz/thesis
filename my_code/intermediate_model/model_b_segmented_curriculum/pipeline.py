from pathlib import Path

import numpy as np
import pandas as pd

try:
    if __package__:
        from . import model
    else:
        raise ImportError
except Exception:
    import importlib.util
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    spec = importlib.util.spec_from_file_location("model_b_segmented_curriculum_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)


FRACTION = 100
repo_root = Path(__file__).resolve().parents[3]
local_root = Path(__file__).resolve().parent


def resolve_existing_dir(*candidates):
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return Path(candidates[0])


data_dir_b = resolve_existing_dir(
    "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data",
    repo_root / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
)
output_root_b = local_root / "outputs"

batch_size = 32
seed = 42


def calc_polygon_area(points_xy: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32)
    x = pts[0]
    y = pts[1]
    return float(0.5 * abs(np.sum(x[:-1] * y[1:]) + x[-1] * y[0] - np.sum(y[:-1] * x[1:]) - y[-1] * x[0]))


def _initial_area_by_case(df_split, airfoils_np):
    area_by_case = {}
    for case_num, case_df in df_split.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num")
        init_rows = case_df.loc[case_df["initial"] == 1]
        row = init_rows.iloc[0] if not init_rows.empty else case_df.iloc[0]
        area_by_case[int(case_num)] = calc_polygon_area(airfoils_np[int(row["_row_idx"])])
    return area_by_case


def _conditions_for_rows(df_split, row_indices, area_by_case):
    rows = df_split.loc[row_indices]
    area_initial = np.asarray([area_by_case[int(case_num)] for case_num in rows["case_num"]], dtype=np.float32)
    min_area = rows["area_target"].to_numpy(dtype=np.float32) * area_initial
    return np.column_stack(
        [
            rows["mach"].to_numpy(dtype=np.float32),
            rows["reynolds"].to_numpy(dtype=np.float32),
            rows["cl_target"].to_numpy(dtype=np.float32),
            min_area.astype(np.float32),
        ]
    ).astype(np.float32)


def _mirror_lower_idx(idx: int, n_points: int) -> int:
    return int(max(0, min(n_points - 1, n_points - 1 - int(idx))))


def _segment_surface_indices(n_points: int):
    if n_points < 12:
        all_idx = np.arange(n_points, dtype=np.int64)
        return {"global": all_idx}

    upper_end = n_points // 2
    upper_idx = np.arange(0, upper_end + 1, dtype=np.int64)
    lower_idx = np.arange(upper_end + 1, n_points, dtype=np.int64)

    tip_count = max(3, int(round(len(upper_idx) * model.SEGMENT_POINT_FRACTION)))
    tail_count = max(3, int(round(len(upper_idx) * model.SEGMENT_TAIL_FRACTION)))

    tip_upper = upper_idx[:tip_count]
    tail_upper = upper_idx[-tail_count:]
    tip_lower = lower_idx[-tip_count:] if len(lower_idx) else np.array([], dtype=np.int64)
    tail_lower = lower_idx[:tail_count] if len(lower_idx) else np.array([], dtype=np.int64)

    upper_core = upper_idx[tip_count:max(tip_count, len(upper_idx) - tail_count)]
    lower_core = lower_idx[min(tail_count, len(lower_idx)):max(min(tail_count, len(lower_idx)), len(lower_idx) - tip_count)]
    upper_split = len(upper_core) // 2
    lower_split = len(lower_core) // 2

    return {
        "tip_core": np.concatenate([tip_upper, tip_lower]).astype(np.int64),
        "tail_core": np.concatenate([tail_upper, tail_lower]).astype(np.int64),
        "front_upper": np.asarray(upper_core[:upper_split], dtype=np.int64),
        "front_lower": np.asarray(lower_core[lower_split:], dtype=np.int64),
        "back_upper": np.asarray(upper_core[upper_split:], dtype=np.int64),
        "back_lower": np.asarray(lower_core[:lower_split], dtype=np.int64),
        "upper_idx": upper_idx,
        "lower_idx": lower_idx,
    }


def _discrete_curvature(points_xy: np.ndarray, indices: np.ndarray) -> float:
    idx = np.asarray(indices, dtype=np.int64)
    if len(idx) < 3:
        return 0.0
    pts = np.asarray(points_xy, dtype=np.float32).T
    pts_sel = pts[idx]
    d2 = pts_sel[:-2] - 2.0 * pts_sel[1:-1] + pts_sel[2:]
    return float(np.mean(np.linalg.norm(d2, axis=1))) if len(d2) else 0.0


def _segment_thickness(points_xy: np.ndarray, upper_indices: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32)
    y = pts[1]
    n_points = pts.shape[1]
    vals = []
    for idx in np.asarray(upper_indices, dtype=np.int64):
        low_idx = _mirror_lower_idx(int(idx), n_points)
        vals.append(abs(float(y[int(idx)] - y[low_idx])))
    return float(np.mean(vals)) if vals else 0.0


def _tip_radius(points_xy: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32).T
    if len(pts) < 3:
        return 0.0
    a = pts[0]
    b = pts[1]
    c = pts[2]
    ab = np.linalg.norm(a - b)
    bc = np.linalg.norm(b - c)
    ca = np.linalg.norm(c - a)
    area = 0.5 * abs(np.cross(b - a, c - a))
    if area < 1e-8:
        return 0.0
    return float((ab * bc * ca) / max(4.0 * area, 1e-8))


def _tail_angle(points_xy: np.ndarray, upper_idx: np.ndarray, lower_idx: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32)
    x = pts[0]
    y = pts[1]
    angles = []
    if len(upper_idx) >= 2:
        i0, i1 = int(upper_idx[-2]), int(upper_idx[-1])
        angles.append(np.arctan2(float(y[i1] - y[i0]), float(x[i1] - x[i0] + 1e-8)))
    if len(lower_idx) >= 2:
        i0, i1 = int(lower_idx[0]), int(lower_idx[1])
        angles.append(np.arctan2(float(y[i1] - y[i0]), float(x[i1] - x[i0] + 1e-8)))
    return float(np.mean(np.abs(angles))) if angles else 0.0


def _local_segment_features(points_xy: np.ndarray) -> np.ndarray:
    seg = _segment_surface_indices(points_xy.shape[1])
    front_upper = seg["front_upper"]
    front_lower = seg["front_lower"]
    back_upper = seg["back_upper"]
    back_lower = seg["back_lower"]
    upper_idx = seg["upper_idx"]
    tip_count = max(3, int(round(len(upper_idx) * model.SEGMENT_POINT_FRACTION)))
    tail_count = max(3, int(round(len(upper_idx) * model.SEGMENT_TAIL_FRACTION)))
    tip_upper = upper_idx[:tip_count]
    tail_upper = upper_idx[-tail_count:]
    lower_idx = seg["lower_idx"]
    tail_lower = lower_idx[:tail_count] if len(lower_idx) else np.array([], dtype=np.int64)

    features = np.asarray(
        [
            _tip_radius(points_xy),
            _discrete_curvature(points_xy, tip_upper),
            _segment_thickness(points_xy, tip_upper),
            _discrete_curvature(points_xy, front_upper),
            _segment_thickness(points_xy, front_upper),
            _discrete_curvature(points_xy, front_lower),
            _segment_thickness(points_xy, np.asarray([_mirror_lower_idx(int(i), points_xy.shape[1]) for i in front_lower], dtype=np.int64)),
            _discrete_curvature(points_xy, back_upper),
            _segment_thickness(points_xy, back_upper),
            _discrete_curvature(points_xy, back_lower),
            _segment_thickness(points_xy, np.asarray([_mirror_lower_idx(int(i), points_xy.shape[1]) for i in back_lower], dtype=np.int64)),
            _tail_angle(points_xy, tail_upper, tail_lower),
            _segment_thickness(points_xy, tail_upper),
        ],
        dtype=np.float32,
    )
    return features


def _local_features_for_rows(airfoils_np, row_indices):
    return np.asarray([_local_segment_features(airfoils_np[int(row_idx)]) for row_idx in row_indices], dtype=np.float32)


def build_bezier_model_b_trajectory_data(df_split, airfoils_split, step_compression: int, split_name: str):
    df_split = df_split.reset_index(drop=True).copy()
    airfoils_np = np.asarray(airfoils_split, dtype=np.float32)
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)
    area_by_case = _initial_area_by_case(df_split, airfoils_np)

    pair_curr_idx = []
    pair_next_idx = []
    pair_case_nums = []
    pair_slice_curr = []
    pair_slice_next = []

    case_start_idx = []
    case_first_next_idx = []
    case_final_idx = []
    case_inference_steps = []
    case_rollout_row_indices = []
    case_nums = []

    for case_num, case_df in df_split.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num")
        slice_to_row = {}
        for _, row in case_df.iterrows():
            slice_to_row.setdefault(int(row["slice_num"]), int(row["_row_idx"]))
        if not slice_to_row:
            continue

        slices = sorted(slice_to_row.keys())
        for slice_curr in slices:
            slice_next = slice_curr + step_compression
            if slice_next in slice_to_row:
                pair_curr_idx.append(slice_to_row[slice_curr])
                pair_next_idx.append(slice_to_row[slice_next])
                pair_case_nums.append(int(case_num))
                pair_slice_curr.append(slice_curr)
                pair_slice_next.append(slice_next)

        start_rows = case_df.loc[case_df["initial"] == 1]
        start_slice = int(start_rows["slice_num"].min()) if not start_rows.empty else int(slices[0])
        first_next_slice = start_slice + step_compression
        final_rows = case_df.loc[case_df["final"] == 1].sort_values("slice_num")
        final_slice = int(final_rows.iloc[-1]["slice_num"]) if not final_rows.empty else int(slices[-1])

        if start_slice not in slice_to_row or first_next_slice not in slice_to_row or final_slice not in slice_to_row:
            continue

        rollout_slices = [slice_num for slice_num in range(start_slice, final_slice + 1, step_compression) if slice_num in slice_to_row]
        if not rollout_slices or rollout_slices[-1] != final_slice:
            rollout_slices.append(final_slice)
        rollout_rows = [slice_to_row[slice_num] for slice_num in rollout_slices]
        if len(rollout_rows) < 2:
            continue

        case_start_idx.append(slice_to_row[start_slice])
        case_first_next_idx.append(slice_to_row[first_next_slice])
        case_final_idx.append(slice_to_row[final_slice])
        case_inference_steps.append(len(rollout_rows) - 1)
        case_rollout_row_indices.append(rollout_rows)
        case_nums.append(int(case_num))

    if len(pair_curr_idx) == 0:
        raise RuntimeError(f"No Bezier Model B Segmented Curriculum trajectory pairs found in split '{split_name}'.")

    return {
        "pair_curr_airfoils_np": airfoils_np[pair_curr_idx],
        "pair_next_airfoils_np": airfoils_np[pair_next_idx],
        "pair_conditions_np": _conditions_for_rows(df_split, pair_curr_idx, area_by_case),
        "pair_next_conditions_np": _conditions_for_rows(df_split, pair_next_idx, area_by_case),
        "pair_local_features_np": _local_features_for_rows(airfoils_np, pair_curr_idx),
        "pair_alpha_np": df_split.loc[pair_curr_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "pair_next_alpha_np": df_split.loc[pair_next_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "pair_case_nums_np": np.asarray(pair_case_nums, dtype=np.int64),
        "pair_slice_curr_np": np.asarray(pair_slice_curr, dtype=np.int64),
        "pair_slice_next_np": np.asarray(pair_slice_next, dtype=np.int64),
        "case_init_airfoils_np": airfoils_np[case_start_idx],
        "case_first_next_airfoils_np": airfoils_np[case_first_next_idx],
        "case_final_airfoils_np": airfoils_np[case_final_idx],
        "case_conditions_np": _conditions_for_rows(df_split, case_start_idx, area_by_case),
        "case_final_conditions_np": _conditions_for_rows(df_split, case_final_idx, area_by_case),
        "case_local_features_np": _local_features_for_rows(airfoils_np, case_start_idx),
        "case_alpha_np": df_split.loc[case_start_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "case_final_alpha_np": df_split.loc[case_final_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "case_rollout_conditions_list": [
            _conditions_for_rows(df_split, row_indices, area_by_case) for row_indices in case_rollout_row_indices
        ],
        "case_rollout_local_features_list": [
            _local_features_for_rows(airfoils_np, row_indices) for row_indices in case_rollout_row_indices
        ],
        "case_rollout_alpha_list": [
            df_split.loc[row_indices, ["alpha"]].to_numpy(dtype=np.float32) for row_indices in case_rollout_row_indices
        ],
        "case_inference_steps_np": np.asarray(case_inference_steps, dtype=np.int64),
        "case_nums_np": np.asarray(case_nums, dtype=np.int64),
        "num_pairs": int(len(pair_curr_idx)),
        "num_cases": int(len(case_nums)),
    }


def prepare_data_b():
    model.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_b / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_b / "train_test_val_airfoils.pkl")

    train_trajectory = build_bezier_model_b_trajectory_data(df_train, airfoils_train, model.STEP_COMPRESSION, "train")
    val_trajectory = build_bezier_model_b_trajectory_data(df_val, airfoils_val, model.STEP_COMPRESSION, "val")
    test_trajectory = build_bezier_model_b_trajectory_data(df_test, airfoils_test, model.STEP_COMPRESSION, "test")

    return {
        "airfoils_train_np": np.asarray(airfoils_train, dtype=np.float32),
        "airfoils_val_np": np.asarray(airfoils_val, dtype=np.float32),
        "airfoils_test_np": np.asarray(airfoils_test, dtype=np.float32),
        "train_trajectory": train_trajectory,
        "val_trajectory": val_trajectory,
        "test_trajectory": test_trajectory,
    }


def main(fraction: int = FRACTION):
    prepared_b = prepare_data_b()
    fraction = 100
    print(f"\nRunning model_b_segmented_curriculum fraction {fraction}%")
    model.DATA_DIR = str(data_dir_b)
    model.TRAIN_FRACTION = fraction
    model.OUTPUT_DIR = str(output_root_b / "frac100")
    model.SEED = seed
    model.BATCH_SIZE = batch_size
    model.main(prepared_b)
    print(f"model_b_segmented_curriculum output: {Path(model.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
