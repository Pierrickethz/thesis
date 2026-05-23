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
    spec = importlib.util.spec_from_file_location("model_b_onestep_model", _THIS_DIR / "model.py")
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


def _initial_row_by_case(df_split):
    initial_row_by_case = {}
    for case_num, case_df in df_split.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num")
        init_rows = case_df.loc[case_df["initial"] == 1]
        row = init_rows.iloc[0] if not init_rows.empty else case_df.iloc[0]
        initial_row_by_case[int(case_num)] = row
    return initial_row_by_case


_CD_P01: float | None = None
_CD_P99: float | None = None


def _conditions_for_rows(df_split, row_indices, area_by_case, initial_row_by_case):
    """Build 7D condition vector per row.

    Static (from initial row): mach, reynolds, cl_target
    Computed: progress
    Dynamic (from current slice): cl_con, area_con, cd_val (winsorized)

    Order matches CONDITION_COLUMN_NAMES_FULL in model.py.
    """
    rows = df_split.loc[row_indices]

    # Static: always from initial row of the case
    static_rows = [initial_row_by_case[int(cn)] for cn in rows["case_num"]]
    mach      = np.asarray([r["mach"]      for r in static_rows], dtype=np.float32)
    reynolds  = np.asarray([r["reynolds"]  for r in static_rows], dtype=np.float32)
    cl_target = np.asarray([r["cl_target"] for r in static_rows], dtype=np.float32)

    # Progress: rank within saved slices per case, normalized to [0, 1].
    # Old approach used (slice_num - min) / (max - min), which collapses to ~0 for 99%
    # of pairs because slice_num for the final converged design can be 50-400 while the
    # dense early-trajectory slices live in [0, 25]. Rank-based progress gives a uniform
    # [0, 1] signal that actually tells the model "where in the trajectory we are."
    progress = np.zeros(len(rows), dtype=np.float32)
    for case_num in rows["case_num"].astype(int).unique():
        case_mask = rows["case_num"].to_numpy(dtype=np.int64) == int(case_num)
        case_rows_full = df_split.loc[df_split["case_num"] == int(case_num)]
        slice_vals = case_rows_full["slice_num"].to_numpy(dtype=np.int64)
        if len(slice_vals) == 0:
            continue
        sorted_unique = np.sort(np.unique(slice_vals))
        denom = max(len(sorted_unique) - 1, 1)
        row_slices = rows.loc[case_mask, "slice_num"].to_numpy(dtype=np.int64)
        ranks = np.searchsorted(sorted_unique, row_slices)
        progress[case_mask] = np.clip(ranks.astype(np.float32) / float(denom), 0.0, 1.0)

    # Dynamic fields source — supervisor's instruction: condition at every step on the
    # *initial* values, not on the slice's own values. With USE_INITIAL_CONDITIONS_ONLY,
    # cl_con / area_con / cd_val are read from the initial row of the case (same for every slice).
    use_initial_for_dynamic = bool(getattr(model, "USE_INITIAL_CONDITIONS_ONLY", False))
    if use_initial_for_dynamic:
        cl_con_col   = np.asarray([r["cl_con"]   for r in static_rows], dtype=np.float32)
        area_con_col = np.asarray([r["area_con"] for r in static_rows], dtype=np.float32)
        cd_col       = np.asarray([r["cd_val"]   for r in static_rows], dtype=np.float32)
    else:
        cl_con_col   = rows["cl_con"].to_numpy(dtype=np.float32)
        area_con_col = rows["area_con"].to_numpy(dtype=np.float32)
        cd_col       = rows["cd_val"].to_numpy(dtype=np.float32)
    if _CD_P01 is not None and _CD_P99 is not None:
        cd_col = np.clip(cd_col, _CD_P01, _CD_P99)

    return np.column_stack(
        [mach, reynolds, cl_target, progress, cl_con_col, area_con_col, cd_col]
    ).astype(np.float32)


def build_bezier_model_b_trajectory_data(df_split, airfoils_split, step_compression, split_name: str):
    """step_compression: int OR list of ints. If a list, pairs are generated at each compression
    (data augmentation). The rollout / inference still uses the first/canonical value.
    """
    if isinstance(step_compression, (list, tuple)):
        step_compressions = [int(s) for s in step_compression]
    else:
        step_compressions = [int(step_compression)]
    rollout_step_compression = step_compressions[0]

    df_split = df_split.reset_index(drop=True).copy()
    airfoils_np = np.asarray(airfoils_split, dtype=np.float32)
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)
    area_by_case = _initial_area_by_case(df_split, airfoils_np)
    initial_row_by_case = _initial_row_by_case(df_split)

    pair_curr_idx = []
    pair_next_idx = []
    pair_case_nums = []
    pair_slice_curr = []
    pair_slice_next = []
    pair_step_compressions = []

    case_start_idx = []
    case_first_next_idx = []
    case_final_idx = []
    case_inference_steps = []
    case_rollout_row_indices = []
    case_rollout_slices = []
    case_nums = []

    pair_mode = getattr(model, "TRAJECTORY_PAIR_MODE", "local_step")

    for case_num, case_df in df_split.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num")
        slice_to_row = {}
        for _, row in case_df.iterrows():
            slice_to_row.setdefault(int(row["slice_num"]), int(row["_row_idx"]))
        if not slice_to_row:
            continue
        slices = sorted(slice_to_row.keys())

        start_rows = case_df.loc[case_df["initial"] == 1]
        start_slice = int(start_rows["slice_num"].min()) if not start_rows.empty else int(slices[0])
        first_next_slice = start_slice + rollout_step_compression
        final_rows = case_df.loc[case_df["final"] == 1].sort_values("slice_num")
        final_slice = int(final_rows.iloc[-1]["slice_num"]) if not final_rows.empty else int(slices[-1])

        if start_slice not in slice_to_row or final_slice not in slice_to_row:
            continue

        if pair_mode == "init_to_final":
            if final_slice <= start_slice:
                continue
            pair_curr_idx.append(slice_to_row[start_slice])
            pair_next_idx.append(slice_to_row[final_slice])
            pair_case_nums.append(int(case_num))
            pair_slice_curr.append(start_slice)
            pair_slice_next.append(final_slice)
            pair_step_compressions.append(final_slice - start_slice)
        elif pair_mode == "curr_to_final":
            for slice_curr in slices:
                if slice_curr >= final_slice:
                    continue
                pair_curr_idx.append(slice_to_row[slice_curr])
                pair_next_idx.append(slice_to_row[final_slice])
                pair_case_nums.append(int(case_num))
                pair_slice_curr.append(slice_curr)
                pair_slice_next.append(final_slice)
                pair_step_compressions.append(final_slice - slice_curr)
        else:
            for sc in step_compressions:
                for slice_curr in slices:
                    slice_next = slice_curr + sc
                    if slice_next in slice_to_row:
                        pair_curr_idx.append(slice_to_row[slice_curr])
                        pair_next_idx.append(slice_to_row[slice_next])
                        pair_case_nums.append(int(case_num))
                        pair_slice_curr.append(slice_curr)
                        pair_slice_next.append(slice_next)
                        pair_step_compressions.append(sc)

            # Fix 2: orphan-final pair. The final converged design typically lives at a
            # slice_num far from its predecessor (e.g. ...90, 92, 370 — 370 is isolated).
            # Local-step pair generation never creates a transition TO it, so the model
            # never sees the "near-converged -> converged" jump. Add it explicitly here.
            if len(slices) >= 2:
                second_last = slices[-2]
                last_slice = slices[-1]
                already_have_pair = any(
                    second_last + sc == last_slice for sc in step_compressions
                ) and last_slice in slice_to_row
                if not already_have_pair:
                    pair_curr_idx.append(slice_to_row[second_last])
                    pair_next_idx.append(slice_to_row[last_slice])
                    pair_case_nums.append(int(case_num))
                    pair_slice_curr.append(second_last)
                    pair_slice_next.append(last_slice)
                    pair_step_compressions.append(last_slice - second_last)

        if first_next_slice not in slice_to_row:
            first_next_slice = final_slice

        if pair_mode in {"init_to_final", "curr_to_final"}:
            rollout_slices = [start_slice, final_slice]
        else:
            rollout_slices = [slice_num for slice_num in range(start_slice, final_slice + 1, rollout_step_compression) if slice_num in slice_to_row]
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
        case_rollout_slices.append(rollout_slices)
        case_nums.append(int(case_num))

    if len(pair_curr_idx) == 0:
        raise RuntimeError(f"No Bezier Model B trajectory pairs found in split '{split_name}'.")

    return {
        "pair_curr_airfoils_np": airfoils_np[pair_curr_idx],
        "pair_next_airfoils_np": airfoils_np[pair_next_idx],
        "pair_conditions_np": _conditions_for_rows(df_split, pair_curr_idx, area_by_case, initial_row_by_case),
        "pair_next_conditions_np": _conditions_for_rows(df_split, pair_next_idx, area_by_case, initial_row_by_case),
        "pair_alpha_np": df_split.loc[pair_curr_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "pair_next_alpha_np": df_split.loc[pair_next_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "pair_case_nums_np": np.asarray(pair_case_nums, dtype=np.int64),
        "pair_slice_curr_np": np.asarray(pair_slice_curr, dtype=np.int64),
        "pair_slice_next_np": np.asarray(pair_slice_next, dtype=np.int64),
        "pair_step_compressions_np": np.asarray(pair_step_compressions, dtype=np.int64),
        "case_init_airfoils_np": airfoils_np[case_start_idx],
        "case_first_next_airfoils_np": airfoils_np[case_first_next_idx],
        "case_final_airfoils_np": airfoils_np[case_final_idx],
        "case_conditions_np": _conditions_for_rows(df_split, case_start_idx, area_by_case, initial_row_by_case),
        "case_final_conditions_np": _conditions_for_rows(df_split, case_final_idx, area_by_case, initial_row_by_case),
        "case_alpha_np": df_split.loc[case_start_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "case_final_alpha_np": df_split.loc[case_final_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "case_rollout_conditions_list": [
            _conditions_for_rows(df_split, row_indices, area_by_case, initial_row_by_case) for row_indices in case_rollout_row_indices
        ],
        "case_rollout_slices_list": [
            np.asarray(slices, dtype=np.int64) for slices in case_rollout_slices
        ],
        "case_rollout_alpha_list": [
            df_split.loc[row_indices, ["alpha"]].to_numpy(dtype=np.float32) for row_indices in case_rollout_row_indices
        ],
        "case_inference_steps_np": np.asarray(case_inference_steps, dtype=np.int64),
        "case_nums_np": np.asarray(case_nums, dtype=np.int64),
        "num_pairs": int(len(pair_curr_idx)),
        "num_cases": int(len(case_nums)),
        "pair_mode": str(pair_mode),
    }


def prepare_data_b():
    global _CD_P01, _CD_P99

    model.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_b / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_b / "train_test_val_airfoils.pkl")

    # Guard: verify that the required dynamic condition columns are present.
    required_cols = ["cl_con", "area_con", "cd_val", "alpha"]
    missing = [c for c in required_cols if c not in df_train.columns]
    if missing:
        raise RuntimeError(
            f"model_b_onestep pipeline: required columns missing from pkl: {missing}. "
            f"Available columns: {sorted(df_train.columns.tolist())}"
        )

    # Winsorize cd_val using train-set 1st/99th percentiles (computed once, applied to all splits)
    _CD_P01 = float(np.percentile(df_train["cd_val"].to_numpy(dtype=np.float32), 1))
    _CD_P99 = float(np.percentile(df_train["cd_val"].to_numpy(dtype=np.float32), 99))
    print(f"cd_val winsorization: [{_CD_P01:.4f}, {_CD_P99:.4f}]")

    train_trajectory = build_bezier_model_b_trajectory_data(df_train, airfoils_train, getattr(model, "MULTI_STEP_COMPRESSIONS", [model.STEP_COMPRESSION]), "train")
    val_trajectory = build_bezier_model_b_trajectory_data(df_val, airfoils_val, getattr(model, "MULTI_STEP_COMPRESSIONS", [model.STEP_COMPRESSION]), "val")
    test_trajectory = build_bezier_model_b_trajectory_data(df_test, airfoils_test, getattr(model, "MULTI_STEP_COMPRESSIONS", [model.STEP_COMPRESSION]), "test")

    return {
        "airfoils_train_np": np.asarray(airfoils_train, dtype=np.float32),
        "airfoils_val_np": np.asarray(airfoils_val, dtype=np.float32),
        "airfoils_test_np": np.asarray(airfoils_test, dtype=np.float32),
        "train_trajectory": train_trajectory,
        "val_trajectory": val_trajectory,
        "test_trajectory": test_trajectory,
    }


def main(fraction: int = FRACTION, output_dir: str | None = None):
    prepared_b = prepare_data_b()
    fraction = 100
    print(f"\nRunning model_b_onestep fraction {fraction}%")
    model.DATA_DIR = str(data_dir_b)
    model.TRAIN_FRACTION = fraction
    model.OUTPUT_DIR = str(output_dir) if output_dir is not None else str(output_root_b / "frac100")
    model.SEED = seed
    model.BATCH_SIZE = batch_size
    summary = model.main(prepared_b)
    print(f"model_b_onestep output: {Path(model.OUTPUT_DIR)}")
    return summary


if __name__ == "__main__":
    main()
