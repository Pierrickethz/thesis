import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model

#Data Directory and output directory
repo_root = Path(__file__).resolve().parents[3]
local_root = Path(__file__).resolve().parent
data_dir_b = repo_root / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data"
output_root_b = local_root / "outputs"

#Global
batch_size = 32
seed = 42

#retrun initial row of dataframe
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

#shoelace-formula computing the area of the Airfoil contour
def _polygon_area(xy) -> float:
    pts = np.asarray(xy, dtype=np.float32)
    if pts.ndim != 2:
        raise ValueError(f"Expected 2-D airfoil contour, got shape {pts.shape}.")
    if pts.shape[0] == 2:
        x, y = pts[0], pts[1]
    elif pts.shape[1] == 2:
        x, y = pts[:, 0], pts[:, 1]
    else:
        raise ValueError(f"Expected airfoil contour with two coordinate axes, got shape {pts.shape}.")
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

#12 Dimensional conditions vector with : mach, reynolds, cl_target, progress, area_min, cl_con, area_con, cd_val, area_margin, cl_con_current, area_con_current, cd_val_current
def _conditions_for_rows(df_split, row_indices, initial_row_by_case, airfoils_np):
    rows = df_split.loc[row_indices]
    initial_rows = [initial_row_by_case[int(case_num)] for case_num in rows["case_num"]]

    mach = np.asarray([row["mach"] for row in initial_rows], dtype=np.float32)
    reynolds = np.asarray([row["reynolds"] for row in initial_rows], dtype=np.float32)
    cl_target = np.asarray([row["cl_target"] for row in initial_rows], dtype=np.float32)
    area_target = np.asarray([row["area_target"] for row in initial_rows], dtype=np.float32)
    area_initial = np.asarray([row["area_initial"] for row in initial_rows], dtype=np.float32)
    area_min = (area_target * area_initial).astype(np.float32)
    cl_con = np.asarray([row["cl_con"] for row in initial_rows], dtype=np.float32)
    area_con = np.asarray([row["area_con"] for row in initial_rows], dtype=np.float32)
    cd_val = np.asarray([row["cd_val"] for row in initial_rows], dtype=np.float32)
    if _CD_P01 is not None and _CD_P99 is not None:
        cd_val = np.clip(cd_val, _CD_P01, _CD_P99)
    area_current = np.asarray([_polygon_area(airfoils_np[int(row["_row_idx"])]) for _, row in rows.iterrows()],dtype=np.float32,)
    area_margin = ((area_current - area_min) / np.maximum(np.abs(area_min), 1e-8)).astype(np.float32)
    cl_con_current = rows["cl_con"].to_numpy(dtype=np.float32)
    area_con_current = rows["area_con"].to_numpy(dtype=np.float32)
    cd_val_current = rows["cd_val"].to_numpy(dtype=np.float32)
    if _CD_P01 is not None and _CD_P99 is not None:
        cd_val_current = np.clip(cd_val_current, _CD_P01, _CD_P99)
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

    #(num_samples, 12) array with conditions for each row index
    return np.column_stack(
        [
            mach,
            reynolds,
            cl_target,
            progress,
            area_min,
            cl_con,
            area_con,
            cd_val,
            area_margin,
            cl_con_current,
            area_con_current,
            cd_val_current,
        ]
    ).astype(np.float32)


def build_bezier_model_b_trajectory_data(df_split, airfoils_split, step: int, split_name: str):
    step = int(step)#step (using 5)
    df_split = df_split.reset_index(drop=True).copy()#dataframe 
    airfoils_np = np.asarray(airfoils_split, dtype=np.float32) #airfoils
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64) #sort by casenum and slicenum
    initial_row_by_case = _initial_row_by_case(df_split) #list of initial for each case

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
        first_next_slice = start_slice + step
        final_rows = case_df.loc[case_df["final"] == 1].sort_values("slice_num")
        final_slice = int(final_rows.iloc[-1]["slice_num"]) if not final_rows.empty else int(slices[-1])

        if start_slice not in slice_to_row or final_slice not in slice_to_row:
            continue

        for slice_curr in slices:
            slice_next = slice_curr + step
            if slice_next not in slice_to_row:
                continue
            pair_curr_idx.append(slice_to_row[slice_curr])
            pair_next_idx.append(slice_to_row[slice_next])
            pair_case_nums.append(int(case_num))
            pair_slice_curr.append(slice_curr)
            pair_slice_next.append(slice_next)
            pair_step_compressions.append(step)

        if first_next_slice not in slice_to_row:
            first_next_slice = final_slice

        rollout_slices = [slice_num for slice_num in range(start_slice, final_slice + 1, step) if slice_num in slice_to_row]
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

    #check emppty
    if len(pair_curr_idx) == 0:
        raise RuntimeError(f"No Bezier Model B trajectory pairs found in split '{split_name}'.")

    #dict
    return {
        "pair_curr_airfoils_np": airfoils_np[pair_curr_idx],
        "pair_next_airfoils_np": airfoils_np[pair_next_idx],
        "pair_conditions_np": _conditions_for_rows(df_split, pair_curr_idx, initial_row_by_case, airfoils_np),
        "pair_next_conditions_np": _conditions_for_rows(df_split, pair_next_idx, initial_row_by_case, airfoils_np),
        "pair_alpha_np": df_split.loc[pair_curr_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "pair_next_alpha_np": df_split.loc[pair_next_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "pair_case_nums_np": np.asarray(pair_case_nums, dtype=np.int64),
        "pair_slice_curr_np": np.asarray(pair_slice_curr, dtype=np.int64),
        "pair_slice_next_np": np.asarray(pair_slice_next, dtype=np.int64),
        "pair_step_compressions_np": np.asarray(pair_step_compressions, dtype=np.int64),
        "case_init_airfoils_np": airfoils_np[case_start_idx],
        "case_first_next_airfoils_np": airfoils_np[case_first_next_idx],
        "case_final_airfoils_np": airfoils_np[case_final_idx],
        "case_conditions_np": _conditions_for_rows(df_split, case_start_idx, initial_row_by_case, airfoils_np),
        "case_final_conditions_np": _conditions_for_rows(df_split, case_final_idx, initial_row_by_case, airfoils_np),
        "case_alpha_np": df_split.loc[case_start_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "case_final_alpha_np": df_split.loc[case_final_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "case_rollout_conditions_list": [
            _conditions_for_rows(df_split, row_indices, initial_row_by_case, airfoils_np)
            for row_indices in case_rollout_row_indices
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
        "pair_mode": f"current_plus_{step}",
    }


def prepare_data_b(step: int = 5):
    global _CD_P01, _CD_P99

    model.set_seed(seed)

    #take the pickle date to a datafranme
    df_train, df_test, df_val = pd.read_pickle(data_dir_b / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_b / "train_test_val_airfoils.pkl")

    # Winsorize cd_val using train-set 1st/99th percentiles (computed once, applied to all splits)
    _CD_P01 = float(np.percentile(df_train["cd_val"].to_numpy(dtype=np.float32), 1))
    _CD_P99 = float(np.percentile(df_train["cd_val"].to_numpy(dtype=np.float32), 99))
    print(f"cd_val winsorization: [{_CD_P01:.4f}, {_CD_P99:.4f}]")

    train_trajectory = build_bezier_model_b_trajectory_data(df_train, airfoils_train, step, "train")
    val_trajectory = build_bezier_model_b_trajectory_data(df_val, airfoils_val, step, "val")
    test_trajectory = build_bezier_model_b_trajectory_data(df_test, airfoils_test, step, "test")

    return {
        "airfoils_train_np": np.asarray(airfoils_train, dtype=np.float32),
        "airfoils_val_np": np.asarray(airfoils_val, dtype=np.float32),
        "airfoils_test_np": np.asarray(airfoils_test, dtype=np.float32),
        "train_trajectory": train_trajectory,
        "val_trajectory": val_trajectory,
        "test_trajectory": test_trajectory,
    }


def _subset_trajectory_cases(trajectory: dict, train_case_nums) -> dict:
    if train_case_nums is None:
        return trajectory
    selected = np.asarray(sorted({int(c) for c in train_case_nums}), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory["pair_case_nums_np"], dtype=np.int64)
    pair_mask = np.isin(pair_case_nums, selected)
    case_nums = np.asarray(trajectory["case_nums_np"], dtype=np.int64)
    case_mask = np.isin(case_nums, selected)
    if not np.any(pair_mask):
        raise ValueError("No model_b training pairs matched train_case_nums.")
    if not np.any(case_mask):
        raise ValueError("No model_b rollout cases matched train_case_nums.")

    out = dict(trajectory)
    n_pairs = len(pair_case_nums)
    n_cases = len(case_nums)
    for key, value in trajectory.items():
        if key.startswith("pair_") and hasattr(value, "__len__") and len(value) == n_pairs:
            out[key] = np.asarray(value)[pair_mask]
        elif key.startswith("case_") and hasattr(value, "__len__") and len(value) == n_cases:
            if isinstance(value, list):
                out[key] = [item for item, keep in zip(value, case_mask) if keep]
            else:
                out[key] = np.asarray(value)[case_mask]
    out["num_pairs"] = int(np.sum(pair_mask))
    out["num_cases"] = int(np.sum(case_mask))
    out["selected_train_case_nums_np"] = selected
    return out


def main(
    fraction: int = 100,
    output_dir: str | None = None,
    load_ae: bool | None = None,
    train_case_nums=None,
    seed_override: int | None = None,
):

    #prepared data 
    prepared_b = prepare_data_b(step=model.STEP_COMPRESSION)  # uses STEP_COMPRESSION from model.py (=1 for 1step variant)
    if train_case_nums is not None:
        prepared_b = dict(prepared_b)
        prepared_b["train_trajectory"] = _subset_trajectory_cases(prepared_b["train_trajectory"], train_case_nums)
    run_fraction = 100 if train_case_nums is not None else fraction
    run_seed = seed if seed_override is None else int(seed_override)
    train_n = int(prepared_b["train_trajectory"]["num_cases"])
    print(f"\nRunning model_b train_cases={train_n} seed={run_seed}")

    #setup and run model
    model.DATA_DIR = str(data_dir_b)
    model.TRAIN_FRACTION = run_fraction
    model.OUTPUT_DIR = str(output_dir) if output_dir is not None else str(output_root_b / f"train{train_n}_seed{run_seed}")
    if load_ae is not None:
        model.LOADING_AE = bool(load_ae)
    model.LOADING_DDM = False
    model.SEED = run_seed
    model.BATCH_SIZE = batch_size
    summary = model.main(prepared_b)
    print(f"model_b output: {Path(model.OUTPUT_DIR)}")
    return summary


if __name__ == "__main__":
    main()
