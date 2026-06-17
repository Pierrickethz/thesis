from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


N_HEAD = 3
DEFAULT_DECIMALS = 5


def _repo_root() -> Path:
    # .../my_code/intermediate_model/other/Data_inspection/pipeline_data_print.py
    return Path(__file__).resolve().parents[4]


def _first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    return paths[0]


def default_data_dir() -> Path:
    repo = _repo_root()
    return _first_existing(
        Path('/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data'),
        repo / 'external' / 'OptimizingDiffusionSciTech2024-main' / 'data' / 'biased_data',
        Path('/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data'),
    )


def print_header(title: str) -> None:
    print(f"\n{'=' * 24} {title} {'=' * 24}")


def print_compact_airfoil_rows(name: str, airfoils: np.ndarray, n: int = N_HEAD, decimals: int = DEFAULT_DECIMALS) -> None:
    arr = np.asarray(airfoils)
    print_header(f'{name}: first {n} airfoils from train_test_val_airfoils.pkl')
    print(f'shape={arr.shape}, dtype={arr.dtype}')
    n_show = min(n, len(arr)) if arr.ndim else 0
    for i in range(n_show):
        xy = np.asarray(arr[i], dtype=np.float64)
        if xy.ndim == 2 and xy.shape[0] == 2:
            preview = xy[:, :min(3, xy.shape[1])]
            print(f'[{i}] shape={xy.shape}, first_3_xy_points=')
            print(np.array2string(preview, precision=decimals, suppress_small=False, max_line_width=120))
        else:
            print(f'[{i}] shape={xy.shape}')
            print(np.array2string(xy, precision=decimals, suppress_small=False, max_line_width=120))


def print_pkl_preview(splits: dict[str, tuple[pd.DataFrame, np.ndarray]], n: int, decimals: int) -> None:
    print_header('train_test_val.pkl preview')
    for split_name, (df, _) in splits.items():
        print(f'\n--- {split_name}: first {n} dataframe rows | shape={df.shape} ---')
        print(df.head(n).to_string(index=False))

    print_header('train_test_val_airfoils.pkl preview')
    for split_name, (_, airfoils) in splits.items():
        print_compact_airfoil_rows(split_name, airfoils, n=n, decimals=decimals)


def print_dataframe_head(name: str, df: pd.DataFrame, n: int = N_HEAD) -> None:
    print_header(f'{name}: dataframe head')
    print(f'shape={df.shape}')
    print(df.head(n).to_string(index=False))


def print_airfoil_head(name: str, airfoils: np.ndarray, n: int = N_HEAD, decimals: int = DEFAULT_DECIMALS) -> None:
    arr = np.asarray(airfoils)
    print_header(f'{name}: train_test_val_airfoils head')
    print(f'shape={arr.shape}, dtype={arr.dtype}')
    n_show = min(n, len(arr)) if arr.ndim else 0
    for i in range(n_show):
        xy = np.asarray(arr[i], dtype=np.float64)
        print(f'[{i}] shape={xy.shape}')
        print(np.array2string(xy, precision=decimals, suppress_small=False, max_line_width=160))


def split_stats(name: str, df: pd.DataFrame, airfoils: np.ndarray) -> dict[str, object]:
    stats: dict[str, object] = {
        'split': name,
        'rows': int(len(df)),
        'airfoils': int(len(airfoils)),
    }
    if 'case_num' in df.columns:
        case_nums = df['case_num'].dropna().astype(int)
        stats['n_case_num'] = int(case_nums.nunique())
        stats['case_num_min'] = int(case_nums.min()) if len(case_nums) else None
        stats['case_num_max'] = int(case_nums.max()) if len(case_nums) else None
    else:
        stats['n_case_num'] = None
        stats['case_num_min'] = None
        stats['case_num_max'] = None

    if 'slice_num' in df.columns:
        slice_nums = df['slice_num'].dropna().astype(float)
        stats['slice_num_min'] = int(slice_nums.min()) if len(slice_nums) else None
        stats['slice_num_max'] = int(slice_nums.max()) if len(slice_nums) else None
        stats['slice_num_mean'] = float(slice_nums.mean()) if len(slice_nums) else None
    else:
        stats['slice_num_min'] = None
        stats['slice_num_max'] = None
        stats['slice_num_mean'] = None

    for flag in ('initial', 'final'):
        if flag in df.columns:
            stats[f'n_{flag}'] = int(pd.to_numeric(df[flag], errors='coerce').fillna(0).sum())
    return stats


def print_split_stats(split_rows: list[dict[str, object]]) -> None:
    print_header('case_num and slice_num stats')
    table = pd.DataFrame(split_rows)
    columns = [
        'split', 'rows', 'airfoils', 'n_case_num', 'case_num_min', 'case_num_max',
        'slice_num_min', 'slice_num_max', 'slice_num_mean', 'n_initial', 'n_final',
    ]
    columns = [c for c in columns if c in table.columns]
    print(table[columns].to_string(index=False))


def _format_xy(xy: np.ndarray, decimals: int) -> str:
    arr = np.asarray(xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 2:
        return f'<bad xy shape={arr.shape}>'
    return np.array2string(arr, precision=decimals, suppress_small=False, max_line_width=160)


def _case_path_rows(df: pd.DataFrame, airfoils: np.ndarray, case_num: int) -> pd.DataFrame:
    if 'case_num' not in df.columns or 'slice_num' not in df.columns:
        raise ValueError('DataFrame needs case_num and slice_num columns for path printing.')
    rows = df.loc[df['case_num'].astype(int) == int(case_num)].copy()
    if rows.empty:
        return rows
    rows['_row_idx'] = rows.index.to_numpy(dtype=int)
    rows = rows.sort_values('slice_num')
    rows = rows.loc[rows['_row_idx'] < len(airfoils)]
    return rows


def _selected_path_rows(rows: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    if rows.empty:
        return []

    initial_rows = rows.loc[pd.to_numeric(rows.get('initial', 0), errors='coerce').fillna(0).astype(int) == 1]
    final_rows = rows.loc[pd.to_numeric(rows.get('final', 0), errors='coerce').fillna(0).astype(int) == 1]

    initial = initial_rows.iloc[0] if not initial_rows.empty else rows.iloc[0]
    final = final_rows.iloc[-1] if not final_rows.empty else rows.iloc[-1]

    selected: list[tuple[str, pd.Series]] = [('initial', initial)]

    middle = rows.loc[(rows['_row_idx'] != int(initial['_row_idx'])) & (rows['_row_idx'] != int(final['_row_idx']))]
    for _, row in middle.head(2).iterrows():
        selected.append((f"slice {int(row['slice_num'])}", row))

    remaining_middle = middle.iloc[2:]
    if len(remaining_middle) > 1:
        selected.append(('...', remaining_middle.iloc[0]))
        selected.append((f"slice {int(remaining_middle.iloc[-1]['slice_num'])}", remaining_middle.iloc[-1]))
    elif len(remaining_middle) == 1:
        row = remaining_middle.iloc[0]
        selected.append((f"slice {int(row['slice_num'])}", row))

    if int(final['_row_idx']) != int(initial['_row_idx']):
        selected.append(('final', final))
    return selected


def print_xy_path(split_name: str, df: pd.DataFrame, airfoils: np.ndarray, case_num: int, decimals: int) -> None:
    rows = _case_path_rows(df, airfoils, case_num)
    print_header(f'{split_name}: xy path for presentation | case_num={case_num}')
    if rows.empty:
        print(f'case_num={case_num} not found in split={split_name}')
        return

    slices = rows['slice_num'].astype(int).to_numpy()
    print(
        f'case_num={case_num} rows={len(rows)} '
        f'slice_min={int(slices.min())} slice_max={int(slices.max())} '
        f'slice_mean={float(slices.mean()):.3f}'
    )
    print('format: initial | slice 1 | slice 2 | ... | slice n-1 | final')

    parts = []
    for label, row in _selected_path_rows(rows):
        if label == '...':
            parts.append('...')
            continue
        row_idx = int(row['_row_idx'])
        slice_num = int(row['slice_num'])
        xy = np.asarray(airfoils[row_idx])
        parts.append(f"{label} (slice_num={slice_num}, row={row_idx})\n{_format_xy(xy, decimals)}")
    print('\n |\n'.join(parts))


def choose_case_nums(df: pd.DataFrame, requested_case: int | None, n_paths: int) -> list[int]:
    if 'case_num' not in df.columns:
        return []
    if requested_case is not None:
        return [int(requested_case)]
    grouped = df.groupby('case_num', sort=True)
    counts = grouped.size().sort_values(ascending=False)
    return [int(c) for c in counts.head(max(1, n_paths)).index]


def print_paths_for_split(
    split_name: str,
    df: pd.DataFrame,
    airfoils: np.ndarray,
    requested_case: int | None,
    n_paths: int,
    decimals: int,
) -> None:
    for case_num in choose_case_nums(df, requested_case, n_paths):
        print_xy_path(split_name, df, airfoils, case_num, decimals)


def load_splits(data_dir: Path):
    df_train, df_test, df_val = pd.read_pickle(data_dir / 'train_test_val.pkl')
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir / 'train_test_val_airfoils.pkl')
    return {
        'train': (df_train.reset_index(drop=True), np.asarray(airfoils_train)),
        'val': (df_val.reset_index(drop=True), np.asarray(airfoils_val)),
        'test': (df_test.reset_index(drop=True), np.asarray(airfoils_test)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Print train/val/test airfoil dataset heads, stats, and XY paths.')
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--head', type=int, default=N_HEAD, help='Number of rows/airfoils to print per head block.')
    parser.add_argument('--path-split', choices=['train', 'val', 'test', 'all'], default='test')
    parser.add_argument('--path-case', type=int, default=None, help='Specific case_num for the XY path print.')
    parser.add_argument('--n-paths', type=int, default=1, help='Number of presentation paths if --path-case is omitted.')
    parser.add_argument('--decimals', type=int, default=DEFAULT_DECIMALS)
    parser.add_argument('--skip-heads', action='store_true', help='Only print stats and presentation paths in --full mode.')
    parser.add_argument('--full', action='store_true', help='Print full stats and presentation path output. Default is compact PKL preview only.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    print_header('data source')
    print(data_dir)

    splits = load_splits(data_dir)

    if not args.full:
        print_pkl_preview(splits, args.head, args.decimals)
        return

    if not args.skip_heads:
        for split_name, (df, airfoils) in splits.items():
            print_dataframe_head(f'df_{split_name}', df, args.head)
            print_airfoil_head(f'airfoils_{split_name}', airfoils, args.head, args.decimals)

    stats = [split_stats(name, df, airfoils) for name, (df, airfoils) in splits.items()]
    all_df = pd.concat([df.assign(_split=name) for name, (df, _) in splits.items()], ignore_index=True)
    all_airfoils = np.concatenate([airfoils for _, airfoils in splits.values()], axis=0)
    stats.append(split_stats('all', all_df, all_airfoils))
    print_split_stats(stats)

    path_splits: Iterable[str] = splits.keys() if args.path_split == 'all' else [args.path_split]
    for split_name in path_splits:
        df, airfoils = splits[split_name]
        print_paths_for_split(split_name, df, airfoils, args.path_case, args.n_paths, args.decimals)


if __name__ == '__main__':
    main()
