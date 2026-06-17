from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)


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


def load_splits(data_dir: Path) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    df_train, df_test, df_val = pd.read_pickle(data_dir / 'train_test_val.pkl')
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir / 'train_test_val_airfoils.pkl')
    return {
        'train': (df_train.reset_index(drop=True), np.asarray(airfoils_train)),
        'val': (df_val.reset_index(drop=True), np.asarray(airfoils_val)),
        'test': (df_test.reset_index(drop=True), np.asarray(airfoils_test)),
    }


def split_stats(name: str, df: pd.DataFrame, airfoils: np.ndarray) -> dict[str, object]:
    row: dict[str, object] = {
        'split': name,
        'rows': int(len(df)),
        'airfoils': int(len(airfoils)),
        'n_case_num': None,
        'slice_num_min': None,
        'slice_num_max': None,
        'slice_num_median': None,
    }
    if 'case_num' in df.columns:
        case_nums = pd.to_numeric(df['case_num'], errors='coerce').dropna().astype(int)
        row['n_case_num'] = int(case_nums.nunique())
    if 'slice_num' in df.columns:
        slice_nums = pd.to_numeric(df['slice_num'], errors='coerce').dropna()
        if len(slice_nums):
            row['slice_num_min'] = int(slice_nums.min())
            row['slice_num_max'] = int(slice_nums.max())
            row['slice_num_median'] = float(slice_nums.median())
    return row


def print_dataset_stats(splits: dict[str, tuple[pd.DataFrame, np.ndarray]]) -> None:
    rows = [split_stats(name, df, airfoils) for name, (df, airfoils) in splits.items()]
    all_df = pd.concat([df.assign(_split=name) for name, (df, _) in splits.items()], ignore_index=True)
    all_airfoils = np.concatenate([airfoils for _, airfoils in splits.values()], axis=0)
    rows.append(split_stats('all', all_df, all_airfoils))

    print_header('dataset stats for presentation')
    print(pd.DataFrame(rows).to_string(index=False))


def case_rows(df: pd.DataFrame, airfoils: np.ndarray, case_num: int) -> pd.DataFrame:
    case_series = pd.to_numeric(df['case_num'], errors='coerce')
    rows = df.loc[case_series.eq(int(case_num)).fillna(False)].copy()
    if rows.empty:
        return rows
    rows['_row_idx'] = rows.index.to_numpy(dtype=int)
    rows = rows.sort_values('slice_num')
    return rows.loc[rows['_row_idx'] < len(airfoils)]


def choose_case_nums(df: pd.DataFrame, requested_case: int | None, n_paths: int) -> list[int]:
    if requested_case is not None:
        return [int(requested_case)]
    counts = df.groupby('case_num', sort=True).size().sort_values(ascending=False)
    return [int(c) for c in counts.head(max(1, n_paths)).index]


def selected_plot_rows(rows: pd.DataFrame, up_to_slice: int | None = None) -> list[tuple[str, pd.Series | None]]:
    if rows.empty:
        return []

    initial_mask = pd.to_numeric(rows.get('initial', 0), errors='coerce').fillna(0).astype(int) == 1
    final_mask = pd.to_numeric(rows.get('final', 0), errors='coerce').fillna(0).astype(int) == 1
    initial = rows.loc[initial_mask].iloc[0] if initial_mask.any() else rows.iloc[0]
    final = rows.loc[final_mask].iloc[-1] if final_mask.any() else rows.iloc[-1]

    if up_to_slice is not None:
        limited = rows.loc[pd.to_numeric(rows['slice_num'], errors='coerce') <= int(up_to_slice)]
        selected = []
        for _, row in limited.iterrows():
            slice_num = int(row['slice_num'])
            if int(row['_row_idx']) == int(initial['_row_idx']):
                label = 'initial'
            elif int(row['_row_idx']) == int(final['_row_idx']):
                label = 'final'
            else:
                label = f'slice {slice_num}'
            selected.append((label, row))
        return selected

    middle = rows.loc[
        (rows['_row_idx'] != int(initial['_row_idx']))
        & (rows['_row_idx'] != int(final['_row_idx']))
    ]

    selected: list[tuple[str, pd.Series | None]] = [('initial', initial)]
    if len(middle) <= 4:
        for _, row in middle.iterrows():
            selected.append((f"slice {int(row['slice_num'])}", row))
    else:
        for _, row in middle.head(2).iterrows():
            selected.append((f"slice {int(row['slice_num'])}", row))
        selected.append(('...', None))
        selected.append((f"slice {int(middle.iloc[-1]['slice_num'])}", middle.iloc[-1]))

    if int(final['_row_idx']) != int(initial['_row_idx']):
        selected.append(('final', final))
    return selected


def plot_airfoil_path(
    split_name: str,
    df: pd.DataFrame,
    airfoils: np.ndarray,
    case_num: int,
    out_dir: Path,
    up_to_slice: int | None = None,
) -> Path | None:
    rows = case_rows(df, airfoils, case_num)
    if rows.empty:
        print(f'[plot] case_num={case_num} not found in {split_name}')
        return None

    selected = selected_plot_rows(rows, up_to_slice=up_to_slice)
    n_cols = len(selected)
    fig, axes = plt.subplots(1, n_cols, figsize=(2.2 * n_cols, 2.2), squeeze=False)
    axes = axes[0]

    for ax, (label, row) in zip(axes, selected):
        ax.set_xlim(*AIRFOIL_XLIM)
        ax.set_ylim(*AIRFOIL_YLIM)
        ax.set_aspect('equal', adjustable='box')
        ax.axis('off')
        ax.set_title(label, fontsize=12)
        if row is None:
            ax.text(0.5, 0.5, '...', transform=ax.transAxes, ha='center', va='center', fontsize=18)
            continue
        xy = np.asarray(airfoils[int(row['_row_idx'])], dtype=np.float64)
        ax.plot(xy[0], xy[1], color='black', linewidth=1.8)

    slices = rows['slice_num'].astype(int).to_numpy()
    fig.suptitle(
        f'{split_name} case {case_num} | slices {int(slices.min())}-{int(slices.max())}',
        fontsize=13,
        fontweight='bold',
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f'_to_slice{int(up_to_slice)}' if up_to_slice is not None else ''
    out_path = out_dir / f'airfoil_path_{split_name}_case{case_num}{suffix}.png'
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f'[plot] saved {out_path}')
    return out_path


def plot_selected_paths(
    splits: dict[str, tuple[pd.DataFrame, np.ndarray]],
    split_name: str,
    requested_case: int | None,
    n_paths: int,
    out_dir: Path,
    up_to_slice: int | None = None,
) -> list[Path]:
    split_names = list(splits.keys()) if split_name == 'all' else [split_name]
    out_paths: list[Path] = []
    for name in split_names:
        df, airfoils = splits[name]
        for case_num in choose_case_nums(df, requested_case, n_paths):
            out_path = plot_airfoil_path(name, df, airfoils, case_num, out_dir, up_to_slice=up_to_slice)
            if out_path is not None:
                out_paths.append(out_path)
    return out_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Print dataset stats and plot representative airfoil paths.')
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--path-split', choices=['train', 'val', 'test', 'all'], default='test')
    parser.add_argument('--path-case', type=int, default=None, help='Specific case_num to plot.')
    parser.add_argument('--n-paths', type=int, default=1, help='Number of longest cases to plot when --path-case is omitted.')
    parser.add_argument('--up-to-slice', type=int, default=None, help='Plot every available slice from initial up to this slice_num.')
    parser.add_argument('--plot-dir', type=Path, default=Path(__file__).resolve().parent / 'outputs')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    print_header('data source')
    print(data_dir)

    splits = load_splits(data_dir)
    print_dataset_stats(splits)
    out_paths = plot_selected_paths(
        splits, args.path_split, args.path_case, args.n_paths, args.plot_dir, up_to_slice=args.up_to_slice
    )

    print_header('plot outputs')
    if out_paths:
        for path in out_paths:
            print(path)
    else:
        print('No plots created.')


if __name__ == '__main__':
    main()
