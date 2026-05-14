from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    if __package__:
        from ..model_b import pipeline as model_b_pipeline
        from ..model_b import model as model_b
    else:
        raise ImportError
except Exception:
    import importlib.util
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))

    model_b_pipeline_spec = importlib.util.spec_from_file_location("model_b_pipeline", _PARENT / "model_b" / "pipeline.py")
    model_b_pipeline = importlib.util.module_from_spec(model_b_pipeline_spec)
    model_b_pipeline_spec.loader.exec_module(model_b_pipeline)

    model_b_spec = importlib.util.spec_from_file_location("model_b_model", _PARENT / "model_b" / "model.py")
    model_b = importlib.util.module_from_spec(model_b_spec)
    model_b_spec.loader.exec_module(model_b)


N_HEAD = 5


def print_header(title: str):
    print(f"\n{'=' * 24} {title} {'=' * 24}")


def print_dataframe_head(name: str, df: pd.DataFrame, n: int = N_HEAD):
    print_header(name)
    print(f"shape={df.shape}")
    print(df.head(n).to_string(index=False))


def print_array_head(name: str, arr, n: int = N_HEAD):
    arr_np = np.asarray(arr)
    print_header(name)
    print(f"shape={arr_np.shape}, dtype={arr_np.dtype}")
    if arr_np.ndim == 0:
        print(arr_np.item())
        return
    if arr_np.ndim == 1:
        print(arr_np[:n])
        return
    print(arr_np[:n])


def print_trajectory_head(name: str, trajectory: dict, n: int = N_HEAD):
    print_header(name)
    for key, value in trajectory.items():
        if isinstance(value, list):
            print(f"{key}: list(len={len(value)})")
            if len(value):
                first = value[0]
                if isinstance(first, np.ndarray):
                    print(f"  first.shape={first.shape}, first.dtype={first.dtype}")
                else:
                    print(f"  first={first}")
            continue
        if hasattr(value, "shape"):
            value_np = np.asarray(value)
            print(f"{key}: shape={value_np.shape}, dtype={value_np.dtype}")
            if value_np.ndim == 1:
                print(f"  head={value_np[:n]}")
            elif value_np.ndim >= 2:
                print(f"  head=\n{value_np[:n]}")
        else:
            print(f"{key}: {value}")


def main():
    model_b.set_seed(model_b_pipeline.seed)
    data_dir = Path(model_b_pipeline.data_dir_b)

    df_train, df_test, df_val = pd.read_pickle(data_dir / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")

    print_dataframe_head("df_train", df_train)
    print_dataframe_head("df_val", df_val)
    print_dataframe_head("df_test", df_test)

    print_array_head("airfoils_train", airfoils_train)
    print_array_head("airfoils_val", airfoils_val)
    print_array_head("airfoils_test", airfoils_test)

    prepared = model_b_pipeline.prepare_data_b()

    print_array_head("prepared.airfoils_train_np", prepared["airfoils_train_np"])
    print_array_head("prepared.airfoils_val_np", prepared["airfoils_val_np"])
    print_array_head("prepared.airfoils_test_np", prepared["airfoils_test_np"])

    print_trajectory_head("prepared.train_trajectory", prepared["train_trajectory"])
    print_trajectory_head("prepared.val_trajectory", prepared["val_trajectory"])
    print_trajectory_head("prepared.test_trajectory", prepared["test_trajectory"])


if __name__ == "__main__":
    main()
