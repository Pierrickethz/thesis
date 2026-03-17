from pathlib import Path

import numpy as np
import torch

import model_a as modelA


fractions = [100, 75, 50, 25, 10]

data_dir = Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data")
cache_dir = Path("/cluster/home/pdeboer/thesis/my_code/cache/sdf")
force_train = True

batch_size = 32
epochs = 100
lr = 1e-4
H = 32
W = 32
T = 1000
clamp = 0.10
pad_x_frac = 0.05
pad_y_frac = 0.10
sdf_cache_chunk_size = 512
seed = 42


def prepare_sdf_cache():
    module_root = Path(__file__).resolve().parent
    modelA.set_seed(seed)

    SDF, _, _ = modelA.load_local_modules(module_root)
    SDFGridSpec = SDF.SDFGridSpec
    batch_airfoils_to_sdf = SDF.batch_airfoils_to_sdf

    df_train, df_test, df_val, airfoils_train, airfoils_test, airfoils_val = modelA.load_data(data_dir)

    airfoils_train_np = np.asarray(airfoils_train, dtype=np.float32)
    airfoils_val_np = np.asarray(airfoils_val, dtype=np.float32)
    airfoils_test_np = np.asarray(airfoils_test, dtype=np.float32)

    x_train_for_spec = torch.from_numpy(airfoils_train_np)
    spec, _, spec_key = modelA.build_sdf_spec(
        x_train=x_train_for_spec,
        SDFGridSpec=SDFGridSpec,
        H=H,
        W=W,
        clamp=clamp,
        pad_x_frac=pad_x_frac,
        pad_y_frac=pad_y_frac,
    )

    modelA.ensure_dir(cache_dir)

    modelA.load_or_create_sdf_cache(
        "train",
        airfoils_train_np,
        spec,
        spec_key,
        H,
        W,
        clamp,
        batch_airfoils_to_sdf,
        cache_dir,
        sdf_cache_chunk_size,
    )
    modelA.load_or_create_sdf_cache(
        "val",
        airfoils_val_np,
        spec,
        spec_key,
        H,
        W,
        clamp,
        batch_airfoils_to_sdf,
        cache_dir,
        sdf_cache_chunk_size,
    )
    modelA.load_or_create_sdf_cache(
        "test",
        airfoils_test_np,
        spec,
        spec_key,
        H,
        W,
        clamp,
        batch_airfoils_to_sdf,
        cache_dir,
        sdf_cache_chunk_size,
    )


prepare_sdf_cache()


for fraction in fractions:
    print(f"\nRunning fraction {fraction}%")
    modelA.DATA_DIR = str(data_dir)
    modelA.CACHE_DIR = str(cache_dir)
    modelA.RUN_TAG = f"frac{fraction}"
    modelA.TRAIN_FRACTION = fraction
    modelA.SEED = seed
    modelA.BATCH_SIZE = batch_size
    modelA.EPOCHS = epochs
    modelA.LR = lr
    modelA.H = H
    modelA.W = W
    modelA.T = T
    modelA.CLAMP = clamp
    modelA.PAD_X_FRAC = pad_x_frac
    modelA.PAD_Y_FRAC = pad_y_frac
    modelA.SDF_CACHE_CHUNK_SIZE = sdf_cache_chunk_size
    modelA.FORCE_TRAIN = force_train

    modelA.main()
