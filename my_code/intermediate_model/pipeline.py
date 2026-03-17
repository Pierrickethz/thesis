from pathlib import Path
import subprocess
import sys

fractions = [100, 75, 50, 25, 10]

data_dir = "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data"
force_train = True

script_path = Path(__file__).resolve().parent / "model_a_direct_sdf_portable.py"

for fraction in fractions:
    cmd = [
        sys.executable,
        str(script_path),
        "--run-tag", f"frac{fraction}",
        "--data-dir", data_dir,
    ]

    if force_train:
        cmd.append("--train")

    print(f"\nRunning fraction {fraction}%")
    print(" ".join(cmd))

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Run for fraction {fraction}% failed.")
        break
