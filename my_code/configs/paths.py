import os
import sys
from pathlib import Path

# Base path of the thesis folder
THESIS_ROOT = Path(__file__).resolve().parent.parent.parent

# Paths for data, code, and external libraries
DATA_ROOT = Path(os.getenv("DATA_ROOT", THESIS_ROOT / "data"))
EXTERNAL_ROOT = Path(os.getenv("EXTERNAL_ROOT", THESIS_ROOT / "external"))
CHECKPOINT_ROOT = Path(os.getenv("CHECKPOINT_ROOT", THESIS_ROOT / "checkpoints"))
OUTPUT_ROOT = Path(os.getenv("OUTPUT_ROOT", THESIS_ROOT / "outputs"))

# Specific paths for supervisor code
AIAA_SRC = EXTERNAL_ROOT / "AIAA_Diffusion-main" / "src"

def setup_env():
    """Call this in notebooks to add src folders to sys.path"""
    # Add our own code
    MY_SRC = str(THESIS_ROOT / "my_code" / "src")
    if MY_SRC not in sys.path:
        sys.path.append(MY_SRC)
    
    # Add supervisor code
    if AIAA_SRC.exists() and str(AIAA_SRC) not in sys.path:
        sys.path.append(str(AIAA_SRC))
        
    # Create output folders if they don't exist
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"Environment setup complete.")
    print(f"DATA_ROOT: {DATA_ROOT}")
    print(f"OUTPUT_ROOT: {OUTPUT_ROOT}")
