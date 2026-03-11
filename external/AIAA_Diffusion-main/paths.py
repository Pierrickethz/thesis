import os

folder_paths = {}

base_path = os.path.dirname(os.path.realpath(__file__))

# Model directory 
models_dir = os.path.join(base_path, "model_data")
supported_pt_extensions = set(['.ckpt', '.pt', '.bin', '.pth', '.safetensors'])
folder_paths["model_checkpoints"] = ([os.path.join(models_dir, "model_checkpoints")], supported_pt_extensions)

# Raw data directory
raw_data_dir = os.path.join(base_path, "data")

