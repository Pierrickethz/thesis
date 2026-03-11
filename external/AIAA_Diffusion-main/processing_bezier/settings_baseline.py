import torch.nn as nn
# Settings:

# Data loading settings:
load_name_df = 'train_test_val_biased.pkl'
load_name_airfoil = 'train_test_val_biased_airfoils.pkl' 
data_folder_name = 'biased' # biased, optimized, full
# -----------------------------------------------------------

# Model loading settings:
load_autoencoder = True # Whether to load a pretrained autoencoder
bae_load_name = 'bezier_autoencoder' # Name to load the model from
bae_stats_load_name = 'bezier_autoencoder_stats' # Name to save the autoencoder stats as
# -----------------------------------------------------------

# Model saving settings:
save_autoencoder = False # Whether to save the autoencoder
bezier_save_name = 'bezier_autoencoder_reg2' # Name to save the model as
bae_stats_save_name = 'bezier_autoencoder_stats_reg2' # Name to save the autoencoder stats as
animate_bezier = False # Whether to animate the bezier curve (save frames to file)
# -----------------------------------------------------------

# Training settings:
batch_size = 8192 # Batch size
n_epochs = 25000 # Number of epochs to train for
stat_interval = 10 # How often to calculate the loss statistics and plot
model_save_interval = 100 # How often to save the model and stats
# -----------------------------------------------------------

# Learning rate settings:
reg_fac = 0.0015 # Regularization factor
lr_init = 1e-3 # Initial learning rate
use_scheduler = True # Whether to use the learning rate scheduler
# Options: 'ReduceLROnPlateau', 'CosineAnnealingLR', 'CosineAnnealingWarmRestarts'
lr_schedule = 'CosineAnnealingLR' # Learning rate scheduler

#-------Learning rate scheduler parameters (ReduceLROnPlateau)
patience = 50 # Patience for learning rate scheduler
factor = 0.5 # Factor for learning rate scheduler
mode = 'min' # Mode for learning rate scheduler

#-------Learning rate scheduler parameters (CosineAnnealingLR)
T_max = 1000 # T_max for learning rate scheduler

#-------Learning rate scheduler parameters (CosineAnnealingWarmRestarts)
T_0 = 500 # T_0 for learning rate scheduler
T_mult = 1 # T_mult for learning rate scheduler
# -----------------------------------------------------------

# Model size:
cp_layers = [384, 384]
w_layers = [384, 384]
n_control_points = 32
# -----------------------------------------------------------

# Model parameter settings:
w_min = 0.10 # Minimum value for the weights
w_multiplier = 2.0 # Multiplier for the weights
n_data_points = 192
learn_weights = True # Whether to learn the weights
normalize = True # Whether to normalize the airfoil coordinates
no_activ = False # Whether to use no activation function on the control points
use_fourier_features = False # Whether to use fourier features
fourier_scale = 10.0 # Scale of the fourier features
mapping_size = 4 # Size to map the fourier features to (2*mapping_size)
n_channels = 2
# -----------------------------------------------------------

# Activation functions:
activation = nn.GELU()
activation_cp = nn.GELU()
activation_w = nn.GELU()
# -----------------------------------------------------------