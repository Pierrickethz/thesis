Starting from run_pilelie trough the entire model A 

1. -> pipeline.py (data creation) -> prepare_data_a ->  Takes the following data : "train_test_val.pkl" & train_test_val_airfoils.pkl and generate train, val and test DATASET and airfoils_* and create :
    init_airfoils_train_np = train_pairs["init_airfoils_np"] #initial airfoils train 
    target_airfoils_train_np = train_pairs["target_airfoils_np"] #target airfoils train
    init_airfoils_val_np = val_pairs["init_airfoils_np"] ... val
    target_airfoils_val_np = val_pairs["target_airfoils_np"] ... val
    init_airfoils_test_np = test_pairs["init_airfoils_np"] ... test
    target_airfoils_test_np = test_pairs["target_airfoils_np"] ... test
2. take a specific fraction -> model_a main() -> subset_fraction() return the fraction data -> train/load AE -> train/load DDM -> evaluatie AE, Test DDM 

3. BEZIER AUTOENCODER (BAE) 

    - ENCODER: 
    xy airfoil ---> controlpoints (cp) and its corresponding weights (w)
    - DECODER
    cp + w ---> xy airfoil

    TRAINING: 
    1. take a batch of airfoils -> forward pass
    2. Forward pass encode (7layers of linear and gelu) and in the end tanh [-1;1] -> create cp & w -> decode back to xy (returns: y, pv, intvls, cp, w)
    3. take reconstructed (y, pv, intvls, cp, w) and calculate the loss_reg_fn (regularization 0.001)
    4. backward pass & optimizer.stop()


    #AE hyperparameters
    AE_N_CONTROL_POINTS = 32
    AE_N_DATA_POINTS = 192
    AE_CP_LAYERS = [384, 384, 384]
    AE_W_LAYERS = [384, 384, 384]
    AE_BATCH_SIZE = 8192
    AE_EPOCHS = 1000
    AE_REG_FAC = 0.0015
    AE_LR_INIT = 1e-3
    AE_USE_SCHEDULER = True
    AE_SCHED_T_MAX = 1000
    AE_STAT_INTERVAL = 1
    AE_MODEL_SAVE_INTERVAL = 100
    AE_W_MIN = 0.10
    AE_W_MULTIPLIER = 2.0
    AE_X_SCALER = [0.25, 1.0]
    AE_Y_SCALER = [0.0, 5.0]

4. DDM
    
    TRAINING:
    1. take the BAE and convert target_train_np and init_train_np and the test ones to the latent space 
    2. now we have dataset_train, dataset_test
    3. takes sampler unet and ddm 
    4. ddm.train
        - 

    - UNET 





    - SAMPLER
