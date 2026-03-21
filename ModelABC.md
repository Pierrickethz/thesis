# Pipeline:

1. ### Datapep  
    - Train: 19891 Airfoils (described by 192 (x,y))
    - Val: 1136 Airfoils
    - Test: 3364 Airfoils
    - prepare_data_a() creates (cache_train,cache_test,cache_val) 
        - build_sdf_spec(...) defines how the sdf grid for each Airfoil will look like 
            - SDFGridSpec(H, W, x_min, x_max, y_min, y_max, clamp)
            - (xmax - xmin + 1e-9) padding
        - load_or_create_sdf_cache(...) builds Airfoils -> SDF files if not stored yet. 
            - batch_airfoils_to_sdf makes a numpy array out of each batch

2. ### Model A 
has the goal to learn $(xT​,c)\rightarrow /hat{x}$ which is the direct approach. From some initial Airfoils we learn a model that predict the noise at each step and starts to be able to take a noisy airfoil and conditions to built back a optimized airfoil geometry and AoA. 

    - run model_a.py with fraction of the data : [100, 75, 50, 25, 10]
    - # train model A:
        -   # unet = unet2D.SimpleUNetAoAInit(H=32,W=32,x_channels=1,c_dim=4,hid_dim=hid_dim,time_dim=64,cond_dim=32,).to(device)
        -   # sampler = sampler2D.SimpleSampler_AoA(T=1000,start_x=2e-5,end_x=6e-3,start_alpha=2e-5,end_alpha=6e-3,device=device,)
        -   # and Data from train_loader & val_loader
    and start training the model in train_or_load_model(...)
        training loop: 
        - train_loader takes c_batch, sdf_batch in batchsize of 32 
        - the forward_diffusion_sample(...) that adds the specific noice (Normaldistribution) level t to the x_0
        - unet predicts the noise 
        - loss 
        - adjust weights
        - this we repeat for 100 epochees
        # Evaluation loop:
        - analog to training but without adjusting weights
    - # test model A:
        - test_evaluation(...)
            - test_total_loss : weighted loss of the averaged predicted noise of sdf and AoA
            - test_sdf_noise_loss : averaged predicted noise loss of the sdf
            - test_aoa_noise_loss : average predicted noise of the Aoa
        - evaluate_block_a(...) #alot of statistical metrics of the generated Airfoil
            - max_thickness_generated 
            - max_thickness_true
            - mean_thickness_generated
            - mean_thickness_true
            - x_max_thickness_generated
            - x_max_thickness_true
            - max_camber_abs_generated
            - max_camber_abs_true
            - mean_camber_generated
            - mean_camber_true
            - x_max_camber_abs_generated
            - x_max_camber_abs_true
            - le_thickness_mean_generated
            - le_thickness_mean_true
            - le_thickness_max_generated
            - le_thickness_max_true
            - le_camber_mean_generated
            - le_camber_mean_true
    - plot_loss_overview(...)
    - plot_forward_diffusion_a(...)
    - plot_true_vs_generated_airfoils_a(...)
    - plot_reverse_diffusion_a(...)


    - cancle intermediate designs 
- sdf grid 6464 try -> reconstruction smoothness
- reconstruction without diffusion and back to see the bumps or not . 

3. ### Model B
Model B takes the current SDF state x_t, the condition vector c_batch, and the clean next state x_{t+1} during training. Noise is added to x_{t+1} to create a noisy next-state sample. The U-Net is then trained to predict that added noise, conditioned on the current state x_t, the conditions c, and the diffusion timestep t.
    - ### Dataprep:
        - airfoils_train_np... : raw (x,y) Airfoils 
        - c_train_np, ... : conditions
        - c_train_frac_np : fractional array of the sdf_train_frac_np data of the conditions
        - cache_train ,... : path to sdf cache
        - sdf_train_np, : actual SDF of the Airfoils 
        - sdf_train_frac_np : random fraction of the SDF Airfoils
        - init_train_sdf_np : initial sdf + noise for the starting point of x_current
        - init_train_frac_np : we take randomly only the fraction of the noisy data 
    - # build_step_pairs(noisy initial_sdf, goal_sdf, num_reference_steps=10, step_compression=1)
        and calculate for the Global change form x_t -> x_{t+1} a trajectory and splits it into 10 step pairs 
        here a step pair would look like 0%->10% or 90%->100% in the last step. these steps we will learn later on 
    - # training loop:
        takes the built step pairs, for example 20% -> 30%. Here, x_curr is the current state (e.g. 20%) and x_next_batch is the clean next state (e.g. 30%). During training, noise is added to x_next_batch, producing a noisy version at timestep t. The U-Net then tries to predict that added noise, conditioned on x_curr and the condition vector. In this way, the model learns partial local transitions instead of directly learning the full trajectory (0% -> 100%)


- starting with small steps 
- (Aoa -> scalar )

## Main Design Principle

Keep as much of Model A as possible:

- same project structure
- same training loop layout
- same UNet-style denoiser core
- same sampler-based diffusion training logic
- same output organization for checkpoints, plots, and metrics

Only change the parts that must change:

- dataset contents
- conditioning inputs
- training target
- inference behavior
- evaluation blocks

## Proposed Model B Definition

### Core Formulation

For the first clean version, Model B should stay entirely in SDF space.

Input:

- current SDF state `x_t`
- condition vector `c`

Output:

- optimizer step `delta_sdf = x_(t+1) - x_t`

Inference:

- predict one step
- update `x_t <- x_t + delta_sdf`
- repeat iteratively until a stop criterion is met

This is the clearest distinction from Model A and matches the intended thesis framing much better than direct final-shape prediction.

### Input

For each sample, Model B should receive:

- current partial trajectory SDF state `x_t`
- operating conditions `c`
- optional later: constraint state, current lift error, area margin, active constraint flags

The step target is:

- `delta_t = x_(t+k) - x_t`

where `k = STEP_COMPRESSION`.

This aligns with the gradient-diffusion idea of converting optimization trajectories into many `(state, step)` pairs, optionally using compressed multi-step updates.

## Architecture

### What stays the same from Model A

- 2D SDF-based representation
- conditional UNet denoiser
- diffusion schedule over geometry
- train/val/test split logic
- checkpoint and metrics pipeline

### What changes

Model B should extend the Model A design into a step-prediction UNet.

Recommended conditioning bundle:

- noisy step target `delta_noisy`
- operating conditions `c`
- current state `x_t`
- diffusion timestep `t`

Implementation-wise, the safest design is:

1. keep the same UNet backbone as Model A
2. remove the separate AoA branch for the first version
3. fuse `delta_noisy`, `x_t`, and condition embedding in one SDF-step model

This preserves most of the Model A structure while making Model B genuinely iterative.

## Training Strategy

### Dataset

Model B needs a trajectory-step dataset instead of only `(airfoil, condition, sdf)`.

Recommended sample structure:

- `x_t`: current SDF state
- `x_(t+k)`: future SDF state
- `delta_t = x_(t+k) - x_t`
- `c`: operating conditions
- optional metadata: run id, step id, normalized progress

The critical new helper is a trajectory-pair builder that turns each optimization run into many `(current_sdf, next_sdf, condition)` samples. With step compression, one run produces pairs `(x_t, x_(t+k))`.

Important for fair comparison:

- fractions should subsample optimization runs first
- step pairs should be built only after run-level subsampling

Otherwise Model B would receive an artificially inflated amount of training data compared with Model A.

### Noise Process

Reuse the same diffusion idea as Model A, but apply it to the step target:

- diffuse `delta_t`
- condition on `x_t` and `c`

This gives a simple and stable first version:

- forward diffusion on `delta_t`
- network predicts diffusion noise on the step
- inference denoises a proposed step and adds it to the current state

### Step Normalization

The optimizer steps should be normalized with a single global training scale:

- `step_scale = max(abs(delta_train)) + eps`
- train/val/test deltas are divided by `step_scale`
- predictions are multiplied back by `step_scale` during inference

This is a direct way to keep the target magnitude in a stable range.

### Noise Augmentation

Model B should later support noise augmentation on the current state:

- start from true pair `(x_t, delta_t)` with `x_(t+1) = x_t + delta_t`
- sample noise `eps`
- use augmented current state `x_t_tilde = x_t + eps`
- adjust target to `delta_t_tilde = delta_t - eps`

This preserves the same next state while teaching the model to recover from perturbed intermediate designs.

### Loss

Recommended first loss:

- diffusion loss on step prediction

Optional later additions:

- trajectory consistency loss
- performance improvement loss
- validity regularization on decoded airfoil geometry

## Inference

This is the main behavioral difference from Model A.

Model A performs one reconstruction/generation pass.
Model B should run iterative step prediction:

1. start from seed design `x_0`
2. sample `delta_0`
3. update `x_1 = x_0 + delta_0`
4. repeat until `MAX_INFERENCE_STEPS` or `STEP_STOP_THRESHOLD`

Optional later additions:

- clipping
- projection
- constraint-aware correction
- learned stopping signal

## Evaluation

### Block A - Reconstruction / Shape Evaluation

Keep Block A exactly as discussed for Model B's current stage, but compute it for both the predicted step and the reconstructed next SDF:

- step MSE
- step MAE
- reconstructed next SDF MSE
- reconstructed next SDF MAE
- contour extraction success rate
- SDF MSE
- SDF MAE
- airfoil statistics

Interpretation:
this tests whether the proposed step and resulting next state still correspond to a valid and meaningful geometry.

### Block B - Proposal / Optimization Evaluation

Add this only once trajectory-step prediction is fully implemented:

- valid proposal rate
- improvement rate
- runtime
- convergence speed
- step / trajectory error

Interpretation:
this tests whether Model B is not only geometrically valid, but also useful as an optimizer.

## Suggested Code Structure

To stay close to Model A, the cleanest extension would be:

- `my_code/intermediate_model/models/model_b.py`
- `my_code/intermediate_model/metrics/model_b_metrics.py`
- `my_code/intermediate_model/plotting/model_b_plots.py`
- `my_code/intermediate_model/pipeline_b.py`
- optional later `my_code/intermediate_model/components/trajectory_dataset.py`
- optional later `my_code/intermediate_model/components/step_sampler2D.py`

Mapping from Model A to Model B:

- `AirfoilConditionSDFDataset` -> `TrajectoryStepDataset`
- `train_or_load_model(...)` -> same structure, but train on `delta_sdf`
- `test_evaluation(...)` -> step-based evaluation
- `evaluate_block_a(...)` -> mostly reusable contour/statistics utilities
- later `evaluate_block_b(...)` -> new optimization metrics

## Suggested Config Additions

Model B should add a few settings on top of the current Model A config style:

- `STEP_COMPRESSION = 1`
- `MAX_INFERENCE_STEPS = 20`
- `STEP_STOP_THRESHOLD = 1e-3`
- `USE_NOISE_AUGMENTATION = True`
- `NOISE_AUG_FACTOR = 1.0 / 3.0`
- `STEP_CLIP = None`

These align well with the thesis direction:

- iterative inference
- stopping criterion
- noise augmentation
- compressed steps

## Minimal First Implementation

If you want the most conservative Model B version, implement it like this:

1. keep the exact Model A SDF pipeline
2. replace the training sample from final SDF only to trajectory step pairs
3. predict `delta_sdf = x_(t+1) - x_t`
4. run iterative inference by repeated step prediction
5. evaluate only Block A for now

This gives you a true Model B without forcing the full optimization-benchmark stage too early.

## Thesis Framing

A concise thesis description for this proposal is:

> Model B preserves the diffusion-based SDF structure of Model A, but replaces direct reconstruction with iterative step prediction. Instead of generating only a final valid geometry, it learns the optimizer update `delta_sdf` from a current trajectory state and operating conditions. This enables a staged evaluation in which shape validity is assessed first, while optimization usefulness is evaluated later once iterative proposal dynamics are fully implemented.

## Practical Recommendation

The best next implementation step is not to redesign everything, but to fork Model A into a Model B variant with:

- identical SDF representation
- identical sampler/training skeleton
- identical Block A evaluation
- new trajectory-step dataset
- new step-prediction UNet
- iterative inference loop
- global step normalization

That gives you a Model B that is clearly distinct in content, but still methodologically consistent with Model A
