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

## Bezier AE Tip Analysis and Current Model A NewAE Direction

### Motivation

During the development of the Bézier autoencoder and the latent diffusion model, the leading edge repeatedly turned out to be the most delicate geometric region. The trailing edge was comparatively easy to reconstruct, because even small latent or control-point deviations usually only produce small visible changes there. The leading edge behaved differently: very small differences in control points and weights often produced disproportionately large changes in the local curvature and in the perceived nose radius.

This made it necessary to study not only reconstruction error in `xy`, but also the actual Bézier latent representation `cp + w`, because the main question became:

- is the bad tip already present in the latent Bézier representation?
- or is the latent representation reasonable and the error only appears when the rational Bézier curve is evaluated?

To answer this, a dedicated diagnostic comparison was introduced with four views:

- AE Bézier latent `(cp + w)`
- generated Bézier latent `(cp + w)`
- AE `xy` reconstruction
- generated `xy` reconstruction

This comparison was essential because it separated:

- errors caused by the **autoencoder geometry representation**
- from errors caused by the **DDM latent prediction**
- from errors caused by the **analytic rational Bézier evaluation**

### Why the Earlier Fixed Tip with `upper_tip_1` and `lower_tip_1` Was Not Satisfactory

The earlier hard-tip strategy used a fixed leading-edge point and explicitly constructed neighboring side points such as:

- `upper_tip_1`
- `tip`
- `tip`
- `lower_tip_1`

Later variations also added additional structures such as:

- free shoulders
- neighbor guides
- nose cap points
- fixed nose arc points

The original idea behind this construction was sensible: if the leading edge is geometrically important and easy to deform in unrealistic ways, then introducing explicit control near the tip should stabilize the reconstruction.

This indeed worked reasonably well for **thin airfoils**. For thin shapes the leading edge is narrow and the upper and lower nose branches leave the tip over a very short distance. In such cases, a strongly localized tip construction is often enough to capture the correct front shape. The hard structure reduces freedom and suppresses small local spikes or needle-like artifacts.

However, the same construction performed much worse for **thicker airfoils**. The reason is that the nose of a thick airfoil is not well described by a tiny local structure around one fixed point. Instead, the correct shape is distributed over a larger front region:

- the leading-edge radius is larger
- the upper front arc extends over a longer distance
- the lower front arc also needs a smoother transition into the mid-body
- the curvature is not concentrated at a single point, but spread across a front zone

As a result, the fixed tip plus `upper_tip_1` and `lower_tip_1` became too restrictive and too artificial. The model was pushed into reproducing the front shape with too few effective geometric degrees of freedom. In thin airfoils this sometimes matched the target well, but in thicker airfoils it caused several recurring problems:

- the front bend was too weak or too localized
- the lower front curve sometimes showed an artificial bump or dip
- the upper front curvature often did not rise enough
- the latent control polygon could look plausible, but the resulting rational Bézier curve still failed to bend sufficiently

So the core issue was not that the fixed tip was always wrong. The issue was that the **entire hard tip-side construction was too local and too specialized**, especially for thick noses.

### Why the Hard Tip Helped Thin Airfoils but Failed Thick Airfoils

This difference can be summarized as follows:

- thin airfoils need **stability** near the tip
- thick airfoils need **expressivity** in a larger front zone

The hard structure delivered stability, but not enough expressivity.

For thin airfoils:

- small leading-edge radius
- small vertical distance between upper and lower side near the nose
- strong local guidance is often enough

For thick airfoils:

- large leading-edge radius
- larger front-side camber and thickness development
- the shape is controlled over a larger front arc
- forcing it through a tiny tip neighborhood underuses the available representation

Thus, the hard-tip design was not uniformly bad. It simply matched one geometric regime better than the other.

### What the Diagnostic Plots Revealed

The later diagnostics comparing latent Bézier representations and decoded `xy` reconstructions led to an important interpretation.

In several cases, especially in problematic thick airfoils, the following pattern appeared:

- the AE latent `cp + w` and the generated latent `cp + w` looked already quite similar
- but the final decoded `xy` curve still did not bend enough, especially in the front upper region

This means the DDM was often **not the primary problem**. The latent prediction was already reasonably close. The difficulty appeared because the current rational Bézier parameterization and front-point distribution did not transform those latent differences into enough geometric bending in the front curve.

This was a major insight:

- the decoder here is not a free neural network
- the “decoder” is simply the analytic rational Bézier evaluation

Therefore, when the purple generated curve still failed to bend enough, this did not mean a weak neural decoder. Instead, it meant:

- the Bézier latent did not provide enough effective front control
- or the available front control was not placed where it had enough geometric leverage

### Clarifying What “Decoder” Means Here

In this project, “encoder” and “decoder” are used in the autoencoder sense:

- encoder: `xy -> cp + w`
- decoder: `cp + w -> xy`

But the decoder is not an MLP that paints the final curve. It is the rational Bézier formula itself:

\[
C(t)=\frac{\sum_i B_i^n(t)\, w_i\, P_i}{\sum_i B_i^n(t)\, w_i}
\]

with:

- `P_i` = control points
- `w_i` = weights
- `B_i^n(t)` = Bernstein basis polynomials

This is why the project repeatedly saw the following behavior:

- top latent plots looked nearly correct
- bottom `xy` curves still looked too flat or insufficiently bent in front

The leading edge is simply a highly sensitive region for rational Bézier evaluation.

### Comparison Between `model_a` and `model_a_newAE`

#### `model_a`

The current baseline `model_a` remains the more compact and simpler model:

- `AE_N_CONTROL_POINTS = 36`
- DDM latent dimension derived from this smaller representation
- uses the shared autoencoder implementation in `my_code/intermediate_model/model_a/bezier_ae.py`

The shared AE in `model_a/bezier_ae.py` contains a relatively large amount of experimental tip logic:

- `tip_structure="hard"` or `"soft"`
- free shoulders
- duplicated tip
- neighbor guides
- nose cap
- fixed nose arc

This makes it flexible as an experimentation environment, but also structurally more entangled.

#### `model_a_newAE`

The current `model_a_newAE` is a more expressive, more front-aware variant:

- `AE_N_CONTROL_POINTS = 80`
- local AE implementation in `my_code/intermediate_model/model_a_newAE/bezier_ae.py`
- `AE_TIP_STRATEGY = "soft"`
- `AE_DECODER_MODE = "global"`

Compared with `model_a`, the important differences are:

- more control points globally
- more geometric freedom overall
- less dependence on the old hard fixed-tip construction
- more direct experimentation with front losses and front-local control distribution

This makes `model_a_newAE` clearly better for:

- wavy airfoils
- more complex upper/lower surface shapes
- richer front and mid-body geometry

This is also why it is more attractive as the basis for `model_b`, where local geometry quality and latent expressivity matter more.

### Current `model_a_newAE` Tip and Front Design

The current `model_a_newAE` no longer uses the strongly fixed hard-tip side structure as the main approach. Instead:

- the tip itself remains a fixed point
- the tail remains a fixed loop point
- the soft front zone is now locally densified

At the current stage, the soft front neighborhood is effectively represented by:

- `upper_2`
- `upper_1`
- `tip`
- `lower_1`
- `lower_2`

This is important because it means the front is no longer forced through only one upper and one lower side point. Instead, the leading-edge neighborhood has gained additional local degrees of freedom.

The corresponding weight augmentation has also been updated so that these additional front points are not only present, but actually influential in the rational curve evaluation.

In other words:

- the current `model_a_newAE` does not yet split the front into a separate segment
- but it already moves in that direction by making the front zone denser and more effective

### Why the Current Problem Is No Longer Purely “Tip”

The latest experiments showed that for thick airfoils the main issue is no longer only the exact leading-edge point. The problem is better understood as a **front-zone expressivity problem**.

In the problematic thick-airfoil cases, the recurring failure modes were:

- the purple generated curve could not bend enough in the upper front region
- the lower front sometimes remained too flat or showed a weak artificial dip
- the latent control polygon looked nearly correct, but the final `xy` curve still lacked sufficient curvature

This means the main bottleneck is not simply the tip point. It is the **ability of the front region to create the required distributed curvature**.

### Interpretation of Thin and Thick Cases

Across the diagnostic comparisons, a consistent distinction emerged between thin and thick airfoils.

For thinner profiles, the generated latent representation and the AE latent representation were usually already very close, and the decoded curve remained acceptable as well. This implies:

- the DDM predicts the latent reasonably well
- the current front representation is often expressive enough for narrow noses
- the shift from hard-tip fixation toward a softer front treatment is already beneficial

For thicker profiles, the situation was different. Even when the generated latent control polygon looked close to the AE latent, the decoded `xy` curve often remained too flat in the upper front region or too weakly curved overall near the leading edge. This implies:

- the DDM is often already close enough in latent space
- the primary limitation is no longer raw latent prediction quality
- the front-zone parameterization still does not provide enough effective geometric leverage to turn those latent differences into the required visible curvature

This is why adding only very local tip losses did not solve the issue. The true missing ingredient was not a stricter point-wise tip condition, but a broader front-region mechanism.

### Why the Earlier Local Tip Losses Were Not Enough

Several attempts focused on:

- tip symmetry
- tip-local curvature symmetry
- tip-local point weighting
- front-point reconstruction only near the tip

These helped marginally in some situations, but did not solve the thick-airfoil problem robustly. The reason is that they still treated the problem as “tip geometry”, whereas the actual deficiency was spread over the broader leading-edge neighborhood.

The current approach therefore shifted toward:

- front-point weighting
- front-curvature weighting
- and most importantly: more local front control points

This is a more consistent response to what the observed behavior actually showed.

### Practical Conclusion

The earlier fixed-tip design with `upper_tip_1` and `lower_tip_1` was not fundamentally wrong. It was simply best suited to thin, sharp-nosed profiles. It provided stability where thin profiles needed stabilization.

For thick airfoils, however, the same mechanism became too rigid. Their nose geometry is not a point phenomenon but a front-zone phenomenon. Therefore, a fixed tip plus tiny local side structure could not bend the resulting curve strongly enough in the desired region.

The current `model_a_newAE` addresses this by:

- keeping the representation fully Bézier-based
- using many more control points overall
- staying in a soft-tip regime instead of hard manual nose construction
- increasing the local front-zone degrees of freedom through additional front-adjacent points
- and applying softer front-aware losses instead of hard geometric fixation

This is currently the more promising direction compared with the original hard-tip strategy, especially for:

- thick airfoils
- more wavy shapes
- the geometry requirements of `model_b`

### Next Logical Development Step

If the new denser front zone is still not enough, the next logical step is not to return to the old hard-tip fixation. The next coherent step would be:

- split the front into its own segment or sub-curve
- so that the leading edge can be controlled over a dedicated local parameter block

This would keep the philosophy of the current approach:

- no brittle manual hard-tip construction
- but more targeted expressivity where the geometry truly needs it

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

## Addendum: Current `model_a_newAE` Lower/Back Curvature Result

In the latest `model_a_newAE` iteration, the focus was shifted away from trying to improve only the nose point and instead toward improving the lower spline and the rear contour through stronger curvature-based losses. The reason for this change was that the remaining visible error was no longer dominated by one isolated tip defect. Instead, the problematic behavior was distributed over a broader region:

- the lower side still looked too weak in several generated cases
- the rear section did not always relax smoothly enough
- the trailing-edge approach occasionally remained too flat or visually under-controlled

To address this, the model was adjusted with stronger geometric regularization in the decoded contour, especially for:

- front curvature over a broader front region
- back curvature
- tail-region point reconstruction
- upper-back smoothing

The outcome of this comparison was mixed in a very informative way.

The **isolated tip metrics** became slightly worse:

- `tip_error_l2`
- `tip_upper_1_error_l2`
- `tip_lower_1_error_l2`

all increased slightly in the newer run.

At the same time, the **overall generation quality** improved:

- `xy_mse`, `xy_mae`, and `xy_rmse` improved
- `shape_mse` and `shape_mae` improved
- the generated thickness statistics moved closer to the true values
- the leading-edge thickness metrics also improved

This is an important practical observation. The stronger lower/back curvature emphasis did not produce the best tip-only result, but it did improve the airfoil as a full shape. Since the objective is not only a single-point tip metric, but rather a physically and visually better contour overall, this version is currently the more useful compromise.

The current decision is therefore to **keep this setting for now**. The latest increase in lower/back curvature pressure is accepted because it improves the global generated geometry even though it slightly degrades the isolated tip metrics.
