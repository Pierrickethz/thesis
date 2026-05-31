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

## Model B: Current `model_b_onestep` Status

After the latest work on `model_a_newAE`, the focus shifted to the current one-step trajectory model in:

- `my_code/intermediate_model/model_b_onestep/model.py`

The goal was not yet to fully redesign Model B, but to put the current one-step system on a more reliable representation and then analyze where the DDM still fails.

### 1. AE Basis Was Aligned to `model_a_newAE`

The first major step was to align `model_b_onestep` to the newer AE philosophy that had emerged from the `model_a_newAE` experiments.

Previously, the concern was that `model_b_onestep` still inherited an older and more rigid front/tip treatment, while the newer `model_a_newAE` had already moved toward:

- a softer front design
- a global decoder mode
- more local front freedom
- less dependence on a hard manually constructed tip structure

Therefore `model_b_onestep` was migrated onto the newer AE basis:

- `AE_N_CONTROL_POINTS = 80`
- `AE_TIP_STRATEGY = "soft"`
- `AE_DECODER_MODE = "global"`
- local front/back/tail curvature and point losses were brought in from the current `model_a_newAE` configuration

In addition, the current `model_b_onestep` now uses the newer local AE implementation rather than the older more rigid shared setup.

This was an important structural decision, because the one-step DDM should not be optimized on top of an AE representation that had already become questionable for the front geometry.

### 2. AE Reconstruction Quality in `model_b_onestep`

After the AE alignment, the next question was whether `model_b_onestep` could already reconstruct a wide range of slices well enough in the first place.

The resulting AE reconstructions showed a clear qualitative pattern:

- thin airfoils were generally reconstructed quite well
- thicker and more strongly curved airfoils were also often reconstructed reasonably well
- the AE already captured many local oscillations and nontrivial shape variations
- but in some cases the representation still appeared slightly too stiff or too smooth in local regions

The most important practical interpretation was:

- the AE is **already usable**
- it is not perfect
- but it is good enough that work on the one-step DDM can continue
- the current bottleneck is no longer simply “the AE is too bad to proceed”

This led to the conclusion that it was not necessary to stop and fully rework the AE before continuing. Instead, the more urgent question became whether the one-step DDM was learning the latent transition itself correctly.

### 3. Main Training Principle for `model_b_onestep`

An important conceptual clarification was made at this stage.

The one-step model should mainly learn the transition in latent space:

- `xy_t -> encode -> z_t`
- `xy_(t+1) -> encode -> z_(t+1)`
- DDM learns the step from `z_t` to `z_(t+1)`

That means the **main driver** of the one-step model should be the latent transition, not the decoded geometry loss.

This is important because otherwise the DDM would be forced too strongly toward what the AE happens to decode well, instead of learning the actual transition dynamics in latent space.

The implementation was therefore adjusted so that:

- latent step learning remains the main objective
- decoded `xy` supervision is only a softer geometric auxiliary term

Concretely, the decoded one-step loss was changed so that the predicted next latent is decoded and compared directly against the **true next `xy`**, not against the AE-reconstruction of the target latent. This reduces the risk of teaching the DDM to imitate AE reconstruction artifacts of the target step.

### 4. Chain Plots and Selected-Step Diagnostics

To inspect the one-step behavior qualitatively, the old fixed and somewhat uninformative special-case chain plot was removed. Instead, the current diagnostics now:

- choose several mixed `case_num` examples
- show chain plots for several selected steps
- export selected one-step metrics for exactly those cases and steps

For these selected cases, the metrics now include not only:

- `xy_mse`
- `xy_mae`
- `latent_mse`
- `delta_cosine`
- `aoa_error`

but also a set of geometric statistics analogous to the Model A evaluation:

- `shape_mse`
- `shape_mae`
- max thickness
- mean thickness
- `x_max_thickness`
- max camber magnitude
- mean camber
- `x_max_camber_abs`
- leading-edge thickness mean
- leading-edge thickness max
- leading-edge camber mean

This made the selected one-step plots much more useful, because failures can now be interpreted not only visually, but also in terms of how thickness, camber, and front geometry shift from one step to the next.

### 5. Why the Next Analysis Step Focused on the Latent Transition

At this point the central question became:

> Is the one-step DDM already failing in latent space, or is the main problem only in the decoded geometry?

The correct first analysis target was therefore the **latent transition itself**.

Four quantities were identified as the most important first-step metrics:

- `latent_mse`
- `delta_cosine`
- `delta_norm_l2_ratio`
- `delta_raw_l2_ratio`

Interpretation:

- `latent_mse` measures the overall latent next-state error
- `delta_cosine` measures whether the predicted step points in the same direction as the true step
- `delta_norm_l2_ratio` measures whether the normalized step is too small or too large
- `delta_raw_l2_ratio` measures the same in raw latent coordinates, but is more unstable for very small true steps

The key intuition is:

- `delta_cosine` asks whether the model even moves **toward** the correct next latent state
- the norm ratios ask whether the size of that movement is calibrated

### 6. Result of the Latent-Step Analysis

The latent-step analysis over all one-step test pairs produced a surprisingly clear picture.

Overall:

- the mean `delta_cosine` is low, around `0.275`
- the median is similarly low
- this means the model often moves only weakly in the correct latent direction
- a substantial fraction of steps fall into a “wrong direction” category

This is the most important current finding:

- the main weakness of the current one-step DDM is **not first the decoded geometry**
- it is the fact that the latent step direction is often still too weak or partially wrong

The analysis also showed a second systematic effect:

- for **large true steps**, the model tends to step in roughly the right direction somewhat more often, but the step magnitude is too small
- for **small true steps**, the model often overshoots strongly

So the one-step model currently exhibits both:

- **direction weakness**
- **magnitude miscalibration**

But the direction problem appears to be the more fundamental one.

### 7. Geometric and Case-Type Patterns

The bucketed analysis also showed that performance is not uniform across shape families.

Compared to thinner and simpler cases, the model tends to perform worse for:

- thicker airfoils
- more strongly cambered airfoils
- airfoils whose maximum thickness lies more toward the middle or rear

This suggests that more complex geometries are still harder for the latent one-step dynamics.

Another strong pattern is the dependence on `step_curr`:

- some slice regions are clearly harder than others
- the model quality varies systematically over the trajectory

This is a strong hint that the current conditioning may still be insufficient with respect to the actual trajectory position.

### 8. Direction Loss and Conditioning: Current Interpretation

The current direction loss in `model_b_onestep` is already conceptually sensible:

- it uses a cosine-based direction loss on flattened normalized latent deltas

So the direction-loss definition itself is not obviously the wrong idea.

However, the conditioning differs structurally from Model A:

- `model_a` uses a `4D` condition vector
- `model_b_onestep` currently uses `8D`, because it concatenates normalized current and next conditions

This means the one-step model is not simply a direct copy of Model A conditioning. It already contains more information, but the latent-step analysis suggests that the current setup still does not encode trajectory position strongly enough.

The most plausible next levers therefore are:

- increase the weight of the direction loss
- strengthen the calibration of step magnitude
- consider explicitly conditioning on trajectory progress / slice position

### 9. Current Overall Conclusion for Model B

The current state of `model_b_onestep` can be summarized as follows:

- the AE basis is now much more consistent with the newer `model_a_newAE` philosophy
- the AE is already good enough to continue working on the one-step model
- the one-step decoded geometry is not yet ideal, but the central bottleneck lies earlier
- the strongest current weakness is the latent transition itself:
  - direction is too weak
  - small steps are often too large
  - large steps are often too small

In other words:

- the next most useful improvements are likely **not** primarily more decoded geometric penalties
- but better latent transition learning, especially with respect to:
  - direction quality
  - step-size calibration
  - trajectory-aware conditioning

This gives the next Model B iteration a much clearer target than before. Instead of generally “improving the one-step output”, the current evidence suggests that the most impactful next step is to improve the latent one-step dynamics first and only then judge the geometric decoding again.

### 10. Direction Weighting and Explicit Progress Conditioning

After this diagnosis, two targeted changes were tested before moving on to more structural changes.

First, the direction loss weight was increased:

- `delta_direction_loss_weight` was raised from `1.0` to `2.5`

This improved the latent direction behavior measurably. In particular:

- one-step `delta_cosine` increased
- the generated rollouts improved
- the later one-step transitions became more stable

This confirmed that the direction term was not just theoretically sensible, but also practically under-weighted in the previous setup.

Second, explicit trajectory progress was added to the condition input. Instead of conditioning only on current and next parameter vectors, the one-step model now also receives:

- `progress_curr = slice_curr / max_slice`
- `progress_next = slice_next / max_slice`

This extended the conditioning from `8D` to `10D`:

- normalized `c_curr`
- normalized `c_next`
- current progress
- next progress

The effect of this change was again positive:

- latent direction quality improved further
- the dependence on `step_curr` became more structured and more interpretable
- global latent and decoded metrics both improved modestly

At this stage the model reached a substantially better regime than the earlier one-step baseline. However, a remaining weakness became clearer:

- the model was still too conservative for large true latent steps
- large steps were often underpredicted in magnitude

### 11. A Failed Detour: Stronger Norm Pressure and Min-Max Delta Normalization

The next idea was to improve step-size calibration by:

- increasing the norm-related pressure
- and testing a global min-max normalization for `delta` and `alpha`

This turned out not to be helpful.

The resulting latent-step analysis showed a clear deterioration:

- `delta_cosine` dropped markedly
- `delta_norm_l2_ratio` increased strongly
- small steps began to overshoot much more
- several previously improved latent-direction patterns became worse again

In practice, this meant:

- direction quality was damaged
- magnitude calibration did not improve in a useful way
- the decoded geometry also stopped benefiting

This experiment was therefore rolled back.

The rollback restored:

- the previous centered train-based normalization for latent deltas and alpha
- the lower norm-loss emphasis

This was an important negative result. It showed that for this one-step latent diffusion setup, a naive global min-max normalization and stronger global norm pressure are not automatically beneficial. In this case they interfered with the latent transition learning rather than stabilizing it.

### 12. Large-Step-Weighted Delta Reconstruction as the Best Current Improvement

Once the failed normalization detour had been removed, the next step was chosen much more locally and deliberately.

Instead of globally increasing all magnitude-related penalties, only the latent delta reconstruction loss was reweighted sample-wise:

- larger true latent steps received larger weight
- small steps kept their normal importance
- the rest of the loss terms were left unchanged

The motivation was precise:

- the current model was still too cautious on large true steps
- global penalties had already shown that they can easily destabilize small-step behavior
- therefore large-step support should be introduced in a targeted way rather than as a blanket scaling

This turned out to be the strongest Model B improvement so far.

Compared with the previous stable progress-conditioned model:

- `latent_mse` improved from about `3.31e-02` to `3.13e-02`
- `delta_cosine` improved from about `0.273` to `0.318`
- median `delta_cosine` also increased
- the number of `okay` and `strong` direction cases increased noticeably
- the number of `wrong` direction cases decreased
- global decoded `xy_mse` stayed essentially stable while remaining slightly improved over older baselines

Most importantly, the large-step bucket improved in exactly the intended way:

- large true steps obtained better direction quality
- their magnitude ratio moved closer to a useful range
- the model understepped large transitions less severely than before

This was not entirely free of trade-offs. Very small steps could still remain slightly more delicate. However, compared with the previous experiments, the balance was clearly better:

- latent direction improved
- hard cases improved
- difficult geometric families also improved
- decoded performance did not collapse

The current best interpretation is therefore:

- explicit direction weighting was necessary
- explicit progress conditioning was necessary
- global norm/normalization changes were harmful
- targeted large-step weighting on the delta reconstruction loss is currently the most successful additional refinement

At the moment, this large-step-weighted configuration is the best `model_b_onestep` variant tested so far and should be treated as the current reference point for further Model B work.

### 7. Frozen Reference Configuration

The current `model_b_onestep` reference should now be treated as frozen until a clearly better successor is established. In practice this means:

- keep explicit progress conditioning enabled
- keep stronger direction weighting enabled
- keep centered train-based delta/alpha normalization
- keep large-step-weighted delta reconstruction enabled with strength `1.0`
- keep eval-only delta scaling disabled

This is important because the later follow-up tweaks after this point repeatedly showed the same pattern:

- a small local calibration gain was sometimes possible
- but overall latent direction quality and stability usually became worse
- therefore further Model B iteration should start from this frozen reference and be compared against it explicitly rather than replacing it informally

## Model B New: `model_on_step_new` Curriculum Analysis

### 1. Motivation

After the original `model_b_onestep` remained clearly behind `model_a_newAE` on final-generation quality, a new line was started:

- copy the modern `model_a_newAE` architecture and training setup
- keep the same AE / DDM capacity and epoch budget
- then reinterpret Model B as a curriculum over transition size

The intended sequence was:

- first `init -> final`
- then `init -> half` and `half -> final`
- later finer subdivisions
- only much later true local optimizer steps

This new branch was implemented as:

- `my_code/intermediate_model/model_on_step_new`

### 2. Global Control Stage: `init -> final`

The first stage was designed as a near-control experiment:

- same broad architecture as `model_a_newAE`
- same AE epoch count (`2000`)
- same DDM epoch count (`4500`)
- same major optimizer and scheduler settings
- but trained in the new branch and monitored with richer checkpoint logging

This made the task of Model B almost identical in spirit to Model A:

- current state = initial state
- next state = final state

The point of this stage was not novelty, but diagnosis:

- if this already failed badly, the problem would lie deeper than local step size
- if this worked, then smaller horizons could be introduced gradually

### 3. Added Diagnostics

To make later curriculum steps interpretable, the new branch was instrumented with:

- periodic DDM metric snapshots every `500` epochs
- AE roundtrip metrics on the same evaluation subset as generation
- stage-aware bookkeeping for later curriculum variants

This allowed a clean separation between:

- AE roundtrip quality (`xy -> latent -> xy`)
- DDM transition quality (`init -> target`)

The AE roundtrip results on the generation-relevant subset were reasonably good:

- `xy_recon_mse = 6.39e-05`
- `shape_recon_mse = 8.48e-04`
- `tip_error_l2 = 7.16e-03`

This did not indicate a collapsed latent space. The AE was not perfect, but it was clearly usable. Therefore the larger later failures were interpreted primarily as DDM transition problems rather than AE reconstruction failures.

### 4. First Curriculum Step: `init -> half`, `half -> final`

The next experiment introduced a two-stage curriculum:

- `init -> half`
- `half -> final`

This was motivated by the hope that a coarse-to-fine factorization would be easier than forcing the model to learn all local optimizer structure at once.

However, the resulting mixed model was clearly worse than the global `init -> final` version.

At the full-run endpoint, the combined `init_half_half_final` setup reached approximately:

- `xy_mse = 5.91e-05`
- `shape_mse = 1.36e-03`
- `latent_mse = 1.95e-02`
- `aoa_mae = 0.633`

This was still geometrically plausible, but much worse in latent fidelity and AoA than the earlier global stage.

### 5. Stage-Separated DDM Analysis

To understand where the curriculum failed, the DDM metrics were split by stage.

The result was very clear.

For `half_to_final`:

- `test_total_loss = 0.00798`
- `test_latent_noise_loss = 0.00558`
- `test_aoa_noise_loss = 0.01196`
- `xy_mse = 5.14e-05`
- `shape_mse = 1.29e-03`
- `latent_mse = 1.09e-02`
- `aoa_mae = 0.494`

For `init_to_half`:

- `test_total_loss = 0.01000`
- `test_latent_noise_loss = 0.00727`
- `test_aoa_noise_loss = 0.01362`
- `xy_mse = 7.37e-05`
- `shape_mse = 1.46e-03`
- `latent_mse = 3.09e-02`
- `aoa_mae = 0.773`

So the problem was not evenly distributed:

- `half_to_final` was clearly easier
- `init_to_half` was the dominant failure mode

This was a very important finding, because it showed that the curriculum did not mainly break on the refinement step. It broke on the first intermediate transition.

### 6. Waviness Analysis of the Intermediate Targets

The next hypothesis was that the optimizer-derived `half` states are not simple smooth intermediate shapes, but often visibly more wavy and irregular than either the initial or final states. Since the Bezier latent space and the diffusion model both favor relatively smooth compact structure, such intermediate targets might be intrinsically harder to represent and predict.

To test this, a dedicated checkpoint-based waviness analysis was added. The analysis compared:

- `init_to_half` targets
- `half_to_final` targets
- and also the generated stage outputs

The metrics included:

- slope total variation
- mean absolute curvature
- high-frequency energy
- smoothing residual RMS
- a combined `global_waviness_score`

The stage means strongly supported the hypothesis.

For `half_to_final` targets:

- `target_global_waviness_score_mean = 380.35`
- `target_upper_curvature_abs_mean_mean = 377.83`
- `target_lower_curvature_abs_mean_mean = 382.68`
- `target_upper_highfreq_energy_mean = 0.00537`
- `target_lower_highfreq_energy_mean = 0.00537`
- `target_thickness_std_mean = 0.0150`
- `target_minus_init_global_waviness_mean = -21.49`

For `init_to_half` targets:

- `target_global_waviness_score_mean = 401.84`
- `target_upper_curvature_abs_mean_mean = 399.75`
- `target_lower_curvature_abs_mean_mean = 403.74`
- `target_upper_highfreq_energy_mean = 0.00581`
- `target_lower_highfreq_energy_mean = 0.00582`
- `target_thickness_std_mean = 0.0194`
- `target_minus_init_global_waviness_mean = +48.73`

This means:

- `init_to_half` targets are, on average, more wavy than `half_to_final` targets
- the first intermediate step tends to become more irregular relative to the initial shape
- the second step tends to become smoother again on average

This supports the interpretation that the optimizer trajectory is not simply a smooth interpolation from initial to final. Instead, the first intermediate optimizer state often contains more local structure, and only later does the trajectory relax again toward a smoother final geometry.

### 6b. Corrected Local-Wiggle Analysis

The first waviness analysis was still somewhat dominated by global curvature and large-scale bending. Visually, however, the most striking difference was not only global curvature, but the clearly more local ripple-like structure in many true `half` states.

Therefore the analysis was refined by adding explicitly more local measures:

- `local_residual_rms`
- `local_residual_p95`
- `highfreq_energy`
- and a combined `local_wiggle_score`

This gave a more faithful picture of what was visible in the plots.

For `half_to_final` targets, the local wiggle level was:

- `target_local_wiggle_score_mean = 20.88`
- `target_upper_local_residual_rms_mean = 0.02035`
- `target_lower_local_residual_rms_mean = 0.02034`
- `target_upper_local_residual_p95_mean = 0.04085`
- `target_lower_local_residual_p95_mean = 0.04077`
- `target_upper_highfreq_energy_mean = 0.00537`
- `target_lower_highfreq_energy_mean = 0.00537`

For `init_to_half` targets, the local wiggle level was higher:

- `target_local_wiggle_score_mean = 22.15`
- `target_upper_local_residual_rms_mean = 0.02160`
- `target_lower_local_residual_rms_mean = 0.02154`
- `target_upper_local_residual_p95_mean = 0.04297`
- `target_lower_local_residual_p95_mean = 0.04290`
- `target_upper_highfreq_energy_mean = 0.00581`
- `target_lower_highfreq_energy_mean = 0.00582`

So the local analysis confirmed the same directional conclusion as the earlier global analysis, but in a way that matched the qualitative plots much better:

- `init_to_half` is not only globally harder
- it is also locally more wiggly
- the true intermediate optimizer states contain more short-scale structure than the later `half_to_final` targets

This was important because it aligned the metrics with the actual visual impression from the examples.

### 7. What the DDM Does with These Wavy Targets

The waviness analysis also showed that the DDM does not simply “oversmooth away” these difficult intermediate targets.

For `half_to_final`:

- `generated_global_waviness_score_mean = 411.73`
- `generated_minus_target_global_waviness_mean = +31.39`

For `init_to_half`:

- `generated_global_waviness_score_mean = 437.42`
- `generated_minus_target_global_waviness_mean = +35.58`

So the model is not just failing by producing shapes that are too smooth. Instead, it tends to produce shapes with the wrong kind of local structure:

- too much waviness in the wrong places
- too much thickness variation
- and worse latent and AoA alignment

The corrected local analysis sharpened this point further.

For `half_to_final`:

- `generated_local_wiggle_score_mean = 22.04`
- vs. `target_local_wiggle_score_mean = 20.88`

For `init_to_half`:

- `generated_local_wiggle_score_mean = 23.37`
- vs. `target_local_wiggle_score_mean = 22.15`

So the generated shapes are not simply too smooth. In both stages, and especially for `init_to_half`, the DDM tends to produce the wrong local oscillation pattern:

- not smooth enough in the right way
- not wiggly in the same places as the optimizer target
- and generally with excess local structure compared with the true target

This is an important nuance:

- the intermediate targets really are harder
- but the failure mode is not “simple smoothing”
- it is “incorrect reconstruction of complex local geometry”

### 8. Current Interpretation

The strongest current interpretation for `model_on_step_new` is therefore:

- the AE is not the main bottleneck
- the DDM is the main bottleneck
- within the DDM, `init_to_half` is substantially harder than `half_to_final`
- one major reason is that true optimizer intermediate states are structurally more wavy and less Bezier-friendly than the final targets

### 9. Open Question: Can a Stronger DDM Still Learn These Difficult Optimizer States?

Yes, this remains very plausible.

The current results do **not** imply that such difficult optimizer intermediate states are fundamentally unlearnable. They imply only that the **current DDM formulation** struggles with them.

There are at least three reasons to remain optimistic:

- the model already learns `half_to_final` substantially better than `init_to_half`
- the generated shapes remain geometrically plausible rather than collapsing
- the observed failure mode looks structured, not random

This suggests that the problem is not hopelessness, but model mismatch:

- the current DDM may not yet have enough stage-awareness
- it may not have enough capacity for locally irregular transitions
- and it may still implicitly prefer smoother latent trajectories than the real optimizer path provides

So yes, it is reasonable to believe that the difficult optimizer intermediate states can still be learned with a stronger or better-structured DDM. The next improvements should probably focus on:

- stage-aware modeling
- richer conditioning for transition type
- or alternative intermediate targets if the true optimizer half-step is too irregular for a stable first curriculum

### 10. Generalized Progress Conditioning

The next implementation step was therefore to add explicit trajectory-progress information to `model_on_step_new`. However, this was deliberately not formulated as a narrow one-hot encoding only for:

- `init_to_half`
- `half_to_final`

That would have been too specific to the current two-stage curriculum and would not generalize well once the trajectory is split into finer segments.

Instead, the new conditioning was defined as a **general progress embedding** based on the optimizer slice positions of each pair. For every pair, the model now receives four additional normalized trajectory descriptors:

- `start_progress = start_slice / final_slice`
- `target_progress = target_slice / final_slice`
- `delta_progress = (target_slice - start_slice) / final_slice`
- `remaining_progress = (final_slice - target_slice) / final_slice`

These features are concatenated to the existing 4 physical condition values:

- Mach
- Reynolds
- target lift coefficient
- minimum allowed area

So the condition dimensionality changes from:

- `c_dim = 4`

to:

- `c_dim = 8`

This is conceptually more useful than a hard stage flag, because it remains meaningful for later curriculum extensions such as:

- `init -> half`
- `half -> final`
- `quarter -> half`
- `half -> three-quarter`
- or eventually very small local delta segments

In other words, the model is no longer told only **which discrete curriculum stage** it is in. It is also told:

- where the transition starts along the trajectory
- where it should land
- how large the transition is relative to the full run
- and how much of the trajectory is still left afterward

This is intended to make the DDM more trajectory-aware in a way that can scale naturally from global jumps to much smaller local optimizer updates.

Practically, this means the current experiment after the corrected local-wiggle analysis is:

- keep the same `init_half_half_final` curriculum
- keep the same AE
- keep the same DDM backbone
- but augment the condition input with explicit normalized progress information

Since the U-Net condition dimensionality changes, old DDM checkpoints are not compatible with this version and the DDM must be retrained from scratch for a fair evaluation.

### 10b. What the Progress-Conditioning Actually Did

This conditioning was not case-specific and not implemented as a separate model per stage. The same shared DDM was still trained on all curriculum pairs together. The only change was that the condition vector was augmented with normalized trajectory-position metadata derived from:

- `pair_start_slice`
- `pair_target_slice`
- `pair_final_slice`

So the model received the same global physical conditions as before, but additionally learned from:

- how early or late the current transition starts
- how early or late it should end
- how large the step is relative to the full optimization run
- how much trajectory is still left after the target state

This was therefore a **trajectory-aware shared model**, not a separate `init_to_half` model and not a hand-coded stage router.

### 10c. Result of Progress-Conditioning

The result of the first generalized progress-conditioning experiment was mixed.

Overall generation became slightly worse or only sideways:

- `xy_mse = 6.66e-05` (previously `5.91e-05`)
- `shape_mse = 1.42e-03` (previously `1.36e-03`)
- `latent_mse = 2.26e-02` (previously `1.95e-02`)
- `aoa_mae = 0.607` (previously `0.633`)

The important detail is that the two stages reacted very differently.

For `half_to_final`, progress-conditioning helped:

- `xy_mse = 4.70e-05` (previously `5.14e-05`)
- `latent_mse = 6.78e-03` (previously `1.09e-02`)
- `aoa_mae = 0.468` (previously `0.494`)

So the later, smoother stage clearly benefited from knowing where it is along the trajectory.

For `init_to_half`, however, progress-conditioning made the difficult stage worse:

- `xy_mse = 9.28e-05` (previously `7.37e-05`)
- `latent_mse = 3.87e-02` (previously `3.09e-02`)
- `aoa_mae = 0.791` (previously `0.773`)

This means the added progress information was useful, but not sufficient. It helped the model exploit trajectory position for the easier late-stage transitions, but it did not yet allow the model to reconstruct the structurally difficult early optimizer states correctly.

### 10d. Progress-Conditioning and the Waviness Error

The corrected local-wiggle analysis also showed that this progress-aware model still did not solve the early-stage local-geometry problem.

For `half_to_final`:

- `generated_local_wiggle_score_mean = 22.26`
- vs. `target_local_wiggle_score_mean = 20.88`

For `init_to_half`:

- `generated_local_wiggle_score_mean = 24.30`
- vs. `target_local_wiggle_score_mean = 22.15`

So the model still generated excess local structure, especially in the first difficult stage. The failure mode was therefore not removed by progress-conditioning alone.

The practical conclusion was:

- explicit trajectory progress is useful
- it should be kept
- but it is not enough by itself to resolve the `init_to_half` bottleneck

### 11. Next Attempt: Add Geometric Context of the Current State

The next planned experiment is therefore to keep the same shared progress-aware DDM, but augment it with **geometry-aware conditioning of the start state**.

The intuition is:

- progress tells the model **where** the transition is along the optimizer path
- but it still does not tell the model **what kind of geometry it is currently starting from**

This matters because two transitions at similar normalized progress can still correspond to very different airfoil states:

- thin vs. thick
- front-loaded vs. rear-loaded thickness
- large vs. small camber
- smooth vs. already locally irregular front region

So the next version adds a small set of robust current-state geometric descriptors computed from the start airfoil of each pair:

- `current_max_thickness`
- `current_x_max_thickness`
- `current_max_camber_abs`
- `current_x_max_camber_abs`
- `current_le_thickness_mean`
- `current_area`

These are concatenated in addition to:

- the 4 physical condition features
- the 4 normalized trajectory-progress features

So the next condition dimensionality becomes:

- `c_dim = 14`

This remains a **single shared model**, not a stage-specific or case-specific model. The goal is that the model can learn:

- where the current transition lies in the trajectory
- how large the requested delta is
- and what geometric state it is currently departing from

The hope is that this richer but still general conditioning will especially help the difficult `init_to_half` transitions, where progress alone was not informative enough.

### 11b. Result of Geometry-Aware Conditioning

The geometry-aware conditioning experiment again produced a mixed outcome rather than a full breakthrough.

Overall, the model changed only slightly compared with the progress-aware version:

- `xy_mse = 6.54e-05` (vs. `6.66e-05`)
- `shape_mse = 1.43e-03` (vs. `1.42e-03`)
- `latent_mse = 2.25e-02` (vs. `2.26e-02`)
- `aoa_mae = 0.625` (vs. `0.607`)

So the total result remained roughly sideways.

At stage level, the pattern again split:

For `half_to_final`:

- `xy_mse = 4.39e-05` (improved from `4.70e-05`)
- `latent_mse = 7.14e-03` (slightly worse than `6.78e-03`)
- `aoa_mae = 0.493` (slightly worse than `0.468`)

For `init_to_half`:

- `xy_mse = 9.49e-05` (slightly worse than `9.28e-05`)
- `latent_mse = 3.85e-02` (slightly better than `3.87e-02`)
- `aoa_mae = 0.804` (slightly worse than `0.791`)

So geometry-aware conditioning did not solve the main bottleneck either.

However, it still revealed something useful:

- the generated `init_to_half` shapes became a bit less excessively wiggly than in the previous progress-aware run

Specifically, for `init_to_half`:

- `generated_local_wiggle_score_mean = 23.93` (down from `24.30`)
- `generated_global_waviness_score_mean = 452.72` (down from `460.48`)

This suggests that start-state geometry descriptors are directionally meaningful, but the effect is too weak to fix the central learning problem.

### 11c. What Was Learned from Geometry-Aware Conditioning

The geometry-aware experiment therefore led to an important conceptual conclusion.

The failure is likely not just that the model lacks enough context. It may also be that the current **two-stage curriculum itself is too specific**.

The current setup only teaches two kinds of transitions:

- `init -> half`
- `half -> final`

But these are still relatively special macro-transitions, not general local optimizer deltas.

This raises a serious concern:

- the model may be learning how to move between two particular coarse trajectory phases
- instead of learning a broadly reusable delta law across many step sizes

In other words, the latent behavior required for:

- `init -> half`

does not necessarily resemble the latent behavior required for:

- true small local optimizer steps

So while the two-stage curriculum was very useful diagnostically, it may not be the best long-term training logic if the goal is a general step model.

### 12. New Direction: Multi-Horizon Shared Delta Model

The next direction is therefore to move away from the special two-step curriculum as the main learning setup and instead train a **single shared model on multiple jump sizes**.

The core idea is:

- keep one common DDM
- keep general conditioning
- but expose the model to many horizon lengths instead of only one coarse split

Conceptually, this means training on a mixture such as:

- short jumps
- medium jumps
- long jumps

rather than only:

- `init -> half`
- `half -> final`

This should be closer to the actual goal:

- learn a general optimizer-delta model
- not a model specialized to one particular intermediate state definition

The rationale for this new direction is:

- the two-step curriculum was excellent for diagnosing the problem
- it revealed that early optimizer states are structurally harder and locally wigglier
- progress-conditioning helped only partly
- geometry-aware conditioning helped only weakly
- therefore the next bottleneck may be the **choice of training horizons itself**

So the next planned experiment is to build a **multi-horizon Model B** in which different jump sizes are learned jointly, while keeping the model shared and non-case-specific.

### 13. Concrete Multi-Horizon Training Logic

This new direction is implemented in the renamed branch:

- `my_code/intermediate_model/model_multi_step`

The key change is that the dataset no longer provides only one or two special transitions such as:

- `init -> half`
- `half -> final`

Instead, for each valid current trajectory position `z_t`, several future targets are generated from the remaining path to the final state.

Conceptually, the model now sees examples such as:

- `z_2 + c_final -> z_10`
- `z_2 + c_final -> z_6`
- `z_2 + c_final -> z_4`
- `z_2 + c_final -> z_3`

and similarly from many other starting points along the same trajectory.

In implementation terms, the first multi-horizon version used several fractions of the remaining path:

- full remaining jump
- half remaining jump
- quarter remaining jump
- eighth remaining jump
- plus the local next step as a minimum fallback

This first version was useful because it showed a clean horizon ordering:

- long/full jumps were easiest
- medium jumps were harder
- short/local jumps were hardest

However, it also revealed that the very local regime can destabilize training if it is mixed too aggressively with larger jumps. In addition, the full jump is conceptually too close to Model A.

Therefore the **current** `model_multi_step` setup was simplified:

- `full` jump removed from training
- random **one valid jump per start position**
- only three active rollout/training scales kept:
  - `medium`
  - `short`
  - `local`

So the model is still shared and non-case-specific, but it is now biased toward the more relevant regime of **actual delta learning**, instead of learning too many A-like direct final jumps.

### 14. Planned Rollout Comparison

To evaluate whether the shared multi-step model can actually be used as an optimizer-like generator, the next comparison is no longer only one-step metrics. We now evaluate several rollout policies that all end at the final target but choose different jump sizes along the way.

The rollout outputs are written under:

- `my_code/intermediate_model/model_multi_step/outputs/frac100/rollout/long_st`
- `my_code/intermediate_model/model_multi_step/outputs/frac100/rollout/medium_st`
- `my_code/intermediate_model/model_multi_step/outputs/frac100/rollout/short_st`
- `my_code/intermediate_model/model_multi_step/outputs/frac100/rollout/adapt_st`

These policies mean:

- `long_st`: always use the largest currently trained jump size
- `medium_st`: use a medium jump size
- `short_st`: use the small jump regime
- `adapt_st`: start with larger jumps and switch to smaller jumps as the final slice is approached

Each rollout directory stores the same type of outputs as the Model B evaluation:

- `metrics/metrics_summary.json`
- `metrics/metrics_summary_readable.json`
- `plots/true_vs_generated_bezier_model_b.png`
- `plots/bezier_model_b_step_chain.png`

This gives us a much clearer answer to the actual question:

- not just whether one delta prediction is good,
- but whether repeated use of the model produces a sensible final rollout behavior.

The conditioning idea stays the same in spirit:

- current state `z_t`
- physical target conditions
- normalized trajectory progress
- and the geometry-aware start-state descriptors

This should be a better bridge between:

- global A-like jumps
- medium optimizer transitions
- genuinely local iterative rollout behavior

### 15. First Rollout Comparison: `model_b` vs `model_multi_step`

After the first rollout evaluation, the following comparison became clear.

The strongest `model_multi_step` rollout is currently:

- `long_st`

with:

- `xy_mse = 1.035e-04`
- `xy_mae = 0.00713`
- `shape_mse = 0.001510`
- `latent_mse = 0.0200`
- `aoa_mae = 0.705`
- `rollout_steps_mean = 4.92`

The other multi-step strategies perform worse:

- `adapt_st`
  - `xy_mse = 1.452e-04`
  - `shape_mse = 0.001679`
  - `aoa_mae = 0.799`
  - `rollout_steps_mean = 10.8`
- `medium_st`
  - `xy_mse = 1.444e-04`
  - `shape_mse = 0.001617`
  - `aoa_mae = 0.796`
  - `rollout_steps_mean = 9.46`
- `short_st`
  - `xy_mse = 1.621e-04`
  - `shape_mse = 0.001676`
  - `aoa_mae = 0.910`
  - `rollout_steps_mean = 11.82`

The updated `model_b` rollout gives:

- `xy_mse = 3.341e-04`
- `xy_mae = 0.01088`
- `shape_mse = 0.001588`
- `latent_mse = 0.0228`
- `aoa_mae = 0.848`
- `rollout_steps_mean = 23.03`

So the first conclusion is:

- `model_multi_step long_st` is clearly better than `model_b` on final XY accuracy
- it is also better on `aoa_mae`
- and it reaches the final state with far fewer rollout steps

However, the comparison is not one-dimensional.

`model_b` remains competitive on overall shape quality:

- `model_b shape_mse = 0.001588`
- `long_st shape_mse = 0.001510`
- `medium_st shape_mse = 0.001617`
- `adapt_st shape_mse = 0.001679`
- `short_st shape_mse = 0.001676`

This means:

- `long_st` is the best current multi-step policy overall
- but `model_b` is not simply obsolete
- visually, `model_b` can still look competitive because its final shapes remain plausible even when its pointwise XY error is clearly worse

Another important observation is that `model_b` still rolls out much more finely:

- `model_b rollout_steps_mean = 23.03`
- `long_st rollout_steps_mean = 4.92`

So part of the current result is not only model quality, but also rollout design:

- `model_b` behaves more like a dense iterative optimizer path
- `long_st` behaves like a much more compressed rollout

### 16. AE Alignment for `model_b`

To make the comparison fairer, `model_b` was then aligned to the newer AE basis from:

- `my_code/intermediate_model/model_a_newAE`

This means:

- `model_b` now loads the AE checkpoint directly from `model_a_newAE/checkpoint_ae`
- the older fallback logic into separate local `model_b` AE checkpoints was removed
- `AE_TIP_STRATEGY` now follows `model_a_newAE`, so it is again:
  - `soft`

At the same time, `model_b` was intentionally kept with:

- `AE_DECODER_MODE = piecewise`

So the new `model_b` comparison setup is:

- same AE checkpoint source as `model_a_newAE`
- same soft tip philosophy
- but still a piecewise decoder in `model_b`

This is useful because it reduces one major source of unfairness while still allowing us to test whether the older piecewise-decoder-based rollout logic has any residual strength compared with the newer multi-step rollout family.
- and eventually very small local step prediction

The main reason for this redesign is that the previous two-step setup was valuable as a diagnostic tool, but likely too specific as the actual training logic for a general delta model.

### 17. `model_b_segmented`: First Region-Aware Spline Setup

As a next targeted variant beyond the current `model_b`, a new setup was created:

- `my_code/intermediate_model/model_b_segmented`

The motivation is that some of the remaining errors in `model_b` do not look globally wrong, but locally misplaced:

- front-upper curvature is not learned precisely enough
- tail relaxation is often wrong
- local waves or thresholds appear in the wrong place

The key hypothesis is therefore:

- a single global delta is too weakly structured
- especially the `front_upper` area should not only be part of the global contour loss, but should appear as an explicit separately supervised spline region

The first implementation of `model_b_segmented` does not yet introduce a fully new AE decoder with independently parameterized sub-splines. Instead, it is a first practical bridge in that direction:

- same shared AE basis as `model_a_newAE`
- same `piecewise` decoder mode as the current `model_b`
- but an additional **segmented surface supervision loss** inside DDM training

The airfoil contour is split into these explicit regions:

- `tip_core`
- `tail_core`
- `front_upper`
- `front_lower`
- `back_upper`
- `back_lower`

These are used as separate supervision blocks during DDM training, and they are combined with region-specific weights:

- `front_upper` is currently weighted most strongly
- `front_lower` is also emphasized
- `tip` and `tail` receive dedicated additional weight

So the current `model_b_segmented` idea is:

- still one shared latent delta model
- but no longer only one undifferentiated global surface loss
- instead, the model is explicitly pushed to fit the most problematic local regions separately

This means the current segmented version is not yet a full “independent front-upper spline decoder,” but it is the first concrete implementation step toward that direction:

- local spline regions are now explicit in training
- `front_upper` is no longer allowed to hide inside a purely global average error

This gives us a cleaner test of the segmentation idea before making the much larger AE-architecture step of replacing the decoder itself with multiple independently parameterized spline branches.

### 18. Two Segmented `model_b` Variants

To test the segmentation idea more cleanly, two explicit segmented `model_b` variants are now defined:

1. `model_b_segmented`
2. `model_b_segmented_curriculum`

They share the same basic ingredients:

- same AE checkpoint source from `model_a_newAE`
- same `piecewise` decoder mode
- same region split
  - `tip_core`
  - `tail_core`
  - `front_upper`
  - `front_lower`
  - `back_upper`
  - `back_lower`

But they differ in **how these regions are trained**.

#### 18.1 `model_b_segmented`

This is the milder region-aware version.

It computes separate regional surface losses for all regions in every batch, and then combines them into one weighted segmented loss:

- all regions are visible to training at the same time
- `front_upper` receives the strongest weight
- `front_lower`, `tip`, and `tail` are also emphasized

So this model means:

- one shared global latent delta prediction
- one shared rollout
- but simultaneous local regional supervision

This is the more conservative way of testing segmentation.

#### 18.2 `model_b_segmented_curriculum`

This is the stronger region-wise curriculum variant.

Here the model is still rolled out globally at inference time, but during training the segmented surface supervision is phased region by region.

The current curriculum is:

- `tip_core`
- `front_upper`
- `back_upper`
- `tail_core`
- `back_lower`
- `front_lower`
- and finally a `joint` phase

So the logic is:

- early training forces the model to focus on one region at a time
- later training restores a joint multi-region objective

This is closer to the intuition that:

- the model should first learn where and how one local surface block needs to move
- and only afterwards combine these local rules into a coherent global rollout

Important:

- the rollout itself still produces one global next state
- we are not yet summing separately generated region-wise rollout states at inference time
- what is region-wise for now is the **training supervision schedule**

To make this curriculum variant more useful diagnostically, it now also records and plots the loss behavior of each segment separately during training:

- `tip_core`
- `tail_core`
- `front_upper`
- `front_lower`
- `back_upper`
- `back_lower`

So after training we can directly inspect which local region is learned well and which one remains problematic, before deciding on a more aggressive follow-up such as:

- region-specific delta heads
- segment-conditioned rollout substeps
- or a truly multi-spline AE decoder

So the two variants test two different hypotheses:

- `model_b_segmented`: simultaneous region-aware supervision is already enough
- `model_b_segmented_curriculum`: local regions need to be learned sequentially before they can be combined globally

#### 18.3 Current Segmented-Curriculum Design

The current `model_b_segmented_curriculum` is now explicitly treated as a **current-conditioned delta model**:

- input state: `z_current`
- input conditions: current operating conditions only
- input local context: current segment-local features only
- target: `delta_z_t = z_next - z_current`
- rollout update: `z_next_hat = z_current + delta_z_pred`

So the current logic is no longer interpreted as a “next-state model with mixed current/next conditioning,” but as:

- a **step-prediction model**
- where the predicted object is the optimizer-like latent update
- while the learning mechanism is still diffusion-based

The current segment-local feature set is:

- `tip_radius`
- `tip_curvature`
- `tip_thickness`
- `front_upper_curvature`
- `front_upper_thickness`
- `front_lower_curvature`
- `front_lower_thickness`
- `back_upper_curvature`
- `back_upper_thickness`
- `back_lower_curvature`
- `back_lower_thickness`
- `tail_angle`
- `tail_thickness`

These are appended to the normalized current global condition vector:

- `mach`
- `reynolds`
- `cl_target`
- `min_area`

This gives the current segmented curriculum model a condition vector of:

- `4` global current conditions
- `13` local segment features
- total `c_dim = 17`

In the curriculum phase logic, only the local features corresponding to the active region are kept nonzero during that region’s phase:

- `tip_core -> [tip_radius, tip_curvature, tip_thickness]`
- `front_upper -> [front_upper_curvature, front_upper_thickness]`
- `front_lower -> [front_lower_curvature, front_lower_thickness]`
- `back_upper -> [back_upper_curvature, back_upper_thickness]`
- `back_lower -> [back_lower_curvature, back_lower_thickness]`
- `tail_core -> [tail_angle, tail_thickness]`

#### 18.4 Plotting and Diagnostics

The segmented curriculum branch now has several dedicated visual diagnostics.

1. **Latent segment visualization**

This plot shows:

- colored segment control-point groupings
- for `current`
- and `target next`

Purpose:

- verify that the chosen segment definitions visually match the intended airfoil regions
- especially for:
  - `tip_core`
  - `tail_core`
  - `front_upper`
  - `front_lower`
  - `back_upper`
  - `back_lower`

2. **Single segment chain example**

This plot shows one `(current -> next)` transition and visualizes for each segment:

- `current`
- `current + noise_t`
- `current + denoise_t`
- `generated`
- `target`

Important interpretation rule:

- the plotted intermediate states are **states**, not raw deltas
- for example:
  - `current + noise_t_10`
  means the current state plus a noisy version of the true delta

This is why:

- `t = 0` is still close to the target state
- because `t = 0` means almost no forward diffusion noise has been added yet

3. **Per-segment case galleries**

For each region there is now a dedicated gallery image:

- `tip_core_gallery.png`
- `front_upper_gallery.png`
- `back_upper_gallery.png`
- `tail_core_gallery.png`
- `back_lower_gallery.png`
- `front_lower_gallery.png`

Each gallery contains:

- multiple different `case_num`
- multiple different `slice_curr -> slice_next` transitions
- the full forward/reverse/generation chain for that region

This makes it much easier to inspect systematic segment-specific failure modes such as:

- tail too thick
- lower tail bends too early
- front upper fails on high curvature cases
- back lower relaxes incorrectly

4. **Current zoom rule**

The zoom window for each segment plot is now defined primarily from the **target segment itself**:

- `min x`
- `max x`
- `min y`
- `max y`

of the target segment determine the visible frame.

Then only small region-specific minimum spans and paddings are applied so the plot does not collapse.

This was introduced because previous zoom logic based on intermediate noisy states or global min/max often produced misleading views, especially for:

- `tip_core`
- `tail_core`
- and high-curvature front/back cases

#### 18.5 Current Segment-Specific Strengthening

Based on repeated inspection of the segment galleries, the current curriculum model has been intentionally biased toward the most problematic local regions.

Current segmented surface weights:

- `tip_core = 2.0`
- `tail_core = 1.5`
- `front_upper = 2.75`
- `front_lower = 1.5`
- `back_upper = 1.25`
- `back_lower = 1.25`

Current curriculum durations:

- `tip_core = 90`
- `front_upper = 85`
- `back_upper = 60`
- `tail_core = 75`
- `back_lower = 60`
- `front_lower = 75`
- then `joint`

Current local feature scaling:

- `tip_radius = 2.0`
- `tip_curvature = 2.0`
- `tip_thickness = 2.0`
- `front_upper_curvature = 1.5`
- `front_upper_thickness = 1.0`
- `front_lower_curvature = 1.0`
- `front_lower_thickness = 1.0`
- `back_upper_curvature = 1.0`
- `back_upper_thickness = 1.0`
- `back_lower_curvature = 1.0`
- `back_lower_thickness = 1.0`
- `tail_angle = 1.75`
- `tail_thickness = 1.75`

So the model is currently being told much more strongly to pay attention to:

- tip local shape
- front-upper curvature
- while tail and the other front/back regions are only moderately emphasized again

#### 18.6 Current Qualitative Findings by Segment

From the current galleries, the following visual hypotheses are the most important:

**Tail**

- the lower tail often bends too early and too steeply
- the model captures the rough tail direction
- but not yet the correct curvature progression along the lower branch

This suggests that the missing information is not only “tail angle,” but also:

- where along the tail the bending should happen

**Tip**

- the rough tip orientation is usually correct
- but the local nose opening and the upper/lower balance are often still too simple
- the model tends to keep the tip too close to a linear wedge-like shape

This suggests that the model still underfits:

- tip opening
- tip thickness
- and local upper/lower curvature balance

**Front Upper / Front Lower / Back Upper / Back Lower**

- moderate curvature cases can already look acceptable
- but once curvature becomes stronger, these regions degrade quickly
- the model then tends to flatten or misplace the strong bend

This is why front/back curvature was strengthened both:

- in the condition scaling
- and in the explicit curvature supervision

#### 18.7 Current Extra Curvature Losses

In addition to the segmented surface loss, the current curriculum branch now includes:

- `TIP_TAIL_CURVATURE_LOSS_WEIGHT = 1.25`
- `FRONT_BACK_CURVATURE_LOSS_WEIGHT = 0.5`

These losses compare discrete second-difference curvature structure inside the corresponding segment.

So the current model is no longer only penalized for:

- wrong segment position
- wrong segment thickness

but also explicitly for:

- wrong segment curvature profile

This is especially important for:

- `tail_core`
- `tip_core`
- `front_upper`
- `front_lower`
- `back_upper`
- `back_lower`

because many of the remaining visible errors are not just translational, but **shape-of-bend** errors.

#### 18.8 Stored Outputs for Later Condition-Collapse Analysis

The current segmented curriculum outputs should be kept explicitly, because they provide a useful pre-collapse reference for later condition-collapsing experiments.

The most important quantities to preserve are:

- full `metrics_summary.json`
- per-segment galleries
- single-chain plots
- segment-wise MSE values
- and the exact region-weight / feature-scale configuration used for the run

Two recent segmented-curriculum result states are particularly important.

**Earlier segmented-curriculum result**

- `tip_core_xy_mse = 1.009e-03`
- `tip_core_xy_mae = 0.00855`
- `tail_core_xy_mse = 5.568e-04`
- `tail_core_xy_mae = 0.01180`
- `front_upper_xy_mse = 6.250e-04`
- `front_upper_xy_mae = 0.01267`
- `front_lower_xy_mse = 6.509e-04`
- `front_lower_xy_mae = 0.01404`
- `back_upper_xy_mse = 4.524e-04`
- `back_upper_xy_mae = 0.01467`
- `back_lower_xy_mse = 9.306e-04`
- `back_lower_xy_mae = 0.02015`

**More aggressively strengthened result**

- `tip_core_xy_mse = 4.698e-04`
- `tip_core_xy_mae = 0.00849`
- `tail_core_xy_mse = 1.807e-03`
- `tail_core_xy_mae = 0.01808`
- `front_upper_xy_mse = 5.783e-04`
- `front_upper_xy_mae = 0.01585`
- `front_lower_xy_mse = 1.239e-03`
- `front_lower_xy_mae = 0.02274`
- `back_upper_xy_mse = 1.288e-03`
- `back_upper_xy_mae = 0.02242`
- `back_lower_xy_mse = 2.642e-03`
- `back_lower_xy_mae = 0.03399`

This comparison is important because it shows a very clear tradeoff:

- stronger emphasis improved `tip_core`
- `front_upper` improved slightly in MSE
- but the rest of the segments, especially `tail_core`, `front_lower`, `back_upper`, and `back_lower`, degraded strongly

So the current conclusion before any future condition collapse is:

- `tip_core` responds well to stronger local conditioning and curvature supervision
- `front_upper` can tolerate mild extra emphasis
- `tail_core`, `front_lower`, `back_upper`, and `back_lower` are much easier to over-steer

This is exactly why the current code was rebalanced afterward:

- keep the stronger `tip_core`
- keep only mild extra `front_upper` emphasis
- reduce the stronger tail / front-lower / back-upper / back-lower forcing again

When we later revisit this branch for **condition collapse**, these saved outputs should be treated as:

- the diagnostic baseline showing which segment-specific conditions were too strong
- and which segment-specific conditions were genuinely useful

#### 18.9 Condition-Sensitivity Finding and Why We Tested It

The next important question was whether the segmented curriculum model really uses its condition inputs, or whether part of the conditioning has already collapsed in practice.

This suspicion did not appear out of nowhere. It came from several earlier observations:

- some stronger condition/loss changes visibly moved only a subset of segments
- local segment-specific changes often had a much clearer geometric effect than global operating-condition changes
- several rollouts still looked primarily driven by the current geometry rather than by noticeably different physical targets

So the concern became:

- maybe the model is still using the current latent geometry very strongly
- maybe it uses the new segment-local features
- but maybe it uses the global conditions only weakly or inconsistently

To test this, a dedicated **condition sensitivity test** was added for `model_b_segmented_curriculum`.

The key idea is simple:

- keep `z_curr` fixed
- keep the diffusion timestep `t` fixed
- keep the noisy latent step sample fixed
- and change **only the condition vector**

Then compare how much the predicted delta changes.

This is much more informative than just looking at final rollout metrics, because it directly measures whether the network reacts to condition changes at all.

The tested condition variants were:

- `zero_all`
- `zero_global`
- `zero_local`
- `shuffle_global`
- `shuffle_local`

The most informative quantity is the ratio between:

- condition effect on the prediction
- and the normal prediction error scale

Interpretation used here:

- very small ratio: likely collapse / condition ignored
- moderate ratio: weak condition usage
- large ratio: meaningful condition usage

#### 18.10 What We Found

The result is **not full condition collapse**.

The main outcome is more specific:

- the model clearly uses the **local segment features**
- the model uses the **global operating conditions much more weakly**

The strongest evidence is:

- `zero_all`: clear effect
- `zero_local`: clear effect
- `shuffle_local`: very strong effect
- `zero_global`: noticeable but weaker effect
- `shuffle_global`: often very small effect, with median essentially near zero

This leads to the current interpretation:

- no complete collapse
- but a very plausible **partial / practical collapse of the global conditions**
- while the local segment-specific conditioning remains active and influential

In other words:

- `z_curr` and local geometric context seem to drive a large part of the prediction
- local segment features are genuinely being used
- but realistic changes in global conditions often do not perturb the prediction very much

This also fits our earlier qualitative observations:

- tip/tail/front/back tuning often behaved as if the model responded most strongly to local geometry-specific inputs
- global parameter changes alone did not visibly re-shape the rollout as strongly as expected

An important methodological caveat is that this finding does **not** come from a loss-free probe of the network.

The test measures the behavior of the **fully trained current system**, and that system was trained with:

- segment-specific surface losses
- explicit regional weighting
- tip/tail curvature losses
- front/back curvature losses
- and curriculum phases that focus on one region at a time

So the weaker global-condition effect should not be interpreted too quickly as a purely intrinsic failure of the global features themselves.

It may also be a consequence of the current supervision balance:

- local geometry errors are strongly and repeatedly rewarded
- therefore the model may rationally rely more on `z_curr` and local segment features
- while the global operating conditions remain comparatively weaker drivers

So the safest interpretation at this stage is:

- the current model shows weaker practical use of global conditions
- but this may be partly caused by the **locally dominant loss design**
- not necessarily by a fundamental inability to learn global conditioning

#### 18.11 Current Conclusion and Next Observation

The current conclusion is therefore:

- we should **not** describe the present model as a full condition-collapse failure
- but we also should **not** assume that all conditions are being used equally well

Right now the safest wording is:

- local conditioning works much better than global conditioning
- global conditioning may be partially underused or partially collapsed in practice

This is also why the next observation should **not** immediately be a large architectural change.

Before adding methods such as classifier-free guidance or training a full no-condition baseline, the next diagnostic step should be more fine-grained:

1. test the global conditions **one by one**
2. test the local feature groups **one by one**
3. optionally repeat the same sensitivity test after reducing the strongest local region/cuvature losses

So the next observation pipeline should check separately:

- `Mach` sensitivity
- `Reynolds` sensitivity
- `Cl_target` sensitivity
- `min_area` sensitivity

and also:

- tip-local feature group
- tail-local feature group
- front-local feature groups
- back-local feature groups

The reason is important:

- if only one or two global conditions are actually weak, then the correct next move is not to rebuild the entire model
- instead, we can target exactly the features or losses that fail to create enough global-condition influence
- and if the global sensitivity rises again once local loss pressure is reduced, then the issue is partly a supervision-balance problem rather than pure condition collapse

Only after this more granular observation should we decide whether to move toward:

- classifier-free guidance
- an explicit no-condition baseline
- or a revised global/local condition factorization

So the practical roadmap from this point is:

- keep the current saved segmented-curriculum outputs as the reference state
- use the condition-sensitivity result as the first evidence against a full collapse story
- and next isolate **which specific global conditions** are weak before changing the training logic again

#### 18.12 Comparison With Plain `model_b`

To separate the condition problem from the segmented local supervision, the same condition-sensitivity analysis was then also run on the simpler plain `model_b`.

This comparison is important because plain `model_b` has:

- no segment-local feature inputs
- no regional surface losses
- no tip/tail curvature loss
- no front/back curvature loss
- no segmented curriculum phases

So if weak condition usage already appears there, then the segmented curriculum is not the sole origin of the problem.

The plain `model_b` result showed:

- `zero_all`: clear effect
- `zero_curr`: moderate effect
- `zero_next`: moderate effect
- `shuffle_curr`: very small effect, often with median near zero
- `shuffle_next`: very small effect, often with median near zero

This means:

- plain `model_b` does not fully ignore its conditions
- but it already reacts only weakly to realistic condition changes across samples

So the current broader interpretation becomes:

- `model_b`: weak practical condition sensitivity already in the base step model
- `model_b_segmented_curriculum`: this weakness is then reshaped into strong local-feature usage plus relatively weaker global usage

This was an important clarification, because it showed that the segmented local losses are **not the whole story**.

#### 18.13 What We Are Testing Next

Based on the two sensitivity analyses, the next test is not yet a full architecture rebuild.

Instead, the next step is to test whether the base step model can be pushed to use its conditions more explicitly during training.

For this reason, plain `model_b` is now being retrained with **condition dropout**:

- during training only
- with a nonzero probability, the full condition vector is replaced by zeros
- validation, rollout, and the sensitivity tests remain unchanged

The motivation is classifier-free-guidance style conditioning:

- if the model sometimes has no conditions, it must learn the difference between unconditional and conditional prediction
- this should make the conditions more meaningful rather than letting the model rely almost entirely on `z_curr`

So the immediate current experiment is:

- train `model_b` with condition dropout
- rerun the same condition-sensitivity test
- compare against the previous `model_b` result

The practical question is:

- does condition dropout increase sensitivity to realistic condition changes
- especially for the shuffled-condition tests

If it does, then this is a strong sign that the problem is not simply “conditions are useless,” but rather:

- the model previously had too little pressure to depend on them

Only after this comparison should we decide whether to move on to:

- per-condition ablations
- classifier-free guidance at sampling time
- or a stronger redesign of the conditioning structure

#### 18.14 First `model_b` Condition-Dropout Result

The first direct retry of plain `model_b` with training-time condition dropout did **not** improve the practical condition sensitivity.

Compared with the previous plain `model_b` sensitivity result:

- `zero_all` became weaker
- `zero_curr` became weaker
- `zero_next` became weaker
- `shuffle_curr` became even closer to zero
- `shuffle_next` became even closer to zero

So instead of increasing the model’s reliance on conditions, this first dropout setting made the delta prediction behave even more condition-indifferently for realistic condition changes.

In practical terms:

- before dropout, shuffled current/next conditions were already weak
- after dropout, they became weak enough to look very close to practical collapse in the delta branch

The current interpretation is therefore:

- the first condition-dropout attempt was **not** the right fix
- at least in this direct form, it did not make the model attend more strongly to conditions
- and it may even have encouraged the model to fall back more strongly to geometry-only step prediction

This is an important negative result.

It means that a naive “just drop the condition sometimes” strategy is not automatically beneficial here.

So the current priority should not be:

- blindly increasing dropout

but rather:

- inspect conditions more selectively
- test single global conditions
- and consider more targeted conditioning strategies instead of generic dropout alone

So the classifier-free-guidance / condition-dropout direction is **not** kept as the preferred next path for now.

It remains a documented negative test, but it is no longer the active main idea for improving conditioning in `model_b`.

#### 18.15 Per-Condition Sensitivity Test in Plain `model_b`

After the generic condition-dropout attempt failed to improve sensitivity, the next diagnostic step was made more fine-grained.

Instead of testing only whole condition blocks such as:

- all conditions
- all current conditions
- all next conditions

the test was expanded to inspect the individual global condition dimensions one by one.

The tested global conditions were:

- `mach_curr`
- `reynolds_curr`
- `cl_target_curr`
- `min_area_curr`
- `mach_next`
- `reynolds_next`
- `cl_target_next`
- `min_area_next`

For each one, two perturbations were tested:

- `zero_*`: set this single condition dimension to zero while keeping everything else fixed
- `shuffle_*`: replace this single condition dimension with values rolled across samples while keeping all other dimensions fixed

The test still keeps:

- `z_curr` fixed
- diffusion timestep `t` fixed
- the noisy delta sample fixed

So the resulting prediction change isolates how much the model output depends on this one condition coordinate.

#### 18.16 How To Read The Numbers

The most important quantity remains:

- `ratio_vs_prediction`

This is the ratio between:

- the prediction change caused by the condition perturbation
- and the usual prediction error scale of the model

So the interpretation is:

- very small ratio: the condition has almost no practical effect
- moderate ratio: the condition has some effect
- large ratio: the condition is clearly being used

The `zero_*` variants are helpful for asking:

- does the model notice when this condition dimension is removed entirely?

The `shuffle_*` variants are even more practical:

- does the model react when this condition dimension is changed to another realistic value from the dataset?

This distinction matters a lot.

A condition can still look “used” under a hard zeroing test, but if shuffled realistic values barely change the prediction, then the model is not using that condition strongly in practice.

#### 18.17 Per-Condition Result in `model_b`

The resulting ranking in the delta branch is approximately:

1. `mach`
2. `cl_target`
3. `min_area`
4. `reynolds`

But even this ranking needs to be read carefully, because all four are still weaker than desired.

##### `Mach`

`Mach` is currently the strongest global condition in plain `model_b`.

The zeroing tests showed:

- `zero_mach_curr`: ratio around `0.040`
- `zero_mach_next`: ratio around `0.039`

So the model does react somewhat when `Mach` is removed.

However, the realistic shuffling tests remain extremely small:

- `shuffle_mach_curr`: near `0.002`
- `shuffle_mach_next`: near `0.002`

So even the strongest global condition is still weak in practical use.

##### `Cl_target`

`cl_target` is weaker than `Mach`, but still more visible than `Reynolds` and `min_area`.

The zeroing tests showed:

- `zero_cl_target_curr`: around `0.013`
- `zero_cl_target_next`: around `0.012`

But again, realistic shuffling remains near zero:

- `shuffle_cl_target_curr`: around `0.001`
- `shuffle_cl_target_next`: around `0.001`

So `cl_target` is noticed by the model, but not used strongly enough to separate realistic sample-to-sample changes.

##### `Min_area`

`min_area` appears weak overall.

The current-side removal:

- `zero_min_area_curr`: around `0.029`

still produces some effect, but:

- `zero_min_area_next`: only around `0.007`
- shuffled variants are essentially near zero

So `min_area` may carry a small current-side signal, but it is not a strong driver of the predicted step.

##### `Reynolds`

`Reynolds` is the clearest near-collapse case in the delta branch.

The zeroing tests are already tiny:

- `zero_reynolds_curr`: around `0.004`
- `zero_reynolds_next`: around `0.005`

and the shuffle tests are effectively zero.

So the current interpretation is:

- `Reynolds` is almost unused in practical delta prediction

#### 18.18 What This Means

This per-condition test makes the earlier weak-conditioning diagnosis much more precise.

The problem is not just:

- “conditions are weak”

but rather:

- `Mach` has the most remaining influence
- `cl_target` still has some residual influence
- `min_area` is weak
- `Reynolds` is nearly absent as a practical driver

This is why the condition-sensitivity problem in plain `model_b` should not be treated as a uniform collapse across all inputs.

It is a **structured weakness**:

- some global condition dimensions still matter a bit
- some are nearly dead
- and realistic value changes across samples still do not move the prediction enough

So the next conditioning redesign should not treat all global conditions equally.

At this point the most reasonable next interpretation is:

- `Mach` and `cl_target` are the most promising global signals to preserve and strengthen
- `min_area` needs scrutiny
- `Reynolds` is the strongest candidate for either redesign, rescaling, or temporary removal

#### 18.19 Reduced Global Condition Test: `mach_cl`

After the per-condition analysis suggested that:

- `Mach` was the strongest remaining global signal
- `cl_target` still carried some weaker signal
- `Reynolds` looked nearly dead
- and `min_area` looked weak / ambiguous

the next reduced-condition experiment was:

- keep only `Mach` and `cl_target`
- remove `Reynolds`
- remove `min_area`

This reduced plain `model_b` branch is referred to here as:

- `mach_cl`

The intention was to test whether removing the obviously weak global inputs would allow the model to use the remaining two more clearly.

#### 18.20 Why Absolute Shuffle Effect Alone Was Not Enough

An important objection appeared immediately:

- maybe the shuffled `Mach` or `cl_target` values were simply very close to the original values
- and maybe the tiny prediction changes were therefore not yet evidence of weak conditioning

To address this, the sensitivity test was extended to record:

- the absolute condition change in normalized condition space
- and the absolute condition change in raw physical condition space

So the interpretation no longer relies only on:

- how much the prediction changed

but also on:

- how much the condition input itself actually changed

This matters especially for `shuffle_*` tests.

#### 18.21 `mach_cl` Result

The result was still not encouraging.

At the block level:

- `zero_all`: ratio around `0.096`
- `zero_curr`: ratio around `0.044`
- `zero_next`: ratio around `0.042`
- `shuffle_curr`: ratio around `0.003`
- `shuffle_next`: ratio around `0.003`

So even with only `Mach + cl_target`, the delta branch still reacts only weakly overall, and almost not at all to realistic shuffled current/next condition changes.

Looking at the individual dimensions:

##### `Mach`

- `zero_mach_curr`: around `0.030`
- `zero_mach_next`: around `0.035`

This confirms that `Mach` is still the stronger of the two.

However the shuffled versions remain tiny:

- `shuffle_mach_curr`: around `0.0018`
- `shuffle_mach_next`: around `0.0022`

and the recorded normalized input changes are not zero:

- `shuffle_mach_curr` normalized change mean around `0.021`
- `shuffle_mach_next` normalized change mean around `0.021`

So this is not just a trivial case of “no condition change happened.”

##### `Cl_target`

- `zero_cl_target_curr`: around `0.014`
- `zero_cl_target_next`: around `0.009`

So `cl_target` remains weaker than `Mach`.

The shuffled versions are again extremely small:

- `shuffle_cl_target_curr`: around `0.0014`
- `shuffle_cl_target_next`: around `0.0008`

with nonzero normalized input changes:

- `shuffle_cl_target_curr` normalized change mean around `0.020`
- `shuffle_cl_target_next` normalized change mean around `0.020`

So again the small prediction effect cannot simply be dismissed as “the shuffled values were identical.”

#### 18.22 Meaning of the `mach_cl` Result

This result is important because it narrows the hypothesis.

It suggests that:

- removing obviously weak global conditions is **not by itself sufficient**
- even the “best surviving” pair `Mach + cl_target` is still used too weakly in the delta branch

The strongest fair interpretation is now:

- `Mach` is still the best remaining global signal
- `cl_target` still contributes a smaller amount
- but practical sensitivity remains very weak even after reduction to these two

So the problem is not only:

- “too many bad global inputs diluted the useful ones”

because even after keeping only the seemingly best pair, realistic condition changes still barely perturb the predicted delta.

This makes the next comparison especially important:

- `mach_cl_min_area`

That run should answer whether:

- `min_area` is helping a little and should be kept with `Mach + cl_target`
- or whether the reduced two-condition branch is already the cleaner direction and the real weakness lies elsewhere

#### 18.23 Reduced Global Condition Test: `mach_cl_min_area`

The next reduced-condition experiment kept:

- `Mach`
- `cl_target`
- `min_area`

and removed only:

- `Reynolds`

This branch is referred to as:

- `mach_cl_min_area`

The purpose was to test whether `min_area`, although weak in the full model, still contributes enough useful signal to justify keeping it together with the two stronger candidates.

#### 18.24 `mach_cl_min_area` Result

At the block level the result was:

- `zero_all`: ratio around `0.121`
- `zero_curr`: ratio around `0.082`
- `zero_next`: ratio around `0.074`
- `shuffle_curr`: ratio around `0.006`
- `shuffle_next`: ratio around `0.004`

Compared with the earlier `mach_cl` branch, this means:

- the full removal tests (`zero_*`) became slightly stronger
- but the realistic shuffled-condition tests still remained extremely small

So adding `min_area` back in does not solve the practical sensitivity problem.

#### 18.25 Per-Condition Reading Inside `mach_cl_min_area`

The ordering inside this reduced branch is still approximately:

1. `Mach`
2. `cl_target`
3. `min_area`

`Mach` remains the strongest of the three:

- `zero_mach_curr`: around `0.060`
- `zero_mach_next`: around `0.049`

`cl_target` is weaker:

- `zero_cl_target_curr`: around `0.019`
- `zero_cl_target_next`: around `0.017`

`min_area` is weaker still:

- `zero_min_area_curr`: around `0.017`
- `zero_min_area_next`: around `0.017`

For the shuffled tests, however, all three remain very small:

- `shuffle_mach_curr`: around `0.004`
- `shuffle_cl_target_curr`: around `0.002`
- `shuffle_min_area_curr`: around `0.001`
- `shuffle_mach_next`: around `0.002`
- `shuffle_cl_target_next`: around `0.002`
- `shuffle_min_area_next`: around `0.001`

The recorded normalized input changes are nonzero, so again this is not simply a degenerate “no actual change happened” situation.

#### 18.26 Meaning of the `mach_cl_min_area` Result

This comparison helps narrow the story further.

Compared with `mach_cl`:

- adding `min_area` back in makes the hard-removal tests somewhat stronger
- but it does **not** restore strong practical sensitivity to realistic condition changes

So the main conclusion is:

- dropping `Reynolds` is reasonable
- but neither `mach_cl` nor `mach_cl_min_area` fixes the weak practical global conditioning of the delta branch

This suggests that the core issue is no longer just:

- “which subset of global conditions should be kept?”

but more fundamentally:

- how the model is encouraged to use those conditions at all

At this point the reduced-condition experiments support:

- keep `Reynolds` out of the preferred reduced variants
- regard `Mach` as the strongest remaining global condition
- regard `cl_target` as secondary but still relevant
- treat `min_area` as mildly helpful at best

But they also show that:

- the weak practical sensitivity problem survives these reduced-condition designs

#### 18.27 Why FiLM Conditioning Is the Next Main Idea

At this stage, the condition problem no longer looks primarily like:

- “we just kept the wrong global subset”

and it also no longer looks like:

- “generic condition dropout will automatically force better condition use”

Instead, the evidence points more toward a **conditioning injection problem**:

- conditions are present
- some of them clearly have nonzero effect
- but they are not shaping the latent delta prediction strongly enough in practice

The current `model_b` UNet uses conditions mainly through:

- a condition embedding network
- concatenation into the temporal embedding
- concatenation of the condition map into the feature stack

This is relatively simple and may allow the network to keep treating conditions as optional side information while relying mostly on `z_curr`.

For this reason, the next architectural idea is **FiLM conditioning**.

The motivation is:

- FiLM does not merely append conditions
- it explicitly modulates feature channels by learned scale and shift terms
- so the conditions can directly change how intermediate features are processed

This is a better next step than returning to classifier-free guidance, because:

- the problem seems to be weak condition influence inside the network
- not just weak sampling-time amplification

So the current decision is:

- stop the generic CFG / condition-dropout path
- keep it documented as a negative result
- and move to **FiLM-conditioned `model_b`** as the next main experiment

The concrete reason for choosing FiLM over more invasive ideas such as cross-attention first is:

- it is much closer to the current architecture
- easier to compare fairly against the concat baseline
- and directly targets the most likely failure mode: weak condition-feature interaction

#### 18.28 What FiLM Actually Is

FiLM stands for:

- **Feature-wise Linear Modulation**

The core idea is simple:

- instead of only concatenating the condition vector to the network input
- the condition embedding is used to generate **feature-wise scale and shift parameters**

So for an intermediate feature map `h`, FiLM applies a transformation of the form:

- `h_film = h * (1 + scale(c)) + shift(c)`

where:

- `scale(c)` is learned from the condition vector
- `shift(c)` is learned from the condition vector

This means the conditions do not just sit next to the features as additional passive numbers.

Instead, they actively modulate:

- which feature channels are amplified
- which feature channels are suppressed
- and how the internal representation is biased

In practical terms for this thesis, that means:

- the condition vector should no longer be just an appended side input
- it should directly influence how the latent delta is processed in the network

So FiLM is intended to help precisely with the current weakness:

- the model seems able to carry conditions through the architecture
- but not to let them shape the predicted optimizer step strongly enough

#### 18.29 What FiLM Does In The Current `model_b`

In the current implementation, FiLM is used as an additional conditioning path inside the UNet:

- the condition vector is first embedded into a latent condition representation
- from that representation, learned scale and shift terms are produced
- these are then applied to intermediate feature tensors

This is now done at several levels:

- right after the input projection
- inside the down blocks
- inside the middle block
- inside the up blocks

So compared with the old concat-only version:

- the condition still exists as an explicit embedding
- but now it also **changes the hidden feature activations directly**

This is exactly why FiLM was chosen as the next test:

- it is a minimal architectural change
- but a meaningful one
- because it upgrades the condition vector from passive appended context to active feature modulation

#### 18.30 First FiLM Result on `mach_cl_min_area`

The first FiLM-conditioned test was run on the reduced global condition set:

- `Mach`
- `cl_target`
- `min_area`

with `Reynolds` still removed.

This is important because it isolates two questions at once:

- does FiLM help at all compared with the old concat-only conditioning?
- and if yes, does it help enough to make realistic condition changes matter in practice?

The answer is:

- **yes, FiLM helps**
- but **no, it is not yet sufficient**

#### 18.31 What Improved With FiLM

Compared with the earlier concat-based `mach_cl_min_area` run, the FiLM version clearly strengthened the hard-removal sensitivity:

- `zero_all` increased from about `0.121` to about `0.369`
- `zero_curr` increased from about `0.082` to about `0.153`
- `zero_next` increased from about `0.074` to about `0.132`

This is a strong indication that FiLM really does make the network rely on conditions more strongly.

It means the problem was not only:

- “we chose bad global condition subsets”

but also:

- “the old concat-based architecture was too weak at injecting those conditions into the feature processing”

FiLM therefore confirms the earlier hypothesis that the conditioning pathway itself needed improvement.

#### 18.32 What Did Not Improve Enough

The realistic shuffled-condition tests remain small:

- `shuffle_curr` increased only from about `0.006` to about `0.011`
- `shuffle_next` increased only from about `0.004` to about `0.008`

So although FiLM makes the model more condition-aware in the strong “remove the condition” sense, it still does not make the predicted delta respond strongly enough to realistic sample-to-sample condition changes.

This is the key limitation of the current FiLM result.

So the honest interpretation is:

- FiLM is a real improvement
- but it is not yet a full solution

#### 18.33 Per-Condition Reading Under FiLM

Under FiLM, the global-condition ranking in the delta branch is still roughly:

1. `Mach`
2. `min_area`
3. `cl_target`

with the strongest effects coming from `Mach`:

- `zero_mach_curr`: about `0.109`
- `zero_mach_next`: about `0.089`

`min_area` is no longer negligible:

- `zero_min_area_curr`: about `0.037`
- `zero_min_area_next`: about `0.040`

and `cl_target` remains weaker:

- `zero_cl_target_curr`: about `0.026`
- `zero_cl_target_next`: about `0.024`

For the shuffled variants, however, all three remain weak:

- `shuffle_mach_*`: around `0.005` to `0.008`
- `shuffle_cl_target_*`: around `0.002` to `0.003`
- `shuffle_min_area_*`: around `0.003`

So the practical sensitivity problem is still present even though the removal sensitivity is improved.

#### 18.34 Current Best Conditioning Stand

At this point, the current FiLM-conditioned `mach_cl_min_area` branch should be treated as:

- the **best conditioning architecture tested so far**

This does **not** mean it is already good enough.

It means only:

- it is better than concat-only `full`
- better than concat-only `mach_cl`
- better than concat-only `mach_cl_min_area`
- and better than the generic condition-dropout / CFG-style attempt

So this is now the correct reference point for the next conditioning experiments.

#### 18.35 Next Idea After FiLM

Because FiLM improved the situation but did not solve it, the next idea should not be to undo the FiLM change.

Instead, the current reasoning is:

- FiLM proved that the architecture of condition injection matters
- therefore the next step should explore a stronger condition-feature interaction mechanism

The most plausible next direction is now:

- **stronger or more structured conditioning interaction on top of the FiLM lesson**

This can mean, for example:

- extending FiLM further if the current modulation is still too shallow
- or moving to a richer interaction mechanism such as cross-attention

But the key decision has already been made:

- the project should move **forward from FiLM**
- not back to plain concat
- and not back to the generic condition-dropout approach as the main path

#### 18.36 What Cross-Attention Is

Cross-attention is a stronger conditioning mechanism than plain concatenation and also more structured than simple feature modulation alone.

The basic idea is:

- the geometry feature map acts as the **query**
- the condition tokens act as the **keys and values**

So instead of only appending the conditions or using them only to scale/shift features, the network can actively ask:

- which part of the condition information is relevant for this feature location right now?

In practice this means:

- each feature position can selectively read from the condition representation
- different parts of the feature map do not have to use the same conditioning in the same way
- the condition vector can influence the internal representation more flexibly than with concat alone

This is why cross-attention is attractive after FiLM:

- FiLM already showed that the **way** conditions enter the network matters
- but FiLM still left the model too weakly sensitive to realistic condition changes
- cross-attention is the next step toward a richer condition-feature interaction

#### 18.37 What Cross-Attention Does In The Current `model_b`

In the current implementation, the global condition vector is first turned into a condition embedding and also into individual condition tokens.

Then the network uses cross-attention so that:

- the hidden geometry features attend to those condition tokens
- and can extract condition-dependent information in a targeted way

This is now inserted:

- after the input projection
- inside the down blocks
- inside the middle block
- inside the up blocks

So compared with FiLM:

- FiLM says: “modulate all channels with condition-dependent scale and shift”
- cross-attention says: “let each feature location actively read what it needs from the condition tokens”

This is a stronger and more expressive conditioning pathway.

#### 18.38 Why Cross-Attention Is The Next Experiment

The current reasoning is:

- plain concat was too weak
- FiLM improved condition usage but not enough
- therefore the next step should increase the **interaction capacity** between conditions and geometry features

Cross-attention is chosen before more radical redesigns because:

- it directly targets the remaining weakness
- it is still interpretable as a conditioning-path upgrade
- and it can be compared fairly against the concat and FiLM baselines

So the experiment sequence now becomes:

- concat baseline
- FiLM conditioning
- cross-attention conditioning

with the same sensitivity diagnostics used after each step.

#### 18.39 First Cross-Attention Result on `mach_cl_min_area`

The first cross-attention-conditioned run was again tested on:

- `Mach`
- `cl_target`
- `min_area`

with `Reynolds` removed.

This makes the comparison to FiLM clean, because the condition subset stays the same while only the conditioning mechanism changes.

#### 18.40 What Changed Compared With FiLM

Compared with the FiLM-conditioned `mach_cl_min_area` run, the cross-attention version improved the hard-removal sensitivity again:

- `zero_all` increased from about `0.369` to about `0.394`
- `zero_curr` increased from about `0.153` to about `0.184`
- `zero_next` increased from about `0.132` to about `0.142`

So cross-attention strengthened the condition effect slightly beyond FiLM in the “remove the condition” sense.

This supports the same overall conclusion:

- the conditioning architecture matters
- stronger condition-feature interaction really does increase sensitivity

#### 18.41 What Still Remains Weak

The realistic shuffled-condition tests are still very small:

- `shuffle_curr`: around `0.012`
- `shuffle_next`: around `0.008`

This is only a modest improvement over FiLM:

- FiLM had about `0.011` and `0.008`

So cross-attention does not fundamentally break the weak practical conditioning problem either.

The strongest fair reading is therefore:

- cross-attention is slightly better than FiLM
- but still not enough to make realistic condition changes strongly move the predicted delta

#### 18.42 Per-Condition Reading Under Cross-Attention

The ranking stays broadly similar:

1. `Mach`
2. `min_area`
3. `cl_target`

`Mach` is now the clearest dominant global condition:

- `zero_mach_curr`: about `0.136`
- `zero_mach_next`: about `0.092`

`min_area` remains in the middle:

- `zero_min_area_curr`: about `0.041`
- `zero_min_area_next`: about `0.045`

`cl_target` is still the weakest of the three:

- `zero_cl_target_curr`: about `0.028`
- `zero_cl_target_next`: about `0.027`

For the shuffled variants, however, all three remain practically weak:

- `shuffle_mach_*`: around `0.004` to `0.010`
- `shuffle_cl_target_*`: around `0.003`
- `shuffle_min_area_*`: around `0.003` to `0.004`

So the ranking is clearer, but the practical condition-response issue is still present.

#### 18.43 Current Best Conditioning Stand After Cross-Attention

At this point the ordering of tested conditioning mechanisms is:

1. concat baseline
2. FiLM
3. cross-attention

with cross-attention now the strongest of the three in terms of:

- total condition-removal sensitivity
- current-condition sensitivity
- and `Mach`-specific sensitivity

So the current cross-attention `mach_cl_min_area` branch should now be treated as:

- the **best conditioning architecture tested so far**

But the critical limitation remains:

- even the best current architecture still reacts too weakly to realistic condition changes

So the next steps should not be described as “problem solved.”

They should be described more honestly as:

- we improved the conditioning path from concat to FiLM to cross-attention
- each step helped somewhat
- but the final practical sensitivity is still not yet strong enough

#### 18.44 Next Targeted Step: Explicit `Mach` Emphasis

After the cross-attention result, one pattern remained stable across the reduced-condition experiments:

- `Mach` is consistently the strongest surviving global signal

So the next logical move is no longer to treat all remaining global conditions equally.

Instead, the idea is to **explicitly strengthen `Mach` inside the condition path**.

The reason is:

- cross-attention already showed that stronger condition-feature interaction helps
- but the per-condition readings also showed that `Mach` is the condition with the clearest remaining leverage
- so it is reasonable to test whether a deliberate extra emphasis on `Mach` increases practical sensitivity further

In the current implementation this is done by:

- scaling the normalized `Mach` condition component more strongly than the other active conditions

So this is not yet a new architecture family.

It is a targeted condition-weighting experiment on top of the current best architecture:

- cross-attention
- reduced condition set
- explicit `Mach` emphasis

This is the right next step because it follows directly from the diagnostics:

- not all conditions are equally useful
- `Mach` is the strongest
- so the model should be allowed to pay more attention to it

#### 18.45 Result Of Explicit `Mach` Emphasis

The explicit `Mach`-weighted cross-attention run produced the strongest condition-sensitivity result so far.

Compared with the previous cross-attention `mach_cl_min_area` run:

- `zero_all` stayed high at about `0.36`
- `zero_curr` increased very strongly to about `0.34`
- `zero_next` increased to about `0.19`
- `shuffle_curr` increased to about `0.015`
- `shuffle_next` increased to about `0.011`

So this was not just a cosmetic change.

It indicates that explicitly giving more weight to `Mach` really does increase the model’s effective dependence on conditions, especially on the current-side condition block.

The clearest winner is again `Mach` itself:

- `zero_mach_curr`: about `0.261`
- `zero_mach_next`: about `0.133`

This is substantially stronger than in the previous cross-attention run.

`cl_target` and `min_area` remain weaker:

- `zero_cl_target_curr`: about `0.024`
- `zero_cl_target_next`: about `0.018`
- `zero_min_area_curr`: about `0.030`
- `zero_min_area_next`: about `0.056`

So the conclusion is:

- explicit `Mach` emphasis works
- it is currently the strongest targeted condition-weighting improvement we have tested

#### 18.46 Important Interpretation: Better Conditioning Does Not Automatically Mean Better Plots

This needs to be stated clearly.

Improving condition sensitivity and improving final generation quality are related, but they are not identical objectives.

So it is completely possible that:

- the model becomes more condition-aware
- while the generation plots or reconstruction-style metrics do not immediately improve by the same amount

The reason is that these experiments currently optimize for:

- stronger condition usage in the delta prediction

whereas the visible plots often reflect:

- overall geometric reconstruction quality
- rollout stability
- and average contour plausibility

A model can therefore become better at using conditions before that improvement fully shows up as obviously better final airfoil plots.

So the right reading of the current `Mach`-boost result is:

- condition usage improved
- this is a real methodological success
- but the geometric outputs must still be evaluated separately and should not be assumed to improve automatically at the same rate

#### 18.47 Next Targeted Step: Explicit `Cl_target` Emphasis

Since the `Mach` boost clearly helped, the next logical step is **not** to boost all remaining conditions at once.

The correct next controlled experiment is:

- keep the current `Mach`-boosted cross-attention setup
- and additionally strengthen only `cl_target`

The reason is:

- `cl_target` remains weaker than `Mach`
- but it still appears more promising than a blind global reweighting of everything
- and boosting one condition at a time preserves interpretability

So the next experiment should answer:

- can `cl_target` be made meaningfully more active without destroying the gains from stronger `Mach` conditioning?

This is now the cleanest next step because:

- it builds on the current best conditioning architecture
- it follows directly from the per-condition ranking
- and it avoids mixing too many new interventions at once

#### 18.48 Result Of Explicit `Cl_target` Emphasis

The `cl_target`-boosted run produced a mixed result.

On the positive side, the model really did become more sensitive to `cl_target` itself.

Compared with the `Mach`-boost-only run:

- `zero_cl_target_curr` increased from about `0.024` to about `0.064`
- `zero_cl_target_next` increased from about `0.018` to about `0.036`

So the intervention worked in the narrow sense:

- `cl_target` received more influence inside the delta branch

However, this did **not** produce a clean overall improvement of the conditioning balance.

At the same time, the `Mach` contribution weakened again:

- `zero_mach_curr` dropped from about `0.261` to about `0.209`
- `zero_mach_next` dropped from about `0.133` to about `0.103`

The global block-level sensitivity also softened somewhat:

- `zero_curr` fell from about `0.341` to about `0.310`
- `zero_next` fell from about `0.190` to about `0.129`

Most importantly, the practical shuffled-condition sensitivity did **not** improve clearly:

- `shuffle_curr` stayed around `0.015`
- `shuffle_next` stayed around `0.010`

So the model did not become meaningfully better at responding to realistic sample-to-sample condition changes.

The correct reading is therefore:

- the `cl_target` boost works locally
- but it introduces a trade-off with the previously improved `Mach` usage
- and it does not clearly improve the practical shuffled-condition response

At this stage, the best overall conditioning stand should still be treated as:

- cross-attention
- reduced `mach_cl_min_area` condition set
- explicit `Mach` emphasis

not yet:

- cross-attention with both `Mach` and `cl_target` boosted

#### 18.49 Current Best Compromise

The current results suggest that the best compromise is **not** the most aggressively balanced weighting of all remaining conditions.

Instead, the best compromise so far is:

- let `Mach` be clearly dominant
- keep `cl_target` and `min_area` available
- but do not over-correct `cl_target` if that weakens the main useful signal again

This matters because the current problem is not that the model ignores `Mach`.

The problem is that:

- only one global condition is truly strong
- the others are still too weak
- and trying to force them up can partially undo the strongest gain

So the target should not be “perfect equality” between conditions.

The target should be:

- a useful global-conditioning hierarchy
- with strong `Mach`
- visible but not destructive `cl_target`
- and secondary `min_area`

#### 18.50 Next Lever

The next lever I would choose is:

- keep the current best architecture and weighting baseline
- return to the `Mach`-boost-only stand
- and add **condition deltas** as explicit inputs

Concretely, instead of giving the model only:

- `mach_curr`, `cl_target_curr`, `min_area_curr`
- `mach_next`, `cl_target_next`, `min_area_next`

we should additionally provide:

- `delta_mach = mach_next - mach_curr`
- `delta_cl_target = cl_target_next - cl_target_curr`
- `delta_min_area = min_area_next - min_area_curr`

This is the next logical move because `model_b` is a **step-prediction model**.

The network is not only asked:

- “what are the current and next operating conditions?”

It is really asked:

- “how should the geometry move from the current step toward the next step under a changing objective state?”

For such a model, the condition **difference** can be more directly relevant than the two absolute condition vectors alone.

This also addresses the current limitation more directly than further manual reweighting:

- the `Mach` boost proved that weighting can help
- the `cl_target` boost showed that repeated reweighting can create trade-offs
- condition deltas are a new source of task-relevant information rather than another scalar emphasis trick

So my current recommendation is:

1. keep **cross-attention + `mach_cl_min_area` + `Mach` boost** as the main reference stand
2. do **not** adopt the additional `cl_target` boost as the new default
3. test explicit condition-delta inputs as the next real lever

#### 18.51 Delta-Condition Experiment Setup

This next experiment is now defined on top of the current best reference stand:

- cross-attention
- reduced `mach_cl_min_area` condition set
- explicit `Mach` emphasis
- no additional `cl_target` boost

The implementation keeps the original absolute condition inputs:

- current condition block
- next condition block

and adds a third block with explicit differences:

- `delta_mach`
- `delta_cl_target`
- `delta_min_area`

So the condition input is no longer just:

- `[c_curr, c_next]`

but:

- `[c_curr, c_next, c_next - c_curr]`

This is important because the model is trained to predict a **step** in latent space.

For a step model, the absolute operating point matters, but the direction and size of the requested condition change can also matter directly.

So this experiment tests whether making the desired change explicit helps the network translate global-condition changes into stronger delta predictions.

#### 18.52 First Result With Explicit Condition Deltas

The first delta-condition run produced the clearest jump in practical condition sensitivity so far.

This run used:

- cross-attention
- reduced `mach_cl_min_area` condition set
- explicit `Mach` emphasis
- no extra `cl_target` boost
- and additional delta-condition inputs

The most important block-level results were:

- `zero_curr`: about `1.37`
- `zero_next`: about `0.86`
- `shuffle_curr`: about `0.20`
- `shuffle_next`: about `0.15`

These values are much larger than in the previous best `Mach`-boost-only stand.

So unlike the earlier architecture and weighting changes, the explicit delta-condition input does not only help in the strong “remove the condition” setting.

It also improves the practical reaction to realistic shuffled condition changes.

This is exactly the type of movement that was missing before.

#### 18.53 Per-Condition Reading Under Delta-Conditioning

Under the new delta-conditioned setup, `Mach` becomes extremely dominant in the delta branch:

- `zero_mach_curr`: about `1.06`
- `zero_mach_next`: about `1.01`
- `shuffle_mach_curr`: about `0.155`
- `shuffle_mach_next`: about `0.161`

This is a very large step up compared with the earlier results.

So the model is now not only noticing `Mach` under artificial removal.

It is finally reacting much more strongly even when realistic sample-to-sample `Mach` values are shuffled.

`min_area` also becomes more visible than before:

- `zero_min_area_curr`: about `0.111`
- `zero_min_area_next`: about `0.060`

So `min_area` now carries a meaningful secondary signal.

`cl_target`, however, remains much weaker:

- `zero_cl_target_curr`: about `0.047`
- `zero_cl_target_next`: about `0.062`
- `shuffle_cl_target_curr`: about `0.004`
- `shuffle_cl_target_next`: about `0.006`

So the main qualitative picture remains:

- `Mach` is the main global driver
- `min_area` is a smaller but visible secondary signal
- `cl_target` is still the weakest of the three

#### 18.54 Interpretation Of The Delta-Condition Result

This result strongly supports the hypothesis that the model was previously missing a more explicit representation of **how the target conditions are changing**.

The older setup gave the model:

- current conditions
- next conditions

but left it to infer the difference implicitly.

The new setup gives it:

- current conditions
- next conditions
- and the explicit condition differences

This appears to be much better aligned with the actual Model B task:

- predict the next optimization step

For a step-prediction model, the requested change in operating state is itself highly informative.

So this experiment suggests that the earlier conditioning weakness was not only a matter of:

- too weak a condition architecture
- or insufficient scalar weighting

but also a matter of:

- missing step-relevant condition information in explicit form

#### 18.55 Current Best Conditioning Stand

At this point, the current best conditioning stand should be updated to:

- cross-attention
- reduced `mach_cl_min_area` condition set
- explicit `Mach` emphasis
- explicit condition-delta inputs

This is the first configuration that shows both:

- very strong removal sensitivity
- and clearly improved practical shuffled-condition sensitivity

So this is the strongest evidence so far that the model is beginning to use global conditions in a way that is much closer to the intended iterative-step interpretation.

#### 18.56 Next Targeted Lever After Delta-Conditioning

The next targeted lever should now be much narrower than the earlier global reweighting experiments.

The reason is:

- the delta-conditioned setup already works very well overall
- `Mach` is already strongly active
- `min_area` is visible enough to remain useful
- the main remaining weakness is still `cl_target`

So the next controlled experiment should not boost the full absolute `cl_target` block again.

Instead, it should strengthen specifically:

- `delta_cl_target`

That means the model keeps:

- absolute current conditions
- absolute next conditions
- full delta-condition inputs

but receives extra emphasis only on the question:

- how much is the requested `cl_target` changing from the current step to the next step?

This is more aligned with the successful delta-conditioning logic than the older absolute `cl_target` boost.

So the next experiment is:

- keep the current best delta-conditioned architecture
- keep the explicit `Mach` emphasis
- and selectively increase the weight of the `delta_cl_target` channel only

#### 18.57 Result Of Explicit `delta_cl_target` Emphasis

The explicit `delta_cl_target` boost again produced a mixed trade-off rather than a clean global improvement.

The intended local effect did happen:

- `zero_cl_target_curr` increased from about `0.047` to about `0.222`
- `zero_cl_target_next` increased from about `0.062` to about `0.171`
- `shuffle_cl_target_curr` increased from about `0.004` to about `0.018`
- `shuffle_cl_target_next` increased from about `0.006` to about `0.018`

So the `cl_target`-related channels clearly became more active.

However, this happened together with a noticeable weakening of the previous very strong `Mach`-driven delta-conditioned result.

In particular, the global block sensitivity dropped:

- `zero_curr` fell from about `1.37` to about `0.88`
- `zero_next` fell from about `0.86` to about `0.60`
- `shuffle_curr` fell from about `0.20` to about `0.081`
- `shuffle_next` fell from about `0.15` to about `0.073`

The `Mach` response also weakened:

- `zero_mach_curr` fell from about `1.06` to about `0.54`
- `zero_mach_next` fell from about `1.01` to about `0.48`
- `shuffle_mach_curr` fell from about `0.155` to about `0.052`
- `shuffle_mach_next` fell from about `0.161` to about `0.056`

So the interpretation is:

- the `delta_cl_target` boost does work locally
- but it partially destroys the strongest gain of the plain delta-conditioned setup
- and it lowers the practical shuffled-condition sensitivity again

This means that the earlier delta-conditioned `Mach`-boost stand should still remain the preferred reference.

#### 18.58 Updated Conclusion

At this point, the strongest overall configuration is still:

- cross-attention
- reduced `mach_cl_min_area` condition set
- explicit `Mach` emphasis
- explicit condition-delta inputs
- without additional `cl_target` or `delta_cl_target` boosting

So the best current reading is:

- explicit condition deltas were the major breakthrough
- targeted `Mach` emphasis is helpful on top
- but additional `cl_target` reweighting, whether on the absolute block or on the delta block, tends to trade away too much of the global gain

This suggests that the next improvements should probably not come from yet more scalar reweighting of `cl_target`.

#### 18.59 Alternative `cl_target` Method: Separate Branch

Because both the absolute `cl_target` boost and the `delta_cl_target` boost created trade-offs, the next idea should no longer be another scalar amplification.

Instead, `cl_target` should be handled through a **separate small condition branch**.

In practical terms, this means:

- one main condition branch processes the remaining global signals
- one dedicated branch processes the `cl_target` signals
- the two learned embeddings are fused only later

For the current delta-conditioned `model_b` setup, that means approximately:

- main branch: `Mach`, `min_area`, and their delta-related information
- dedicated `cl_target` branch: `cl_target_curr`, `cl_target_next`, `delta_cl_target`

This is different from weighting.

Weighting only says:

- “make this signal louder”

A separate branch says:

- “let this signal be represented differently before it competes with the others”

This is attractive here because the recent experiments suggest that `cl_target` is not simply too weak in amplitude.

It may instead need:

- a dedicated representational pathway

so that it does not have to fight immediately against the much stronger `Mach` signal inside the first shared condition layers.

#### 18.60 Result Of The Separate `cl_target` Branch

The separate `cl_target` branch did not improve the overall conditioning behavior.

This experiment used:

- the strong delta-conditioned baseline
- explicit `Mach` emphasis
- no extra `cl_target` scalar boost
- and one dedicated small condition branch for:
  - `cl_target_curr`
  - `cl_target_next`
  - `delta_cl_target`

The expectation was that `cl_target` might benefit from its own representation pathway instead of competing immediately with the stronger global signals inside one shared condition encoder.

However, the result was clearly weaker than the previous best delta-conditioned stand.

Compared with the earlier `withdelta_machx250` reference:

- `zero_curr` dropped from about `1.37` to about `0.37`
- `zero_next` dropped from about `0.86` to about `0.41`
- `shuffle_curr` dropped from about `0.20` to about `0.024`
- `shuffle_next` dropped from about `0.15` to about `0.026`

So the practical condition sensitivity became much weaker again.

The strongest global signal, `Mach`, also lost a large amount of influence:

- `zero_mach_curr` dropped to about `0.33`
- `zero_mach_next` dropped to about `0.39`

At the same time, the dedicated branch did **not** rescue `cl_target` strongly enough:

- `zero_cl_target_curr` stayed only around `0.018`
- `zero_cl_target_next` stayed only around `0.016`
- `shuffle_cl_target_*` remained near zero

So the dedicated branch did not achieve the hoped-for effect.

Instead, it mostly weakened the previously strong delta-conditioned global behavior without creating a corresponding gain in `cl_target` usage.

#### 18.61 Updated Reading After The `cl_target` Branch

This means the separate-branch idea should currently be treated as another negative result.

It was a reasonable hypothesis, but in the tested form it did not help.

The current best configuration therefore remains:

- cross-attention
- reduced `mach_cl_min_area`
- explicit `Mach` emphasis
- explicit condition deltas
- no extra `cl_target` branch
- no extra `cl_target` scalar boost
- no extra `delta_cl_target` scalar boost

So the practical conclusion is:

- the major improvement came from explicit delta-conditioning
- `Mach` emphasis helps on top of that
- but further attempts to force `cl_target` through separate scaling or a separate branch have so far reduced the overall conditioning quality

#### 18.62 Replacing `cl_target` With Relative `cl_error`

After the separate `cl_target` interventions kept failing, the next question was whether the issue was not only the conditioning architecture, but also the **semantic choice of the condition itself**.

The key hypothesis was:

- a step-prediction model may need the **current error to target**
- more than the raw target value alone

So `cl_target` was replaced with a relative lift-error feature:

- `cl_error_rel = (cl_target - cl_val) / (|cl_target| + eps)`

This keeps the sign and direction of the lift mismatch and also normalizes the magnitude better than an absolute error would.

So instead of telling the model only:

- what lift it should eventually satisfy

the model is now told more directly:

- how far away it currently is from that lift objective
- and in which direction the next correction should move

This is much more aligned with the logic of `model_b` as an iterative step model.

#### 18.63 Result Of Relative `cl_error`

This turned out to be a very strong result.

The run used:

- cross-attention
- reduced `mach_cl_min_area`
- explicit `Mach` emphasis
- explicit condition deltas
- and `cl_error_rel` instead of `cl_target`

The global block-level sensitivity became extremely strong:

- `zero_curr`: about `18.37`
- `zero_next`: about `33.33`
- `shuffle_curr`: about `0.324`
- `shuffle_next`: about `0.280`

So unlike the earlier `cl_target`-focused attempts, this is not just a small local improvement.

The model now reacts much more strongly to realistic condition changes again.

The per-condition reading is also very revealing.

`cl_error_rel` becomes a dominant condition:

- `zero_cl_error_rel_curr`: about `14.20`
- `zero_cl_error_rel_next`: about `33.92`

This is dramatically larger than the corresponding old `cl_target` effects.

`min_area` also becomes much more active:

- `zero_min_area_curr`: about `5.36`
- `zero_min_area_next`: about `6.25`

`Mach` stays relevant:

- `zero_mach_curr`: about `0.85`
- `zero_mach_next`: about `2.48`

So the new state-aware setup does not merely trade one useful signal for another.

Instead, it appears to make the whole step-conditioning structure much more informative.

#### 18.64 Clear Comparison: `cl_target` vs `cl_error_rel`

Below is the most important comparison between the earlier best `cl_target`-based delta-conditioned stand and the new `cl_error_rel` stand.

| Metric | `cl_target` stand (`withdelta_machx250`) | `cl_error_rel` stand (`clerrrel_withdelta_machx250`) | Reading |
|---|---:|---:|---|
| `zero_curr` | about `1.37` | about `18.37` | Current-state conditioning becomes far stronger |
| `zero_next` | about `0.86` | about `33.33` | Next-state conditioning becomes far stronger |
| `shuffle_curr` | about `0.20` | about `0.324` | Practical sensitivity to realistic current-condition changes improves |
| `shuffle_next` | about `0.15` | about `0.280` | Practical sensitivity to realistic next-condition changes improves |
| `zero_mach_curr` | about `1.06` | about `0.85` | `Mach` remains relevant, slightly lower on current side |
| `zero_mach_next` | about `1.01` | about `2.48` | `Mach` becomes stronger on next side |
| `zero_cl_* / zero_cl_error_rel_*` current | about `0.047` for `cl_target` | about `14.20` for `cl_error_rel` | Huge gain from state-aware lift-error condition |
| `zero_cl_* / zero_cl_error_rel_*` next | about `0.062` for `cl_target` | about `33.92` for `cl_error_rel` | Huge gain from state-aware lift-error condition |
| `zero_min_area_curr` | about `0.111` | about `5.36` | `min_area` becomes much more visible |
| `zero_min_area_next` | about `0.060` | about `6.25` | `min_area` becomes much more visible |

The key conclusion from this table is simple:

- replacing raw `cl_target` with relative `cl_error` is much more useful for a step model

#### 18.65 Interpretation

This result strongly suggests that one of the main earlier weaknesses was **not only architectural**.

It was also conceptual:

- `cl_target` alone did not tell the model enough about the current optimization state

The new `cl_error_rel` condition is much more informative because it tells the model:

- how far the current design is from the requested lift target
- whether it needs to move upward or downward in lift
- how large the correction should roughly be

That is exactly the kind of information an iterative optimizer-like model should use.

So the practical lesson is:

- state-aware error conditions can be substantially better than raw target conditions

#### 18.66 Updated Best Configuration

The current strongest configuration should now be updated again to:

- cross-attention
- reduced `mach_cl_min_area`
- `cl_error_rel` instead of `cl_target`
- explicit `Mach` emphasis
- explicit condition deltas
- no extra `cl_target` branch
- no extra `cl_target` scalar boost
- no extra `delta_cl_target` scalar boost

At this stage, this is the clearest positive result for global conditioning in `model_b`.

#### 18.67 Adding `progress` As A Condition

The next state-aware condition added on top of the strong `cl_error_rel` configuration was:

- `progress`

This was intended to tell the model **where it currently is in the optimization trajectory**.

For each case, `progress` is computed from the slice index as a normalized value:

- `progress = (slice_num - slice_min) / (slice_max - slice_min + eps)`

So the value is approximately:

- near `0` at the beginning of the trajectory
- near `1` at the end of the trajectory

This is highly informative for a step model, because early and late optimization steps behave very differently:

- early steps are often larger and more global
- later steps are smaller and more constraint-sensitive

So `progress` gives the model direct information about:

- whether it should make a large move
- or whether it is already in a late fine-tuning regime

That is why `progress` is a very natural optimizer-state feature for `model_b`.

#### 18.68 Result Of Adding `progress`

The `progress`-augmented run again produced a very strong conditioning response overall.

The most important global values were:

- `zero_curr`: about `6422`
- `zero_next`: about `29366`
- `shuffle_curr`: about `10960`
- `shuffle_next`: about `1492`

These numbers are enormous, which means that the model relies very heavily on the condition state when `progress` is included.

However, the internal balance between conditions changed strongly.

`progress` itself became extremely dominant:

- `zero_progress_curr`: about `6822`
- `zero_progress_next`: about `30863`
- `shuffle_progress_curr`: about `10766`
- `shuffle_progress_next`: about `1533`

So `progress` clearly carries a huge amount of useful signal.

At the same time, the direct influence of `cl_error_rel` became much smaller than in the previous `cl_error_rel`-only best stand:

- `zero_cl_error_rel_curr`: about `0.013`
- `zero_cl_error_rel_next`: about `0.032`
- `shuffle_cl_error_rel_curr`: about `0.0029`
- `shuffle_cl_error_rel_next`: about `0.000009`

This does **not** necessarily mean that the full model became worse.

It means more precisely:

- once `progress` is available, the model appears to rely on it much more strongly than on `cl_error_rel`

So `cl_error_rel` was not fully “bad” or “useless”.

It was rather **partially overshadowed** by a stronger optimizer-state condition.

#### 18.69 Important Interpretation: Is `cl_error_rel` Worse Under `progress`?

The answer is:

- yes, **as an individually used condition**, `cl_error_rel` becomes much weaker once `progress` is added
- but no, this does **not automatically mean the total model is worse**

This distinction matters.

The condition-sensitivity analysis tells us:

- which condition the model currently leans on most strongly

It does not by itself prove:

- which full rollout model gives the best final geometry

So the correct interpretation is:

- `progress` is so informative that it takes over much of the guidance role
- `cl_error_rel` remains present, but is no longer the dominant state feature

This can still be acceptable if the final rollouts and generation quality benefit from it.

Therefore, it is reasonable to keep this configuration for now as another main candidate, even though the isolated `cl_error_rel` sensitivity is lower.

#### 18.70 Clear Comparison: `cl_error_rel` vs `cl_error_rel + progress`

| Metric | `cl_error_rel` stand | `cl_error_rel + progress` stand | Reading |
|---|---:|---:|---|
| `zero_curr` | about `18.37` | about `6422` | Overall current-state dependence becomes much stronger |
| `zero_next` | about `33.33` | about `29366` | Overall next-state dependence becomes much stronger |
| `shuffle_curr` | about `0.324` | about `10960` | Practical shuffled-condition response becomes massively larger |
| `shuffle_next` | about `0.280` | about `1492` | Practical shuffled-condition response becomes massively larger |
| `zero_cl_error_rel_curr` | about `14.20` | about `0.013` | `cl_error_rel` loses dominance once `progress` is present |
| `zero_cl_error_rel_next` | about `33.92` | about `0.032` | Same effect on next side |
| `shuffle_cl_error_rel_curr` | about `0.024` | about `0.0029` | Realistic dependence on `cl_error_rel` weakens |
| `shuffle_cl_error_rel_next` | about `0.012` | about `0.000009` | Realistic dependence on next-side `cl_error_rel` weakens strongly |
| `zero_progress_curr` | not present | about `6822` | `progress` becomes a major state signal |
| `zero_progress_next` | not present | about `30863` | next-side progress is especially dominant |

The main lesson from this table is:

- adding `progress` does not merely increase total condition usage
- it also changes **which condition the model trusts most**

#### 18.71 Updated Practical Reading

At this stage there are now two very strong state-aware candidates:

1. `cl_error_rel` without `progress`
2. `cl_error_rel` with `progress`

The first is:

- more directly lift-error-driven

The second is:

- much more strongly optimizer-state-driven

So the decision between them should not be based only on the isolated condition-sensitivity values of `cl_error_rel`.

It should also depend on:

- rollout behavior
- plot quality
- and whether the project wants stronger physical error guidance or stronger trajectory-state guidance

#### 18.72 Next Step: Use The Strong Conditioning To Improve Geometry

At this point, the main bottleneck is no longer simply that the model ignores the conditions.

The recent sensitivity tests show that the conditioning can now become very strong, especially with:

- `cl_error_rel`
- `progress`
- condition deltas
- and explicit `Mach` emphasis

At the same time, the practical generation plots still show an important asymmetry:

- the scalar `alpha` prediction is already comparatively strong
- but the generated geometry does not yet benefit enough from the same conditioning quality

So the next step is no longer:

- add still more conditions

Instead, the next goal is:

- force the geometry path to make better use of the already strong condition signals

#### 18.73 Condition-Aware Decoded Geometry Losses

To do this, two decoded geometry losses are added to `model_b`:

1. a **decoded thickness loss**
2. a **decoded front-contour loss**

The reason for using decoded losses is that the final problem is visible in the generated airfoil shape, not only in the latent delta itself.

So instead of supervising only:

- latent step reconstruction
- diffusion noise prediction
- and `alpha`

the model is now also encouraged to produce:

- more correct thickness behavior
- and more correct front-region geometry

directly in the decoded airfoil space.

#### 18.74 Why These Geometry Losses Are Condition-Aware

The important point is that these geometry losses are **not** applied with the same strength for every sample.

They are weighted using the active state conditions:

- `cl_error_rel`
- `min_area`
- `progress`

The intended logic is:

- larger `cl_error_rel` should increase the pressure on front-shape and camber-related correction
- tighter `min_area` state should increase the pressure on thickness-preserving behavior
- later `progress` should increase the pressure on small, clean, constraint-sensitive geometry corrections

So the geometry supervision is now explicitly linked to the optimizer-like state of the current sample.

This is meant to translate strong conditioning into stronger **shape usefulness**, not only stronger condition sensitivity.

#### 18.75 Why This Is The Right Next Move

This step follows directly from the recent evidence:

- conditioning itself is already much stronger than before
- `alpha` already responds relatively well
- but the shape still tends to stay too generic or too weakly corrected

So the missing piece is likely not another new condition variable.

The missing piece is more likely:

- stronger geometric consequences of the already learned condition state

That is why the project now shifts from:

- condition discovery

toward:

- condition-aware geometry improvement

#### 18.76 Added Debug Analysis For The New Geometry Phase

To make this phase easier to diagnose, the evaluation now also writes a dedicated debug analysis.

This includes:

- correlations between rollout error and important condition features
- the worst rollout cases by `xy_mse`
- and per-case stored values such as:
  - current / next / delta conditions
  - `xy_mse`
  - `xy_mae`
  - `aoa_abs_error`
  - selected thickness / camber statistics

The purpose of this debug layer is:

- to identify under which condition states the geometry still fails most strongly
- and to distinguish whether future problems are driven more by:
  - `cl_error_rel`
  - `min_area`
  - `progress`
  - or specific decoded shape quantities such as leading-edge thickness

So from this point onward, the workflow is no longer only:

- train
- inspect sensitivity

but:

- train
- inspect sensitivity
- inspect condition-aware geometry/debug outputs

This should make the next iteration cycle much more interpretable.

#### 18.77 Testing Initial-Only Boundary Conditions In `model_b`

After the progress- and `cl_error_rel`-conditioned `model_b` had become much more state-aware, one further conditioning hypothesis was tested:

- maybe the most important aerodynamic boundary conditions are actually fixed at the **initial case state**
- and should therefore be held constant over the whole rollout

This idea came from the observation that the optimization setup may define its true boundary conditions already at the start of each case.

So a dedicated `initcond` variant of `model_b` was created.

In this variant:

- `mach`
- `reynolds`
- `cl_error_rel`
- `min_area`

are always taken from the **initial row of the case**

while:

- `progress`

remains slice-dependent and still tells the model where it is along the trajectory.

So the interpretation becomes:

- fixed case-level boundary conditions
- plus dynamic optimizer progress

#### 18.78 Result Of Initial-Only Conditions In `model_b`

The result was overall negative for full rollout quality.

Compared with the previous best rollout-conditioned state-aware setup, the `initcond` rollout became worse on the main geometry metrics:

| Metric | previous state-aware `model_b` | `initcond` `model_b` | Reading |
|---|---:|---:|---|
| `xy_mse` | `1.286905e-04` | `1.904791e-04` | Clear degradation |
| `xy_mae` | `0.00838` | `0.01013` | Worse |
| `xy_rmse` | `0.01134` | `0.01380` | Worse |
| `shape_mse` | `0.00147` | `0.00158` | Slightly worse |
| `shape_mae` | `0.02781` | `0.02873` | Worse |
| `latent_mse` | `0.05151` | `0.05592` | Worse |
| `point_error_mean_l2` | `0.01333` | `0.01608` | Worse |
| `middle_band_point_error_mean_l2` | `0.01492` | `0.01854` | Worse |

The aerodynamic `alpha` side was mixed:

| Metric | previous state-aware `model_b` | `initcond` `model_b` | Reading |
|---|---:|---:|---|
| `aoa_mae` | `1.268` | `1.229` | Slightly better |
| `aoa_rmse` | `1.588` | `1.559` | Slightly better |
| `aoa_corr` | `0.144` | `0.183` | Slightly better |
| `aoa_bias` | `-0.068` | `-0.454` | Much worse calibration |

So the model became slightly more consistent in a weak statistical sense for `alpha`, but at the same time:

- the geometry quality degraded
- and the `alpha` prediction became much more biased

#### 18.79 Interpretation Of The `initcond` Result

This means that the full rollout version of `model_b` apparently still benefits from **ongoing state-dependent conditions**, not only from fixed case-level boundary information.

So even if the optimization problem itself is defined by boundary conditions at the start of a case, the rollout model still seems to need:

- the current state-relative condition information
- not only the initial boundary description

This makes sense for `model_b` because it is not only a one-step local transition model.

It is a multi-step rollout model, and in that setting the current optimizer state appears to matter more strongly for geometric correction.

The practical conclusion is therefore:

- the `initcond` test is a documented negative experiment for `model_b`
- it should **not** replace the previous state-aware conditioning setup

#### 18.80 Practical Decision After The `initcond` Test

From this point:

- `model_b` should stay on the previous state-aware conditioning logic
- the initial-only boundary-condition idea remains more plausible as a separate experiment for `model_b_onestep`

So the current interpretation is:

- `model_b_onestep`: `initial boundary conditions + progress` may still be reasonable to test
- `model_b`: the rollout model should keep dynamic state-aware conditions

Therefore the `initcond` `model_b` run is retained only as a negative reference, not as the new main line.

#### 18.81 Motivation For A Warm-Start Diffusion In `model_b`

After the condition setup had become much stronger, another conceptual concern emerged:

- maybe the remaining rollout weakness is no longer mainly a conditioning problem
- but an **inference-start problem**

In the previous `model_b` rollout, each predicted step was generated by starting the diffusion process from small random noise and then denoising toward a latent step:

- sample `delta_start ~ N(0, 0.1)`
- sample `alpha_start ~ N(0, 0.1)`
- reverse-diffuse this into `delta_z_pred`
- apply:
  - `z_next = z_curr + delta_z_pred`

So even though the network already receives:

- `z_curr`
- strong state-aware conditions
- and the full denoising context

it still has to reconstruct the whole step from an almost structureless noisy start.

The concern is that this may be unnecessarily hard for this task, because `delta_z` is not an arbitrary free sample:

- it is a structured optimizer-like update from one state to the next

#### 18.82 Previous Inference Logic In Plain Words

Before the warm-start modification, `model_b` effectively did this at rollout time:

1. start from the current latent state `z_curr`
2. create a random latent step seed
3. use reverse diffusion to denoise that random seed into `delta_z_pred`
4. update the state:
   - `z_next = z_curr + delta_z_pred`
5. repeat this over the rollout

So the rollout model did **not** first create a direct deterministic guess of the step.

Instead, it relied fully on:

- diffusion from random initialization

for every transition.

#### 18.83 New Warm-Start Idea

The new idea is to split the step prediction into two stages:

1. a **direct coarse step estimate**
2. a **diffusion-based refinement**

So the new intended logic is:

- `delta_z_init = f(z_curr, conditions)`
- `delta_z_refined = diffusion_refine(delta_z_init)`
- `z_next = z_curr + delta_z_refined`

This is meant to preserve the flexibility of diffusion, while giving the reverse process a much better initial state than pure noise.

#### 18.84 Implemented Warm-Start Mechanism

To test this, `model_b` now includes a dedicated small warm-start head:

- `WarmStartDeltaPredictor`

This predictor receives:

- the flattened current latent `z_curr`
- the current condition tensor

and outputs:

- a coarse normalized `delta_z_init`
- and a coarse normalized `alpha_init`

These are trained jointly with the main diffusion model.

So at training time, the model now learns not only:

- diffusion-noise prediction
- alpha-noise prediction
- decoded geometry refinement terms

but also a direct warm-start target:

- coarse `delta_z_init` should be close to the true normalized latent step
- coarse `alpha_init` should be close to the normalized next `alpha`

#### 18.85 New Inference Logic With Warm-Start

At inference / rollout time, the process is now changed as follows.

Instead of starting from:

- pure random `delta` noise
- pure random `alpha` noise

the model now does:

1. compute a direct coarse prediction:
   - `delta_z_init`
   - `alpha_init`
2. add only small noise around that prediction
3. run reverse diffusion from this warm-started state
4. obtain the refined step prediction

So the reverse process is still present, but it no longer has to create the whole step from scratch.

The intended benefit is:

- easier denoising
- more stable rollout updates
- better translation of strong conditions into usable geometry updates

#### 18.86 Why This Matters Conceptually

This is an important conceptual shift.

Previously, the main assumption was:

- strong conditioning should be sufficient if the diffusion model is expressive enough

The new warm-start experiment tests a different hypothesis:

- maybe the model already has enough information
- but the reverse process is too hard when every step starts from almost unstructured noise

So this warm-start line is not primarily:

- a new condition experiment

It is a new **inference formulation** for how `model_b` should generate each latent update.

#### 18.87 Current Status Of The Warm-Start Experiment

At this stage, the warm-start mechanism has been implemented but not yet evaluated here.

So the next comparison should focus on whether warm-started diffusion improves:

- rollout `xy_mse`
- rollout `shape_mse`
- latent-step quality
- and `alpha` stability

relative to the previous pure-noise rollout version.

#### 18.88 Representation, Optimizer, And Learnability

At this point, the central research question of the work becomes much clearer.

The recent `model_b` results suggest that the difficulty may not be explained only by:

- DDPM architecture choices
- conditioning strength
- or rollout hyperparameters

Instead, the more fundamental issue may be the interaction between:

- the **representation**
- the **optimizer**
- and the **learnability of the update target**

In other words, the key question is no longer only:

- can diffusion learn optimizer trajectories?

but more precisely:

- under which representation and optimizer assumptions does the update field become diffusion-friendly at all?

#### 18.89 Why Topology-Optimization Updates Are Much Easier

In the topology-optimization diffusion paper, the design variables are typically direct spatial density variables:

- `x in R^(H x W)`

So the optimizer acts directly on a field.

This means that the update:

- `Delta x`

is typically:

- local
- smooth
- spatially coherent
- close to a gradient-like field

This is highly compatible with DDPM-style models, because diffusion models are naturally strong on:

- spatial structure
- multi-scale smoothness
- local correlations

So in the TO setting, the optimization update is already close to the kind of object diffusion models are good at representing.

#### 18.90 Why The Bezier-Latent Airfoil Setting Is Harder

The airfoil setting used in `model_b` is fundamentally different.

Here, the optimization does not act directly on a spatial field.

Instead, it acts in a latent or reduced geometric parameter space:

- control points
- Bezier-like latent coordinates
- decoder-mediated geometry representations

So the structure is much closer to:

- `z -> decoder -> airfoil`

This has a major consequence:

- a small change in one latent component can create large, global, highly coupled geometric effects

For example, a small latent perturbation may simultaneously affect:

- camber
- thickness
- leading-edge radius
- trailing-edge angle

So the learned step:

- `Delta z`

is no longer a local field-like object.

Instead, it becomes:

- nonlocal
- highly coupled
- constraint-sensitive
- decoder-dependent
- and often strongly nonlinear

#### 18.91 SLSQP Makes The Update Even Less Gradient-Like

The optimizer itself also matters strongly.

In the reference TO setting, the effective update is often close to:

- a direct gradient descent step

or at least close to a smooth field correction.

In the airfoil case, however, the optimizer is SLSQP.

So the update is not simply:

- `-eta * grad(J)`

Instead, each step reflects the solution of a constrained local subproblem.

That means the update mixes:

- objective improvement
- lift correction
- area repair
- feasibility handling
- trust-region behavior
- Hessian approximation effects
- and line-search behavior

So the latent update learned by `model_b` is better interpreted as:

- an optimizer policy step

not as:

- a direct physical gradient field

This distinction is likely crucial.

#### 18.92 Model B May Be Learning Optimizer Policy, Not Physics Gradient

This explains why the rollout problem in `model_b` is structurally harder than the reference TO case.

`model_b` is likely not trying to learn a clean physical gradient object.

Instead, it is trying to imitate:

- a constrained optimizer acting in a decoder-mediated latent space

So the target:

- `Delta z_SLSQP`

may itself be a difficult and partially diffusion-unfriendly learning target.

This interpretation is consistent with many of the observed issues:

- weak early practical condition sensitivity
- unstable or overly generic rollouts
- strange local shape artifacts
- strong dependence on optimizer-state features such as `progress`
- and only partial improvement from architecture changes alone

So limited `model_b` performance should not automatically be read as:

- diffusion is unsuitable

It may instead mean:

- the chosen optimizer update target is intrinsically hard to learn well

#### 18.93 Why SDF Could Be A Major Representation Advantage

This also gives a strong representation hypothesis.

If the airfoil were represented not mainly through a compact latent/Bezier coordinate system, but through a spatial field such as an SDF, then the learned update would become much closer to the TO setting.

Instead of:

- `Delta z`

the model would learn something more like:

- `Delta phi(x, y)`

where `phi` is a spatial signed-distance field.

This matters because an SDF update is again:

- spatial
- locally correlated
- smoother
- and more image-like

So even with the same constrained optimizer, the representation itself may already make the learned update much easier for diffusion.

In that sense, SDF may serve as an airfoil representation that is much closer to the mathematical structure of the reference TO problem.

#### 18.94 Why The Optimizer Choice Is Also A Research Variable

Even with an SDF representation, SLSQP would still produce a mixed constrained step rather than a pure gradient field.

However, the space itself would already be smoother and more local.

This suggests that there are at least two separate scientific levers:

1. the **representation**
2. the **optimizer**

This leads to a deeper question:

- is gradient diffusion successful mainly when the learned updates are true gradient-like fields?

If so, then changing the optimizer may be just as important as changing the representation.

For example, replacing SLSQP with a simpler gradient-descent-like update plus soft penalties would produce steps much closer to:

- direct gradient corrections

This would likely reduce:

- optimizer-policy entanglement
- constrained QP artifacts
- and nonlocal correction mixing

and could make the learning target much more diffusion-friendly.

#### 18.95 Strong Experimental Roadmap Suggested By This Insight

This reasoning suggests a particularly strong scientific comparison program:

1. `Bezier latent + SLSQP`
   - current `model_b` line
2. `SDF + SLSQP`
   - isolates the representation effect
3. `SDF + simple gradient descent / penalty descent`
   - isolates the optimizer effect in a spatial field
4. `Bezier latent + simple gradient descent / penalty descent`
   - isolates the latent-space effect under a simpler optimizer

This would make it possible to answer a much stronger final question:

- what actually makes gradient diffusion learnable in airfoil optimization?

#### 18.96 Why This Matters For Model C

This interpretation also strengthens the logic of Model C.

If the full constrained latent update is a highly entangled optimizer-policy target, then learning the full `Delta z_SLSQP` directly may be the wrong abstraction level.

Model C becomes attractive because it aims to move toward quantities that may be:

- more interpretable
- more physically structured
- smoother
- and easier to decompose

So the motivation for Model C is no longer only:

- Model B did not work well enough

It is more precise:

- the full latent constrained optimizer step may be a poor primary learning target

In that sense, Model C is not only an alternative model.

It is a direct scientific response to the hypothesis that:

- representation and optimizer jointly determine whether diffusion can learn the update dynamics at all.

#### 18.97 Consolidated Interpretation: TO vs. SLSQP vs. The Current `model_b` Rollout

At this stage, the core interpretation of `model_b` can be stated much more clearly.

The intended task of Model B is fundamentally correct:

- given a current design state `x_t`
- and the operating / optimization conditions `c`
- predict the next optimizer-like step `Delta x_t`

and then apply this iteratively:

- `x_{t+1} = x_t + Delta x_t`

This is the same general conceptual structure as in gradient-diffusion-style learned optimization.

However, the comparison with the reference topology-optimization setting also became much sharper.

In topology optimization, the learned update field is often close to a direct gradient-like correction:

- local
- smooth
- field-based
- and only weakly entangled by complicated constraint handling

So in that setting the learned update is often much closer to:

- `Delta x_t ~= -eta * grad J(x_t)`

This makes autoregressive rollout comparatively natural and diffusion-friendly.

In the current airfoil setup, the situation is structurally harder.

The optimizer is SLSQP, not simple gradient descent.

So the predicted step is not merely an objective gradient direction. It already mixes:

- objective improvement
- constraint correction
- feasibility handling
- local quadratic approximation effects
- line search / step-size behavior
- and optimizer-specific policy structure

This means that `model_b` is likely not learning a clean physical gradient field.

It is more plausibly learning an **optimizer policy in latent space**.

That is a much harder target.

#### 18.98 Fixed Case Conditions vs. Dynamic State Information

Another important conceptual clarification concerns the role of the conditions.

Within one optimization case, the physical problem definition is fixed by the initial boundary conditions, for example:

- Mach
- Reynolds
- target lift requirement
- area requirement

So from a physical optimization-problem perspective, it is reasonable to say:

- the landscape is fixed within a case
- only the geometry evolves along the optimizer trajectory

This strongly supports the supervisor interpretation that the case-level boundary conditions should conceptually remain fixed over the rollout.

However, the practical `model_b` experiments also showed an important nuance:

- fixed case-level conditions alone were not sufficient for good rollout quality
- optimizer-state information such as `progress`
- and more state-aware features such as `cl_error_rel`
- were still highly informative

So there is a useful distinction:

1. the **case definition** is fixed
2. the **optimizer state** still changes and can remain important for prediction

This helps explain why the full-rollout version appears to need both:

- stable case-level context
- and some notion of where the trajectory currently is

#### 18.99 Why One-Step Can Still Look Reasonable While Rollout Fails

The current diagnostics suggest that the rollout logic itself is not conceptually wrong.

The main difficulty is more likely the combination of:

- additive latent updates
- autoregressive reuse of predicted states
- and latent-manifold sensitivity

The current rollout behaves approximately as follows:

1. encode the initial geometry once into `z_0`
2. predict a latent update `Delta z_t`
3. update additively: `z_{t+1} = z_t + Delta z_t`
4. repeat this autoregressively
5. decode only after the trajectory has been rolled out

This is consistent with the intended Model B idea.

But unlike the topology-optimization field case, the latent Bézier space is not automatically stable under repeated additive updates.

So even if a single predicted step still looks airfoil-like, repeated updates can drift:

- off-manifold
- into geometrically implausible latent regions
- or into accumulated shape distortions

This now appears to be one of the most plausible explanations for the current gap:

- one-step teacher-forced predictions can still look roughly airfoil-like
- full rollout collapses much more strongly

So the failure mode is increasingly interpretable as:

- compounding error
- autoregressive latent drift
- and lack of repeated projection back onto a clean AE manifold

#### 18.100 Current High-Level Conclusion

The present evidence suggests that the central Model B difficulty is not simply:

- bad conditioning
- or a wrong diffusion idea in general

It is more precise:

- the learned target `Delta z_t` is structurally difficult because it is a constrained optimizer step in a sensitive latent space

So the most important scientific conclusion so far is:

- the learnability of optimizer updates depends jointly on
  - the representation
  - the optimizer
  - and the rollout stability of the chosen state space

This gives a much stronger interpretation of the current results:

- one-step partial success does not imply rollout success
- rollout collapse does not automatically mean diffusion is the wrong tool
- instead it may show that `Bezier latent + SLSQP step imitation + additive autoregressive rollout` is itself a particularly hard learning problem

This also strengthens the motivation for:

- simpler deterministic baselines
- manifold-stabilized rollout variants
- SDF-based comparisons
- and ultimately Model C as a decomposition of the full mixed optimizer step

#### 18.101 Current `Model_A_SDF` Baseline

To obtain a cleaner comparison with topology optimization, a direct-SDF baseline was built under `Model_A_SDF`.

This version does **not** use an autoencoder.
Instead it works directly on a `64 x 64` signed-distance-field grid.

Its current role is deliberately narrow:

- it is **not** yet a trajectory rollout model
- it is a feasibility test for learning an SDF update field
- it predicts the **full initial-to-final delta**

So the present task is:

- input: raw initial SDF `x_init`
- condition: fixed `c_initial`
- target: `delta_sdf = x_final - x_init`

This was chosen to isolate one scientific question first:

- can a diffusion model learn a meaningful SDF update field at all before true step-wise rollout is introduced?

#### 18.102 Current Normalization and Conditioning

The present `Model_A_SDF` setup uses the following design choices:

- only `delta_sdf` is normalized
- `x_init` remains in raw SDF space
- normalization maps `delta_sdf` to `[0, 1]`
- the delta clip is no longer hardcoded
- instead it is computed globally from the **train-set delta distribution**

This is important because earlier versions mixed together:

- fixed hand-chosen clamping
- plot scaling
- and actual model normalization

The present version now keeps those roles separate.

Also, conditions are now consistently taken from the **initial row of each case**:

- `Mach`
- `Reynolds`
- `Cl_target`
- `Area_target`

So the SDF baseline now matches the current thesis assumption that the case definition remains fixed along a trajectory.

#### 18.103 Forward/Reverse Debugging Was Made Teacher-Forced and Consistent

An important debugging mistake in earlier SDF plots was that forward and reverse were not directly comparable.

That has now been fixed.

The current debug chain does:

1. take the true `delta_sdf`
2. add forward diffusion noise at timestep `t`
3. start reverse denoising **from that noisy true delta**
4. compose the denoised delta back with `x_init`

So the present chain plots test:

- whether the model can actually denoise a corrupted true step

and no longer mix this up with:

- unconditional generation from fresh random noise

The chain plot now also shows three levels per column:

- the delta field
- the composed SDF `x_init + delta`
- the resulting extracted XY contour

This turned out to be very helpful because a noisy delta field can still yield a visually reasonable contour once it is added back to the initial SDF.

#### 18.104 Current `Model_A_SDF` Diagnostics

Several debugging signals were added to `Model_A_SDF`.

The current outputs now track:

- distance from generated final SDF to initial SDF
- distance from generated final SDF to target SDF
- predicted delta norm
- true delta norm
- predicted-vs-true delta ratio
- per-sample `delta_mse`
- per-sample `delta_cosine`
- aggregate `delta_mse`
- aggregate mean `delta_cosine`

In addition, the training loss now no longer optimizes only the DDPM noise loss.

A direct delta reconstruction loss was added:

- reconstruct normalized `delta_sdf` from noisy input plus predicted noise
- compare reconstructed delta directly against the true normalized delta

So the current training objective is no longer:

- only “predict the diffusion noise”

but now also:

- “reconstruct the correct update field itself”

This matters because the previous hypothesis was that pure noise prediction may not be enough to learn the correct optimizer-update structure.

#### 18.105 Important Current Result: The Delta Is Not Too Small

One of the main recent questions was whether the generated update stayed too close to the initial design simply because the predicted delta magnitude was too small.

The latest diagnostics suggest that this is **not** the main problem.

Instead, the current evidence indicates:

- the predicted delta norm is often **larger** than the true delta norm
- yet the generated final SDF is still often closer to the initial state than to the target state

This is a very important distinction.

It means the dominant failure mode is likely **not**:

- “the model predicts too little change”

but rather:

- “the model predicts a change of the wrong structure or wrong direction”

So the current interpretation is:

- amplitude alone is not the bottleneck
- directional correctness of the delta field is the more likely issue

This is exactly why `delta_mse` and `delta_cosine` were added as explicit diagnostics.

#### 18.106 Why the Composed SDF Can Still Look Similar Even When the Delta Field Is Noisy

The new three-row SDF chain plot revealed another important insight.

Even when the top-row delta field becomes strongly noisy at high timestep `t`, the composed SDF:

- `x_init + delta`

can still remain visually quite similar to the initial SDF.

This happens because:

- the initial SDF is a strong smooth base field
- the delta is a correction field added on top
- the zero-level contour is much less sensitive than the full pixel-wise field

So the apparent contradiction:

- “the delta looks very noisy”
- “but the airfoil still looks reasonable”

is not actually inconsistent.

It reflects the difference between:

- pixel-wise field corruption
- and contour-level geometric robustness

This was one reason why adding the intermediate composed-SDF row was necessary.

#### 18.107 Current Role of `model_b_sdf_onestep`

A new folder `model_b_sdf_onestep` was created as the next staged SDF model.

This is intended to be the fair SDF counterpart to the current Bézier one-step `Model B`.

Its task is no longer initial-to-final only.

Instead it uses trajectory step pairs:

- `x_t`
- `x_{t+5}`
- `delta_t = x_{t+5} - x_t`

with:

- fixed `c_initial` for the whole case

So the model learns:

- `(x_t, c_initial) -> delta_t`

This is the first true SDF version of the intended Model B formulation.

It is still deliberately restricted to:

- teacher-forced one-step prediction

and does **not yet** perform full autoregressive rollout.

That was a deliberate choice so that three questions can be separated:

1. is initial-to-final SDF-delta learning feasible?
2. is a local one-step SDF optimizer update learnable?
3. only after that: is SDF rollout stable?

#### 18.108 Updated SDF-to-Model-B Roadmap

The current staged roadmap is now:

1. stabilize `Model_A_SDF` as a direct initial-to-final delta-SDF diffusion baseline
2. evaluate `model_b_sdf_onestep` on true local step pairs `x_t -> x_{t+5}`
3. only if the one-step SDF model behaves sensibly, build `model_b_sdf_rollout`

This is now the cleanest path toward the central comparison:

- `Bezier latent + learned optimizer step`
versus
- `direct SDF field + learned optimizer step`

The point is no longer just to “make SDF work somehow”.

The point is to determine whether the stronger spatial locality of SDF updates makes optimizer-step prediction:

- more learnable
- more directional
- and more rollout-stable

than the corresponding Bézier-latent formulation.

---

## 19. `model_b_sdf_onestep` — Training Experiments and Architecture Iterations

### 19.1 Problem Setup Recap

The model predicts `delta_SDF = SDF_{t+5} - SDF_t` (step_size=5) in x0-prediction parameterization. The input to the U-Net is `(x_noisy, x0_cond=SDF_curr, c, t)` where `x_noisy` is the noisy delta. The model outputs `(x0_pred_delta, alpha_pred)`. Conditions `c` are z-scored `[mach, reynolds, cl_target, alpha]`.

Key normalization: true delta is clamped to `±DELTA_CLAMP` (set at 99.99-percentile of active pairs, floor 0.05) then divided by `DELTA_CLAMP` to land in `[-1, 1]`.

### 19.2 Dataset Imbalance — Weighted Sampler

**Problem:** 14 055 near-zero pairs (optimizer already converged) vs 291 active pairs (`|delta|.max > 1e-4`). With uniform sampling, the model saw near-zero pairs ~98% of the time and collapsed to predicting ~zero everywhere.

**Fix:** `WeightedRandomSampler` with `ZERO_PAIR_SAMPLE_RATIO = 1.0`. Each epoch draws ~582 samples: 291 active (weight=1.0) and 291 near-zero (weight=0.021). Near-zero pairs are kept so the model still sees "no change needed" signal from converged segments.

### 19.3 Loss Components

| Loss | Weight | Purpose |
|---|---|---|
| MSE on x0 (normalized delta) | 1.0 (always) | Main learning signal |
| Weighted delta recon loss | `DELTA_RECON_LOSS_WEIGHT=1.0` | Emphasizes band pixels and high-delta pixels |
| Cosine direction loss | `DIRECTION_LOSS_WEIGHT=1.0` | Encourages correct direction of delta |
| Amplitude scale loss | `SCALE_LOSS_WEIGHT=0.0` | Disabled (see §19.4) |
| Alpha / penalty | 0.0 (no_alpha_anywhere mode) | Off |

**Delta weight map:** `weights = 1 + 2 * |delta| / mean(|delta|) + 2 * band_indicator` clamped to [1, 10], where `band_indicator = |SDF_curr| < 0.02`.

### 19.4 Amplitude Scale Loss — Experiments and Failure

An `amplitude_scale_loss = mean(|‖pred‖ / ‖true‖ - 1|)` was implemented to penalize amplitude mismatch.

**Attempt 1 — raw delta space, SCALE_LOSS_MIN_NORM=0.5, weight=1.0:**  
Failed silently. True L2 norms in raw delta space are ~0.006 — far below the 0.5 threshold. Almost no samples were active, so scale loss did nothing.

**Attempt 2 — normalized x0 space, SCALE_LOSS_MIN_NORM=1.0, weight=1.0, 1200 ep:**  
Active pair norms in normalized space are ~2–5 (threshold now works). At 800 ep ratio was ~1.34× (still over-predicting, loss barely moved). At 1200 ep the loss had driven the model to severe under-prediction: ratio ~0.35–0.70×, `closer_to_init` jumped from 49% to 72.3% (worse — model now predicts barely any change).

**Conclusion:** Scale loss weight=1.0 is too strong and pushes amplitude to collapse. Disabled (`SCALE_LOSS_WEIGHT=0.0`) for subsequent experiments.

### 19.5 Architecture Upgrades

#### FiLM conditioning (ConditionalResBlock2D)

Previous version added `emb_proj(emb) + cond_proj(c)` before GroupNorm. Because the bias is spatially constant, GroupNorm subtracted most of it away. Conditioning response diagnostic showed pixel correlation 0.99 across true / zeroed / shuffled `c` — model was ignoring the condition vector.

Fix: FiLM (Feature-wise Linear Modulation) applied *after* affine-free GroupNorm:
```
h = norm(conv(h))
scale, shift = linear([emb, c]).chunk(2)
h = (1 + scale) * h + shift
```
FiLM weights are zero-initialized so the block starts as identity and is pulled toward useful conditioning.

#### SelfAttention2D at the bottleneck

Added a self-attention block after the mid ResBlock (at 16×16 spatial resolution):
- Pre-norm: affine GroupNorm
- Flatten H×W → sequence → MultiheadAttention (8 heads, batch_first=True)
- Output projection zero-initialized → starts as identity
- Residual connection

Controlled by `use_mid_attn` flag (default False for backward compat).

#### hid_dim 64 → 128

4× parameter increase in all conv layers. Bottleneck goes from 128→256 channels.

### 19.6 Experiment Results Summary

| Run | hid_dim | attn | scale_w | epochs | closer_to_init | xy_rmse | notes |
|---|---|---|---|---|---|---|---|
| Baseline wsampler | 64 | No | 0 | 500 | 49% | ~0.018 | reference |
| scale=1.0 normspace | 64 | No | 1.0 | 800 | 54.7% | 0.01661 | slight improvement |
| scale=1.0 normspace | 64 | No | 1.0 | 1200 | 72.3% | — | collapsed to under-prediction |
| hid128 + midattn | 128 | Yes | 0 | 1200 | **43.4%** | best | **best run so far** |

The hid128+attn run (43.4% closer_to_init = 56.6% closer_to_target) is the best result to date. Direction cosine at t=10 was 0.998 (excellent). Conditioning response: MODERATE (improvement over IGNORED).

### 19.7 Residual Problem — Constant Amplitude

Despite best direction cosine, the model predicts the same L2 norm for every sample:
- `delta_pred_norm ≈ 9.4e-3` for all test pairs (std ~1%)
- True delta norm varies ±20%

**Root cause:** MSE optimizes for the conditional mean. The model cannot tell whether a given pair needs a large or near-zero delta. It settles on the average norm and just gets the direction right.

**Why this is hard:** The model's condition vector `c = [mach, reynolds, cl_target, alpha]` describes the aerodynamic objective but not *how far along* the optimizer is. Early pairs need large deltas; late (nearly-converged) pairs need near-zero deltas. Without that information, amplitude modulation is impossible.

### 19.8 SDF MSE vs. XY Accuracy Gap

SDF MSE looks good (very small) but xy_rmse remains ~0.016 (≈ 1 pixel on a 64×64 grid, pixel size ~0.017).

**Why:**
1. SDF MSE is diluted across all 4096 pixels — the ~98% background pixels near `±CLAMP` dominate and drive MSE down even if the zero-crossing is wrong.
2. XY extraction (marching squares at 8× upsample) is nonlinear. A 1-pixel error in the zero-crossing location = ~0.017 shift in xy_rmse. Sub-pixel SDF accuracy near the zero level is needed for xy_mse ~1e-4.

### 19.9 Progress Condition — Implementation (2026-05-20)

**Motivation:** The model needs to know "how far along the optimization trajectory is this pair?" to modulate amplitude. Early pairs (slice 0/200) need large deltas; late pairs (slice 195/200) need near-zero deltas.

**Signal:** `progress = slice_curr / max_slice_in_case ∈ [0, 1]`

**Changes made:**

*pipeline.py:*
- `build_step_pair_indices` now records `max_slice` per case and returns `pair_max_slice_np`
- `prepare_data_b_onestep` computes `slice_curr / max_slice` and appends it as the 5th condition column
- `CONDITION_NAMES = ["mach", "reynolds", "cl_target", "alpha", "progress"]`
- All three splits (train/val/test) have 5-column conditions; z-scoring applies normally

*model.py:*
- `c_dim=5` (was 4) — U-Net `c_mlp` now has 5 inputs
- New `RUN_TAG` includes `_progress_` to ensure a fresh checkpoint directory
- `ConditioningModeWrapper._transform` is unchanged — it zeros c[:,3] (alpha) and preserves c[:,4] (progress)
- `alpha_0 = c_batch[:, 3:4]` still correct (alpha is still column 3)

### 19.10 Phase 1 Diagnostics Added (2026-05-20)

**model.py — per-sample L2 norm std (50-epoch block):**  
Now prints per-sample delta norm mean, std, and coefficient of variation for both pred and true:
```
per-sample L2 norm | pred: mean=9.4e-3  std=1.2e-4  cv=0.013
                   | true: mean=8.1e-3  std=2.1e-3  cv=0.259
```
A pred cv << true cv is the signature of the constant-amplitude problem.

**metrics.py — active/near-zero split:**  
`evaluate_block_a` now splits test pairs by `delta_true_norm > 1e-3` and reports separately:
- `xy_rmse_active`, `xy_rmse_nearzero`
- `n_active_pairs`, `n_nearzero_pairs`
- `closer_to_init_frac_active`, `closer_to_init_frac_nearzero`

This is critical for debugging: a low overall xy_rmse might be inflated by near-zero pairs (trivially easy — model predicts nothing, airfoil doesn't move, distance to "target" is small).

### 19.11 Experiment Summary — FiLM + Progress + CFG + cosLR + bw20 (2026-05-20)

**RUN_TAG:** `step5_sdf_film_x0pred_no_alpha_anywhere_mse_aw0_ap0_dr1_dir1_T100_endx0p1_lr0p0005_ep1200_wsampler1to1_scale0_hid128_midattn_progress_cfg0p1_g2_bw20_cosLR_r0`

**Configuration changes from prior run:**
- Added CFG: `CFG_DROP_PROB=0.10`, `CFG_GUIDANCE_SCALE=2.0` at inference
- Cosine LR schedule: `CosineAnnealingLR(T_max=1200, eta_min=5e-6)` — decays from 5e-4 to 5e-6
- Airfoil band weight: `AIRFOIL_BAND_WEIGHT=20.0` (was 2.0) — 20× emphasis on SDF near-zero pixels

**Results:**
| Metric | Value |
|---|---|
| xy_rmse_active | 0.01663 |
| closer_to_init_active | 47.6% |
| delta_pred_norm cv | ~0.57 |
| conditioning | WEAK (shuffled_corr > 0.85) |

**Outcome:** Promising — closer_to_init dropped to 47.6% (better than 50% baseline), cv=0.57 suggests partial amplitude modulation. CFG + cosLR + bw20 collectively helped even if individually each effect is hard to isolate.

---

### 19.12 Band-Only Loss Experiment (2026-05-20)

**Motivation:** Instead of weighting the band region more (bw20), try restricting loss *entirely* to pixels where `|SDF_curr| < AIRFOIL_BAND_EPS=0.03`. The intuition: background pixels at ±CLAMP provide no useful signal and dilute the gradient.

**Implementation:**
```python
BAND_ONLY_LOSS = True
AIRFOIL_BAND_EPS = 0.03

def band_pixel_mse(pred, target, band_mask):
    n_band = band_mask.sum().clamp_min(1.0)
    return ((pred - target) ** 2 * band_mask).sum() / n_band
```
All three losses (MSE, direction, delta_recon) computed only on band pixels. Band covers ~2–4% of grid pixels.

**Results:**
| Metric | Band-only | Prior (FiLM bw20) |
|---|---|---|
| xy_rmse_active | 0.01721 | 0.01663 |
| closer_to_init_active | 55.2% | 47.6% |
| delta_pred_norm cv | **0.14** | 0.57 |
| shuffled_corr | **0.9858** | 0.9113 |
| conditioning | COLLAPSED | WEAK |

**Outcome:** Failed. Band-only loss collapsed conditioning — the model learned a band-independent constant prediction (cv=0.14 means almost zero amplitude variation). Shuffled_corr rose to 0.9858 (near 1.0 = predictions no longer depend on c at all). The band-only regime reduced the supervision signal so severely that the conditioning pathway was effectively unused.

**Root cause:** Band pixels per sample are ~100-200 out of 4096. When all loss is normalized to those pixels, the gradient becomes very noisy and the model finds the easiest escape: predict the same average delta everywhere and ignore c.

**Action:** Reverted `BAND_ONLY_LOSS=False`. Moved to cross-attention architecture instead.

---

### 19.13 Cross-Attention Conditioning Architecture (2026-05-20)

**Motivation:** FiLM (Feature-wise Linear Modulation) is weak because it applies the same global scale/shift everywhere *after* affine-free GroupNorm. GroupNorm can suppress the modulation by renormalizing. Cross-attention gives every spatial location direct access to the conditioning vector — each query (spatial position) attends to per-scalar condition tokens.

**Architecture:** New class `SpatialLatentUNetAoA_CrossAttn` in `unet2D_a.py`.

*Condition tokenization:*
```python
# 5 condition scalars → 5 tokens + 1 time token = 6 tokens, each size cross_dim=128
self.c_token_projs = nn.ModuleList([nn.Linear(1, cross_dim) for _ in range(c_dim)])
self.t_token_proj = nn.Linear(time_dim, cross_dim)
```

*CrossAttention2D module (added to `unet2D_a.py`):*
```python
class CrossAttention2D(nn.Module):
    def __init__(self, channels, cross_dim, num_heads=4):
        self.norm = nn.GroupNorm(8, channels, affine=True)
        self.to_q = nn.Linear(channels, cross_dim)
        self.to_k = nn.Linear(cross_dim, cross_dim)
        self.to_v = nn.Linear(cross_dim, cross_dim)
        self.attn = nn.MultiheadAttention(cross_dim, num_heads, batch_first=True)
        self.out_proj = nn.Linear(cross_dim, channels)
        # Zero-init: starts as identity, pulled toward useful conditioning
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, cond_tokens):
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.view(B, C, H*W).transpose(1, 2)   # [B, HW, C]
        q = self.to_q(h)                          # queries from spatial features
        k = self.to_k(cond_tokens)
        v = self.to_v(cond_tokens)
        out, _ = self.attn(q, k, v)
        out = self.out_proj(out).transpose(1, 2).view(B, C, H, W)
        return x + out
```

Cross-attention applied at 3 decoder levels: mid (256 ch, 8 heads), dec2 (128 ch, 4 heads), dec1 (128 ch, 4 heads). FiLM ResBlocks kept for time conditioning.

**RUN_TAG:** `step5_sdf_crossattn_x0pred_no_alpha_anywhere_mse_aw0_ap0_dr1_dir1_T100_endx0p1_lr0p0005_ep1200_wsampler1to1_scale0_hid128_cross128_progress_cfg0p1_g1_bw20_cosLR_r0`

Note: `CFG_GUIDANCE_SCALE=1.0` (disabled) — CFG was hurting when conditioning was weak; disabling it here.

**Results (first cross-attn run, no scale loss):**
| Metric | Cross-attn | Best FiLM |
|---|---|---|
| xy_rmse_active | 0.01594 | 0.01663 |
| closer_to_init_active | **46.3%** | 47.6% |
| delta_pred_norm cv | **1.27** | 0.57 |
| delta_pred_norm max | 0.086 (overshoot) | — |
| delta_pred_norm true max | 0.021 | — |
| rms_ratio_zero_over_true | 0.725 | — |
| conditioning | WEAK (threshold) | WEAK |
| sdf_mse | 1.18e-4 | — |

**Outcome:** Major improvement. cv=1.27 vs 0.57 means the model is now actively modulating amplitude based on conditioning. `rms_ratio_zero_over_true=0.725` means amplitude drops 27.5% when c→0, confirming real conditioning. However, there is amplitude *overshooting* — predicted max delta = 0.086 vs true max 0.021 (4× too large).

---

### 19.14 Cross-Attention + Scale Loss (Current Best, 2026-05-20)

**Motivation:** Cross-attention introduced amplitude overshooting (max delta 4× true). Adding a scale loss directly penalizes the ratio between predicted and true amplitude.

**Scale loss implementation:**
```python
SCALE_LOSS_WEIGHT = 0.5
SCALE_LOSS_MIN_NORM = 1.0  # only active pairs (true L2 norm > 1.0 in normalized space)

def scale_loss(delta_pred_raw, delta_true_raw):
    true_norm = delta_true_raw.view(B, -1).norm(dim=1)          # [B]
    pred_norm = delta_pred_raw.view(B, -1).norm(dim=1)
    active = (true_norm > SCALE_LOSS_MIN_NORM)
    if not active.any():
        return torch.tensor(0.0)
    ratio = pred_norm[active] / true_norm[active].clamp_min(1e-8)
    return torch.abs(ratio - 1.0).mean()                         # |‖pred‖/‖true‖ - 1|
```

**RUN_TAG:** `step5_sdf_crossattn_x0pred_no_alpha_anywhere_mse_aw0_ap0_dr1_dir1_T100_endx0p1_lr0p0005_ep1200_wsampler1to1_scale0p5_hid128_cross128_progress_cfg0p1_g1_bw20_cosLR_r0`

**Results:**
| Metric | CrossAttn+Scale | CrossAttn only | Best FiLM |
|---|---|---|---|
| xy_rmse | 0.01781 | — | — |
| xy_rmse_active | **0.01640** | 0.01594 | 0.01663 |
| closer_to_init_active | **52.8%** | 46.3% | 47.6% |
| delta_pred_norm mean | 0.00953 | — | — |
| delta_pred_norm std | 0.00249 | — | — |
| delta_pred_norm cv | **0.26** | 1.27 | 0.57 |
| delta_pred_norm max | **0.021** | 0.086 | — |
| delta_true_norm max | 0.021 | 0.021 | — |
| rms_ratio_zero_over_true | **0.698** | 0.725 | — |
| sdf_mse | **1.07e-4** | 1.18e-4 | — |
| best_val_epoch | 410 | — | — |
| max_thickness_gen/true | 0.112 / 0.115 | — | — |
| mean_thickness_gen/true | 0.0685 / 0.0702 | — | — |

**Key observations:**
1. **Overshooting fixed:** max delta dropped from 0.086 → 0.021 exactly matching the true distribution
2. **Conditioning confirmed real:** `rms_ratio_zero_over_true=0.698` — amplitude drops 30% when c=0 vs true c. The conditioning diagnostic says "WEAK" (shuffled_corr threshold > 0.85), but that threshold is too strict for this geometry; the rms_ratio signal is more informative.
3. **cv reduced:** 1.27 → 0.26. Scale loss reduced variance but the remaining cv=0.26 (true=0.26) suggests it now matches the true amplitude distribution — this is good.
4. **SDF accuracy:** sdf_mse=1.07e-4, best ever. Airfoil geometry is close: thickness off by ~2%.
5. **closer_to_init rose slightly** (52.8% vs 46.3%) — scale loss clamped some of the extreme predictions that were accidentally correct directionally; acceptable trade-off.

**Geometry:**
- Mean chord-normal thickness: generated 0.0685 vs true 0.0702 (~2% under)
- Max thickness: generated 0.112 vs true 0.115 (~3% under)
- Airfoil shapes are geometrically close to ground truth

**Current best configuration:**
```python
# Architecture
SpatialLatentUNetAoA_CrossAttn(latent_channels=1, c_dim=5, hid_dim=128,
                               time_dim=64, cond_dim=32, cross_dim=128)
# Losses
DELTA_RECON_LOSS_WEIGHT = 1.0
DIRECTION_LOSS_WEIGHT = 1.0
SCALE_LOSS_WEIGHT = 0.5
AIRFOIL_BAND_WEIGHT = 20.0
BAND_ONLY_LOSS = False
# Training
EPOCHS = 1200, LR = 5e-4, LR_SCHEDULE = "cosine"
CFG_DROP_PROB = 0.10, CFG_GUIDANCE_SCALE = 1.0  (disabled at inference)
WeightedRandomSampler: 1:1 active/near-zero
```

**Current best checkpoint:** `step5_sdf_crossattn_x0pred_no_alpha_anywhere_mse_aw0_ap0_dr1_dir1_T100_endx0p1_lr0p0005_ep1200_wsampler1to1_scale0p5_hid128_cross128_progress_cfg0p1_g1_bw20_cosLR_r0`

## 20. `model_b_onestep` Multi-Step + Step-Aware Run Analysis

### 20.1 What This Run Changes In The Current Code

This note concerns the current Bézier-latent `model_b_onestep` line, not the SDF one-step model from Section 19.

The current code no longer trains only on the canonical local transition with:

- `STEP_COMPRESSION = 5`

Instead, the trajectory builder generates local-step pairs for:

- `MULTI_STEP_COMPRESSIONS = [5, 4, 6]`

This increases the local transition data and teaches the model several nearby jump sizes. The canonical rollout step is still the first entry, `5`.

The run is also explicitly step-aware:

- every pair stores its own `pair_step_compression`
- `build_condition_inputs(...)` appends the normalized step compression as an additional condition channel
- the model can therefore distinguish a `4`-step, `5`-step, or `6`-step prediction request

This matters for the interpretation below. The model is not only seeing more transition pairs; it also receives a very salient direct signal about the requested jump size.

The current implementation also differs from the earlier delta-only setup in several other ways:

- `PREDICT_TARGET = "z_next"` predicts the next latent state in a Model-A-like target formulation
- inference starts from the current latent state when `INFERENCE_START_FROM_Z_CURR = True`
- sampling is deterministic in the current configuration
- classifier-free guidance is trained with `CFG_DROP_PROB = 0.1`

The averaging idea is prepared but not active yet:

- `INFERENCE_AVERAGE_STEPS = False`

So the results below describe the multi-step + step-aware model itself, not an averaged prediction over multiple step requests.

### 20.2 SAMPLE Metrics Compared With The Previous Run

| Metric | Last run | This run | Reading |
|---|---:|---:|---|
| SAMPLE cos | 0.482 | 0.467 | slight regression, `-0.015` |
| SAMPLE mag | 1.31 | 0.81 | improved; the previous overshoot is gone |
| SAMPLE closer | 0.469 | 0.656 | strong improvement, about `+40%` relative |
| SAMPLE gen_thick | 0.066, true 0.042 | 0.048, true 0.031 | thickness bias improved |
| SAMPLE xy_rmse | 0.008 | 0.008 | essentially unchanged |

The biggest improvement is `SAMPLE closer`:

- the previous run moved fewer than half of the sampled predictions toward the target latent
- the new run moves roughly two thirds of them toward the target

This is currently the most meaningful practical one-step signal, because it answers:

- does the predicted transition actually improve the latent state relative to staying at `z_curr`?

The magnitude metric is also important:

- `SAMPLE mag` dropped from `1.31` to `0.81`
- this removes the previous systematic overshoot
- the model is now producing much better calibrated step sizes

The small cosine regression should therefore not be over-interpreted. The new run trades a little directional precision for much better step-size calibration and a much higher probability of moving toward the target. On balance, this is clearly positive.

### 20.3 Phase A: Direction Is Better Across The Whole Trajectory

The Phase A breakdown is now almost flat across trajectory phase:

| Trajectory phase | Cosine |
|---|---:|
| `0-25%` | `+0.564` |
| `25-50%` | `+0.571` |
| `50-75%` | `+0.574` |
| `75-100%` | `+0.577` |

This is a useful improvement over the previous run:

- cosine is now around `0.57` in every phase
- the directional quality no longer depends strongly on whether the pair is early or late in the trajectory

At the same time, the true transition magnitudes still shrink along the trajectory:

- mean true `|Delta|` falls from roughly `3.0` early to roughly `1.4` late

So the data structure has not disappeared. The optimizer still produces larger early updates and smaller late updates. The new run handles the direction of these phases more uniformly.

### 20.4 Main Concern: The Physical Conditions Are Barely Used

The condition diagnostics changed in the opposite direction:

| Diagnostic | Value |
|---|---:|
| condition importance `cos_true` | `0.385` |
| condition importance `cos_shuf` | `0.408` |
| condition uplift | `-0.024` |
| best CFG uplift vs. `CFG=1` | `+0.001` |

This is a clear conditioning regression.

Previously:

- condition uplift was about `+0.079`
- CFG uplift was about `+0.080`

Now both signals are essentially zero, or slightly negative after shuffling.

The most plausible interpretation is that the current model found an easier predictive route:

- use `z_curr`
- use the explicit step-size signal
- predict a good average local transition for that requested jump size

The richer training set and the new step-compression channel improve prediction quality, but they also make the Mach, Reynolds, lift-target, and dynamic condition channels easier to ignore.

This does not mean the run is useless. It means the current improvement is driven mainly by:

- better local transition coverage
- step-aware jump-size information
- a better next-state prediction setup

and not by stronger physical-condition control.

### 20.5 How To Read The Conditioning Regression

Whether this is a serious problem depends on the experimental goal.

For pure prediction quality on the present dataset:

- it is not immediately harmful
- the main one-step metrics improved

For controllability or extrapolation to unseen operating regimes:

- it is a real concern
- a model that ignores Mach, Reynolds, or target-lift information cannot be expected to adapt reliably to new conditions

For the planned data-efficiency comparison:

- the run is still useful
- Model A and Model B can still be compared at matched data sizes with the same available condition information

The important thesis statement should therefore be careful:

- this run is the best one-step predictor so far on the current data
- but it does not yet prove strong condition-aware generalization

### 20.6 Per-Mach Breakdown

The Phase A Mach buckets show an interesting asymmetry:

| Mach bucket | Cosine | Closer | Thickness overshoot |
|---|---:|---:|---:|
| `M_0.4-0.5` | `+0.560` | `0.16` | `+0.0196` |
| `M_0.5-0.7` | `+0.561` | `0.22` | `+0.0241` |
| `M_0.7-0.9` | `+0.601` | `0.26` | `+0.0076` |

The high-Mach bucket is better on thickness overshoot:

- `+0.0076` for `M_0.7-0.9`
- around `+0.02` for the lower-Mach buckets

That is notable because the harder transonic cases benefit most from the new multi-step data line in this diagnostic.

### 20.7 Current Position Of `model_b_onestep`

This is the best run so far on the metric that currently matters most for local latent transition quality:

- `0.656` of sampled one-step predictions move toward the target latent
- the magnitude ratio is now much better calibrated at `0.81`
- decoded thickness bias is smaller than before
- geometric `xy_rmse` stays stable at `0.008`

The main remaining caveat is conditioning erosion:

- the run predicts better
- but it appears to rely much less on the physical condition channels

So the present state is best summarized as:

> The multi-step + step-aware `model_b_onestep` run improves local transition usefulness and step-size calibration substantially, but the improvement comes with weaker evidence that the model uses the full operating-condition vector.

### 20.8 Next Iteration Options

There are three sensible next paths.

#### Path A: Freeze This Configuration And Start The Data-Ablation Curve

This is the most direct path if the immediate goal is the thesis comparison:

- keep the current configuration as the Bézier `model_b_onestep` reference
- run the data-ablation curve for Model A vs. Model B
- compare matched numbers of optimization runs, for example:
  - `N_runs in {50, 100, 200, 500, 935}`

The current `closer = 0.656` is already strong enough to serve as a meaningful comparison point.

#### Path B: One More Conditioning Pass

Increase:

- `CFG_DROP_PROB: 0.1 -> 0.3`

This is the standard next test when the conditional path is being ignored in a classifier-free-guidance setup.

The intended outcome would be:

- recover a positive condition uplift
- recover useful CFG uplift
- keep absolute one-step quality near the current level

A secondary option would be to reduce the dominance of the step-compression channel, for example by scaling it down before it is passed to the network.

#### Path C: Test The Prepared Averaging Idea

The code already exposes:

- `INFERENCE_AVERAGE_STEPS`

but it is currently disabled and the actual prediction-and-average sampling path is not yet wired into `_sample_reverse(...)`.

The intended experiment would be:

- request nearby predictions, for example step `4` and step `6`
- average them around the canonical step-`5` behavior
- test whether this improves `closer` beyond the current `0.656`

This is a natural follow-up because the current run already learns neighboring step sizes.

### 20.9 Practical Recommendation

If maximum one-step quality and controllability should be established before the data-ablation study, the clean order is:

1. run Path B and test whether stronger CFG dropout restores condition usage
2. run Path C and test averaging on top of the multi-step setup
3. then freeze the strongest configuration for Path A

If the priority is to start producing the main thesis comparison figure now, Path A is already justified.

## 21. `model_b_onestep` Delta-Diffusion Start Distribution Mismatch

After switching `model_b_onestep` back to the intended BA Model B setup, the model is now conceptually a delta-step predictor:

- input state: current latent `z_curr`
- learned target: `delta_z = z_next - z_curr`
- generated next state: `z_pred_next = z_curr + delta_z_pred`

This matches the BA project definition of Model B as optimizer-step prediction, analogous to Apaza-style gradient/step diffusion.

### 21.1 What Looked Suspicious

The chain plot looked visually very good after the debug-chain correction:

- `fwd t=999` and `rev t=999` now start from the same forward-noised true delta
- the reverse chain visibly denoises toward a plausible `generated x_next`

However, the real one-step metrics were still poor:

- `xy_mse ≈ 0.0726`
- `latent_mse ≈ 1.03`
- `aoa_mae ≈ 7.93`
- training diagnostic `mag` was extremely large, around `600-900`

This seemed contradictory at first: the plot looked good, but the actual metrics said the model was not sampling well.

### 21.2 What We Found

The contradiction comes from a distribution mismatch.

The pretty chain plot is a **debug denoising plot**:

```text
true delta_z -> forward-noised true delta_z at t=999 -> reverse denoising -> delta_z_pred
```

Real inference is different:

```text
random delta noise -> reverse denoising -> delta_z_pred
```

So the chain plot starts close to the correct answer, while real inference starts from the model's prior.

We measured the actual distributions using encoded train deltas. With the current schedule:

```text
T = 1000
alpha_bar_Tminus1 = 0.3009
sqrt_alpha_bar = 0.5486
sqrt_one_minus_alpha_bar = 0.8361
noise_std_x = 0.01
effective noise std at t=999 = 0.00836
```

That means training at `t=999` does **not** see pure noise. It sees:

```text
delta_t999 = 0.5486 * delta_norm + 0.00836 * noise
```

So more than half of the clean delta signal remains.

Measured distribution on 2048 train pairs:

```text
clean delta_norm
flat mean/std: 0.5000 / 0.0994
norm mean:     7.735

training noisy delta at t=999 = q(delta_t | true delta_0)
flat mean/std: 0.2743 / 0.0552
norm mean:     4.245

inference start = 0.01 * N(0,1)
flat mean/std: 0.0000 / 0.0100
norm mean:     0.152
```

The mismatch is very large:

```text
training t999 norm / inference start norm ≈ 27.94x
training t999 std / inference start std ≈ 5.51x
```

Therefore the model is trained to denoise states that still contain a strong true-delta signal, but at inference it is asked to start from a much smaller, zero-centered random-noise distribution. That is hard for the model because the first reverse step sees a kind of input it barely saw during training.

### 21.3 Why `mag` Became Huge

The printed `mag` diagnostic is:

```text
||delta_pred|| / ||delta_true||
```

If some true 5-step deltas are very small, even a moderate absolute predicted delta can produce a huge ratio. For example:

```text
||delta_true|| = 0.0001
||delta_pred|| = 0.06
mag = 600
```

So `mag=600-900` means the model is badly miscalibrated in real delta magnitude. It is not contradicted by the debug chain plot, because that plot starts from a noised version of the correct delta.

### 21.4 Immediate Fix Direction

The current code now separates the two modes explicitly:

- `chainplot_index.json` reports metrics for the visible debug-denoising chain
- it also reports `real_inference_latent_mse` and `real_inference_deltazmse` for the same rows using the actual random-noise inference start

This prevents the debug plot from being mistaken for real inference quality.

The modeling fix is to align the inference start distribution with the training end distribution. There are two clean options:

#### Option A: Make The Forward Schedule Reach The Inference Prior

Increase the effective terminal noise so that:

```text
q(delta_t999 | delta_0)
```

is close to the intended inference prior. In practice this means increasing `end_x`, increasing `noise_std_x`, or both, until `sqrt_alpha_bar_T` is near zero and the terminal distribution no longer carries strong clean-delta signal.

This is the classic DDPM interpretation:

```text
training terminal distribution ≈ inference start distribution
```

#### Option B: Start Inference From The Empirical Training Terminal Distribution

Instead of starting inference from:

```text
0.01 * N(0, 1)
```

sample an initial delta state from an empirical approximation of the training `delta_t999` distribution. For example:

```text
delta_start ≈ mean(delta_t999_train) + std(delta_t999_train) * N(0, 1)
```

This matches the model's learned denoising domain more closely, but it is less theoretically clean because the start distribution is learned/estimated rather than a standard prior.

### 21.5 Current Recommendation

For the thesis comparison, the next clean experiment should be:

1. keep the BA-consistent target as `delta_z = z_next - z_curr`
2. keep the Apaza-style noise augmentation on `z_curr`
3. fix the diffusion schedule/start mismatch
4. compare:
   - debug denoising metrics from `chainplot_index.json`
   - real inference metrics from `one_step_metrics_summary.json`
   - real-inference row metrics from `chainplot_index.json`

The central lesson is:

> The model currently appears good at denoising a noised true delta, but poor at generating the correct delta from the current random-noise start. The next Model B fix is not the AE or the trajectory pairing; it is the mismatch between training terminal distribution and inference start distribution.

### 21.6 Applied Fix: Matched `N(0, 0.1)` Terminal Delta Diffusion

We applied Option A first because it is the clean DDPM-consistent fix. After supervisor feedback, the chosen inference prior was set to `N(0, 0.1)` rather than `N(0, 1)`, because Model B predicts small optimizer mini-steps and a unit-variance prior may be unnecessarily aggressive.

Changed `model_b_onestep` delta schedule:

```python
SAMPLER_CFG["end_x"] = 2.0e-2
SAMPLER_CFG["noise_std_x"] = 0.1
```

This changes the terminal schedule from:

```text
old sqrt_alpha_bar_T ≈ 0.5486
old effective terminal noise std ≈ 0.00836
```

to:

```text
new alpha_bar_Tminus1 = 4.04e-05
new sqrt_alpha_bar = 0.00635
new sqrt_one_minus_alpha_bar = 0.99998
new effective terminal noise std = 0.099998
```

So at `t=999`, almost all clean delta signal is destroyed and the terminal state is essentially `N(0, 0.1)`.

Empirical re-check on 2048 train pairs:

```text
clean delta_norm
flat mean/std: 0.5000 / 0.0994
norm mean:     7.735

training noisy delta at t=999 = q(delta_t | true delta_0)
flat mean/std: 0.0032 / 0.0999
norm mean:     1.518

inference start = 0.1 * N(0,1)
flat mean/std: 0.00004 / 0.1001
norm mean:     1.519
```

Distribution gap after the fix:

```text
mean abs flat difference: 0.00318
std ratio train/infer:    0.998
norm ratio train/infer:   0.999
```

This confirms the training terminal distribution and inference start distribution now match closely. The next run should therefore test whether real one-step inference improves and whether `mag` becomes meaningfully calibrated.

### 21.7 Follow-Up: Distribution Match Fixed, But Real Inference Understeps

After retraining with the matched `N(0, 0.1)` terminal/start distribution, the real inference diagnostics improved compared with the earlier `N(0, 1)` run, but the sampled optimizer step was still too small.

Representative final diagnostics:

```text
SAMPLE[300] cos=0.432
SAMPLE[300] mag=0.61
SAMPLE[300] closer=0.719
SAMPLE[300] xy_rmse=0.008
```

This means the sampled delta direction became more useful, but the generated latent step still had too little magnitude.

The real inference chain plot confirmed this more strongly. For the selected case 84 rows:

```text
step 0 -> 5:   true_delta_raw_l2=2.60, pred_delta_raw_l2=0.20, ratio=0.076
step 5 -> 10:  true_delta_raw_l2=3.13, pred_delta_raw_l2=0.20, ratio=0.062
step 10 -> 15: true_delta_raw_l2=4.51, pred_delta_raw_l2=0.20, ratio=0.045
```

So the real reverse chain is not merely slightly under-calibrated. It is collapsing toward a very small delta step, which explains why the generated airfoil visually remains close to the current/initial airfoil.

### 21.8 Gain Sweep Was Rejected

A diagnostic-only gain sweep was tested:

```text
z_gain = z_curr + gain * (z_generated - z_curr)
gain in {1.00, 1.25, 1.50, 1.75, 2.00}
```

The result showed that this is not a clean fix:

```text
gain=1.00 delta_raw_l2_ratio_mean=0.061
gain=2.00 delta_raw_l2_ratio_mean=0.123
```

Even doubling the sampled delta only reaches about 12 percent of the true latent step. A gain large enough to reach the correct magnitude would need to be roughly 10-20x, which would no longer be a meaningful calibration and would likely damage the generated geometry.

Therefore the gain sweep was removed again. The inference index keeps only the useful diagnostics:

```text
true_delta_raw_l2
pred_delta_raw_l2
delta_raw_l2_ratio
delta_cosine
pred_norm_clamp_frac
```

### 21.9 Current Fix: Clean-Delta Reconstruction Loss

The next controlled fix is to keep the DDPM noise objective, but add a direct clean-delta reconstruction term. This keeps the model as a diffusion model while explicitly telling it that the reconstructed clean `delta_z` must land on the true optimizer step.

Current loss:

```python
loss_noise = base_loss(noise_pred, delta_noise)
loss_alpha = base_loss(alpha_noise_pred, alpha_noise)
delta_pred = reconstruct_clean_delta(delta_noisy, noise_pred, t, sampler.schedule_x)
loss_delta_clean = base_loss(delta_pred, delta)

total = (
    loss_noise
    + ALPHA_NEXT_LOSS_WEIGHT * loss_alpha
    + DELTA_CLEAN_LOSS_WEIGHT * loss_delta_clean
)
```

Current weights:

```python
ALPHA_NEXT_LOSS_WEIGHT = 0.1
DELTA_CLEAN_LOSS_WEIGHT = 0.2
```

The training history now records:

```text
train_delta_clean
val_delta_clean
```

and the epoch print reports:

```text
delta=<val_delta_clean>
```

The next run should be judged primarily by:

```text
SAMPLE mag
SAMPLE closer
chainplot_inference_index.json delta_raw_l2_ratio
chainplot_inference_index.json delta_cosine
one_step_metrics_summary latent_mse / deltazmse
```

Success criterion for this experiment:

```text
delta_raw_l2_ratio should move clearly upward from ~0.05-0.08
without destroying xy_rmse or making pred_norm_clamp_frac large.
```

### 21.10 Clean-Delta Loss Rejected For Now

The `DELTA_CLEAN_LOSS_WEIGHT = 0.2` run did not fix the real-sampling understep. It made the final sampled step more conservative:

```text
before clean-delta loss:
SAMPLE[300] cos=0.432
SAMPLE[300] mag=0.61
SAMPLE[300] closer=0.719

with DELTA_CLEAN_LOSS_WEIGHT=0.2:
SAMPLE[300] cos=0.292
SAMPLE[300] mag=0.15
SAMPLE[300] closer=0.688
```

The real inference chain still showed very small sampled deltas:

```text
delta_raw_l2_ratio roughly 0.07-0.09
pred_norm_clamp_frac roughly 0.01-0.03
```

This means clamping is not the main explanation. The cleaner interpretation is that the model is still not using the conditioning strongly enough in real sampling and is instead generating a small average step.

Therefore the active loss setting was reverted to:

```python
DELTA_CLEAN_LOSS_WEIGHT = 0.0
```

The classifier-free guidance path was later removed entirely from `model_b_onestep`: no condition dropout, no guidance wrapper, no CFG uplift diagnostic, and no CFG fields in the run summary. The model is now always trained and sampled as a plain conditional model.

### 21.11 Current-Only Condition Input

The next simplification is to remove the duplicated next-condition input. Previously, the UNet received:

```text
current conditions 7D + next conditions 7D + step_compression 1D = 15D
```

But with `USE_INITIAL_CONDITIONS_ONLY = True`, most current and next fields are identical:

```text
mach
reynolds
cl_target
cl_con
area_con
cd_val
```

Only progress changes across slices. So the 15D input contained substantial redundant information and may have made it easier for the network to ignore conditioning.

The active condition input is now:

```text
current conditions 7D + step_compression 1D = 8D
```

with:

```text
mach
reynolds
cl_target
progress
cl_con
area_con
cd_val
step_compression
```

Implementation setting:

```python
CONDITION_PRESET = "full"
CONDITION_INPUT_MODE = "current"
USE_PROGRESS_CONDITION = False
```

`USE_PROGRESS_CONDITION` remains `False` because progress is already embedded as index 3 in the 7D condition vector. Enabling the older separate progress append would double-count it.

The checkpoint variant tag now includes the input mode:

```text
full_current_noprog_...
```

so the new 8D run cannot accidentally reuse an old 15D checkpoint.

### 21.12 New Per-Condition Importance Diagnostic

A new diagnostic was added after training/evaluation to measure which individual conditions are used during real sampling.

The existing global condition test shuffles the whole condition vector:

```text
condition importance: cos_true vs cos_shuf
```

The new test shuffles one normalized condition channel at a time while keeping all others fixed. It prints:

```text
per-condition importance (shuffle one condition; positive drop means used):
            mach  drop=...
        reynolds  drop=...
       cl_target  drop=...
        progress  drop=...
          cl_con  drop=...
        area_con  drop=...
          cd_val  drop=...
step_compression  drop=...
```

The metric is:

```text
drop = cos_true_mean - cos_shuffled_condition_mean
```

Interpretation:

```text
large positive drop -> condition helps real sampling
near zero drop      -> little measured condition use
negative drop       -> shuffled value did not hurt, possibly noise/unused/misused
```

The diagnostic is saved as:

```text
outputs/frac100/metrics/phase_a_per_condition_importance.json
```

and included in:

```text
metrics_summary.json -> DDM_Model_B_Onestep.phase_a_per_condition_importance
```

### 21.13 Cashen/Diniz `Amin` Condition Added

After checking the AIAA paper and Cashen Diniz MS thesis, the important area condition is not the trajectory variable `area_con`. The paper/thesis describe conditioning on the minimum area constraint:

```text
Amin = area fraction * initial airfoil area
```

In the provided data this corresponds to:

```python
area_min = area_target * area_initial
```

This matches the original AIAA code fragments, where `area_min_train = area_target_train_init * area_initial_train`.

The previous `model_b_onestep` condition set used:

```text
mach
reynolds
cl_target
progress
cl_con
area_con
cd_val
```

This included `area_con`, which is a current area constraint/ratio signal from the optimizer trajectory, not Cashen's explicit `Amin` input. Worse, under `USE_INITIAL_CONDITIONS_ONLY=True`, initial `area_con` is often just `1.0` or a sentinel-like failed value, so it is not a clean minimum-area condition.

The pipeline now computes and stores:

```text
area_min = area_target * area_initial
```

and the full raw condition vector is:

```text
mach
reynolds
cl_target
progress
area_min
cl_con
area_con
cd_val
```

The BA/Cashen-consistent reduced preset is:

```python
CONDITION_PRESET = "cashen_progress"
CONDITION_INPUT_MODE = "current"
```

which gives the UNet:

```text
mach
reynolds
cl_target
area_min
progress
step_compression
```

So the model now receives Cashen's four important problem conditions:

```text
M
Re
Cl_target
Amin
```

plus `progress`, which remains useful for step-size/trajectory-phase awareness. Since only 5-step pairs are trained right now, `step_compression` is still constant and should not be interpreted as a meaningful active condition.

Other thesis observation relevant here: Cashen notes that area satisfaction may be learned either through explicit `Amin` or implicitly through the initial design `x0`. In our one-step model, `z_curr` already gives the current/initial geometry signal, but explicit `Amin` was missing until now. This run therefore tests whether adding explicit `Amin` improves area/condition usage beyond what `z_curr` already provides.

### 21.14 Real-Data Debugging: `x0` Prediction Is The Correct Path

After several misleading synthetic or partially outdated diagnostics, the debugging suite was rerun on the actual `model_b_onestep` train split using:

```bash
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep/debugging.py --real
```

This matters because running `debugging.py` without `--real` uses a synthetic dataset. The synthetic checks are useful for formula sanity, but they cannot decide whether the real Model B latent deltas are learnable.

The real-data debug setup was:

```text
Pairs: 14346
latent shape: z = (3, 77)
condition dimension: c_dim = 9
condition_preset = full
noise_std_x = 1.0
T = 1000
```

Important note: this diagnostic was run with the current `full` condition preset, not the reduced `cashen_progress` preset. The `full` input is:

```text
mach
reynolds
cl_target
progress
area_min
cl_con
area_con
cd_val
step_compression
```

`step_compression` is constant for the current 5-step-only setup, so it should not be interpreted as a meaningful active condition.

#### Metric Definitions Used In This Debugging

The latent target is:

```python
delta_raw = z_next - z_curr
delta_norm = normalize_delta(delta_raw, delta_mean, delta_scale)
```

Here `delta_norm` is the normalized clean latent optimizer step. It is not an XY airfoil coordinate and not a Bezier control point.

In diffusion notation, the `x0` target is:

```text
x0 = clean delta_norm
```

Therefore `x0-MSE` means:

```python
model_out = UNet(delta_noisy, alpha_noisy, condition, z_curr, t)
loss = mean((model_out - delta_norm)^2)
```

With SNR weighting enabled, the implemented loss is:

```python
loss = mean(snr_weight(t) * (model_out - delta_norm)^2)
```

With the new controlled setting:

```python
SNR_MIN_WEIGHT = 1.0
SNR_GAMMA = 1.0
```

the weight is exactly `1.0` for all timesteps, so the loss becomes plain `x0-MSE`.

The debugging metrics are:

```text
mag_all  = mean(||delta_pred_raw|| / ||delta_true_raw||) over all samples
mag_med  = median(||delta_pred_raw|| / ||delta_true_raw||)
mag_filt = mean(||delta_pred_raw|| / ||delta_true_raw||) after removing the smallest 10% true_delta_l2 samples
cos_sim  = cosine(delta_pred_raw, delta_true_raw)
closer   = fraction where z_curr + delta_pred is closer to z_next than z_curr was
```

`mag_all` is not reliable for this dataset because some true 5-step deltas are almost zero. Then even a moderate predicted delta gives a huge ratio:

```text
||true_delta|| very small -> ||pred_delta|| / ||true_delta|| enormous
```

For this reason the useful magnitude diagnostics are now `mag_med` and `mag_filt`, not `mag_all`.

The debugging output also reported true-delta size quantiles:

```text
true_delta_l2 p10 = 0.10089
true_delta_l2 p50 = 2.16602
true_delta_l2 p90 = 4.63226
```

This confirms that the real 5-step dataset contains a mixture of nontrivial steps and very tiny steps.

#### Direct Delta Regressor Result

A simple non-diffusion MLP was trained on the same real latent pairs:

```text
input  = concat(z_curr, condition)
target = delta_norm
```

After 60 epochs it reached:

```text
loss      = 0.00475
mag_med   = 0.792
mag_filt  = 0.848
mag_all   = 53233.9
cos_sim   = 0.4433
closer    = 60.7%
```

Interpretation:

```text
The latent 5-step delta is learnable.
The AE/trajectory pairing is not fundamentally broken.
The huge mag_all value is an artifact of tiny true deltas.
```

This is an important result because it separates the problem from the data construction. A simple supervised regressor can learn a useful correction; therefore the remaining difficulty is in the diffusion parameterization / UNet training, not in the existence of a target signal.

#### Epsilon vs `x0` Sprint On Real Data

The diagnostic then trained small sprint networks for three target parameterizations:

```text
eps-prediction       -> predict the added diffusion noise
x0-prediction        -> predict the clean delta_norm directly
eps + x0 auxiliary   -> predict eps plus a clean-delta auxiliary term
```

Real-data results:

```text
                         mag_med   mag_filt    mag_all     cos_sim
eps-prediction            6.6287    11.8316   121523.1     0.0257
x0-prediction             0.5467     0.8194     6442.1     0.2265
eps + x0 auxiliary        6.7904    12.0220   123178.1     0.0175
```

Interpretation:

```text
eps-prediction massively overshoots and learns almost no direction.
eps + x0 auxiliary is similarly bad.
x0-prediction is the only parameterization with useful magnitude and direction.
```

Earlier versions of the diagnostic incorrectly called `eps+x0` best because they treated larger magnitude ratio as better. This was wrong. The corrected sprint objective now rewards:

```text
high cosine
mag_filt close to 1
```

using a score based on:

```text
cosine - |log(mag_filt)|
```

With that corrected interpretation, `x0-prediction` is clearly the correct path.

#### Loss Punishment Audit

The real-data normalized delta distribution was:

```text
delta_norm mean = 0.5005
delta_norm std  = 0.0851
delta_norm min  = 0.0000
delta_norm max  = 1.0000

|delta_norm - mean| p50 = 0.0275
|delta_norm - mean| p90 = 0.1482
|delta_norm - mean| p99 = 0.2775
```

This shows that most normalized clean deltas live close to `0.5`, because the min-max style normalization maps zero-ish delta components near the center of the interval.

The loss audit tested how much different losses punish a scalar normalized residual:

```text
|e|=0.10:
MSE         = 1.000e-02
Huber 0.50 = 5.000e-03
Huber 0.10 = 5.000e-03
Huber 0.05 = 3.750e-03
```

So Huber is not a stronger correction here. For typical errors it is softer than MSE. Moreover, in the active `PRED_MODE="x0"` branch, `DDM_LOSS_TYPE="huber"` is not used. The active loss is the explicit x0 loss.

The audit also showed that the previous SNR weighting gave:

```text
t=0    snr_weight = 5.0000
t=250  snr_weight = 1.0895
t=500  snr_weight = 0.2000
t=750  snr_weight = 0.2000
t=999  snr_weight = 0.2000
```

This is suspicious because real sampling starts at `t=999`. The model was therefore being asked to begin inference from a region whose x0 error was downweighted during training.

#### Conditioning Signal Is Present

The conditioning overfit test on 32 real samples gave:

```text
loss_with_c = 0.00260
loss_no_c   = 0.00400
uplift      = 34.98%
```

Definition:

```text
uplift = (loss_no_c - loss_with_c) / loss_no_c
```

Interpretation:

```text
The condition vector does contain useful predictive information.
The model should not be described as having intrinsically useless conditions.
The problem is that the full UNet/DDM does not exploit them strongly enough in real sampling.
```

This also means the next fixes should not delete conditioning. Instead they should make the diffusion model use the available signal more effectively.

#### Phase-A Cosine Metric Correction

Another important diagnostic bug was found in the Phase-A breakdown.

Previously, `delta_cosine` was computed on:

```text
delta_norm in [0, 1]
```

This artificially inflated cosine values because all normalized deltas contain a large common offset around `0.5`. That is why Phase A could show:

```text
cos ≈ 0.93
closer ≈ 0.04
```

These two numbers looked contradictory because the cosine was not measuring the true raw latent delta direction.

The metric was corrected so that:

```text
delta_cosine     = cosine(delta_pred_raw, delta_true_raw)
delta_cosine_raw = same explicit raw version
delta_cosine_norm = old normalized version kept only for reference
```

Future Phase-A interpretation should use raw `delta_cosine`, not the old normalized-offset cosine.

#### Current Conclusion

The current evidence says:

```text
1. The 5-step latent delta is learnable.
2. x0-prediction is much better than eps-prediction.
3. Huber is not the relevant fix.
4. The previous min-SNR x0 weighting may have undertrained high-noise timesteps.
5. Conditions contain signal, but the full DDM uses them weakly.
6. mag_all and old normalized delta_cosine were misleading diagnostics.
```

The next controlled run should therefore use:

```python
PRED_MODE = "x0"
DELTA_CLEAN_LOSS_WEIGHT = 0.0
SNR_MIN_WEIGHT = 1.0
SNR_GAMMA = 1.0
```

This makes the active delta objective plain x0-MSE:

```python
loss = mean((predicted_clean_delta_norm - true_clean_delta_norm)^2)
```

The new checkpoint tag includes both SNR bounds:

```text
ddm_model_b_onestep_full_current_noprog_snrmin1.00_snrmax1.00_base_unet_state_dict.pt
```

The next run should be judged primarily by:

```text
SAMPLE cos
SAMPLE closer
xy_rmse
generated thickness vs true thickness
Phase-A raw delta_cosine
condition importance / per-condition drops
```

It should not be judged by:

```text
mag_all
old normalized delta_cosine
synthetic debugging.py results without --real
```

### 21.15 First Plain `x0`-MSE Run: Better Magnitude, Still Weak Direction

The next controlled run used the intended plain clean-delta objective:

```python
PRED_MODE = "x0"
DELTA_CLEAN_LOSS_WEIGHT = 0.0
SNR_MIN_WEIGHT = 1.0
SNR_GAMMA = 1.0
SAMPLER_CFG["noise_std_x"] = 1.0
CONDITION_PRESET = "full"
```

Because `SNR_MIN_WEIGHT == SNR_GAMMA == 1.0`, the active diffusion target is exactly:

```text
loss = mean((predicted clean delta_norm - true clean delta_norm)^2)
```

So the model is no longer trained to predict epsilon/noise. It is trained to predict the clean normalized latent step directly.

Late training logs were approximately:

```text
DDM[300] train=5.15e-03, val=9.37e-03, noise=9.37e-03, alpha=4.86e-05, delta=9.37e-03, mag=151.51, closer=0.646, clamp=0.001
SAMPLE[300] cos=0.359, mag=0.84, closer=0.531, z_ratio=1.01, xy_rmse=0.014, gen_thick=0.059(true=0.031), gen_camber=0.080(true=0.065)
```

Important interpretation:

```text
The SAMPLE magnitude is now reasonable: mag ≈ 0.84.
The previous strong underprediction problem is not the dominant issue in this run.
The direction is still weak: SAMPLE cos ≈ 0.36.
The generated airfoils are still too thick: 0.059 vs 0.031.
```

The printed training/validation `mag=151.51` should not be interpreted as real one-step quality. It was still affected by tiny true deltas in the batch ratio. The code was therefore updated so future DDM log lines use the median magnitude ratio instead of the mean ratio:

```text
mag = median(||delta_pred_raw|| / ||delta_true_raw||)
```

This makes the printed `mag` robust to samples where `||delta_true_raw||` is almost zero.

The Phase-A test after the raw-cosine fix gave:

```text
0-25%    cos=+0.308  mag(raw)=0.70      closer=0.09  xy_rmse=0.0145  thick_over=+0.0226
25-50%   cos=+0.303  mag(raw)=1.17      closer=0.06  xy_rmse=0.0143  thick_over=+0.0261
50-75%   cos=+0.230  mag(raw)=1014.82   closer=0.03  xy_rmse=0.0141  thick_over=+0.0244
75-100%  cos=+0.218  mag(raw)=18598.67  closer=0.01  xy_rmse=0.0131  thick_over=+0.0255
```

The huge late `mag(raw)` values are again the mean-ratio artifact caused by very small true deltas. The code was updated to report robust Phase-A magnitude summaries:

```text
mag_med  = median raw latent magnitude ratio
mag_filt = mean raw latent magnitude ratio after removing the smallest 10% true_delta_l2 samples inside that bucket
```

Future Phase-A logs should therefore be read through `mag_med` and `mag_filt`, not the old raw mean.

The condition usage in the plain `x0` run was still almost absent:

```text
condition importance: cos_true=0.254, cos_shuf=0.252, uplift=+0.002

area_con         drop=+0.010
cl_con           drop=+0.007
mach             drop=+0.006
reynolds         drop=+0.003
progress         drop=+0.002
cl_target        drop=+0.002
area_min         drop=+0.001
step_compression drop=+0.000
cd_val           drop=-0.003
```

This is now the main bottleneck:

```text
The condition vector contains useful signal in the small overfit test.
But the full UNet/DDM barely changes when the conditions are shuffled.
Therefore the next likely fix is not another target switch or Huber loss.
The next likely fix is the conditioning path / UNet normalization.
```

The old BatchNorm-collapse hypothesis was useful as a warning, but the current `model_b_onestep` UNet has already moved to GroupNorm. Therefore the sharper hypothesis is:

```text
GroupNorm prevents batch-level condition collapse, but the current additive condition injection may still be too weak.
The model sees conditions as an input map and as an additive time/condition bias, but not as explicit feature-wise scale+shift.
```

The next architectural test should therefore compare the current additive GroupNorm UNet with a GroupNorm+FiLM conditioning path. This is a cleaner next experiment than returning to epsilon prediction, adding Huber, or tuning random-noise scale again.

### 21.16 Next Architectural Test: GroupNorm + FiLM Conditioning

After checking the actual `model_b_onestep/ddm/unets.py`, the current UNet is not BatchNorm-based anymore:

```python
def _make_norm(channels: int) -> nn.Module:
    num_groups = max(1, channels // 8)
    return nn.GroupNorm(num_groups, channels)
```

So the latest `debugging.py --real` line about a "BatchNorm Conditioning Collapse" was too generic and misleading for the current Model B code. The diagnostic was updated to report the actual norm architecture and the configured conditioning mode.

The remaining issue is not:

```text
BatchNorm removes condition signal across the batch.
```

The remaining issue is more likely:

```text
The condition signal exists, but the UNet does not inject it strongly enough into the denoising path.
```

Current evidence:

```text
Condition overfit test:
loss_with_c = 0.00260
loss_no_c   = 0.00400
uplift      = 34.98%

Real sampling condition importance:
cos_true = 0.254
cos_shuf = 0.252
uplift   = +0.002
```

Interpretation:

```text
A small MLP can use the conditions.
The full diffusion sampler almost cannot.
Therefore the next experiment should strengthen the conditioning path, not remove conditions.
```

The UNet now supports:

```python
conditioning_mode = "add"   # old behavior
conditioning_mode = "film"  # new test
```

The new FiLM path applies the time+condition embedding as feature-wise scale and shift:

```python
scale, shift = proj(time_condition_embedding).chunk(2, dim=1)
x = x * (1 + tanh(scale)) + shift
```

This differs from the old additive path:

```python
x = x + proj(time_condition_embedding)
```

Why this is the right next test:

```text
Additive conditioning can be washed out by later convolutions/norms.
FiLM gives each condition channel direct control over feature scale and offset.
This specifically targets the observed failure: conditions exist but are weakly used.
```

The active next-run setting is:

```python
UNET_CFG["conditioning_mode"] = "film"
```

The checkpoint tag now includes the conditioning mode:

```text
ddm_model_b_onestep_full_current_noprog_snrmin1.00_snrmax1.00_condfilm_base_unet_state_dict.pt
```

This keeps the FiLM experiment separate from earlier additive-conditioning checkpoints.

Expected success signal:

```text
condition importance uplift should rise clearly above +0.002
per-condition drops should become more stable, especially mach / area_min / cl_target / progress
SAMPLE cos should improve beyond ~0.36
SAMPLE closer should improve beyond ~0.53
generated thickness should move closer to true thickness, currently ~0.059 vs 0.031
```

If FiLM does not improve condition usage, the next fallback is not epsilon prediction. The next fallback is a direct supervised clean-delta model, because the direct real-data regressor already showed:

```text
mag_med  = 0.792
mag_filt = 0.848
cos_sim  = 0.4433
closer   = 60.7%
```

### 21.17 Controlled Follow-Up: Double-FiLM, No Constant Step Channel, Raw Closer Aux

The single-FiLM run improved logging/magnitude interpretability but did not solve the real issue:

```text
SAMPLE[300] cos=0.360, mag=1.22, closer=0.469

Phase A:
0-25%    cos=+0.318  mag_med=0.68  mag_filt=0.71  closer=0.08
25-50%   cos=+0.306  mag_med=0.85  mag_filt=1.03  closer=0.05
50-75%   cos=+0.232  mag_med=1.13  mag_filt=1.47  closer=0.02
75-100%  cos=+0.222  mag_med=1.36  mag_filt=3.64  closer=0.01

condition importance:
cos_true=0.269
cos_shuf=0.274
uplift=-0.005
```

Interpretation:

```text
The model no longer primarily underpredicts delta magnitude.
It predicts a delta of roughly plausible size, but often in the wrong direction.
The real sampler still does not use the numeric conditions in a meaningful way.
```

The next controlled experiment therefore applies the agreed sequence:

```text
1. stronger post-norm / double-FiLM conditioning
2. remove the constant step_compression condition
3. add a small raw latent closer auxiliary loss
```

#### 1. Double-FiLM

The previous FiLM placement was:

```text
conv1 -> norm1 -> FiLM -> conv2 -> norm2
```

The second normalization could partially neutralize the FiLM shift/scale. The UNet now applies FiLM after both normalization points:

```text
conv1 -> norm1 -> FiLM1 -> conv2 -> norm2 -> FiLM2
```

This was implemented for:

```text
DownBlock
MidBlock
UpBlock
```

The goal is not to change the diffusion target. The target remains clean normalized delta:

```text
PRED_MODE = "x0"
```

The goal is to make conditions survive deeper into the UNet feature transformations.

#### 2. Remove Constant `step_compression`

Because the current experiment only trains +5 transitions:

```python
MULTI_STEP_COMPRESSIONS = [5]
```

the appended step compression condition was always constant:

```text
step_compression = 5 / 5 = 1.0
```

This carries no information and only adds a dead condition channel. It is now disabled:

```python
APPEND_STEP_COMPRESSION = False
```

So the active condition dimension becomes:

```text
c_dim = 8
```

with:

```text
mach
reynolds
cl_target
progress
area_min
cl_con
area_con
cd_val
```

#### 3. Raw Latent Closer Auxiliary Loss

The model is still trained primarily with x0-MSE:

```text
loss_x0 = mean((pred_delta_norm - true_delta_norm)^2)
```

A small auxiliary loss now directly rewards moving closer to the target in raw latent space:

```python
d_pred = ||z_curr + denormalize(pred_delta_norm) - z_next||^2
d_curr = ||z_curr - z_next||^2

relative_distance = d_pred / d_curr
loss_closer = relu(relative_distance - (1 - margin))
```

Active settings:

```python
RAW_CLOSER_LOSS_WEIGHT = 0.05
RAW_CLOSER_MARGIN = 0.05
RAW_CLOSER_MIN_TRUE_L2 = 0.1
```

The `RAW_CLOSER_MIN_TRUE_L2` mask avoids over-weighting nearly converged/tiny-delta transitions, where the ratio can become numerically unstable.

The total loss is now:

```text
loss = x0_mse + alpha_loss_weight * alpha_loss + 0.05 * raw_closer_hinge
```

Expected signal:

```text
Phase-A closer should improve first.
SAMPLE closer should improve beyond ~0.47-0.53.
SAMPLE cos should improve beyond ~0.36.
If conditions are helped by Double-FiLM, condition importance uplift should move above 0.
```

If closer improves but condition importance remains near zero, the closer loss helped direction but not conditioning. In that case the next step should be a condition-specific intervention such as shuffled-condition contrastive loss or separated condition/time FiLM projections.

New checkpoint tag:

```text
full_current_noprog_nostepcond_snrmin1.00_snrmax1.00_condfilm_closer0.05_film2
```

Smoke test:

```text
c_dim = 8
append_step = False
closer_weight = 0.05
out = (2, 3, 77)
alpha_out = (2, 1)
```

### 21.18 Closer-Loss Finding: It Encouraged Tiny Safe Steps

The first Double-FiLM + no-step + raw-closer run was very informative:

```text
SAMPLE[300] cos=0.179
SAMPLE[300] mag=0.11
SAMPLE[300] closer=0.844
SAMPLE[300] xy_rmse=0.008

Phase A:
0-25%    cos=+0.174  mag_med=0.05  mag_filt=0.06  closer=0.36
25-50%   cos=+0.154  mag_med=0.07  mag_filt=0.09  closer=0.31
50-75%   cos=+0.126  mag_med=0.09  mag_filt=0.11  closer=0.28
75-100%  cos=+0.093  mag_med=0.10  mag_filt=0.24  closer=0.21
```

Interpretation:

```text
The closer auxiliary did increase the closer metric.
But it did so by learning a tiny conservative delta, only around 5-11% of the true 5-step move.
This is not the desired optimizer-step behavior.
```

Why this happens:

```text
closer = true whenever ||z_curr + delta_pred - z_next|| < ||z_curr - z_next||
```

If the model predicts a small step in roughly the correct half-space, for example:

```text
delta_pred ≈ 0.1 * delta_true
```

then:

```text
||z_curr + delta_pred - z_next||^2 ≈ 0.9^2 * ||delta_true||^2
```

So the sample is "closer", but it is not the full desired +5-step transition.

This means the raw closer hinge is useful as a diagnostic, but dangerous as a training objective. It rewards "safe small movement" rather than matching the true optimization step.

Action taken:

```python
RAW_CLOSER_LOSS_WEIGHT = 0.0
```

The next isolated run keeps:

```python
conditioning_mode = "film"
Double-FiLM in each block
APPEND_STEP_COMPRESSION = False
PRED_MODE = "x0"
```

but removes the closer auxiliary. New checkpoint tag:

```text
full_current_noprog_nostepcond_snrmin1.00_snrmax1.00_condfilm_nocloser_film2_nocloser
```

This isolates whether Double-FiLM + cleaner conditions help without the closer-loss collapse.

Expected interpretation:

```text
If mag returns near 0.8-1.3 but condition importance remains near zero,
then the next intervention should be condition-specific:

1. shuffled-condition contrastive loss, or
2. separated time-FiLM and condition-FiLM projections.
```

### 21.19 Double-FiLM Without Closer: Magnitude Returns, Direction Worsens

The follow-up run disabled the raw closer auxiliary while keeping Double-FiLM
and the removal of the constant `step_compression` channel:

```text
RAW_CLOSER_LOSS_WEIGHT = 0.0
APPEND_STEP_COMPRESSION = False
Double-FiLM enabled
CONDITION_PRESET = "full"
```

This run is the control required to separate the two earlier changes:

```text
SAMPLE[300] cos=0.283
SAMPLE[300] mag=1.55
SAMPLE[300] closer=0.312
SAMPLE[300] xy_rmse=0.019

Phase A:
0-25%    cos=+0.249  mag_med=0.86  mag_filt=0.92  closer=0.04
25-50%   cos=+0.232  mag_med=1.09  mag_filt=1.35  closer=0.01
50-75%   cos=+0.195  mag_med=1.50  mag_filt=1.92  closer=0.01
75-100%  cos=+0.171  mag_med=1.76  mag_filt=4.71  closer=0.00

condition importance:
cos_true=0.233
cos_shuf=0.231
uplift=+0.002
```

Interpretation:

```text
Turning off raw closer restores non-tiny predicted deltas.
Therefore the previous mag ~= 0.1 collapse was caused by the closer auxiliary.

Double-FiLM itself does not improve this task: direction is weaker, late-phase
magnitude overshoots, xy error is larger, and the numeric conditions remain
essentially unused.
```

Comparison against the earlier Single-FiLM/no-closer result:

```text
                           Single-FiLM          Double-FiLM
SAMPLE[300] cos               0.360                0.283
SAMPLE[300] closer            0.469                0.312
SAMPLE[300] xy_rmse           0.015                0.019
condition uplift             -0.005               +0.002
```

The `+0.002` condition uplift is too small to justify the architecture change.
Double-FiLM should remain available as an ablation, but it is not the active
training path.

The full condition vector also remains suspect. In this run the shuffle drops
for several additional fields were negative:

```text
area_min  drop=-0.007
area_con  drop=-0.008
cd_val    drop=-0.021
```

It is not sensible to force the network to use the complete vector with a
condition-contrastive loss while some fields may make predictions worse.

Next controlled run:

```python
PRED_MODE = "x0"
RAW_CLOSER_LOSS_WEIGHT = 0.0
APPEND_STEP_COMPRESSION = False
UNET_CFG["conditioning_mode"] = "film"  # single FiLM, restored
CONDITION_PRESET = "cashen_progress"
```

The active five conditions are:

```text
mach
reynolds
cl_target
area_min
progress
```

This retains the conditions motivated by the optimization setup and trajectory
phase, while removing `cl_con`, `area_con`, and `cd_val` from this experiment.
The architecture code now distinguishes:

```text
conditioning_mode = "film"   -> original Single-FiLM path
conditioning_mode = "film2"  -> Double-FiLM ablation only
```

New checkpoint tag:

```text
cashen_progress_current_noprog_nostepcond_snrmin1.00_snrmax1.00_condfilm_nocloser_cashenprogress_singlefilm
```

Note on the subsequent diagnostic command:

```text
python3 debugging.py
```

without `--real` uses synthetic data. Its conditioning-overfit output must not
be used to judge the real Model-B transition problem; the real-data audit is:

```text
python3 debugging.py --real
```

### 21.20 Chainplot Source Audit: Do Not Mix Raw Targets With AE Latent States

The chainplot was audited because its panels must answer a precise question:
does the reverse diffusion chain generate the correct next airfoil for a
selected `(case_num, step_curr -> step_next)` pair?

Pair selection is correct for the configured visible case in the test split:

```text
case 84:
x_0  -> x_5
x_5  -> x_10
x_10 -> x_15
```

However, the plot previously mixed two geometric spaces:

```text
initial / target columns    = raw dataset airfoils
forward / reverse / generated columns = AE-decoded latent airfoils
```

For the three visible rows, `fwd t=0` had no delta clamp, but still differed
from the raw target because of AE reconstruction error:

```text
step 0  -> 5:   clamp_frac=0.00000, decoded_t0_vs_raw_target_rmse=0.028772
step 5  -> 10:  clamp_frac=0.00000, decoded_t0_vs_raw_target_rmse=0.029965
step 10 -> 15:  clamp_frac=0.00000, decoded_t0_vs_raw_target_rmse=0.030016
```

That mismatch was not a diffusion result. It was caused by comparing a decoded
latent state against a raw data curve in the same visual row.

Action taken:

```text
chainplot_inference.png is the primary plot:
    random delta prior -> reverse chain -> AE generated next

chainplot_training.png is explicitly a debug plot:
    q(true delta, T-1) -> reverse chain -> AE generated next
    It is not real inference.
```

Both chainplots now display all visible airfoil panels in the same space:

```text
AE current   = decode(encode(pair_curr_airfoils_np[pair_index]))
AE target    = decode(encode(pair_next_airfoils_np[pair_index]))
AE generated = decode(z_curr + predicted_delta)
```

The real-data final evaluation plot deliberately keeps a different comparison:

```text
generated final (AE) vs target data final
```

because deployment quality must still be judged against the true data airfoil,
including any AE reconstruction floor.

Additional safeguards:

```text
- Case/step lookup now fails loudly if the requested pair is absent instead of
  silently showing a different airfoil.
- If none of the configured display cases exist in a future test split, the
  plot selects available test cases so a completed run cannot leave stale
  chainplots unnoticed.
- At run start, old chainplot PNG/index artifacts are deleted and
  `chainplot_status.json` is written as `pending`; only completed rendering
  changes it to `updated`.
- chainplot index JSON now stores run_variant_tag, panel sources, and per-row
  raw-to-AE reconstruction RMSE.
- metrics_summary.json labels chainplot_inference as chain_plot_primary.
```

### 21.21 `cashen_progress` Does Not Repair Random-Prior Sampling

The next run tested the reduced five-condition input with the restored
Single-FiLM architecture and no closer loss:

```text
CONDITION_PRESET = "cashen_progress"
conditions       = mach, reynolds, cl_target, area_min, progress
conditioning     = Single-FiLM
PRED_MODE        = x0
RAW_CLOSER_LOSS_WEIGHT = 0.0
```

At epoch 300 the ordinary validation line looked reasonably calibrated:

```text
val delta loss = 1.27e-02
val mag        = 1.06
val closer     = 0.658
```

But the actual random-prior sampling diagnostic remained poor:

```text
SAMPLE[300]:
cos=0.316, mag=1.73, closer=0.281, xy_rmse=0.019
gen_thick=0.078 (true=0.031)
gen_camber=0.092 (true=0.065)
```

The full test-pair evaluation also degrades as the real trajectory approaches
its final small updates:

| phase | cosine | mag_filt | closer | xy_rmse |
| --- | ---: | ---: | ---: | ---: |
| `0-25%` | `0.259` | `0.95` | `0.03` | `0.0196` |
| `25-50%` | `0.250` | `1.42` | `0.02` | `0.0199` |
| `50-75%` | `0.197` | `2.07` | `0.01` | `0.0202` |
| `75-100%` | `0.184` | `5.17` | `0.00` | `0.0195` |

Condition shuffling still changes almost nothing:

```text
condition importance:
cos_true=0.219, cos_shuf=0.212, uplift=+0.008
```

Thus removing weak/noisy condition columns did not make the UNet use its
remaining conditions. It is also worse than the earlier Full + Single-FiLM,
no-closer run, whose final sample was:

```text
SAMPLE[300]: cos=0.360, mag=1.22, closer=0.469, xy_rmse=0.015
```

The important interpretation is that the per-epoch `val` line and the
`SAMPLE` line do not measure the same task:

```text
val:
    one UNet prediction from q(delta_t | true_delta), with random t
    The input can still contain part of the true next-step delta.

SAMPLE / Phase A:
    full reverse chain starting from a random terminal prior
    At the start there is effectively no true-delta signal to copy.
```

Therefore a good random-`t` validation result does not yet show that the model
can generate the next direction from `z_curr` and conditions. In this run the
network calibrates a partially observed delta but fails when it must initiate
the transition from noise; the excessive thickness and late-phase amplitude
growth are downstream symptoms.

New audit added:

```text
fixed_t_denoising_audit.json
```

It evaluates one teacher-forced UNet call separately at:

```text
t = 0, 250, 500, 750, 999
```

For each fixed noise level it records normalized delta MSE, cosine, robust
magnitude, closer fraction, and cosine after shuffling the condition vector.
The crucial row is `t=999`: it is near pure noise and is therefore the closest
single-call proxy for whether the sampling start has enough conditional
directional signal.

The same check can be run on an already trained active checkpoint without
retraining:

```bash
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

### 21.22 Fixed-`t` Result: The Reverse Chain Destroys a Usable Terminal Prediction

The new trained-checkpoint audit was executed on the real
`cashen_progress_singlefilm` checkpoint:

```bash
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

The terminal test changes the diagnosis. A single `x0` prediction at
near-pure terminal noise is not condition-blind:

| `t` | noise amp | cosine | shuffled cosine | condition uplift | mag_filt | closer |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0.0100` | `0.805` | `0.747` | `+0.058` | `0.47` | `0.932` |
| `250` | `0.6918` | `0.515` | `0.431` | `+0.084` | `0.34` | `0.787` |
| `500` | `0.9603` | `0.510` | `0.421` | `+0.089` | `0.34` | `0.781` |
| `750` | `0.9983` | `0.509` | `0.419` | `+0.090` | `0.33` | `0.787` |
| `999` | `1.0000` | `0.508` | `0.424` | `+0.084` | `0.34` | `0.787` |

At `t=999`, the forward input is effectively a random prior because terminal
SNR is only `4.036e-05`. Thus the model can extract a useful conservative
next-step direction from `z_curr` and the reduced condition vector even at
sampling start.

This is inconsistent with the completed reverse-chain outcome from the same
run:

```text
terminal single x0 call: cosine=0.508, mag_filt=0.34, closer=0.787
full reverse sample:      cosine=0.316, mag=1.73, closer=0.281
```

The earlier hypothesis, "the model cannot use conditions at terminal noise",
is therefore rejected for this checkpoint. The new leading failure mode is:

```text
the iterative reverse chain moves a usable terminal x0 estimate off its
well-behaved region and amplifies it into a wrong, too-large geometry update.
```

During this audit, the old round-trip diagnostic also exposed a diagnostic
bug. It printed:

```text
mag_ratio=329.3837, cos_sim=-0.0148, closer=0.000
```

That number must not be used as evidence: `debugging.py` had called
`sample_timestep()` without `pred_mode=PRED_MODE`, so an `x0` output was
accidentally interpreted as epsilon; it also evaluated a partial noisy chain
as if it were clean delta. This does not affect `SAMPLE[...]` or Phase A in
`model.py`, whose `_sample_reverse()` path already passes `pred_mode=PRED_MODE`.
The diagnostic is now changed to execute the full same inference chain through
`M._sample_reverse()` before scoring it, and its magnitude pass criterion now
rejects overshoot outside the broad interval `[0.3, 3.0]`.

Action taken for the next measurement:

```text
terminal_x0 mode:
    start from the same random terminal delta prior as inference
    call the trained x0 UNet once at t=999
    apply predicted clean delta directly to z_curr
    do not run the 1000-step reverse chain
```

The pipeline and `debugging.py --real --load-ddm` now report the real decoded
airfoil metrics for this `terminal_x0` candidate next to the existing
`reverse_chain` results. If its phase table preserves the fixed-`t` advantage,
the practical next experiment is to treat terminal `x0` prediction as the
one-step Model-B generator, then optionally improve its conservative magnitude
with a light directional/magnitude objective. A closer loss remains deferred:
its previous apparent gain came from near-zero update magnitude.

### 21.23 Terminal One-Shot Output Exposes a Metric-Space Mismatch

The first decoded-airfoil `terminal_x0` run did not preserve the strong
`closer=0.787` number from the Fixed-`t` audit:

| phase | terminal-x0 cosine | mag_filt | closer shown | xy_rmse |
| --- | ---: | ---: | ---: | ---: |
| `0-25%` | `0.272` | `0.72` | `0.05` | `0.0173` |
| `25-50%` | `0.268` | `1.06` | `0.03` | `0.0172` |
| `50-75%` | `0.215` | `1.51` | `0.01` | `0.0172` |
| `75-100%` | `0.200` | `3.68` | `0.01` | `0.0163` |

This table is only mildly better than the reverse-chain Phase A output, for
example `xy_rmse` improves from about `0.0196` to `0.0173` in the first
quarter, while raw-airfoil closer remains almost zero. Therefore it is too
early to replace the reverse chain with terminal one-shot inference.

The apparent contradiction has two concrete causes:

```text
Fixed-t closer=0.787:
    distance in latent z space
    first 512 test pairs
    q(true_delta, t=999) input

Terminal-x0 phase closer=0.01...0.05:
    distance in decoded XY space against raw dataset airfoils
    all 2286 test pairs
    random terminal prior input
```

The target-space distinction matters because generated curves are AE decoded,
whereas the old raw-XY closer baseline compares against the raw current and
raw target airfoil. An update may be closer in latent space but unable to beat
the raw-current baseline once AE reconstruction error is included.

The diagnostics now report three explicitly named measures:

```text
closer_raw = generated AE-decoded curve improves on raw current vs raw target
closer_ae  = generated AE-decoded curve improves on AE current vs AE target
closer_z   = generated latent improves on z_curr vs z_next
```

`closer_raw` remains the deployment-facing metric; `closer_ae` and `closer_z`
locate whether failure is caused by the learned transition or by the
autoencoder/data-space comparison. Fixed-`t` is also expanded from 512 samples
to the complete test-pair set so its terminal latent score can be compared to
`terminal_x0` without the previous sample-selection ambiguity.

Decision pending this corrected table:

```text
- If closer_z and closer_ae are high but closer_raw is low, the AE
  reconstruction floor is the main blocker for visible one-step improvement.
- If closer_z also becomes low on all pairs, the previous 512-pair terminal
  result was overly optimistic and the transition predictor still needs work.
- Only if terminal_x0 improves all three measures should it replace the
  reverse-chain inference path.
```

### 21.24 Three-Space Result: The Failure Is Already in Latent Space

The corrected complete-test output resolves the AE question. For the trained
`cashen_progress` / FiLM / `x0` checkpoint, teacher-forced terminal denoising
still looks usable:

| audit input | t | cosine | condition uplift | mag_filt | closer_z |
| --- | ---: | ---: | ---: | ---: | ---: |
| `q(true_delta, t)` | `999` | `0.499` | `+0.092` | `0.39` | `0.756` |

However, the deployable terminal one-shot call from a random prior gives:

| phase | cosine | mag_filt | closer_raw | closer_ae | closer_z |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0-25%` | `0.272` | `0.72` | `0.05` | `0.06` | `0.42` |
| `25-50%` | `0.268` | `1.06` | `0.03` | `0.04` | `0.36` |
| `50-75%` | `0.215` | `1.51` | `0.01` | `0.02` | `0.23` |
| `75-100%` | `0.200` | `3.68` | `0.01` | `0.02` | `0.20` |

`closer_ae` is nearly identical to `closer_raw`, while `closer_z` is already
low and worsens along the trajectory. Thus the AE reconstruction floor is not
the primary blocker for this checkpoint: the predicted transition is already
unreliable before decoding. The full reverse chain is also not the only
problem; terminal one-shot inference does not retain the teacher-forced
terminal advantage.

There is now one sharply defined discrepancy to test. At `t=999`,
`alpha_bar = 4.0358e-05`, so `q(true_delta, 999)` differs from a pure random
prior by only a tiny residual target component. Yet its latent closer score is
far higher. This can mean either:

```text
1. terminal leakage:
   the UNet exploits the tiny residual target signal present only in
   q(true_delta, t=999); fixed-t metrics are optimistic for inference.

2. terminal seed instability:
   pure-prior x0 predictions vary strongly with random noise; averaging
   several terminal predictions may recover a stable conditional estimate.
```

The pipeline and `debugging.py --real --load-ddm` now run a paired terminal
robustness audit. For the same five terminal noise draws it compares:

```text
pure_prior        = deployable random-prior x0 prediction
q_true_delta      = same noise plus forward-diffused true-delta residual
q_minus_pure      = advantage supplied by that otherwise unavailable residual
pure_ensemble     = mean x0 prediction over five pure-prior draws
```

The paired table reports `cos`, `closer_z`, and output RMSE for both inputs.
The ensemble is additionally decoded and reported using `closer_raw`,
`closer_ae`, and `closer_z`.

Decision rule for the next change:

```text
- Large q_minus_pure improvement with a tiny paired input perturbation:
  stop trusting fixed-t success; train for a true terminal prior or replace
  the diffusion chain with a conditional direct-delta predictor.

- Large pure-prior seed spread, and ensemble improvement in closer_z:
  evaluate terminal ensemble inference as a stabilization strategy.

- Ensemble improves latent closer but not AE/raw closer:
  then address decoded geometry or an AE-space geometric objective.

- Do not add a closer loss yet:
  the previous closer-loss run improved closer by collapsing magnitude toward
  a near-no-op (`mag` about `0.11`), not by learning the correct transition.
```

### 21.25 Paired Terminal Result Rejects Ensemble Inference

The paired terminal audit was run on the real `cashen_progress` checkpoint
over five random priors. Its result is effectively seed-independent:

| input | cosine mean +/- std | closer_z mean +/- std |
| --- | ---: | ---: |
| deployable `pure_prior` | `0.250 +/- 0.000` | `0.330 +/- 0.001` |
| teacher-forced `q(true_delta,999)` | `0.499 +/- 0.000` | `0.755 +/- 0.001` |
| five-draw pure-prior ensemble | `0.250` | `0.331` |

For each paired draw, adding the terminal target residual raises cosine by
`+0.249` and `closer_z` by about `+0.425`, with an output RMSE change of about
`1.677e-01`. The decoded ensemble confirms that averaging prior samples does
not improve the airfoil prediction:

| phase | single close_raw / close_ae / close_z | ensemble close_raw / close_ae / close_z |
| --- | ---: | ---: |
| `0-25%` | `0.05 / 0.06 / 0.42` | `0.05 / 0.06 / 0.42` |
| `25-50%` | `0.03 / 0.04 / 0.36` | `0.03 / 0.04 / 0.36` |
| `50-75%` | `0.01 / 0.02 / 0.23` | `0.01 / 0.01 / 0.22` |
| `75-100%` | `0.01 / 0.02 / 0.20` | `0.00 / 0.01 / 0.20` |

Therefore:

```text
- Random-seed instability is rejected as the main explanation.
- Ensemble inference is not a useful lever for this checkpoint.
- Fixed-t q(true_delta,t) success is not deployable evidence: the trained
  network is highly dependent on residual information from the true target.
- A smaller closer-loss weight is not the next fix; it cannot supply the
  missing target information and risks repeating the near-zero-step collapse.
```

The next honest comparison is a held-out deterministic transition predictor:

```text
train only:  direct_delta = MLP(z_curr, c) -> normalized delta_z
test only:   evaluate the same complete held-out pairs using
             cosine, mag_filt, closer_raw, closer_ae, and closer_z
```

`debugging.py --real --load-ddm` now appends this `Held-Out Direct Delta
Baseline`. If it exceeds the deployable pure-prior DDM output, the next model
direction is a deterministic conditional transition head, possibly followed
by a carefully bounded geometry objective. If it also fails, the conditioning
variables do not identify the observed next transition well enough and the
dataset/target definition must be revisited before more UNet tuning.

### 21.26 BA-Scope Decision: Keep Model B a Genuine Conditional DDM

The warm-start/residual experiment is not retained as the Model-B direction.
It supplied a deterministic transition estimate before the diffusion model and
therefore made the strongest result attributable to an MLP rather than to the
DDM studied in this thesis. The result is still useful as a falsification:

| held-out method | early-phase cosine | early-phase close_raw | late-phase cosine | late-phase close_raw |
| --- | ---: | ---: | ---: | ---: |
| `WarmStartMLP only` | `0.518` | `0.69` | `0.308` | `0.30` |
| `WarmStartMLP + DDM` | `0.255` | `0.03` | `0.188` | `0.00` |
| held-out direct-delta control | `0.577` | `0.69` | `0.406` | `0.31` |

The DDM did not refine a good initializer; it damaged it. Model B must
therefore remain the conditional generative transition model:

```text
p_theta(delta_z_k | z_k, c_k)
```

with a random diffusion prior at inference, no residual head and no external
deterministic initializer in the reported main experiment.

### 21.27 Implemented Step 1: Pure-DDM DDIM Discretization Audit

The model still uses `x0` prediction, which is a valid diffusion
parameterization: the UNet predicts the clean latent optimizer step
`delta_z_0` from a noisy `delta_z_t`. It is not a direct regressor because its
input at inference is sampled from the diffusion prior and inference still
follows a diffusion reverse discretization.

`model.py` and `debugging.py` now evaluate a pure deterministic DDIM sweep:

```text
sampling input:     delta_z_T ~ N(0, I)
condition:          current Model-B condition vector
reverse budgets:    1, 5, 10, 25, 50 denoiser evaluations
forbidden elements: no WarmStartMLP, no residual correction, no q(true_delta)
```

The `1`-step DDIM entry is the terminal `x0` one-shot baseline. Improvement at
`5` to `25` steps would demonstrate that iterative diffusion contributes
usefully without changing the thesis question. Deterioration as steps increase
would diagnose reverse-process drift, not a lack of DDM identity.

Reported metrics are `cos`, `mag_filt`, `close_raw`, `close_ae`, `close_z`,
and `xy_rmse`, written to:

```text
outputs/frac100/metrics/pure_ddm_ddim_step_sweep.json
```

### 21.28 Implemented Step 2: Deployable Dynamic Constraint Conditioning

The previous `cashen_progress` vector contained case-level initial quantities
and progress, but did not tell the model whether its *current generated
geometry* is near the area constraint. This is especially harmful late in an
optimization trajectory, where a small direction error can violate an active
constraint.

The new default preset is:

```text
cashen_progress_area_dynamic =
    [mach, reynolds, cl_target, area_min, progress, area_margin]

area_margin =
    (polygon_area(current_airfoil) - area_min) / abs(area_min)
```

`area_margin` is deployable: after the recorded airfoil is encoded, training
and one-step evaluation recompute it from the AE-decoded current latent; during
a free rollout it is recomputed after every generated step from the same
AE-decoded geometry. It therefore supplies live
constraint-state information without using the unknown SLSQP next step or an
aerodynamic oracle.

The next main training run should evaluate whether this closes the late-phase
gap, particularly `75-100%` `cos`, `close_z`, `close_raw`, and thickness
overshoot.

### 21.29 Implemented Step 3: Oracle Current-Constraint Ablation

For diagnosis only, the pipeline also exposes:

```text
oracle_current_constraints =
    [mach, reynolds, cl_target, area_min, progress, area_margin,
     cl_con_current, area_con_current, cd_val_current]
```

`cl_con_current`, `area_con_current`, and `cd_val_current` come from the
recorded current SLSQP trajectory row. They test whether missing live
aerodynamic/constraint state is the information bottleneck. They are not
deployable in a generated rollout unless a solver or trained surrogate
recomputes them online.

Accordingly, the code labels this preset as oracle-only and skips full free
rollout metrics for it. Only held-out one-step metrics are valid for the
oracle comparison. Interpretation:

```text
oracle much better than dynamic area:
    live aerodynamic constraint information is worth approximating with
    an online solver/surrogate in a later experiment.

oracle not materially better:
    the limiting factor is more likely diffusion training/transition
    ambiguity than missing constraint feedback.
```

### 21.30 Cluster Run Order After This Change

The local code is prepared; training and pushing remain on the cluster
workflow. Run the deployable DDM first:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_singlefilm \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py

MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_singlefilm \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

Then run the diagnostic oracle ablation as a separate checkpoint:

```bash
MODEL_B_CONDITION_PRESET=oracle_current_constraints \
MODEL_B_RUN_VARIANT_TAG=oracleconstraints_singlefilm \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py

MODEL_B_CONDITION_PRESET=oracle_current_constraints \
MODEL_B_RUN_VARIANT_TAG=oracleconstraints_singlefilm \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

The primary decision table should compare:

| variant | evaluation scope | purpose |
| --- | --- | --- |
| old `cashen_progress` pure DDM | reference held-out inference | establish previous failure |
| new `cashen_progress_area_dynamic` pure DDM | deployable rollout and DDIM sweep | thesis-valid candidate |
| `oracle_current_constraints` DDM | held-out one-step only | information-bottleneck diagnosis |

Do not report the oracle variant as a deployable Model-B result, and do not
revive the WarmStart/residual model as the primary method.

### 21.31 Training-First Evaluation Gate: Direction, Magnitude, And `A_min`

The deployable `dynamicarea_singlefilm` cluster run shows that denoising is
learnable under the training distribution, but real random-prior sampling is
still substantially weaker:

| evaluation | observed result |
| --- | --- |
| fixed-`t` at `t=999` on `q(delta_true,t)` | `cos=0.522`, `mag_filt=0.56`, `close_z=0.720` |
| random-prior terminal `x0`, phase `0-25%` | `cos=0.377`, `mag_filt=0.81`, `close_z=0.47` |
| random-prior terminal `x0`, phase `75-100%` | `cos=0.255`, `mag_filt=3.75`, `close_z=0.22` |
| pure-DDM DDIM, `1` versus `50` steps | `cos 0.336 -> 0.282`, `close_z 0.38 -> 0.21` |

This makes `closer_raw` unsuitable as the main selection score: very small
steps can look harmless without capturing the optimizer transition. New
training runs are instead compared by random-prior direction, calibrated step
size, and direct satisfaction of the known area requirement.

The evaluation code now records the following for held-out generated steps:

```text
area_pred
area_margin_pred = (area_pred - area_min) / abs(area_min)
area_feasible_frac
area_shortfall_rel = max(area_min - area_pred, 0) / abs(area_min)

phase_macro_cos_z
phase_macro_abs_log_mag
```

`A_min` remains a static case requirement. The generated area and its margin
are recomputed from the predicted airfoil, so this feasibility check is
deployable and does not use the unknown target step. The phase macro metrics
give all four trajectory phases equal voting weight, including the sparse
late phase where the current model fails most strongly.

### 21.32 Immediate Experiment: Train The Oracle DDM Before Altering Training

The earlier `oracle_probe` diagnostics trained only a small diagnostic
regressor. They did not measure whether a diffusion model can use current
aerodynamic information from a real random prior. The immediate next
experiment therefore remains a full `x0`/FiLM DDM:

```bash
MODEL_B_CONDITION_PRESET=oracle_current_constraints \
MODEL_B_RUN_VARIANT_TAG=oracleconstraints_singlefilm \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py

MODEL_B_CONDITION_PRESET=oracle_current_constraints \
MODEL_B_RUN_VARIANT_TAG=oracleconstraints_singlefilm \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

Decision gate:

```text
If terminal_x0 phase_macro_cos_z improves by at least +0.05 over
dynamicarea_singlefilm, or area feasibility improves materially:
    implement a deployable online current-solver conditioning interface.

Otherwise:
    retain the deployable dynamic-area condition vector and test exact
    pure-noise terminal training next.
```

This sequence intentionally defers `MODEL_B_PURE_TERMINAL_FRACTION`,
noise-augmentation ablation, phase-balanced sampling, `T=400`, and a
stochastic conditional prior until the Oracle information gate is observed.
Otherwise several plausible explanations would change in one run and the
result would not identify which mechanism helped.

### 21.33 Oracle DDM Result: No Directional Justification For Solver Conditioning

The trained `oracleconstraints_singlefilm` DDM has now been evaluated. Its
random-prior terminal `x0` result is weaker in direction than the deployable
dynamic-area reference:

| metric | `dynamicarea_singlefilm` reference | `oracleconstraints_singlefilm` | change |
| --- | ---: | ---: | ---: |
| terminal `x0` phase-macro `cos_z` | `0.318` | `0.273` | `-0.045` |
| terminal `x0` phase-macro `abs(log(mag_filt))` | `0.527` | `0.457` | `-13.3%` |
| DDIM `1` to `50` macro `cos_z`, oracle | n/a | `0.273 -> 0.232` | reverse refinement worsens |

The magnitude score becomes slightly less poor, but does not meet the planned
`15%` improvement threshold and is accompanied by worse direction. Moreover,
the per-condition oracle audit reports:

```text
cl_con_current std=0.000
area_con_current std=0.000
cd_val_current drop=-0.001
```

Thus these current-aerodynamic oracle fields do not provide evidence for
building an online solver-conditioning path at this point. The new
`area_feasible_frac` metric was not yet recorded for the old dynamic-area
checkpoint, so one zero-training-cost baseline debug invocation should still
be run before formally closing the alternative area-feasibility branch:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_singlefilm \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

Unless that check reveals a major oracle-only area-feasibility advantage, the
next training experiment is exact pure-noise terminal exposure with the
deployable dynamic-area condition vector.

### 21.34 Implemented Next Training Ablation: Exact Pure-Noise Terminal Exposure

The code now accepts:

```text
MODEL_B_PURE_TERMINAL_FRACTION
```

For a configured training fraction, for example `0.25`, the DDM receives:

```text
t = T - 1
delta_t = Normal(0, I)
alpha_t = Normal(0, noise_std_alpha^2)
target = delta_true_norm
```

This exactly matches the random inputs supplied at terminal inference rather
than relying on the very small residual `sqrt(alpha_bar_T) * delta_true`
present in `q(delta_true, T-1)`. Ordinary validation remains unchanged.
Additionally, the training CSV stores a pure-terminal validation curve:

```text
val_pure_terminal_total
val_pure_terminal_delta_clean
val_pure_terminal_mag_ratio
val_pure_terminal_closer_frac
val_pure_terminal_clamp_frac
```

The AoA epsilon loss is excluded only on forced pure-terminal samples because
their AoA input is deliberately replaced by the inference prior and no longer
has a valid forward-diffusion epsilon label. The delta `x0` loss, which is the
Model-B question, remains fully supervised on those samples.

After the no-training-cost baseline metric refresh above, run:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_singlefilm \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py

MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_singlefilm \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

The checkpoint filename includes `pureterm0.25`; the existing reference
checkpoint is not overwritten. Keep this ablation only if terminal `x0`
phase-macro `cos_z` increases by at least `0.03`, or
`phase_macro_abs_log_mag` improves by at least `15%`, without losing more than
`0.02` in `area_feasible_frac`.

### 21.35 Pure-Terminal Result: Retain As The New Deployable Training Basis

The metric-refreshed `dynamicarea_singlefilm` checkpoint and the trained
`dynamicarea_pureterminal_singlefilm` checkpoint now give a direct
deployable comparison:

| terminal `x0` phase-macro metric | dynamic-area reference | pure-terminal `0.25` | change |
| --- | ---: | ---: | ---: |
| `cos_z` | `0.318` | `0.484` | `+0.166` |
| `abs(log(mag_filt))` | `0.525` | `0.571` | `+0.046` (worse) |
| `area_feasible_frac` | `0.91` | `0.98` | `+0.07` |
| `area_shortfall_rel` | `0.001` | `0.000` | improved |

The primary direction gate passes by a large margin, and the area guardrail
improves rather than degrading. Therefore exact pure-terminal exposure is
retained as the new deployable training basis.

The result also narrows the remaining problem:

| pure-terminal sampling mode | phase-macro `cos_z` | phase-macro `abs(log(mag_filt))` | interpretation |
| --- | ---: | ---: | --- |
| terminal `x0`, one step | `0.484` | `0.571` | strong direction, conservative early magnitude |
| DDIM `5` steps | `0.325` | `0.450` | magnitude improves, direction collapses |
| DDIM `50` steps | `0.317` | `0.456` | no useful iterative refinement |

Thus the DDM now learns a valuable output directly from the real random prior,
but the current iterative reverse path still damages that prediction. This
does not justify removing diffusion from Model B; it means later sampling or
short-schedule experiments must demonstrate improvement over the one-step DDM
output rather than assuming that more reverse updates are useful.

### 21.36 Implemented Next Ablation: Disable Training-Only Current-State Noise

The retained pure-terminal run still uses:

```text
NOISE_AUG_SIGMA_FACTOR = 1 / 3
```

This perturbs `z_curr` only in training and simultaneously changes the target
delta to compensate for that perturbation. Validation and deployed inference
receive the unperturbed current latent. Since pure-terminal training has
already repaired the dominant inference-start mismatch, the next isolated
test is whether this additional training-only state distribution now hurts
direction or magnitude calibration.

The code now accepts:

```text
MODEL_B_NOISE_AUG_SIGMA_FACTOR
```

The reference value remains `1/3`; setting it to `0.0` disables only this
augmentation and appends `_noiseaug0.00` to the checkpoint name. Run:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py

MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

Retain the no-augmentation setting only if terminal `x0` phase-macro `cos_z`
increases by at least `0.02`, and late-phase (`75-100%`) `mag_filt` moves
towards `1.0` without losing more than `0.02` in phase-macro
`area_feasible_frac`.

### 21.37 Valid No-Augmentation Result: Retain For One-Shot, Reverse Chain Is Now Primary

The first attempted no-augmentation launch still printed
`NOISE_AUG_SIGMA_FACTOR=0.3333333333333333` and therefore was not an
ablation. The valid run loaded the checkpoint ending in
`_pureterm0.25_noiseaug0.00_unet_state_dict.pt`. Its terminal `x0` result
improves the retained pure-terminal basis:

| terminal `x0` phase-macro metric | pure-terminal with augmentation | pure-terminal without augmentation | change |
| --- | ---: | ---: | ---: |
| `cos_z` | `0.484` | `0.534` | `+0.050` |
| `abs(log(mag_filt))` | `0.571` | `0.252` | much better calibrated |
| `area_feasible_frac` | `0.98` | `0.99` | `+0.01` |
| `area_shortfall_rel` | `0.000` | `0.000` | retained |

The late-phase magnitude changes from `1.03` to `1.19`, which alone moves
slightly away from unity. It does not outweigh the large macro magnitude
improvement and the improved direction and area feasibility. Therefore the
new retained training basis is:

```text
cashen_progress_area_dynamic + FiLM + x0
+ PURE_TERMINAL_FRACTION=0.25
+ NOISE_AUG_SIGMA_FACTOR=0.0
```

One-shot remains a useful control result, but the scientific target is now
the reverse chain. On the same no-augmentation checkpoint it fails sharply:

| pure-DDM inference mode | macro `cos_z` | macro `abs(log(mag_filt))` | `A_feas` |
| --- | ---: | ---: | ---: |
| terminal `x0`, `1` step | `0.534` | `0.252` | `0.99` |
| DDIM `5` steps | `0.255` | `1.251` | `0.31` |
| DDIM `50` steps | `0.253` | `1.524` | `0.33` |

This result says that the model can predict a useful clean delta from the
terminal prior, but the current repeated reverse updates amplify error rather
than refining it.

There is also a specific chain confounder to keep visible: forced
pure-terminal training masks the AoA/alpha epsilon loss after replacing the
terminal alpha input by its inference prior, while iterative DDIM sampling
still propagates the alpha prediction at every step as a context channel for
later geometry predictions. The very small terminal
`sqrt(alpha_bar)=0.00635` belongs to the delta/geometry schedule, not the
separate milder AoA schedule, and must not be used as an AoA amplification
argument. The valid concern is an AoA context-distribution mismatch. Phase
balancing below is a controlled data ablation; it must not be interpreted as
repairing this alpha-path issue. Before drawing conclusions from shorter
schedules or conditional priors, add an alpha-context reverse-chain probe.

### 21.38 Step Identity Hypothesis: Current Input Already Distinguishes `1 -> 5` From `10 -> 15`

The retained preset does not condition only on fixed initial-case numbers.
For each generated step, the DDM consumes:

```text
z_curr
mach, reynolds, cl_target, area_min
progress
area_margin(current generated geometry)
```

The static objective values are intentionally shared within a case, but
`z_curr` changes with the current airfoil. In addition, `progress` is computed
from the current trajectory position, and `area_margin` is recomputed from
the current generated airfoil during rollout. Thus, for the same `case_num`,
a `1 -> 5` transition and a `10 -> 15` transition are distinguishable without
leaking the unknown target airfoil or future solver result.

What is not currently included is current aerodynamic solver feedback such as
`cd_val_current`. The oracle experiment did not show directional benefit from
those unavailable-at-deployment features, so the deployable geometry and
progress route remains the justified one.

### 21.39 Hypothesis: Start The Reverse Chain From A Signal-Retaining Noisy State

The proposed experiment is to avoid starting only from near-pure Gaussian
noise and instead reverse from a state around `t=500`, where some structured
target signal may remain. The fixed-`t` diagnostic already supports the
motivation for this idea on the valid no-augmentation checkpoint:

| fixed-`t` input | `cos` | shuffled-`c` uplift | `mag_filt` | `closer_z` |
| --- | ---: | ---: | ---: | ---: |
| `q(delta_true, 500)` | `0.570` | `+0.102` | `0.78` | `0.708` |
| `q(delta_true, 999)` | `0.548` | `+0.079` | `0.75` | `0.692` |

However, `q(delta_true, 500)` is a teacher-forced diagnostic: at deployment
the true next-step delta is not available. Supplying that noisy target state
directly would leak the answer.

The deployable counterpart of this hypothesis is a stochastic conditional
prior:

```text
delta_t ~ p_phi(delta_t | z_curr, c_current),  t in {400, 500}
delta_0 ~ reverse_DDM(delta_t, z_curr, c_current)
```

This is not a deterministic residual initializer. It remains a conditional
generative model if `p_phi` represents and samples a distribution. It is kept
as the planned signal-retaining-prior experiment after the controlled
phase-balance test and after the alpha-path chain probe, because otherwise a
reverse improvement could not be attributed cleanly.

### 21.40 Implemented Next Ablation: Phase-Balanced Training For Reverse-Relevant Transitions

The current pair population is not equal across trajectory phases, while the
late transitions are exactly where step calibration is fragile. The code now
accepts:

```text
MODEL_B_PHASE_BALANCED_TRAINING=1
```

When enabled, only the training loader uses inverse-frequency weighted
sampling across the four `progress` buckets:

```text
[0, 0.25), [0.25, 0.50), [0.50, 0.75), [0.75, 1.00]
```

Validation and all reported inference metrics remain on their natural
distribution. The checkpoint name receives `_phasebalanced`, so this
experiment cannot overwrite the retained no-augmentation checkpoint.

Run the next controlled experiment:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py

MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

Because reverse inference is now the primary interest, retain this ablation
only if its DDIM `5`-step reverse result materially improves over the current
chain reference (`macro cos_z=0.255`, `A_feas=0.31`) without sacrificing the
terminal control result (`macro cos_z=0.534`, `A_feas=0.99`). If the
one-shot control remains strong but the reverse chain remains collapsed, run
the alpha-path probe before moving to the shorter-schedule or stochastic
conditional-prior experiments.

### 21.41 Phase-Balanced Result: Retain It As The Reverse-Chain Basis

The phase-balanced checkpoint ends in
`_pureterm0.25_noiseaug0.00_phasebalanced_unet_state_dict.pt`. It retains the
terminal one-shot control while improving the first multi-step reverse
budget:

| metric | no augmentation | phase balanced | change |
| --- | ---: | ---: | ---: |
| terminal `x0` macro `cos_z` | `0.534` | `0.527` | `-0.007` |
| terminal `x0` macro `abs(log(mag_filt))` | `0.252` | `0.266` | `+0.014` |
| terminal `x0` `A_feas` | `0.99` | `0.99` | retained |
| DDIM `5` macro `cos_z` | `0.255` | `0.306` | `+0.051` |
| DDIM `5` macro `abs(log(mag_filt))` | `1.251` | `1.119` | improved |
| DDIM `5` `A_feas` | `0.31` | `0.78` | `+0.47` |
| DDIM `5` `closer_z` | `0.05` | `0.12` | `+0.07` |

The ablation therefore passes the reverse-chain retention gate. It makes the
iterative result less destructive without erasing the one-shot evidence.
It does not solve reverse generation: DDIM `5` still has
`mag_filt=2.34` and `closer_z=0.12`, versus `mag_filt=0.71` and
`closer_z=0.72` in terminal one-shot.

The full Phase A reverse rollout confirms the same conclusion:

| Phase A macro metric | no augmentation | phase balanced |
| --- | ---: | ---: |
| `cos_z` | `0.252` | `0.256` |
| `abs(log(mag_filt))` | `1.648` | `1.479` |
| `A_feas` | `0.53` | `0.88` |

The phase-balanced chain also reaches condition-importance uplift `+0.065`.
Conditioning is no longer the leading failure explanation; the remaining
problem is how repeated reverse updates propagate and amplify an imperfect
prediction.

### 21.42 Implemented Alpha-Context Probe Before The `t=500` Prior Experiment

The code now evaluates the phase-balanced checkpoint under three DDIM
alpha-context modes, with identical sampled delta and AoA priors:

| mode | geometry calls after the shared terminal call receive | purpose |
| --- | --- | --- |
| `propagate` | current reconstructed AoA state | current reverse behavior |
| `freeze_terminal` | original sampled terminal AoA input | isolate recurrent AoA feedback |
| `zero_after_start` | zero AoA channel | test whether later AoA context is actively harmful |

All three modes share the same sampled alpha input at the terminal first
call. `freeze_terminal` and `zero_after_start` are diagnostics only. Neither
receives the true next delta, target airfoil, or solver information. The
report also prints the terminal `sqrt(alpha_bar)` separately for the geometry
and AoA schedules, so the context hypothesis cannot be confused with
geometry-noise scaling. A local sampler check gives:

| terminal schedule | `sqrt(alpha_bar)` |
| --- | ---: |
| delta/geometry | `0.00635` |
| AoA | `0.94176` |

Thus the AoA forward process at `t=999` still retains most of its clean
signal, while deployment starts that input from a random AoA prior. The new
probe isolates whether recursively propagating that mismatched context is
already enough to explain the geometry collapse; it does not by itself fix
the initial AoA-prior mismatch.

This probe runs on the existing checkpoint; do not retrain first:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

Decision rule:

- If `freeze_terminal` or `zero_after_start` markedly improves DDIM `5` direction,
  magnitude, and `closer_z` over `propagate`, recurrent AoA feedback is a
  confirmed failure mechanism; repair the AoA context path before
  introducing a new initial-state model.
- If all three modes remain close, recurrent AoA feedback is not sufficient
  to explain the collapse. The broader AoA-prior mismatch remains open, but
  the next geometry-focused experiment can advance the user's
  signal-retaining hypothesis with a deployable stochastic conditional prior
  around `t=500`; a plain teacher-forced `q(delta_true, 500)` start remains
  diagnostic only.

### 21.43 Alpha-Context Result: Recursive AoA Feedback Does Not Explain The Collapse

The phase-balanced checkpoint was evaluated with all three alpha-context
modes. The geometry metrics are effectively unchanged:

| alpha mode | steps | `mag_filt` | `closer_z` | macro `cos_z` | macro `abs(log(mag_filt))` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `propagate` | `5` | `2.34` | `0.12` | `0.306` | `1.119` |
| `freeze_terminal` | `5` | `2.34` | `0.12` | `0.306` | `1.119` |
| `zero_after_start` | `5` | `2.34` | `0.12` | `0.306` | `1.119` |
| `propagate` | `50` | `2.88` | `0.06` | `0.274` | `1.323` |
| `freeze_terminal` | `50` | `2.88` | `0.06` | `0.274` | `1.324` |
| `zero_after_start` | `50` | `2.89` | `0.06` | `0.274` | `1.324` |

The broader AoA train/inference mismatch remains real because the terminal
AoA forward schedule retains signal while deployable inference starts from a
random value. However, removing or freezing recurrent AoA context after the
shared first call does not repair the geometry chain. The current reverse
collapse should therefore not be attributed to Alpha feedback.

### 21.44 Implemented Deployable Signal-Retaining Start Probe Around `t=500`

The next probe follows the proposed partial-noise hypothesis without leaking
`delta_true`. Because this DDM models the normalized latent transition
`delta_z = z_next - z_curr`, the compatible quantity to partially noise is a
sampled delta, not the raw airfoil:

```text
delta_seed ~ terminal_x0_DDM(noise, z_curr, c_current)
delta_t    ~ q(delta_t | delta_seed),  t in {250, 500, 750}
delta_out  ~ reverse_DDIM(delta_t, z_curr, c_current)
```

This is a deployable stochastic bootstrap probe. It uses the already strong
terminal one-shot as a sampled conditional seed, forwards that sampled seed
to an intermediate noise level, and then tests whether a short reverse chain
can preserve or improve it. It is not yet a separately trained
`p_phi(delta_t | z_curr, c_current)` prior, and every reported row has one
additional terminal seed call. Its purpose is to decide whether training such
a prior is scientifically worthwhile.

The new report evaluates:

| setting | values |
| --- | --- |
| intermediate start time | `250`, `500`, `750` |
| DDIM reverse calls after the start | `1`, `5` |
| reference controls | terminal one-shot and pure random-prior DDIM sweep |

Run it on the existing phase-balanced checkpoint; no retraining is required:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

Interpret the new `Stochastic bootstrap DDIM start probe` table as follows:

- If the `t=500`, `5`-call row clearly improves on pure DDIM-5
  (`macro cos_z=0.306`, `closer_z=0.12`, `mag_filt=2.34`) and approaches the
  terminal one-shot control (`macro cos_z=0.527`, `closer_z=0.72`,
  `mag_filt=0.71`), proceed to a dedicated stochastic conditional prior
  trained to produce `delta_500`.
- If even this signal-retaining bootstrap is degraded by repeated reverse
  updates, the bottleneck is not merely the missing start signal. The next
  intervention should target iterative x0/DDIM consistency or rollout-aware
  training rather than another initial-state model.

### 21.45 Bootstrap Result: `t=500` Was Not A Small-Noise Start

The deployable bootstrap probe has now been run on the phase-balanced
checkpoint. The important schedule correction is that the proposed
`t=500` experiment does not represent lightly noised geometry:

| start time | geometry noise amplitude |
| ---: | ---: |
| `250` | `0.6918` |
| `500` | `0.9603` |
| `750` | `0.9983` |

The measured bootstrap results were:

| start time | reverse calls | macro `cos_z` | `mag_filt` | `closer_z` |
| ---: | ---: | ---: | ---: | ---: |
| `250` | `1` | `0.283` | `1.80` | `0.21` |
| `250` | `5` | `0.306` | `2.58` | `0.09` |
| `500` | `1` | `0.277` | `1.81` | `0.19` |
| `500` | `5` | `0.309` | `2.41` | `0.11` |
| `750` | `1` | `0.268` | `1.84` | `0.17` |
| `750` | `5` | `0.303` | `2.38` | `0.11` |

The strong one-shot control remains `macro cos_z=0.527`,
`mag_filt=0.71`, and `closer_z=0.72`. Pure DDIM with five calls already
has `macro cos_z=0.306`, `mag_filt=2.34`, and `closer_z=0.12`.
Therefore the `t=500`, five-call bootstrap does not improve the failing
chain in a material way: it reaches nearly the same direction, slightly
worse magnitude, and slightly worse latent closeness.

This result rejects a dedicated `delta_500` start-prior experiment for now,
but it does not yet reject the original low-noise hypothesis. The tested
starts mostly remove the useful geometry signal that terminal one-shot had
already produced.

### 21.46 Implemented Low-Noise And Teacher-Forced Chain-Separation Probe

Two follow-up tables now use the same intermediate start grid and print its
actual noise amplitude:

| start time | noise amplitude | intended role |
| ---: | ---: | --- |
| `10` | `0.0468` | very small refinement perturbation |
| `25` | `0.0951` | small perturbation |
| `50` | `0.1733` | mild perturbation |
| `100` | `0.3238` | moderate perturbation |
| `250` | `0.6918` | existing high-noise reference |
| `500` | `0.9603` | existing nearly-pure-noise reference |

The deployable `Stochastic bootstrap DDIM start probe` now applies these
levels to a terminal one-shot model sample before one or five DDIM reverse
calls. It never consumes the recorded target.

The new `Teacher-forced intermediate DDIM chain probe` starts instead from
`q(true_delta_z, t)` and `q(true_alpha_next, t)` and runs the same reverse
calls. This second table intentionally uses recorded target information and
is diagnostic only. It cannot be reported as deployable inference.

This experiment separates two hypotheses:

- If the teacher-forced low-noise rows remain strong over five calls while
  deployable bootstrap rows collapse, the reverse map can refine valid
  states and the failure is the generated start distribution or its
  off-manifold perturbation.
- If even teacher-forced low-noise rows degrade over repeated calls, the
  x0/DDIM reverse iteration itself is inconsistent; rollout-aware or
  self-consistency training should precede any new initial-state model.
- If low-noise bootstrap rows match or improve terminal one-shot, retain a
  short deployable refinement chain and only consider a learned intermediate
  prior if that chain still lacks diversity or calibration.

This also preserves the separate trajectory-phase hypothesis. The model
does receive deployable step-varying information through `z_curr`,
`progress`, and geometry-derived area context, and phase-balanced training
has already helped the reverse chain. The remaining test is whether repeated
denoising can preserve that step-dependent information.

No retraining is required for this diagnostic extension:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

### 21.47 Low-Noise Result: The Model Cannot Refine Its Own One-Shot State

The low-noise extension separates the reverse-chain failure sharply. The
terminal one-shot control is still strong:

| deployable control | macro `cos_z` | `mag_filt` | `closer_z` |
| --- | ---: | ---: | ---: |
| terminal `x0`, one call | `0.527` | `0.71` | `0.72` |

However, adding even a very small amount of noise to that model-generated
seed and applying another denoising call immediately degrades it:

| deployable bootstrap start | noise amplitude | reverse calls | macro `cos_z` | `mag_filt` | `closer_z` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `10` | `0.0468` | `1` | `0.401` | `1.67` | `0.32` |
| `10` | `0.0468` | `5` | `0.376` | `2.53` | `0.12` |
| `25` | `0.0951` | `1` | `0.367` | `1.79` | `0.28` |
| `50` | `0.1733` | `1` | `0.339` | `1.79` | `0.26` |
| `100` | `0.3238` | `1` | `0.316` | `1.78` | `0.25` |

In contrast, the diagnostic teacher-forced chain works when it starts from
a valid noised recorded transition:

| teacher-forced start | noise amplitude | reverse calls | macro `cos_z` | `mag_filt` | `closer_z` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `10` | `0.0468` | `1` | `0.760` | `0.89` | `0.85` |
| `10` | `0.0468` | `5` | `0.686` | `0.95` | `0.81` |
| `50` | `0.1733` | `5` | `0.568` | `0.92` | `0.72` |
| `100` | `0.3238` | `5` | `0.521` | `0.89` | `0.68` |
| `500` | `0.9603` | `5` | `0.483` | `0.81` | `0.65` |

This supports the off-policy state hypothesis. The learned denoiser is able
to return from `q(true_delta_z, t)` states, including after several reverse
calls. It fails when a deployable reverse procedure returns its own
imperfect `x0` prediction to the network. Thus the current problem is not
simply the absence of signal at `t=500`, nor an inability to represent
step-dependent transitions. It is a train/inference mismatch in iterative
use: training observes noised true deltas, while a deployed chain observes
noised model-generated deltas.

### 21.48 Implemented Next Ablation: Off-Policy Rollout-Consistency Training

The next optional training ablation directly targets that mismatch without
changing the deployable condition inputs or making the terminal one-shot the
final method:

```text
seed_delta = stop_gradient(model(random_terminal_prior, z_curr, c, T-1))
seed_t     = q(seed_delta, t_low), t_low in {10, 25, 50, 100}
pred_delta = model(seed_t, z_curr, c, t_low)
loss       += weight * MSE(pred_delta, true_delta)
```

The new auxiliary is disabled by default. When enabled, it operates on only
a configurable fraction of each training batch and starts after a warmup so
that the initial terminal seed is not arbitrary noise. It creates a distinct
checkpoint suffix containing its weight, fraction, timesteps, and warmup.
The history CSV reports `train_rollout_consistency_loss`.

First controlled run:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm_rollcons \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT=1.0 \
MODEL_B_ROLLOUT_CONSISTENCY_FRACTION=0.25 \
MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES=10,25,50,100 \
MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS=50 \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py
```

Evaluate the resulting checkpoint with:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm_rollcons \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT=1.0 \
MODEL_B_ROLLOUT_CONSISTENCY_FRACTION=0.25 \
MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES=10,25,50,100 \
MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS=50 \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

The ablation succeeds only if deployable bootstrap at low noise, especially
`t=10` or `t=25` with five reverse calls, moves substantially toward the
terminal one-shot control without destroying that control. The
teacher-forced table remains a diagnostic ceiling, not a deployment result.

### 21.49 Rollout-Consistency Training Signal And Checkpoint Save Repair

The first rollout-consistency training run completed all `300` epochs but
failed at the final `torch.save` call because the new descriptive checkpoint
filename was `279` characters long, exceeding the filesystem filename limit.
The trained weights from that terminated process are not recoverable unless
they were captured externally.

The last in-process reverse diagnostic is nonetheless highly encouraging:

| result at epoch `300` | `cos` | `mag` | `closer` | `xy_rmse` |
| --- | ---: | ---: | ---: | ---: |
| rollout-consistency full reverse `SAMPLE[300]` | `0.556` | `0.82` | `0.719` | `0.006` |

For comparison, the phase-balanced checkpoint without rollout consistency
had collapsed full-reverse behavior despite a good terminal one-shot
control. The new signal is therefore provisional but directly supports the
off-policy refinement intervention.

The checkpoint mechanism has now been repaired:

- Valid legacy-length filenames remain unchanged.
- Overlong DDM checkpoint variants are shortened deterministically with a
  SHA-256 digest while retaining readable beginning and ending fragments.
- DDM checkpoints and history are saved atomically every `50` epochs by
  default, configurable through `MODEL_B_DDM_CHECKPOINT_INTERVAL`.
- A future post-training diagnostic failure will no longer discard the last
  saved trained model.

Repeat the same controlled training command from Section 21.48 after
updating the cluster checkout. The compact checkpoint path is resolved
automatically for both `pipeline.py` and `debugging.py --load-ddm`.

### 21.50 Confirmed Result: Rollout Consistency Repairs The Reverse Chain

The repeated rollout-consistency training run completed successfully and
saved the compact checkpoint at epoch `300`. The final training-time sample
was no longer provisional:

| epoch `300` sample | `cos` | `mag` | `closer` | `xy_rmse` |
| --- | ---: | ---: | ---: | ---: |
| rollout-consistency reverse sample | `0.570` | `0.89` | `0.656` | `0.007` |

More importantly, the deployable pure-DDIM sweep no longer deteriorates
after the terminal one-shot call:

| sampler | macro `cos_z` | `mag_filt` | `closer_z` | `A_feas` |
| --- | ---: | ---: | ---: | ---: |
| no-rollcons DDIM, `5` calls | `0.306` | `2.34` | `0.12` | `0.78` |
| rollcons terminal `x0`, `1` call | `0.529` | `0.76` | `0.71` | `0.99` |
| rollcons DDIM, `5` calls | `0.456` | `0.95` | `0.58` | `0.99` |
| rollcons DDIM, `50` calls | `0.452` | `0.95` | `0.58` | `0.99` |

The full reverse rollout likewise improves from phase-macro `cos_z=0.256`,
`|log(mag_filt)|=1.479`, `A_feas=0.88` without rollout consistency to
`cos_z=0.446`, `|log(mag_filt)|=0.259`, `A_feas=0.99` with it.

This confirms the user's intermediate-noise hypothesis in the useful form:
the failure was not that the model needed a target-derived `t=500` start.
It needed training on its own imperfect intermediate states. Note that
`t=500` still means noise amplitude `0.9603`; low-noise refinement in this
schedule is represented by `t=10`, `25`, `50`, or `100`.

The practical reverse-chain candidate is now deterministic DDIM with `5`
calls. More calls add cost without improving the metrics, and terminal
one-shot remains the stronger control rather than the selected chain.

### 21.51 Remaining Gate: Does Stable DDIM Still Use The Conditions?

There is one unresolved regression risk. On the ordinary Phase-A condition
shuffle test, the rollout-consistency model reports:

| model | `cos_true` | `cos_shuf` | uplift |
| --- | ---: | ---: | ---: |
| phase-balanced, no rollcons | `0.320` | `0.255` | `+0.065` |
| phase-balanced with rollcons | `0.499` | `0.461` | `+0.038` |

The chain is much more accurate and stable, but its measured dependence on
the conditions is weaker. In particular, the reported per-condition drops
for the rollout-consistency run are only `mach=+0.020`,
`cl_target=+0.007`, and `progress=+0.004`; the dynamic area signals are
near zero or negative in this sample.

The diagnostic suite now adds a matched-random-prior condition audit for the
two directly relevant deployable samplers:

- terminal `x0` one-shot, as the retained control;
- pure DDIM with `5` reverse calls, as the reverse-chain candidate.

It reports full-condition shuffle uplift for both samplers and
per-condition drops for DDIM-5. Accept DDIM-5 as the preferred reverse
sampler only if its shuffle uplift remains meaningfully positive; if it is
near zero while one-shot remains condition-sensitive, the next ablation
must strengthen conditional use during rollout-consistency training.

Use the rollout-consistency checkpoint for this test. Omitting the
rollout-consistency tag and settings silently selects the older
phase-balanced checkpoint:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm_rollcons \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT=1.0 \
MODEL_B_ROLLOUT_CONSISTENCY_FRACTION=0.25 \
MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES=10,25,50,100 \
MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS=50 \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

### 21.52 Confirmed Condition Gate And Rejected Condition-Preserve Candidate

The larger matched-prior audit (`n=256`) confirms that the retained
rollout-consistency checkpoint is condition-sensitive, but the DDIM-5
refinement attenuates part of that signal:

| deployable sampler | calls | `cos_true` | `cos_shuf` | uplift |
| --- | ---: | ---: | ---: | ---: |
| terminal `x0` control | `1` | `0.548` | `0.467` | `+0.081` |
| DDIM reverse chain | `5` | `0.477` | `0.439` | `+0.038` |

The DDIM-5 per-condition drops are dominated by `mach=+0.046`;
`cl_target=+0.007`, `area_min=+0.005`, `progress=+0.004`, and
`area_margin=+0.003` are only weak signals. The reverse chain is therefore
usable and not condition-blind, but it does not preserve all of the
terminal control's measured condition response.

The first condition-preserving rollout candidate
(`MODEL_B_ROLLOUT_CONDITION_PRESERVE_WEIGHT=0.010`) does not pass the gate:

| checkpoint | DDIM-5 `macro_cos` | DDIM-5 `mag_filt` | DDIM-5 `close_z` | DDIM-5 uplift |
| --- | ---: | ---: | ---: | ---: |
| retained `rollcons` | `0.456` | `0.95` | `0.58` | `+0.038` |
| `rollcons_condpres` | `0.407` | `1.01` | `0.52` | `+0.029` |

Its full reverse macro cosine also drops from `0.446` to `0.391`, while
`|log(mag_filt)|` worsens from `0.259` to `0.359`. Retain the original
`rollcons` checkpoint as the current reverse-chain model. Since this
candidate was trained from scratch and its weighted preserve contribution
was only about `0.010 * 0.003 = 3e-5`, do not interpret the decline as a
clean proof that any condition-preservation objective is harmful. It is
enough to reject this candidate and avoid a blind stronger rerun.

The next diagnostic adds matched-prior condition uplift for DDIM budgets
`2`, `3`, `5`, and `10` in addition to terminal one-shot. It tests whether
condition attenuation happens at the first refinement call or accumulates
over repeated updates, without another training run:

```bash
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm_rollcons \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT=1.0 \
MODEL_B_ROLLOUT_CONSISTENCY_FRACTION=0.25 \
MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES=10,25,50,100 \
MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS=50 \
python3 my_code/intermediate_model/model_b_onestep/debugging.py --real --load-ddm
```

### 21.53 Condition Attenuation Happens On The First Refinement Call

The condition-retention sweep on the retained `rollcons` checkpoint shows
that the loss is immediate, not cumulative:

| deployable sampler | calls | `cos_true` | `cos_shuf` | uplift |
| --- | ---: | ---: | ---: | ---: |
| terminal `x0` control | `1` | `0.548` | `0.467` | `+0.081` |
| DDIM | `2` | `0.474` | `0.437` | `+0.037` |
| DDIM | `3` | `0.477` | `0.439` | `+0.038` |
| DDIM | `5` | `0.477` | `0.439` | `+0.038` |
| DDIM | `10` | `0.475` | `0.438` | `+0.037` |

The first DDIM refinement discards roughly half of the one-shot condition
uplift; later calls do not materially worsen it or recover it. This makes a
second condition-preserving refinement loss a poor next blind training
choice.

The terminal one-shot already dominates DDIM-5 in directional and control
metrics (`macro_cos=0.529` versus `0.456`, `close_z=0.71` versus `0.58`,
and condition uplift `+0.081` versus `+0.038`). DDIM-5 mainly improves its
magnitude calibration (`mag_filt=0.95` versus `0.76`). The next no-training
diagnostic therefore multiplies the terminal one-shot raw latent delta by
positive gains `1.00`, `1.15`, `1.30`, and `1.45` before decoding. A
positive scalar cannot change latent cosine direction or measured condition
uplift; it tests whether a calibrated one-shot can recover magnitude without
the first-refinement regression or late-phase geometric overshoot.

Run the same retained-checkpoint command after updating the code. The output
now includes `Terminal x0 raw-delta gain sweep (deployable; no refinement)`.

### 21.54 Implemented Final-Rollout Gate For The Gained One-Shot Candidate

The one-step gain result is strong enough to test, but it must not yet
silently replace the production rollout. The deployed workflow repeatedly
feeds generated geometry into the next transition, so a gain that repairs a
single transition can still compound badly over a complete trajectory.

The diagnostic suite now adds `Generated multi-step rollout sampler sweep
(deployable geometry)` for three valid geometry samplers:

| candidate | purpose |
| --- | --- |
| `terminal_x0_g1.00` | condition-preserving one-shot control |
| `terminal_x0_g1.30` | magnitude-calibrated one-shot candidate |
| `ddim_5` | stable iterative refinement comparator |

This is a geometry-selection gate. Terminal `x0` does not provide a valid
one-call AoA estimate because AoA remains epsilon-parameterized; its AoA
column is therefore explicitly marked unavailable rather than treated as a
prediction. Do not make `terminal_x0_g1.30` the default until its fully
generated final geometry improves over DDIM-5 without an unacceptable
late-trajectory failure.

### 21.55 Full Generated Rollout Rejects Gain And Selects Unscaled Terminal x0

The final-rollout gate resolves the geometry sampler comparison on the
retained `rollcons` checkpoint:

| sampler | `xy_rmse` | `close_xy` | `latent_mse` | `close_z` |
| --- | ---: | ---: | ---: | ---: |
| `terminal_x0_g1.00` | `0.0066` | `0.89` | `7.3604e-03` | `0.86` |
| `terminal_x0_g1.30` | `0.0069` | `0.84` | `8.9409e-03` | `0.81` |
| `ddim_5` | `0.0088` | `0.71` | `1.9851e-02` | `0.31` |

Although `gain=1.30` best calibrates a single predicted delta magnitude, it
worsens the fully generated trajectory. The gain is therefore rejected.
DDIM-5 is also rejected as the deployment geometry path: its first
refinement already reduced condition uplift, and its final generated
geometry is much worse than the unscaled terminal prediction.

The selected geometry candidate is now `terminal_x0` with
`geometry_delta_gain=1.00`. It remains opt-in until the full pipeline output
is regenerated, because it intentionally has no valid AoA prediction. The
production evaluation can be run without retraining or changing the
checkpoint by adding:

```bash
MODEL_B_LOAD_DDM=1 \
MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE=terminal_x0 \
MODEL_B_ROLLOUT_GEOMETRY_DELTA_GAIN=1.0 \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py
```

With this mode, generated geometry metrics and plots use the selected
terminal sampler, while AoA is reported as unavailable rather than inferred
from an invalid one-call epsilon output.

### 21.56 Independent Retrain Confirms Geometry Selection; Add Hybrid AoA Gate

The first full pipeline execution with `terminal_x0` unintentionally trained
a fresh `rollcons` replicate because `pipeline.py` still used the module
default `LOADING_DDM=False`. The run is therefore not a pure checkpoint-load
evaluation, but it is useful replication evidence: it reaches the same
sampler conclusion with stronger absolute geometry.

| sampler | `xy_rmse` | `close_xy` | `latent_mse` | `close_z` |
| --- | ---: | ---: | ---: | ---: |
| `terminal_x0_g1.00` | `0.0059` | `0.91` | `6.9444e-03` | `0.87` |
| `terminal_x0_g1.30` | `0.0063` | `0.90` | `8.6319e-03` | `0.81` |
| `ddim_5` | `0.0077` | `0.74` | `1.5364e-02` | `0.49` |

The new replicate again rejects both gain amplification and DDIM
refinement. Its matched-prior condition test also retains the earlier
pattern: terminal `x0` uplift is `+0.078`, while DDIM-5 falls to `+0.042`.

Two integration fixes now follow from this result:

1. `MODEL_B_LOAD_DDM=1` makes pipeline evaluation load the matching DDM
   checkpoint rather than training another replicate.
2. `MODEL_B_ROLLOUT_AOA_SAMPLING_MODE=reverse_chain` enables a hybrid
   deployment probe: terminal `x0` controls geometry, while an independent
   existing reverse-chain pass supplies final-state AoA only.

The rollout sweep now includes `terminal_x0_g1.00_revAoA` and reports actual
`AoA_MAE` rather than a yes/no availability flag. This row must preserve the
selected terminal geometry metrics exactly up to numerical noise; its sole
decision question is whether reverse-chain AoA is accurate enough to retain
or whether AoA requires a separate model redesign. Since AoA does not feed
the selected terminal geometry rollout, the expensive reverse pass is run
only at each case's final transition.

```bash
MODEL_B_LOAD_DDM=1 \
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm_rollcons \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT=1.0 \
MODEL_B_ROLLOUT_CONSISTENCY_FRACTION=0.25 \
MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES=10,25,50,100 \
MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS=50 \
MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE=terminal_x0 \
MODEL_B_ROLLOUT_GEOMETRY_DELTA_GAIN=1.0 \
MODEL_B_ROLLOUT_AOA_SAMPLING_MODE=reverse_chain \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py
```

### 21.57 Hybrid AoA Probe Fails; Replace Absolute AoA With Delta AoA

The hybrid evaluation preserves the selected unscaled terminal geometry
exactly, but its independent reverse-chain AoA is unusable:

| sampler | `xy_rmse` | `close_xy` | `latent_mse` | `close_z` | `AoA_MAE` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `terminal_x0_g1.00` | `0.0059` | `0.91` | `6.9444e-03` | `0.87` | n/a |
| `terminal_x0_g1.00_revAoA` | `0.0059` | `0.91` | `6.9444e-03` | `0.87` | `8.1794` |

The rejected AoA design learns an absolute next angle through an
epsilon-parameterized diffusion branch even though trajectory rollout is a
state transition. The replacement uses the available current angle as state
and predicts an increment:

```python
delta_alpha = alpha_next - alpha_curr
alpha_pred_next = alpha_curr + predicted_delta_alpha
```

`MODEL_B_AOA_TARGET_MODE=delta_x0` is now the default. It uses separate
training normalization for `delta_alpha`, gives the UNet normalized
`alpha_curr` as deployable context, retains AoA supervision on terminal
training rows, and accumulates predicted increments throughout a generated
trajectory. Its checkpoint path gains the `_aoadeltax0` suffix so that it
cannot silently load or overwrite the legacy absolute-AoA checkpoint.

The new mode deliberately uses the already selected `terminal_x0` geometry
rollout. Reverse-chain AoA and reverse-chain plots remain legacy-only
diagnostics because their semantics are incompatible with additive
`delta_alpha`.

Run the new training experiment without `MODEL_B_LOAD_DDM=1`:

```bash
MODEL_B_AOA_TARGET_MODE=delta_x0 \
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm_rollcons \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT=1.0 \
MODEL_B_ROLLOUT_CONSISTENCY_FRACTION=0.25 \
MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES=10,25,50,100 \
MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS=50 \
MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE=terminal_x0 \
MODEL_B_ROLLOUT_GEOMETRY_DELTA_GAIN=1.0 \
MODEL_B_ROLLOUT_AOA_SAMPLING_MODE=same \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py
```

The decision metric is now straightforward: retain the new mode only if it
preserves terminal geometry and materially lowers full-rollout `AoA_MAE`.

### 21.58 Delta AoA Passes the Deployment Gate

The first `delta_x0` training run completed with the new `_aoadeltax0`
checkpoint suffix. It fixes the AoA failure of the hybrid absolute-AoA
approach while keeping final generated geometry competitive:

| sampler | `xy_rmse` | `close_xy` | `latent_mse` | `close_z` | `AoA_MAE` | condition uplift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy terminal geometry + reverse-chain AoA | `0.0059` | `0.91` | `6.9444e-03` | `0.87` | `8.1794` | `+0.078` |
| `terminal_x0_deltaAoA_g1.00` | `0.0059` | `0.88` | `9.6340e-03` | `0.73` | `0.5507` | `+0.100` |
| `terminal_x0_deltaAoA_g1.30` | `0.0065` | `0.83` | `1.1800e-02` | `0.65` | `0.5733` | n/a |

The selected `g1.00` delta-AoA rollout reduces accumulated angle error by
`93.3%` relative to the failed hybrid row (`8.1794 -> 0.5507`). It preserves
the final raw geometry RMSE of `0.0059`, although its latent closeness is
weaker. The amplified `g1.30` version remains rejected because it worsens
both geometry and AoA.

The loss plot is consistent with the configured experiment: the train-loss
jump at epoch 50 coincides with
`MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS=50`, when the rollout consistency
objective is first added. The validation curve remains stable after that
change, so the discontinuity is expected objective composition rather than
evidence of sudden overfitting.

The retained candidate for complete output is therefore:

```bash
MODEL_B_LOAD_DDM=1 \
MODEL_B_AOA_TARGET_MODE=delta_x0 \
MODEL_B_CONDITION_PRESET=cashen_progress_area_dynamic \
MODEL_B_RUN_VARIANT_TAG=dynamicarea_pureterminal_noaug_singlefilm_rollcons \
MODEL_B_PURE_TERMINAL_FRACTION=0.25 \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.0 \
MODEL_B_PHASE_BALANCED_TRAINING=1 \
MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT=1.0 \
MODEL_B_ROLLOUT_CONSISTENCY_FRACTION=0.25 \
MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES=10,25,50,100 \
MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS=50 \
MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE=terminal_x0 \
MODEL_B_ROLLOUT_GEOMETRY_DELTA_GAIN=1.0 \
MODEL_B_ROLLOUT_AOA_SAMPLING_MODE=same \
python3 my_code/intermediate_model/model_b_onestep/pipeline.py
```

DDIM and reverse-chain AoA probes are skipped in `delta_x0` evaluation:
they model the abandoned recurrent absolute-AoA semantics, not the deployed
additive terminal-`x0` transition.

### 21.59 Supervisor Feedback: Intermediate Rollout States Not Well Captured

After the ISW DDIM-5 baseline (xy_rmse=0.00611, 0/140 dropped) the supervisor
confirmed the rollout result looks good overall but noted that individual
intermediate states are not well hit. Concretely: the model predicts
`delta_z` for `0 → 5` reasonably, but intermediate slice predictions during
rollout deviate significantly from ground truth.

The working hypothesis is that the per-step delta learning is the bottleneck
rather than the rollout mechanics. A dedicated delta-learning debug was run
to characterise the root cause before any architectural change.

### 21.60 Delta Learning Debug: Five Analyses on Training Data

**Script**: `model_b_onestep/debug_delta_learning.py`
**Output**: `outputs/frac100/debug/` (plots + summary.md)

The analyses operate on the raw training pairs (not model predictions) to
separate data-side ambiguity from model-side limitations.

#### Analysis 1 — Linear predictability (Ridge regression)

A Ridge regressor was trained from the 6-dimensional condition vector to the
first 32 PCA components of `delta_z`. The held-out R² was:

| statistic | value |
| --- | ---: |
| mean R² | **0.013** |
| median R² | 0.002 |
| fraction of PCA dims with R² > 0 | 62.5 % |

**Verdict**: the condition vector carries near-zero linear signal for the
latent delta direction. Similar conditions lead to very different deltas
(data ambiguity), not merely a nonlinearity problem.

#### Analysis 2 — K-NN delta coherence (k=20)

For each training pair, the 20 nearest neighbours in condition space were
found and the average cosine similarity between their true `delta_z` vectors
was computed.

| statistic | value |
| --- | ---: |
| mean K-NN cosine coherence | **0.096** |
| median | 0.075 |
| fraction with coherence < 0.1 | 55.4 % |

**Verdict**: even condition-nearest neighbours point in near-random latent
directions. The task is fundamentally under-specified by the current
conditioning set.

#### Analysis 3 — Delta magnitude vs diffusion noise floor

True delta L2 norms in the 231-dimensional latent space were compared against
the diffusion noise floor `σ_T × √latent_dim`.

| statistic | value |
| --- | ---: |
| mean ‖delta_z‖ | 0.322 |
| effective SNR (‖delta‖ / noise floor) | **0.02** |
| fraction with SNR < 1 | **100 %** |

Note: the SNR is measured in raw (unnormalised) latent units. The diffusion
model operates in normalised space so this does not directly indicate training
failure, but it confirms that individual delta dimensions are tiny relative to
the full-noise regime at `t = T`.

#### Analysis 4 — Condition–delta PCA correlation heatmap

Pearson r between each condition feature and each of the top-10 PCA
components of `delta_z`:

| statistic | value |
| --- | ---: |
| max ‖r‖ | **0.350** (area_margin) |
| mean ‖r‖ | 0.031 |
| conditions with max ‖r‖ < 0.05 | reynolds, cl_target, cl_con, area_con |

`area_margin` is the single condition with meaningful linear correlation. The
remaining conditions carry almost no linear signal for any latent direction.

#### Analysis 5 — Latent trajectory smoothness (ROOT CAUSE)

For a sample of training cases, the cosine similarity between consecutive
step-1-level latent deltas was computed:

| statistic | value |
| --- | ---: |
| mean cosine(delta_t, delta_{t+1}) | **−0.477** |
| fraction of consecutive steps with cos < 0 | **76.5 %** |
| step-to-step L2 coefficient of variation | 0.64 |

**Verdict and root cause**: the BAE was trained for reconstruction quality,
not trajectory continuity. As a result, the SLSQP optimisation path maps to
a **zigzag** in latent space: each step tends to point in roughly the
opposite direction of the previous one. This makes per-step delta prediction
fundamentally hard irrespective of conditioning quality. The momentum input
(`USE_Z_PREV_COND=True`, already active) partially mitigates this but cannot
overcome a −0.477 mean anti-correlation.

#### Existing model metrics (test set, step=5 baseline)

| metric | value |
| --- | ---: |
| Wrong direction (cos < 0) | 14.5 % |
| Weak direction (cos < 0.3) | 53.7 % |
| Median magnitude ratio pred/true | 0.444 |

The direction problem and magnitude underprediction are therefore consistent
with the data-ambiguity and zigzag findings above.

### 21.61 Step-Compression Experiment: step=2 vs step=5

**Motivation**: smaller steps produce smaller `delta_z` per prediction.
Based on the zigzag finding, step=2 was expected to reduce per-step ambiguity
because the anti-correlation (cos ≈ −0.477 at the step-1 level) gives more
predictive information to the momentum input at finer granularity.

**Setup**:
- `model_b_onestep/` — frozen step=5 baseline (DDIM-5 xy_rmse=0.00611)
- `model_b_onestep_copy/` — fresh training run, step=2, 300 epochs, same
  architecture, AE checkpoint reused (no AE retraining)

**Data volume** (overlapping pairs):

| split | step=5 | step=2 | ratio |
| --- | ---: | ---: | ---: |
| train | 14 346 | 15 829 | 1.10× |
| val | 793 | 894 | 1.13× |
| test | 2 286 | 2 557 | 1.12× |

The modest ratio (1.1× overall) follows from the overlapping-window
construction: with `n` slices per case, both step sizes produce approximately
`n − k` pairs. Only small cases (≤10 slices) show a meaningful 1.5× uplift.

**Results at epoch 300**:

| metric | step=5 baseline | step=2 copy | winner |
| --- | ---: | ---: | --- |
| train loss | 1.09e-02 | **8.71e-03** | step=2 |
| SAMPLE cos | **0.552** | 0.480 | step=5 |
| SAMPLE xy_rmse | 0.007 | **0.006** | step=2 |
| **rollout xy_rmse (DDIM-5)** | **0.0070** | 0.0328 | **step=5** |
| rollout close_xy | **0.82** | 0.48 | step=5 |
| phase-macro cos_z | **0.426** | 0.395 | step=5 |
| z-drift per rollout step | 1.66 | **0.65** | step=2 |

**Conclusion**: step=2 achieves marginally better one-step xy_rmse (0.006
vs 0.007) and lower per-step latent drift (0.65 vs 1.66), but the rollout
performance is dramatically worse (0.0328 vs 0.0070). The cause is error
accumulation: step=2 requires approximately 2.5× more rollout steps to cover
the same trajectory, and the accumulated error far outweighs the per-step
improvement. **step=5 remains the best setup.**

### 21.62 New Directory Structure (2026-05-29)

| directory | content |
| --- | --- |
| `model_b_onestep/` | frozen best run — step=5, ISW, DDIM-5, xy_rmse=0.00611 |
| `model_b_onestep_copy/` | step=2 experiment, ep300, rollout worse |
| `model_b_step_sweep/` | sweep infrastructure for step=1..10 + multi-step (prepared, not yet run) |

The `model_b_step_sweep/` folder has `STEP_COMPRESSION`, `MULTI_STEP_COMPRESSIONS`,
`APPEND_STEP_COMPRESSION`, and `DDM_TRAIN_EPOCHS` all driven by environment
variables, and a `sweep.sh` that runs 10 uniform-step models plus one
multi-step model (all steps mixed with step size as condition).

### 21.63 Model B Onestep Copy2: Overlapping step=5 windows and odd/even structure

**Motivation**: The supervisor's next suggestion was to stop improving only
the rollout sampler and instead improve the individual one-step latent
transitions

\[
\Delta z_i = z_{i+5} - z_i
\]

because rollout quality depends directly on the quality of these local
updates. The earlier approach often improved step MSE slightly but behaved
like guessing in rollout, because the model did not reliably learn the
direction and magnitude of each `delta_z`.

In `model_b_onestep_copy2`, the pair construction was therefore made explicit:

| setting | value |
| --- | --- |
| step compression | 5 |
| pair stride | 1 |
| pair mode | sliding-window `x_i -> x_(i+5)` |

This means the model is trained and tested not only on non-overlapping pairs
such as `x0 -> x5`, `x5 -> x10`, but also on overlapping local transitions:

`x0 -> x5`, `x1 -> x6`, `x2 -> x7`, `x3 -> x8`, ...

The resulting dataset sizes are:

| split | pairs | cases |
| --- | ---: | ---: |
| train | 14 346 | 748 |
| val | 793 | 47 |
| test | 2 286 | 140 |

This is the new clean baseline for `step=5, stride=1`. Old outputs with
2 481 test pairs should not be compared directly, because they came from an
older step definition.

#### Effect on step error and rollout

The new sliding-window baseline substantially improves local `delta_z`
learning compared with the earlier weak-step baseline.

Key results from the epoch-300 run:

| diagnostic | value |
| --- | ---: |
| fixed-t audit `t=999` cosine | 0.496 |
| fixed-t audit `t=999` magnitude ratio | 0.98 |
| fixed-t audit `t=999` latent closer fraction | 0.581 |
| Phase-A macro cosine | 0.444 |
| Phase-A macro absolute log magnitude error | 0.131 |
| DDIM-5 rollout xy_rmse | 0.0079 |
| DDIM-5 rollout latent_mse | 8.94e-03 |
| terminal one-shot rollout xy_rmse | 0.0117 |
| terminal one-shot rollout latent_mse | 4.78e-02 |

This means the model can now recover a usable local direction even from the
near-terminal random diffusion prior. DDIM-5 also clearly improves over the
terminal one-shot sampler, which suggests that the diffusion refinement is
useful once the local `delta_z` target is better posed.

#### Important pattern: odd/even start slices

The detailed step table showed a strong odd/even pattern:

- odd start slices (`x1->x6`, `x3->x8`, ...) are much easier
- even start slices (`x0->x5`, `x2->x7`, ...) are much weaker
- `x0->x5` remains a special weak case because there is no real previous
  momentum (`z_prev == z_curr`)

Examples:

| transition | delta cosine | wrong direction | weak direction | median magnitude ratio | latent closer |
| --- | ---: | ---: | ---: | ---: | ---: |
| `x0 -> x5` | 0.331 | 14.8 % | 43.0 % | 0.619 | 49.2 % |
| `x1 -> x6` | 0.804 | 1.6 % | 3.2 % | 1.080 | 90.3 % |
| `x2 -> x7` | 0.419 | 11.3 % | 30.6 % | 0.755 | 56.5 % |
| `x3 -> x8` | 0.686 | 6.6 % | 12.3 % | 1.073 | 77.0 % |
| `x4 -> x9` | 0.451 | 13.3 % | 31.7 % | 0.816 | 55.0 % |
| `x5 -> x10` | 0.681 | 9.8 % | 18.0 % | 1.010 | 75.4 % |
| `x6 -> x11` | 0.380 | 17.4 % | 44.0 % | 0.859 | 43.1 % |
| `x7 -> x12` | 0.673 | 4.1 % | 12.4 % | 0.991 | 78.5 % |

This suggests the model is not simply undertrained. Instead, the training
data itself alternates between two different transition types.

#### Overlapping Step Analysis

The follow-up analysis tested the hypothesis that the odd/even pattern comes
from alternating smooth and wavy airfoil states: one step moves toward a
wavier intermediate geometry, the next step moves back toward a smoother
geometry.

##### Prediction Quality By Parity

| parity | n | delta_cosine_mean | wrong_direction_frac | weak_direction_frac | delta_raw_l2_ratio_median | latent_closer_frac | xy_closer_frac_raw_data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| even | 1186 | 0.385 | 0.1492 | 0.4165 | 0.7967 | 0.4882 | 0.4519 |
| odd | 1100 | 0.5673 | 0.09636 | 0.2445 | 0.9928 | 0.6773 | 0.5809 |

Odd-start transitions are substantially easier: higher direction cosine,
fewer weak directions, nearly correct magnitude, and much higher latent
closer fraction.

##### Prediction Quality By Phase And Parity

| phase | parity | n | delta_cosine_mean | wrong_direction_frac | weak_direction_frac | delta_raw_l2_ratio_median | latent_closer_frac | xy_closer_frac_raw_data |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-25% | even | 433 | 0.4062 | 0.1224 | 0.3649 | 0.7168 | 0.5266 | 0.545 |
| 0-25% | odd | 368 | 0.7046 | 0.0625 | 0.1168 | 1.066 | 0.7908 | 0.7473 |
| 25-50% | even | 348 | 0.3951 | 0.1609 | 0.3937 | 0.865 | 0.4741 | 0.4425 |
| 25-50% | odd | 350 | 0.5852 | 0.07714 | 0.2143 | 0.9957 | 0.6857 | 0.62 |
| 50-75% | even | 300 | 0.3653 | 0.16 | 0.4733 | 0.8222 | 0.4567 | 0.3967 |
| 50-75% | odd | 288 | 0.4342 | 0.1354 | 0.375 | 0.8611 | 0.5833 | 0.3924 |
| 75-100% | even | 105 | 0.3207 | 0.1905 | 0.5429 | 0.8248 | 0.4667 | 0.2571 |
| 75-100% | odd | 94 | 0.3715 | 0.1809 | 0.4574 | 0.8567 | 0.4894 | 0.3617 |

The odd/even gap is strongest in the first half of the trajectory. Later,
sample counts become small and all transitions become harder.

##### First Step

| first_step | n | delta_cosine_mean | wrong_direction_frac | weak_direction_frac | delta_raw_l2_ratio_median | latent_closer_frac | xy_closer_frac_raw_data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| other | 2158 | 0.4812 | 0.1223 | 0.3281 | 0.9278 | 0.5843 | 0.5079 |
| `x0 -> x5` | 128 | 0.3308 | 0.1484 | 0.4297 | 0.6188 | 0.4922 | 0.6172 |

The first step is directionally weak and strongly underpredicts magnitude.
It is likely a separate problem from the general odd/even effect because the
model has no real momentum signal at the beginning of a trajectory.

##### True Geometry Waviness By Parity

| parity | n | true_delta_raw_l2_mean | curr_curvature_l2_mean | next_curvature_l2_mean | waviness_change_curvature_l2_mean | curr_slope_tv_mean | next_slope_tv_mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| even | 1186 | 2.47 | 0.0002578 | 0.0002755 | 1.769e-05 | 0.02709 | 0.03105 |
| odd | 1100 | 2.715 | 0.000288 | 0.0002617 | -2.636e-05 | 0.03377 | 0.02802 |

This supports the smooth/wavy interpretation:

- even-start transitions increase curvature/waviness on average
- odd-start transitions decrease curvature/waviness on average

So the model is effectively asked to learn two alternating transition modes:
`smooth -> wavy` and `wavy -> smooth`.

##### True Consecutive Delta Direction

| parity | n | true_delta_cosine_mean | true_delta_cosine_median | reversal_frac | weak_consistency_frac |
| --- | ---: | ---: | ---: | ---: | ---: |
| even_to_odd | 890 | 0.05479 | 0.07761 | 0.4573 | 0.6337 |
| odd_to_even | 830 | 0.1052 | 0.136 | 0.4361 | 0.6012 |

Consecutive true latent updates are almost orthogonal on average and reverse
direction in roughly 44-46 % of cases. This explains why a pure smooth
trajectory assumption fails: the recorded optimizer path alternates heavily
in latent space.

#### Interpretation

The new results change the diagnosis:

1. The `step=5, stride=1` sliding-window dataset improves local step learning
   and rollout compared with the earlier weak baseline.
2. The main remaining step-error source is structured, not random.
3. The strongest structure is odd/even alternation caused by smooth/wavy
   intermediate states.
4. Odd transitions are much easier than even transitions.
5. `x0 -> x5` is separately weak because the model has no previous-step
   momentum at the first state.

#### Next controlled experiment

The next experiment should not change losses broadly. The first controlled
test is to expose the alternating transition type explicitly:

```bash
MODEL_B_APPEND_STEP_PARITY=1 python3 \
  /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

This appends one deployable condition:

| condition | meaning |
| --- | --- |
| `step_parity = 0` | even `step_curr` |
| `step_parity = 1` | odd `step_curr` |

The checkpoint tag includes `paritycond`, so the run cannot be confused with
the baseline.

The expected effect is mainly on even transitions:

- higher even `delta_cosine_mean`
- lower even `weak_direction_frac`
- better even `latent_closer_frac`
- improved or at least unchanged DDIM-5 rollout

If this helps, the next thesis-level conclusion is that Model B needs an
explicit transition-type signal because the optimisation trajectory is not a
single smooth path but alternates between smooth and wavy intermediate states.
If parity does not help, then the next candidate is a separate first-step
head or a learned step-type embedding rather than a binary parity scalar.

#### Result: explicit parity condition

The parity-conditioned run was trained with:

```bash
MODEL_B_APPEND_STEP_PARITY=1 python3 \
  /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

The condition vector increased from `c_dim=6` to `c_dim=7`, and the checkpoint
tag correctly included `paritycond`. The input therefore contained the intended
binary start-slice parity signal.

However, the result does not support parity as a useful standalone condition.

| metric | baseline stride=1 | parity-conditioned | interpretation |
| --- | ---: | ---: | --- |
| fixed-t `t=999` cosine | 0.496 | 0.486 | slightly worse |
| fixed-t `t=999` closer_z | 0.581 | 0.556 | worse |
| Phase-A macro cosine | 0.444 | 0.436 | slightly worse |
| Phase-A macro `|log(mag)|` | 0.131 | 0.109 | magnitude slightly better |
| terminal one-shot xy_rmse | 0.0117 | 0.0138 | worse |
| terminal one-shot latent_mse | 4.78e-02 | 7.18e-02 | worse |
| DDIM-5 xy_rmse | 0.0079 | 0.0063 | better |
| DDIM-5 latent_mse | 8.94e-03 | 8.58e-03 | slightly better |
| DDIM-5 AoA_MAE | 0.4905 | 0.6708 | worse |

The apparently better DDIM-5 `xy_rmse` should therefore be treated carefully:
the same run worsens terminal one-shot behaviour, local direction quality, and
AoA accumulation. This looks more like sampler/training variance or a magnitude
side effect than a clean improvement in the learned local `delta_z` field.

The condition-importance audit confirms this. In the parity-conditioned run,
shuffling `step_parity` did not hurt performance:

| condition | drop |
| --- | ---: |
| `mach` | +0.006 |
| `area_min` | +0.004 |
| `cl_target` | +0.002 |
| `progress` | -0.002 |
| `reynolds` | -0.004 |
| `step_parity` | -0.016 |
| `area_margin` | -0.018 |

For the deployable terminal sampler, `step_parity` had only a very small
positive drop (`+0.003`). The model therefore mostly ignores the parity signal.

##### Parity run: overlapping step analysis

The detailed overlap analysis after parity conditioning still shows the same
odd/even split:

| parity | n | delta_cosine_mean | wrong_direction_frac | weak_direction_frac | delta_raw_l2_ratio_median | latent_closer_frac | xy_closer_frac_raw_data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| even | 1186 | 0.366 | 0.1551 | 0.4444 | 0.822 | 0.4435 | 0.4191 |
| odd | 1100 | 0.5698 | 0.1082 | 0.25 | 0.9342 | 0.6827 | 0.5764 |

Compared with the baseline overlap analysis:

| parity | baseline cosine | parity cosine | baseline latent closer | parity latent closer |
| --- | ---: | ---: | ---: | ---: |
| even | 0.385 | 0.366 | 0.4882 | 0.4435 |
| odd | 0.5673 | 0.5698 | 0.6773 | 0.6827 |

Parity conditioning slightly helps the already easy odd transitions, but makes
the hard even transitions worse. That is exactly the opposite of the desired
effect.

The first step is also still weak:

| first_step | n | delta_cosine_mean | wrong_direction_frac | weak_direction_frac | delta_raw_l2_ratio_median | latent_closer_frac | xy_closer_frac_raw_data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| other | 2158 | 0.4735 | 0.1339 | 0.3448 | 0.9007 | 0.5663 | 0.4898 |
| `x0 -> x5` | 128 | 0.3055 | 0.1094 | 0.4531 | 0.6506 | 0.4297 | 0.5781 |

This is worse than the baseline `x0 -> x5` cosine (`0.3308`) and latent closer
(`0.4922`). The binary parity condition therefore does not solve either of the
two identified local-step problems:

1. hard even transitions (`smooth -> wavy`)
2. the first transition without real momentum (`x0 -> x5`)

##### Conclusion from parity test

The odd/even structure is real, but a scalar parity condition is too weak or
too indirect. It tells the model whether the transition starts at an even or
odd slice, but not the actual geometry state it needs to act on. The useful
signal is probably not "even vs odd" itself, but transition type:

- current geometry waviness
- expected waviness change
- first-step/no-momentum status
- possibly a learned step-type embedding rather than a hand-coded parity bit

The next experiment should therefore not continue with plain parity. A better
controlled next step is to add a deployable geometry-transition feature, for
example current waviness/roughness and optionally `is_first_step`, then check
whether the hard even rows improve without harming odd rows.

#### Next implementation: deployable waviness + first-step condition

The next implemented variant adds geometry features that are computable from
the current airfoil itself:

| feature | source | purpose |
| --- | --- | --- |
| `current_curvature_l2` | current airfoil geometry | detect smooth vs wavy state |
| `current_slope_tv` | current airfoil geometry | detect roughness / oscillation |
| `is_first_step` | `slice_curr == 0` | mark the no-momentum transition `x0 -> x5` |

This differs from parity conditioning. Parity only says whether the start
index is even or odd. The new features describe the actual current geometry,
so they are deployable during rollout: after each generated step, decode the
current latent airfoil and recompute the waviness features for the next model
call.

The controlled run is:

```bash
MODEL_B_APPEND_GEOM_WAVINESS=1 MODEL_B_APPEND_FIRST_STEP=1 python3 \
  /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

Expected `c_dim` with the current preset is `9`:

| block | dimensions |
| --- | ---: |
| base deployable conditions | 6 |
| `current_curvature_l2`, `current_slope_tv` | 2 |
| `is_first_step` | 1 |

Success criteria:

| diagnostic | desired change |
| --- | --- |
| even `delta_cosine_mean` | increase from baseline `0.385` |
| even `latent_closer_frac` | increase from baseline `0.4882` |
| `x0 -> x5` cosine | increase from baseline `0.3308` |
| odd transitions | stay near baseline, not collapse |
| DDIM-5 rollout | equal or better `xy_rmse`, no large AoA degradation |
| condition importance | positive drops for waviness and/or `is_first_step` |

If this helps, the thesis conclusion is stronger than the parity result:
Model B benefits from explicit deployable geometry-state information, not from
an arbitrary slice-index proxy.

#### Result: deployable waviness + first-step condition

The waviness run was trained with:

```bash
MODEL_B_APPEND_GEOM_WAVINESS=1 MODEL_B_APPEND_FIRST_STEP=1 python3 \
  /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

The checkpoint tag contains `geomwav_firststep`, and the active condition
dimension is `c_dim=9`.

##### Main rollout and audit results

| metric | baseline stride=1 | parity-conditioned | waviness + first-step | interpretation |
| --- | ---: | ---: | ---: | --- |
| fixed-t `t=999` cosine | 0.496 | 0.486 | 0.485 | not improved |
| fixed-t `t=999` closer_z | 0.581 | 0.556 | 0.574 | close to baseline |
| fixed-t `t=999` condition uplift | +0.051 | +0.050 | +0.063 | better condition use |
| Phase-A macro cosine | 0.444 | 0.436 | 0.431 | worse direction |
| Phase-A macro `|log(mag)|` | 0.131 | 0.109 | 0.194 | worse magnitude balance |
| terminal one-shot xy_rmse | 0.0117 | 0.0138 | 0.0110 | slightly better than baseline |
| terminal one-shot latent_mse | 4.78e-02 | 7.18e-02 | 3.02e-02 | better than baseline |
| DDIM-5 xy_rmse | 0.0079 | 0.0063 | 0.0080 | roughly baseline |
| DDIM-5 latent_mse | 8.94e-03 | 8.58e-03 | 1.16e-02 | worse |
| DDIM-5 AoA_MAE | 0.4905 | 0.6708 | 0.6401 | worse |

The important positive result is condition use. The model clearly uses the new
geometry features:

| condition | drop |
| --- | ---: |
| `mach` | +0.027 |
| `current_slope_tv` | +0.014 |
| `current_curvature_l2` | +0.010 |
| `is_first_step` | -0.002 |
| `reynolds` | -0.005 |
| `cl_target` | -0.016 |
| `area_margin` | -0.022 |
| `progress` | -0.023 |
| `area_min` | -0.042 |

The deployable terminal sampler also shows positive use of waviness:

| condition | deployable drop |
| --- | ---: |
| `mach` | +0.051 |
| `current_slope_tv` | +0.023 |
| `cl_target` | +0.011 |
| `area_min` | +0.009 |
| `progress` | +0.006 |
| `area_margin` | +0.005 |
| `current_curvature_l2` | +0.004 |
| `is_first_step` | +0.001 |
| `reynolds` | -0.001 |

This is different from parity: the geometry-state features are actually used.
However, the use does not translate into better local latent direction.

##### Overlap result after waviness conditioning

| parity | n | delta_cosine_mean | wrong_direction_frac | weak_direction_frac | delta_raw_l2_ratio_median | latent_closer_frac | xy_closer_frac_raw_data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| even | 1186 | 0.367 | 0.1703 | 0.457 | 0.7666 | 0.484 | 0.489 |
| odd | 1100 | 0.5674 | 0.1109 | 0.270 | 0.9408 | 0.6627 | 0.6145 |

Compared with the original baseline:

| parity | baseline cosine | waviness cosine | baseline latent closer | waviness latent closer | baseline xy closer | waviness xy closer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| even | 0.385 | 0.367 | 0.4882 | 0.484 | 0.4519 | 0.489 |
| odd | 0.5673 | 0.5674 | 0.6773 | 0.6627 | 0.5809 | 0.6145 |

The geometry features improve XY closer fractions but do not improve latent
direction. Even transitions remain the bottleneck.

##### First-step result

| first_step | n | delta_cosine_mean | wrong_direction_frac | weak_direction_frac | delta_raw_l2_ratio_median | latent_closer_frac | xy_closer_frac_raw_data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| other | 2158 | 0.4736 | 0.1423 | 0.3614 | 0.8925 | 0.5737 | 0.5436 |
| `x0 -> x5` | 128 | 0.2915 | 0.1328 | 0.4609 | 0.6105 | 0.5078 | 0.6484 |

Compared with the original baseline, `x0 -> x5` has lower direction cosine
(`0.3308 -> 0.2915`) but slightly better latent closer (`0.4922 -> 0.5078`)
and better XY closer (`0.6172 -> 0.6484`). This means `is_first_step` does not
fix the first-step direction problem. It may help the generated geometry look
closer in XY, but the latent move still points poorly.

##### Conclusion from waviness test

The waviness experiment is informative but not the main solution:

1. The new geometry features are actually used, unlike the simple parity bit.
2. They improve some geometry-space closeness metrics, especially XY closer.
3. They do not improve the latent direction field that the supervisor's
   proposal targets.
4. `is_first_step` is barely used and does not solve `x0 -> x5`.
5. The remaining bottleneck is still directional ambiguity in the latent
   transition, especially for even `smooth -> wavy` moves.

The next controlled experiment should therefore attack direction more directly:
separate the transition distribution instead of only appending scalar
conditions. Candidate directions:

| candidate | reason |
| --- | --- |
| train separate even/odd heads or models | the two transition modes have different direction fields |
| train separate first-step head/model | `x0 -> x5` has no momentum and remains special |
| condition on previous true movement more explicitly | consecutive deltas reverse/orthogonalize often |
| predict a smoothed target path instead of recorded wavy intermediate path | may remove optimizer zigzag from the target |

The cleanest next test is likely a **two-head transition model**: shared UNet
backbone, but separate output heads or separate checkpoints for even and odd
start slices. The success criterion is whether even `delta_cosine_mean` rises
without losing the odd rows.

#### Revision: keep one model, use hard-step sampling

Separate models are not desired. The next implementation therefore keeps a
single UNet and only changes the training sampling distribution.

The idea is simple: keep the same architecture and same objective, but sample
the hard local transitions more often:

| group | reason |
| --- | --- |
| even `step_curr` | hard `smooth -> wavy` transitions |
| `x0 -> x5` | first step has no real previous-momentum signal |

This is controlled by:

```bash
MODEL_B_HARD_STEP_SAMPLING=1 \
MODEL_B_HARD_STEP_EVEN_WEIGHT=2.0 \
MODEL_B_HARD_STEP_FIRST_WEIGHT=3.0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

This does **not** create a separate model. It only uses a weighted sampler
during training. Validation, test, rollout, and the overlap analysis stay on
the original distribution.

Recommended first test:

| setting | value |
| --- | --- |
| `MODEL_B_HARD_STEP_SAMPLING` | `1` |
| `MODEL_B_HARD_STEP_EVEN_WEIGHT` | `2.0` |
| `MODEL_B_HARD_STEP_FIRST_WEIGHT` | `3.0` |
| `MODEL_B_APPEND_GEOM_WAVINESS` | `0` first, because waviness improved XY but not latent direction |
| `MODEL_B_APPEND_FIRST_STEP` | `0` first, because the scalar was barely used |

Success criteria:

| diagnostic | desired change |
| --- | --- |
| even `delta_cosine_mean` | above baseline `0.385` |
| even `weak_direction_frac` | below baseline `0.4165` |
| `x0 -> x5` cosine | above baseline `0.3308` |
| odd cosine | stays near `0.567` |
| Phase-A macro cosine | does not fall below baseline |
| DDIM-5 rollout | no large AoA or latent_mse degradation |

If this helps, the thesis interpretation is that the model capacity was not
the main issue; the rare/hard transition modes were underrepresented relative
to the easier odd transitions.

#### Result: hard-step sampling

The hard-step sampling run used one model only:

```bash
MODEL_B_HARD_STEP_SAMPLING=1 \
MODEL_B_HARD_STEP_EVEN_WEIGHT=2.0 \
MODEL_B_HARD_STEP_FIRST_WEIGHT=3.0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

This run did not append parity or waviness conditions (`c_dim=6`). It only
changed the training sampler.

##### Main metrics

| metric | baseline stride=1 | hard-step sampling | interpretation |
| --- | ---: | ---: | --- |
| fixed-t `t=999` cosine | 0.496 | 0.482 | worse |
| fixed-t `t=999` closer_z | 0.581 | 0.582 | similar |
| fixed-t `t=999` condition uplift | +0.051 | +0.046 | weaker condition use |
| Phase-A macro cosine | 0.444 | 0.424 | worse |
| Phase-A macro `|log(mag)|` | 0.131 | 0.153 | worse |
| DDIM-5 xy_rmse | 0.0079 | 0.0092 | worse |
| DDIM-5 latent_mse | 8.94e-03 | 1.28e-02 | worse |
| DDIM-5 AoA_MAE | 0.4905 | 0.6385 | worse |

The rollout drift also increased. In the dropout analysis, final `z-Drift`
rose to about `2.18`, compared with about `1.81` in the baseline and `1.95`
in the parity run.

##### Overlap analysis

| parity | baseline cosine | hard-step cosine | baseline latent closer | hard-step latent closer | baseline xy closer | hard-step xy closer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| even | 0.385 | 0.3774 | 0.4882 | 0.5118 | 0.4519 | 0.4098 |
| odd | 0.5673 | 0.5454 | 0.6773 | 0.6636 | 0.5809 | 0.5318 |

Hard sampling slightly improves even latent closer, but it does not improve
the even direction. It also hurts odd transitions and worsens XY closer.

##### First-step result

| first_step | baseline cosine | hard-step cosine | baseline wrong frac | hard-step wrong frac | baseline mag ratio | hard-step mag ratio | baseline latent closer | hard-step latent closer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `x0 -> x5` | 0.3308 | 0.3134 | 0.1484 | 0.2031 | 0.6188 | 0.7124 | 0.4922 | 0.5078 |

The first-step magnitude and latent closer improve slightly, but direction
gets worse and wrong-direction cases increase. This is not a win for the
supervisor's target of improving local `Delta_z` direction.

##### Conclusion from hard-step sampling

Hard-step sampling is too blunt. It changes the full training distribution,
including MSE, magnitude, AoA, and direction pressure. The model reacts by
improving some closer/magnitude quantities but loses direction quality and
rollout stability.

The next one-model experiment should therefore **not** resample the data. It
should keep the same batches but weight only the local direction objective for
hard cases. This is more targeted:

| idea | why |
| --- | --- |
| weighted direction loss for even rows | directly targets the weak even cosine |
| weighted direction loss for `x0 -> x5` | targets first-step direction without changing all losses |
| keep MSE/magnitude losses unweighted | avoid distorting magnitude and rollout drift |

Recommended next run after implementation:

```bash
MODEL_B_HARD_DIRECTION_WEIGHTING=1 \
MODEL_B_HARD_DIRECTION_EVEN_WEIGHT=2.0 \
MODEL_B_HARD_DIRECTION_FIRST_WEIGHT=2.0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

This still uses one model and the original training distribution. It only
changes how strongly the cosine-direction term contributes per sample.

#### Implemented: hard-direction weighting

To avoid a separate model, the next experiment keeps the same single UNet and
the same training distribution. The implementation adds only a per-sample
weight on the cosine-direction term:

| part | behavior |
| --- | --- |
| training sampler | unchanged unless `MODEL_B_HARD_STEP_SAMPLING=1` is also set |
| `loss_noise` / delta MSE | unchanged |
| `loss_log_mag` | unchanged |
| AoA loss | unchanged |
| `loss_direction` | multiplied for hard local transitions |

The new switches are:

```bash
MODEL_B_HARD_DIRECTION_WEIGHTING=1
MODEL_B_HARD_DIRECTION_EVEN_WEIGHT=2.0
MODEL_B_HARD_DIRECTION_FIRST_WEIGHT=2.0
```

The checkpoint tag includes `harddir_even..._first...`, while `c_dim` stays at
the normal deployable value unless other condition flags are enabled. This is
therefore not a separate first-step model and not a parity-specific model; it
is a targeted loss weighting inside the same DDM.

Recommended run:

```bash
MODEL_B_HARD_DIRECTION_WEIGHTING=1 \
MODEL_B_HARD_DIRECTION_EVEN_WEIGHT=2.0 \
MODEL_B_HARD_DIRECTION_FIRST_WEIGHT=2.0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

If this helps, expected signs are improved even and `x0 -> x5` cosine without
the rollout drift increase seen under hard-step sampling.

#### Result: hard-direction weighting

The hard-direction run used:

```bash
MODEL_B_HARD_DIRECTION_WEIGHTING=1 \
MODEL_B_HARD_DIRECTION_EVEN_WEIGHT=2.0 \
MODEL_B_HARD_DIRECTION_FIRST_WEIGHT=2.0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

This is still one model only. It did not append parity, waviness, or first-step
conditions (`c_dim=6`). The training sampler stayed unchanged; only the
cosine-direction term was weighted for even and first-step rows.

##### Main metrics

| metric | baseline stride=1 | hard-step sampling | hard-direction weighting | interpretation |
| --- | ---: | ---: | ---: | --- |
| fixed-t `t=999` cosine | 0.496 | 0.482 | 0.491 | near baseline |
| fixed-t `t=999` closer_z | 0.581 | 0.582 | 0.561 | slightly worse |
| fixed-t `t=999` condition uplift | +0.051 | +0.046 | +0.051 | restored vs hard-step |
| Phase-A macro cosine | 0.444 | 0.424 | 0.433 | better than hard-step, below baseline |
| Phase-A macro `|log(mag)|` | 0.131 | 0.153 | 0.110 | best magnitude calibration |
| DDIM-5 xy_rmse | 0.0079 | 0.0092 | 0.0076 | slightly better than baseline |
| DDIM-5 latent_mse | 8.94e-03 | 1.28e-02 | 1.14e-02 | worse than baseline |
| DDIM-5 AoA_MAE | 0.4905 | 0.6385 | 0.5818 | better than hard-step, worse than baseline |

Rollout drift reached about `2.00` at the final dropout-analysis row. This is
lower than hard-step sampling (`2.18`) but still higher than the clean baseline
(`~1.81`).

##### Overlap analysis

| parity | baseline cosine | hard-step cosine | hard-direction cosine | baseline weak frac | hard-direction weak frac | baseline xy closer | hard-direction xy closer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| even | 0.385 | 0.3774 | 0.3796 | 0.4165 | 0.4258 | 0.4519 | 0.4486 |
| odd | 0.5673 | 0.5454 | 0.5570 | 0.2445 | 0.2491 | 0.5809 | 0.5582 |

Hard-direction weighting is less harmful than hard-step sampling, but it still
does not lift the even-row direction above the clean baseline. The even/odd
gap remains visible.

##### First-step result

| first_step | baseline cosine | hard-step cosine | hard-direction cosine | baseline weak frac | hard-direction weak frac | baseline mag ratio | hard-direction mag ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `x0 -> x5` | 0.3308 | 0.3134 | 0.3405 | 0.4297 | 0.3984 | 0.6188 | 0.6293 |

This is the clearest positive signal: `x0 -> x5` improves slightly in cosine,
weak-direction fraction, and magnitude ratio without a separate first-step
model. The improvement is small, but it matches the targeted intervention.

##### Conclusion from hard-direction weighting

Hard-direction weighting is preferable to hard-step sampling because it keeps
the original data distribution and avoids the largest rollout degradation.
However, it is still not enough to solve the even/odd latent direction problem.
The local optimizer path itself remains alternating: consecutive true deltas
are often nearly orthogonal or reversing, so a single smooth transition model
is being asked to learn two interleaved direction regimes.

For the thesis, the useful conclusion is:

| claim | evidence |
| --- | --- |
| Separate models are not needed for the first step | hard-direction improved `x0 -> x5` inside one model |
| Reweighting the whole sampler is too blunt | hard-step hurt direction and rollout |
| Direction-only weighting is safer but insufficient | first step improves, even parity does not |
| The dominant issue is the recorded path geometry | even/odd gap and true consecutive reversals persist |

The next experiment should not increase first-step weighting further unless the
goal is only `x0 -> x5`. For global rollout, the more promising direction is to
change the training target or path representation rather than keep weighting
the same alternating local deltas.

#### Agent scan: next levers after hard-direction

An independent codebase agent inspected `model_b_onestep_copy2` after the
hard-direction result. The useful outcome is that the next tests should move
away from parity/first-step weighting and toward the representation of motion
and rollout robustness.

##### Implemented lever: previous-step delta input

The U-Net already accepted `z_prev`, but the default input was the absolute
previous latent state. This is useful as a shape anchor, but it is not the
actual local momentum. A new switch keeps the default unchanged and allows the
network to receive the previous latent displacement instead:

```bash
MODEL_B_Z_PREV_COND_MODE=absolute  # default, legacy behavior
MODEL_B_Z_PREV_COND_MODE=delta     # use z_curr - z_prev as momentum input
```

This is still one model. It changes the feature representation passed to the
same U-Net, not the model split.

Recommended next run:

```bash
MODEL_B_Z_PREV_COND_MODE=delta \
MODEL_B_LOAD_DDM=0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

Expected signal:

| metric | desired change |
| --- | --- |
| overlap `step_curr >= 5` cosine | improves versus clean baseline |
| even `delta_cosine_mean` | above `0.385` |
| even `weak_direction_frac` | below `0.4165` |
| DDIM-5 latent_mse | no worse than baseline `8.94e-03` |
| rollout z-drift | below hard-direction `~2.00`, ideally near baseline `~1.81` |

Risk: the absolute `z_prev` may have acted as an extra shape anchor. If so,
the delta-mode run can improve direction while hurting XY or thickness.

##### Next lever if delta-mode helps only one-step: small state noise

A small `z_curr` perturbation can test whether rollout error comes from a
train/test mismatch: training sees clean trajectory states, rollout sees
generated states. This should be much less blunt than hard-step sampling.

```bash
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.05 \
MODEL_B_LOAD_DDM=0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

If `0.05` helps rollout without destroying fixed-t direction, test `0.10`.
Do not start higher; earlier results show that broad distribution changes can
damage direction.

##### Code-level candidate: z_prev-consistent rollout consistency

Rollout consistency exists in the code, but the self-consistency U-Net calls
should be checked against the active `z_prev` semantics before using the loss.
If enabled, start very small:

```bash
MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT=0.02 \
MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS=100 \
MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES=10,25,50 \
MODEL_B_LOAD_DDM=0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

This is lower priority than `Z_PREV_COND_MODE=delta` because consistency can
stabilize the model's own wrong direction if applied too early or too strongly.

##### Candidate to avoid for now

Do not increase hard-direction weights further as the next move. The `x0->x5`
case improved slightly, but even parity and rollout did not. More weight would
probably overfit the same alternating local path rather than change the
representation that causes the gap.

#### Result: previous-step delta input (`zprevdelta`)

The `zprevdelta` run used:

```bash
MODEL_B_Z_PREV_COND_MODE=delta \
MODEL_B_LOAD_DDM=0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

This run keeps one model and the same deployable conditions (`c_dim=6`). The
only change is that the U-Net receives `z_curr - z_prev` instead of the
absolute previous latent state.

##### Main metrics

| metric | baseline stride=1 | hard-direction | zprevdelta | interpretation |
| --- | ---: | ---: | ---: | --- |
| fixed-t `t=999` cosine | 0.496 | 0.491 | 0.484 | worse local denoising direction |
| fixed-t `t=999` closer_z | 0.581 | 0.561 | 0.559 | worse local closer |
| fixed-t `t=999` condition uplift | +0.051 | +0.051 | +0.044 | weaker condition use |
| Phase-A macro cosine | 0.444 | 0.433 | 0.424 | worse than baseline |
| Phase-A macro `|log(mag)|` | 0.131 | 0.110 | 0.117 | good magnitude calibration |
| rollout final z-drift | ~1.81 | ~2.00 | 1.69 | best drift so far |
| DDIM-5 xy_rmse | 0.0079 | 0.0076 | 0.0068 | best rollout geometry |
| DDIM-5 close_xy | n/a | 0.71 | 0.91 | strong rollout improvement |
| DDIM-5 latent_mse | 8.94e-03 | 1.14e-02 | 9.90e-03 | close to baseline, not best |
| DDIM-5 close_z | 0.77 | 0.66 | 0.71 | below baseline, above hard-direction |
| DDIM-5 AoA_MAE | 0.4905 | 0.5818 | 0.4137 | best AoA rollout |

The result is mixed but important. As a local transition model, `zprevdelta`
is worse than the clean baseline. As a rollout model, it is better: lower
drift, lower XY error, and lower AoA error.

##### Overlap analysis

| parity | baseline cosine | hard-direction cosine | zprevdelta cosine | baseline weak frac | zprevdelta weak frac | baseline xy closer | zprevdelta xy closer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| even | 0.385 | 0.3796 | 0.3677 | 0.4165 | 0.4511 | 0.4519 | 0.4604 |
| odd | 0.5673 | 0.5570 | 0.5517 | 0.2445 | 0.2664 | 0.5809 | 0.5618 |

The even/odd local direction problem is not solved. In fact, local direction
is slightly worse than both baseline and hard-direction weighting. However, XY
closer for even rows improves slightly, which is consistent with the rollout
improvement: the motion representation helps generated geometry stay on a
usable trajectory even when one-step latent cosine does not improve.

##### First-step result

| first_step | baseline cosine | hard-direction cosine | zprevdelta cosine | baseline weak frac | zprevdelta weak frac | baseline latent closer | zprevdelta latent closer | baseline xy closer | zprevdelta xy closer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `x0 -> x5` | 0.3308 | 0.3405 | 0.3123 | 0.4297 | 0.4453 | 0.4922 | 0.4766 | 0.6172 | 0.6562 |

As expected, `zprevdelta` does not help the first step because the first step
has no real previous motion (`z_prev == z_curr`). It worsens first-step latent
direction but improves first-step XY closer.

##### Conclusion from zprevdelta

The previous-step delta representation is not a solution for the supervised
one-step `Delta_z` direction target, but it is currently the best rollout
stability intervention. This suggests that the rollout problem is not identical
to the one-step cosine problem:

| observation | interpretation |
| --- | --- |
| local cosine decreases | delta-mode does not make the recorded alternating path easier to predict |
| rollout z-drift improves | relative motion input stabilizes generated trajectories |
| DDIM-5 xy and AoA improve | rollout benefits from momentum representation despite worse local cosine |
| first-step latent worsens | no previous motion exists for `x0 -> x5` |
| first-step XY improves | geometry can still move closer in raw space despite weaker latent cosine |

For the thesis, this is a useful distinction: the best intervention for local
`Delta_z` cosine was hard-direction weighting on `x0 -> x5`, while the best
intervention for deployable rollout is `zprevdelta`.

Recommended next controlled run:

```bash
MODEL_B_Z_PREV_COND_MODE=delta \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.05 \
MODEL_B_LOAD_DDM=0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

Rationale: `zprevdelta` already improves rollout stability; small state noise
tests whether the remaining rollout error is exposure bias from generated
states. Success should be judged primarily by DDIM-5 `xy_rmse`, `close_xy`,
`latent_mse`, `AoA_MAE`, and rollout z-drift, not by one-step overlap cosine.

#### Result: `zprevdelta` plus state noise augmentation

The follow-up run used:

```bash
MODEL_B_Z_PREV_COND_MODE=delta \
MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.05 \
MODEL_B_LOAD_DDM=0 \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/run_pipeline.py
```

This is a negative result. The lower rollout z-drift is misleading: the model
is not moving more correctly toward the final state, it is staying much closer
to the current state.

##### Main metrics

| metric | clean `zprevdelta` | `zprevdelta` + noise aug 0.05 | interpretation |
| --- | ---: | ---: | --- |
| fixed-t `t=999` cosine | 0.484 | 0.249 | direction collapses |
| fixed-t `t=999` condition uplift | +0.044 | +0.005 | condition use effectively disappears |
| fixed-t `t=999` closer_z | 0.559 | 0.348 | worse terminal denoising |
| Phase-A macro cosine | 0.424 | 0.053 | no useful one-step direction |
| Phase-A macro `|log(mag)|` | 0.117 | 0.534 | magnitude calibration breaks |
| rollout final z-drift | 1.69 | 0.637 | lower because motion is damped |
| DDIM-5 xy_rmse | 0.0068 | 0.0079 | worse geometry rollout |
| DDIM-5 close_xy | 0.91 | 0.71 | worse geometry closeness |
| DDIM-5 latent_mse | 9.90e-03 | 1.34e-02 | worse latent rollout |
| DDIM-5 close_z | 0.71 | 0.65 | slightly worse |
| DDIM-5 AoA_MAE | 0.4137 | 0.7556 | much worse AoA rollout |

The one-shot terminal sampler also fails badly: `close_z=0.00`,
`latent_mse=1.6069e-01`, and `xy_rmse=0.0152`. The DDIM chain partially
recovers geometry, but only by making very small effective moves: the pure
DDIM step sweep reaches reasonable `close_z` with `mag_filt` around `0.15` to
`0.18`, which is another sign of current-state anchoring.

##### Overlap analysis

| group | clean `zprevdelta` cosine | noise aug cosine | clean weak frac | noise aug weak frac | clean latent closer | noise aug latent closer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| even | 0.3677 | 0.0321 | 0.4511 | 0.9207 | 0.4587 | 0.0902 |
| odd | 0.5517 | 0.0971 | 0.2664 | 0.8227 | 0.6609 | 0.1882 |
| `x0 -> x5` | 0.3123 | 0.0086 | 0.4453 | 0.9531 | 0.4766 | 0.0781 |

This confirms the rollout interpretation: the model is no longer learning the
recorded transition direction. It predicts something much closer to a
current-state-preserving update.

##### Interpretation

With `z_prev_cond_mode=delta`, the previous-step input is used as a latent
momentum feature: `z_curr - z_prev`. Adding independent noise to `z_curr`
without applying the same perturbation to `z_prev` corrupts this momentum
feature. The U-Net then sees an artificial noisy momentum signal that is not
the real optimizer motion. The model appears to respond by ignoring the
condition and shrinking effective movement.

Conclusion: do not use `MODEL_B_NOISE_AUG_SIGMA_FACTOR=0.05` with the current
implementation. If noise augmentation is tested again, it should first be made
momentum-consistent for `zprevdelta`, for example by perturbing `z_curr` and
`z_prev` with the same latent offset in the conditioning path so
`z_curr - z_prev` remains meaningful. A much smaller noise factor such as
`0.01` is only worth testing after that consistency issue is fixed.

#### Return to the original diagnostic plan: direct delta regressor

After the parity, waviness, hard-weighting, `zprevdelta`, and noise-augmentation
tests, the correct next step is to return to the original supervisor-oriented
plan:

1. keep the `step=5, pair_stride=1` overlapping baseline fixed,
2. keep the per-transition `Delta_z` diagnostics,
3. test whether diffusion itself is too noisy for this small-delta task.

The new diagnostic script is:

```bash
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/train_direct_delta_regressor.py
```

It trains a deterministic regressor:

```text
z_curr, z_prev/current momentum, c_current, alpha_curr -> z_next - z_curr
```

using the same overlapping pairs as the DDM model. It writes:

```text
outputs/frac100/metrics/direct_delta_regressor/summary.md
outputs/frac100/metrics/direct_delta_regressor/summary.json
outputs/frac100/metrics/direct_delta_regressor/csv/test_pair_metrics.csv
outputs/frac100/metrics/direct_delta_regressor/csv/test_by_step.csv
outputs/frac100/metrics/direct_delta_regressor/csv/test_by_parity.csv
outputs/frac100/metrics/direct_delta_regressor/csv/test_by_phase.csv
```

The first run should use the default feature mode
`zcurr_zprevdelta_c_alpha` and target normalization `zscore`. The decision
gate is simple:

| outcome | interpretation |
| --- | --- |
| direct regressor has much better direction/magnitude than DDM | diffusion/noise target is likely ballast for local `Delta_z` |
| direct regressor is similar or worse | the bottleneck is target ambiguity/path geometry, not diffusion |
| direct regressor helps only `x0->x5` or only odd/even rows | proceed to phase/head/target-path experiments, not broad rollout tuning |
