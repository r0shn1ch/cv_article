# Training and video reconstruction

From the repository root, run the following checks with Python and NumPy installed.

```bash
python verify_results.py
python check_tables.py
python check_synthetic.py
python check_background.py
python check_detail.py
```

The first two scripts aggregate the VORD results, recompute the seven tables, check paired comparisons and verify example order against the training logs. The next two scripts check the synthetic validation loss, Blender annotations, occlusion comparisons and lower bound on the error reduction from colour correction. The final script checks the lettering example in Fig. 1. All five run on saved measurements without retraining.

## Processing steps

1. [Frame alignment](consensus.py) estimates translation and scale changes from points outside the mask. It records the median colour, number of observations and colour dispersion for each point.
2. [Initial fill](hinting.py) combines aligned background observations with local interpolation before the model encodes the video.
3. [CASPER-Wan adaptation](adaptation.py) adds a pair of rank-8 matrices to each query and value projection in 30 self-attention blocks, for 1,474,560 trainable parameters. The `add` function takes a model already loaded into memory. Inference requires [CASPER-Wan](https://github.com/gen-omnimatte/gen-omnimatte-public), its encoders, trained weights and PyTorch. The module implements the computations and does not download weights.
4. [Brightness sampling](quantile.py) and [colour correction](temporal.py) refine the prediction inside the mask using frames where the background point was visible. The reference video is used for evaluation.

## Training runs

| Log | Input | Objective | Examples |
|---|---|---|---:|
| [syn](../measurements/training/syn.csv) | Two removal tasks per synthetic scene | Velocity prediction | 4,320 |
| [control](../measurements/training/control.csv) | Real footage | Velocity prediction | 350 |
| [feedback](../measurements/training/feedback.csv) | Real footage | Alternating velocity and reconstruction losses | 350 |
| [hinted](../measurements/training/hinted.csv) | The same footage with prefilled masks | Alternating velocity and reconstruction losses | 350 |

For each run, the [training directory](../measurements/training/) contains the example schedule in JSON and the loss and learning rate in CSV. In the prefilled run, odd-numbered examples used velocity prediction loss. Even-numbered examples used latent reconstruction loss with a temporal difference term. AdamW used groups of four examples, with two examples in the last group of each 350-example run.

The full system uses the adapter trained on real clips with prefilled masks. We compared two checkpoints on [34 PROVE-M clips](../measurements/adapter_validation.csv) before the final correction. For each of three errors, we divided the mean for the adapter by the mean without the adapter, using the same initial fill. We weighted the ratios by 0.65 for masked colour, 0.15 for colour outside the mask and 0.20 for frame-to-frame changes. The checkpoint after 176 examples (44 updates) scored lower than the one after 350. The [selection record](../measurements/selection.json) and [frozen settings and checksums](../measurements/freeze.json) precede the VORD evaluation.

To verify how observation count affects the correction, run `python method/temporal.py` from the repository root. This small numerical example checks the zero-, one- and two-observation cases and a pixel outside the mask.

## Reading the comparison table

The second group in Table I uses the original input. The rows correspond to `synthetic`, `lora`, `base_temporal` and `temporal` in [the saved scores](../measurements/scores.csv). The last two apply the correction without and with the real-video adapter, respectively. The third group uses prefilled masks and a background description. In order, the rows correspond to `hint`, `hint_lora`, `hint_corrected` and `full`. The real-video adapters for these two groups were trained separately. All 11 rows use the same 50 VORD clips, with equal weight per clip.

### Recomputing colour and edge scores from model outputs

The default checks use the published per-clip scores. If you have the uncompressed inference outputs, install OpenCV as well and run `python check_tables.py --raw <directory>` from the repository root. This optional check recomputes all 2,200 measurements in Table I before averaging. It uses the original mask for all methods and applies the correction to four of the eleven variants.

The input directory follows the same convention as `check_background.py --raw`. For each three-digit clip number, `real/000.npz` holds the RGB reference `gt` and the binary mask `m`. `pred/<variant>/000.npy` holds the uncompressed uint8 RGB predictions with shape (frames, height, width, channels). Use the seven variants `wide`, `rose`, `propainter`, `synthetic`, `lora`, `hint` and `hint_lora`. The two sets of auxiliary observations are `temporal/000.npz` (key `v`) and `quantiles/000.npy`. The raw model outputs are separate from the public measurement files.

## Evaluation after generation

The [hidden-region score](loss14.py) uses [spatial and temporal correspondences](paired9.py). Its temporal term contributes at most one quarter of the spatial term. We evaluated this criterion on completed videos. The adapter training runs used the two objectives in [adaptation.py](adaptation.py).

| Paper tables | Measurements |
|---|---|
| I and II. VORD comparison | [Per clip](../measurements/scores.csv) and [per frame of clip 036](../measurements/vord036_frames.csv) |
| III and IV. Occlusion duration and area | [Paired scenes](../measurements/pairs.csv) and [occluding screens](../measurements/screen.csv) |
| V. Real footage with an added post | [Colour](../measurements/hybrid.csv) and [masks and boundaries](../measurements/segmentation.csv) |
| VI. Controlled distortions | [Per object](../measurements/defects.csv) |
| VII. Agreement with the SSIM ranking | [Parameter selection](../measurements/validation.csv) and [held-out scenes](../measurements/holdout.csv) |

## Detail in Fig. 1

The [detail check](../check_detail.py) reads a [reference crop, two model outputs and the removal mask](../measurements/vord036_detail.npz) for frame 16 of VORD clip 036. Frame numbers start at 1. Pixel coordinates start at 0. The comparison window is `y = 53:79, x = 119:166` in NumPy slice notation. The reference includes one additional column at the left edge.

For the reconstruction comparison, the script measures the RGB mean absolute error of each prediction against the same reference on a scale from 0 to 1. For the one-pixel control, it replaces each reference pixel in the window with the reference pixel immediately to its left. Outside the window, the error is zero. The sum of absolute differences is therefore identical in both regions. Averaging over the whole mask scales the local value by 1,222 / 7,826.

## Masks in Figure 8

The [mask archive](../measurements/fig8_masks.npz) contains the annotations and the YOLO11s-seg predictions on the reference and reconstructed frames of clips h001 and h017. The original CASPER-Wan processed these clips in 16 steps with the exact removal mask. Frame 17 corresponds to row index 16 for each clip in [the segmentation measurements](../measurements/segmentation.csv). The network used an input size of 512 pixels, a confidence threshold of 0.27, at most 16 detections and masks at the original resolution. Among detections of the annotated class we chose the one with the highest mask IoU. The figure shows crops. Both mask and boundary metrics use the full frame.

The [table checks](../check_tables.py) recover both IoU values from the archived masks using NumPy. They also recompute the adapter selection from the per-clip validation errors.
