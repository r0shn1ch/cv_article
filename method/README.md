# Training and video reconstruction

From the repository root, run the following checks with Python and NumPy installed.

```bash
python verify_results.py
python check_tables.py
python check_synthetic.py
python check_background.py
```

The first two scripts aggregate the VORD results, recompute the seven tables, check paired comparisons and verify example order against the training logs. The other scripts check the synthetic validation loss, Blender annotations, occlusion comparisons and lower bound on the error reduction from colour correction. All four run on saved measurements without retraining.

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

For each run, the [training directory](../measurements/training/) contains the example schedule in JSON and the loss and learning rate in CSV. In the prefilled run, odd-numbered examples used velocity prediction loss. Even-numbered examples used latent reconstruction loss with a temporal difference term. AdamW updated the parameters after every four examples.

The full method uses the checkpoint selected on 34 PROVE-M clips after 176 examples, or 44 updates. The [selection record](../measurements/selection.json) and [frozen settings and checksums](../measurements/freeze.json) precede the VORD evaluation.

## Evaluation after generation

The [hidden-region score](loss14.py) uses [spatial and temporal correspondences](paired9.py). Its temporal term contributes at most one quarter of the spatial term. We evaluated this criterion on completed videos. The adapter training runs used the two objectives in [adaptation.py](adaptation.py).

| Paper tables | Measurements |
|---|---|
| I and II. VORD comparison | [Per clip](../measurements/scores.csv) and [per frame of clip 036](../measurements/vord036_frames.csv) |
| III and IV. Occlusion duration and area | [Paired scenes](../measurements/pairs.csv) and [occluding screens](../measurements/screen.csv) |
| V. Real footage with an added post | [Colour](../measurements/hybrid.csv) and [masks and boundaries](../measurements/segmentation.csv) |
| VI. Controlled distortions | [Per object](../measurements/defects.csv) |
| VII. Agreement with the SSIM ranking | [Parameter selection](../measurements/validation.csv) and [held-out scenes](../measurements/holdout.csv) |
