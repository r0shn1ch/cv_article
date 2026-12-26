# Selective Video Object Removal with LoRA and Background Correction for CASPER-Wan

**A. K. Miroshnichenko and P. I. Ibragimov** · Department of Engineering Cybernetics, MISIS University

**[English paper (PDF)](https://raw.githubusercontent.com/r0shn1ch/cv_article/main/article-en.pdf)** · **[Russian paper (PDF)](https://raw.githubusercontent.com/r0shn1ch/cv_article/main/article.pdf)** · [Dataset on Hugging Face](https://huggingface.co/datasets/r0shn1ch/cv-article-remove-objects) · [Watch three comparisons (MP4)](https://raw.githubusercontent.com/r0shn1ch/cv_article/main/media/vord.mp4)

| Edition | Read on GitHub | LaTeX source | Build |
|---|---|---|---|
| English | [article-en.pdf](article-en.pdf) | [article-en.tex](article-en.tex) | [![English paper build](https://github.com/r0shn1ch/cv_article/actions/workflows/english.yml/badge.svg)](https://github.com/r0shn1ch/cv_article/actions/workflows/english.yml) |
| Russian | [article.pdf](article.pdf) | [article.tex](article.tex) | [![Russian paper build](https://github.com/r0shn1ch/cv_article/actions/workflows/build.yml/badge.svg)](https://github.com/r0shn1ch/cv_article/actions/workflows/build.yml) |

A white bus passes in front of a yellow bus, hiding its windows and the letters on its side. Removing the white bus should reveal those details and keep them stable as the scene changes. The example below shows all 33 frames of VORD clip 036.

![Input and reference above, CASPER-Wan and the full method below, synchronised over all 33 frames](media/bus.gif)

The lower left shows the original CASPER-Wan output. The lower right shows the same model with a trained LoRA adapter, an initial fill from aligned frames and a final colour correction. On this clip, mean absolute colour error inside the removal mask fell from 0.04347 to 0.02351, a **45.9% reduction**.

[Download the bus comparison (MP4)](https://raw.githubusercontent.com/r0shn1ch/cv_article/main/media/vord-036.mp4)

### A closer look at the lettering

![Frame 16 and the same enlarged region of the bus in the baseline, reconstruction and reference](figures/en/bus_close.png)

In frame 16, the white bus completely covers the letters VIP. Each enlarged view shows the same 47 × 26 pixel region. The full method reduced mean absolute colour error in that window by **48.5%** relative to CASPER-Wan (0.05059 to 0.02606).

How much of a local error shows up in the overall score? In a separate control, we shifted the reference image one pixel to the right inside this window and left the rest of the frame unchanged. The error was **0.03936** in the window and **0.00615** across the mask. Only 1,222 of the 7,826 masked pixels were inside the window. [Reproduce both measurements](check_detail.py) using the [small archive of crops and the mask](measurements/vord036_detail.npz).

![Mean absolute colour error inside the removal mask by frame in clip 036](figures/en/time_mae.png)

The [frame measurements](measurements/vord036_frames.csv) show lower error in all 29 frames in which the white bus is visible. The bus is outside the image in the last four frames.

## Comparison with ProPainter, ROSE and CASPER-Wan

![Reconstruction of lettering on a bus, flowers behind a fence and stripes on a post](figures/en/comparison_real.png)

The rows show the side of the bus, flowers and the arches of a fence behind a pedestrian, and a striped post. Relative to CASPER-Wan, the full method reduced masked error over the **entire clips** by **45.9%**, **47.0%** and **50.3%**, respectively. The [crop coordinates and frame measurements](measurements/details.csv) identify each detail.

[Download all three comparisons (MP4)](https://raw.githubusercontent.com/r0shn1ch/cv_article/main/media/vord.mp4) · 33 frames per clip, played at 5 fps.

## Results on 50 VORD videos

The full method achieved a mean absolute colour error of **0.02292** inside the removal mask. We normalised RGB channels to the range [0, 1], averaged the error within each clip and gave each clip equal weight. The intervals below come from 20,000 paired bootstrap samples.

| Baseline | Baseline masked MAE | Reduction with the full method | Paired 95% CI | Clips improved |
|---|---:|---:|---:|---:|
| CASPER-Wan | 0.03200 | **28.39%** | 14.54–40.92% | 46 of 50 |
| ROSE | 0.05877 | **61.01%** | 46.34–71.38% | 49 of 50 |
| ProPainter | 0.05135 | **55.37%** | 37.39–68.05% | 47 of 50 |

Relative to CASPER-Wan, edge error inside the mask fell by **40.73%**. This measures the mean absolute difference between Sobel derivatives of the reconstructed and reference luminance. Edge error decreased in 48 of the 50 clips. [Per-clip measurements](measurements/scores.csv)

### How the method works

1. **Align frames and fill the mask.** We estimate camera motion from points outside the mask. For each visible background point, we combine observations from other frames with a local interpolation.
2. **Generate the missing region.** A rank-8 LoRA adapter modifies the query and value projections in 30 self-attention blocks of CASPER-Wan. The adapter has 1,474,560 trainable parameters.
3. **Refine the colour.** We compare the generated pixels with the aligned observations. The correction weight depends on the number of observations, their dispersion and their agreement with the model prediction.

The correction contributed most of the colour improvement. For a fixed adapter, it reduced mean masked error by **27.38%**. With input preparation and correction held fixed, adding LoRA reduced colour error in 35 of 50 clips and edge error in 33. Mean colour error fell by 0.076% (95% CI −0.004% to 0.139%) and mean edge error by 0.099% (95% CI 0.035% to 0.171%).

Of the 11 variants in Table I, LoRA with correction and no initial fill gave the lowest masked colour error. The full method gave the lowest edge error. Relative to the former configuration, it reduced edge error by 7.75% and frame-to-frame error by 5.51%.

<details>
<summary>Lower bound and observed reduction after correction</summary>

The [measurements for all 50 videos](measurements/correction.csv) give a positive lower bound on the reduction for 41 clips. After rounding to 8-bit colour, the observed error fell in 47 clips.

![Each point represents one VORD clip. The dashed line marks equality between the bound and the observed reduction.](figures/en/bound.png)

</details>

## How we generated the training references

![Blender overview, input video and both reference videos](media/blender.gif)

[Watch the scenes (MP4)](https://raw.githubusercontent.com/r0shn1ch/cv_article/main/media/blender.mp4) · [Download the Blender file](https://raw.githubusercontent.com/r0shn1ch/cv_article/main/dataset/blender/paired_scenes.blend) · [Reproduce the geometry check](dataset/README.md#blender)

Two objects pass each other in each scene. A Python program builds the environment and controls the camera and object trajectories. OpenGL renders the same frame three times, first with both objects, then without the nearer object A and then without the farther object B. Each removal also removes that object's shadow.

We reconstructed the geometry and motion of three test scenes in Blender. The top left view shows both objects in Blender. The remaining panels show the corresponding dataset frames. Mask H identifies the part of B revealed by removing A. A [ray-based check from the Blender camera](measurements/blender_check.csv) gave an aggregate IoU of **0.99990** for H over 99 frames.

![Blender views in the first column and the hidden regions of object B in the last](figures/en/paired_targets.png)

### Two removal tasks per scene

One epoch covered 4,320 examples from 2,160 training scenes. We evaluated both removal tasks on 12 separate validation scenes with the noise and noise level fixed. Mean latent velocity prediction loss across those 24 tasks fell from 0.05562 to 0.04151, a **25.37% reduction**. This experiment measures synthetic validation loss. The real-video comparison above uses a separate adapter selected on PROVE-M.

![Validation loss during training for each removal task](figures/en/syn_loss.png)

[Training log](measurements/training/syn.csv) · [Seven checkpoints per task](measurements/syn_validation.csv)

## How long can an object stay hidden?

![Left, the object is hidden for 28 of 33 frames. Right, it is hidden for the entire clip.](media/occlusion.gif)

The left clip shows the object in five frames. The right clip hides it throughout. The two clips share the same central input frame, reference video and evaluation region in frame 17. We ran the original CASPER-Wan with the same initial noise for both clips in each pair. With five visible frames, mean error fell by **80.2% in the central frame** and **80.6% over the hidden region across the clip**.

[Watch the experiment (MP4)](https://raw.githubusercontent.com/r0shn1ch/cv_article/main/media/occlusion.mp4) · [Frame 17](figures/en/occlusion.png) · [Matched-frame measurements](measurements/matched_frame.csv) · [All 104 variants](measurements/screen.csv)

## Data and annotations

[Full dataset on Hugging Face](https://huggingface.co/datasets/r0shn1ch/cv-article-remove-objects) · [Three sample scenes in this repository](dataset/)

| Collection | Contents | Purpose |
|---|---|---|
| Synthetic 3D scenes | 2,700 scenes, 5,400 tracks, 30 object types, 300 environment configurations | 2,160 training scenes with two removal tasks each, 270 validation scenes and 270 test scenes |
| Controlled occlusions | 36 pairs and 104 screen variants | Vary occlusion duration and area |
| Real footage | 209 clips, 266 annotated tracks | Test the evaluation criterion on controlled distortions |
| Hybrid clips | 22 of those 209 clips with a moving post added | Compare the reconstruction with the original footage behind the post |
| [VORD](https://huggingface.co/datasets/zangxh/VORD) | 50 real video pairs | External evaluation after parameter selection |

The original footage gives the true colour at every pixel hidden by the post. Each row shows the reference, the input with the post, the original CASPER-Wan reconstruction and the predicted mask. The white area shows the network’s prediction on the reconstruction. The blue outline marks the annotation on the reference frame.

![Original, occluded and reconstructed views of a bird and a giraffe, followed by the predicted masks with annotated boundaries in blue](figures/en/detection.png)

[Check the masks in Figure 8](measurements/fig8_masks.npz) · [Per-frame measurements](measurements/segmentation.csv)

## Verify the results and build the papers

Run these commands from the repository root. The checks use the saved measurements and run on the CPU with Python and NumPy.

```bash
python -m pip install numpy
python verify_results.py
python check_tables.py
python check_synthetic.py
python check_background.py
python check_detail.py
```

[Method and training](method/) · [Training logs](measurements/training/) · [Seven-table check](check_tables.py) · [Checkpoint selection](measurements/selection.json) · [Fixed settings and hashes](measurements/freeze.json) · [Summary](measurements/summary.json)

The repository includes the evaluation code and measurements. Running model inference separately requires the original models and weights. For the paper builds, GitHub Actions uses Tectonic 0.17.0, Times New Roman and Courier New. To build both PDFs locally with the same layout, install those dependencies and run the following commands.

```bash
tectonic article-en.tex
tectonic article.tex
```

The two PDF links at the top follow the files on the `main` branch. [GitHub Actions](https://github.com/r0shn1ch/cv_article/actions) also provides the PDFs for individual builds.

### Image and video credits

Clips 005, 036 and 045 come from [VORD](https://huggingface.co/datasets/zangxh/VORD) under [Apache 2.0](media/Apache-2.0.txt). We resized the excerpts, placed them alongside model outputs and added panel labels. The control archive contains cropped reference and output pixels from frame 16 of clip 036 and the corresponding removal mask. The segmentation example uses Robert Nunnally's [Vermillion Flycatcher, Rillito River Park, Tucson, Arizona, April 22, 2018](https://archive.org/details/Flickr-27763747778) and Regina Hart's [Giraffe](https://archive.org/details/Flickr-27577050969) under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). We added masks, an occluder and the reconstruction. The [environment credits](https://huggingface.co/datasets/r0shn1ch/cv-article-remove-objects/blob/main/controls/CREDITS.csv) list the [Poly Haven](https://polyhaven.com/license) sources.

The class and example from the [department template](https://github.com/sadekovlar/misis-article-latex) are distributed under [LPPL 1.3c](LICENSE).
