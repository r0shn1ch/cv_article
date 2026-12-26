# Paired scenes for selective object removal

A. K. Miroshnichenko and P. I. Ibragimov generated 2,700 scenes with 5,400 object trajectories across 30 types. The [manifest](manifest.csv) lists every scene. We split the data by environment configuration so each of the 300 configurations belongs to only one split. Each clip contains 33 frames at 256 × 144 pixels and 12 fps.

![Input and both removal references](preview.gif)

This directory contains one complete NPZ example from each split. The [full collection on Hugging Face](https://huggingface.co/datasets/r0shn1ch/cv-article-remove-objects) also includes real footage and controlled occlusions. To read the test example, run the following code from this directory.

```python
import numpy as np

with np.load("test/s2430.npz", allow_pickle=False) as d:
    x = d["x"]
    target = d["mask"] == 1
    hidden = d["opened"] == 1
    without_a = x ^ d["deltaA"]
    without_b = x ^ d["deltaB"]
```

The input is `x`. The array `mask` identifies visible objects. The array `opened` marks the pixels where removing one object reveals the other. Label 1 refers to removing A and label 2 to removing B. A bitwise XOR with the corresponding delta reconstructs the reference losslessly.

## Blender

Open [paired_scenes.blend](blender/paired_scenes.blend) in Blender 5.3.1 to inspect three animated test scenes. Select the road, conveyor or railway scene. The `input` camera reproduces the original view, and `overview` shows the scene from above. The timeline marker `Paper` identifies the frame used in the paper.

| Scene | Object A | Object B | Frame |
|---|---|---|---:|
| s2698 | Ambulance | Bus | 16 |
| s2525 | Drum | Crate | 22 |
| s2513 | Railcar | Locomotive | 14 |

![Blender views, input frames, paired references and hidden regions](../figures/en/paired_targets.png)

The [geometry code](generator/worlds.py) is the same code used to produce the dataset. The [scene descriptions](blender/scenes.json) record the camera and object trajectories, seeds and archive checksums. The [reference masks](blender/masks.npz) let you check the geometry without downloading videos or model weights.

Run this command from the repository root in a separate Blender process. Use a new or empty output directory.

```bash
blender -b --factory-startup --disable-autoexec -t 3 --python-exit-code 1 --python dataset/blender/reproduce.py -- output
```

The command creates three overview images, a Blender file and a table of results. Append `--frames` after `output` to render all 99 animation frames. Use `--no-render` to check geometry without rendering, or `--quick` to check one frame per scene.

A pixel belongs to hidden region H if its camera ray hits A first and would hit B with A removed. The [frame-level results](../measurements/blender_check.csv) report intersections and unions of the two H masks and differences between object maps. Summing over the 99 frames gives an intersection of 83,377 pixels and a union of 83,385 pixels, for an IoU of 0.99990.

## Generate a training example

The [generator](generator/generate.py) makes three OpenGL passes with the same camera and lighting. The [manifest](manifest.csv) records the object pair, split, colours, overlap and checksums for every scene.

To generate one scene, run the commands below from the repository root with an OpenGL context available. The upper endpoint is exclusive.

```bash
python -m pip install numpy moderngl opencv-python
python dataset/generator/generate.py 2698 2699
```

The output goes to `dataset/generator/dataset/test/`. To generate all scenes, use the range `0 2700`, then run `python dataset/generator/verify_dataset.py`. The generator checks for at least 45 GB of free space before processing a scene. Graphics drivers may rasterise edges differently. Use the manifest checksums to verify the published archives.
