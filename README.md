# Stereo Disparity Estimation

Comparison of classical and deep learning-based stereo matching algorithms.

This project is developed as part of the **Imaging Beyond Consumer Cameras** course. It focuses on evaluating stereo matching methods in terms of disparity estimation accuracy, robustness, and computational efficiency.

## 1. Project Overview

Stereo matching estimates the horizontal displacement (*disparity*) between corresponding pixels in two rectified images captured from different viewpoints.

The resulting disparity map represents the geometric relationship between the left and right views and can be used for depth estimation and 3D reconstruction.

Our main research question is:

**How do classical and deep learning-based stereo matching algorithms compare in accuracy, robustness, and computational efficiency, particularly in low-texture regions?**

The project currently includes two classical stereo matching algorithms implemented using OpenCV:

- **StereoBM** — local block matching.
- **StereoSGBM** — semi-global block matching with smoothness constraints.

Future experiments will include deep learning-based approaches such as RAFT-Stereo.

## 2. Dataset

We use the [Spring Stereo Dataset](https://spring-benchmark.org/), a synthetic dataset containing stereo image sequences and ground-truth disparity maps.

Each stereo pair consists of:

- **Left image** — reference image.
- **Right image** — corresponding image from a different viewpoint.
- **Ground-truth disparity** — reference disparity values used for quantitative evaluation.

### Dataset Structure

The current pipeline uses the following Spring training data:

```text
dataset/
├── train_frame_left/
│   └── train/
│       └── 0001/
│           └── frame_left/
│               ├── frame_left_0001.png
│               └── ...
├── train_frame_right/
│   └── train/
│       └── 0001/
│           └── frame_right/
│               ├── frame_right_0001.png
│               └── ...
└── train_disp1_left/
    └── train/
        └── 0001/
            └── disp1_left/
                ├── disp1_left_0001.dsp5
                └── ...
```

The `.dsp5` files contain ground-truth disparity in HDF5 format.

The original stereo images have a resolution of **1920 × 1080 pixels**. The ground-truth disparity maps have twice the spatial resolution in each dimension (3840 × 2160).

To align the ground truth with the stereo images, the pipeline subsamples the disparity map by a factor of two. Disparity values are then scaled when the input images are resized.

### Data Preparation

Download the left images, right images, and ground-truth disparity files from the Spring benchmark website.

Extract the following archives into a common dataset directory:


- **[train_frame_left.zip](https://darus.uni-stuttgart.de/file.xhtml?persistentId=doi:10.18419/DARUS-3376/14&version=2.0)**
- **[train_frame_right.zip](https://darus.uni-stuttgart.de/file.xhtml?persistentId=doi:10.18419/DARUS-3376/15&version=2.0)**
- **[train_disp1_left.zip](https://darus.uni-stuttgart.de/file.xhtml?persistentId=doi:10.18419/DARUS-3376/2&version=2.0)**


The dataset does not need to be stored inside the GitHub repository.

**Important:** The three data components must contain matching scene and frame identifiers.

## 3. Project Structure

```text
stereo-disparity-project/
├── stereo_pipeline.py
├── run_experiment.py
├── requirements.txt
├── README.md
└── .gitignore
```

Generated experiment results, Python virtual environments, IDE configuration files, and downloaded datasets are excluded from version control.

### `stereo_pipeline.py` — Core Processing Pipeline

This module contains the main functionality required to process and evaluate stereo image pairs.

Its responsibilities include:

**Dataset loading**
- Locate matching left images, right images, and ground-truth disparity maps.
- Load data from the Spring Dataset.
- Organize samples by scene and frame identifiers.

**Preprocessing**
- Resize stereo images to the selected resolution.
- Align and scale ground-truth disparity values.
- Prepare images for stereo matching.

**Disparity estimation**
- Run the selected stereo matching algorithms.
- Convert predicted disparity values into pixel units.
- Measure processing time.

**Evaluation**
- Compare predicted disparity with ground truth.
- Calculate evaluation metrics.
- Handle invalid ground-truth and predicted disparity values.
- Use a common valid evaluation region for classical stereo matching.

**Visualization**
- Generate predicted disparity maps.
- Visualize pixel-wise estimation errors.
- Save comparison figures for qualitative analysis.

The main purpose of this module is to provide reusable processing and evaluation functionality.

### `run_experiment.py` — Experiment Configuration and Execution

This script is the main entry point for running experiments.

It controls:

- Dataset location.
- Number of scenes.
- Number of frames selected per scene.
- Image scale and disparity search range.
- Stereo matching methods and their parameters.
- Experiment name and output directory.

It uses the functionality implemented in `stereo_pipeline.py` to process the selected stereo pairs and save the results.

**In short:**

- `stereo_pipeline.py` defines **how data is processed and evaluated**.
- `run_experiment.py` defines **which experiment is executed and with which settings**.

## 4. Processing Workflow

The experiment follows these main stages:

```text
Spring Stereo Dataset
         |
         v
Dataset Loading
(Left + Right + Ground Truth)
         |
         v
Preprocessing
(Resize and Disparity Alignment)
         |
         v
Stereo Matching
(StereoBM / StereoSGBM)
         |
         v
Predicted Disparity Maps
         |
         v
Evaluation Against Ground Truth
(EPE, Bad-3, Coverage, Runtime)
         |
         v
Results and Visualizations
(CSV, PNG, Experiment Configuration)
```

The ground-truth disparity is used only for evaluation, not as an input to the stereo matching algorithms.

## 5. Installation

### Requirements

- Python
- OpenCV
- NumPy
- Matplotlib
- h5py

The complete package dependencies are listed in `requirements.txt`.

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/stereo-disparity-project.git
cd stereo-disparity-project
```

### Create a Virtual Environment

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## 6. Running an Experiment

Experiments are launched through `run_experiment.py`.

### Example 1: Small Test

Run both classical algorithms on two scenes with one frame per scene:

```bash
python run_experiment.py \
  --data "/path/to/dataset" \
  --num-scenes 2 \
  --frames-per-scene 1 \
  --max-disp 256 \
  --name quick_test
```

This is useful for checking that the dataset can be loaded and the evaluation pipeline works.

### Example 2: Classical Baseline Experiment

Our preliminary experiment evaluates three frames from each of ten scenes:

```bash
python run_experiment.py \
  --data "/path/to/dataset" \
  --num-scenes 10 \
  --frames-per-scene 3 \
  --max-disp 256 \
  --name classical_baseline_30
```

Experiment configuration:

| Parameter | Value |
|---|---|
| Number of scenes | 10 |
| Frames per scene | 3 |
| Total stereo pairs | 30 |
| Input resolution | 960 × 540 |
| Image scale | 0.5 |
| Disparity search range | 256 |
| StereoBM block size | 15 |
| StereoSGBM block size | 5 |

Each stereo pair is processed independently by both algorithms.

The resulting metrics are calculated per stereo pair and then aggregated by scene and across scenes.

### Experiment Parameters

| Argument | Description |
|---|---|
| `--data` | Path to the Spring Dataset |
| `--num-scenes` | Number of sequences to evaluate |
| `--frames-per-scene` | Number of frames sampled from each sequence |
| `--max-disp` | Number of disparity candidates used by the classical algorithms |
| `--name` | Name of the experiment and its results directory |

The remaining settings, including the image scale, available methods, and algorithm-specific parameters, are configured in `run_experiment.py`.

## 7. Experiment Outputs

The generated files are stored in the `results/` directory.

Example:

```text
results/
└── classical_baseline_30/
    ├── metrics.csv
    ├── summary_by_scene.csv
    ├── summary_overall.csv
    ├── run_config.json
    ├── scene_0001_.../
    │   └── comparison.png
    └── ...
```

### Output Files

| File | Description |
|---|---|
| `metrics.csv` | Evaluation metrics for each frame and algorithm |
| `summary_by_scene.csv` | Metrics aggregated across selected frames of each scene |
| `summary_overall.csv` | Overall performance aggregated across scenes |
| `run_config.json` | Experiment settings and selected stereo pairs |
| `comparison.png` | Visualization of stereo images, predicted disparity, ground truth, and errors |

### Understanding the Metrics

**End-Point Error (EPE)**

The mean absolute difference between predicted and ground-truth disparity, measured in pixels.

Lower values indicate better accuracy. In the current implementation, EPE is calculated over pixels with valid ground truth and valid predictions.

**Bad-3 Pixel Rate**

The percentage of evaluated pixels where the disparity error exceeds three pixels. Invalid algorithm predictions inside the evaluation region are also counted as failures.

Lower values are better.

**Prediction Coverage**

The percentage of evaluated pixels for which the algorithm provides a valid disparity estimate.

Higher values are generally better. Coverage should be considered together with EPE and Bad-3.

**Runtime**

The processing time required to estimate disparity for one stereo pair.

Lower values indicate faster execution.

### Evaluation Region

The classical algorithms are evaluated within a common geometrically valid disparity region.

This excludes image borders where the configured disparity search cannot be performed completely. Invalid predictions inside the evaluation region are still treated as failures.

Full-frame statistics are also recorded for reference.

## 8. Preliminary Results

The following results were obtained from 30 stereo pairs across 10 Spring sequences.

| Metric | StereoBM | StereoSGBM |
|---|---:|---:|
| Mean EPE | 4.20 px | **2.19 px** |
| Bad-3 | 13.58% | **9.08%** |
| Coverage | 93.94% | **96.53%** |
| Runtime | **8.15 ms** | 20.28 ms |

StereoSGBM achieved lower average disparity error and better prediction coverage, while StereoBM was approximately 2.5 times faster.

These results represent a preliminary classical baseline rather than a complete benchmark.

## 9. Continuing Development

The project is structured to support additional stereo matching algorithms and evaluation experiments.

### Adding a New Stereo Matching Algorithm

To extend the pipeline with another method, the following steps are recommended:

1. **Integrate the model:** add a prediction function or model wrapper to the processing pipeline.
2. **Standardize the output:** ensure that predictions use the same spatial resolution and disparity units as the ground truth.
3. **Update the experiment runner:** register the new method and add any necessary model parameters.
4. **Reuse the evaluation:** calculate the same metrics for the new method.
5. **Compare results:** evaluate the method using the same stereo pairs and a clearly documented evaluation protocol.

For a deep learning model, additional dependencies, pretrained weights, and device-specific inference settings may be required.

### Future Experiments

**Deep Learning Comparison**

Integrate RAFT-Stereo and compare its predictions with the classical baselines.

**Low-Texture Region Analysis**

Identify image regions containing little visual texture and calculate evaluation metrics separately for textured and low-texture areas.

**Robustness Evaluation**

Apply controlled image transformations, including Gaussian noise, blur, and brightness changes, to investigate their influence on disparity estimation.

**Computational Efficiency**

Compare processing time, hardware requirements, and disparity accuracy across different stereo matching approaches.

## 10. Notes on Reproducibility

For reproducible experiments:

- Use the same stereo pairs when comparing algorithms.
- Keep image resolution and disparity units consistent.
- Use a fixed disparity search range for comparable classical baselines.
- Record algorithm settings in the experiment configuration.
- Report EPE together with prediction coverage.
- Document the hardware used for runtime measurements.
- Do not use ground truth to select prediction parameters during benchmark evaluation.

The generated `run_config.json` records the selected pairs and experiment settings, making it easier to reproduce previous runs.

## 11. Project Status

**In progress.**

Completed:
- Spring Dataset integration.
- Classical StereoBM and StereoSGBM baselines.
- Disparity estimation and evaluation pipeline.
- Quantitative metrics and visual comparisons.
- Initial experiments on 30 stereo pairs.

Planned:
- Deep learning-based stereo matching.
- Low-texture region evaluation.
- Robustness experiments.
- Extended comparison and analysis.

## 12. References

- [Spring Stereo Benchmark](https://spring-benchmark.org/)
- [OpenCV StereoBM Documentation](https://docs.opencv.org/4.x/d9/dba/classcv_1_1StereoBM.html)
- [OpenCV StereoSGBM Documentation](https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html)
- [RAFT-Stereo GitHub Repository](https://github.com/princeton-vl/RAFT-Stereo)