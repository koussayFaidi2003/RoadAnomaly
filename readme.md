# 🚗 Road Anomaly Detection & Segmentation

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![SMP](https://img.shields.io/badge/Segmentation--Models--PyTorch-U--Net-success.svg)](https://github.com/qubvel/segmentation_models.pytorch)
[![Gradio](https://img.shields.io/badge/Demo-Gradio%20Web%20UI-orange.svg)](https://gradio.app/)
[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC%20BY--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/4.0/)

An end-to-end deep learning semantic segmentation pipeline designed to detect unexpected road hazards and safety-critical obstacles for autonomous driving systems.

<p align="center">
  <img src="frames/animals06_sheep_roads_lambs.webp" alt="Road Anomaly Example" width="600"/>
</p>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Dataset Details](#-dataset-details)
- [Project Architecture](#-project-architecture)
- [Installation & Setup](#-installation--setup)
- [Step-by-Step Execution & Testing Guide](#-step-by-step-execution--testing-guide)
  - [Step 1: Test & Verify the Dataset](#step-1-test--verify-the-dataset)
  - [Step 2: Test & Verify the Model Architecture](#step-2-test--verify-the-model-architecture)
  - [Step 3: Training (Single Model vs. Multi-Model Benchmark)](#step-3-training)
    - [Option A: Train a Single Model (train.py)](#option-a-train-a-single-model)
    - [Option B: Automated Multi-Model Benchmark (run_experiments.py)](#option-b-automated-multi-model-benchmark)
  - [Step 4: Detailed Test Evaluation & Benchmark by Category](#step-4-detailed-test-evaluation--benchmark)
  - [Step 5: CLI Inference on Single Images](#step-5-cli-inference-on-single-images)
  - [Step 6: Interactive Web UI (Gradio Demo)](#step-6-interactive-web-ui-gradio-demo)
- [Output Artifacts & Results](#-output-artifacts--results)
- [Configuration & Hyperparameter Tuning](#-configuration--hyperparameter-tuning)
- [Evaluation Metrics Explained](#-evaluation-metrics-explained)
- [Troubleshooting & FAQ](#-troubleshooting--faq)
- [Citation & Acknowledgments](#-citation--acknowledgments)

---

## 🔍 Overview

Autonomous vehicle perception algorithms are heavily trained on common road objects (cars, pedestrians, traffic signs, roads). However, unexpected obstacles—such as wild animals, fallen cargo, stray tires, construction cones, and rocks—present severe safety hazards while being rare in conventional datasets (e.g., Cityscapes).

This repository implements a complete deep learning workflow to detect and segment these anomalies at the pixel level:
- **Architectures**: U-Net, U-Net++, DeepLabV3+ with pretrained ImageNet backbones (ResNet-34, ResNet-50, EfficientNet-B3).
- **Multi-Model Benchmark Suite**: Rigorous comparison across 5 configurations over multiple random seeds.
- **Class-Imbalanced Loss Functions**: BCE + Dice Loss, Focal Loss, and Dice Loss to handle sparse anomaly masks.
- **Robust Data Augmentation**: Powered by Albumentations (flips, affine scaling/rotation, color jitter, blur, and coarse dropout).
- **Automated Validation & Checkpointing**: Tracking IoU and Dice scores with Early Stopping and Cosine Annealing learning rate schedules.
- **Categorical & Per-Image Evaluation**: Detailed benchmark analysis across anomaly classes.
- **Interactive Web Application**: Gradio-powered GUI for real-time inference and live oral defense demonstrations.

---

## 📊 Dataset Details

The dataset features 60 diverse real-world images depicting unusual obstacles on roads:

- **Format**: `.webp` images with matching per-pixel semantic masks in `.labels/labels_semantic.png`.
- **Label Encoding**:
  - `0`: Background (road, sky, regular environment)
  - `2`: Anomaly (target obstacle)
- **Categories**:
  - 🐑 **Animals**: cows, sheep, calves, peacocks, deer, wild boars, foxes, etc.
  - ⚠️ **Cones**: unusual construction markers, scattered cones.
  - 🛞 **Lost Tires**: abandoned wheels and tires on highways.
  - 🪨 **Obstacles**: debris, fallen rocks, large unusual items.
  - 🚲 **Vehicles**: non-standard road users (e.g. overloaded bicycles, horse carts).

---

## 📁 Project Architecture

```text
RoadAnomaly/
├── config.py                 # Centralized configuration (hyperparameters, paths, options)
├── dataset.py                # PyTorch Dataset, Albumentations transforms & DataLoaders
├── model.py                  # Model builder (U-Net, U-Net++, DeepLabV3+) & loss functions
├── train.py                  # Single-model training pipeline with validation & test evaluation
├── run_experiments.py        # Automated benchmark across 5 architectures & multiple seeds
├── evaluate.py               # Detailed benchmark evaluation (global, per-category, per-image)
├── predict.py                # Single-image CLI inference and 4-panel visualizer
├── app.py                    # Interactive Gradio Web App for live demonstrations
├── utils.py                  # Metrics (IoU, Dice, F1), Early Stopping, and plotting
├── requirements.txt          # Python package dependencies
├── frame_list.json           # Catalog of all 60 image filenames
├── credits.txt               # Image sources and CC licenses
├── frames/                   # Images and ground truth labels
│   ├── <frame_name>.webp
│   └── <frame_name>.labels/
│       ├── labels_semantic.png   # Pixel-level annotations (0 = bg, 2 = anomaly)
│       └── labels_instance.png   # Instance annotations (when available)
└── output/                   # Generated automatically during execution
    ├── checkpoints/          # Saved model weights (best_model.pth)
    ├── logs/                 # Training history JSON
    ├── results/              # Performance curves, prediction heatmaps & metrics
    └── experiments/          # Multi-model comparison tables (CSV/Markdown) and graphs
```

---

## ⚙️ Installation & Setup

### 1. Clone or Open the Repository

```bash
cd RoadAnomaly
```

### 2. Create and Activate a Virtual Environment

#### On Windows (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

#### On Windows (CMD):
```cmd
python -m venv venv
.\venv\Scripts\activate.bat
```

#### On Linux / macOS:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

Install all required libraries via `requirements.txt`:

```bash
pip install -r requirements.txt
```

> **Note for GPU (CUDA) Acceleration**:  
> To use your NVIDIA GPU, ensure PyTorch with CUDA support is installed:
> ```bash
> python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
> ```
> If needed, install the CUDA-enabled build from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## 🧪 Step-by-Step Execution & Testing Guide

```mermaid
flowchart TD
    A["Step 1: dataset.py<br/>(Sanity check data loading)"] --> B["Step 2: model.py<br/>(Check architecture & loss)"]
    B --> C1["Step 3 Option A: train.py<br/>(Train single U-Net)"]
    B --> C2["Step 3 Option B: run_experiments.py<br/>(Compare 5 models across seeds)"]
    C1 --> D["Step 4: evaluate.py<br/>(Metrics by category)"]
    C1 --> E["Step 5: predict.py<br/>(CLI single-image test)"]
    C1 --> F["Step 6: app.py<br/>(Interactive Web UI Demo)"]
    C2 --> F
```

---

### Step 1: Test & Verify the Dataset

Verify that image paths, masks, Albumentations transforms, and train/val/test splits function correctly without launching an entire training run:

```bash
python dataset.py
```

#### What this tests:
- Reads `frame_list.json` and splits data into **70% Train** (42 images), **15% Validation** (9 images), and **15% Test** (9 images).
- Verifies mask loading from `.labels/labels_semantic.png` and converts label `2` to binary label `1.0`.
- Ensures output tensors match expected dimensions:
  - Batch images: `torch.Size([4, 3, 256, 256])`
  - Batch masks: `torch.Size([4, 1, 256, 256])`
- Verifies pixel value ranges and anomaly percentage per image.

---

### Step 2: Test & Verify the Model Architecture

Verify that the neural network architecture, weights initialization, forward pass, and loss computation work as expected:

```bash
python model.py
```

#### What this tests:
- Builds the model according to `config.py` (e.g. **U-Net** with **ResNet-34** backbone pretrained on ImageNet).
- Computes total parameters (~24.4 million) and verifies GPU/CPU device mapping.
- Passes a synthetic dummy batch `(2, 3, 256, 256)` through the network and checks the logits output `(2, 1, 256, 256)`.
- Verifies the compound `BCEDiceLoss` function against ground truth targets.

---

### Step 3: Training

You have two ways to train and experiment:

#### Option A: Train a Single Model

To train the model specified in `config.py` (by default U-Net with ResNet-34):

```bash
python train.py
```

- **Features**: Cosine Annealing learning rate schedule, early stopping (patience = 10), saves best model checkpoint to `output/checkpoints/best_model.pth`.
- **Automatic Post-Training Test**: Evaluates the best checkpoint on the unseen test set, generates `training_curves.png`, `test_results.json`, and `test_predictions.png`.

---

#### Option B: Automated Multi-Model Benchmark

To systematically benchmark multiple architectures and backbones:

```bash
python run_experiments.py
```

This runs a rigorous benchmark across **5 model configurations**:
1. `Unet_resnet34_scratch` (U-Net trained from scratch, no ImageNet weights)
2. `Unet_resnet34_imagenet` (U-Net with ImageNet pretrained ResNet-34)
3. `UnetPlusPlus_resnet34_imagenet` (U-Net++ with ImageNet pretrained ResNet-34)
4. `DeepLabV3Plus_resnet34_imagenet` (DeepLabV3+ with ImageNet pretrained ResNet-34)
5. `Unet_resnet50_imagenet` (U-Net with deeper ImageNet pretrained ResNet-50)

#### Benchmark Flags & Options:

- **Quick sanity run (1 seed, 5 epochs)**:
  ```bash
  python run_experiments.py --epochs 5 --seeds 42
  ```
- **Compare specific models only**:
  ```bash
  python run_experiments.py --only Unet_resnet34_scratch Unet_resnet34_imagenet --seeds 42
  ```
- **Generated Outputs** in `output/experiments/`:
  - `comparison.png`: Bar chart comparing IoU, Dice, and F1 across all models.
  - `comparison.md`: Markdown table with mean ± standard deviation ready for your defense report.
  - `comparison.csv`: CSV table for spreadsheet analysis.
  - `results_raw.json`: Complete logs for every seed run.

---

### Step 4: Detailed Test Evaluation & Benchmark

Once you have a trained checkpoint (`best_model.pth`), run the standalone in-depth evaluation script:

```bash
python evaluate.py
```

#### What this generates:
- **Global Metrics**: Test set IoU, Dice, Precision, Recall, F1, and Accuracy.
- **Categorical Breakdown**: Segregated scores for **Animals**, **Cones**, **Obstacles**, **Lost Tires**, and **Vehicles**.
- **Per-Image Breakdown**: Identifies the highest and lowest scoring test images.
- **Saved Visualizations**:
  - `output/results/category_comparison.png` (bar chart across obstacle types)
  - `output/results/test_all_predictions.png` (visual grid of all test cases)
  - `output/results/evaluation_detailed.json` (machine-readable metrics)

---

### Step 5: CLI Inference on Single Images

Test the trained model on any individual image using `predict.py`:

```bash
# Basic usage on a dataset frame
python predict.py --image frames/animals06_sheep_roads_lambs.webp

# Custom threshold and output path
python predict.py --image frames/animals03_Zebras_in_the_road.webp --threshold 0.6 --output output/results/zebra_pred.png
```

#### Arguments:
| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--image` | `str` | *Required* | Path to the input image file (`.webp`, `.jpg`, `.png`). |
| `--checkpoint` | `str` | `output/checkpoints/best_model.pth` | Path to trained `.pth` checkpoint. |
| `--output` | `str` | `output/results/pred_<name>.png` | Destination path for the result figure. |
| `--threshold` | `float` | `0.5` | Probability threshold for binary mask conversion. |

---

### Step 6: Interactive Web UI (Gradio Demo)

Launch a modern, interactive web application to demonstrate the model live:

```bash
python app.py
```
Open your browser at: **`http://127.0.0.1:7860`**

#### Live Shareable Link (Ideal for Oral Defense / Jury):
```bash
python app.py --share
```
Generates a temporary public URL (e.g. `https://xxxx.gradio.live`) so your professor or colleagues can test the model directly from their own laptops or smartphones!

#### Web UI Features:
- **Drag & Drop Upload**: Upload any road picture.
- **Dataset Examples**: Click pre-loaded test images for instant demonstration.
- **Real-Time Red Overlay**: Anomalies are highlighted in vivid red with adjustable opacity (`alpha` slider).
- **Probability Heatmap**: Displays pixel-level confidence maps.
- **Interactive Threshold Slider**: Tune the decision threshold dynamically ($0.05$ to $0.95$).
- **Checkpoint Selector**: Switch between different trained models directly from the UI.

---

## 📈 Output Artifacts & Results

All artifacts generated by training, evaluation, benchmarking, and inference are organized in `output/`:

```text
output/
├── checkpoints/
│   └── best_model.pth               # Model weights with highest validation Dice
├── logs/
│   └── training_history.json        # Loss, IoU, Dice, and LR history per epoch
├── results/
│   ├── training_curves.png          # Plots of Loss, IoU, and Dice across epochs
│   ├── test_results.json            # Final test set metrics
│   ├── test_predictions.png         # Test predictions vs ground truth
│   ├── test_all_predictions.png     # Full test set prediction gallery
│   ├── category_comparison.png      # Bar chart comparing anomaly classes
│   ├── evaluation_detailed.json     # Detailed scores per image and category
│   └── pred_<image_name>.png        # Outputs generated by predict.py
└── experiments/                     # (Generated by run_experiments.py)
    ├── comparison.png               # Multi-model comparison bar chart
    ├── comparison.md                # Markdown table for reports / slides
    ├── comparison.csv               # CSV comparison table
    └── results_raw.json             # Raw data for all models and seeds
```

---

## 🛠️ Configuration & Hyperparameter Tuning

All parameters are centrally managed in [`config.py`](file:///c:/Users/21692/Downloads/RoadAnomaly/RoadAnomaly/config.py):

### Model Selection
```python
MODEL_ARCH = "Unet"              # Options: "Unet", "UnetPlusPlus", "DeepLabV3Plus"
ENCODER_NAME = "resnet34"        # Options: "resnet34", "resnet50", "efficientnet-b3", "mobilenet_v2"
ENCODER_WEIGHTS = "imagenet"     # Options: "imagenet", None (train from scratch)
```

### Dataset & Resolution
```python
IMG_SIZE = 256                   # Resize dimensions (256x256, 512x512)
TRAIN_RATIO = 0.70               # 70% training (42 images)
VAL_RATIO = 0.15                 # 15% validation (9 images)
TEST_RATIO = 0.15                # 15% testing (9 images)
RANDOM_SEED = 42                 # For reproducible splits
```

### Training & Optimization
```python
BATCH_SIZE = 4                   # Adjust according to available GPU memory (2, 4, 8)
NUM_EPOCHS = 30                  # Maximum number of training epochs
LEARNING_RATE = 1e-4             # Initial learning rate for Adam
WEIGHT_DECAY = 1e-4              # L2 regularization
LOSS_TYPE = "bce_dice"           # Options: "bce_dice", "dice", "bce", "focal"
SCHEDULER_TYPE = "cosine"        # Options: "cosine", "step", "plateau"
EARLY_STOPPING_PATIENCE = 10     # Stop if validation Dice doesn't improve for N epochs
```

---

## 📐 Evaluation Metrics Explained

In autonomous driving safety, detecting anomalies requires high accuracy and sensitivity:

- **Intersection over Union (IoU / Jaccard Index)**:  
  $$\text{IoU} = \frac{|P \cap G|}{|P \cup G|} = \frac{TP}{TP + FP + FN}$$  
  Measures the overlap ratio between predicted anomaly pixels $P$ and ground truth pixels $G$.
- **Dice Coefficient (F1-Score)**:  
  $$\text{Dice} = \frac{2 \cdot |P \cap G|}{|P| + |G|} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$$  
  Harmonic mean of precision and recall. Ideal for datasets with severe foreground-background imbalance.
- **Recall (Sensitivity)**:  
  $$\text{Recall} = \frac{TP}{TP + FN}$$  
  **Crucial for safety**: Reflects the fraction of actual anomaly pixels detected. High recall means dangerous obstacles are not missed.
- **Precision**:  
  $$\text{Precision} = \frac{TP}{TP + FP}$$  
  Reflects the reliability of detections, avoiding false braking triggers.

---

## ❓ Troubleshooting & FAQ

<details>
<summary><b>1. CUDA Out of Memory (OOM) error</b></summary>

If your GPU runs out of VRAM:
1. Open `config.py` and reduce `BATCH_SIZE = 2` (or `1`).
2. Optionally reduce image resolution: `IMG_SIZE = 224` (or `192`).
</details>

<details>
<summary><b>2. How to compare all architectures automatically?</b></summary>

Simply run:
```bash
python run_experiments.py --epochs 10 --seeds 42
```
This trains and logs all 5 models and outputs a complete summary chart and table in `output/experiments/`.
</details>

<details>
<summary><b>3. Missing module errors (e.g. `Cannot find module albumentations` or `gradio`)</b></summary>

Ensure your terminal uses the Python environment where dependencies are installed:
```bash
python -m pip install -r requirements.txt
```
In VS Code, select the matching interpreter with `Ctrl + Shift + P` -> `Python: Select Interpreter`.
</details>

<details>
<summary><b>4. `FileNotFoundError: Checkpoint non trouvé : best_model.pth`</b></summary>

The evaluation, inference, and web app scripts require trained weights. Run:
```bash
python train.py
```
This generates `output/checkpoints/best_model.pth`.
</details>

---

## 📜 Citation & Acknowledgments

If you use this dataset or code in your research, please cite the original Road Anomaly benchmark paper:

```bibtex
@inproceedings{DetectingTheUnexpected2019,
    title     = {Detecting the Unexpected via Image Resynthesis},
    author    = {Krzysztof Lis and Krishna Nakka and Pascal Fua and Mathieu Salzmann},
    booktitle = {International Conference on Computer Vision (ICCV)},
    year      = {2019},
    url       = {https://infoscience.epfl.ch/record/269093?ln=en}
}
```

- **Dataset Annotations License**: [Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)
- **Original Image Credits**: Detailed author attributions and licenses are cataloged in [`credits.txt`](credits.txt).
- **Labeling Tool**: Annotations were generated using [LabelGrab](https://github.com/cvlab-epfl/LabelGrab).
- **Contact**: [Krzysztof Lis](mailto:krzysztof.lis@epfl.ch) (EPFL CVLab).
