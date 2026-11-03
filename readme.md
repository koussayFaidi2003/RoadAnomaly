# 🚗 Road Anomaly Detection & Segmentation

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![SMP](https://img.shields.io/badge/Segmentation--Models--PyTorch-U--Net-success.svg)](https://github.com/qubvel/segmentation_models.pytorch)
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
- [Step-by-Step Testing & Execution Guide](#-step-by-step-testing--execution-guide)
  - [Step 1: Test & Verify the Dataset](#step-1-test--verify-the-dataset)
  - [Step 2: Test & Verify the Model Architecture](#step-2-test--verify-the-model-architecture)
  - [Step 3: Train the Segmentation Model](#step-3-train-the-segmentation-model)
  - [Step 4: Run Detailed Test Evaluation & Benchmark](#step-4-run-detailed-test-evaluation--benchmark)
  - [Step 5: Run Inference on Any Image](#step-5-run-inference-on-any-image)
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
- **Class-Imbalanced Loss Functions**: BCE + Dice Loss, Focal Loss, and Dice Loss to handle sparse anomaly masks.
- **Robust Data Augmentation**: Powered by Albumentations (flips, affine scaling/rotation, color jitter, blur, and coarse dropout).
- **Automated Validation & Checkpointing**: Tracking IoU and Dice scores with Early Stopping and Cosine Annealing learning rate schedules.
- **Categorical & Per-Image Evaluation**: Detailed benchmark analysis across anomaly classes.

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
├── model.py                  # Model builder (U-Net/DeepLabV3+) and loss functions
├── train.py                  # Complete training pipeline with validation & test evaluation
├── evaluate.py               # Detailed benchmark evaluation (global, per-category, per-image)
├── predict.py                # Single-image inference and visualizer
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
    └── results/              # Performance curves, prediction heatmaps & metrics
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
> To use your NVIDIA GPU, ensure PyTorch with CUDA support is installed. You can check your CUDA availability with:
> ```bash
> python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
> ```
> If needed, install the CUDA-enabled build from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## 🧪 Step-by-Step Testing & Execution Guide

Follow these sequential steps to test each component of the pipeline, from unit checks to inference.

```mermaid
flowchart TD
    A["Step 1: dataset.py<br/>(Sanity check data loading)"] --> B["Step 2: model.py<br/>(Check architecture & loss)"]
    B --> C["Step 3: train.py<br/>(Train & save best checkpoint)"]
    C --> D["Step 4: evaluate.py<br/>(Detailed metrics by category)"]
    C --> E["Step 5: predict.py<br/>(Test individual images)"]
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
- Ensures output tensors match dimensions:
  - Batch images: `torch.Size([4, 3, 256, 256])`
  - Batch masks: `torch.Size([4, 1, 256, 256])`
- Inspects pixel value ranges and anomaly percentage per image.

#### Expected Output:
```text
=== Test du Dataset RoadAnomaly ===

Split des données :
  Train : 42 images
  Val   : 9 images
  Test  : 9 images
Batch d'images : torch.Size([4, 3, 256, 256])
Batch de masques : torch.Size([4, 1, 256, 256])
Fichiers : ['animals06_sheep_roads_lambs.webp', ...]
Image dtype: torch.float32, range: [-2.12, 2.64]
Mask dtype: torch.float32, unique values: tensor([0., 1.])
```

---

### Step 2: Test & Verify the Model Architecture

Verify that the neural network architecture, weights initialization, forward pass, and loss computation work as expected:

```bash
python model.py
```

#### What this tests:
- Builds the **U-Net** architecture with **ResNet-34** backbone pretrained on ImageNet.
- Computes total parameters (~24.4 million) and verifies GPU/CPU device mapping.
- Passes a synthetic dummy batch `(2, 3, 256, 256)` through the network and checks the logits output `(2, 1, 256, 256)`.
- Verifies the compound `BCEDiceLoss` function against ground truth targets.

#### Expected Output:
```text
=== Test du Modèle ===

Modèle créé : Unet
  Encoder : resnet34 (poids: imagenet)
  Classes : 1
  Paramètres totaux : 24,435,537
  Paramètres entraînables : 24,435,537

Input shape  : torch.Size([2, 3, 256, 256])
Output shape : torch.Size([2, 1, 256, 256])
Loss function : bce_dice
Loss value   : 0.7...
```

---

### Step 3: Train the Segmentation Model

Run the full end-to-end training and evaluation pipeline:

```bash
python train.py
```

#### What happens during training:
1. **Training Loop**: Runs up to 30 epochs with the Adam optimizer and `CosineAnnealingLR`.
2. **Validation Loop**: Evaluates IoU and Dice scores on the validation set at each epoch.
3. **Model Checkpointing**: Whenever validation Dice improves, the model checkpoint is saved to:
   ```text
   output/checkpoints/best_model.pth
   ```
4. **Early Stopping**: Halts training automatically if no improvement is seen for 10 epochs.
5. **Post-Training Automatic Test**:
   - Evaluates the best model on the unseen **Test set**.
   - Generates and saves:
     - `output/logs/training_history.json`
     - `output/results/training_curves.png`
     - `output/results/test_results.json`
     - `output/results/test_predictions.png`

#### Expected Output (Snippet):
```text
============================================================
  ENTRAINEMENT - RoadAnomaly Segmentation
============================================================
Device : cuda (or cpu)

Epoch [1/30] | LR: 1.00e-04
  Train | Loss: 0.6120 | IoU: 0.1850 | Dice: 0.2840
  Val   | Loss: 0.5480 | IoU: 0.2450 | Dice: 0.3620 | Time: 4.2s
  [OK] Meilleur modele sauvegarde (Dice: 0.3620)
...
============================================================
  ÉVALUATION SUR LE JEU DE TEST
============================================================
Résultats sur le test set :
  Loss      : 0.3421
  IoU       : 0.5824
  Dice      : 0.7245
  Precision : 0.7812
  Recall    : 0.6934
  F1        : 0.7347
  Accuracy  : 0.9850

[OK] Pipeline termine avec succes !
```

---

### Step 4: Run Detailed Test Evaluation & Benchmark

Once you have a trained checkpoint (`best_model.pth`), run the standalone in-depth evaluation script:

```bash
python evaluate.py
```

#### What this tests and generates:
- **Global Metrics**: Overall test set IoU, Dice, Precision, Recall, F1, and Accuracy.
- **Categorical Breakdown**: Segregated scores for **Animals**, **Cones**, **Obstacles**, **Lost Tires**, and **Vehicles**.
- **Per-Image Breakdown**: Identifies the highest and lowest scoring test images.
- **Saved Visualizations**:
  - `output/results/category_comparison.png` (bar chart across obstacle types)
  - `output/results/test_all_predictions.png` (visual grid of test cases)
  - `output/results/evaluation_detailed.json` (machine-readable metrics)

#### Example Output Table:
```text
--- METRIQUES GLOBALES (Test Set) ---
----------------------------------------
  IoU (Jaccard)  : 0.5824
  Dice Score     : 0.7245
  Precision      : 0.7812
  Recall         : 0.6934
  F1 Score       : 0.7347
  Accuracy       : 0.9850

--- METRIQUES PAR CATEGORIE ---
------------------------------------------------------------
Categorie         N      IoU     Dice     Prec   Recall
------------------------------------------------------------
Animals           5   0.6120   0.7510   0.7930   0.7210
Cones             2   0.5430   0.6840   0.7420   0.6510
Obstacles         2   0.5640   0.7090   0.7650   0.6820
```

---

### Step 5: Run Inference on Any Image

Test the trained model on an individual image from the dataset or any external photo using `predict.py`:

#### Basic usage:
```bash
python predict.py --image frames/animals06_sheep_roads_lambs.webp
```

#### Custom output path and threshold:
```bash
python predict.py --image frames/animals03_Zebras_in_the_road.webp --threshold 0.6 --output output/results/zebra_pred.png
```

#### Arguments:
| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--image` | `str` | *Required* | Path to the input image file (`.webp`, `.jpg`, `.png`). |
| `--checkpoint` | `str` | `output/checkpoints/best_model.pth` | Path to trained `.pth` checkpoint. |
| `--output` | `str` | `output/results/pred_<name>.png` | Destination path for the result figure. |
| `--threshold` | `float` | `0.5` | Probability threshold for binary mask conversion. |

#### What the prediction figure displays:
1. **Original Image**: Rescaled input.
2. **Ground Truth** *(if `.labels/labels_semantic.png` exists)*: Target mask.
3. **Probability Heatmap**: Continuous anomaly confidence score from `0.0` (black) to `1.0` (yellow/white).
4. **Binary Mask**: Clean segmented anomaly boundaries with the computed area percentage.

---

## 📈 Output Artifacts & Results

All artifacts generated by training, evaluation, and inference are organized in the `output/` directory:

```text
output/
├── checkpoints/
│   └── best_model.pth               # Model weights with highest validation Dice
├── logs/
│   └── training_history.json        # Loss, IoU, Dice, and LR history per epoch
└── results/
    ├── training_curves.png          # Plots of Loss, IoU, and Dice across epochs
    ├── test_results.json            # Final test set metrics
    ├── test_predictions.png         # Test predictions vs ground truth
    ├── test_all_predictions.png     # Full test set prediction gallery
    ├── category_comparison.png      # Bar chart comparing anomaly classes
    ├── evaluation_detailed.json     # Detailed scores per image and category
    └── pred_<image_name>.png        # Outputs generated by predict.py
```

---

## 🛠️ Configuration & Hyperparameter Tuning

All parameters are centrally managed in [`config.py`](file:///c:/Users/21692/Downloads/RoadAnomaly/RoadAnomaly/config.py). You can adjust any setting directly without modifying code in the training or model scripts:

### Model Configuration
```python
MODEL_ARCH = "Unet"              # Options: "Unet", "UnetPlusPlus", "DeepLabV3Plus"
ENCODER_NAME = "resnet34"        # Options: "resnet34", "resnet50", "efficientnet-b3"
ENCODER_WEIGHTS = "imagenet"     # Pretrained weights initialization
```

### Dataset & Resolution
```python
IMG_SIZE = 256                   # Resize dimensions (256x256, 512x512)
TRAIN_RATIO = 0.70               # 70% training
VAL_RATIO = 0.15                 # 15% validation
TEST_RATIO = 0.15                # 15% testing
RANDOM_SEED = 42                 # For reproducible splits
```

### Training & Optimization
```python
BATCH_SIZE = 4                   # Adjust according to available GPU memory (2, 4, 8)
NUM_EPOCHS = 30                  # Maximum number of training epochs
LEARNING_RATE = 1e-4             # Initial learning rate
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
<summary><b>2. How do I switch to DeepLabV3+ or a different backbone?</b></summary>

Edit `config.py`:
```python
MODEL_ARCH = "DeepLabV3Plus"
ENCODER_NAME = "resnet50"
```
Re-run `python model.py` to verify the architecture, then start training with `python train.py`.
</details>

<details>
<summary><b>3. `FileNotFoundError: Checkpoint non trouvé : best_model.pth` when running `evaluate.py` or `predict.py`</b></summary>

The evaluation and inference scripts require trained weights. Make sure you run:
```bash
python train.py
```
This generates `output/checkpoints/best_model.pth`.
</details>

<details>
<summary><b>4. DataLoader multiprocessing on Windows</b></summary>

In `dataset.py`, `num_workers=0` is set by default to avoid Windows process spawn errors. On Linux, you can safely increase this to `num_workers=4` in `get_dataloaders()`.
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
