"""
Configuration centralisée pour le projet RoadAnomaly.
Tous les hyperparamètres et chemins sont définis ici.
"""
import os

# ============================================================
# Chemins
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = os.path.join(BASE_DIR, "frames")
FRAME_LIST_JSON = os.path.join(BASE_DIR, "frame_list.json")

# Dossier de sortie pour les checkpoints, logs, et résultats
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")

# ============================================================
# Dataset
# ============================================================
IMG_SIZE = 256           # Taille des images redimensionnées (256x256)
NUM_CLASSES = 1          # Segmentation binaire (anomalie ou non)
ANOMALY_LABEL = 2        # Valeur du pixel anomalie dans labels_semantic.png
BACKGROUND_LABEL = 0     # Valeur du pixel fond dans labels_semantic.png

# Split train/val/test
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# ============================================================
# Modèle
# ============================================================
MODEL_ARCH = "Unet"                  # Architecture: Unet, UnetPlusPlus, DeepLabV3Plus
ENCODER_NAME = "resnet34"            # Backbone: resnet34, resnet50, efficientnet-b3
ENCODER_WEIGHTS = "imagenet"         # Poids pré-entraînés
IN_CHANNELS = 3                      # Canaux d'entrée (RGB)

# ============================================================
# Entraînement
# ============================================================
BATCH_SIZE = 4
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# Loss
LOSS_TYPE = "bce_dice"   # "bce", "dice", "bce_dice", "focal"
DICE_WEIGHT = 0.5        # Poids du Dice Loss dans la loss combinée
BCE_WEIGHT = 0.5         # Poids du BCE Loss dans la loss combinée

# Scheduler
SCHEDULER_TYPE = "cosine"  # "cosine", "step", "plateau"
SCHEDULER_PATIENCE = 5     # Pour ReduceLROnPlateau

# Early Stopping
EARLY_STOPPING_PATIENCE = 10

# ============================================================
# Augmentation de données
# ============================================================
USE_AUGMENTATION = True

# ============================================================
# Normalisation ImageNet (pour transfer learning)
# ============================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ============================================================
# Device
# ============================================================
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# Créer les dossiers de sortie
# ============================================================
for d in [OUTPUT_DIR, CHECKPOINTS_DIR, LOGS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)
