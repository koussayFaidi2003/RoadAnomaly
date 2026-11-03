"""
Custom Dataset PyTorch pour le dataset RoadAnomaly.

Chaque sample contient :
- image : image RGB redimensionnée et normalisée
- mask  : masque binaire (0 = fond, 1 = anomalie)
"""
import os
import json
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False

import config


def load_frame_list():
    """Charge la liste des noms de fichiers depuis frame_list.json."""
    with open(config.FRAME_LIST_JSON, "r") as f:
        return json.load(f)


def get_splits():
    """
    Divise les données en train/val/test de manière reproductible.
    
    Returns:
        train_files, val_files, test_files : listes de noms de fichiers .webp
    """
    frame_list = load_frame_list()

    # Premier split : train+val vs test
    train_val_files, test_files = train_test_split(
        frame_list,
        test_size=config.TEST_RATIO,
        random_state=config.RANDOM_SEED,
    )

    # Deuxième split : train vs val
    val_ratio_adjusted = config.VAL_RATIO / (config.TRAIN_RATIO + config.VAL_RATIO)
    train_files, val_files = train_test_split(
        train_val_files,
        test_size=val_ratio_adjusted,
        random_state=config.RANDOM_SEED,
    )

    print(f"Split des données :")
    print(f"  Train : {len(train_files)} images")
    print(f"  Val   : {len(val_files)} images")
    print(f"  Test  : {len(test_files)} images")

    return train_files, val_files, test_files


def get_train_augmentation():
    """
    Retourne les transformations d'augmentation pour l'entraînement.
    Appliquées conjointement sur l'image ET le masque.
    """
    if not HAS_ALBUMENTATIONS:
        return None

    return A.Compose([
        A.Resize(config.IMG_SIZE, config.IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.RandomRotate90(p=0.2),
        A.Affine(
            translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
            scale=(0.8, 1.2),
            rotate=(-15, 15),
            p=0.5,
        ),
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=1.0,
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=20,
                p=1.0,
            ),
        ], p=0.5),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.GaussNoise(p=1.0),
        ], p=0.3),
        A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(int(config.IMG_SIZE * 0.05), int(config.IMG_SIZE * 0.1)),
            hole_width_range=(int(config.IMG_SIZE * 0.05), int(config.IMG_SIZE * 0.1)),
            fill=0,
            p=0.2,
        ),
        A.Normalize(
            mean=config.IMAGENET_MEAN,
            std=config.IMAGENET_STD,
        ),
        ToTensorV2(),
    ])


def get_val_augmentation():
    """
    Transformations pour la validation/test : seulement resize + normalisation.
    """
    if not HAS_ALBUMENTATIONS:
        return None

    return A.Compose([
        A.Resize(config.IMG_SIZE, config.IMG_SIZE),
        A.Normalize(
            mean=config.IMAGENET_MEAN,
            std=config.IMAGENET_STD,
        ),
        ToTensorV2(),
    ])


class RoadAnomalyDataset(Dataset):
    """
    Dataset PyTorch pour RoadAnomaly.
    
    Args:
        file_list: Liste des noms de fichiers .webp
        transform: Transformations albumentations à appliquer
    """

    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform
        self.frames_dir = config.FRAMES_DIR

    def __len__(self):
        return len(self.file_list)

    def _get_mask_path(self, img_filename):
        """
        Construit le chemin vers le masque sémantique.
        Ex: animals01_xxx.webp -> animals01_xxx.labels/labels_semantic.png
        """
        base_name = os.path.splitext(img_filename)[0]
        return os.path.join(
            self.frames_dir,
            f"{base_name}.labels",
            "labels_semantic.png",
        )

    def __getitem__(self, idx):
        img_filename = self.file_list[idx]

        # --- Charger l'image ---
        img_path = os.path.join(self.frames_dir, img_filename)
        image = Image.open(img_path).convert("RGB")
        image = np.array(image)  # (H, W, 3) uint8

        # --- Charger le masque ---
        mask_path = self._get_mask_path(img_filename)
        mask = Image.open(mask_path).convert("L")  # Niveaux de gris
        mask = np.array(mask)  # (H, W) uint8

        # Convertir : anomaly_label (2) -> 1, tout le reste -> 0
        mask = (mask == config.ANOMALY_LABEL).astype(np.float32)  # (H, W)

        # --- Appliquer les transformations ---
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]       # (3, H, W) tensor float32
            mask = augmented["mask"]         # (H, W) tensor float32
        else:
            # Fallback sans albumentations : resize + tensor simple
            image = Image.fromarray(image).resize(
                (config.IMG_SIZE, config.IMG_SIZE)
            )
            image = np.array(image).astype(np.float32) / 255.0
            image = torch.from_numpy(image).permute(2, 0, 1)  # (3, H, W)

            mask = Image.fromarray((mask * 255).astype(np.uint8)).resize(
                (config.IMG_SIZE, config.IMG_SIZE), Image.NEAREST
            )
            mask = np.array(mask).astype(np.float32) / 255.0
            mask = torch.from_numpy(mask)  # (H, W)

        # Ajouter la dimension channel au masque : (H, W) -> (1, H, W)
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)

        return image, mask, img_filename


def get_dataloaders():
    """
    Crée et retourne les DataLoaders train, val et test.
    
    Returns:
        train_loader, val_loader, test_loader
    """
    train_files, val_files, test_files = get_splits()

    train_transform = get_train_augmentation() if config.USE_AUGMENTATION else get_val_augmentation()
    val_transform = get_val_augmentation()

    train_dataset = RoadAnomalyDataset(train_files, transform=train_transform)
    val_dataset = RoadAnomalyDataset(val_files, transform=val_transform)
    test_dataset = RoadAnomalyDataset(test_files, transform=val_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Windows compatibility
        pin_memory=False,
        drop_last=False,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,  # Une image à la fois pour le test
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test rapide du dataset
    print("=== Test du Dataset RoadAnomaly ===\n")

    train_loader, val_loader, test_loader = get_dataloaders()

    # Vérifier un batch
    images, masks, filenames = next(iter(train_loader))
    print(f"Batch d'images : {images.shape}")   # (B, 3, H, W)
    print(f"Batch de masques : {masks.shape}")   # (B, 1, H, W)
    print(f"Fichiers : {filenames}")
    print(f"Image dtype: {images.dtype}, range: [{images.min():.2f}, {images.max():.2f}]")
    print(f"Mask dtype: {masks.dtype}, unique values: {torch.unique(masks)}")
    print(f"\nPourcentage moyen d'anomalie par masque :")
    for i in range(masks.shape[0]):
        pct = masks[i].mean().item() * 100
        print(f"  {filenames[i]}: {pct:.2f}%")
