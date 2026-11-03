"""
Fonctions utilitaires pour l'évaluation, la visualisation et les métriques.
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # Backend non-interactif pour éviter les problèmes sur serveur
import matplotlib.pyplot as plt

import config


# ============================================================
# Métriques de segmentation
# ============================================================

def compute_metrics(preds, targets, threshold=0.5):
    """
    Calcule les métriques de segmentation binaire.
    
    Args:
        preds: (B, 1, H, W) - probabilités [0, 1] (après sigmoid)
        targets: (B, 1, H, W) - masques ground truth [0, 1]
        threshold: seuil de binarisation
    
    Returns:
        dict avec IoU, Dice, Precision, Recall, F1, Accuracy
    """
    # Binariser les prédictions
    preds_bin = (preds > threshold).float()

    # Aplatir
    preds_flat = preds_bin.view(-1)
    targets_flat = targets.view(-1)

    # True Positives, False Positives, False Negatives, True Negatives
    tp = (preds_flat * targets_flat).sum().item()
    fp = (preds_flat * (1 - targets_flat)).sum().item()
    fn = ((1 - preds_flat) * targets_flat).sum().item()
    tn = ((1 - preds_flat) * (1 - targets_flat)).sum().item()

    # Métriques
    epsilon = 1e-7

    precision = tp / (tp + fp + epsilon)
    recall = tp / (tp + fn + epsilon)
    f1 = 2 * precision * recall / (precision + recall + epsilon)
    accuracy = (tp + tn) / (tp + tn + fp + fn + epsilon)

    # IoU (Intersection over Union) = Jaccard
    iou = tp / (tp + fp + fn + epsilon)

    # Dice coefficient
    dice = 2 * tp / (2 * tp + fp + fn + epsilon)

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


class MetricsTracker:
    """
    Suivi des métriques sur un epoch entier (accumulation par batch).
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0
        self.total_tn = 0
        self.total_loss = 0
        self.num_batches = 0

    def update(self, preds, targets, loss_value, threshold=0.5):
        """Met à jour avec un nouveau batch."""
        preds_bin = (preds > threshold).float()
        preds_flat = preds_bin.view(-1)
        targets_flat = targets.view(-1)

        self.total_tp += (preds_flat * targets_flat).sum().item()
        self.total_fp += (preds_flat * (1 - targets_flat)).sum().item()
        self.total_fn += ((1 - preds_flat) * targets_flat).sum().item()
        self.total_tn += ((1 - preds_flat) * (1 - targets_flat)).sum().item()
        self.total_loss += loss_value
        self.num_batches += 1

    def compute(self):
        """Calcule les métriques agrégées."""
        epsilon = 1e-7
        tp, fp, fn, tn = self.total_tp, self.total_fp, self.total_fn, self.total_tn

        return {
            "loss": self.total_loss / max(self.num_batches, 1),
            "iou": tp / (tp + fp + fn + epsilon),
            "dice": 2 * tp / (2 * tp + fp + fn + epsilon),
            "precision": tp / (tp + fp + epsilon),
            "recall": tp / (tp + fn + epsilon),
            "f1": 2 * tp * (tp + fp + epsilon + tp + fn + epsilon)
                / ((tp + fp + epsilon) * (tp + fn + epsilon) * 2 + epsilon)
                if False else  # Simplifié ci-dessous
                2 * (tp / (tp + fp + epsilon)) * (tp / (tp + fn + epsilon))
                / (tp / (tp + fp + epsilon) + tp / (tp + fn + epsilon) + epsilon),
            "accuracy": (tp + tn) / (tp + tn + fp + fn + epsilon),
        }


# ============================================================
# Early Stopping
# ============================================================

class EarlyStopping:
    """
    Arrêt anticipé basé sur la métrique de validation.
    """

    def __init__(self, patience=10, min_delta=0.0, mode="max"):
        """
        Args:
            patience: nombre d'epochs sans amélioration avant l'arrêt
            min_delta: amélioration minimale considérée significative
            mode: "max" si la métrique doit augmenter, "min" si elle doit diminuer
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True

        return False


# ============================================================
# Visualisation
# ============================================================

def denormalize_image(image_tensor):
    """
    Dé-normalise une image pour l'affichage.
    
    Args:
        image_tensor: (3, H, W) tensor normalisé ImageNet
    
    Returns:
        (H, W, 3) numpy array [0, 1]
    """
    mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)

    image = image_tensor.cpu() * std + mean
    image = image.clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


def visualize_predictions(images, masks, preds, filenames, save_path=None,
                          num_samples=4, threshold=0.5):
    """
    Visualise les prédictions côte à côte avec les ground truth.
    
    Args:
        images: (B, 3, H, W) - images normalisées
        masks: (B, 1, H, W) - masques ground truth
        preds: (B, 1, H, W) - probabilités prédites
        filenames: liste de noms de fichiers
        save_path: chemin pour sauvegarder la figure
        num_samples: nombre d'échantillons à afficher
        threshold: seuil de binarisation
    """
    num_samples = min(num_samples, images.shape[0])
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))

    if num_samples == 1:
        axes = axes[np.newaxis, :]

    for i in range(num_samples):
        # Image originale (dé-normalisée)
        img = denormalize_image(images[i])
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Image\n{filenames[i][:30]}...", fontsize=8)

        # Ground truth
        mask = masks[i, 0].cpu().numpy()
        axes[i, 1].imshow(mask, cmap="RdYlGn_r", vmin=0, vmax=1)
        axes[i, 1].set_title("Ground Truth", fontsize=10)

        # Prédiction (probabilité)
        pred_prob = preds[i, 0].cpu().numpy()
        axes[i, 2].imshow(pred_prob, cmap="hot", vmin=0, vmax=1)
        axes[i, 2].set_title("Prédiction (proba)", fontsize=10)

        # Prédiction binarisée
        pred_bin = (pred_prob > threshold).astype(np.float32)
        axes[i, 3].imshow(pred_bin, cmap="RdYlGn_r", vmin=0, vmax=1)
        axes[i, 3].set_title(f"Prédiction (seuil={threshold})", fontsize=10)

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Visualisation sauvegardée : {save_path}")

    plt.close(fig)


def plot_training_history(history, save_path=None):
    """
    Trace les courbes d'entraînement (loss, IoU, Dice).
    
    Args:
        history: dict avec listes de métriques par epoch
        save_path: chemin pour sauvegarder la figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0].plot(epochs, history["train_loss"], "b-", label="Train", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], "r-", label="Val", linewidth=2)
    axes[0].set_title("Loss", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # IoU
    axes[1].plot(epochs, history["train_iou"], "b-", label="Train", linewidth=2)
    axes[1].plot(epochs, history["val_iou"], "r-", label="Val", linewidth=2)
    axes[1].set_title("IoU (Jaccard)", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Dice
    axes[2].plot(epochs, history["train_dice"], "b-", label="Train", linewidth=2)
    axes[2].plot(epochs, history["val_dice"], "r-", label="Val", linewidth=2)
    axes[2].set_title("Dice Score", fontsize=14, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Courbes sauvegardées : {save_path}")

    plt.close(fig)
