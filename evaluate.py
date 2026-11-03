"""
Script d'évaluation détaillée du modèle entraîné.

Génère :
- Métriques globales et par image
- Visualisations des prédictions
- Matrice de confusion
- Analyse par catégorie d'anomalie

Usage:
    python evaluate.py
"""
import os
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

import config
from dataset import get_dataloaders
from model import build_model, get_loss_function
from utils import compute_metrics, denormalize_image, visualize_predictions


def load_best_model(device):
    """Charge le meilleur modèle depuis le checkpoint."""
    model = build_model()
    checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, "best_model.pth")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint non trouvé : {checkpoint_path}\n"
            "Lancez d'abord l'entraînement avec : python train.py"
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"Modèle chargé depuis epoch {checkpoint['epoch']}")
    print(f"  Val Dice: {checkpoint['val_dice']:.4f}")
    print(f"  Val IoU : {checkpoint['val_iou']:.4f}")

    return model


def get_category(filename):
    """Extrait la catégorie d'une image depuis son nom de fichier."""
    name = filename.lower()
    if name.startswith("animals"):
        return "Animals"
    elif name.startswith("cones"):
        return "Cones"
    elif name.startswith("obstacles"):
        return "Obstacles"
    elif name.startswith("lost_tires"):
        return "Lost Tires"
    elif name.startswith("vehicle"):
        return "Vehicles"
    else:
        return "Unknown"


@torch.no_grad()
def evaluate_detailed():
    """
    Évaluation détaillée du modèle sur le test set.
    """
    print("=" * 60)
    print("  ÉVALUATION DÉTAILLÉE")
    print("=" * 60)
    print()

    device = torch.device(config.DEVICE)

    # Charger les données
    _, _, test_loader = get_dataloaders()

    # Charger le modèle
    model = load_best_model(device)

    # --- Évaluation par image ---
    per_image_results = []
    category_metrics = defaultdict(lambda: {"iou": [], "dice": [], "precision": [], "recall": []})

    all_images, all_masks, all_preds, all_names = [], [], [], []

    for images, masks, filenames in test_loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits)

        # Stocker pour visualisation
        all_images.append(images.cpu())
        all_masks.append(masks.cpu())
        all_preds.append(probs.cpu())
        all_names.extend(filenames)

        # Métriques par image
        for i in range(images.shape[0]):
            metrics = compute_metrics(
                probs[i:i+1], masks[i:i+1].to(device)
            )
            category = get_category(filenames[i])
            metrics["filename"] = filenames[i]
            metrics["category"] = category
            per_image_results.append(metrics)

            # Agrégation par catégorie
            for key in ["iou", "dice", "precision", "recall"]:
                category_metrics[category][key].append(metrics[key])

    # --- Métriques globales ---
    all_images = torch.cat(all_images)
    all_masks = torch.cat(all_masks)
    all_preds = torch.cat(all_preds)

    global_metrics = compute_metrics(all_preds, all_masks)

    print("\n--- METRIQUES GLOBALES (Test Set) ---")
    print("-" * 40)
    print(f"  IoU (Jaccard)  : {global_metrics['iou']:.4f}")
    print(f"  Dice Score     : {global_metrics['dice']:.4f}")
    print(f"  Precision      : {global_metrics['precision']:.4f}")
    print(f"  Recall         : {global_metrics['recall']:.4f}")
    print(f"  F1 Score       : {global_metrics['f1']:.4f}")
    print(f"  Accuracy       : {global_metrics['accuracy']:.4f}")

    # --- Métriques par catégorie ---
    print("\n--- METRIQUES PAR CATEGORIE ---")
    print("-" * 60)
    print(f"{'Categorie':<15} {'N':>3} {'IoU':>8} {'Dice':>8} {'Prec':>8} {'Recall':>8}")
    print("-" * 60)

    for cat in sorted(category_metrics.keys()):
        m = category_metrics[cat]
        n = len(m["iou"])
        print(
            f"{cat:<15} {n:>3} "
            f"{np.mean(m['iou']):>8.4f} "
            f"{np.mean(m['dice']):>8.4f} "
            f"{np.mean(m['precision']):>8.4f} "
            f"{np.mean(m['recall']):>8.4f}"
        )

    # --- Métriques par image ---
    print("\n--- METRIQUES PAR IMAGE ---")
    print("-" * 80)
    print(f"{'Fichier':<45} {'Cat':<10} {'IoU':>7} {'Dice':>7} {'Prec':>7} {'Rec':>7}")
    print("-" * 80)

    for r in sorted(per_image_results, key=lambda x: x["dice"], reverse=True):
        short_name = r["filename"][:42] + "..." if len(r["filename"]) > 45 else r["filename"]
        print(
            f"{short_name:<45} {r['category']:<10} "
            f"{r['iou']:>7.4f} {r['dice']:>7.4f} "
            f"{r['precision']:>7.4f} {r['recall']:>7.4f}"
        )

    # --- Sauvegarder les résultats ---
    results = {
        "global_metrics": global_metrics,
        "per_image_results": [
            {k: v for k, v in r.items() if k not in ["tp", "fp", "fn", "tn"]}
            for r in per_image_results
        ],
        "category_metrics": {
            cat: {k: float(np.mean(v)) for k, v in metrics.items()}
            for cat, metrics in category_metrics.items()
        },
    }

    results_path = os.path.join(config.RESULTS_DIR, "evaluation_detailed.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nRésultats sauvegardés : {results_path}")

    # --- Visualisations ---
    print("\nGénération des visualisations...")

    # Toutes les prédictions du test
    viz_path = os.path.join(config.RESULTS_DIR, "test_all_predictions.png")
    visualize_predictions(
        all_images, all_masks, all_preds, all_names,
        save_path=viz_path, num_samples=min(8, len(all_names)),
    )

    # Graphique par catégorie
    _plot_category_comparison(category_metrics)

    print("\n[OK] Evaluation terminee !")


def _plot_category_comparison(category_metrics):
    """Trace un graphique comparatif des catégories."""
    categories = sorted(category_metrics.keys())
    metrics_names = ["iou", "dice", "precision", "recall"]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(categories))
    width = 0.2

    for i, (metric, color) in enumerate(zip(metrics_names, colors)):
        values = [np.mean(category_metrics[cat][metric]) for cat in categories]
        ax.bar(x + i * width, values, width, label=metric.upper(), color=color, alpha=0.85)

    ax.set_xlabel("Catégorie", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Performance par catégorie d'anomalie", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(categories, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, "category_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Graphique par catégorie : {save_path}")
    plt.close(fig)


if __name__ == "__main__":
    evaluate_detailed()
