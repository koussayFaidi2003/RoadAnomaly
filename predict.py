"""
Script d'inférence / prédiction sur une image individuelle.

Usage:
    python predict.py --image frames/animals06_sheep_roads_lambs.webp
    python predict.py --image path/to/image.jpg --output output/results/my_pred.png --threshold 0.5
"""
import os
import argparse
import numpy as np
from PIL import Image
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Inférence sur une image avec le modèle RoadAnomaly.")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Chemin vers l'image à tester (.webp, .png, .jpg, etc.)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(config.CHECKPOINTS_DIR, "best_model.pth"),
        help="Chemin vers le checkpoint (.pth)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Chemin de sauvegarde du résultat (par défaut: output/results/pred_<nom>.png)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Seuil de binarisation (défaut: 0.5)",
    )
    return parser.parse_args()


def load_model(checkpoint_path, device):
    """Charge le modèle avec les poids entraînés."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint introuvable : {checkpoint_path}\n"
            "Veuillez d'abord entraîner le modèle avec : python train.py"
        )

    model = build_model()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint.get("epoch", "?")


def preprocess_image(image_path):
    """Charge et prépare l'image pour l'inférence."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    raw_image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = raw_image.size

    # Redimensionnement selon config
    resized_image = raw_image.resize((config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR)
    img_np = np.array(resized_image).astype(np.float32) / 255.0

    # Normalisation ImageNet
    mean = np.array(config.IMAGENET_MEAN, dtype=np.float32)
    std = np.array(config.IMAGENET_STD, dtype=np.float32)
    norm_img = (img_np - mean) / std

    tensor = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).float()
    return tensor, raw_image, (orig_w, orig_h)


def find_ground_truth(image_path):
    """Recherche un masque de vérité terrain correspondant si disponible."""
    base_dir = os.path.dirname(image_path)
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    candidate_mask = os.path.join(base_dir, f"{base_name}.labels", "labels_semantic.png")

    if os.path.exists(candidate_mask):
        gt = Image.open(candidate_mask).convert("L")
        gt_resized = gt.resize((config.IMG_SIZE, config.IMG_SIZE), Image.NEAREST)
        gt_arr = (np.array(gt_resized) == config.ANOMALY_LABEL).astype(np.float32)
        return gt_arr
    return None


@torch.no_grad()
def predict(image_path, checkpoint_path, output_path=None, threshold=0.5):
    device = torch.device(config.DEVICE)
    print(f"Dispositif : {device}")

    # Charger le modèle
    model, epoch = load_model(checkpoint_path, device)
    print(f"Modèle chargé avec succès (checkpoint epoch {epoch}).")

    # Prétraitement
    input_tensor, raw_image, orig_dims = preprocess_image(image_path)
    input_tensor = input_tensor.to(device)

    # Inférence
    logits = model(input_tensor)
    prob_map = torch.sigmoid(logits)[0, 0].cpu().numpy()
    binary_mask = (prob_map > threshold).astype(np.float32)

    anomaly_ratio = float(binary_mask.mean() * 100)
    print(f"Surface d'anomalie détectée (seuil {threshold}) : {anomaly_ratio:.2f}% de l'image")

    # Ground truth facultatif
    gt_mask = find_ground_truth(image_path)

    # Visualisation
    cols = 4 if gt_mask is not None else 3
    fig, axes = plt.subplots(1, cols, figsize=(5 * cols, 5))

    col_idx = 0
    # 1. Image originale
    axes[col_idx].imshow(raw_image.resize((config.IMG_SIZE, config.IMG_SIZE)))
    axes[col_idx].set_title(f"Image ({os.path.basename(image_path)})", fontsize=11)
    axes[col_idx].axis("off")
    col_idx += 1

    # 2. Ground Truth si dispo
    if gt_mask is not None:
        axes[col_idx].imshow(gt_mask, cmap="RdYlGn_r", vmin=0, vmax=1)
        axes[col_idx].set_title("Ground Truth (Labels)", fontsize=11)
        axes[col_idx].axis("off")
        col_idx += 1

    # 3. Heatmap probabilités
    im = axes[col_idx].imshow(prob_map, cmap="hot", vmin=0, vmax=1)
    axes[col_idx].set_title("Carte de probabilité", fontsize=11)
    axes[col_idx].axis("off")
    plt.colorbar(im, ax=axes[col_idx], fraction=0.046, pad=0.04)
    col_idx += 1

    # 4. Masque binaire prédit
    axes[col_idx].imshow(binary_mask, cmap="RdYlGn_r", vmin=0, vmax=1)
    axes[col_idx].set_title(f"Masque binaire (seuil {threshold})\n{anomaly_ratio:.2f}% anomalie", fontsize=11)
    axes[col_idx].axis("off")

    plt.tight_layout()

    # Sauvegarde
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(config.RESULTS_DIR, f"pred_{base_name}.png")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Visualisation sauvegardée dans : {output_path}")


if __name__ == "__main__":
    args = parse_args()
    predict(
        image_path=args.image,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        threshold=args.threshold,
    )

