"""
Script d'entraînement pour le modèle de segmentation d'anomalies routières.

Usage:
    python train.py
"""
import os
import time
import json
import torch
from tqdm import tqdm

import config
from dataset import get_dataloaders
from model import build_model, get_loss_function
from utils import MetricsTracker, EarlyStopping, plot_training_history, visualize_predictions


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """
    Entraîne le modèle sur un epoch.
    
    Returns:
        metrics: dict de métriques moyennes sur l'epoch
    """
    model.train()
    tracker = MetricsTracker()

    pbar = tqdm(loader, desc="  Train", leave=False)
    for images, masks, _ in pbar:
        images = images.to(device)
        masks = masks.to(device)

        # Forward
        logits = model(images)
        loss = loss_fn(logits, masks)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Métriques
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            tracker.update(probs, masks, loss.item())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return tracker.compute()


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    """
    Évalue le modèle sur le set de validation.
    
    Returns:
        metrics: dict de métriques moyennes
    """
    model.eval()
    tracker = MetricsTracker()

    for images, masks, _ in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = loss_fn(logits, masks)

        probs = torch.sigmoid(logits)
        tracker.update(probs, masks, loss.item())

    return tracker.compute()


def train():
    """
    Boucle d'entraînement principale.
    """
    print("=" * 60)
    print("  ENTRAINEMENT - RoadAnomaly Segmentation")
    print("=" * 60)
    print()

    # --- Setup ---
    device = torch.device(config.DEVICE)
    print(f"Device : {device}")

    # DataLoaders
    print("\n--- Chargement des données ---")
    train_loader, val_loader, test_loader = get_dataloaders()

    # Modèle
    print("\n--- Construction du modèle ---")
    model = build_model()
    model.to(device)

    # Loss et Optimizer
    loss_fn = get_loss_function()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    # Scheduler
    if config.SCHEDULER_TYPE == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.NUM_EPOCHS
        )
    elif config.SCHEDULER_TYPE == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=15, gamma=0.1
        )
    elif config.SCHEDULER_TYPE == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=config.SCHEDULER_PATIENCE,
            factor=0.5, verbose=True,
        )
    else:
        scheduler = None

    # Early Stopping
    early_stopping = EarlyStopping(
        patience=config.EARLY_STOPPING_PATIENCE, mode="max"
    )

    # Historique
    history = {
        "train_loss": [], "val_loss": [],
        "train_iou": [], "val_iou": [],
        "train_dice": [], "val_dice": [],
        "learning_rate": [],
    }

    best_val_dice = 0.0
    best_epoch = 0

    print(f"\n{'=' * 60}")
    print(f"  Démarrage de l'entraînement ({config.NUM_EPOCHS} epochs)")
    print(f"{'=' * 60}\n")

    start_time = time.time()

    for epoch in range(1, config.NUM_EPOCHS + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch [{epoch}/{config.NUM_EPOCHS}] | LR: {current_lr:.2e}")

        # --- Train ---
        train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, device)

        # --- Validation ---
        val_metrics = validate(model, val_loader, loss_fn, device)

        # --- Scheduler ---
        if scheduler is not None:
            if config.SCHEDULER_TYPE == "plateau":
                scheduler.step(val_metrics["dice"])
            else:
                scheduler.step()

        # --- Historique ---
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_iou"].append(train_metrics["iou"])
        history["val_iou"].append(val_metrics["iou"])
        history["train_dice"].append(train_metrics["dice"])
        history["val_dice"].append(val_metrics["dice"])
        history["learning_rate"].append(current_lr)

        # --- Log ---
        epoch_time = time.time() - epoch_start
        print(
            f"  Train | Loss: {train_metrics['loss']:.4f} | "
            f"IoU: {train_metrics['iou']:.4f} | "
            f"Dice: {train_metrics['dice']:.4f}"
        )
        print(
            f"  Val   | Loss: {val_metrics['loss']:.4f} | "
            f"IoU: {val_metrics['iou']:.4f} | "
            f"Dice: {val_metrics['dice']:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        # --- Sauvegarder le meilleur modèle ---
        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            best_epoch = epoch
            checkpoint_path = os.path.join(
                config.CHECKPOINTS_DIR, "best_model.pth"
            )
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": val_metrics["dice"],
                "val_iou": val_metrics["iou"],
                "config": {
                    "model_arch": config.MODEL_ARCH,
                    "encoder_name": config.ENCODER_NAME,
                    "img_size": config.IMG_SIZE,
                    "loss_type": config.LOSS_TYPE,
                },
            }, checkpoint_path)
            print(f"  [OK] Meilleur modele sauvegarde (Dice: {best_val_dice:.4f})")

        # --- Early Stopping ---
        if early_stopping(val_metrics["dice"]):
            print(f"\n[!] Early stopping declenche a l'epoch {epoch}")
            print(f"  Meilleur Dice: {best_val_dice:.4f} (epoch {best_epoch})")
            break

        print()

    # --- Fin de l'entraînement ---
    total_time = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"  ENTRAÎNEMENT TERMINÉ")
    print(f"{'=' * 60}")
    print(f"  Temps total : {total_time / 60:.1f} minutes")
    print(f"  Meilleur Dice : {best_val_dice:.4f} (epoch {best_epoch})")

    # --- Sauvegarder l'historique ---
    history_path = os.path.join(config.LOGS_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  Historique sauvegardé : {history_path}")

    # --- Tracer les courbes ---
    plot_path = os.path.join(config.RESULTS_DIR, "training_curves.png")
    plot_training_history(history, save_path=plot_path)

    # --- Évaluation finale sur le test set ---
    print(f"\n{'=' * 60}")
    print(f"  ÉVALUATION SUR LE JEU DE TEST")
    print(f"{'=' * 60}\n")

    # Charger le meilleur modèle
    checkpoint = torch.load(
        os.path.join(config.CHECKPOINTS_DIR, "best_model.pth"),
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Modèle chargé (epoch {checkpoint['epoch']}, Dice: {checkpoint['val_dice']:.4f})")

    test_metrics = validate(model, test_loader, loss_fn, device)
    print(f"\nRésultats sur le test set :")
    print(f"  Loss      : {test_metrics['loss']:.4f}")
    print(f"  IoU       : {test_metrics['iou']:.4f}")
    print(f"  Dice      : {test_metrics['dice']:.4f}")
    print(f"  Precision : {test_metrics['precision']:.4f}")
    print(f"  Recall    : {test_metrics['recall']:.4f}")
    print(f"  F1        : {test_metrics['f1']:.4f}")
    print(f"  Accuracy  : {test_metrics['accuracy']:.4f}")

    # Sauvegarder les résultats du test
    results_path = os.path.join(config.RESULTS_DIR, "test_results.json")
    with open(results_path, "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"\nRésultats sauvegardés : {results_path}")

    # --- Visualisations sur le test set ---
    print("\nGénération des visualisations...")
    model.eval()
    all_images, all_masks, all_preds, all_names = [], [], [], []

    with torch.no_grad():
        for images, masks, filenames in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits)

            all_images.append(images.cpu())
            all_masks.append(masks.cpu())
            all_preds.append(probs.cpu())
            all_names.extend(filenames)

    all_images = torch.cat(all_images)
    all_masks = torch.cat(all_masks)
    all_preds = torch.cat(all_preds)

    viz_path = os.path.join(config.RESULTS_DIR, "test_predictions.png")
    visualize_predictions(
        all_images, all_masks, all_preds, all_names,
        save_path=viz_path, num_samples=min(8, len(all_names)),
    )

    print("\n[OK] Pipeline termine avec succes !")
    return history, test_metrics


if __name__ == "__main__":
    train()
