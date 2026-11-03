"""
Définition du modèle de segmentation et des fonctions de loss.

Utilise segmentation-models-pytorch (smp) pour construire un U-Net
avec un backbone pré-entraîné sur ImageNet.
"""
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

import config


def build_model():
    """
    Construit le modèle de segmentation selon la configuration.
    
    Returns:
        model : nn.Module prêt à l'emploi
    """
    arch_map = {
        "Unet": smp.Unet,
        "UnetPlusPlus": smp.UnetPlusPlus,
        "DeepLabV3Plus": smp.DeepLabV3Plus,
    }

    if config.MODEL_ARCH not in arch_map:
        raise ValueError(
            f"Architecture inconnue: {config.MODEL_ARCH}. "
            f"Choix possibles: {list(arch_map.keys())}"
        )

    ModelClass = arch_map[config.MODEL_ARCH]

    model = ModelClass(
        encoder_name=config.ENCODER_NAME,
        encoder_weights=config.ENCODER_WEIGHTS,
        in_channels=config.IN_CHANNELS,
        classes=config.NUM_CLASSES,
        activation=None,  # On appliquera sigmoid dans la loss/évaluation
    )

    print(f"Modèle créé : {config.MODEL_ARCH}")
    print(f"  Encoder : {config.ENCODER_NAME} (poids: {config.ENCODER_WEIGHTS})")
    print(f"  Classes : {config.NUM_CLASSES}")

    # Compter les paramètres
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Paramètres totaux : {total_params:,}")
    print(f"  Paramètres entraînables : {trainable_params:,}")

    return model


# ============================================================
# Fonctions de Loss
# ============================================================

class DiceLoss(nn.Module):
    """
    Dice Loss pour la segmentation binaire.
    Gère bien le déséquilibre de classes.
    """
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        Args:
            logits: (B, 1, H, W) - sorties brutes du modèle
            targets: (B, 1, H, W) - masques ground truth [0, 1]
        """
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum() + targets.sum() + self.smooth
        )
        return 1.0 - dice


class FocalLoss(nn.Module):
    """
    Focal Loss pour gérer le déséquilibre de classes.
    Focalise l'apprentissage sur les exemples difficiles.
    """
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        loss = (focal_weight * bce).mean()
        return loss


class BCEDiceLoss(nn.Module):
    """
    Combinaison de BCE Loss et Dice Loss.
    La BCE assure la stabilité, le Dice gère le déséquilibre.
    """
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def get_loss_function():
    """
    Retourne la fonction de loss selon la configuration.
    """
    loss_map = {
        "bce": nn.BCEWithLogitsLoss(),
        "dice": DiceLoss(),
        "bce_dice": BCEDiceLoss(
            bce_weight=config.BCE_WEIGHT,
            dice_weight=config.DICE_WEIGHT,
        ),
        "focal": FocalLoss(),
    }

    if config.LOSS_TYPE not in loss_map:
        raise ValueError(
            f"Loss inconnue: {config.LOSS_TYPE}. "
            f"Choix possibles: {list(loss_map.keys())}"
        )

    loss_fn = loss_map[config.LOSS_TYPE]
    print(f"Loss function : {config.LOSS_TYPE}")
    return loss_fn


if __name__ == "__main__":
    # Test rapide du modèle
    print("=== Test du Modèle ===\n")

    model = build_model()
    model.to(config.DEVICE)

    # Créer un batch fictif
    dummy_input = torch.randn(2, 3, config.IMG_SIZE, config.IMG_SIZE).to(config.DEVICE)
    output = model(dummy_input)
    print(f"\nInput shape  : {dummy_input.shape}")
    print(f"Output shape : {output.shape}")

    # Tester la loss
    dummy_target = torch.randint(0, 2, (2, 1, config.IMG_SIZE, config.IMG_SIZE)).float().to(config.DEVICE)
    loss_fn = get_loss_function()
    loss = loss_fn(output, dummy_target)
    print(f"Loss value   : {loss.item():.4f}")
