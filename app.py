"""
Interface web : on uploade une photo de route, l'anomalie detectee s'affiche en rouge.

Usage:
    pip install gradio
    python app.py              # ouvre http://127.0.0.1:7860
    python app.py --share      # lien public temporaire (pour la demo)

Le modele est reconstruit depuis la config sauvegardee DANS le checkpoint
(architecture, encodeur, taille d'image) : pas besoin de modifier config.py,
et aucun telechargement des poids ImageNet.
"""
import os
import glob
import argparse

import numpy as np
import torch
import gradio as gr
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import segmentation_models_pytorch as smp

import config

ARCHS = {
    "Unet": smp.Unet,
    "UnetPlusPlus": smp.UnetPlusPlus,
    "DeepLabV3Plus": smp.DeepLabV3Plus,
}
DEVICE = torch.device(config.DEVICE)
MEAN = np.array(config.IMAGENET_MEAN, dtype=np.float32)
STD = np.array(config.IMAGENET_STD, dtype=np.float32)
_cache = {}


def find_checkpoints():
    pattern = os.path.join(config.OUTPUT_DIR, "**", "best_model.pth")
    return sorted(glob.glob(pattern, recursive=True))


def load(path):
    if path in _cache:
        return _cache[path]
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = ckpt.get("config", {})
    arch = cfg.get("model_arch", config.MODEL_ARCH)
    enc = cfg.get("encoder_name", config.ENCODER_NAME)
    size = cfg.get("img_size", config.IMG_SIZE)
    model = ARCHS[arch](encoder_name=enc, encoder_weights=None,
                        in_channels=config.IN_CHANNELS,
                        classes=config.NUM_CLASSES, activation=None)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    _cache[path] = (model, size, arch, enc)
    return _cache[path]


@torch.no_grad()
def segment(image, ckpt_path, threshold, alpha):
    if image is None:
        raise gr.Error("Charge d'abord une image.")
    if not ckpt_path:
        raise gr.Error("Aucun checkpoint disponible. Lance d'abord python train.py")

    model, size, arch, enc = load(ckpt_path)
    img = Image.fromarray(image).convert("RGB")
    W, H = img.size

    x = np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)

    prob = torch.sigmoid(model(t))[0, 0].cpu().numpy().astype(np.float32)
    # Remise a la taille d'origine pour un affichage net
    prob_full = np.asarray(Image.fromarray(prob, mode="F").resize((W, H), Image.BILINEAR))

    orig = np.asarray(img, dtype=np.float32)
    mask = prob_full > threshold
    overlay = orig.copy()
    red = np.array([255, 0, 0], dtype=np.float32)
    overlay[mask] = (1 - alpha) * orig[mask] + alpha * red
    overlay = overlay.clip(0, 255).astype(np.uint8)

    heat = (cm.hot(np.clip(prob_full, 0, 1))[..., :3] * 255).astype(np.uint8)

    ratio = float(mask.mean() * 100)
    if ratio < 0.05:
        verdict = "✅ Aucune anomalie détectée"
    else:
        verdict = f"⚠️ Anomalie détectée : {ratio:.2f}% de l'image"
    info = (f"{verdict}\nConfiance max : {prob_full.max():.2f}  |  "
            f"Modèle : {arch} / {enc}  |  Seuil : {threshold}")
    return overlay, heat, info


def build_ui():
    ckpts = find_checkpoints()
    default_ckpt = os.path.join(config.CHECKPOINTS_DIR, "best_model.pth")
    default = default_ckpt if default_ckpt in ckpts else (ckpts[0] if ckpts else None)

    with gr.Blocks(title="Road Anomaly Detection") as demo:
        gr.Markdown("# 🚗 Road Anomaly Detection\n"
                    "Charge une photo de route : les obstacles inattendus "
                    "(animaux, rochers, cônes, pneus...) sont colorés en rouge.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="numpy", label="Image de route")
                ckpt = gr.Dropdown(choices=ckpts, value=default, label="Modèle (checkpoint)")
                thr = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Seuil de détection")
                alpha = gr.Slider(0.1, 1.0, value=0.6, step=0.1, label="Opacité du rouge")
                btn = gr.Button("Détecter l'anomalie", variant="primary")
            with gr.Column():
                out_overlay = gr.Image(label="Anomalie détectée (rouge)")
                out_heat = gr.Image(label="Carte de probabilité")
                out_info = gr.Textbox(label="Résultat", lines=3)
        btn.click(segment, [inp, ckpt, thr, alpha], [out_overlay, out_heat, out_info])

        frames = os.path.join(config.FRAMES_DIR, "*.webp")
        examples = sorted(glob.glob(frames))[:6]
        if examples:
            gr.Examples(examples=examples, inputs=inp, label="Exemples du dataset")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build_ui().launch(share=a.share)
