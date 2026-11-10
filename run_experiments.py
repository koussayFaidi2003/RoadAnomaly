"""
Compare plusieurs modeles avec exactement la meme configuration.

Reutilise train.train() de ton collegue : on change juste config.* avant chaque run.
Meme split (RANDOM_SEED inchange), meme hyperparametres, plusieurs seeds d'entrainement.

Usage:
    python run_experiments.py                      # 5 modeles x 3 seeds
    python run_experiments.py --seeds 42           # 1 seule seed (test rapide)
    python run_experiments.py --epochs 5 --seeds 42   # test de bon fonctionnement
    python run_experiments.py --only Unet_resnet34_scratch Unet_resnet34_imagenet

Sorties dans output/experiments/ :
    results_raw.json    toutes les runs
    comparison.csv      tableau moyenne +- ecart-type par modele
    comparison.md       meme tableau, pret a coller dans le rapport
    comparison.png      graphique IoU / Dice / F1
"""
import os
import csv
import json
import time
import random
import argparse
import traceback

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

# (nom, architecture, encodeur, poids)
EXPERIMENTS = [
    ("Unet_resnet34_scratch",          "Unet",          "resnet34", None),
    ("Unet_resnet34_imagenet",         "Unet",          "resnet34", "imagenet"),
    ("UnetPlusPlus_resnet34_imagenet", "UnetPlusPlus",  "resnet34", "imagenet"),
    ("DeepLabV3Plus_resnet34_imagenet", "DeepLabV3Plus", "resnet34", "imagenet"),
    ("Unet_resnet50_imagenet",         "Unet",          "resnet50", "imagenet"),
]

METRICS = ["iou", "dice", "precision", "recall", "f1"]
OUT_ROOT = os.path.join(config.OUTPUT_DIR, "experiments")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params():
    from model import build_model
    m = build_model()
    return sum(p.numel() for p in m.parameters())


def run_one(name, arch, encoder, weights, seed, epochs):
    from train import train

    run_dir = os.path.join(OUT_ROOT, name, f"seed{seed}")
    config.MODEL_ARCH = arch
    config.ENCODER_NAME = encoder
    config.ENCODER_WEIGHTS = weights
    config.NUM_EPOCHS = epochs
    config.CHECKPOINTS_DIR = os.path.join(run_dir, "checkpoints")
    config.LOGS_DIR = os.path.join(run_dir, "logs")
    config.RESULTS_DIR = os.path.join(run_dir, "results")
    for d in (config.CHECKPOINTS_DIR, config.LOGS_DIR, config.RESULTS_DIR):
        os.makedirs(d, exist_ok=True)

    set_seed(seed)
    t0 = time.time()
    history, test_metrics = train()
    minutes = (time.time() - t0) / 60

    return {
        "name": name, "arch": arch, "encoder": encoder,
        "weights": weights or "none", "seed": seed,
        "params": count_params(),
        "train_minutes": round(minutes, 2),
        "epochs_run": len(history["train_loss"]),
        "best_val_dice": max(history["val_dice"]),
        "test": {k: float(test_metrics[k]) for k in METRICS},
    }


def aggregate(runs):
    """Moyenne et ecart-type par modele."""
    rows = []
    names = []
    for r in runs:
        if r["name"] not in names:
            names.append(r["name"])
    for name in names:
        rs = [r for r in runs if r["name"] == name]
        row = {
            "model": name,
            "weights": rs[0]["weights"],
            "params_M": round(rs[0]["params"] / 1e6, 1),
            "n_seeds": len(rs),
            "minutes": round(float(np.mean([r["train_minutes"] for r in rs])), 1),
        }
        for k in METRICS:
            vals = [r["test"][k] for r in rs]
            row[k + "_mean"] = float(np.mean(vals))
            row[k + "_std"] = float(np.std(vals))
        rows.append(row)
    return rows


def save_outputs(runs):
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(os.path.join(OUT_ROOT, "results_raw.json"), "w") as f:
        json.dump(runs, f, indent=2)
    if not runs:
        return

    rows = aggregate(runs)

    with open(os.path.join(OUT_ROOT, "comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    header = "| Modele | Poids | Params (M) | IoU | Dice | Precision | Recall | F1 | Temps (min) |"
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for r in rows:
        cells = [f"{r[k + '_mean']:.3f} ± {r[k + '_std']:.3f}" for k in METRICS]
        lines.append(f"| {r['model']} | {r['weights']} | {r['params_M']} | "
                     + " | ".join(cells) + f" | {r['minutes']} |")
    md = "\n".join(lines)
    with open(os.path.join(OUT_ROOT, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print("\n" + md + "\n")

    # Graphique
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(rows))
    width = 0.25
    for i, k in enumerate(["iou", "dice", "f1"]):
        ax.bar(x + i * width, [r[k + "_mean"] for r in rows], width,
               yerr=[r[k + "_std"] for r in rows], capsize=3, label=k.upper())
    ax.set_xticks(x + width)
    ax.set_xticklabels([r["model"] for r in rows], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (test set)")
    ax.set_title("Comparaison des modeles (moyenne ± ecart-type sur les seeds)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_ROOT, "comparison.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    p.add_argument("--only", nargs="+", default=None, help="noms de modeles a lancer")
    args = p.parse_args()

    exps = [e for e in EXPERIMENTS if args.only is None or e[0] in args.only]
    runs, failures = [], []

    for name, arch, encoder, weights in exps:
        for seed in args.seeds:
            print("\n" + "#" * 70)
            print(f"# {name} | seed {seed}")
            print("#" * 70)
            try:
                runs.append(run_one(name, arch, encoder, weights, seed, args.epochs))
            except Exception as e:  # une run qui plante ne doit pas arreter les autres
                traceback.print_exc()
                failures.append({"name": name, "seed": seed, "error": repr(e)})
            save_outputs(runs)  # sauvegarde progressive

    if failures:
        print("\nRuns echouees :")
        for f in failures:
            print(f"  - {f['name']} seed {f['seed']} : {f['error']}")
        with open(os.path.join(OUT_ROOT, "failures.json"), "w") as fh:
            json.dump(failures, fh, indent=2)

    print(f"\nTermine. Resultats dans : {OUT_ROOT}")


if __name__ == "__main__":
    main()
