"""
Site du projet RoadAnomaly (Streamlit) - version redesign.

Il lit directement les fichiers du projet (frames/, output/experiments/...) :
pas besoin de copier d'images ni de chiffres. Si tu relances run_experiments.py
(autres seeds), la page Resultats se met a jour toute seule.

Usage (a la racine du projet, a cote de config.py) :
    pip install streamlit
    streamlit run report_app.py

Recommande : copier aussi .streamlit/config.toml (theme clair, couleurs du site).

Optionnel : dossier assets/ avec demo_vache.png, demo_tronc.png, demo_visage.png
(captures des tests de l'interface, affichees dans l'analyse critique).
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
FRAMES = ROOT / "frames"
OUT = ROOT / "output"
EXP = OUT / "experiments"
ASSETS = ROOT / "assets"
ANOMALY_LABEL = 2
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ----------------------------------------------------------------------
# Charte graphique
# ----------------------------------------------------------------------
INK = "#0F1B2D"        # bleu bitume : titres, sidebar
SLATE = "#475569"      # texte secondaire
LINE = "#E2E8F0"       # bordures
PAPER = "#F6F8FB"      # fond de page
BLUE = "#1D4ED8"       # accent principal
SKY = "#0EA5E9"
TEAL = "#0D9488"
HAZARD = "#F5A524"     # jaune signalisation : l'accent memorable
RED = "#DC2626"        # anomalie
GREEN = "#15803D"
CHART_COLORS = [BLUE, SKY, TEAL, HAZARD, "#7C3AED"]

# A adapter : ce que chacun a fait (affiche dans la page Conclusion)
CONTRIBUTIONS = [
    ("Pipeline de base", "chargement des donnees, split, augmentation, modele, entrainement, "
                         "evaluation, prediction"),
    ("Comparaison et deploiement", "script de comparaison de 5 modeles, interface de demonstration, "
                                   "tests sur images externes, analyse des resultats"),
]

# nom de page -> icone
PAGE_ICONS = {
    "Introduction": "🏠", "Dataset": "🗂️", "Méthodologie": "🧪", "Modèles": "🧠",
    "Résultats": "📊", "Analyse critique": "🔍", "Démo en direct": "🎯", "Conclusion": "🏁",
}
PAGES = list(PAGE_ICONS)

# nom -> (architecture, encodeur, poids, role dans la comparaison)
MODELS_INFO = {
    "Unet_resnet34_scratch": ("U-Net", "ResNet34", "aucun (aléatoires)",
                              "Baseline : mesure l'apport du transfer learning."),
    "Unet_resnet34_imagenet": ("U-Net", "ResNet34", "ImageNet",
                               "Modèle de référence : U-Net + encodeur pré-entraîné."),
    "UnetPlusPlus_resnet34_imagenet": ("U-Net++", "ResNet34", "ImageNet",
                                       "Connexions plus denses : meilleurs contours ?"),
    "DeepLabV3Plus_resnet34_imagenet": ("DeepLabV3+", "ResNet34", "ImageNet",
                                        "Autre famille : analyse multi-échelle (ASPP)."),
    "Unet_resnet50_imagenet": ("U-Net", "ResNet50", "ImageNet",
                               "Encodeur plus profond : un modèle plus gros aide-t-il ?"),
}
METRICS = ["iou", "dice", "precision", "recall", "f1"]
LABELS = {"iou": "IoU", "dice": "Dice", "precision": "Précision", "recall": "Rappel", "f1": "F1"}

# ----------------------------------------------------------------------
# Style (CSS) et petits composants HTML
# ----------------------------------------------------------------------
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, p, li, label {{ font-family: 'Plus Jakarta Sans', sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Space Grotesk', sans-serif !important; color: {INK}; letter-spacing: -0.01em; }}
.stApp {{ background: {PAPER}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Sidebar */
[data-testid="stSidebar"] {{ background: {INK}; border-right: 4px solid {HAZARD}; }}
[data-testid="stSidebar"] * {{ color: #E6ECF5; }}
[data-testid="stSidebar"] h1 {{ color: #FFFFFF; font-size: 1.5rem; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 4px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
    padding: 10px 14px; border-radius: 10px; width: 100%; cursor: pointer;
    transition: background .15s ease;
}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,.08); }}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
    background: {HAZARD}; box-shadow: inset 0 0 0 1px rgba(0,0,0,.05);
}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {{ color: {INK}; font-weight: 700; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.12); }}

/* Hero */
.hero {{
    position: relative; overflow: hidden; border-radius: 18px; padding: 34px 38px 30px 38px;
    background: linear-gradient(120deg, {INK} 0%, #1B3358 100%); color: #fff; margin-bottom: 26px;
}}
.hero::after {{
    content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 8px;
    background: repeating-linear-gradient(-45deg, {HAZARD} 0 14px, {INK} 14px 28px);
}}
.hero .hero-ico {{ font-size: 2.1rem; margin-bottom: 6px; }}
.hero h1 {{ color: #fff !important; font-size: 2.1rem; margin: 0 0 6px 0; padding: 0; line-height: 1.15; }}
.hero p {{ color: #C7D3E6; margin: 0; font-size: 1.02rem; max-width: 760px; }}

/* Titres de section */
.sec {{ display: flex; align-items: center; gap: 12px; margin: 30px 0 12px 0; }}
.sec .ico {{
    width: 38px; height: 38px; display: grid; place-items: center; font-size: 1.15rem;
    background: #fff; border: 1px solid {LINE}; border-radius: 10px;
}}
.sec h2 {{ margin: 0 !important; padding: 0 !important; font-size: 1.45rem !important; }}
h3 {{ font-size: 1.15rem !important; margin-top: 1.2rem !important; }}

/* Cartes */
.card {{
    background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 18px 20px; height: 100%;
}}
.card h4 {{ margin: 0 0 4px 0; font-size: 1.02rem; }}
.card p {{ margin: 0; color: {SLATE}; font-size: .92rem; line-height: 1.5; }}
.card .tag {{
    display: inline-block; font-size: .74rem; font-weight: 600; padding: 2px 9px; border-radius: 999px;
    background: #EEF2FF; color: {BLUE}; margin: 0 6px 8px 0;
}}
.card .tag.alt {{ background: #FEF3C7; color: #92400E; }}
.card .tag.gray {{ background: #F1F5F9; color: {SLATE}; }}

.stat {{
    background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px;
    border-left: 5px solid var(--c, {BLUE});
}}
.stat .v {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.9rem; font-weight: 700; color: {INK}; line-height: 1.1; }}
.stat .l {{ font-size: .85rem; color: {SLATE}; margin-top: 4px; }}
.stat .h {{ font-size: .78rem; color: #94A3B8; margin-top: 2px; }}

.bar {{ height: 8px; background: #EEF2F7; border-radius: 99px; overflow: hidden; margin-top: 10px; }}
.bar > span {{ display: block; height: 100%; background: var(--c, {BLUE}); border-radius: 99px; }}

.pill {{
    display: inline-flex; align-items: center; gap: 8px; padding: 7px 14px; border-radius: 999px;
    font-size: .88rem; font-weight: 600; margin: 4px 0 12px 0;
}}
.pill.ok {{ background: #DCFCE7; color: {GREEN}; }}
.pill.warn {{ background: #FEF3C7; color: #92400E; }}
.pill.info {{ background: #E0F2FE; color: #075985; }}

.verdict {{
    display: flex; align-items: center; gap: 18px; border-radius: 16px; padding: 20px 24px; margin: 16px 0;
    background: #fff; border: 1px solid {LINE}; border-left: 8px solid var(--c, {RED});
}}
.verdict .vi {{ font-size: 2.2rem; }}
.verdict .vt {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.3rem; font-weight: 700; color: {INK}; }}
.verdict .vd {{ color: {SLATE}; font-size: .95rem; margin-top: 2px; }}

.step {{ display: flex; align-items: center; gap: 10px; font-weight: 700; color: {INK}; margin-bottom: 6px;
    font-family: 'Space Grotesk', sans-serif; }}
.step .n {{ width: 26px; height: 26px; border-radius: 50%; background: {BLUE}; color: #fff;
    display: grid; place-items: center; font-size: .82rem; }}

/* Composants Streamlit */
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 14px; border-color: {LINE}; background: #fff; }}
[data-testid="stMetric"] {{
    background: #fff; border: 1px solid {LINE}; border-left: 5px solid {BLUE};
    border-radius: 14px; padding: 14px 18px;
}}
[data-testid="stMetricValue"] {{ font-family: 'Space Grotesk', sans-serif; color: {INK}; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stImage"] img {{ border-radius: 10px; border: 1px solid {LINE}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 12px; overflow: hidden; }}
[data-testid="stExpander"] {{ background: #fff; border-radius: 12px; border-color: {LINE}; }}
.stSlider [role="slider"] {{ background: {HAZARD}; box-shadow: 0 0 0 4px rgba(245,165,36,.25); }}
div[data-testid="stCaptionContainer"] {{ color: {SLATE}; }}
</style>
"""


def hero(title, subtitle, icon):
    st.markdown(f'<div class="hero"><div class="hero-ico">{icon}</div><h1>{title}</h1>'
                f'<p>{subtitle}</p></div>', unsafe_allow_html=True)


def section(title, icon):
    st.markdown(f'<div class="sec"><div class="ico">{icon}</div><h2>{title}</h2></div>',
                unsafe_allow_html=True)


def stat(label, value, hint="", color=BLUE, bar=None):
    """Carte chiffre. bar = valeur entre 0 et 1 pour afficher une jauge."""
    gauge = ""
    if bar is not None and not (isinstance(bar, float) and np.isnan(bar)):
        gauge = f'<div class="bar"><span style="width:{max(0, min(1, bar)) * 100:.0f}%"></span></div>'
    h = f'<div class="h">{hint}</div>' if hint else ""
    return (f'<div class="stat" style="--c:{color}"><div class="v">{value}</div>'
            f'<div class="l">{label}</div>{h}{gauge}</div>')


def card(title, body, tags=(), icon=""):
    t = "".join(f'<span class="tag {c}">{x}</span>' for x, c in tags)
    return f'<div class="card">{t}<h4>{icon} {title}</h4><p>{body}</p></div>'


def pill(text, kind="info", icon=""):
    st.markdown(f'<span class="pill {kind}">{icon} {text}</span>', unsafe_allow_html=True)


def step(n, text):
    st.markdown(f'<div class="step"><span class="n">{n}</span>{text}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Donnees
# ----------------------------------------------------------------------
def category(name):
    n = name.lower()
    for prefix, label in [("animals", "Animaux"), ("cones", "Cônes"), ("obstacles", "Obstacles"),
                          ("lost_tires", "Pneus perdus"), ("vehicle", "Véhicules")]:
        if n.startswith(prefix):
            return label
    return "Autre"


@st.cache_data
def list_frames():
    fl = ROOT / "frame_list.json"
    if fl.exists():
        return json.loads(fl.read_text(encoding="utf-8"))
    return sorted(p.name for p in FRAMES.glob("*.webp"))


def load_mask(name):
    """Masque booleen (True = anomalie) ou None."""
    p = FRAMES / (Path(name).stem + ".labels") / "labels_semantic.png"
    if not p.exists():
        return None
    return np.array(Image.open(p).convert("L")) == ANOMALY_LABEL


@st.cache_data
def dataset_stats():
    rows = []
    for n in list_frames():
        m = load_mask(n)
        rows.append({"image": n, "catégorie": category(n),
                     "anomalie (%)": float(m.mean() * 100) if m is not None else np.nan})
    return pd.DataFrame(rows)


@st.cache_data
def split_map():
    """Split train/val/test du pipeline (via dataset.get_splits), {} si indisponible."""
    try:
        sys.path.insert(0, str(ROOT))
        import dataset as ds
        tr, va, te = ds.get_splits()
        out = {}
        for lst, lab in ((tr, "train"), (va, "val"), (te, "test")):
            for f in lst:
                out[f] = lab
        return out
    except Exception:
        return {}


@st.cache_data(ttl=30)
def load_runs():
    p = EXP / "results_raw.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def aggregate(runs):
    latest = {}
    for r in runs:
        latest[(r["name"], r["seed"])] = r
    names = [n for n in MODELS_INFO if any(k[0] == n for k in latest)]
    names += sorted({k[0] for k in latest} - set(names))
    rows = []
    for name in names:
        rs = [r for (n, _), r in latest.items() if n == name]
        row = {"model": name, "n": len(rs), "params_M": rs[0]["params"] / 1e6,
               "minutes": float(np.mean([r["train_minutes"] for r in rs]))}
        for k in METRICS:
            vals = [r["test"][k] for r in rs]
            row[k] = float(np.mean(vals))
            row[k + "_std"] = float(np.std(vals))
        rows.append(row)
    return rows


def fmt(row, k):
    if row["n"] > 1:
        return f"{row[k]:.3f} ± {row[k + '_std']:.3f}"
    return f"{row[k]:.3f}"


def histories():
    out = []
    for p in sorted(EXP.glob("*/seed*/logs/training_history.json")):
        out.append((p.parents[2].name, p.parents[1].name, p))
    return out


def find_checkpoints():
    cks = sorted(EXP.glob("*/seed*/checkpoints/best_model.pth"))
    base = OUT / "checkpoints" / "best_model.pth"
    if base.exists():
        cks.append(base)
    return cks


# ----------------------------------------------------------------------
# Inference (torch importe seulement dans la page demo)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle…")
def load_model(path_str):
    import torch
    import segmentation_models_pytorch as smp
    ckpt = torch.load(path_str, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    arch = cfg.get("model_arch", "Unet")
    enc = cfg.get("encoder_name", "resnet34")
    size = cfg.get("img_size", 256)
    cls = {"Unet": smp.Unet, "UnetPlusPlus": smp.UnetPlusPlus,
           "DeepLabV3Plus": smp.DeepLabV3Plus}[arch]
    model = cls(encoder_name=enc, encoder_weights=None, in_channels=3, classes=1, activation=None)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, size, arch, enc


def predict_prob(model, size, img):
    import torch
    x = np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        return torch.sigmoid(model(t))[0, 0].numpy().astype(np.float32)


def render(img, prob, thr, alpha):
    """Superpose l'anomalie en rouge. Retourne (overlay, heatmap, % anomalie)."""
    import matplotlib.cm as cm
    W, H = img.size
    prob_full = np.asarray(Image.fromarray(prob).resize((W, H), Image.BILINEAR))
    orig = np.asarray(img, dtype=np.float32)
    mask = prob_full > thr
    over = orig.copy()
    over[mask] = (1 - alpha) * orig[mask] + alpha * np.array([255, 0, 0], dtype=np.float32)
    heat = (cm.hot(np.clip(prob_full, 0, 1))[..., :3] * 255).astype(np.uint8)
    return over.clip(0, 255).astype(np.uint8), heat, float(mask.mean() * 100)


def overlay_mask(img, mask, alpha=0.55):
    """Masque booleen en rouge sur l'image (le masque est redimensionne si besoin)."""
    W, H = img.size
    if mask.shape != (H, W):
        mask = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
    arr = np.asarray(img, dtype=np.float32).copy()
    arr[mask] = (1 - alpha) * arr[mask] + alpha * np.array([255, 0, 0], dtype=np.float32)
    return arr.clip(0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------
def page_intro(agg):
    hero("Détection d'anomalies routières par Deep Learning",
         "Un animal, un cône, un pneu perdu : localiser au pixel près ce qu'un véhicule autonome "
         "n'a pas appris à reconnaître. Projet du module Deep Learning · dataset RoadAnomaly.", "🚗")

    names = list_frames()
    c1, c2, c3 = st.columns(3)
    c1.markdown(stat("Images annotées", len(names), "avec masque pixel par pixel", BLUE), unsafe_allow_html=True)
    c2.markdown(stat("Modèles comparés", len(agg) if agg else len(MODELS_INFO),
                     "architectures et encodeurs", TEAL), unsafe_allow_html=True)
    if agg:
        best = max(agg, key=lambda r: r["iou"])
        c3.markdown(stat("Meilleur IoU (test)", f"{best['iou']:.3f}", best["model"].split("_")[0], HAZARD,
                         bar=best["iou"]), unsafe_allow_html=True)
    else:
        c3.markdown(stat("Meilleur IoU (test)", "-", "lance run_experiments.py", HAZARD), unsafe_allow_html=True)

    section("Le problème", "⚠️")
    st.markdown(
        "Un véhicule autonome est entraîné sur des objets **attendus** (voitures, piétons, panneaux). "
        "Mais la route réserve des surprises : un animal, un rocher tombé, un cône, un pneu perdu. "
        "Ces obstacles sont **rares mais critiques** pour la sécurité, et un modèle qui ne les a jamais "
        "vus risque de les ignorer.\n\n"
        "Nous voulons **localiser ces anomalies au niveau du pixel** : pour chaque photo de route, "
        "produire un masque qui colore exactement la zone dangereuse."
    )

    section("Objectifs", "🎯")
    goals = [("🔎", "Explorer", "le dataset et ses annotations pixel par pixel."),
             ("✂️", "Préparer", "les données et les séparer en train / validation / test."),
             ("⚖️", "Comparer", "plusieurs modèles, avec et sans transfer learning."),
             ("📐", "Évaluer", "avec IoU, Dice, précision, rappel et F1."),
             ("💡", "Analyser", "les résultats, les échecs et les pistes d'amélioration.")]
    cols = st.columns(len(goals))
    for col, (ico, t, d) in zip(cols, goals):
        col.markdown(card(t, d, icon=ico), unsafe_allow_html=True)

    section("Référence", "📚")
    st.markdown(
        "Lis, K., Nakka, K., Fua, P., Salzmann, M. (2019). *Detecting the Unexpected via Image "
        "Resynthesis*. International Conference on Computer Vision (ICCV). "
        "Les auteurs reconstruisent l'image avec un réseau génératif : ce qui est mal reconstruit "
        "signale une anomalie. Nous adoptons ici une approche **supervisée** (segmentation) et "
        "discutons ses limites face à l'inattendu."
    )


def page_dataset(agg):
    hero("Dataset RoadAnomaly",
         "Photos de routes contenant un danger inattendu, avec un masque dessiné pixel par pixel.", "🗂️")
    st.markdown(
        "Les masques ont été dessinés avec l'outil LabelGrab. Dans `labels_semantic.png` : "
        "**0 = fond**, **2 = anomalie**. Les images viennent de sources variées (voir `credits.txt`)."
    )
    df = dataset_stats()
    if df.empty:
        st.warning("Aucune image trouvée dans `frames/`.")
        return
    smap = split_map()
    df["split"] = df["image"].map(smap).fillna("?")

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.subheader("🏷️ Images par catégorie")
        st.bar_chart(df.groupby("catégorie").size().rename("images"), color=BLUE)
    with c2.container(border=True):
        st.subheader("📏 Part moyenne de pixels d'anomalie (%)")
        st.bar_chart(df.groupby("catégorie")["anomalie (%)"].mean(), color=HAZARD)
    if smap:
        st.caption("Split utilisé par le pipeline : " + ", ".join(
            f"{k} = {v}" for k, v in df["split"].value_counts().items()) + " images.")
    else:
        st.caption("Split (42 train / 9 val / 9 test) : non lu, `dataset.py` introuvable ou inutilisable.")

    section("Explorer une image et son masque", "🖼️")
    name = st.selectbox("Image", df["image"], format_func=lambda n: f"{n}  [{smap.get(n, '?')}]")
    img = Image.open(FRAMES / name).convert("RGB")
    m = load_mask(name)
    a, b = st.columns(2)
    a.image(img, caption=f"Image · {category(name)}")
    if m is not None:
        b.image(overlay_mask(img, m), caption=f"Masque (rouge) · {m.mean() * 100:.1f}% de l'image")
    else:
        b.info("Pas de masque pour cette image.")
    with st.expander("📋 Tableau complet"):
        st.dataframe(df.round(2), hide_index=True)


def page_method(agg):
    hero("Méthodologie", "De l'image brute au modèle évalué : chaque étape, avec les choix qui "
                         "rendent la comparaison équitable.", "🧪")

    section("Préparation des données", "🧹")
    st.markdown(
        "- Images redimensionnées en **256 × 256**, normalisées avec les statistiques ImageNet.\n"
        "- Masque binaire : pixel = 2 → **1 (anomalie)**, sinon 0.\n"
        "- Split reproductible **70 / 15 / 15 %** (graine 42) : 42 images d'entraînement, 9 de "
        "validation, 9 de test.\n"
        "- **Data augmentation** (Albumentations) appliquée **de façon identique à l'image et au "
        "masque** : retournements, transformations affines, variations de couleur, flou, "
        "suppression de zones. Elle compense le très petit nombre d'images."
    )
    section("Entraînement", "⚙️")
    st.markdown(
        "- Perte combinée **0,5 × BCE + 0,5 × Dice** : la BCE stabilise, le Dice gère le déséquilibre "
        "(l'anomalie occupe peu de pixels).\n"
        "- Optimiseur **Adam** (lr 1e-4, weight decay 1e-4), schedule **cosine**, batch 4, "
        "30 epochs maximum.\n"
        "- **Early stopping** (patience 10) sur le Dice de validation ; le meilleur checkpoint est "
        "conservé, puis évalué **une seule fois** sur le test.\n"
        "- Mêmes hyperparamètres, même split et mêmes graines pour tous les modèles, afin que la "
        "comparaison soit équitable."
    )
    section("Métriques", "📐")
    with st.container(border=True):
        st.latex(r"\mathrm{IoU}=\frac{|P\cap G|}{|P\cup G|}\qquad "
                 r"\mathrm{Dice}=\frac{2\,|P\cap G|}{|P|+|G|}")
        st.latex(r"\mathrm{Précision}=\frac{TP}{TP+FP}\qquad \mathrm{Rappel}=\frac{TP}{TP+FN}")
    st.markdown(
        "*P* : masque prédit, *G* : masque réel. Le **rappel** est crucial en conduite autonome (rater "
        "un obstacle est grave), la **précision** limite les fausses alertes. L'**accuracy** n'est pas "
        "utilisée : le fond domine l'image, elle serait élevée même sans rien détecter."
    )


def page_models(agg):
    hero("Modèles comparés", "Un encodeur qui comprend l'image, un décodeur qui dessine le masque. "
                             "On change une seule chose à la fois.", "🧠")
    st.markdown(
        "Un modèle de segmentation = un **encodeur** (comprend l'image, de plus en plus abstrait) et "
        "un **décodeur** (reconstruit un masque de la taille de l'image). On fait varier **une chose "
        "à la fois** : l'architecture, l'encodeur ou le point de départ des poids."
    )
    params = {r["model"]: r["params_M"] for r in agg}
    items = list(MODELS_INFO.items())
    for row_items in (items[:3], items[3:]):
        cols = st.columns(3)
        for col, (name, (arch, enc, w, role)) in zip(cols, row_items):
            tags = [(arch, ""), (enc, "gray"), ("ImageNet" if "ImageNet" in w else "Poids aléatoires",
                                                "" if "ImageNet" in w else "alt")]
            p = f" · {params[name]:.1f} M de paramètres" if name in params else ""
            col.markdown(card(name.replace("_", " "), role + p, tags=tags), unsafe_allow_html=True)
        st.write("")

    section("Comparaisons prévues", "⚖️")
    st.markdown(
        "- **From scratch vs ImageNet** (même U-Net) : effet du *transfer learning*.\n"
        "- **U-Net vs U-Net++ vs DeepLabV3+** (même encodeur) : effet de l'architecture.\n"
        "- **ResNet34 vs ResNet50** (même U-Net) : effet de la taille de l'encodeur."
    )
    section("Pourquoi ces choix", "💭")
    st.markdown(
        "- **U-Net** : référence en segmentation, marche bien avec peu de données grâce aux *skip "
        "connections* qui conservent les détails.\n"
        "- **U-Net++** : connexions denses entre encodeur et décodeur, utile pour les contours "
        "irréguliers (animaux, rochers).\n"
        "- **DeepLabV3+** : convolutions dilatées (ASPP), regarde l'image à plusieurs échelles ; utile "
        "quand les anomalies ont des tailles très différentes (cône vs vache).\n"
        "- **ResNet pré-entraîné sur ImageNet** : l'encodeur sait déjà reconnaître bords, textures et "
        "objets ; indispensable avec seulement 60 images."
    )


def page_results(agg):
    hero("Résultats", "Scores sur les images de test, courbes d'entraînement et prédictions.", "📊")
    if not agg:
        st.warning("Aucun résultat dans `output/experiments/results_raw.json`. "
                   "Lance d'abord : `python run_experiments.py`.")
        return
    nmin = min(r["n"] for r in agg)
    if nmin == 1:
        st.info("**Une seule exécution (seed) par modèle.** Les écarts entre modèles proches ne sont "
                "pas statistiquement fiables : lance d'autres seeds pour obtenir des moyennes ± écart-type.")
    else:
        st.success(f"Moyenne ± écart-type sur {nmin} seeds, évaluées sur les 9 images de test.")

    best_iou = max(agg, key=lambda r: r["iou"])
    best_rec = max(agg, key=lambda r: r["recall"])
    best_pre = max(agg, key=lambda r: r["precision"])
    c1, c2, c3 = st.columns(3)
    c1.markdown(stat("Meilleur IoU", f"{best_iou['iou']:.3f}", best_iou["model"], BLUE, bar=best_iou["iou"]),
                unsafe_allow_html=True)
    c2.markdown(stat("Meilleur rappel", f"{best_rec['recall']:.3f}", best_rec["model"], TEAL,
                     bar=best_rec["recall"]), unsafe_allow_html=True)
    c3.markdown(stat("Meilleure précision", f"{best_pre['precision']:.3f}", best_pre["model"], HAZARD,
                     bar=best_pre["precision"]), unsafe_allow_html=True)

    section("Tableau comparatif", "🧾")
    rows = []
    for r in agg:
        info = MODELS_INFO.get(r["model"], ("", "", "", ""))
        row = {"Modèle": r["model"], "Poids": info[2], "Params (M)": round(r["params_M"], 1)}
        for k in METRICS:
            row[LABELS[k]] = fmt(r, k)
        row["Temps (min)"] = round(r["minutes"], 1)
        row["Seeds"] = r["n"]
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    with st.container(border=True):
        st.subheader("📶 IoU, Dice et F1 par modèle")
        chart = pd.DataFrame({LABELS[k]: [r[k] for r in agg] for k in ("iou", "dice", "f1")},
                             index=[r["model"] for r in agg])
        st.bar_chart(chart, color=[BLUE, SKY, HAZARD])

    section("Courbes d'entraînement", "📈")
    hs = histories()
    if hs:
        keys = [f"{n} / {s}" for n, s, _ in hs]
        pick = st.selectbox("Modèle et seed", keys, index=min(1, len(keys) - 1))
        n, s, p = hs[keys.index(pick)]
        h = json.loads(p.read_text(encoding="utf-8"))
        ep = range(1, len(h["train_loss"]) + 1)
        a, b = st.columns(2)
        with a.container(border=True):
            st.caption("Dice (entraînement vs validation)")
            st.line_chart(pd.DataFrame({"Entraînement": h["train_dice"], "Validation": h["val_dice"]}, index=ep),
                          color=[SKY, HAZARD])
        with b.container(border=True):
            st.caption("Loss (entraînement vs validation)")
            st.line_chart(pd.DataFrame({"Entraînement": h["train_loss"], "Validation": h["val_loss"]}, index=ep),
                          color=[SKY, HAZARD])
        pred = p.parents[1] / "results" / "test_predictions.png"
        if pred.exists():
            section("Prédictions sur le jeu de test", "🖼️")
            st.caption("De gauche à droite : image, masque réel, probabilité prédite, masque prédit.")
            st.image(str(pred))
    else:
        st.caption("Aucun historique d'entraînement trouvé.")

    cat = OUT / "results" / "category_comparison.png"
    if cat.exists():
        with st.expander("🏷️ Performance par catégorie (modèle de base, evaluate.py)"):
            st.image(str(cat))


def analysis_points(agg):
    pts = []
    d = {r["model"]: r for r in agg}
    a, b = d.get("Unet_resnet34_scratch"), d.get("Unet_resnet34_imagenet")
    if a and b:
        pts.append(("🚀", f"**Le transfer learning aide.** À architecture identique (U-Net ResNet34), "
                          f"l'IoU passe de {a['iou']:.3f} (from scratch) à {b['iou']:.3f} (ImageNet), "
                          f"et le Dice de {a['dice']:.3f} à {b['dice']:.3f}."))
    best = max(agg, key=lambda r: r["iou"])
    pts.append(("🏆", f"**Meilleur score** : {best['model']} (IoU {best['iou']:.3f}, Dice {best['dice']:.3f}, "
                      f"{best['n']} seed(s))."))
    pre = [r for r in agg if r["model"] != "Unet_resnet34_scratch"]
    cautious = [r for r in pre if r["precision"] > r["recall"]]
    if pre:
        pts.append(("🐢", f"**Modèles prudents** : {len(cautious)} des {len(pre)} modèles pré-entraînés ont une "
                          "précision supérieure au rappel. Ils évitent les fausses alertes mais ratent des morceaux "
                          "d'anomalie, ce qui est le mauvais côté du compromis en conduite autonome."))
    if a and a["precision"] < a["recall"]:
        pts.append(("🚨", "**Le modèle from scratch sur-détecte** : sa précision est faible, il colore beaucoup "
                          "de pixels à tort."))
    return pts


def page_analysis(agg):
    hero("Analyse critique", "Ce que disent les chiffres, où le modèle échoue, et ce qu'on ferait ensuite.", "🔍")
    if agg:
        section("Ce que montrent les résultats", "📌")
        for ico, p in analysis_points(agg):
            with st.container(border=True):
                st.markdown(f"{ico}&nbsp; {p}")
        if min(r["n"] for r in agg) == 1:
            st.warning("Une seule seed par modèle : le classement entre modèles pré-entraînés proches "
                       "(par exemple 0,45 vs 0,46 d'IoU) n'est pas fiable. Un même modèle, relancé, peut "
                       "varier de plusieurs points d'IoU.")
    section("Limites", "🚧")
    st.markdown(
        "- **Très peu de données** : 60 images, seulement **9 en test**. Une ou deux images difficiles "
        "suffisent à faire bouger les scores.\n"
        "- **Résolution 256 × 256** : les petites anomalies peuvent disparaître au redimensionnement.\n"
        "- **Compromis précision / rappel** : le seuil de décision (0,5 par défaut) peut être ajusté, "
        "au prix de plus de fausses alertes.\n"
        "- **Approche supervisée** : le modèle reconnaît les *types* d'obstacles vus à l'entraînement, "
        "pas « tout ce qui est inattendu »."
    )
    section("Cas d'échec observés (tests de l'interface)", "🧯")
    st.caption("Captures réalisées avec le premier modèle entraîné (U-Net ResNet34 ImageNet).")
    cases = [("demo_vache.png", "🟢 Vache et veau : bien détectés (image proche du dataset, résultat optimiste)."),
             ("demo_tronc.png", "🟠 Tronc d'arbre (catégorie inconnue) : détection partielle."),
             ("demo_visage.png", "🔴 Visage collé sur la route : non détecté.")]
    shown = False
    for fname, cap in cases:
        p = ASSETS / fname
        if p.exists():
            st.image(str(p), caption=cap)
            shown = True
    if not shown:
        for _, cap in cases:
            st.markdown("- " + cap)
    st.markdown(
        "Ces trois cas illustrent la limite centrale : un modèle supervisé généralise mal aux objets "
        "éloignés de ceux de l'entraînement, c'est précisément le problème posé par l'article de Lis et al."
    )
    section("Pistes d'amélioration", "🛠️")
    st.markdown(
        "- Plusieurs seeds ou validation croisée pour des scores fiables.\n"
        "- Évaluation **par catégorie jamais vue** (entraîner sans *obstacles*, tester dessus).\n"
        "- Métriques de détection d'anomalies : **AUROC, AUPRC, FPR95**.\n"
        "- Résolution plus élevée (512), augmentation plus ciblée.\n"
        "- Approches non supervisées : autoencodeur, resynthèse d'image, incertitude d'un modèle de route."
    )


def page_demo(agg):
    hero("Démo en direct",
         "Choisis un modèle et une photo de route : les zones jugées dangereuses apparaissent en rouge.", "🎯")
    ckpts = find_checkpoints()
    if not ckpts:
        st.warning("Aucun checkpoint trouvé. Lance `python train.py` ou `python run_experiments.py`.")
        return
    labels = [p.relative_to(ROOT).as_posix() for p in ckpts]
    idx = 0
    if agg:
        best = max(agg, key=lambda r: r["iou"])["model"]
        for i, l in enumerate(labels):
            if f"/{best}/" in l:
                idx = i
                break

    # ---- Panneau de controle : 3 colonnes ----
    left, mid, right = st.columns([1.15, 1.15, 1])
    with left.container(border=True):
        step(1, "Modèle")
        choice = st.selectbox("Checkpoint", labels, index=idx, label_visibility="collapsed")
        st.caption("Le meilleur modèle (IoU) est présélectionné.")

    gt, tag = None, None
    with mid.container(border=True):
        step(2, "Image")
        src = st.radio("Source", ["Image du dataset", "Importer une photo"], horizontal=True,
                       label_visibility="collapsed")
        if src == "Image du dataset":
            names = list_frames()
            smap = split_map()
            name = st.selectbox("Image", names, format_func=lambda n: f"{n}  [{smap.get(n, '?')}]",
                                label_visibility="collapsed")
            img = Image.open(FRAMES / name).convert("RGB")
            gt, tag = load_mask(name), smap.get(name)
        else:
            up = st.file_uploader("Photo de route", type=["jpg", "jpeg", "png", "webp"],
                                  label_visibility="collapsed")
            img = Image.open(up).convert("RGB") if up is not None else None

    with right.container(border=True):
        step(3, "Réglages")
        thr = st.slider("Seuil de détection", 0.05, 0.95, 0.5, 0.05,
                        help="Plus bas : plus de pixels détectés (meilleur rappel, plus de fausses alertes).")
        alpha = st.slider("Opacité du rouge", 0.1, 1.0, 0.6, 0.1, help="Réglage d'affichage uniquement.")

    if img is None:
        st.info("📤 Importe une photo de route pour lancer la détection.")
        return

    try:
        model, size, arch, enc = load_model(str(ckpts[labels.index(choice)]))
    except ModuleNotFoundError:
        st.error("Pour la démo, installe PyTorch et segmentation-models-pytorch : "
                 "`pip install -r requirements.txt`.")
        return
    prob = predict_prob(model, size, img)
    over, heat, ratio = render(img, prob, thr, alpha)
    conf = float(prob.max())

    # ---- Provenance de l'image ----
    if tag == "train":
        pill("Image d'entraînement : le résultat est optimiste", "warn", "⚠️")
    elif tag == "test":
        pill("Image de test : le modèle ne l'a jamais vue", "ok", "✅")
    elif tag == "val":
        pill("Image de validation", "info", "ℹ️")

    # ---- Resultats visuels ----
    a, b, c = st.columns(3)
    with a.container(border=True):
        st.markdown("**🖼️ Image d'origine**")
        st.image(img)
    with b.container(border=True):
        st.markdown("**🔴 Anomalie détectée**")
        st.image(over)
    with c.container(border=True):
        st.markdown("**🌡️ Carte de probabilité**")
        st.image(heat)

    # ---- Verdict ----
    if ratio < 0.3:
        st.markdown(
            f'<div class="verdict" style="--c:{GREEN}"><div class="vi">✅</div><div>'
            f'<div class="vt">Aucune anomalie significative</div>'
            f'<div class="vd">{ratio:.2f}% de l\'image dépasse le seuil de {thr:.2f}.</div></div></div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="verdict" style="--c:{RED}"><div class="vi">🚨</div><div>'
            f'<div class="vt">Anomalie détectée sur {ratio:.2f}% de l\'image</div>'
            f'<div class="vd">Confiance maximale du modèle : {conf:.2f} (seuil de décision : {thr:.2f}).</div>'
            f'</div></div>', unsafe_allow_html=True)

    # ---- Cartes chiffrees ----
    cards = [stat("Surface détectée", f"{ratio:.2f}%", "part de l'image en rouge", RED, bar=min(ratio / 100, 1)),
             stat("Confiance max", f"{conf:.2f}", "probabilité la plus élevée", BLUE, bar=conf)]
    if gt is not None:
        g = np.array(Image.fromarray(gt.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 127
        pr = prob > thr
        inter, union = (g & pr).sum(), (g | pr).sum()
        iou = inter / union if union else float("nan")
        dice = 2 * inter / (g.sum() + pr.sum()) if (g.sum() + pr.sum()) else float("nan")
        cards += [stat("IoU sur cette image", f"{iou:.3f}", "recouvrement avec le masque réel", TEAL, bar=iou),
                  stat("Dice sur cette image", f"{dice:.3f}", "similarité avec le masque réel", HAZARD, bar=dice)]
    for col, html in zip(st.columns(len(cards)), cards):
        col.markdown(html, unsafe_allow_html=True)

    st.caption(f"🧠 Modèle : {arch} / {enc} · image redimensionnée à {size}×{size} pour la prédiction.")


def page_conclusion(agg):
    hero("Conclusion", "Ce qu'on retient, ce qui reste ouvert, et qui a fait quoi.", "🏁")
    if agg:
        best = max(agg, key=lambda r: r["iou"])
        st.markdown(f"Dans notre comparaison, **{best['model']}** obtient le meilleur score "
                    f"(IoU {best['iou']:.3f}, Dice {best['dice']:.3f}). "
                    "Le **transfer learning** est le facteur le plus important avec si peu de données.")
    st.markdown(
        "Les modèles détectent bien les types d'obstacles vus à l'entraînement, mais généralisent "
        "mal à des objets très différents. Pour une conduite autonome, ce serait insuffisant : il "
        "faudrait des approches qui détectent *l'inattendu* sans l'avoir vu."
    )
    section("Contributions", "🤝")
    cols = st.columns(len(CONTRIBUTIONS))
    for col, (who, what) in zip(cols, CONTRIBUTIONS):
        col.markdown(card(who, what, icon="✔️"), unsafe_allow_html=True)
    section("Références", "📚")
    st.markdown(
        "- Lis, K., Nakka, K., Fua, P., Salzmann, M. (2019). *Detecting the Unexpected via Image "
        "Resynthesis*. ICCV.\n"
        "- Dataset RoadAnomaly (EPFL CVLab), annotations CC BY-SA 4.0 ; crédits des images : `credits.txt`.\n"
        "- `segmentation_models_pytorch`, PyTorch, Albumentations."
    )


def main():
    st.set_page_config(page_title="RoadAnomaly", page_icon="🚗", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    agg = aggregate(load_runs())
    st.sidebar.title("🚗 RoadAnomaly")
    st.sidebar.caption("Détection d'anomalies routières par segmentation sémantique")
    st.sidebar.divider()
    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed",
                            format_func=lambda p: f"{PAGE_ICONS[p]}  {p}")
    st.sidebar.divider()
    st.sidebar.caption("Les résultats sont lus directement dans `output/experiments/`.")
    {"Introduction": page_intro, "Dataset": page_dataset, "Méthodologie": page_method,
     "Modèles": page_models, "Résultats": page_results, "Analyse critique": page_analysis,
     "Démo en direct": page_demo, "Conclusion": page_conclusion}[page](agg)


if __name__ == "__main__":
    main()