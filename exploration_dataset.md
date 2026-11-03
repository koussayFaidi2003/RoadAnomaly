# 🛣️ Exploration Complète du Dataset RoadAnomaly

## 1. Vue d'ensemble

Le **RoadAnomaly dataset** est un dataset de recherche créé par des chercheurs de l'**EPFL** (École Polytechnique Fédérale de Lausanne), notamment Krzysztof Lis, Krishna Nakka, Pascal Fua et Mathieu Salzmann. Il a été publié à **ICCV 2019** dans le papier *"Detecting the Unexpected via Image Resynthesis"*.

> [!IMPORTANT]
> L'objectif principal : **Détecter des objets inattendus/dangereux sur la route** pour la conduite autonome. Ce sont des situations **rares mais critiques pour la sécurité**.

---

## 2. Structure du Dataset

```
RoadAnomaly/
├── readme.md              ← Description du dataset
├── frame_list.json        ← Liste de tous les noms de fichiers images (60 images)
├── credits.txt            ← Sources et licences de chaque image
└── frames/                ← Dossier principal contenant TOUT le contenu
    ├── <nom_image>.webp                          ← Image originale
    └── <nom_image>.labels/                       ← Dossier d'annotations
        ├── labels_semantic.png                   ← ⭐ MASQUE PRINCIPAL (binaire)
        ├── labels_instance.png                   ← Masque par instance
        ├── labels_semantic_color.png             ← Masque coloré (visualisation)
        ├── index.json                            ← Métadonnées des instances
        ├── instance_XXX_gc_mask.png              ← Masques individuels d'instances
        └── instance_XXX_gc_state.npy             ← États GrabCut (outil d'annotation)
```

---

## 3. Les 60 Images — Catégories d'Anomalies

Le dataset contient **60 images** au format `.webp`, réparties en **5 catégories** :

### 🐄 Animals (31 images) — `animals01` à `animals31`
Les anomalies les plus représentées. Exemples :
| Fichier | Description |
|---------|-------------|
| `animals01` | Veaux sur une voie ferrée aux Philippines |
| `animals03` | Zèbres traversant la route |
| `animals06` | Moutons et agneaux sur la route |
| `animals17` | Rennes sur la route E6 en Norvège |
| `animals22` | Renard roux sur la route |
| `animals23` | Rhinocéros traversant |
| `animals27` | Ours sauvage |
| `animals31` | Cerf |

### 🚧 Cones (8 images) — `cones01` à `cones08`
Cônes de signalisation et barrières de chantier. Exemples :
| Fichier | Description |
|---------|-------------|
| `cones01` | Cônes sur Middle Street, Beeston |
| `cones02` | Cônes autour d'un regard |
| `cones06` | Cônes V&A Museum London |
| `cones08_can` | Cônes + canettes |

### 🪨 Obstacles (16 images) — `obstacles01` à `obstacles12`
Rochers, blocs et obstacles physiques. Exemples :
| Fichier | Description |
|---------|-------------|
| `obstacles01_boulder` | Gros rocher sur la route |
| `obstacles02_rock` | Roche |
| `obstacles03-06` | Hérissons tchèques en carton (obstacles anti-char) |
| `obstacles07` | Vrai hérisson tchèque |
| `obstacles08-11` | Différents rochers |
| `obstacles12_rocks2/4/5/6` | Séries de rochers |

### 🛞 Lost Tires (3 images) — `lost_tires03/08/09`
Pneus perdus sur la route, provenant de vidéos russes.

### 🚗 Vehicles (3 images) — `vehicle01` à `vehicle03`
Véhicules/situations inhabituels :
| Fichier | Description |
|---------|-------------|
| `vehicle01` | Homme portant du foin sur un vélo |
| `vehicle02` | Chargeuse à godets (Skid loader) |
| `vehicle03` | Chariots à bœufs en Chine |

---

## 4. Système d'Annotations (Labels)

C'est la partie **la plus importante** pour votre projet !

### 📌 `labels_semantic.png` — LE MASQUE PRINCIPAL

C'est une image PNG **en niveaux de gris** où chaque pixel a une valeur :

| Valeur pixel | Signification |
|---|---|
| `0` | **Background** — Fond (route, ciel, bâtiments...) = normal |
| `2` | **Anomaly** — Région anormale = objet dangereux à détecter |

> [!NOTE]
> C'est une **segmentation binaire** : pour votre modèle, vous pouvez simplifier en `0 = normal` et `1 = anomalie` (en convertissant le `2` en `1`).

### 📌 `labels_instance.png` — MASQUE PAR INSTANCE

Chaque objet anomalie distinct a un **ID unique**. Par exemple, si 3 vaches sont sur la route, chacune a un ID différent (1, 2, 3). Utile pour la **détection d'objets** (pas seulement la segmentation).

### 📌 `labels_semantic_color.png`

Version **colorée** du masque sémantique pour visualisation humaine rapide.

### 📌 `index.json` — MÉTADONNÉES STRUCTURÉES

Pour chaque image, ce fichier liste **toutes les instances d'anomalies** avec :
- `"id"` : identifiant de l'instance
- `"cls": 2` : classe = anomalie (toujours 2 dans ce dataset)
- `"crop_rect"` : rectangle englobant (bounding box) de la zone de travail de l'annotateur
- `"roi_rect"` : rectangle de la région d'intérêt réelle (ROI) de l'objet

Exemple de `index.json` (image `animals01` avec 3 veaux) :
```json
{
  "instances": [
    {
      "id": 1,
      "cls": 2,
      "crop_rect": [[166, 299], [572, 719]],
      "roi_rect": [[198, 331], [540, 687]]   ← Bounding box du veau 1
    },
    { "id": 2, "cls": 2, "roi_rect": [[991, 410], [1124, 580]] },
    { "id": 3, "cls": 2, "roi_rect": [[833, 409], [886, 487]] }
  ]
}
```

### 📌 `instance_XXX_gc_mask.png` et `instance_XXX_gc_state.npy`
Fichiers internes de l'outil **LabelGrab** (basé sur GrabCut). Ils sont utilisés pour régénérer les annotations. Vous n'avez **pas besoin** de ces fichiers pour entraîner votre modèle.

---

## 5. Format des Images

- **Format** : `.webp` (WebP — format Google, compressé mais haute qualité)
- **Taille** : Variable (différentes résolutions selon la source)
- Pour l'entraînement, il faudra **redimensionner** toutes les images à une taille fixe (ex: 512×512 ou 256×256)

---

## 6. Statistiques du Dataset

| Catégorie | Nombre d'images | % du total |
|---|---|---|
| Animals (animaux) | 31 | 51.7% |
| Obstacles (rochers, hérissons) | 16 | 26.7% |
| Cones (cônes) | 8 | 13.3% |
| Lost Tires (pneus perdus) | 3 | 5.0% |
| Vehicles (véhicules insolites) | 3 | 5.0% |
| **TOTAL** | **60** | **100%** |

> [!WARNING]
> **Dataset très petit !** Seulement 60 images. C'est typique pour les datasets d'anomalies (difficile à collecter). Cela impose des contraintes importantes sur votre approche :
> - **Transfer Learning** obligatoire (pas d'entraînement from scratch)
> - **Data Augmentation** intensive nécessaire
> - Risque de **surapprentissage** élevé si pas de régularisation

---

## 7. Licences et Sources

- **Annotations** : CC BY-SA 4.0 (librement utilisables avec attribution)
- **Images** : Diverses licences Creative Commons (CC0, CC BY, CC BY-SA)
- Sources : Wikimedia Commons, Flickr, sites web divers (médias polonais, russes, etc.)

---

## 8. Défi Principal pour le Projet

Le problème fondamental est le suivant :

```
❓ Comment un modèle entraîné sur des scènes de route "normales"
   peut-il identifier des pixels qui correspondent à des objets
   qu'il n'a jamais vus auparavant ?
```

### Approches possibles (selon le brief du prof) :

| Approche | Description | Adapté pour |
|---|---|---|
| **CNN de classification** | Classifier patches d'image comme anomalie/normal | Baseline simple |
| **Segmentation sémantique** (U-Net, DeepLab) | Prédire un masque pixel par pixel | Approche principale recommandée |
| **Transfer Learning** (ResNet, VGG) | Utiliser des features pré-entraînées sur ImageNet | Compenser le manque de données |
| **Autoencoders** | Reconstruire l'image normale, erreur de reconstruction = anomalie | Approche non supervisée intéressante |

---

## 9. Pipeline Recommandé pour le Projet

```
1. Chargement des données
   ├── Lire les .webp avec PIL ou OpenCV
   ├── Lire labels_semantic.png et convertir: 2→1 (anomalie), 0→0 (normal)
   └── Construire un torch.Dataset custom

2. Split Train/Val/Test
   ├── ~42 images train (70%)
   ├── ~9 images val (15%)
   └── ~9 images test (15%)

3. Preprocessing & Augmentation
   ├── Redimensionner à taille fixe (ex: 512×512)
   ├── Normaliser (mean/std ImageNet si transfer learning)
   └── Augmentation: flip, rotation, color jitter, random crop

4. Modèle: U-Net avec backbone ResNet pré-entraîné
   ├── Encoder: ResNet-50 pré-entraîné (ImageNet)
   └── Decoder: Upsampling + skip connections

5. Entraînement
   ├── Loss: Binary Cross-Entropy + Dice Loss (pour déséquilibre de classes)
   └── Optimizer: Adam, lr=1e-4

6. Évaluation
   └── IoU, Dice Score, Precision, Recall, F1-score
```

---

## 10. Points Clés à Retenir

> [!IMPORTANT]
> - Le masque principal est `labels_semantic.png` : **0 = fond, 2 = anomalie**
> - Les images sont en `.webp` — nécessite `Pillow` >= 8.2 ou `OpenCV`
> - Le dataset est **très petit** (60 images) → Transfer Learning + Augmentation essentiels
> - Correspondance image ↔ masque : `animals01.webp` ↔ `animals01.labels/labels_semantic.png`
> - La classe anomalie est **très rare** dans chaque image (déséquilibre) → utiliser Dice Loss ou Focal Loss
