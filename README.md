# Movie Poster Genre Classification 🎬

> "Is this movie Action or Drama?" — We taught computers to argue about it so you don't have to.

Multi-label genre classification from movie poster images using fine-tuned Vision Transformers. We threw three different pre-trained giants at the problem and watched them fight: **CLIP**, **DINOv3**, and **SigLIP**.

**The Masterminds Behind This Chaos:**

| Name | Student ID |
|---|---|
| Polikarpus Arya Pradhanika | 23/512404/TK/56325 |
| Chaira Nastya Warestri | 23/514942/TK/56550 |
| <span style="color:red">Muhammad Rhizal Rhomadon</span> | <span style="color:red">23/514719/TK/56511</span> |

---

## What Is This Thing

A model that looks at a movie poster and screams out one or more genres simultaneously. Because apparently one genre was never enough for Hollywood, and neither is it for us.

**14 genres the model can panic about:**

`action` `adventure` `animation` `comedy` `crime` `drama` `family` `fantasy` `horror` `musical` `mystery` `romance` `scifi` `thriller`

### The Dataset

- **Total**: 300 movie poster images, all labeled by human beings who had to watch a lot of movies (tough life)
- **Split**: images `1.jpg`–`250.jpg` for train/val, `251.jpg`–`300.jpg` for test
- **Train / Val / Test**: 200 / 50 / 50 images
- **Labels**: a 14-dimensional multi-hot vector per poster (1 = yes this genre, 0 = absolutely not)
- **Source**: Kaggle dataset `chairanastya/genre-images`

---

## Repository Structure

```
comvis-poster-genre-classification/
├── clip-final.ipynb      # CLIP (OpenAI) trying its best
├── dino-final.ipynb      # DINOv3 (Meta) also trying its best
├── siglib-final.ipynb    # SigLIP (Google) winning effortlessly
├── figures.ipynb         # Figure generator for the IEEE paper
└── README.md             # This document you are reading right now
```

---

## File Breakdown: The Three Contestants + One Bonus

### `figures.ipynb` — Figure Generator for the IEEE Paper

This notebook exists solely to produce publication-ready figures. It does not train anything. It just makes pretty charts and judges the data silently.

**What it generates:**

**Figure 1 — Label Distribution** (`label_distribution.png`)
A grouped bar chart showing how many positive instances each genre has across the three splits (Train/Val/Test). Genres are sorted by train frequency, so you can immediately see that Action and Drama are everywhere while Musical shows up 3 times and is basically a legend.

| Genre | Train count |
|---|---|
| Action | 137 |
| Drama | 113 |
| Adventure | 101 |
| Comedy | 63 |
| Thriller | 62 |
| Fantasy | 58 |
| Sci-fi | 58 |
| Crime | 39 |
| Animation | 38 |
| Mystery | 33 |
| Family | 30 |
| Romance | 29 |
| Horror | 17 |
| Musical | 3 |

**Requirements before running:**
- `genre.csv` available at the configured `CSV_PATH`
- `tuning_results_dinov2.csv`, `tuning_results_clip.csv`, `tuning_results_siglip.csv` exported from each experiment notebook (needed for threshold comparison figures, not yet implemented)

---

## File Breakdown: The Three Contestants

### `clip-final.ipynb` — CLIP ViT-L/14 (The OpenAI One)

CLIP was trained to match images with text captions across the entire internet. We ripped out its text brain, kept only the vision half, and told it to classify movie genres. It did surprisingly okay.

| Property | Value |
|---|---|
| Model | `openai/clip-vit-large-patch14` |
| Model size | ~1.71 GB (chunky) |
| Total parameters | 303,713,806 |
| Trainable parameters | 50,918,926 (last 4 layers only, we're not insane) |
| Image processor | `CLIPImageProcessor` |
| Feature extraction | `outputs.pooler_output` |
| Best threshold | 0.25 (the model is trigger-happy) |

**Classifier head (the part we actually trained):**
```
CLIPVisionModel → pooler_output → LayerNorm → Dropout(0.2) → Linear(hidden→512) → GELU → Dropout(0.3) → Linear(512→14)
```

**Test set results:**

| Metric | Score |
|---|---|
| F1 Micro | 0.7772 |
| F1 Macro | 0.5960 |
| Exact Match | 20.00% |
| Jaccard Index | 65.21% |

---

### `dino-final.ipynb` — DINOv3 ViT-B/16 (The Tiny Fast One)

DINOv3 is a self-supervised model from Meta. It learned to see the world without any labels at all, which is philosophically impressive but means it needs more convincing for downstream tasks.

| Property | Value |
|---|---|
| Model | `facebook/dinov3-vitb16-pretrain-lvd1689m` |
| Model size | ~343 MB (the lightweight champion) |
| Total parameters | 86,062,862 |
| Trainable parameters | 86,062,862 (everything — it needed the extra push) |
| Image processor | `AutoImageProcessor` |
| Feature extraction | `outputs.last_hidden_state[:, 0, :]` (the CLS token) |
| Best threshold | 0.45 (more conservative than CLIP) |

**Key difference from CLIP/SigLIP:** DINOv3 has no `pooler_output`, so we grab the CLS token directly from `last_hidden_state`. Also it's tiny (~343 MB vs ~1.7–2.6 GB for the others), making it the fastest to train at ~7–9 seconds/epoch. Speed is great. Performance... less great.

**Test set results:**

| Metric | Score |
|---|---|
| F1 Micro | 0.7549 |
| F1 Macro | 0.5550 |
| Exact Match | 12.00% |
| Jaccard Index | 61.70% |

---

### `siglib-final.ipynb` — SigLIP Large/16-384 (The Overachiever)

SigLIP (Sigmoid Loss for Language Image Pre-Training) is Google's answer to CLIP. It replaces the softmax contrastive loss with sigmoid, which sounds like a minor detail but apparently makes a huge difference. Note: the filename says `siglib` — that's a typo that survived several git commits. The model inside is definitely SigLIP.

| Property | Value |
|---|---|
| Model | `google/siglip-large-patch16-384` |
| Model size | ~2.61 GB (absolutely massive) |
| Total parameters | 316,817,934 |
| Trainable parameters | 50,918,926 (last 4 layers, same deal as CLIP) |
| Image processor | `SiglipImageProcessor` |
| Feature extraction | `outputs.pooler_output` (falls back to mean pooling if `None`) |
| Best threshold | 0.40 |

**Why it beats CLIP despite similar architecture:** SigLIP uses a higher input resolution (384×384 vs 224×224), which means it sees more detail in posters. This comes at the cost of being painfully slow to train (~38–39 seconds/epoch). Worth it.

**Test set results:**

| Metric | Score |
|---|---|
| F1 Micro | 0.8325 |
| F1 Macro | 0.6681 |
| Exact Match | **38.00%** |
| Jaccard Index | **73.97%** |

---

## The Final Showdown

| | CLIP ViT-L/14 | DINOv3 ViT-B/16 | SigLIP L/16-384 |
|---|---|---|---|
| **Made by** | OpenAI | Meta | Google |
| **Size** | ~1.71 GB | ~343 MB | ~2.61 GB |
| **Training speed** | ~14 sec/epoch | ~8 sec/epoch | ~39 sec/epoch |
| **Feature source** | `pooler_output` | CLS token | `pooler_output` |
| **Best threshold** | 0.25 | 0.45 | 0.40 |
| **F1 Micro (test)** | 0.7772 | 0.7549 | **0.8325** |
| **F1 Macro (test)** | 0.5960 | 0.5550 | **0.6681** |
| **Exact Match** | 20.00% | 12.00% | **38.00%** |
| **Jaccard Index** | 65.21% | 61.70% | **73.97%** |

**Verdict:** SigLIP wins on every single metric. DINOv3 is fast and cute but gets last place. CLIP is the respectable middle child. If you have GPU time to spare, use SigLIP.

---

## Training Config (Same for All Three, We're Not Monsters)

| Hyperparameter | Value |
|---|---|
| Batch size | 8 |
| Epochs | 20 |
| Backbone LR | 1e-5 |
| Classifier LR | 1e-4 |
| Weight decay | 1e-4 |
| Trainable backbone layers | 4 (last layers only) |
| Loss function | BCEWithLogitsLoss + per-class weights (because some genres barely show up) |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Augmentation | RandomRotation, ColorJitter, RandomAffine, RandomHorizontalFlip |

---

## Requirements

```
torch
torchvision
transformers
scikit-learn
pandas
numpy
matplotlib
Pillow
tqdm
huggingface_hub
```
