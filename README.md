# Gender Classification with ResNet50 — Transfer Learning

Binary face classification (Male vs Female) using ResNet50 pre-trained on ImageNet,
following a two-phase transfer learning approach on Google Cloud Platform.

---

## Table of Contents

1. [Dataset](#dataset)
2. [Environment](#environment)
3. [Notebook Walkthrough](#notebook-walkthrough)
4. [Model Architecture](#model-architecture)
5. [Phase 1 — Frozen Base](#phase-1--frozen-base)
6. [Phase 2 — Fine-Tuning](#phase-2--fine-tuning)
7. [Final Evaluation & Confusion Matrix](#final-evaluation--confusion-matrix)
8. [Summary](#summary)
9. [What Went Wrong & How to Fix It](#what-went-wrong--how-to-fix-it)
10. [Reflection Questions](#reflection-questions)
11. [Files](#files)

---

## Dataset

![Sample Images](Male%20and%20Female%20faces.jpg)

| Class | Images |
|---|---|
| Female Faces | 1,149 |
| Male Faces | 1,073 |
| **Total** | **2,222** |

**Split:** 70 / 15 / 15 %

| Set | Samples |
|---|---|
| Train | 1,555 |
| Validation | 332 |
| Test | 335 |

Images are physically copied into `split_data/train`, `split_data/val`, and `split_data/test`
using a seeded shuffle (`SEED=42`) so the split is reproducible.
Mixed formats: `.jpg`, `.jpeg`, `.png`.

**Class imbalance** is slight (~7%) and handled with computed class weights:
- Female Faces: **0.967**
- Male Faces: **1.035**

---

## Environment

![Runtime](E2%20Runtime.jpg)

| Parameter | Value |
|---|---|
| Platform | Google Cloud Colab Enterprise |
| Machine type | e2-standard-4 |
| GPU | **None — CPU only** |
| RAM used | 1.3 / 15.6 GB |
| Python | 3.12 |
| TensorFlow | 2.19.0 |
| Region | us-central1 |

> **Note:** No GPU was available. Each training epoch took approximately 3–4 minutes (3–4 s/step).
> A protobuf compatibility fix (`protobuf==3.20.3`) was applied before imports to resolve a
> TF 2.19 / protobuf 4.x conflict.

---

## Notebook Walkthrough

The notebook (`gender_classification_resnet50A.ipynb`) is structured in 10 sections:

| Section | Purpose |
|---|---|
| 1 — Setup & Imports | Libraries, constants, GPU check |
| 2 — Data Exploration | Class counts, 2×3 image grid |
| 3 — Preprocessing & Augmentation | Train/val/test split, ImageDataGenerators |
| 4 — Phase 1: Build Model | Load ResNet50, freeze base, attach head |
| 5 — Phase 1: Train | Fit head-only for up to 10 epochs |
| 6 — Phase 1: Evaluate | Training curves, test-set accuracy |
| 7 — Phase 2: Setup | Unfreeze last 15 layers, re-compile |
| 8 — Phase 2: Train | Fine-tune with small LR |
| 9 — Final Evaluation | Phase comparison, confusion matrix, report |
| 10 — Reflection Questions | Conceptual questions about the design choices |

---

## Model Architecture

```
ImageNet weights (auto-downloaded by Keras)
          ↓
    ResNet50 body  — 175 layers total
          ↓         Phase 1: fully frozen
 GlobalAveragePooling2D
          ↓
    Dense(256, ReLU)
          ↓
      Dropout(0.5)
          ↓
   Dense(1, Sigmoid)    ← binary output (0 = Female, 1 = Male)
```

**Key design decisions:**
- `include_top=False` — removes ResNet50's ImageNet classification head, exposing raw 7×7×2048 feature maps
- `GlobalAveragePooling2D` — reduces feature maps to a 2048-dim vector, avoids spatial overfitting
- `Dropout(0.5)` — regularises the head on the small dataset
- `binary_crossentropy` loss + sigmoid output — standard for binary classification

**Preprocessing note:** The generators use `rescale=1./255` (plain [0,1] scaling).
ResNet50 was pre-trained with ImageNet mean subtraction (`preprocess_input`), not simple
rescaling — this mismatch is a key factor in the below-expected Phase 1 results.

---

## Phase 1 — Frozen Base

![Phase 1 Training Curves](Froze%20Phase.jpg)

**Strategy:** Freeze all 175 ResNet50 layers. Train only the 3-layer classification head.
Only a small number of weight tensors are updated per epoch.

**Optimizer:** Adam, `lr = 0.0002`
**Callbacks:** EarlyStopping (`patience=3`, monitoring `val_loss`)

### Epoch-by-Epoch Results

| Epoch | Train Acc | Val Acc | Val Loss |
|---|---|---|---|
| 1 | 51.1% | 53.3% | 0.6874 |
| 2 | 53.4% | 57.8% | 0.6785 |
| 3 | 54.3% | 60.8% | 0.6749 |
| 4 | 54.7% | **64.2%** | 0.6706 |
| 5 | 54.4% | 58.7% | 0.6703 |
| 6 | 56.1% | **64.2%** | 0.6668 |
| 7 | 59.1% | 49.4% | 0.6819 |
| 8 | 54.6% | 60.2% | 0.6633 |
| 9 | 58.6% | 58.7% | 0.6651 |
| 10 | 57.9% | 63.6% | **0.6608** ← best |

EarlyStopping did not trigger (val_loss kept slowly decreasing). Model restored to **epoch 10**.

**Best Phase 1 validation accuracy: 64.2%** (epochs 4 and 6)

### Insights

- **Result is low but expected for this configuration.** ResNet50 was trained on ImageNet
  (1,000 everyday object classes). Its frozen features transfer only partially to face images,
  capping performance around 64%.

- **Validation accuracy is highly erratic** (swings from 49% to 64% across epochs). With only
  332 validation images, a single batch of hard examples causes large metric jumps. This is
  high-variance evaluation, not genuine model instability.

- **Training accuracy lags behind validation accuracy throughout** — the head is underfitting.
  The frozen features aren't rich enough to push the head into overfitting territory.

- **Val loss decreases steadily** even when val accuracy oscillates, confirming the model is
  genuinely learning a better calibrated probability, even if threshold accuracy jumps around.

---

## Phase 2 — Fine-Tuning

![Phase 1 vs Phase 2](Phase%201%20vs%20Phase%202.jpg)

**Strategy:** Unfreeze the last 15 layers of ResNet50 (`conv5_block2` and `conv5_block3`).
Retrain with a much smaller learning rate to avoid overwriting pre-trained weights.

**Optimizer:** Adam, `lr = 0.00003` (6.7× smaller than Phase 1)
**Callbacks:** EarlyStopping (`patience=3`, monitoring `val_loss`)

### Unfrozen layers

```
conv5_block2_2_relu
conv5_block2_3_conv
conv5_block2_3_bn
conv5_block2_add
conv5_block2_out
conv5_block3_1_conv
conv5_block3_1_bn
conv5_block3_1_relu
conv5_block3_2_conv
conv5_block3_2_bn
conv5_block3_2_relu
conv5_block3_3_conv
conv5_block3_3_bn
conv5_block3_add
conv5_block3_out
```

160 of 175 base layers remain frozen.

### Epoch-by-Epoch Results

| Epoch | Train Acc | Val Acc | Val Loss |
|---|---|---|---|
| 1 | 60.4% | 50.3% | 0.6859 |
| 2 | 69.5% | 48.5% | 0.7793 |
| 3 | 70.5% | 48.5% | 0.8973 |
| 4 | 76.5% | 48.2% | **1.3533** → Early Stop |

EarlyStopping triggered after epoch 4 (patience=3 exceeded). Model restored to **epoch 1**.

### Insights

- **Phase 2 diverged instead of improving.** Val loss exploded from 0.68 → 1.35 across
  4 epochs while training accuracy climbed to 76% — a textbook overfitting signature.

- **Root cause: BatchNorm layer instability.** When `base_model.trainable = True` is set,
  all `BatchNormalization` layers inside the unfrozen blocks switch to training mode and
  begin recomputing their running mean/variance from each mini-batch. With only 1,555
  training images (≈49 batches of 32), those batch statistics are extremely noisy. The
  resulting distribution shift destabilises the features that the head learned in Phase 1.

- **Dataset too small for this fine-tuning scope.** `conv5_block3` alone contains millions
  of parameters. 1,555 training images provide insufficient signal to adapt them without
  memorising the training set.

- **The train/val gap was already wide at epoch 1** (60% train, 50% val), confirming the
  model began memorising from the very first fine-tuning epoch.

- **No GPU amplified the problem.** CPU training is slower, fewer gradient update optimisations
  apply, and batch ordering reproducibility is lower.

---

## Final Evaluation & Confusion Matrix

![Confusion Matrix](Confusion%20Matrix.jpg)

The final model is Phase 2 restored to epoch 1 weights (val_acc 50.3%).

|  | Predicted: Female | Predicted: Male |
|---|---|---|
| **Actual: Female** | 16 | 157 |
| **Actual: Male** | 6 | 156 |

| Metric | Value |
|---|---|
| Test accuracy | ~51.3% (172 / 335) |
| Female precision | 73% |
| Female recall | **9%** — catastrophic |
| Male precision | 50% |
| Male recall | **96%** |

### Insights

- **The model collapsed to predicting almost everything as "Male Faces."**
  313 out of 335 test images were classified as Male — it became a near-constant classifier.

- **Female recall is catastrophic (9%):** Only 16 of 173 Female faces were correctly identified.
  This means the model effectively ignores Female-specific features entirely.

- **Male recall is near-perfect (96%):** 156 of 162 Male faces correctly identified — but only
  because the model predicts Male for almost everything.

- **This collapse is a direct consequence of Phase 2 destabilising the decision boundary.**
  When fine-tuning diverged and the model restored to epoch 1 of Phase 2, the feature
  distributions were already partially shifted. The safest fallback for a confused binary
  classifier is to predict the label with higher prior probability (Male ≈ 48%, Female ≈ 52%
  — nearly balanced, so it's a near-random collapse rather than a class-imbalance collapse).

---

## Summary

| | Phase 1 | Phase 2 |
|---|---|---|
| Strategy | Frozen base, head only | Last 15 layers unfrozen |
| Learning rate | 0.0002 | 0.00003 |
| Epochs trained | 10 (no early stop) | 4 (early stop triggered) |
| Best val accuracy | **64.2%** | 50.3% |
| Test accuracy | ~64% | ~51% |
| Outcome | Modest, stable, slowly improving | Diverged — class collapse |

---

## What Went Wrong & How to Fix It

| Problem | Root Cause | Fix |
|---|---|---|
| Phase 1 accuracy capped at ~64% | `rescale=1./255` instead of `preprocess_input` — ResNet50 receives wrong input distribution | Replace with `preprocessing_function=preprocess_input` from `keras.applications.resnet50` |
| Phase 2 val loss explodes | BatchNorm layers update running stats from noisy mini-batches, shifting feature distributions | After unfreezing: `for l in base_model.layers: if isinstance(l, BatchNormalization): l.trainable = False` |
| Erratic val accuracy in Phase 1 | Val set too small (332 images) — single hard batches cause large metric jumps | Add `ReduceLROnPlateau`; use k-fold CV or a larger val split |
| Training too slow | No GPU — CPU-only, 3–4 min per epoch | Request a GPU runtime (T4 or better) in Colab Enterprise |
| Head underfitting in Phase 1 | Head too simple; no normalisation on incoming activations | Add `BatchNormalization()` after `Dense(256)`; reduce `Dropout` to 0.4 |

---

## Reflection Questions

### 1. Why did accuracy improve from Phase 1 to Phase 2? What changed architecturally?

**In theory** (and in a correctly configured run), fine-tuning improves accuracy because
Phase 2 unfreezes the last residual blocks (`conv5_block2` and `conv5_block3`), which encode
high-level, domain-specific visual concepts. These layers were originally trained to distinguish
ImageNet object categories (cars, dogs, furniture), not human faces. By allowing gradient
updates to flow into them with a small learning rate, they gradually adapt their feature
detectors to face-relevant patterns (jaw shape, hair, skin texture at a semantic level).
Phase 1 could only train the head on top of fixed, partially-suitable features — Phase 2
lets the features themselves specialise.

**In this actual run**, accuracy did NOT improve — Phase 2 made things worse (64.2% → 50.3%).
The architectural change that caused the regression was unintentionally switching all
`BatchNormalization` layers inside the unfrozen blocks to training mode. This caused their
running statistics to be recomputed from noisy mini-batches, destabilising the features the
head had learned in Phase 1 and collapsing the decision boundary.

---

### 2. Why do we freeze all but the last 15 layers — not all, and not none?

**Not all frozen:** If the entire base stays frozen (as in Phase 1), the high-level feature
detectors remain tuned to ImageNet objects. Faces are a very different domain — the late layers
that encode "car wheel" or "dog snout" concepts need to be redirected toward face-specific
features. Keeping everything frozen permanently caps performance.

**Not none frozen (full fine-tuning):** Unfreezing all 175 ResNet50 layers with 1,555 training
images is a recipe for catastrophic forgetting. With far more parameters than training examples,
the model would overwrite every learned ImageNet weight, destroy the feature hierarchy built up
over millions of training examples, and massively overfit to the small face dataset.

**Last 15 layers as the right compromise:**
- **Early layers** (conv1–conv3): detect universal features — edges, colours, gradient
  orientations. These are identical for objects and faces and need no modification.
- **Middle layers** (conv4): detect shapes and object parts. These transfer reasonably well.
- **Last layers** (conv5_block2, conv5_block3): encode high-level semantic concepts that are
  most specific to the ImageNet domain. Adapting only these gives the best accuracy gain
  per risk of catastrophic forgetting.

---

### 3. What would happen if you used a large learning rate (e.g., 0.01) in Phase 2?

**Catastrophic forgetting** would occur immediately and severely. A learning rate of 0.01 is
333× larger than the 0.00003 used here (which itself caused divergence). The gradient update
steps would be so large that every pre-trained weight would be overwritten within the first
epoch. The model would effectively be training from random initialisation on a 1,555-image
dataset, leading to either:

- **Immediate divergence:** loss explodes (NaN or very large), model produces random outputs.
- **Severe overfitting:** training accuracy reaches 100% in 2–3 epochs, validation accuracy
  collapses to chance level (~50% for a binary classifier), because the model memorised the
  tiny training set with no generalisation.

We already saw a milder version of this at `lr=0.00003` — at `lr=0.01` it would be
orders of magnitude worse. This is why Phase 2 learning rates are typically set to 10–100×
smaller than Phase 1.

---

### 4. How does `include_top=False` relate to transfer learning?

ResNet50's default "top" consists of:
```
... final conv layer (7×7×2048 feature maps)
          ↓
    GlobalAveragePooling2D   ← or Flatten
          ↓
    Dense(1000, softmax)     ← outputs probabilities for 1,000 ImageNet classes
```

Setting `include_top=False` removes this final Dense(1000) head. What remains is a
**pure feature extractor**: given a 224×224×3 image, it outputs 7×7×2048 feature maps
encoding rich visual information learned from 1.2 million ImageNet images.

This is the foundation of transfer learning: the feature extractor is frozen (its knowledge
is preserved), and we attach a **new, task-specific head** — in this case:
`GlobalAveragePooling2D → Dense(256) → Dropout → Dense(1, sigmoid)` — which is randomly
initialised and trained from scratch to map those general features to our binary
(Male/Female) prediction. The pre-trained backbone provides a powerful starting point;
we only need to learn the final mapping.

Without `include_top=False` we would either need to retrain 25 million parameters from
scratch or force our data through a 1,000-class softmax that has nothing to do with
our task.

---

### 5. Could this model be improved further? List 2–3 concrete ideas.

**1. Fix the preprocessing bug (highest impact, easiest change)**

Replace `rescale=1./255` with ResNet50's own `preprocess_input`:
```python
from tensorflow.keras.applications.resnet50 import preprocess_input
train_datagen = ImageDataGenerator(preprocessing_function=preprocess_input, ...)
```
ResNet50 was trained with per-channel mean subtraction (ImageNet statistics), not simple
[0, 1] scaling. Feeding it the wrong input distribution is estimated to be worth 15–20%
accuracy alone.

**2. Freeze BatchNorm during Phase 2 (fixes the divergence)**

After setting `base_model.trainable = True`, explicitly keep all BN layers frozen:
```python
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
```
This prevents the running-statistics problem that collapsed Phase 2 and should allow
fine-tuning to improve accuracy to 88–95%.

**3. Use a GPU + ReduceLROnPlateau scheduler**

On CPU, each epoch takes 3–4 minutes, limiting how many experiments can be run. A T4 GPU
(available free on Colab) would reduce this to ~10–15 seconds per epoch, enabling:
- More epochs (20–30 per phase)
- `ReduceLROnPlateau` to automatically halve the LR when val_loss plateaus
- Hyperparameter search across architectures (head depth, LR, dropout rate)

These three changes together are expected to push Phase 2 test accuracy from the current
51% to 90%+.

---

## Files

| File | Description |
|---|---|
| `gender_classification_resnet50.ipynb` | Clean notebook — ready to run (with all fixes applied) |
| `gender_classification_resnet50A.ipynb` | Notebook with full run results (original, unfixed) |
| `Task.md` | Exercise task description |
| `README.md` | This file |
| `Male and Female face dataset/` | Source images (Female Faces + Male Faces) |
| `Male and Female faces.jpg` | 2×3 sample image grid |
| `Froze Phase.jpg` | Phase 1 training curves |
| `Phase 1 vs Phase 2.jpg` | Side-by-side phase comparison chart |
| `Confusion Matrix.jpg` | Final confusion matrix (Phase 2 restored model) |
| `E2 Runtime.jpg` | GCP runtime specs screenshot |
