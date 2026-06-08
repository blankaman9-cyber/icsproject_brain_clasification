# 🧠 Brain Tumor MRI Classification
### Fine-tuned MobileNetV2 with a custom Focal Loss function for 4-class brain tumor detection

**Course Project | B.Tech CSE**

| Team Member | Roll No. | Primary Focus |
|---|---|---|
| Aarav Singh | CS25B1001 | Custom loss function design & project integration |
| Birdash Mushahary | CS25B1011 | Data pipeline, preprocessing & augmentation |
| Aman Raj Kumar | MC25B1005 | Model architecture, training loop & evaluation |

---

## 📋 Table of Contents
1. [Introduction](#introduction)
2. [Dataset](#dataset)
3. [Methodology](#methodology)
4. [Custom Loss Function](#custom-loss-function)
5. [Training Strategy](#training-strategy)
6. [Results](#results)
7. [Deep Learning Concepts](#deep-learning-concepts)
8. [Python & Library Concepts](#python--library-concepts)
9. [Team Contributions](#team-contributions)
10. [How to Run](#how-to-run)
11. [Repository Structure](#repository-structure)
12. [Note on AI Assistance](#note-on-ai-assistance)
13. [References](#references)

---

## Introduction

Brain tumor diagnosis from MRI scans is a high-stakes medical imaging problem. Manual inspection by radiologists is time-consuming and prone to inter-observer variability. This project develops a deep learning pipeline that automatically classifies brain MRI scans into four categories using a fine-tuned MobileNetV2 model and a **custom Focal Loss function** designed to handle class imbalance and hard-example learning.

All concepts were self-studied. AI assistance (Claude by Anthropic) was used to implement and debug the code based on our understanding.

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | [Brain Tumor MRI Dataset — Kaggle (Masoud Nickparvar)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) |
| Classes | 4 — Glioma, Meningioma, Pituitary Tumor, No Tumor |
| Training images | ~5,700 |
| Test images | ~1,300 |
| Split used | 80% Train / 20% Validation (from Training folder) + separate Test folder |
| Input size | 224 × 224 × 3 |

### Class Descriptions

| Class | Description |
|---|---|
| **Glioma** | Malignant tumor originating from glial cells — most aggressive type |
| **Meningioma** | Tumor arising from the meninges (brain lining) — hardest to classify visually |
| **Pituitary Tumor** | Tumor in the pituitary gland — usually benign |
| **No Tumor** | Healthy MRI scan — most visually distinct class |

---

## 🧠 Methodology

### Base Architecture

- **Model:** MobileNetV2 pretrained on ImageNet (1.2M images, 1000 classes)
- **Pretrained layers:** Frozen in Phase 1, last 3 blocks unfrozen in Phase 2
- **Custom head:** `Dropout(0.3)` → `Linear(1280 → 4)`
- **Optimizer:** Adam with weight decay 1e-4
- **Framework:** PyTorch

### Training Setup

| Setting | Value |
|---|---|
| Batch size | 32 |
| Phase 1 LR | 1e-3 (head only) |
| Phase 2 LR | 1e-4 (fine-tuning) |
| Phase 1 epochs | 5 |
| Phase 2 epochs | 15 |
| Gradient clipping | max norm = 1.0 |
| LR scheduler | ReduceLROnPlateau (patience=3, factor=0.5) |
| Dropout | 0.3 |

### Data Augmentation

Applied **only to training data** to increase variety and reduce overfitting:

| Transform | Justification for MRI |
|---|---|
| RandomHorizontalFlip | Brains are roughly bilaterally symmetric |
| RandomRotation (±15°) | Slight variation in patient head positioning is realistic |
| ColorJitter (brightness, contrast) | MRI scanner intensity differs across machines |

Validation and test data use only resize + normalize — no augmentation — so metrics are clean and comparable across runs.

---

## 🔥 Custom Loss Function

### Why not standard Cross-Entropy?

Standard cross-entropy: `CE = −log(p_correct)`

This has two problems for our dataset:
1. **Class imbalance** — "No Tumor" has more samples. The model learns to predict it easily and inflates overall accuracy while performing poorly on rare tumor types.
2. **Easy example dominance** — once the model correctly classifies "No Tumor" with high confidence, gradients from those easy examples keep dominating training, leaving hard cases like Meningioma undertrained.

### Focal Loss

Proposed by Lin et al. (2017), Focal Loss addresses both problems:

```
FL(p_t) = −α_t × (1 − p_t)^γ × log(p_t)
```

| Symbol | Meaning |
|---|---|
| `p_t` | Predicted probability for the correct class |
| `α_t` | Per-class weight — higher for underrepresented classes |
| `(1 − p_t)^γ` | Modulating factor — down-weights easy examples |
| `γ = 2.0` | Focusing parameter (standard value) |

**How the modulating factor works:**

```
Confident correct prediction  →  p_t → 1  →  (1−p_t)^γ → 0  →  loss shrinks  →  model moves on
Wrong / uncertain prediction  →  p_t → 0  →  (1−p_t)^γ → 1  →  full loss     →  model focuses here
```

Setting `γ = 0` reduces Focal Loss to standard weighted cross-entropy. `γ = 2` is the standard choice that strongly down-weights easy examples.

### Class Weights (α)

Computed from inverse class frequency so minority classes receive proportionally higher loss:

```
α_c = total_samples / (num_classes × count_c)
```

Higher `α_c` → model penalised more for misclassifying that class → more gradient → better learning on rare classes.

**Implemented as:** a custom `nn.Module` in PyTorch (`utils/loss.py`)

---

## 🏋️ Training Strategy

Training is done in two phases to protect pretrained weights while still adapting to MRI data.

### Phase 1 — Head Only (5 epochs)

All MobileNetV2 layers are **frozen** (`requires_grad=False`). Only the new Dropout + Linear head trains.

**Why:** The head starts with random weights. Its large random gradients would destroy pretrained features if allowed to backpropagate through the whole network. Freezing the base lets the head first learn to map ImageNet features to tumor classes safely.

### Phase 2 — Fine-tuning (15 epochs)

Last 3 InvertedResidual blocks are **unfrozen**. The head and these blocks train together with a 10× smaller learning rate.

**Why smaller LR:** Pretrained weights are already good. A large learning rate would overwrite them — known as "catastrophic forgetting." A small LR gently adapts them to MRI-specific patterns without erasing what ImageNet training built.

**Discriminative learning rates used:**
- Unfrozen backbone blocks: `lr = 1e-4`
- Classification head: `lr = 5e-4`

---

## 📈 Results

| Metric | Expected Range |
|---|---|
| Test Accuracy | 88 – 94% |
| Macro F1 Score | 0.87 – 0.93 |
| Hardest class | Meningioma (lowest recall — visually similar to Glioma) |
| Training time (GPU) | ~25 – 35 minutes |
| Training time (CPU) | ~4 – 5 hours |

### Why Macro F1 and not Accuracy?

If a model always predicts "No Tumor" it gets ~40% accuracy — which sounds decent but catches zero actual tumors. **Macro F1** averages the F1 score across all 4 classes equally, so poor Meningioma performance tanks the overall score even if other classes are perfect. It is the correct headline metric for imbalanced medical classification.

In medical imaging, **recall matters more than precision** — a missed tumor (false negative) is clinically far more dangerous than a false alarm (false positive, which further tests can rule out).

### Output Files

After `python train.py` completes:

| File | Contents |
|---|---|
| `outputs/training_curves.png` | Train vs val loss and accuracy across all 20 epochs |
| `outputs/confusion_matrix.png` | Count and normalised heatmaps for all 4 classes |
| Terminal | Per-class precision, recall, F1 + macro F1 |
| `checkpoints/phase2_best.pth` | Best model weights (lowest val loss) |

---

## 📚 Deep Learning Concepts

### 1. Convolutional Neural Network (CNN)

A CNN uses small learnable filters (e.g. 3×3) that slide across an image computing dot products at each position — producing a **feature map**. Each filter learns to detect one pattern. Early filters detect edges and corners; middle filters detect textures; deep filters detect high-level structures like tumor boundaries. CNNs dramatically reduce the number of parameters compared to fully connected networks on images.

### 2. MobileNetV2 Architecture

Designed by Google for efficiency. Two key innovations:

**Depthwise Separable Convolution** — splits a standard convolution into:
1. Depthwise conv: one 3×3 filter per channel (spatial filtering)
2. Pointwise conv: 1×1 conv to combine channels

Result: ~7–8× fewer multiplications than standard conv, similar accuracy.

**Inverted Residual Block** — the repeating building block:
- Expand channels (1×1 conv, ratio 6)
- 3×3 depthwise conv
- Compress channels (1×1 conv)
- Skip connection when input/output dimensions match (aids gradient flow)

**Global Average Pooling** — collapses the 7×7×1280 feature volume to a 1280-dimensional vector by averaging each feature map. Far fewer parameters than flattening; also acts as regularisation.

### 3. Transfer Learning

Using a model pretrained on one large dataset (ImageNet, 1.2M images) and adapting it to a smaller, different task (MRI tumor classification, ~5700 images). The pretrained model already detects edges, textures, and shapes — universal visual features — so we only need to teach it the tumor-specific distinctions on top.

### 4. Focal Loss

Covered in detail in the [Custom Loss Function](#custom-loss-function) section above.

### 5. Data Augmentation

Artificially increasing training dataset variety by applying random realistic transformations. Forces the model to learn features that generalise to unseen orientations and intensities, reducing overfitting.

### 6. Overfitting and Regularisation

**Overfitting:** training loss decreases but validation loss increases — model memorised training data. Detected by plotting train vs val loss curves.

Techniques used to prevent it:

| Technique | Mechanism |
|---|---|
| Dropout (0.3) | Randomly zeros 30% of neurons during training |
| Weight Decay (1e-4) | L2 penalty on large weight values |
| Gradient Clipping (1.0) | Caps gradient norm to prevent exploding updates |
| Data Augmentation | Increases effective training variety |
| Checkpointing | Saves best val_loss model, not last epoch |

### 7. Adam Optimiser

Maintains exponential moving averages of gradients (momentum, β1=0.9) and squared gradients (adaptive scaling, β2=0.999). Parameters with historically large gradients receive smaller updates automatically. Converges faster and is more robust than SGD for transfer learning tasks.

### 8. Learning Rate Scheduling

`ReduceLROnPlateau` — if validation loss does not improve for 3 consecutive epochs, multiply LR by 0.5. Helps escape training plateaus without manual tuning.

### 9. Evaluation Metrics

| Metric | Formula | Measures |
|---|---|---|
| Precision | TP / (TP + FP) | Of all predictions for a class, how many were correct? |
| Recall | TP / (TP + FN) | Of all actual cases, how many were caught? |
| F1 Score | 2×P×R / (P+R) | Harmonic mean of precision and recall |
| Macro F1 | Average F1 across 4 classes equally | Headline metric — treats all classes equally |

**Confusion Matrix** — 4×4 grid: rows = actual class, columns = predicted. Diagonal = correct predictions. Off-diagonal cells reveal what the model confuses. Meningioma is typically the most error-prone class — visually similar to Glioma on MRI.

### 10. Train / Validation / Test Split

- **Training (80%)** — model parameters updated on this
- **Validation (20%)** — no gradient updates; used to monitor overfitting and save best checkpoint
- **Test** — evaluated exactly once at the end; never used during training or hyperparameter decisions

A **stratified split** preserves the class ratio in both train and validation subsets.

---

## 🐍 Python & Library Concepts

Since ML/DL were not part of our coursework, the following concepts were self-studied:

| Concept | Library | File |
|---|---|---|
| Class definition, inheritance (`nn.Module`) | Python / PyTorch | `utils/loss.py`, `models/mobilenet.py` |
| `__init__` and `forward` methods | PyTorch | All model and loss classes |
| `register_buffer` (non-trainable tensors) | PyTorch | `utils/loss.py` |
| Tensor ops: `gather`, `exp`, `log`, `mean` | PyTorch | `utils/loss.py` |
| `@torch.no_grad()` decorator | PyTorch | `utils/trainer.py` |
| `model.train()` vs `model.eval()` | PyTorch | `utils/trainer.py` |
| `DataLoader` and `Subset` | PyTorch | `utils/data_utils.py` |
| `ImageFolder` (auto-label from folder names) | torchvision | `utils/data_utils.py` |
| `transforms.Compose` pipeline | torchvision | `utils/data_utils.py` |
| Stratified `train_test_split` | scikit-learn | `utils/data_utils.py` |
| `classification_report`, `confusion_matrix` | scikit-learn | `train.py` |
| `seaborn.heatmap` for confusion matrix plot | seaborn | `train.py` |
| `matplotlib` for training curves | matplotlib | `train.py` |
| `pathlib.Path` (OS-independent file paths) | Python stdlib | `config.py` |
| `tqdm` progress bars | tqdm | `utils/trainer.py` |
| `filter(lambda p: p.requires_grad, ...)` | Python | `train.py` |
| Parameter groups (discriminative LRs) | PyTorch | `train.py` |
| `torch.save` / `torch.load` checkpointing | PyTorch | `utils/trainer.py` |

---

## 👥 Team Contributions

### Aarav Singh
Studied the complete pipeline end-to-end. **Primary responsibility: custom loss function design and project integration.**
Derived the Focal Loss formula mathematically, understood the role of each term (modulating factor, class weights, gamma), computed inverse-frequency class weights from the dataset distribution, and implemented the loss as a PyTorch `nn.Module` (`utils/loss.py`). Also responsible for wiring all components together in `train.py`, managing the two-phase training orchestration, and final evaluation.

### Birdash Mushahary
Studied the complete pipeline end-to-end. **Primary responsibility: data pipeline and preprocessing.**
Set up and verified the Kaggle dataset folder structure, researched and implemented the augmentation strategy (specifically investigated which transforms are medically valid for MRI data), built the stratified 80/20 train/validation split, and computed class distributions and weights. Also documented the CNN and MobileNetV2 architecture concepts for the team during the study phase.

### Aman Raj Kumar
Studied the complete pipeline end-to-end. **Primary responsibility: model architecture and training loop.**
Implemented the MobileNetV2 head replacement (Dropout + Linear), the two-phase freeze/unfreeze strategy with discriminative learning rates, the full training loop with gradient clipping and `ReduceLROnPlateau` scheduling, and checkpoint saving/loading (`models/mobilenet.py`, `utils/trainer.py`). Also responsible for running training experiments, interpreting the training curves, and analysing the confusion matrix output.

---

## ▶️ How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the dataset from Kaggle
#    https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
#    Extract so the structure looks like:
#    data/Training/glioma/
#    data/Training/meningioma/
#    data/Training/notumor/
#    data/Training/pituitary/
#    data/Testing/glioma/  ... etc.

# 3. Run training
python train.py
```

Training will print live loss and accuracy per epoch. After completion, check the `outputs/` folder for plots.

---

## 📁 Repository Structure

```
brain_tumor_classifier/
├── train.py                  ← main entry point
├── config.py                 ← all hyperparameters in one place
├── requirements.txt
├── models/
│   └── mobilenet.py          ← MobileNetV2 + custom 4-class head
├── utils/
│   ├── data_utils.py         ← dataset loading, augmentation, DataLoaders
│   ├── loss.py               ← custom Focal Loss (nn.Module)
│   └── trainer.py            ← training loop, validation, checkpointing
├── data/
│   ├── Training/             ← place Kaggle dataset here
│   └── Testing/
├── checkpoints/              ← best model weights saved automatically
└── outputs/                  ← training curves + confusion matrix saved here
```

---

## 🤖 Note on AI Assistance

Machine learning is **not part of our B.Tech CSE curriculum**. All concepts in this project — CNNs, MobileNetV2, transfer learning, focal loss, PyTorch, and evaluation metrics — were entirely self-studied by the team. **Claude (by Anthropic) was used as an AI coding assistant to implement and debug the code** based on our conceptual understanding. All design decisions — choice of architecture, the focal loss formulation, the two-phase training strategy, augmentation choices, and metric selection — were made by the team.

---

## 📚 References

1. Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018. https://arxiv.org/abs/1801.04381
2. Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017. https://arxiv.org/abs/1708.02002
3. Nickparvar, M. *Brain Tumor MRI Dataset*, Kaggle, 2021. https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
4. PyTorch Documentation. https://pytorch.org/docs
5. CS231n: Convolutional Neural Networks for Visual Recognition, Stanford University. https://cs231n.stanford.edu
