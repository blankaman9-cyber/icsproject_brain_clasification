import torch
from pathlib import Path

BASE_DIR       = Path(__file__).parent
TRAIN_DIR      = BASE_DIR / "data" / "Training"
TEST_DIR       = BASE_DIR / "data" / "Testing"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
OUTPUT_DIR     = BASE_DIR / "outputs"

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = 4
IMAGE_SIZE  = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

BATCH_SIZE   = 32
NUM_WORKERS  = 2
VAL_SPLIT    = 0.2
RANDOM_SEED  = 42

PHASE1_LR     = 1e-3
PHASE1_EPOCHS = 5
PHASE2_LR     = 1e-4
PHASE2_EPOCHS = 15
UNFREEZE_BLOCKS = 3

FOCAL_GAMMA    = 2.0
WEIGHT_DECAY   = 1e-4
GRAD_CLIP_NORM = 1.0
DROPOUT_RATE   = 0.3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
