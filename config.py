# Hyperparameter and Path Configuration
# config.py
import os
import torch

# 기본 경로
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
IMAGE_DIR = os.path.join(DATA_DIR, "images")
ANNOTATION_PATH = os.path.join(DATA_DIR, "annotation_reindexed.csv")
KEYWORD_PATH = os.path.join(PROJECT_ROOT, "keywords_reindexed.json")

# 사용할 CLIP 모델 이름.
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# 학습 관련 설정, 후에 조정 예정.
NUM_EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

NUM_WORKERS = 4  # DataLoader용

# 저장 경로
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "keyword_tagger_ver2.pt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
