# Train script for keyword tagging using CLIP model
# train_keyword_tagger.py
import os
import json
import math
from typing import Dict

import torch
from torch.utils.data import DataLoader, random_split
from torch import nn, optim
from transformers import CLIPProcessor
from tqdm import tqdm

# Import config.py file to get hyperparameters and paths.
from config import (
    CLIP_MODEL_NAME,
    ANNOTATION_PATH,
    KEYWORD_PATH,
    NUM_EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    NUM_WORKERS,
    CHECKPOINT_PATH,
    DEVICE,
)
from datasets.image_tag_dataset import ImageTagDataset
from models.clip_keyword_tagger import ClipKeywordTagger


def load_keywords() -> Dict:
    with open(KEYWORD_PATH, "r", encoding="utf-8") as f:
        keywords = json.load(f)   # JSON 파일에서 키워드 로드.
    return keywords


def calculate_metrics(preds, targets, k=16):
    """
    간단한 Precision@k, Recall@k 계산.
    preds: [N, L] tensor, sigmoid 통과 후 확률
    targets: [N, L] tensor, multi-hot
    """
    # 각 샘플마다 확률이 가장 높은 k개 인덱스 선택
    topk = torch.topk(preds, k=k, dim=1).indices  # [N, k]

    batch_precisions = []
    batch_recalls = []

    for i in range(preds.size(0)):
        # 정답들 중 0.5 초과인 인덱스를 1차원 리스트로 변환
        true_indices = (targets[i] > 0.5).nonzero(as_tuple=False).view(-1).tolist()
        # 예측된 상위 k개 인덱스를 리스트로 변환
        pred_indices = topk[i].tolist()

        # 예외 처리: 예측된 키워드가 없으면 스킵
        if len(pred_indices) == 0:
            continue

        # 리스트를 set(집합)으로 변환.
        true_set = set(true_indices)
        pred_set = set(pred_indices)

        # 교집합 크기 계산 (intersection)
        inter = len(true_set & pred_set)

        # Precision 계산
        if len(pred_set) > 0:
            precision = inter / len(pred_set)   # 예측된 것 중 맞은 비율
        else:
            precision = 0.0
        
        # Recall 계산
        if len(true_set) > 0:
            recall = inter / len(true_set)   # 정답 중 맞은 비율
        else:
            recall = 0.0

        # Precision과 Recall 값을 배치 리스트에 append
        batch_precisions.append(precision)
        batch_recalls.append(recall)

    if len(batch_precisions) == 0:
        return 0.0, 0.0

    return float(sum(batch_precisions) / len(batch_precisions)), float(
        sum(batch_recalls) / len(batch_recalls)
    )


def main():
    torch.manual_seed(42)

    keywords = load_keywords()   # load keywords.json file.
    num_labels = len(keywords)   # number of keywords

    # import "openai/clip-vit-base-patch32" model from config.py
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)


    dataset = ImageTagDataset(
        csv_path=ANNOTATION_PATH,
        processor=processor,
        num_labels=num_labels,
    )

    # train/val split (8:2)
    total_len = len(dataset)   # return len(self.df)   # number of rows in annotation.csv
    val_len = int(math.ceil(total_len * 0.2))
    train_len = total_len - val_len
    train_dataset, val_dataset = random_split(dataset, [train_len, val_len])

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    model = ClipKeywordTagger(
        model_name=CLIP_MODEL_NAME,   # import "openai/clip-vit-base-patch32" model from config.py
        num_labels=num_labels,
        freeze_backbone=True,
    )
    model.to(DEVICE)   # use GPU

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(
        # Only optimize the classifier parameters in class ClipKeywordTagger
        model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        # --------- Train ---------
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch} [Train]"):
            pixel_values = batch["pixel_values"].to(DEVICE)   # CLIPProcessor가 만든 dictionary key.
            labels = batch["labels"].to(DEVICE)   # multi-hot encoded labels

            optimizer.zero_grad()
            logits = model(pixel_values)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * pixel_values.size(0)

        avg_train_loss = total_loss / train_len

        # --------- Validation ---------
        model.eval()
        total_val_loss = 0.0
        total_prec, total_rec, count = 0.0, 0.0, 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch} [Val]"):
                pixel_values = batch["pixel_values"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)

                logits = model(pixel_values)
                loss = criterion(logits, labels)
                total_val_loss += loss.item() * pixel_values.size(0)

                probs = torch.sigmoid(logits)   # 멀티라벨 분류이므로 sigmoid 사용.
                prec, rec = calculate_metrics(probs.cpu(), labels.cpu(), k=5)
                total_prec += prec
                total_rec += rec
                count += 1

        avg_val_loss = total_val_loss / val_len
        avg_prec = total_prec / max(count, 1)
        avg_rec = total_rec / max(count, 1)

        print(
            f"[Epoch {epoch}] "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Prec@5: {avg_prec:.4f} | Rec@5: {avg_rec:.4f}"
        )

        # 체크포인트 저장
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_labels": num_labels,
                    "clip_model_name": CLIP_MODEL_NAME,
                    "keywords": keywords,
                },
                CHECKPOINT_PATH,
            )
            print(f">>> Best model saved to {CHECKPOINT_PATH}")

    print("Training finished.")


if __name__ == "__main__":
    main()
