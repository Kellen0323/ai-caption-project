# Inference Module for Keyword Tagging used at Web Service
# infer_keywords.py
import os
import json
import sys
from typing import List

import torch
from PIL import Image
from transformers import CLIPProcessor

from config import CHECKPOINT_PATH, DEVICE
from models.clip_keyword_tagger import ClipKeywordTagger


class KeywordInferenceEngine:
    def __init__(self, checkpoint_path: str = CHECKPOINT_PATH, device: str = DEVICE):
        ckpt = torch.load(checkpoint_path, map_location=device)   # 체크포인트 로드
        self.num_labels = ckpt["num_labels"]   # 레이블(키워드) 수
        self.clip_model_name = ckpt["clip_model_name"]   # CLIP 모델 이름
        self.keywords = ckpt["keywords"]   # 키워드 목록

        self.processor = CLIPProcessor.from_pretrained(self.clip_model_name)
        self.model = ClipKeywordTagger(
            model_name=self.clip_model_name,
            num_labels=self.num_labels,
            freeze_backbone=True,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])   # 학습된 가중치 로드
        self.model.to(device)
        self.model.eval()
        self.device = device

    def predict_topk(self, image_path: str, k: int = 16, threshold: float = 0.1):   # threshold는 확률이 너무 낮으면 걸러낸다.
        image = Image.open(image_path).convert("RGB")   # 이미지를 RGB로 변환
        processed = self.processor(images=image, return_tensors="pt")   # CLIPProcessor를 통해 PyTorch 텐서로 변환
        pixel_values = processed["pixel_values"].to(self.device)   # processed dict의 pixel_values가 이미지 텐서

        with torch.no_grad():
            logits = self.model(pixel_values)   # [1, num_labels]
            probs = torch.sigmoid(logits).squeeze(0)  # [num_labels]

        # 상위 k개 추출
        topk = torch.topk(probs, k=min(k, self.num_labels))
        indices = topk.indices.cpu().tolist()
        scores = topk.values.cpu().tolist()

        results = []
        for idx, score in zip(indices, scores):   # zip()으로 index와 score를 쌍으로 묶어준 후 반환.
            if score < threshold:
                continue
            kw = self.keywords[idx]
            results.append(
                {
                    "label": kw["label"],
                    "score": score,
                }
            )

        return results


if __name__ == "__main__":
    engine = KeywordInferenceEngine()
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = os.path.join("data", "images", "example.png")
    preds = engine.predict_topk(image_path, k=16)
    print(json.dumps(preds, ensure_ascii=False, indent=2))   # json.dumps()로 한글 변환, 이후 이를 프론트로 전달.
