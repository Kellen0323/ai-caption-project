# Inference Module for Keyword Tagging used at Web Service
# infer_keywords.py
import os
import json
from typing import List

import torch
from PIL import Image
from transformers import CLIPProcessor

from config import CHECKPOINT_PATH, DEVICE
from models.clip_keyword_tagger import ClipKeywordTagger


class KeywordInferenceEngine:
    def __init__(self, checkpoint_path: str = CHECKPOINT_PATH, device: str = DEVICE):
        ckpt = torch.load(checkpoint_path, map_location=device)
        self.num_labels = ckpt["num_labels"]
        self.clip_model_name = ckpt["clip_model_name"]
        self.keywords = ckpt["keywords"]

        self.processor = CLIPProcessor.from_pretrained(self.clip_model_name)
        self.model = ClipKeywordTagger(
            model_name=self.clip_model_name,
            num_labels=self.num_labels,
            freeze_backbone=True,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(device)
        self.model.eval()
        self.device = device

    def predict_topk(self, image_path: str, k: int = 16, threshold: float = 0.1):
        image = Image.open(image_path).convert("RGB")
        processed = self.processor(images=image, return_tensors="pt")
        pixel_values = processed["pixel_values"].to(self.device)

        with torch.no_grad():
            logits = self.model(pixel_values)
            probs = torch.sigmoid(logits).squeeze(0)  # [num_labels]

        # 상위 k개 추출
        topk = torch.topk(probs, k=min(k, self.num_labels))
        indices = topk.indices.cpu().tolist()
        scores = topk.values.cpu().tolist()

        results = []
        for idx, score in zip(indices, scores):
            if score < threshold:
                continue
            kw = self.keywords[idx]
            results.append(
                {
                    "id": kw["id"],
                    "label": kw["label"],
                    "score": float(score),
                }
            )
        return results


if __name__ == "__main__":
    engine = KeywordInferenceEngine()
    test_image = os.path.join("data", "images", "example.jpg")
    preds = engine.predict_topk(test_image, k=16)
    print(json.dumps(preds, ensure_ascii=False, indent=2))
