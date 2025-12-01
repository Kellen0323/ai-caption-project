# Define Model for CLIP-based Keyword Tagging
# models/clip_keyword_tagger.py
import torch
import torch.nn as nn
from transformers import CLIPModel

class ClipKeywordTagger(nn.Module):
    """
    CLIP의 vision encoder를 백본으로 쓰고,
    그 위에 멀티라벨 분류 head(Linear)를 올린 구조.
    """

    def __init__(self, model_name: str, num_labels: int, freeze_backbone: bool = True):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(model_name)   # 훈련된 모델을 가져옴

        if freeze_backbone:   # 백본은 freeze시킴.
            for param in self.clip.vision_model.parameters():
                param.requires_grad = False

        embed_dim = self.clip.vision_model.config.hidden_size
        self.classifier = nn.Linear(embed_dim, num_labels)

    def forward(self, pixel_values):
        # CLIPModel의 vision_model만 사용
        vision_outputs = self.clip.vision_model(pixel_values=pixel_values)
        # pooler_output: [batch_size, embed_dim]
        pooled_output = vision_outputs.pooler_output
        logits = self.classifier(pooled_output)  # [B, num_labels]
        return logits
