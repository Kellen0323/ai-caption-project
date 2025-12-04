# Dataset class for image tagging task
# datasets/image_tag_dataset.py
import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd

# data폴더 안의 images와 전체 폴더의 keywords.json의 경로를 불러온다.
from config import IMAGE_DIR, KEYWORD_PATH

class ImageTagDataset(Dataset):
    """
    annotations.csv 포맷 예:
    image_filename,labels
    img001.jpg,0 2 5
    img002.jpg,1 3
    ...
    labels 컬럼은 공백으로 구분된 keyword id 리스트
    """

    def __init__(self, csv_path, processor, num_labels, transform=None):
        self.df = pd.read_csv(csv_path)   # load annotations.csv
        self.processor = processor  # CLIPProcessor from transformers, 이미지 전처리 담당.
        self.num_labels = num_labels   # keyword numbers
        self.transform = transform

        with open(KEYWORD_PATH, "r", encoding="utf-8") as f:   # load keywords.json
            self.keywords = json.load(f)

    def __len__(self):   # When len(dataset) is called.
        return len(self.df)   # number of rows in annotation.csv

    def _load_image(self, image_path):
        img = Image.open(image_path).convert("RGB")   # load image and convert to RGB
        return img   # return PIL.Image object

    def _encode_labels(self, label_str):
        # "0 2 5" -> multi-hot vector
        label_ids = [int(x) for x in str(label_str).split()]
        target = torch.zeros(self.num_labels, dtype=torch.float32)
        for lid in label_ids:   # multi-hot encoding
            if 0 <= lid < self.num_labels:
                target[lid] = 1.0
        return target   # return multi-hot encoded tensor

    def __getitem__(self, idx):
        row = self.df.iloc[idx]   # annotaion.csv의 idx번째 행을 Series형태로 가져옴.
        img_path = os.path.join(IMAGE_DIR, row["Image_src"] + ".png")   # full image path in Image Directory.
        image = self._load_image(img_path)

        if self.transform is not None:
            image = self.transform(image)

        # CLIPProcessor를 사용해 pixel_values 생성
        processed = self.processor(   # Dictionary 형태로 반환. [1, 3, H, W]
            images=image,
            return_tensors="pt"   # PyTorch tensor로 반환
        )
        pixel_values = processed["pixel_values"].squeeze(0)  # [3, H, W]

        labels = self._encode_labels(row["Keyword_ids"])   # multi-hot encoded tensor

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "image_path": img_path
        }
