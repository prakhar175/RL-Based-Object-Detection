import os
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np


VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]


class VOCDataset:

    def __init__(self, root_dir, target_class=None, image_size=128, split="trainval"):
        self.root_dir = Path(root_dir)
        self.image_dir = self.root_dir / "JPEGImages"
        self.annot_dir = self.root_dir / "Annotations"
        self.imageset_dir = self.root_dir / "ImageSets" / "Main"
        self.target_class = target_class
        self.image_size = image_size

        self.samples = []
        self._load_split(split)

        print(f"  VOC Dataset loaded: {len(self.samples)} samples"
              f" (class={target_class or 'all'}, split={split})")

    def _load_split(self, split):
        if self.target_class:
            split_file = self.imageset_dir / f"{self.target_class}_{split}.txt"
            if not split_file.exists():
                raise FileNotFoundError(
                    f"Split file not found: {split_file}\n"
                    f"Available classes: {VOC_CLASSES}"
                )
            with open(split_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        img_id, flag = parts
                        if int(flag) == 1:
                            self._parse_annotation(img_id)
        else:
            split_file = self.imageset_dir / f"{split}.txt"
            if not split_file.exists():
                raise FileNotFoundError(f"Split file not found: {split_file}")
            with open(split_file, "r") as f:
                for line in f:
                    img_id = line.strip()
                    if img_id:
                        self._parse_annotation(img_id)

    def _parse_annotation(self, img_id):
        annot_path = self.annot_dir / f"{img_id}.xml"
        img_path = self.image_dir / f"{img_id}.jpg"

        if not annot_path.exists() or not img_path.exists():
            return

        tree = ET.parse(annot_path)
        root = tree.getroot()

        size_elem = root.find("size")
        img_w = int(size_elem.find("width").text)
        img_h = int(size_elem.find("height").text)

        if img_w == 0 or img_h == 0:
            return

        best_bbox = None
        best_area = 0

        for obj in root.findall("object"):
            obj_name = obj.find("name").text
            difficult = int(obj.find("difficult").text) if obj.find("difficult") is not None else 0

            if difficult:
                continue

            if self.target_class and obj_name != self.target_class:
                continue

            bbox_elem = obj.find("bndbox")
            xmin = float(bbox_elem.find("xmin").text)
            ymin = float(bbox_elem.find("ymin").text)
            xmax = float(bbox_elem.find("xmax").text)
            ymax = float(bbox_elem.find("ymax").text)

            xmin_n = xmin / img_w
            ymin_n = ymin / img_h
            xmax_n = xmax / img_w
            ymax_n = ymax / img_h

            w = xmax_n - xmin_n
            h = ymax_n - ymin_n
            cx = xmin_n + w / 2
            cy = ymin_n + h / 2

            area = w * h
            if area > best_area:
                best_area = area
                best_bbox = np.array([cx, cy, w, h], dtype=np.float32)

        if best_bbox is not None:
            self.samples.append((str(img_path), best_bbox))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, gt_bbox = self.samples[idx]
        image = cv2.imread(img_path)

        if image is None:
            raise RuntimeError(f"Failed to load image: {img_path}")

        image = cv2.resize(image, (self.image_size, self.image_size))

        return image, gt_bbox.copy()

    def get_random_sample(self):
        idx = np.random.randint(0, len(self.samples))
        return self[idx]
