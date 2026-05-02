import numpy as np


def bbox_to_corners(bbox):
    cx, cy, w, h = bbox
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return np.array([x1, y1, x2, y2])


def corners_to_bbox(corners):
    x1, y1, x2, y2 = corners
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    return np.array([cx, cy, w, h])


def compute_iou(bbox1, bbox2):
    corners1 = bbox_to_corners(bbox1)
    corners2 = bbox_to_corners(bbox2)

    inter_x1 = max(corners1[0], corners2[0])
    inter_y1 = max(corners1[1], corners2[1])
    inter_x2 = min(corners1[2], corners2[2])
    inter_y2 = min(corners1[3], corners2[3])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = (corners1[2] - corners1[0]) * (corners1[3] - corners1[1])
    area2 = (corners2[2] - corners2[0]) * (corners2[3] - corners2[1])
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def clamp_bbox(bbox, min_size=0.05):
    cx, cy, w, h = bbox

    w = np.clip(w, min_size, 1.0)
    h = np.clip(h, min_size, 1.0)

    cx = np.clip(cx, w / 2.0, 1.0 - w / 2.0)
    cy = np.clip(cy, h / 2.0, 1.0 - h / 2.0)

    return np.array([cx, cy, w, h], dtype=np.float32)
