import numpy as np
import cv2
from rl_object_search.utils import compute_iou, clamp_bbox


MOVE_LEFT = 0
MOVE_RIGHT = 1
MOVE_UP = 2
MOVE_DOWN = 3
ZOOM_IN = 4
ZOOM_OUT = 5
TRIGGER = 6

NUM_ACTIONS = 7
ACTION_NAMES = [
    "Move Left", "Move Right", "Move Up", "Move Down",
    "Zoom In", "Zoom Out", "Trigger"
]

MOVE_STEP = 0.03
ZOOM_STEP = 0.03


class ObjectSearchEnv:

    def __init__(self, image_size=128, max_steps=50, iou_threshold=0.45, dataset=None):
        self.image_size = image_size
        self.max_steps = max_steps
        self.iou_threshold = iou_threshold
        self.dataset = dataset

        self.state_dim = 8

        self.current_bbox = None
        self.gt_bbox = None
        self.initial_bbox = None
        self.current_image = None
        self.step_count = 0
        self.done = False

    def _generate_synthetic_image(self):
        img = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)

        bg_color = tuple(np.random.randint(30, 120, size=3).tolist())
        img[:] = bg_color

        noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        obj_w = np.random.uniform(0.15, 0.5)
        obj_h = np.random.uniform(0.15, 0.5)
        obj_cx = np.random.uniform(obj_w / 2 + 0.05, 1.0 - obj_w / 2 - 0.05)
        obj_cy = np.random.uniform(obj_h / 2 + 0.05, 1.0 - obj_h / 2 - 0.05)

        gt_bbox = np.array([obj_cx, obj_cy, obj_w, obj_h], dtype=np.float32)

        px1 = int((obj_cx - obj_w / 2) * self.image_size)
        py1 = int((obj_cy - obj_h / 2) * self.image_size)
        px2 = int((obj_cx + obj_w / 2) * self.image_size)
        py2 = int((obj_cy + obj_h / 2) * self.image_size)

        obj_color = tuple(np.random.randint(150, 255, size=3).tolist())

        shape_type = np.random.choice(["rectangle", "circle"])

        if shape_type == "rectangle":
            cv2.rectangle(img, (px1, py1), (px2, py2), obj_color, -1)
        else:
            center = ((px1 + px2) // 2, (py1 + py2) // 2)
            axes = ((px2 - px1) // 2, (py2 - py1) // 2)
            cv2.ellipse(img, center, axes, 0, 0, 360, obj_color, -1)

        return img, gt_bbox

    def _get_state(self):
        return np.concatenate([self.current_bbox, self.gt_bbox]).astype(np.float32)

    def reset(self):
        if self.dataset is not None:
            image, gt_bbox = self.dataset.get_random_sample()
            self.current_image = cv2.resize(
                image, (self.image_size, self.image_size)
            )
            self.gt_bbox = gt_bbox
        else:
            self.current_image, self.gt_bbox = self._generate_synthetic_image()

        init_w = np.random.uniform(0.1, 0.6)
        init_h = np.random.uniform(0.1, 0.6)
        init_cx = np.random.uniform(init_w / 2, 1.0 - init_w / 2)
        init_cy = np.random.uniform(init_h / 2, 1.0 - init_h / 2)

        self.current_bbox = clamp_bbox(
            np.array([init_cx, init_cy, init_w, init_h], dtype=np.float32)
        )
        self.initial_bbox = self.current_bbox.copy()
        self.step_count = 0
        self.done = False

        return self._get_state()

    def _apply_action(self, action):
        cx, cy, w, h = self.current_bbox

        if action == MOVE_LEFT:
            cx -= MOVE_STEP
        elif action == MOVE_RIGHT:
            cx += MOVE_STEP
        elif action == MOVE_UP:
            cy -= MOVE_STEP
        elif action == MOVE_DOWN:
            cy += MOVE_STEP
        elif action == ZOOM_IN:
            w -= ZOOM_STEP
            h -= ZOOM_STEP
        elif action == ZOOM_OUT:
            w += ZOOM_STEP
            h += ZOOM_STEP
        elif action == TRIGGER:
            pass

        self.current_bbox = clamp_bbox(np.array([cx, cy, w, h], dtype=np.float32))

    def step(self, action):
        assert not self.done, "Episode is done. Call reset()."
        assert 0 <= action < NUM_ACTIONS, f"Invalid action: {action}"

        old_iou = compute_iou(self.current_bbox, self.gt_bbox)

        self._apply_action(action)
        self.step_count += 1

        new_iou = compute_iou(self.current_bbox, self.gt_bbox)

        reward = (new_iou - old_iou) * 10.0

        old_dist = np.sqrt(
            (self.initial_bbox[0] - self.gt_bbox[0])**2 +
            (self.initial_bbox[1] - self.gt_bbox[1])**2
        ) if self.step_count == 1 else getattr(self, '_prev_dist', 0)
        new_dist = np.sqrt(
            (self.current_bbox[0] - self.gt_bbox[0])**2 +
            (self.current_bbox[1] - self.gt_bbox[1])**2
        )
        reward += (getattr(self, '_prev_dist', new_dist) - new_dist) * 5.0
        self._prev_dist = new_dist

        if new_iou > self.iou_threshold:
            reward += 5.0

        reward -= 0.01

        if action == TRIGGER:
            if new_iou > self.iou_threshold:
                reward += 10.0
            else:
                reward -= 2.0

        if action == TRIGGER or new_iou > self.iou_threshold:
            self.done = True
        elif self.step_count >= self.max_steps:
            self.done = True

        info = {
            "iou": new_iou,
            "step_count": self.step_count,
            "success": new_iou > self.iou_threshold,
        }

        return self._get_state(), reward, self.done, info

    def render(self):
        img = self.current_image.copy()

        gt_corners = self._bbox_to_pixel(self.gt_bbox)
        cv2.rectangle(img, (gt_corners[0], gt_corners[1]),
                      (gt_corners[2], gt_corners[3]), (255, 0, 0), 2)

        cur_corners = self._bbox_to_pixel(self.current_bbox)
        cv2.rectangle(img, (cur_corners[0], cur_corners[1]),
                      (cur_corners[2], cur_corners[3]), (0, 255, 0), 2)

        return img

    def _bbox_to_pixel(self, bbox):
        cx, cy, w, h = bbox
        x1 = int((cx - w / 2) * self.image_size)
        y1 = int((cy - h / 2) * self.image_size)
        x2 = int((cx + w / 2) * self.image_size)
        y2 = int((cy + h / 2) * self.image_size)
        return [
            max(0, x1), max(0, y1),
            min(self.image_size - 1, x2), min(self.image_size - 1, y2)
        ]
