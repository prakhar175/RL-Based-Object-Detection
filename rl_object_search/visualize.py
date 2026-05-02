import os
import cv2
import numpy as np

from rl_object_search.env import ObjectSearchEnv
from rl_object_search.agent import DQNAgent


def draw_bboxes(image, initial_bbox, final_bbox, gt_bbox, image_size):
    img = image.copy()

    def to_pixel(bbox):
        cx, cy, w, h = bbox
        x1 = int((cx - w / 2) * image_size)
        y1 = int((cy - h / 2) * image_size)
        x2 = int((cx + w / 2) * image_size)
        y2 = int((cy + h / 2) * image_size)
        return (max(0, x1), max(0, y1)), (min(image_size-1, x2), min(image_size-1, y2))

    p1, p2 = to_pixel(gt_bbox)
    cv2.rectangle(img, p1, p2, (255, 0, 0), 2)

    p1, p2 = to_pixel(initial_bbox)
    cv2.rectangle(img, p1, p2, (0, 0, 255), 2)

    p1, p2 = to_pixel(final_bbox)
    cv2.rectangle(img, p1, p2, (0, 255, 0), 2)

    return img


def generate_demo_images(agent, num_images=5, save_dir="output/demo", dataset=None):
    os.makedirs(save_dir, exist_ok=True)
    env = ObjectSearchEnv(image_size=256, max_steps=50, dataset=dataset)

    for i in range(num_images):
        state = env.reset()
        initial_bbox = env.initial_bbox.copy()
        done = False

        while not done:
            action = agent.select_action(state)
            state, _, done, info = env.step(action)

        final_bbox = env.current_bbox.copy()
        gt_bbox = env.gt_bbox.copy()

        img = draw_bboxes(env.current_image, initial_bbox, final_bbox,
                          gt_bbox, env.image_size)

        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_NEAREST)

        img = _add_legend(img, info["iou"], info["step_count"], info["success"])

        path = os.path.join(save_dir, f"demo_{i+1}.png")
        cv2.imwrite(path, img)
        print(f"  Saved: {path}  (IoU: {info['iou']:.3f}, "
              f"Steps: {info['step_count']}, "
              f"Success: {info['success']})")


def _add_legend(img, iou, steps, success):
    h, w = img.shape[:2]
    legend = np.zeros((80, w, 3), dtype=np.uint8)
    legend[:] = (30, 30, 30)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(legend, "Red=Initial", (10, 25), font, 0.45, (0, 0, 255), 1)
    cv2.putText(legend, "Green=Final", (160, 25), font, 0.45, (0, 255, 0), 1)
    cv2.putText(legend, "Blue=GT", (310, 25), font, 0.45, (255, 0, 0), 1)

    status = "SUCCESS" if success else "FAIL"
    color = (0, 255, 0) if success else (0, 0, 255)
    cv2.putText(legend, f"IoU: {iou:.3f}  Steps: {steps}  [{status}]",
                (10, 60), font, 0.45, color, 1)

    return np.vstack([img, legend])


def generate_step_video(agent, save_path="output/demo/step_video.mp4", dataset=None):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    env = ObjectSearchEnv(image_size=256, max_steps=50, dataset=dataset)

    state = env.reset()
    frames = []

    frame = env.render()
    frame = cv2.resize(frame, (512, 512), interpolation=cv2.INTER_NEAREST)
    frames.append(frame)

    done = False
    while not done:
        action = agent.select_action(state)
        state, _, done, info = env.step(action)
        frame = env.render()
        frame = cv2.resize(frame, (512, 512), interpolation=cv2.INTER_NEAREST)
        frames.append(frame)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(save_path, fourcc, 5.0, (512, 512))
    for f in frames:
        for _ in range(3):
            out.write(f)
    out.release()
    print(f"  Step video saved to: {save_path}")


if __name__ == "__main__":
    agent = DQNAgent()
    model_path = "output/dqn_model.pth"
    if os.path.exists(model_path):
        agent.load(model_path)
        agent.epsilon = 0.0
        generate_demo_images(agent)
        generate_step_video(agent)
    else:
        print("No trained model found. Run training first.")
