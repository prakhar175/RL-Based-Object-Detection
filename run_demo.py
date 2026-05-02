import argparse
import os

from rl_object_search.agent import DQNAgent
from rl_object_search.visualize import generate_demo_images, generate_step_video


def main():
    parser = argparse.ArgumentParser(
        description="Generate demo visualizations for Active Object Localization"
    )
    parser.add_argument("--model", type=str, default="output/dqn_model.pth")
    parser.add_argument("--num-images", type=int, default=10)
    parser.add_argument("--save-dir", type=str, default="output/demo")
    parser.add_argument("--video", action="store_true", default=True)
    parser.add_argument("--dataset", type=str, default="synthetic",
                        choices=["synthetic", "voc"])
    parser.add_argument("--voc-dir", type=str, default="data/VOCdevkit/VOC2007")
    parser.add_argument("--voc-class", type=str, default=None)
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model not found at '{args.model}'")
        print("Run training first: uv run python run_train.py")
        return

    dataset = None
    if args.dataset == "voc":
        from rl_object_search.voc_dataset import VOCDataset
        dataset = VOCDataset(
            root_dir=args.voc_dir,
            target_class=args.voc_class,
            image_size=256,
            split="trainval",
        )

    agent = DQNAgent()
    agent.load(args.model)
    agent.epsilon = 0.0

    print("=" * 60)
    print("  Active Object Localization - Demo Generation")
    print("=" * 60)
    print(f"  Model: {args.model}")
    print(f"  Data: {'VOC' if dataset else 'Synthetic'}")
    print(f"  Output: {args.save_dir}")
    print("=" * 60)

    print("\nGenerating demo images...")
    generate_demo_images(agent, num_images=args.num_images,
                         save_dir=args.save_dir, dataset=dataset)

    if args.video:
        print("\nGenerating step-by-step video...")
        video_path = os.path.join(args.save_dir, "step_video.mp4")
        generate_step_video(agent, save_path=video_path, dataset=dataset)

    print("\n" + "=" * 60)
    print("  Demo generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
