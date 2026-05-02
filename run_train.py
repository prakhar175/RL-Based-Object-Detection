import argparse
from rl_object_search.train import train

def main():
    parser = argparse.ArgumentParser(
        description="Train DQN agent for Active Object Localization"
    )
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--save-dir", type=str, default="output")
    parser.add_argument("--dataset", type=str, default="synthetic",
                        choices=["synthetic", "voc"])
    parser.add_argument("--voc-dir", type=str, default="data/VOCdevkit/VOC2007")
    parser.add_argument("--voc-class", type=str, default=None)
    args = parser.parse_args()

    dataset = None
    if args.dataset == "voc":
        from rl_object_search.voc_dataset import VOCDataset
        dataset = VOCDataset(
            root_dir=args.voc_dir,
            target_class=args.voc_class,
            image_size=128,
            split="trainval",
        )

    train(
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        save_dir=args.save_dir,
        dataset=dataset,
    )


if __name__ == "__main__":
    main()
