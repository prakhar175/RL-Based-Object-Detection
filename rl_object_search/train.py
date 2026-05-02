import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rl_object_search.env import ObjectSearchEnv
from rl_object_search.agent import DQNAgent


def train(num_episodes=1000, max_steps=50, save_dir="output", dataset=None):

    os.makedirs(save_dir, exist_ok=True)

    env = ObjectSearchEnv(
        image_size=128, max_steps=max_steps, iou_threshold=0.45, dataset=dataset
    )
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=7,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        batch_size=64,
        target_update_freq=200,
    )

    episode_rewards = []
    episode_ious = []
    episode_steps = []
    episode_successes = []

    data_source = "VOC dataset" if dataset else "Synthetic"
    print("=" * 60)
    print("  Active Object Localization - DQN Training")
    print("=" * 60)
    print(f"  Device: {agent.device}")
    print(f"  Data source: {data_source}")
    print(f"  Episodes: {num_episodes}")
    print(f"  Max steps/episode: {max_steps}")
    print(f"  State dim: {env.state_dim}")
    print("=" * 60)

    for episode in range(1, num_episodes + 1):
        state = env.reset()
        total_reward = 0.0
        final_iou = 0.0
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.store_transition(state, action, reward, next_state, done)
            agent.train()
            state = next_state
            total_reward += reward
            final_iou = info["iou"]

        agent.decay_epsilon()

        episode_rewards.append(total_reward)
        episode_ious.append(final_iou)
        episode_steps.append(info["step_count"])
        episode_successes.append(1.0 if info["success"] else 0.0)

        if episode % 50 == 0 or episode == 1:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_iou = np.mean(episode_ious[-50:])
            avg_steps = np.mean(episode_steps[-50:])
            success_rate = np.mean(episode_successes[-50:]) * 100
            print(
                f"  Ep {episode:4d} | "
                f"Reward: {avg_reward:7.3f} | "
                f"IoU: {avg_iou:.3f} | "
                f"Steps: {avg_steps:5.1f} | "
                f"Success: {success_rate:5.1f}% | "
                f"Eps: {agent.epsilon:.3f}"
            )

    model_path = os.path.join(save_dir, "dqn_model.pth")
    agent.save(model_path)
    print(f"\n  Model saved to: {model_path}")

    _plot_training_curves(
        episode_rewards, episode_ious, episode_successes,
        episode_steps, save_dir
    )

    print(f"  Training plots saved to: {save_dir}/")
    print("=" * 60)
    print("  Training complete!")
    print("=" * 60)

    return agent, env


def _plot_training_curves(rewards, ious, successes, steps, save_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("DQN Training Curves - Active Object Localization",
                 fontsize=14, fontweight="bold")

    window = 50

    ax = axes[0, 0]
    ax.plot(rewards, alpha=0.3, color="steelblue")
    if len(rewards) >= window:
        smoothed = np.convolve(rewards, np.ones(window)/window, mode="valid")
        ax.plot(range(window-1, len(rewards)), smoothed, color="darkblue", linewidth=2)
    ax.set_title("Episode Reward")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(ious, alpha=0.3, color="orange")
    if len(ious) >= window:
        smoothed = np.convolve(ious, np.ones(window)/window, mode="valid")
        ax.plot(range(window-1, len(ious)), smoothed, color="darkorange", linewidth=2)
    ax.axhline(y=0.5, color="red", linestyle="--", label="IoU threshold (0.5)")
    ax.set_title("Final IoU per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("IoU")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    if len(successes) >= window:
        rolling = np.convolve(successes, np.ones(window)/window, mode="valid") * 100
        ax.plot(range(window-1, len(successes)), rolling, color="green", linewidth=2)
    ax.set_title(f"Success Rate (rolling {window}-episode window)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(steps, alpha=0.3, color="purple")
    if len(steps) >= window:
        smoothed = np.convolve(steps, np.ones(window)/window, mode="valid")
        ax.plot(range(window-1, len(steps)), smoothed, color="darkviolet", linewidth=2)
    ax.set_title("Steps per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    train()
