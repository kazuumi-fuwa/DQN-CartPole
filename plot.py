import matplotlib.pyplot as plt
import numpy as np

def plot_training(rewards_history, window=20, save_path = "learning_curve.png"):
    episodes = range(1, len(rewards_history) + 1)
    rolling_avg = [
        np.mean(rewards_history[max(0, i - window):i + 1])
        for i in range(len(rewards_history))
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    # Raw rewards (faint)
    ax.plot(episodes, rewards_history, alpha = 0.3, color="#2d5be3", linewidth=0.8, label="Episode reward")

    # Rolling average (bold)
    ax.plot(episodes, rolling_avg, color="#2d5be3", linewidth=2.0, label=f"Rolling avg ({window} ep)")

    ax.axhline(y=475, color="green", linestyle="--", linewidth=1.0, alpha=0.6, label="Solved threshold (475)")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.set_title("DQN on CartPole-v1     Learning Curve")
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    pass