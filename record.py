import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import torch

def record_agent(net, video_folder="videos", n_episodes=3):
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(env, video_folder=video_folder, episode_trigger=lambda ep: True) # Record every episode

    for episode in range(n_episodes):
        state, _ = env.reset()
        done = False
        total_r = 0

        while not done:
            with torch.no_grad():
                q = net(torch.FloatTensor(state).unsqueeze(0))
                action = q.argmax(dim=1).item()

            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_r += reward

        print(f"Recording episode {episode + 1}: reward = {total_r}")
    
    env.close()
    print(f"Videos saved to: {video_folder}/")

if __name__ == "__main__":
    pass