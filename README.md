# DQN Agent on CartPole-v1

A Deep Q-Network (DQN) agent trained from scratch on CartPole-v1 using PyTorch. Implements experience replay and epsilon-greedy exploration.

## Demo

![Learning curve](learning_curve.png)

## What I built

- 'Q-Network': 3-layer fully connected network (4 -> 64 -> 64 -> 2)
- 'ReplayBuffer': random experience replay with capacity 10,000
- Epsilon-greedy exploration with exponential decay (1.0 -> 0.01)
- Bellman target: r + gamma * max Q(s', a') * (1 - done)

## Result

| Metric              | Value        |
|---------------------|--------------|
| Peak reward         | 500 (solved) |
| Avg reward (ep 350) | ~353         |
| Training episodes   | 500          |
| Training time       | ~2 min (CPU) |

## How to run

```bash
pip install gymnasium torch numpy matplotlib moviepy
python train.py  # train the agent, saves learning_curve.png
python record.py # record video of trained target
```

## Project structure

```
.
+-- train.py    # DQN training loop
+-- record.py   # agent video recording
+-- learning_curve.png
+-- videos/
+-- README.md
+-- requirements.txt
```

## Key learnings

- Replay buffer breaks temporal correlation between consecutive states
- (1 - done) makes the future term in the Bellman target at episode end
- Catastrophic forgetting appears after episode ~350 -- fix: target network
