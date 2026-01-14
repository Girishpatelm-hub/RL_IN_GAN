import torch
import torch.nn as nn

# Deep Q-Network (Approximates Q(s, a))
class DQN(nn.Module):
    def __init__(self, state_dim=1, action_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, state, action):
        # Concatenate state and action
        x = torch.cat([state, action], dim=1)
        return self.net(x)
