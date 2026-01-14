import torch
import torch.optim as optim
from model import Generator, Discriminator
from dqn import DQN
from utils import sample_noise, print_status

# Initialize models
generator = Generator()
discriminator = Discriminator()
dqn = DQN()

# Optimizers
optim_g = optim.Adam(generator.parameters(), lr=0.001)
optim_d = optim.Adam(discriminator.parameters(), lr=0.001)
optim_q = optim.Adam(dqn.parameters(), lr=0.001)

# Loss function
bce_loss = torch.nn.BCELoss()

# Real data (simple 1D real distribution)
real_data = torch.ones(32, 1)

# Training loop
for epoch in range(1000):

    # ======================
    # Train Discriminator
    # ======================
    z = sample_noise(32, 10)
    fake_data = generator(z)

    real_pred = discriminator(real_data)
    fake_pred = discriminator(fake_data.detach())

    d_loss = bce_loss(real_pred, torch.ones_like(real_pred)) + \
             bce_loss(fake_pred, torch.zeros_like(fake_pred))

    optim_d.zero_grad()
    d_loss.backward()
    optim_d.step()

    # ======================
    # Reward from Environment
    # ======================
    reward = discriminator(fake_data)

    # ======================
    # Train DQN (Q-learning)
    # ======================
    q_value = dqn(fake_data.detach(), fake_data.detach())
    q_loss = ((q_value - reward.detach()) ** 2).mean()

    optim_q.zero_grad()
    q_loss.backward()
    optim_q.step()

    # ======================
    # Train Generator via RL
    # ======================
    g_loss = -reward.mean()

    optim_g.zero_grad()
    g_loss.backward()
    optim_g.step()

    if epoch % 100 == 0:
        print_status(epoch, d_loss.item(), reward.mean().item())
