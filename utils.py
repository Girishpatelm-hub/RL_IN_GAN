import torch

def sample_noise(batch_size, noise_dim):
    """Generate random noise for Generator input"""
    return torch.randn(batch_size, noise_dim)

def print_status(epoch, d_loss, reward):
    """Print training progress"""
    print(f"Epoch {epoch:4d} | Discriminator Loss: {d_loss:.4f} | Reward: {reward:.4f}")
