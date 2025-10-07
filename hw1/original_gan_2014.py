# A simple MLP GAN (Goodfellow et al., 2014) adapted for MNIST
import os
import torch
from torch import nn
from utils import get_mnist_loaders, save_samples

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class GeneratorMLP(nn.Module):
    def __init__(self, nz=100, ngf=256, out_dim=28*28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(nz, ngf),
            nn.ReLU(True),
            nn.Linear(ngf, ngf*2),
            nn.ReLU(True),
            nn.Linear(ngf*2, ngf*4),
            nn.ReLU(True),
            nn.Linear(ngf*4, out_dim),
            nn.Tanh()
        )
    def forward(self, z):
        out = self.net(z)
        return out.view(-1,1,28,28)

class DiscriminatorMLP(nn.Module):
    def __init__(self, in_dim=28*28, ndf=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, ndf*2),
            nn.LeakyReLU(0.2, True),
            nn.Linear(ndf*2, ndf),
            nn.LeakyReLU(0.2, True),
            nn.Linear(ndf, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)

# Training loop for original GAN
def train_gan_original(epochs=10, batch_size=128, nz=100, lr=2e-4, save_dir='./runs/original'):
    os.makedirs(save_dir, exist_ok=True)
    train_loader, _ = get_mnist_loaders(batch_size=batch_size)
    G = GeneratorMLP(nz=nz).to(DEVICE)
    D = DiscriminatorMLP().to(DEVICE)
    criterion = nn.BCELoss()
    optD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5,0.999))
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5,0.999))
    fixed_noise = torch.randn(64, nz)
    for epoch in range(epochs):
        for i, (imgs, _) in enumerate(train_loader):
            bsz = imgs.size(0)
            real = imgs.to(DEVICE)
            label_real = torch.ones(bsz,1).to(DEVICE)
            label_fake = torch.zeros(bsz,1).to(DEVICE)
            # Train D
            D.zero_grad()
            out_real = D(real)
            loss_real = criterion(out_real, label_real)
            z = torch.randn(bsz, nz).to(DEVICE)
            fake = G(z)
            out_fake = D(fake.detach())
            loss_fake = criterion(out_fake, label_fake)
            lossD = loss_real + loss_fake
            lossD.backward()
            optD.step()
            # Train G
            G.zero_grad()
            out_fake2 = D(fake)
            lossG = criterion(out_fake2, label_real)
            lossG.backward()
            optG.step()
        print(f'[Original GAN] Epoch {epoch+1}/{epochs} lossD={lossD.item():.4f} lossG={lossG.item():.4f}')
        save_samples(G, fixed_noise, os.path.join(save_dir, f'epoch_{epoch+1}.png'))
    return G, D
