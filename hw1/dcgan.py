# A DCGAN adapted for MNIST (conv generator & discriminator)
import os
import torch
from torch import nn
import torch.nn.functional as F
from utils import get_mnist_loaders, save_samples

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class GeneratorDCGAN(nn.Module):
    def __init__(self, nz=100, ngf=64):
        super().__init__()
        self.net = nn.Sequential(
            # input Z, going into a convolution
            nn.ConvTranspose2d(nz, ngf * 4, 3, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # state (ngf*4) x 3 x 3
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # state (ngf*2) x 6 x 6
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # state (ngf) x 12 x 12
            nn.ConvTranspose2d(ngf, 1, 4, 2, 1, bias=False),
            nn.Tanh()
            # output 1 x 24 x 24 -> we will resize later to 28
        )
    def forward(self, z):
        z = z.view(z.size(0), z.size(1), 1, 1)
        out = self.net(z)
        out = F.interpolate(out, size=(28,28), mode='bilinear', align_corners=False)
        return out

class DiscriminatorDCGAN(nn.Module):
    def __init__(self, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf*2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf*2, ndf*4, 3, 2, 0, bias=False),
            nn.BatchNorm2d(ndf*4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(ndf*4*3*3, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)


def train_dcgan(epochs=10, batch_size=128, nz=100, lr=2e-4, save_dir='./runs/dcgan'):
    os.makedirs(save_dir, exist_ok=True)
    train_loader, _ = get_mnist_loaders(batch_size=batch_size)
    G = GeneratorDCGAN(nz=nz).to(DEVICE)
    D = DiscriminatorDCGAN().to(DEVICE)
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
        print(f'[DCGAN] Epoch {epoch+1}/{epochs} lossD={lossD.item():.4f} lossG={lossG.item():.4f}')
        save_samples(G, fixed_noise, os.path.join(save_dir, f'epoch_{epoch+1}.png'))
    return G, D
