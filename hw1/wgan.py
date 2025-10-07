# WGAN-GP implementation
import os
import torch
import torch.nn.functional as F
from torch import nn
from utils import get_mnist_loaders, save_samples

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def gradient_penalty(D, real_samples, fake_samples, device=DEVICE, lambda_gp=10.0):
    alpha = torch.rand(real_samples.size(0), 1, 1, 1).to(device)
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = D(interpolates)
    fake = torch.ones(d_interpolates.size()).to(device)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * lambda_gp
    return gradient_penalty

class GeneratorConv(nn.Module):
    def __init__(self, nz=100, ngf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf*4, 3, 1, 0, bias=False),
            nn.BatchNorm2d(ngf*4),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf*2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf, 1, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, z):
        z = z.view(z.size(0), z.size(1), 1, 1)
        out = self.net(z)
        out = F.interpolate(out, size=(28,28), mode='bilinear', align_corners=False)
        return out

class DiscriminatorConv(nn.Module):
    def __init__(self, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf*2, ndf*4, 3, 2, 0, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(ndf*4*3*3, 1)
        )
    def forward(self, x):
        return self.net(x)


def train_wgangp(epochs=10, batch_size=64, nz=100, lr=1e-4, n_critic=5, save_dir='./runs/wgangp'):
    os.makedirs(save_dir, exist_ok=True)
    train_loader, _ = get_mnist_loaders(batch_size=batch_size)
    G = GeneratorConv(nz=nz).to(DEVICE)
    D = DiscriminatorConv().to(DEVICE)
    optD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.0, 0.9))
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.0, 0.9))
    fixed_noise = torch.randn(64, nz)
    for epoch in range(epochs):
        for i, (imgs, _) in enumerate(train_loader):
            real = imgs.to(DEVICE)
            bsz = real.size(0)
            for _ in range(n_critic):
                z = torch.randn(bsz, nz).to(DEVICE)
                fake = G(z).detach()
                D.zero_grad()
                real_validity = D(real)
                fake_validity = D(fake)
                gp = gradient_penalty(D, real.data, fake.data)
                lossD = -torch.mean(real_validity) + torch.mean(fake_validity) + gp
                lossD.backward()
                optD.step()
            # train G
            G.zero_grad()
            z = torch.randn(bsz, nz).to(DEVICE)
            gen_imgs = G(z)
            lossG = -torch.mean(D(gen_imgs))
            lossG.backward()
            optG.step()
        print(f'[WGAN-GP] Epoch {epoch+1}/{epochs} lossD={lossD.item():.4f} lossG={lossG.item():.4f}')
        save_samples(G, fixed_noise, os.path.join(save_dir, f'epoch_{epoch+1}.png'))
    return G, D