import torch
import torch.nn.functional as F
from torchvision import transforms, datasets
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from torchvision.models import inception_v3
import numpy as np
from scipy import linalg

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data loader for MNIST (rescale to 28x28 grayscale). For inception we will convert to 3 channels and resize to 299.
def get_mnist_loaders(batch_size=128, image_size=28, root='./data'):
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    train = datasets.MNIST(root=root, train=True, download=True, transform=transform)
    test = datasets.MNIST(root=root, train=False, download=True, transform=transform)
    return DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True), DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

# Helpers for image conversion for Inception (expects 3-channel RGB scaled [0,1] and size 299)
inc_preprocess = transforms.Compose([
    transforms.Resize((299,299)),
    transforms.Lambda(lambda x: x.convert('RGB')),
    transforms.ToTensor(),
])

def images_to_inception_input(imgs):
    # imgs: Tensor (B,1,28,28) or (B,3,H,W) in range [-1,1]
    # output: Tensor (B,3,299,299) in [0,1]
    if isinstance(imgs, torch.Tensor):
        imgs = imgs.detach().cpu()
        imgs = (imgs + 1) / 2  # [-1,1] -> [0,1]
        if imgs.shape[1] == 1:
            imgs = imgs.repeat(1,3,1,1)
        out = F.interpolate(imgs, size=(299,299), mode='bilinear', align_corners=False)
        return out
    else:
        # list of PIL
        return torch.stack([inc_preprocess(im) for im in imgs])

# Inception features (pool3) extractor
def get_inception_model():
    model = inception_v3(pretrained=True, transform_input=False)
    model.eval()
    # We want pool3 features and logits. In torchvision's inception_v3, aux logits used in training only.
    for p in model.parameters():
        p.requires_grad = False
    model.to(DEVICE)
    return model

# Compute features and logits given images batch
def inception_forward(model, imgs):
    # imgs: Tensor (B,3,299,299) in [0,1]
    imgs = imgs.to(DEVICE)
    with torch.no_grad():
        # Inception expects input in range [0,1]
        # We need logits and pool3 features. Use forward up to Mixed_7c, then adaptive avg pool.
        # Simpler: call model and get logits; extract pool3 via model.Mixed_7c output not straightforward. We'll use the final pool features by running model and
        # grabbing the last 'fc' input by forwarding and intercepting.
        # Workaround: use model to get logits and also use the model's aux? For simplicity, we'll use the logits from model and treat logits' penultimate layer as features.
        preds = model(imgs)
    return preds

# FID computation helper
def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    # From https://github.com/mseitzer/pytorch-fid
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean

# Compute FID between two sets of images (tensors) using Inception logits as features.
def compute_fid(model, real_imgs, fake_imgs, batch_size=32):
    # real_imgs, fake_imgs: Tensors (N,1,28,28) or (N,3,H,W) in [-1,1]
    model.eval()
    def get_acts(imgs):
        acts = []
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                batch = images_to_inception_input(imgs[i:i+batch_size])
                preds = model(batch.to(DEVICE))
                # preds is logits; use logits as features
                acts.append(preds.detach().cpu().numpy())
        return np.concatenate(acts, axis=0)
    act1 = get_acts(real_imgs)
    act2 = get_acts(fake_imgs)
    mu1 = np.mean(act1, axis=0)
    mu2 = np.mean(act2, axis=0)
    sigma1 = np.cov(act1, rowvar=False)
    sigma2 = np.cov(act2, rowvar=False)
    fid = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    return float(fid)

# Inception Score
def compute_inception_score(model, imgs, batch_size=32, splits=10):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch_size):
            batch = images_to_inception_input(imgs[i:i+batch_size]).to(DEVICE)
            out = model(batch)
            p = F.softmax(out, dim=1).cpu().numpy()
            preds.append(p)
    preds = np.concatenate(preds, axis=0)
    # Now compute IS
    scores = []
    N = preds.shape[0]
    split_size = N // splits
    for k in range(splits):
        part = preds[k * split_size: (k+1) * split_size]
        py = np.mean(part, axis=0)
        kl = part * (np.log(part + 1e-20) - np.log(py[None, :] + 1e-20))
        kl_sum = np.sum(kl, axis=1)
        scores.append(np.exp(np.mean(kl_sum)))
    return float(np.mean(scores)), float(np.std(scores))

# PSNR between two sets of images (assumes same ordering or pairwise)
def compute_psnr_batch(real_imgs, fake_imgs):
    # real_imgs and fake_imgs: tensors in [-1,1]
    reals = (real_imgs + 1) / 2
    fakes = (fake_imgs + 1) / 2
    mse = torch.mean((reals - fakes) ** 2, dim=[1,2,3])
    psnr = 10 * torch.log10(1.0 / mse)
    return float(psnr.mean().item())

# Utility: save sample grid
def save_samples(gen, z, filename, nrow=8):
    gen.eval()
    with torch.no_grad():
        samples = gen(z.to(DEVICE)).cpu()
    save_image((samples + 1) / 2, filename, nrow=nrow)