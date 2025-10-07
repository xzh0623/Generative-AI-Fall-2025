import torch
from utils import get_inception_model, compute_fid, compute_inception_score, compute_psnr_batch, get_mnist_loaders
from original_gan_2014 import train_gan_original
from dcgan import train_dcgan
from wgan import train_wgangp

if __name__ == '__main__':
    # Example: train each model for a few epochs and compute metrics on a small sample
    model_inc = get_inception_model()
    # Train short runs (recommended to increase epochs for proper results)
    print('Training original GAN (short)...')
    G1, D1 = train_gan_original(epochs=3, batch_size=256)
    print('Training DCGAN (short)...')
    G2, D2 = train_dcgan(epochs=3, batch_size=256)
    print('Training WGAN-GP (short)...')
    G3, D3 = train_wgangp(epochs=3, batch_size=128)

    # Collect samples
    z = torch.randn(1000, 100)
    with torch.no_grad():
        real_loader, _ = get_mnist_loaders(batch_size=1000)
        real_imgs, _ = next(iter(real_loader))
        fake1 = G1(z).cpu()
        fake2 = G2(z).cpu()
        fake3 = G3(z).cpu()

    print('Computing FID and IS (this may take a while)...')
    fid1 = compute_fid(model_inc, real_imgs, fake1)
    fid2 = compute_fid(model_inc, real_imgs, fake2)
    fid3 = compute_fid(model_inc, real_imgs, fake3)
    is1 = compute_inception_score(model_inc, fake1)
    is2 = compute_inception_score(model_inc, fake2)
    is3 = compute_inception_score(model_inc, fake3)
    psnr1 = compute_psnr_batch(real_imgs[:1000], fake1[:1000])
    psnr2 = compute_psnr_batch(real_imgs[:1000], fake2[:1000])
    psnr3 = compute_psnr_batch(real_imgs[:1000], fake3[:1000])

    print('Results:')
    print('Original GAN -> FID:', fid1, 'IS:', is1, 'PSNR:', psnr1)
    print('DCGAN -> FID:', fid2, 'IS:', is2, 'PSNR:', psnr2)
    print('WGAN-GP -> FID:', fid3, 'IS:', is3, 'PSNR:', psnr3)

    print('Done.')