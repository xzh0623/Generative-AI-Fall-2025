# MNIST GANs 實驗專案

本專案包含三種生成對抗網路 (GAN) 模型於 MNIST 手寫數字資料集上的實作與比較：

- 原始 GAN (MLP)
- DCGAN (卷積生成器/判別器)
- WGAN-GP (帶梯度懲罰的 Wasserstein GAN)

## 專案結構
```
hw1/
├── original_gan_2014.py   # 原始 GAN (MLP) 實作
├── dcgan.py               # DCGAN 實作
├── wgan.py                # WGAN-GP 實作
├── utils.py               # 工具函式 (資料載入、指標計算等)
├── usage.py               # 主程式 (訓練與評估)
├── README.md              # 專案說明文件
├── runs/                  # 儲存各模型生成樣本
└── data/                  # MNIST 資料集 (自動下載)
```

## 主要功能

- 支援三種 GAN 架構訓練與生成
- 自動下載 MNIST 資料集
- 計算 FID、Inception Score、PSNR 等生成品質指標
- 儲存每個 epoch 的生成樣本

## 執行方式

1. 安裝必要套件：
    ```sh
    pip install torch torchvision numpy scipy
    ```

2. 執行訓練與評估：
    ```sh
    python usage.py
    ```

    執行後會自動訓練三種模型並於 runs 資料夾儲存生成樣本，並於終端顯示各模型的 FID、IS、PSNR 指標。

## 主要程式說明

- original_gan_2014.py：MLP 架構的原始 GAN，生成器與判別器皆為全連接層。
- dcgan.py：DCGAN，生成器與判別器皆為卷積架構，適合影像生成。
- wgan.py：WGAN-GP，採用 Wasserstein 距離與梯度懲罰，提升訓練穩定性。
- utils.py：包含 MNIST 資料載入、Inception 模型、FID/IS/PSNR 計算等工具函式。
- usage.py：範例主程式，訓練三種模型並比較生成品質。

## 生成品質指標

- **FID** (Fréchet Inception Distance)：衡量生成影像與真實影像分布的距離，越低越好。
- **Inception Score**：衡量生成影像多樣性與可辨識性，越高越好。
- **PSNR**：衡量生成影像與真實影像的相似度，越高越好。

## 執行結果

| 模型           | FID         | Inception Score (IS) | PSNR         |
| -------------- | ----------- | -------------------- | ------------ |
| Original GAN   | 1608.70     | 1.04 ± 0.01          | 10.11        |
| DCGAN          | 560.00      | 1.80 ± 0.06          | 9.32         |
| WGAN-GP        | 186.36      | 2.21 ± 0.11          | 9.21         |

- **WGAN-GP** 生成品質最佳，FID 最低、IS 最高。
- **Original GAN** 生成品質較差，FID 最高、IS 最低。

訓練過程 loss：
```
[Original GAN] Epoch 1/3 lossD=0.3964 lossG=1.7975
[Original GAN] Epoch 2/3 lossD=0.7062 lossG=4.4908
[Original GAN] Epoch 3/3 lossD=0.4137 lossG=4.0742
[DCGAN] Epoch 1/3 lossD=1.1070 lossG=6.9831
[DCGAN] Epoch 2/3 lossD=0.2334 lossG=2.9349
[DCGAN] Epoch 3/3 lossD=0.2398 lossG=3.5298
[WGAN-GP] Epoch 1/3 lossD=-4.1021 lossG=-4.5015
[WGAN-GP] Epoch 2/3 lossD=-3.2548 lossG=-5.3749
[WGAN-GP] Epoch 3/3 lossD=-3.1277 lossG=-6.9859
```

## 產生的樣本

每個模型於 `runs/模型名稱/` 資料夾下會儲存每個 epoch 的生成影像 (PNG)。

## 聯絡方式

如有問題請聯絡專案負責人。

---

本專案僅供學術用途。