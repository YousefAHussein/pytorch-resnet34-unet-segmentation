# PASCAL VOC 2012 Semantic Segmentation — Custom PyTorch ResNet34-UNet

Multi-class semantic segmentation (**Background**, **Person**, **Car**, **Motorbike**) on PASCAL VOC 2012 using a custom PyTorch `ResNet34UNet`—combining a pretrained `torchvision` ResNet34 encoder with a hand-written `DoubleConv` / `ConvTranspose2d` decoder with `BatchNorm2d`.

## Architecture & Training Highlights

- **Model (`ResNet34UNet`):** Pretrained `resnet34` (`ResNet34_Weights.DEFAULT`) encoder (`enc0`–`bottleneck`) paired with a custom 5-stage U-Net decoder (`ConvTranspose2d` upsampling + `DoubleConv` blocks with `BatchNorm2d` and `ReLU`).
- **Resolution & Preprocessing:** `384×384` input and output resolution (no center-cropping of labels), ImageNet mean/std normalization, and `fill=255` (ignore index `-1`) for rotated mask borders.
- **Class Balancing & Loss:** Rare-class oversampling (4× Motorbike, 2× Car, 1× Person) + square-root inverse-frequency class weights, optimized with combined **Weighted Cross-Entropy** (`ignore_index=-1`) + **Foreground Dice Loss**.
- **Optimization & Hardware:** `AdamW(weight_decay=1e-2)` with differential learning rates (`1e-4` encoder / `1e-3` decoder), `CosineAnnealingLR(T_max=60, eta_min=1e-6)`, and PyTorch AMP (`torch.amp.autocast` + `GradScaler`) trained for 60 epochs on a Kaggle **NVIDIA Tesla T4** GPU (`batch_size=16`).

## Validation Results

Evaluated on the unaltered PASCAL VOC 2012 validation subset (545 images containing Person, Car, or Motorbike) using the best checkpoint (`best_unet_fg_miou.pth` at epoch 50):

| Class | IoU | Dice |
| --- | :---: | :---: |
| Background | 0.9521 | 0.9755 |
| Person | 0.8237 | 0.9033 |
| Car | 0.7624 | 0.8652 |
| Motorbike | 0.7694 | 0.8697 |
| **Foreground Mean (3 classes)** | **0.7851** | **0.8794** |
| **Overall Pixel Accuracy** | **0.9582** | — |

### Iteration / Improvement

Replacing the original from-scratch unnormalized U-Net baseline (**0.2348** FG mIoU) with the pretrained `ResNet34UNet` + ImageNet normalization, `BatchNorm2d` decoder blocks, differential learning rates, and `384×384` AMP training increased Foreground mIoU from **0.2348** to **0.7851** (+0.5503).

## Training Curves

![Training Curves](assets/training_curves.png)

## Sample Predictions

| Street Scene (Person & Car) | Multiple Cars |
| :---: | :---: |
| ![Prediction 04](assets/predictions/image_04.png) | ![Prediction 06](assets/predictions/image_06.png) |

| Coastal Cars | Motorbike |
| :---: | :---: |
| ![Prediction 09](assets/predictions/image_09.png) | ![Prediction 14](assets/predictions/image_14.png) |

| Two People |
| :---: |
| ![Prediction 17](assets/predictions/image_17.png) |

## Grad-CAM Explainability

Grad-CAM heatmaps targeting `model.dec1.double_conv[-2]` for detected foreground classes:

| Person | Motorbike |
| :---: | :---: |
| ![Grad-CAM Person](assets/gradcam/image_01_person.png) | ![Grad-CAM Motorbike](assets/gradcam/image_04_motorbike.png) |

| Car (Sample 1) | Car (Sample 2) |
| :---: | :---: |
| ![Grad-CAM Car 1](assets/gradcam/image_06_car.png) | ![Grad-CAM Car 2](assets/gradcam/image_08_car.png) |

## How to Run

### Option 1: Kaggle (Headless T4 GPU)
1. Ensure the Kaggle CLI is configured (`~/.kaggle/kaggle.json`) and `kernel-metadata.json` points to your Kaggle username.
2. Push and run the notebook:
   ```bash
   kaggle kernels push -p .
   ```
3. Check status and download outputs:
   ```bash
   kaggle kernels status ojorden51/unet-voc-segmentation
   kaggle kernels output ojorden51/unet-voc-segmentation -p ./kaggle_out
   ```

### Option 2: Local GPU
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run `UNET.ipynb` (the first cell automatically downloads and extracts PASCAL VOC 2012 into `/tmp/VOCdevkit` if not already present; on Windows, update `VOC_ROOT` and the download path to a local folder if `/tmp` is not used).
