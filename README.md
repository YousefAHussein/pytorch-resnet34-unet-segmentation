# PASCAL VOC 2012 + SBD Semantic Segmentation — ResNet-50 + ASPP U-Net

Multi-class semantic segmentation (**Background**, **Person**, **Car**, **Motorbike**) trained on **PASCAL VOC 2012 + SBD (`trainaug`)** at `512×512` using a custom PyTorch **`ResNet50ASPPUNet`**—combining a pretrained `torchvision` ResNet-50 encoder, a custom 5-branch **ASPP bottleneck** (`dilation=[2, 4, 6]` + Global Average Pooling), and a bilinear-upsampling `DoubleConv` U-Net decoder.

## Architecture & Training Highlights

- **Model (`ResNet50ASPPUNet`, 44.93M params):**
  - Pretrained `resnet50` (`ResNet50_Weights.DEFAULT`) encoder (`stem`: 64 ch @ `H/2`, `layer1`: 256 ch @ `H/4`, `layer2`: 512 ch @ `H/8`, `layer3`: 1024 ch @ `H/16`, `layer4`: 2048 ch @ `H/32`).
  - Custom **ASPP bottleneck** (`2048 → 512` ch) with 5 parallel branches (`1×1`, `3×3` dilation `2/4/6`, and Global Average Pooling + bilinear upsample) fused via `1×1` Conv-BN-ReLU + `Dropout(0.1)`.
  - Bilinear-upsampling U-Net decoder (`dec4` → `dec1` → `dec0` → `1×1` head) with skip connections and `BatchNorm2d`.
- **Dataset (`VOC 2012 + SBD trainaug`, Zero Leakage):**
  - Official VOC 2012 `train` (`1,464` images) + SBD (`train` + `val`, `9,118` additional images), preferring official VOC masks when present in both.
  - All `1,449` official VOC 2012 `val` IDs (`1,103` overlapping in SBD) are strictly excluded and verified via `assert len(set(train_ids) & set(val_ids)) == 0`.
  - `10,582` unique `trainaug` images (`4,732` foreground: Person `3,898`, Car `1,086`, Motorbike `482`), class-balanced to `6,694` foreground entries plus `662` (`9.00%`) background-only hard negatives (prioritizing animals and other vehicles) = `7,356` entries/epoch.
- **Resolution & Augmentations:** `512×512` input; random scale jitter (`0.5×–2.0×`) + random `512×512` crop (padding image with `0` and mask with `255` ignore) + random horizontal flip + mild color jitter + ImageNet normalization.
- **Loss, Optimization & Hardware:** Weighted Cross-Entropy (`ignore_index=255`) + **batch-level** Foreground Dice Loss; `AdamW` with differential LR (`1e-4` encoder / `1e-3` ASPP + decoder, `weight_decay=1e-4`), `CosineAnnealingLR(T_max=45, eta_min=1e-6)`, `batch_size=8` × `grad_accum_steps=2` (effective batch `16`), `drop_last=True`, and PyTorch AMP trained for 45 epochs on a Kaggle **NVIDIA Tesla T4** GPU (best checkpoint at **epoch 35**).

## Validation Results

Evaluated on the exact same unaltered official **PASCAL VOC 2012 `val`** splits (`545` foreground images; `904` held-out background-only images).

### 1. Model Progression (`n=545` VOC 2012 Foreground Val)

| Model | Resolution & Data | FG mIoU | FG Dice | 4-Class mIoU | Pixel Acc |
| --- | --- | :---: | :---: | :---: | :---: |
| Original Colab Baseline | From-scratch U-Net | 0.2348 | — | — | — |
| `ResNet34UNet` | `384×384`, VOC `train` | 0.7851 | 0.8794 | 0.8269 | 0.9582 |
| `ResNet50ASPPUNet` (Single-Pass, Ep 35) | `512×512`, VOC+SBD `trainaug` | **0.8732** | **0.9322** | **0.8979** | **0.9753** |
| **`ResNet50ASPPUNet` (H-Flip TTA)** | `512×512`, VOC+SBD `trainaug` | **0.8787** | **0.9354** | **0.9023** | **0.9761** |

### 2. Per-Class Validation Metrics (`ResNet50ASPPUNet`, Single-Pass / H-Flip TTA)

| Class | IoU (Single-Pass / H-Flip TTA) | Dice (Single-Pass / H-Flip TTA) |
| --- | :---: | :---: |
| Background | 0.9722 / 0.9729 | 0.9859 / 0.9862 |
| Person | 0.8838 / 0.8863 | 0.9383 / 0.9397 |
| Car | 0.8884 / 0.8965 | 0.9409 / 0.9454 |
| Motorbike | 0.8475 / 0.8534 | 0.9174 / 0.9209 |

### 3. Held-Out Background-Only False-Positive Evaluation (Single-Pass / H-Flip TTA)

| Subset | FP Pixel Rate (Single-Pass / H-Flip TTA) | Images w/ `>=0.5%` FP (Single-Pass / H-Flip TTA) |
| --- | :---: | :---: |
| All BG-only (`n=904`) | 0.296% / 0.217% | 7.30% / 5.64% |
| Animal BG-only (`n=450`) | 0.340% / 0.268% | 6.89% / 5.33% |
| Bird BG-only (`n=97`) | 0.003% / 0.002% | 0.00% / 0.00% (`0/97`) |

## Training Curves

![Training Curves](assets/training_curves.png)

## Sample Predictions

### Motorbike
![Prediction - Motorbike](assets/predictions/image_04.png)

### Motorbikes & People
![Prediction - Motorbikes and People](assets/predictions/image_09.png)

### Occluded Car
![Prediction - Occluded Car](assets/predictions/image_14.png)

### Motorbike (Rear View)
![Prediction - Motorbike Rear](assets/predictions/image_17.png)

## Grad-CAM Explainability

Grad-CAM heatmaps targeting `model.dec1.double_conv[-2]` (last `BatchNorm2d` in `dec1`) for verified **Person** and **Car** detections:

### Person (IoU: 0.92)
![Grad-CAM - Person](assets/gradcam/image_01_person.png)

### Car (IoU: 0.70 — Bus Ignored)
![Grad-CAM - Car](assets/gradcam/image_04_car.png)

## Interactive Web App — Segmentation Studio

A polished, interactive **Streamlit** application (`app.py`) is included to run live `512×512` semantic segmentation inference with **`ResNet50ASPPUNet`**, toggle **H-Flip TTA**, tune the **Confidence Threshold** slider, inspect pixel coverage, export PNGs, and compute gradient-based **Grad-CAM** heatmaps (`model.dec1.double_conv[-2]`) on CPU or CUDA.

### Setup & Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the trained checkpoint (`best_resnet50_aspp_unet.pth`) in one of:
   - `checkpoints/best_resnet50_aspp_unet.pth` (recommended)
   - `kaggle_out/resnet50_aspp/best_resnet50_aspp_unet.pth`
   - `kaggle_out/best_resnet50_aspp_unet.pth`
   - `best_resnet50_aspp_unet.pth` (repository root)
3. Launch the app:
   ```bash
   streamlit run app.py
   ```

### App Structure

```text
app.py
model/
    architecture.py      # ResNet50ASPPUNet, ASPP, DoubleConv, legacy ResNet34UNet
    inference.py         # Checkpoint loading, H-Flip TTA, confidence threshold, OOM fallback
    gradcam.py           # Real Grad-CAM on model.dec1.double_conv[-2]
utils/
    preprocessing.py     # 512x512 bilinear + ImageNet normalization, nearest mask resize
    visualization.py     # Mask rendering, overlay blending, coverage, PNG export
checkpoints/
    README.md            # Checkpoint placement guide
assets/
    logo.png             # Segmentation Studio mark
```

## How to Run Training

### Option 1: Kaggle (Headless T4 GPU)
1. Ensure the Kaggle CLI is configured (`~/.kaggle/kaggle.json`) and `kernel-metadata.json` points to your Kaggle username.
2. Push and run the notebook:
   ```bash
   kaggle kernels push -p .
   ```
3. Check status and download outputs:
   ```bash
   kaggle kernels status ojorden51/unet-voc-segmentation
   kaggle kernels output ojorden51/unet-voc-segmentation -p ./kaggle_out/resnet50_aspp
   ```

### Option 2: Local GPU
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run `UNET.ipynb` (the first cell automatically downloads and extracts PASCAL VOC 2012 and SBD into `/tmp`).
