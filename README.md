# PASCAL VOC Semantic Segmentation — ResNet-50 + ASPP U-Net

Custom PyTorch semantic segmentation pipeline for **4 classes** (**Background**, **Person**, **Car**, **Motorbike**) trained on PASCAL VOC 2012 + SBD (`512×512`), paired with a **FastAPI + HTML5 Canvas** inference workbench and **Grad-CAM** explainability.

## Highlights

- **0.8787 FG mIoU** (`0.9023` 4-class mIoU, `0.9761` pixel accuracy) on official PASCAL VOC 2012 validation (`n=545`) with H-Flip TTA (`0.8732` FG mIoU single-pass).
- **0.217% false-positive pixel rate** across `904` held-out background-only VOC images, and **0.002%** (`0/97` images `>=0.5%` FP) on bird-only images.
- **FastAPI + Canvas Workbench** (`app.py`, `static/index.html`) with instant client-side Overlay / Triple View / Mask / Split Compare rendering, class toggles, opacity and confidence-threshold sliders, dim-background toggle, cached Grad-CAM heatmaps, and PNG export.

## Architecture & Training

- **Encoder:** Pretrained `torchvision` ResNet-50 (`stem`, `layer1`–`layer4`).
- **Bottleneck:** Custom **ASPP** module (`1×1` conv, `3×3` dilated convs at rates `2, 4, 6`, and global average pooling) for multi-scale context at `output_stride=32`.
- **Decoder:** Bilinear `2×` upsampling + `DoubleConv` skip-connection fusion back to `512×512`.
- **Dataset:** VOC 2012 `train` + SBD (`trainaug`), strictly excluding all `1,449` official VOC `val` IDs, with ~8–10% background-only hard negatives (animals and non-target vehicles).
- **Optimization:** Weighted Cross-Entropy (`ignore_index=255`) + batch-level Foreground Dice Loss, `AdamW` (`1e-4` encoder / `1e-3` ASPP + decoder), `CosineAnnealingLR`, PyTorch AMP on Kaggle T4 (best checkpoint at epoch 35).

## Results

### Model Progression (VOC 2012 Foreground Val, `n=545`)

| Model | Input | Dataset | FG mIoU | FG Dice | 4-Class mIoU | Pixel Acc |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Original Colab Baseline | — | VOC `train` | `0.2348` | — | — | — |
| `ResNet34UNet` | `384×384` | VOC `train` | `0.7851` | `0.8794` | `0.8269` | `0.9582` |
| `ResNet50ASPPUNet` (Single-Pass) | `512×512` | VOC + SBD | `0.8732` | `0.9322` | `0.8979` | `0.9753` |
| **`ResNet50ASPPUNet` (H-Flip TTA)** | **`512×512`** | **VOC + SBD** | **`0.8787`** | **`0.9354`** | **`0.9023`** | **`0.9761`** |

### Per-Class Validation Metrics (`ResNet50ASPPUNet`)

| Class | IoU (Single-Pass) | Dice (Single-Pass) | IoU (H-Flip TTA) | Dice (H-Flip TTA) |
| :--- | ---: | ---: | ---: | ---: |
| **Background** | `0.9722` | `0.9859` | `0.9729` | `0.9862` |
| **Person** | `0.8838` | `0.9383` | `0.8863` | `0.9397` |
| **Car** | `0.8884` | `0.9409` | `0.8965` | `0.9454` |
| **Motorbike** | `0.8475` | `0.9174` | `0.8534` | `0.9209` |

### Held-Out Background-Only False Positives (H-Flip TTA)

- **All non-target VOC images (`n=904`):** `0.217%` FP pixels (`5.64%` with `>=0.5%` FP).
- **Animals (`n=450`):** `0.268%` FP pixels (`5.33%` with `>=0.5%` FP).
- **Birds (`n=97`):** `0.002%` FP pixels (`0/97` with `>=0.5%` FP).

## Visuals



&lt;!-- Keep your existing sample prediction and Grad-CAM image embeds from assets/predictions/ and assets/gradcam/ here --&gt;

## Quick Start

```bash
git clone https://github.com/YousefAHussein/pytorch-resnet50-aspp-unet-segmentation.git
cd pytorch-resnet50-aspp-unet-segmentation
pip install -r requirements.txt
uvicorn app:app --reload
```

Place the trained checkpoint (`best_resnet50_aspp_unet.pth`) inside `checkpoints/` before launching the server at `http://localhost:8000`.

## Project Structure

```text
├── assets/              # Training curves, predictions, and Grad-CAM visuals
├── checkpoints/         # Model weights (gitignored)
├── model/               # ResNet50ASPPUNet & ASPP definitions
├── static/              # Single-page HTML/CSS/JS workbench UI
├── utils/               # Preprocessing, TTA, visualization, and Grad-CAM helpers
├── UNET.ipynb           # End-to-end Kaggle T4 training & evaluation notebook
├── app.py               # FastAPI inference & Grad-CAM backend
└── requirements.txt     # Python dependencies
```
