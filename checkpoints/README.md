# Model Checkpoints

Place the trained PyTorch checkpoint file here:

```text
checkpoints/best_unet_fg_miou.pth
```

The application automatically checks these locations in order:

1. `checkpoints/best_unet_fg_miou.pth` (recommended)
2. `kaggle_out/best_unet_fg_miou.pth` (default Kaggle output directory)
3. `best_unet_fg_miou.pth` (repository root)

> **Note:** `.pth` files are ignored by `.gitignore` so large model weights are not committed to Git.
> The checkpoint must contain a `state_dict` (or dict with `model_state_dict`) matching the 4-class `ResNet34UNet` architecture defined in `model/architecture.py` and `UNET.ipynb`.
