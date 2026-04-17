# 🌧️ DerainNet v3 — Image Deraining with Deep Learning

DerainNet v3 is a fixed and stable Google Colab pipeline for training a deep U-Net-style image deraining model. It removes rain streaks from images using a combination of L1, SSIM, and VGG perceptual loss, with Automatic Mixed Precision (AMP) training for speed.

---

## Architecture Overview

DerainNet is a residual encoder-decoder network (U-Net style) with:

- **Encoder**: 3 encoder blocks using standard + depthwise separable convolutions with MaxPooling
- **Bottleneck**: Convolutional layer followed by a stack of Residual Blocks with Channel Attention (Squeeze-and-Excitation)
- **Decoder**: 3 decoder blocks with bilinear upsampling and skip connections
- **Output Head**: Residual prediction — the network predicts a residual added to the input (`output = input + head * 0.5`) clamped to `[0, 1]`

### Loss Function

The combined loss is:

```
Loss = W_L1 * L1 + W_SSIM * (1 - SSIM) + W_PERCEP * VGG_Perceptual
```

Default weights: `W_L1 = 1.0`, `W_SSIM = 0.3`, `W_PERCEP = 0.04`

### Key Bugs Fixed from v2

| Bug | What Happened | Fix |
|---|---|---|
| LR scheduler called before `optimizer.step()` | Corrupted LR schedule from epoch 1 | Scheduler now called after optimizer |
| VGG download stalled DataLoader workers | First epoch took 1438s, corrupted gradients | VGG pre-downloaded in Cell 2 before training |
| VGG perceptual loss NaN under AMP float16 | NaN gradients → weights frozen | VGG forced to float32; perceptual loss computed outside autocast |
| Model not improving (PSNR stuck at 18.26 dB) | All three bugs above combined | All three fixed |

---

## Dataset Structure

The pipeline expects paired rainy/clean image datasets in the following structure:

```
<TRAIN_ROOT>/
    rainy/   ← rainy input images
    clean/   ← corresponding ground-truth clean images

<TEST_ROOT>/
    rainy/
    clean/
```

Filenames in `rainy/` and `clean/` must match exactly. Supported formats: `.png`, `.jpg`, `.jpeg`, `.bmp`.

---

## Configuration

All hyperparameters are set in **Cell 3** of the notebook:

| Parameter | Default | Description |
|---|---|---|
| `TRAIN_ROOT` | `/content/drive/MyDrive/medium_dataset/train` | Path to training data |
| `TEST_ROOT` | `/content/drive/MyDrive/medium_dataset/test` | Path to test data |
| `CHECKPOINT_DIR` | `/content/drive/MyDrive/derainnet_v3/checkpoints` | Where checkpoints are saved |
| `OUTPUT_DIR` | `/content/drive/MyDrive/derainnet_v3/outputs` | Where outputs/plots are saved |
| `IMAGE_SIZE` | `256` | Training crop size |
| `BATCH_SIZE` | `16` | Training batch size |
| `EPOCHS` | `100` | Total training epochs |
| `LR` | `2e-4` | Initial learning rate |
| `WARMUP_EPOCHS` | `5` | Linear LR warmup epochs |
| `BASE_CH` | `48` | Base channel width of the model |
| `RES_BLOCKS` | `6` | Number of residual blocks in bottleneck |
| `USE_PERCEP` | `True` | Enable VGG perceptual loss |

---

## How to Run

### Prerequisites

- A Google account with Google Drive
- Your paired rainy/clean dataset uploaded to Google Drive
- A Colab runtime with a **T4 GPU** (required)

### Step-by-Step Instructions

1. **Open the notebook** in Google Colab.

2. **Set the runtime to GPU:**
   Go to `Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save`

3. **Mount Google Drive** (Cell 1 and Cell 4 handle this automatically). Make sure your dataset is uploaded to Drive at the paths defined in Cell 3.

4. **Run all cells in order (Cell 1 → Cell 11).** Do not skip any cell.

   | Cell | Purpose |
   |---|---|
   | Cell 1 | GPU check — verifies CUDA is available |
   | Cell 2 | Install packages and pre-download VGG-16 weights |
   | Cell 3 | Configuration — edit paths and hyperparameters here |
   | Cell 4 | Mount Google Drive and verify dataset folders |
   | Cell 5 | Define `DerainDataset` and `DataLoader` |
   | Cell 6 | Define `DerainNet` model architecture |
   | Cell 7 | Define loss functions (L1 + SSIM + Perceptual) |
   | Cell 8 | Define PSNR/SSIM metrics |
   | Cell 9 | Define the training loop |
   | Cell 10 | Define visualisation utilities |
   | Cell 11 | ▶ Run training, evaluation, and save all outputs |

5. **Expected training time:** ~60–90 seconds per epoch on T4 → ~2 hours for 100 epochs.

6. **If Colab disconnects**, simply re-run all cells. Cell 9 will automatically resume from the last saved checkpoint.

### After Training

Outputs are saved to `OUTPUT_DIR` (default: `/content/drive/MyDrive/derainnet_v3/outputs`):

- `best_model.pth` — best checkpoint (by validation PSNR)
- `epoch_NNN.pth` — safety backups every 10 epochs
- `evaluation_results.csv` — per-image PSNR and SSIM scores
- `training_history.png` — loss, LR, PSNR, SSIM curves
- `comparison_grid.png` — side-by-side visual comparison grid

### Single-Image Inference (Optional)

Run **Cell 12** after training to dereain a single test image. Change `IMAGE_INDEX` to select a different image from the test set.

### Saving and Loading the Final Model

To export the final model:

```python
torch.save({
    'model_state_dict': model.state_dict(),
    'base_channels': BASE_CH,
    'num_res_blocks': RES_BLOCKS
}, '/content/drive/MyDrive/derainnet_final.pth')
```

To reload it later:

```python
ckpt = torch.load('/content/drive/MyDrive/derainnet_final.pth')
model = DerainNet(ckpt['base_channels'], ckpt['num_res_blocks']).to(DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
```

---

## Sample Results : 
![Diagram](images/)

---

## Metrics

- **PSNR** (Peak Signal-to-Noise Ratio): higher is better; target ≥ 35 dB
- **SSIM** (Structural Similarity Index): higher is better; range `[0, 1]`

---

## Notes

- The VGG perceptual loss is always computed in **float32**, even when AMP is active, to prevent NaN gradients from BatchNorm layers.
- Gradient clipping (`max_norm=1.0`) is applied every step for additional stability.
- Data augmentation during training includes random horizontal/vertical flips and random crops.
