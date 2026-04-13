<p align="center">
  <h1>🖼️ Watermark Remover GUI</h1>
  <strong>Visual Watermark Removal Tool — AI-Powered Image Watermark Cleaner</strong>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#usage-guide">Usage Guide</a> •
  <a href="#technical-details">Technical Details</a> •
  <a href="#faq">FAQ</a> •
  <a href="#license">License</a>
</p>

---

## 📸 Demo

| Watermarked Image | Reference Image | Result |
|:---:|:---:|:---:|
| ![watermarked](docs/demo_watermarked.png) | ![reference](docs/demo_reference.png) | ![result](docs/demo_result.png) |

> The watermark (logo + text) in the bottom-right corner is automatically detected and removed, with original image details reconstructed by AI.

---

## ✨ Features

- 🎯 **One-Click Removal** — Auto-detects watermarks in bottom-right corner and removes them in one click
- 🧠 **AI Deep Learning Model** — U-Net neural network based image inpainting for realistic texture reconstruction
- 📊 **Similarity Analysis** — Real-time SSIM + PSNR dual-metric evaluation of repair quality
- 🔄 **Auto-Retry Mechanism** — Automatically retries when similarity falls below threshold (up to 5 times)
- 🎚️ **Adjustable Threshold** — Slider + input box dual control for flexible quality standards
- 🎓 **Built-in Training** — Self-supervised model training on reference images for scene-specific optimization
- 💾 **Result Export** — Supports PNG/JPG/BMP/WebP/TIFF formats
- 🌐 **Chinese Path Support** — Full compatibility with Chinese filenames and paths on Windows
- ⚡ **CPU-Only Mode** — No GPU required, works on any ordinary computer
- 🔒 **Local Processing** — Data never leaves your device, privacy guaranteed

---

## 📦 Quick Start

### Requirements

- Python 3.8+
- Windows / macOS / Linux

### Install Dependencies

```bash
pip install torch torchvision opencv-python numpy pillow scikit-image
```

> 💡 **Tip**: For basic functionality without AI refinement, only `opencv-python` and `numpy` are needed.

### Get Source Code

```bash
git clone https://github.com/your-username/WatermarkRemover.git
cd WatermarkRemover
```

---

## 🚀 Launch

```bash
python watermark_remover_gui.py
```

You'll see the main window:

```
┌─────────────────────────────────────────────────────────────┐
│  Watermark Remover v2.0                          □  □  ×   │
├─────────────────────────────────────────────────────────────┤
│ ┌─ Input Image ─────────┐ ┌─ Reference Image ───────┐     │
│ │ [path input] [Browse] │ │ [path input] [Browse]   │     │
│ └───────────────────────┘ └─────────────────────────┘     │
│                                                             │
│ ┌─ 📷 Watermarked ────┐ ┌─ ✨ Reference ────┐ ┌─ 🎯 Result ─┐│
│ │                      │ │                   │ │            ││
│ │  (Image Preview)     │ │ (Image Preview)    │ │(Result     ││
│ │                      │ │                   │ │ Preview)   ││
│ └──────────────────────┘ └───────────────────┘ └────────────┘│
│                                                             │
│ ┌─ Threshold (%) ────┐ ┌────── Buttons ──────┐ ┌─ Analysis ─┐│
│ │ ════════●━━━━━60   │ │[🔧Remove][🎓Train] │ │ Similarity: ││
│ │                    │ │      [💾Save]      │ │ XX%        ││
│ └────────────────────┘ └────────────────────┘ └────────────┘│
│ ████████████████████████ Progress Bar ████████████████████████│
│ Ready — Please load images                                  │
└─────────────────────────────────────────────────────────────┘
```

---

## 📖 Usage Guide

### Step 1: Load Images

1. Click **"选择..."** (Browse) to load a **watermarked image**
2. Click the second **"选择..."** to load a **watermark-free version** of the same image as reference

> ⚠️ **Important**: The reference image serves two purposes:
> - As ground truth for computing similarity metrics
> - As training data to optimize the AI model for this specific scene
>
> If you don't have a perfect clean version, use an image with similar style/scene.

### Step 2: Adjust Parameters (Optional)

| Parameter | Default | Description |
|-----------|---------|-------------|
| **Similarity Threshold** | 60% | Minimum SSIM score required. Below this = failure → auto-retry |

Ways to adjust:
- 🖱️ **Drag the slider** — Real-time value preview
- ⌨️ **Type directly** — Enter value in the number box, press Enter to confirm

> 💡 **Recommendations**:
> - **50~70%**: Good balance of quality and speed for most cases
> - **< 50%**: Lenient — easy to pass but moderate quality
> - **> 80%**: Strict — may need retries or prior training

### Step 3: (Recommended) Train the Model

Click **"🎓 训练模型"** (Train Model):

```
Training model...
████████████████░░░░░░  Epoch 42/80 | Loss: 0.0231
```

- **Time**: ~1–5 minutes (depends on CPU performance and image size)
- **How it works**: Generates numerous random mask samples from the reference image for self-supervised training
- **Weight saved**: Auto-saved to `models/inpainter.pt` after completion
- **Next time**: Pre-trained weights will be loaded automatically on startup

> 💡 **When to retrain?**
> - After changing to a different reference image
> - When current results need further improvement
> - First time using this tool

### Step 4: Remove Watermark

Click **"🔧 水印消除"** (Remove Watermark):

```
Detecting watermark...
Found 2 watermark regions, starting removal...
Processing... Attempt 1/5
✅ Done! Similarity=68.3%  PSNR=24.7dB
```

The program will:
1. **Detect** watermark position (scans bottom-right 30%×35% area by default)
2. **Generate mask** marking the watermark region
3. **Repair** (multi-stage pipeline)
4. **Compute similarity** against reference image
5. **Check threshold** → Auto-retry if below target

### Step 5: Save Result

Click **"💾 保存结果"** (Save Result) when satisfied with the output.

---

## 🔬 Technical Details

### Architecture

```
Watermarked Input Image
         │
         ▼
┌────────────────┐
│  Watermark     │  ← Brightness + color difference analysis
│  Detection     │
└───────┬────────┘
        │ Mask
        ▼
┌──────────────────────────────────────┐
│     Multi-Stage Repair Pipeline       │
│                                      │
│  Stage 1: Multi-scale NS Inpainting  │
│  ├─ radius=25 (large structure fill) │
│  ├─ radius=15                        │
│  ├─ radius=9                         │
│  ├─ radius=5                         │
│  └─ radius=3 (fine detail)           │
│           ↓ weighted blend           │
│  Stage 2: U-Net AI Refinement        │
│  ├─ Encoder: 4-layer DoubleConv      │
│  ├─ Bottleneck: feature extraction   │
│  ├─ Decoder: skip connection upsample│
│  └─ Output head: Sigmoid output      │
│           ↓                          │
│  Stage 3: Post-processing Fusion     │
│  ├─ Edge feathering transition      │
│  ├─ Bilateral filter denoising      │
│  ├─ USM sharpening                  │
│  └─ Gaussian blend fusion           │
└──────────────┬───────────────────────┘
               ▼
         Repaired Image
               │
               ▼
    ┌──────────────────┐
    │ Similarity Metric │  SSIM + PSNR
    │ (vs. reference)   │
    └──────────────────┘
```

### U-Net Model Structure

```
Input: [B, 4, H, W]  (RGB image + Mask channel)
         │
    ┌────▼────┐
    │ Encoder │  48 → 96 → 192 → 384 channels
    │ (down)  │  MaxPool2d × 4
    └────┬────┘
         │
    ┌────▼────┐
    │Bottleneck│  768 channels, 2 conv layers
    └────┬────┘
         │
    ┌────▼────┐
    │ Decoder │  384→192→96→48 channels
    │ (up)    │  Bilinear + Skip Connection
    └────┬────┘
         │
Output: [B, 3, H, W]  (Repaired RGB)
```

### Similarity Metrics

| Metric | Full Name | Range | Meaning |
|--------|-----------|-------|---------|
| **SSIM** | Structural Similarity Index | 0 ~ 1 | Structural consistency; closer to 1 = more similar |
| **PSNR** | Peak Signal-to-Noise Ratio | 0 ~ ∞ dB | Higher = less noise |

**SSIM Reference Table**:

| SSIM (%) | Rating | Visual Quality |
|----------|--------|----------------|
| > 85% | ⭐⭐⭐ Excellent | Nearly indistinguishable |
| 70~85% | ⭐⭐ Good | Minor differences, acceptable |
| 50~70% | ⭐ Fair | Visible but usable |
| < 50% | ❌ Poor | Obvious difference, reprocess recommended |

---

## 🛠️ Advanced Usage

### Batch Processing (CLI Mode)

A command-line version is also available:

```bash
# Single image
python watermark_remover.py -i photo.png -r "950,680,280,120"

# Batch process folder
python watermark_remover.py -i ./photos -b

# Traditional algorithm only (faster, no torch needed)
python watermark_remover.py -i photo.png -m traditional

# Adjust detection sensitivity
python watermark_remover.py -i photo.png -t 20
```

| Flag | Default | Description |
|------|---------|-------------|
| `-i` / `--input` | Required | Image path or folder path |
| `-o` / `--output` | Same dir | Output path |
| `-r` / `--region` | Auto-detect | Manual region `"x,y,w,h"` |
| `-t` / `--threshold` | 30 | Detection sensitivity (lower = more sensitive) |
| `-p` / `--padding` | 5 | Mask edge expansion pixels |
| `-b` / `--batch` | False | Batch processing mode |
| `-m` / `--method` | ai | Method: ai / traditional |

### Custom Training Parameters

Modify the `train_model()` call in source code:

```python
train_model(
    self.ref_img, tmp_regions,
    epochs=100,        # More epochs = better but slower
    batch_size=4,      # Increase if you have enough memory
    progress_callback=on_progress,
    device=self.engine.device
)
```

---

## ❓ FAQ

### Q: Why do I need a "reference image"?

The reference image serves two purposes:
1. **Similarity computation** — Acts as ground truth to evaluate repair quality
2. **AI model training** — Teaches the model the image's style, texture, and color characteristics

If you don't have a perfect clean version, use a visually similar image from the same scene.

### Q: Watermark not detected?

1. Lower sensitivity: Change `threshold=30` to a smaller value (e.g., 15 or 10) in source code
2. Use manual mode: CLI's `-r "x,y,w,h"` flag to specify coordinates directly

### Q: Poor repair quality? How to improve?

Try these in order:
1. ✅ **Train the model first** — Most effective improvement
2. 🔄 **Run multiple times** — Randomness may yield different results
3. 📏 **Lower threshold** — Accept slightly lower quality results
4. 🖼️ **Better reference** — Use higher-quality or better-matching reference
5. ⏳ **More training epochs** — Increase `epochs` parameter in code

### Q: What image formats are supported?

All common formats: PNG, JPG/JPEG, BMP, WebP, TIFF.

### Q: Slow processing?

This is normal. CPU mode takes ~10–30 seconds for a 1024×1024 image.
Main bottleneck: U-Net inference + multi-scale inpainting.
With NVIDIA GPU + CUDA PyTorch, expect 5–10x speedup.

### Q: Can I remove watermarks at any position?

The **auto-detection** targets the **bottom-right corner** (most common location).
For other positions:
- Modify `detect_watermark()` function to change the scanning area
- Use CLI `-r` flag for manual coordinate specification

---

## 📁 Project Structure

```
WatermarkRemover/
├── watermark_remover_gui.py    # Main application (GUI version)
├── watermark_remover.py        # Command-line version
├── models/
│   └── inpainter.pt            # Trained model weights (auto-generated)
├── .train_cache/               # Training data cache (auto-generated)
├── docs/
│   ├── demo_watermarked.png    # Demo: watermarked image
│   ├── demo_reference.png      # Demo: reference image
│   └── demo_result.png         # Demo: processed result
└── README.md                   # This file
```

---

## 🙏 Acknowledgments

- [LaMa](https://github.com/advimman/lama) — Design inspiration for resolution-robust large mask inpainting
- [OpenCV](https://opencv.org/) — Foundation image processing library
- [PyTorch](https://pytorch.org/) — Deep learning framework
- [scikit-image](https://scikit-image.org/) — SSIM algorithm reference

---

## 📄 License

This project is open sourced under the MIT License. See the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <strong>If this tool helped you, please give it a ⭐ Star!</strong>
</p>

<p align="center">
  <a href="README_CN.md">中文文档</a> ·
  <a href="README.md">English</a>
</p>
