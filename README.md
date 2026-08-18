# Restormer Image Restoration — Submission

## Repository Contents

- `run.py` — Main inference script for restoring the input images.
- `models/model_weights.pth` — Trained model checkpoint used for inference.
- `Input_data/` — Degraded input images in `.npy` format.
- `Output_npy_format/` — Restored output images in `.npy` format.
- `Output_png_format/` — Restored output images in `.png` format.
- `models/Training_Script.ipynb` — Notebook containing the model training procedure.
- `requirements.txt` — Required Python dependencies.
- `README.md` — Project documentation and instructions.

## Setup

1. Create a fresh Python environment (Python 3.9+ recommended) with an
   NVIDIA GPU + CUDA-enabled PyTorch available.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Confirm the trained checkpoint is present at:

   ```
   models/best_restormer_model.pth
   ```

No internet access, API keys, additional downloads, or manual
configuration are required at inference time — the model
architecture is defined directly in `run.py` and the weights are
loaded from the local `models/` folder.

## Running inference

```bash
python run.py <input-dir> <output-dir>
```

- `<input-dir>`: directory containing degraded input images as `.npy` files.
- `<output-dir>`: directory where restored `.npy` files will be written
  (created automatically if it doesn't already exist).

Each output file:
- Has the same filename as its corresponding input file.
- Is a grayscale array of shape `(H, W)`.
- Contains float values in `[0, 1]` with no `NaN`/`Inf`.

### Optional flags

```bash
python run.py <input-dir> <output-dir> \
    --weights models/best_restormer_model.pth \
    --upscale_scale 2 \
    --no_tta \
    --no_sharpen
```

- `--weights`: path to the `.pth` checkpoint (defaults to `models/best_restormer_model.pth`).
- `--upscale_scale`: upscale factor applied after denoising (default: `2`) —
  must match the target resolution used during training.
- `--no_tta`: disable 4-way flip test-time augmentation (enabled by default).
- `--no_sharpen`: disable post-hoc contrast sharpening (enabled by default).

## Model

Restormer (blind denoising + bicubic upscaling head), trained on
grayscale images with 1 input / 1 output channel. See `run.py` for
the full architecture definition.
