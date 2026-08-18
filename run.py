#!/usr/bin/env python3
"""
run.py — Submission entry point for KLA Hackathon 2026.

Loads a trained Restormer checkpoint (.pth) and runs inference on every
.npy file in an input directory, writing restored .npy outputs (float32,
[0, 1], grayscale) to an output directory, using the same filename as
each input.

Usage (required call signature):
    python run.py <input-dir> <output-dir>

The script requires no internet access, no API keys, no manual
configuration, and no user interaction — everything it needs (model
architecture + weights) is self-contained in this file and the
models/ folder shipped alongside it.
"""

import os
import sys
import glob
import argparse

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:
    # tqdm is a nice-to-have progress bar only; fall back to a no-op
    # wrapper so the script still runs if it's somehow missing.
    def tqdm(iterable, **kwargs):
        return iterable


# =====================================================================
# 1. DEVICE
# =====================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================
# 2. RESTORMER ARCHITECTURE
#    (must exactly match the architecture used in train_restormer.ipynb)
# =====================================================================

def to_3d(x):
    b, c, h, w = x.shape
    return x.flatten(2).transpose(1, 2)


def to_4d(x, h, w):
    b, hw, c = x.shape
    return x.transpose(1, 2).reshape(b, c, h, w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x / torch.sqrt(sigma + 1e-5)) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return ((x - mu) / torch.sqrt(sigma + 1e-5)) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type="BiasFree"):
        super().__init__()
        if LayerNorm_type == "BiasFree":
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = to_3d(x)
        x = self.body(x)
        x = to_4d(x, h, w)
        return x


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x = self.dwconv(x)
        x1, x2 = x.chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1,
                                     padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(x)
        qkv = self.qkv_dwconv(qkv)
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v)
        out = out.reshape(b, c, h, w)
        out = self.project_out(out)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super().__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c, embed_dim, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2)
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2)
        )

    def forward(self, x):
        return self.body(x)


class Restormer(nn.Module):
    def __init__(self, inp_channels=1, out_channels=1, dim=48, num_blocks=[4, 6, 6, 8],
                 num_refinement_blocks=4, heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                 bias=False, LayerNorm_type="BiasFree"):
        super().__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim, bias)

        self.encoder_level1 = nn.Sequential(
            *[TransformerBlock(dim, heads[0], ffn_expansion_factor, bias, LayerNorm_type)
              for _ in range(num_blocks[0])]
        )

        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(
            *[TransformerBlock(dim * 2, heads[1], ffn_expansion_factor, bias, LayerNorm_type)
              for _ in range(num_blocks[1])]
        )

        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = nn.Sequential(
            *[TransformerBlock(dim * 4, heads[2], ffn_expansion_factor, bias, LayerNorm_type)
              for _ in range(num_blocks[2])]
        )

        self.down3_4 = Downsample(dim * 4)
        self.latent = nn.Sequential(
            *[TransformerBlock(dim * 8, heads[3], ffn_expansion_factor, bias, LayerNorm_type)
              for _ in range(num_blocks[3])]
        )

        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(
            *[TransformerBlock(dim * 4, heads[2], ffn_expansion_factor, bias, LayerNorm_type)
              for _ in range(num_blocks[2])]
        )

        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(
            *[TransformerBlock(dim * 2, heads[1], ffn_expansion_factor, bias, LayerNorm_type)
              for _ in range(num_blocks[1])]
        )

        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = nn.Sequential(
            *[TransformerBlock(dim * 2, heads[0], ffn_expansion_factor, bias, LayerNorm_type)
              for _ in range(num_blocks[0])]
        )

        self.refinement = nn.Sequential(
            *[TransformerBlock(dim * 2, heads[0], ffn_expansion_factor, bias, LayerNorm_type)
              for _ in range(num_refinement_blocks)]
        )

        self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, inp_img):
        out_enc_level1 = self.encoder_level1(self.patch_embed(inp_img))
        out_enc_level2 = self.encoder_level2(self.down1_2(out_enc_level1))
        out_enc_level3 = self.encoder_level3(self.down2_3(out_enc_level2))
        latent = self.latent(self.down3_4(out_enc_level3))

        d3 = self.reduce_chan_level3(torch.cat([self.up4_3(latent), out_enc_level3], dim=1))
        out_dec_level3 = self.decoder_level3(d3)
        d2 = self.reduce_chan_level2(torch.cat([self.up3_2(out_dec_level3), out_enc_level2], dim=1))
        out_dec_level2 = self.decoder_level2(d2)
        d1 = torch.cat([self.up2_1(out_dec_level2), out_enc_level1], dim=1)
        out_dec_level1 = self.decoder_level1(d1)
        out_dec_level1 = self.refinement(out_dec_level1)
        output = self.output(out_dec_level1)

        return output + inp_img


class BlindRestormerDenoiser(nn.Module):
    def __init__(self, restormer, upscale_scale=2):
        super().__init__()
        self.restormer = restormer
        self.upscale_scale = upscale_scale

    def forward(self, x):
        denoised = self.restormer(x)
        if self.upscale_scale > 1:
            denoised = F.interpolate(denoised, scale_factor=self.upscale_scale,
                                    mode="bicubic", align_corners=False)
        return denoised


# =====================================================================
# 3. SHARPENING (applied post-inference, matches training pipeline)
# =====================================================================

class DynamicContrastSharpening:
    def __init__(self, amount=0.20):
        self.amount = amount
        kernel = torch.tensor([
            [1, 4, 6, 4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1, 4, 6, 4, 1]
        ], dtype=torch.float32) / 256.0
        self.kernel = kernel.unsqueeze(0).unsqueeze(0)

    @torch.no_grad()
    def __call__(self, x):
        kernel = self.kernel.to(device=x.device, dtype=x.dtype)
        blurred = F.conv2d(x, kernel, padding=2)
        high_pass = x - blurred
        sharpened = x + self.amount * high_pass
        return torch.clamp(sharpened, 0.0, 1.0)


# =====================================================================
# 4. TEST-TIME AUGMENTATION (horizontal/vertical flip averaging)
# =====================================================================

@torch.no_grad()
def tta_predict(model, x):
    model.eval()
    predictions = []
    for hflip in [False, True]:
        for vflip in [False, True]:
            xi = x
            if hflip:
                xi = torch.flip(xi, dims=[-1])
            if vflip:
                xi = torch.flip(xi, dims=[-2])

            output = model(xi)

            if vflip:
                output = torch.flip(output, dims=[-2])
            if hflip:
                output = torch.flip(output, dims=[-1])
            predictions.append(output)

    return torch.stack(predictions, dim=0).mean(dim=0)


# =====================================================================
# 5. MODEL LOADING
# =====================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(SCRIPT_DIR, "models", "best_restormer_model.pth")


def load_model(weights_path, upscale_scale):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Checkpoint not found at: {weights_path}\n"
            f"Make sure the .pth file is present under the models/ folder shipped "
            f"with this submission (see README.md)."
        )

    restormer = Restormer(inp_channels=1, out_channels=1, dim=48,
                         num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
                         heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                         bias=False, LayerNorm_type="BiasFree")

    checkpoint = torch.load(weights_path, map_location="cpu")

    if isinstance(checkpoint, dict) and "restormer" in checkpoint:
        restormer.load_state_dict(checkpoint["restormer"], strict=False)
    else:
        try:
            restormer.load_state_dict(checkpoint, strict=True)
        except Exception:
            model_wrapper = BlindRestormerDenoiser(restormer, upscale_scale=upscale_scale)
            model_wrapper.load_state_dict(checkpoint, strict=True)
            restormer = model_wrapper.restormer

    model = BlindRestormerDenoiser(restormer, upscale_scale=upscale_scale).to(device)
    model.eval()
    return model


# =====================================================================
# 6. I/O HELPERS
# =====================================================================

def find_input_files(input_dir):
    """Requirement: read all .npy files from the input directory."""
    files = glob.glob(os.path.join(input_dir, "*.npy"))
    return sorted(set(files))


def load_input_as_tensor(path):
    arr = np.load(path).astype(np.float32)

    # Normalize to [0, 1] if the array looks like it's in [0, 255].
    if arr.max() > 1.0:
        arr = arr / 255.0

    # Accept (H, W) or (H, W, 1) inputs; collapse to (H, W).
    if arr.ndim == 3:
        arr = arr[..., 0]

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
    return tensor


def save_output_npy(tensor, out_path):
    """
    Requirement: one restored .npy file per input, grayscale (H, W),
    values in [0, 1], no NaN/Inf.
    """
    arr = tensor.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)

    # Guard against NaN/Inf slipping in from the model, then clip to [0, 1].
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)

    np.save(out_path, arr)


# =====================================================================
# 7. MAIN INFERENCE LOOP
# =====================================================================

def run_inference(input_dir, output_dir, weights_path, upscale_scale, use_tta, use_sharpen):
    os.makedirs(output_dir, exist_ok=True)  # Requirement: create output dir if missing.

    print(f"Device: {device}")
    print(f"Loading model from: {weights_path}")
    model = load_model(weights_path, upscale_scale)
    sharpener = DynamicContrastSharpening(amount=0.20) if use_sharpen else None

    input_files = find_input_files(input_dir)
    if len(input_files) == 0:
        print(f"[!] No .npy files found in {input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(input_files)} input .npy files. Running inference...")

    for in_path in tqdm(input_files, desc="Restoring"):
        filename = os.path.basename(in_path)  # Requirement: same filename as input.

        img_tensor = load_input_as_tensor(in_path)

        with torch.no_grad():
            if use_tta:
                output = tta_predict(model, img_tensor)
            else:
                output = model(img_tensor)

            if sharpener is not None:
                output = sharpener(output)

        out_path = os.path.join(output_dir, filename)
        save_output_npy(output, out_path)

    print(f"\nDone. Restored {len(input_files)} images -> {output_dir}")


# =====================================================================
# 8. CLI
# =====================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Restormer inference on a directory of .npy test images."
    )
    # Required positional call signature: python run.py <input-dir> <output-dir>
    parser.add_argument("input_dir", help="Path to directory containing input .npy files.")
    parser.add_argument("output_dir", help="Path to directory where restored .npy files will be written.")

    # Optional overrides (all have sensible defaults so the required
    # 2-argument call signature above works out of the box).
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS,
                        help=f"Path to the trained .pth checkpoint (default: {DEFAULT_WEIGHTS}).")
    parser.add_argument("--upscale_scale", type=int, default=2,
                        help="Upscale factor used during training (default: 2).")
    parser.add_argument("--no_tta", action="store_true",
                        help="Disable 4-way flip test-time augmentation.")
    parser.add_argument("--no_sharpen", action="store_true",
                        help="Disable post-hoc contrast sharpening.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        weights_path=args.weights,
        upscale_scale=args.upscale_scale,
        use_tta=not args.no_tta,
        use_sharpen=not args.no_sharpen,
    )
