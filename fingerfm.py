"""FingerFM inference: one forward pass of a DINOv3 ViT-S/16, two readouts.

  recognition   class token after the last block  -> identity head -> 256-d unit vector, compared by the cosine
  attack score  patch tokens after a middle block -> mean and standard deviation over the foreground -> PAD head

The steps and constants are those of the paper. Images are only read; nothing is downloaded.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

CROP, STORED, VIEW, INPUT, PATCH = 512, 576, 448, 672, 16      # pixels: field of view at 500 ppi, stored crop, view, network input, patch
MIN_STD, MIN_VALID = 0.05, 0.5                                 # foreground patch: ridge texture, and at least half of it inside the image
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- image

def load_gray(path):
    """Gray values in [0, 1] of an 8-bit, 16-bit or color file."""
    with Image.open(path) as im:
        if im.mode.startswith('I'):
            a = np.asarray(im, np.float32) / 65535
        else:
            a = np.asarray(im.convert('L'), np.float32) / 255
    return np.clip(a, 0, 1)


def _resample(img, valid, scale, cy, cx, crop, size, background):
    """size x size view of `crop` pixels at 500 ppi around (cy, cx)."""
    k = crop / size / scale
    offset = np.array([cy, cx]) - k * (size - 1) / 2
    kw = dict(offset=offset, output_shape=(size, size), mode='constant')
    out = ndimage.affine_transform(img, np.eye(2) * k, order=1, cval=background, **kw).astype(np.float32)
    return out, ndimage.affine_transform(valid, np.eye(2) * k, order=0, cval=0.0, **kw) > 0.5


def preprocess(gray, ppi=500):
    """(image, valid): INPUT x INPUT tensors; the print is scaled to 500 ppi and centered on its foreground."""
    h, w = gray.shape
    H, W = -(-h // PATCH) * PATCH, -(-w // PATCH) * PATCH
    blocks = np.pad(gray, ((0, H - h), (0, W - w)), mode='edge').reshape(H // PATCH, PATCH, W // PATCH, PATCH)
    fg = (blocks.std((1, 3)) >= MIN_STD).repeat(PATCH, 0).repeat(PATCH, 1)[:h, :w]
    ys, xs = np.nonzero(fg)
    cy, cx = (float(ys.mean()), float(xs.mean())) if len(ys) else (h / 2, w / 2)
    background = float(np.median(gray[~fg])) if (~fg).any() else float(np.median(gray))
    img, valid = _resample(gray, np.ones_like(gray), 500 / ppi, cy, cx, STORED, STORED, background)
    img = np.round(img * 255).astype(np.uint8).astype(np.float32) / 255            # the crops of the paper were stored with 8 bits
    c = (STORED - 1) / 2
    img, valid = _resample(img, valid.astype(np.float32), 1.0, c, c, CROP, VIEW, background)
    size = (INPUT, INPUT)
    img = F.interpolate(torch.from_numpy(img)[None, None], size, mode='bilinear', align_corners=False)[0, 0]
    valid = F.interpolate(torch.from_numpy(valid)[None, None].float(), size, mode='nearest')[0, 0] > 0.5
    return img, valid


def foreground(img, valid):
    """(B, patches) boolean mask: patches that show ridges. An image without any keeps all its patches."""
    v = valid.float()[:, None]
    n = F.avg_pool2d(v, PATCH).clamp_min(1e-6)
    x = img[:, None] * v
    var = F.avg_pool2d(x ** 2, PATCH) / n - (F.avg_pool2d(x, PATCH) / n) ** 2
    m = ((var.clamp_min(0).sqrt() >= MIN_STD) & (F.avg_pool2d(v, PATCH) >= MIN_VALID)).flatten(1)
    return torch.where(m.any(1, keepdim=True), m, torch.ones_like(m))


# ---------------------------------------------------------------- network

def pool(tokens, mask):
    """Mean and standard deviation of the foreground tokens: (B, N, C), (B, N) -> (B, 2C)."""
    w = mask[..., None].float()
    n = w.sum(1)
    mean = (tokens * w).sum(1) / n
    var = ((tokens - mean[:, None]) ** 2 * w).sum(1) / n
    return torch.cat([mean, var.clamp_min(1e-6).sqrt()], 1)


class IdentityHead(nn.Module):
    """Class token -> unit vector."""

    def __init__(self, dim=384, out=256):
        super().__init__()
        self.proj, self.bn = nn.Linear(dim, out), nn.BatchNorm1d(out)

    def forward(self, cls):
        return F.normalize(self.bn(self.proj(cls)), dim=-1)


class PADHead(nn.Module):
    """Mean and standard deviation of the foreground tokens -> attack score in [0, 1]. mean, scale: statistics of its training set."""

    def __init__(self, dim=768, hidden=256):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('scale', torch.ones(dim))
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, 1)

    def forward(self, x):
        return torch.sigmoid(self.fc2(F.relu(self.fc1((x - self.mean) / self.scale))))[:, 0]


def load_encoder(path):
    """A DINOv3 ViT-S/16 folder in the format of transformers (config.json, model.safetensors): the FingerFM weights, or the official
    ones for the frozen encoder. path='random' builds the same network with random weights, to try the code; its scores mean nothing."""
    from transformers import AutoModel, DINOv3ViTConfig, DINOv3ViTModel
    if str(path) == 'random':
        return DINOv3ViTModel(DINOv3ViTConfig(patch_size=PATCH, hidden_size=384, intermediate_size=1536, num_hidden_layers=12,
                                              num_attention_heads=6, num_register_tokens=4, key_bias=False)).eval()
    if not Path(path, 'config.json').exists():
        raise FileNotFoundError(f'no config.json in {path}')
    return AutoModel.from_pretrained(path, local_files_only=True).eval()


class FingerFM(nn.Module):
    def __init__(self, encoder, identity_head=None, pad_head=None, pad_block=6):
        """identity_head, pad_head: files with a state dict, or None. pad_block: block whose patch tokens the PAD head reads."""
        super().__init__()
        self.encoder, self.pad_block = load_encoder(encoder), pad_block
        self.identity, self.pad = IdentityHead(self.encoder.config.hidden_size), PADHead(2 * self.encoder.config.hidden_size)
        for head, file in ((self.identity, identity_head), (self.pad, pad_head)):
            if file is not None:
                head.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
        self.eval()

    @torch.inference_mode()
    def forward(self, img, valid):
        """img, valid: (B, INPUT, INPUT). Returns the class token, the PAD descriptor, the embedding and the attack score."""
        mean, std = (torch.tensor(v, device=img.device)[None, :, None, None] for v in (MEAN, STD))
        out = self.encoder(pixel_values=(img[:, None].expand(-1, 3, -1, -1) - mean) / std, output_hidden_states=True)
        tokens = self.encoder.norm(out.hidden_states[self.pad_block])[:, 1 + self.encoder.config.num_register_tokens:]
        cls, descriptor = out.last_hidden_state[:, 0], pool(tokens, foreground(img, valid))
        return {'cls': cls, 'descriptor': descriptor, 'embedding': self.identity(cls), 'attack': self.pad(descriptor)}

    def read(self, *paths, ppi=500):
        """The outputs for image files, one row per file."""
        img, valid = map(torch.stack, zip(*(preprocess(load_gray(p), ppi) for p in paths)))
        device = next(self.parameters()).device
        return self(img.to(device), valid.to(device))
