import numpy as np
from PIL import Image
from scipy.fft import irfft2, next_fast_len, rfft2
from skimage.color import rgb2lab
from skimage.feature import local_binary_pattern
from skimage.filters import gabor_kernel

from config import ROOT

FACETS = {"color": "配色", "pattern": "图案 / 纹理", "appearance": "综合外观"}
_SIZE = 64
_y, _x = np.mgrid[-1:1:64j, -1:1:64j]
_CENTER = np.exp(-1.5 * (_x**2 + _y**2))
_KERNELS = [
    component.astype("f")
    for f in (.17, .29)
    for theta in np.arange(4) * np.pi / 4
    for kernel in [gabor_kernel(f, theta=theta, sigma_x=2.5, sigma_y=2.5)]
    for component in (kernel.real, kernel.imag)
]
_KERNEL_SHAPE = tuple(max(item.shape[axis] for item in _KERNELS) for axis in (0, 1))
_FFT_SHAPE = tuple(next_fast_len(_SIZE + 2 * (size - 1)) for size in _KERNEL_SHAPE)
_KERNEL_SPECTRA = rfft2(np.stack([
    np.pad(item, tuple(((size - length) // 2,) * 2 for size, length in zip(_KERNEL_SHAPE, item.shape)))
    for item in _KERNELS
]), s=_FFT_SHAPE)


def normalized(values):
    values = np.asarray(values, dtype=np.float32)
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(lengths, 1e-12)


def _hellinger(hist):
    return np.sqrt(hist / max(hist.sum(), 1e-12))


def _foreground_weights(tile):
    lab = rgb2lab(np.asarray(tile.convert("RGB")))
    border = np.concatenate((lab[0], lab[-1], lab[1:-1, 0], lab[1:-1, -1]))
    color = np.median(border, axis=0)
    border_distance = np.linalg.norm(border - color, axis=1)
    threshold = max(10., float(np.percentile(border_distance, 75)) + 2.)
    foreground = np.linalg.norm(lab - color, axis=-1) > threshold
    return _CENTER * foreground if .12 < np.mean(foreground) < .90 else _CENTER


def _color(hsv, weights):
    hue, saturation, value = hsv.transpose(2, 0, 1).astype(np.int32)
    chromatic = saturation >= 32
    bins = 8 + (hue * 12 // 256) * 12 + (saturation * 3 // 256) * 4 + value * 4 // 256
    bins = np.where(chromatic, bins, value * 8 // 256)
    return _hellinger(np.bincount(bins.ravel(), weights=weights.ravel(), minlength=152))


def _pattern(gray):
    lbp = local_binary_pattern(gray, 8, 1, method="uniform").astype(np.int32)
    hist = _hellinger(np.bincount(lbp[1:-1, 1:-1].ravel(), minlength=10))
    pixels = gray.astype(np.float32) / 255
    pixels = (pixels - pixels.mean()) / max(.05, pixels.std())
    # Symmetric padding keeps the former reflect boundary condition.
    padded = np.pad(pixels, tuple((size // 2,) * 2 for size in _KERNEL_SHAPE), mode="symmetric")
    filtered = irfft2(_KERNEL_SPECTRA * rfft2(padded, s=_FFT_SHAPE), s=_FFT_SHAPE)
    y, x = (size - 1 for size in _KERNEL_SHAPE)
    filtered = filtered[:, y:y + _SIZE, x:x + _SIZE]
    energy = np.hypot(filtered[::2], filtered[1::2])
    energies = np.column_stack((energy.mean(axis=(1, 2)), energy.std(axis=(1, 2)))).ravel()
    return normalized(np.concatenate((hist, normalized(energies))))


def describe(image, facet, foreground=True):
    tile = image.resize((_SIZE, _SIZE), Image.Resampling.BILINEAR)
    if facet == "color":
        weights = _foreground_weights(tile) if foreground else _CENTER
        return _color(np.asarray(tile.convert("HSV")), weights).astype(np.float32)
    if facet == "pattern":
        return _pattern(np.asarray(tile.convert("L")))
    raise ValueError(f"缺少手工特征实现：{facet}")


HSV, HUE_VALUE = "HSV Hellinger", "Hue–value Hellinger"
LBP_GABOR, LBP = "LBP + Gabor", "LBP histogram"
DINO = "DINOv2 raw cosine"


def attribute_vector(values, representation):
    values = np.asarray(values, dtype=np.float32)
    if representation == HUE_VALUE:
        chromatic = values[..., 8:].reshape(*values.shape[:-1], 12, 3, 4)
        grouped = np.sqrt(np.square(chromatic).sum(axis=-2)).reshape(*values.shape[:-1], 48)
        return normalized(np.concatenate((values[..., :8], grouped), axis=-1))
    if representation == LBP:
        return normalized(values[..., :10])
    return values


def crop(image, box):
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
        raise ValueError("参考框必须位于图片内，采用原始像素 xyxy 坐标")
    return image.crop(box)


class DinoFeatures:
    def __init__(self, settings, source, device):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = device
        if (ROOT / source).is_dir():
            source = str((ROOT / source).resolve())
        self.processor = AutoImageProcessor.from_pretrained(source, cache_dir=settings.model_cache)
        self.model = AutoModel.from_pretrained(source, cache_dir=settings.model_cache).eval().to(device)

    def encode(self, images):
        batch = self.processor(images=images, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            encoded = self.model(**batch).last_hidden_state
            pooled = self.torch.cat((encoded[:, 0], encoded[:, 1:].mean(dim=1)), dim=1)
        return normalized(pooled.float().cpu().numpy())
