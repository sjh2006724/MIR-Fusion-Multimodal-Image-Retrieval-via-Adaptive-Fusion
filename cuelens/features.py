import numpy as np
from PIL import Image
from scipy.ndimage import convolve
from skimage.feature import local_binary_pattern
from skimage.filters import gabor_kernel

FACETS = {"color": "配色", "pattern": "图案 / 纹理", "appearance": "综合外观"}
_SIZE = 64
_y, _x = np.mgrid[-1:1:64j, -1:1:64j]
_CENTER = np.exp(-1.5 * (_x**2 + _y**2))
_KERNELS = [
    (kernel.real.astype("f"), kernel.imag.astype("f"))
    for f in (.17, .29)
    for theta in np.arange(4) * np.pi / 4
    for kernel in [gabor_kernel(f, theta=theta, sigma_x=2.5, sigma_y=2.5)]
]


def normalized(values):
    values = np.asarray(values, dtype=np.float32)
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(lengths, 1e-12)


def _hellinger(hist):
    return np.sqrt(hist / max(hist.sum(), 1e-12))


def _color(hsv):
    hue, saturation, value = hsv.transpose(2, 0, 1).astype(np.int32)
    chromatic = saturation >= 32
    bins = 8 + (hue * 12 // 256) * 12 + (saturation * 3 // 256) * 4 + value * 4 // 256
    bins = np.where(chromatic, bins, value * 8 // 256)
    return _hellinger(np.bincount(bins.ravel(), weights=_CENTER.ravel(), minlength=152))


def _pattern(gray):
    lbp = local_binary_pattern(gray, 8, 1, method="uniform").astype(np.int32)
    hist = _hellinger(np.bincount(lbp[1:-1, 1:-1].ravel(), minlength=10))
    pixels = gray.astype(np.float32) / 255
    pixels = (pixels - pixels.mean()) / max(.05, pixels.std())
    energies = []
    for real, imag in _KERNELS:
        energy = np.hypot(convolve(pixels, real), convolve(pixels, imag))
        energies.extend((energy.mean(), energy.std()))
    return normalized(np.concatenate((hist, normalized(energies))))


def describe(image, facet):
    tile = image.resize((_SIZE, _SIZE), Image.Resampling.BILINEAR)
    if facet == "color":
        return _color(np.asarray(tile.convert("HSV"))).astype(np.float32)
    if facet == "pattern":
        return _pattern(np.asarray(tile.convert("L")))
    raise ValueError(f"缺少手工特征实现：{facet}")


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
        self.processor = AutoImageProcessor.from_pretrained(source, cache_dir=settings.model_cache)
        self.model = AutoModel.from_pretrained(source, cache_dir=settings.model_cache).eval().to(device)

    def encode(self, images):
        batch = self.processor(images=images, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            encoded = self.model(**batch).last_hidden_state
            pooled = self.torch.cat((encoded[:, 0], encoded[:, 1:].mean(dim=1)), dim=1)
        return normalized(pooled.float().cpu().numpy())
