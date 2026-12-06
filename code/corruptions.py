"""Frozen corruption suite for P9. Input: uint8 grayscale array HxW (already frontal CXR, native resolution BEFORE model resizing).
Order within a family is fixed; families are applied in isolation. Randomness is seeded per (image_id, family, severity) so every model sees identical corrupted pixels.
10 families x 3 severities. Output uint8, clipped to [0,255]."""
import io, zlib, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, convolve, zoom
SEV = (1, 2, 3)
def _rng(image_id, family, sev): return np.random.default_rng(zlib.crc32(f"{image_id}|{family}|{sev}".encode()))
def _u8(x): return np.clip(np.rint(x), 0, 255).astype(np.uint8)
def gaussian_noise(a, sev, rng): return _u8(a + rng.normal(0, (6, 12, 20)[sev-1], a.shape))
def speckle_noise(a, sev, rng): return _u8(a * (1 + rng.normal(0, (.08, .16, .26)[sev-1], a.shape)))
def poisson_noise(a, sev, rng):
    lam = (40., 20., 10.)[sev-1]; return _u8(rng.poisson(a / 255. * lam) / lam * 255.)
def gaussian_blur(a, sev, rng): return _u8(gaussian_filter(a.astype(float), (1.0, 2.0, 3.5)[sev-1]))
def motion_blur(a, sev, rng):
    k = (5, 9, 15)[sev-1]; ker = np.zeros((k, k)); ker[k//2, :] = 1; ker /= k; return _u8(convolve(a.astype(float), ker, mode="nearest"))
def jpeg(a, sev, rng):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=(40, 20, 8)[sev-1]); return np.array(Image.open(b))
def contrast(a, sev, rng): m = a.mean(); return _u8((a - m) * (.7, .5, .3)[sev-1] + m)
def brightness(a, sev, rng): return _u8(a.astype(float) + (30., 50., 75.)[sev-1])
def gamma(a, sev, rng): return _u8(255. * (a / 255.) ** (1.6, 2.2, 3.0)[sev-1])
def down_res(a, sev, rng):
    f = (.5, .35, .2)[sev-1]; s = zoom(a.astype(float), f, order=1); return _u8(zoom(s, (a.shape[0]/s.shape[0], a.shape[1]/s.shape[1]), order=1))
def sharpen(a, sev, rng):
    x = a.astype(float); return _u8(x + (1.0, 2.0, 3.5)[sev-1] * (x - gaussian_filter(x, 2.0)))
FAMILIES = {f.__name__: f for f in (gaussian_noise, speckle_noise, gaussian_blur, motion_blur, jpeg, contrast, brightness, gamma, down_res, sharpen)}
# poisson_noise defined but excluded (10-family cap); kept for sensitivity only
def apply(a, family, sev, image_id):
    assert a.dtype == np.uint8 and a.ndim == 2 and sev in SEV
    out = FAMILIES[family](a, sev, _rng(image_id, family, sev)); assert out.shape == a.shape and out.dtype == np.uint8; return out
def suite_hash():
    import inspect, hashlib; return hashlib.sha256(inspect.getsource(__import__(__name__, fromlist=["x"])).encode()).hexdigest()[:16]
