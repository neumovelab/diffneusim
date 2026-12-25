"""Make a skin picture for the dressed person of the realistic look (`skin_picture`, `--skin-picture`) from a photographed or painted one:

    PYTHONPATH=. uv run --no-project --with numpy,scipy,pillow python tools/humanskin/skin_picture.py young_lightskinned_male_diffuse.png skin.webp [R G B]

The person's own skin is computed (make_human.py). A picture of yours takes its place if it is laid out for MakeHuman's base mesh, as the skins of
the MakeHuman system assets pack are (CC0; NOTICE gives the address) and those its users share, each under its own licence. Such pictures carry the
light they were taken in, which the renderer would light once more; `even` takes it out. R G B is the reflectance the bare skin gets in the median
(linear, 0 to 1), by default that of the package's own skin."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter

from diffneusim.viz import person, skin as S


def shown(surface: S.HumanSurface, width: int, height: int) -> np.ndarray:
    """(H, W): where the picture lies on skin that the clothes leave bare."""
    page = Image.new("L", (width, height))
    draw = ImageDraw.Draw(page)
    for q in surface.quads_uv[~surface.hidden]:
        draw.polygon([(u * width, (1 - v) * height) for u, v in surface.uv[q]], fill=255)
    return np.array(page.filter(ImageFilter.MaxFilter(17))) > 0


def even(photo: np.ndarray, bare: np.ndarray, surface: S.HumanSurface, reflectance) -> np.ndarray:
    """A skin picture (H, W, 3) without the light it was taken in: shadows round the eyes, under the jaw and down the sides of the limbs are taken out of
    its brightness, reds and yellows come closer together, and the median of the bare skin becomes `reflectance`."""
    c = np.maximum(photo / 255.0, 1e-3)
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    bright = np.log(c @ [0.2126, 0.7152, 0.0722])
    tint = np.log(c) - bright[..., None]
    wide = lambda f, s: gaussian_filter(np.where(bare, f, 0.0), s) / np.maximum(gaussian_filter(bare.astype(float), s), 1e-3)
    h, w = bare.shape
    at = np.zeros(len(surface.uv), int)
    at[surface.quads_uv.ravel()] = surface.quads.ravel()
    used = np.unique(surface.quads_uv)
    v, u = (np.mgrid[:h // 4, :w // 4] + 0.5) / [[[h // 4]], [[w // 4]]]
    P = LinearNDInterpolator(surface.uv[used], surface.x[at[used]])(u, 1.0 - v)      # which point of the body a pixel shows
    large = lambda f: np.array(Image.fromarray(f.astype(np.float32)).resize((w, h), Image.BILINEAR))
    near = np.min([np.linalg.norm(P - lids.mean(axis=(0, 1)), axis=2) for lids in surface.lids], axis=0)
    eye = large(np.exp(-(np.nan_to_num(near, nan=1.0) / 0.024) ** 2))
    brow = np.nan_to_num(np.linalg.norm((P - [0.150, 0.0, 0.816]) / [0.040, 0.052, 0.024], axis=2), nan=9.0)       # its brows and the shade between them go: hairs are drawn there
    brow = large(np.exp(-brow ** 4))
    mid = np.median(bright[bare])
    bright = bright - 0.75 * (wide(bright, h / 40) - mid)
    bright = bright - 0.85 * eye * (wide(bright, h / 170) - mid)
    bright = bright - 0.92 * brow * (wide(bright, h / 500) - mid)
    middle = np.median(tint[bare], axis=0)
    c = np.exp(bright[..., None] + middle + ((0.55 - 0.25 * eye) * (1.0 - 0.85 * brow))[..., None] * (tint - middle))
    c = np.clip(c * reflectance / np.median(c[bare], axis=0), 0.0, 1.0)
    out = np.rint(255 * np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)).astype(np.uint8)
    out[~bare] = np.median(out[bare], axis=0)                            # under the clothes nothing is kept
    return out


def main(photo: str, out: str, *reflectance: str) -> None:
    assert len(reflectance) in (0, 3), f"a reflectance is three numbers: {reflectance}"
    to = np.array([float(x) for x in reflectance]) if reflectance else person.REFLECT
    assert (to > 0).all() and (to < 1).all(), f"a reflectance lies between 0 and 1: {to}"
    im, surface = Image.open(photo).convert("RGB"), S.human()
    done = Image.fromarray(even(np.array(im), shown(surface, *im.size), surface, to))
    done.resize((min(2048, im.width), min(2048, im.height)), Image.LANCZOS).save(out, quality=90)
    print(f"{out}: {Path(out).stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main(*sys.argv[1:])
