"""
tamper_data_gen.py
-------------------
Generates a SYNTHETIC dataset simulating the "sticker pasted over a
legitimate QR code" physical attack, since no public dataset of real
tampered QR photos exists. This is a proof-of-concept evaluation set, not
a substitute for real-world data -- see dl/vlm/README.md for the honest
caveats before citing any numbers from this in the paper.

Two classes:
  clean    -- a normal QR code, optionally with mild photographic noise
              (rotation, JPEG compression, brightness jitter) so the model
              can't just key on "any imperfection = tampered".
  tampered -- a QR code with a patch of a DIFFERENT QR code pasted onto it
              (rounded-rectangle or circular "sticker"), with a drop
              shadow and slight rotation to mimic a physically-applied
              sticker photographed at an angle.

Usage:
    python3 dl/vlm/tamper_data_gen.py --n_per_class 100
"""

import os
import json
import random
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import qrcode

OUT_DIR = os.path.join(os.path.dirname(__file__), "tamper_dataset")

SAMPLE_URLS_CLEAN = [
    "https://www.google.com", "https://github.com/anthropics",
    "https://en.wikipedia.org/wiki/QR_code", "https://www.apple.com",
    "https://www.wikipedia.org", "https://www.microsoft.com",
    "https://www.amazon.com", "https://www.nytimes.com",
]
SAMPLE_URLS_MALICIOUS = [
    "http://secure-paypal-login.account-verify.xyz/webscr",
    "http://192.168.5.23/login.php?user=reset",
    "http://amaz0n-security-check.tk/verify",
    "http://apple-id-locked.support-case.info/unlock",
    "http://bit.ly/3xAbCd99",
    "http://bank-secure-update.ml/confirm",
]


def make_qr(data: str, box_size=10, border=4) -> Image.Image:
    qr = qrcode.QRCode(box_size=box_size, border=border)
    qr.add_data(data)
    qr.make(fit=True)
    return qr.make_image(fill_color="black", back_color="white").convert("RGB")


def add_photo_noise(img: Image.Image, rng: random.Random) -> Image.Image:
    """Mild realism noise so 'clean' isn't trivially pixel-perfect."""
    angle = rng.uniform(-4, 4)
    img = img.rotate(angle, expand=True, fillcolor="white")
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.9, 1.1))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.9, 1.1))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0, 0.6)))
    return img


def make_sticker_patch(size: int, malicious_data: str, shape: str, rng: random.Random) -> Image.Image:
    """A patch of a different QR code, cut into a sticker-like shape with a border/shadow."""
    patch_qr = make_qr(malicious_data, box_size=4, border=1).resize((size, size))

    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    if shape == "circle":
        draw.ellipse([0, 0, size, size], fill=255)
    else:
        draw.rounded_rectangle([0, 0, size, size], radius=size // 8, fill=255)

    sticker = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sticker.paste(patch_qr, (0, 0), mask)

    # subtle border to look like a printed sticker edge
    border_draw = ImageDraw.Draw(sticker)
    if shape == "circle":
        border_draw.ellipse([0, 0, size - 1, size - 1], outline=(120, 120, 120, 200), width=2)
    else:
        border_draw.rounded_rectangle([0, 0, size - 1, size - 1], radius=size // 8,
                                       outline=(120, 120, 120, 200), width=2)
    return sticker


def make_tampered(base_data: str, malicious_data: str, rng: random.Random) -> Image.Image:
    base = make_qr(base_data, box_size=10, border=4)
    w, h = base.size

    shape = rng.choice(["circle", "rounded_rect"])
    patch_size = int(min(w, h) * rng.uniform(0.28, 0.42))
    sticker = make_sticker_patch(patch_size, malicious_data, shape, rng)
    sticker = sticker.rotate(rng.uniform(-12, 12), expand=True)

    # drop shadow for physical-sticker realism
    shadow = Image.new("RGBA", sticker.size, (0, 0, 0, 0))
    shadow_alpha = sticker.split()[-1].point(lambda a: 90 if a > 0 else 0)
    shadow.putalpha(shadow_alpha)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=4))

    base_rgba = base.convert("RGBA")
    # place patch somewhere covering a meaningful part of the code, biased
    # toward covering a finder pattern corner (a realistic attacker choice:
    # covering the center is more likely to break scannability entirely)
    max_x, max_y = w - sticker.width, h - sticker.height
    region = rng.choice(["corner", "center"])
    if region == "corner":
        corner = rng.choice([(0, 0), (max_x, 0), (0, max_y), (max_x, max_y)])
        jitter = int(min(w, h) * 0.05)
        px = max(0, min(max_x, corner[0] + rng.randint(-jitter, jitter)))
        py = max(0, min(max_y, corner[1] + rng.randint(-jitter, jitter)))
    else:
        px = rng.randint(0, max(max_x, 0))
        py = rng.randint(0, max(max_y, 0))

    base_rgba.alpha_composite(shadow, (px + 3, py + 3))
    base_rgba.alpha_composite(sticker, (px, py))
    return base_rgba.convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_class", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "images"), exist_ok=True)

    records = []
    all_urls = SAMPLE_URLS_CLEAN + SAMPLE_URLS_MALICIOUS

    for i in range(args.n_per_class):
        base_url = rng.choice(all_urls)
        img = make_qr(base_url)
        if rng.random() < 0.6:  # majority get mild realism noise, some stay pixel-perfect
            img = add_photo_noise(img, rng)
        fname = f"clean_{i:04d}.png"
        img.convert("RGB").save(os.path.join(OUT_DIR, "images", fname))
        records.append({"file": fname, "label": "clean", "base_url": base_url})

    for i in range(args.n_per_class):
        base_url = rng.choice(all_urls)
        malicious_url = rng.choice(SAMPLE_URLS_MALICIOUS)
        img = make_tampered(base_url, malicious_url, rng)
        if rng.random() < 0.5:
            img = add_photo_noise(img, rng)
        fname = f"tampered_{i:04d}.png"
        img.convert("RGB").save(os.path.join(OUT_DIR, "images", fname))
        records.append({"file": fname, "label": "tampered", "base_url": base_url,
                         "malicious_url": malicious_url})

    with open(os.path.join(OUT_DIR, "labels.json"), "w") as f:
        json.dump(records, f, indent=2)

    print(f"Generated {len(records)} images -> {OUT_DIR}")
    print(f"  clean: {args.n_per_class}, tampered: {args.n_per_class}")


if __name__ == "__main__":
    main()
