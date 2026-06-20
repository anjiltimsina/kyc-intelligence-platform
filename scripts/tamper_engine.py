import random 
import numpy as np
from PIL import Image , ImageDraw , ImageFont , ImageFilter
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(BASE_DIR, "..", "data", "fonts")

def tamper_text_replacement(img : Image.Image) ->Image.Image:
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size

    # Target a random field region (avoid header and footer bands)
    x1 = random.randint(160, 300)
    y1 = random.randint(100, h - 120)
    x2 = x1 + random.randint(120, 200)
    y2 = y1 + 22

    # Overpaint
    bg_color = img.getpixel((x1 - 5, y1 + 5))
    draw.rectangle([x1, y1, x2, y2], fill=bg_color)
    # Write replacement text — slightly wrong font size creates artifact
    try:
        font = ImageFont.truetype(
            os.path.join(FONT_DIR, "LiberationSans-Regular.ttf"),
            random.choice([17, 19])  # intentionally off from base 18
        )
    except Exception:
        font = ImageFont.load_default()

    fake_values = [
        "01/01/1990", "Kumar Sharma", "15/08/1985",
        "Priya Thapa", "123456789", "Kathmandu"
    ]
    draw.text((x1 + 2, y1), random.choice(fake_values), font=font, fill="#111111")

    return img

def tamper_region_splice(img: Image.Image) -> Image.Image:
    """
    Copy a patch from one location and paste it elsewhere —
    simulates photo substitution or region copy-paste.
    """
    img = img.copy()
    w, h = img.size

    # Source patch
    sx = random.randint(20, w // 2 - 60)
    sy = random.randint(80, h - 100)
    patch_w = random.randint(60, 110)
    patch_h = random.randint(30, 55)
    patch = img.crop((sx, sy, sx + patch_w, sy + patch_h))

    # Destination — different region
    dx = random.randint(w // 2, w - patch_w - 20)
    dy = random.randint(80, h - patch_h - 60)
    img.paste(patch, (dx, dy))

    return img

def tamper_jpeg_recompression(img: Image.Image) -> Image.Image:
    """
    Save at low quality and reload — creates compression
    artifacts that differ from the surrounding document,
    a classic forensic signal.
    """
    import io
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=random.randint(30, 55))
    buffer.seek(0)
    return Image.open(buffer).copy()

def apply_random_tamper(img: Image.Image) -> Image.Image:
    """Pick 1-2 tamper methods at random."""
    methods = [
        tamper_text_replacement,
        tamper_region_splice,
        tamper_recompression := tamper_jpeg_recompression,
    ]
    chosen = random.sample(methods, k=random.randint(1, 2))
    for method in chosen:
        img = method(img)
    return img