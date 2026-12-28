"""Leaf colour analysis baseline.

This is a transparent heuristic baseline, NOT a trained diagnosis model:
it measures green / yellow / brown / dark pixel shares and maps them to a
health label with advice. The trained CNN path lives in train.py
(MobileNetV2 transfer learning on PlantVillage); when a trained model
file is present the app can use it instead.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def analyse_image(image):
    img = image.convert("RGB").resize((256, 256))
    px = np.asarray(img).astype(int)
    r, g, b = px[:, :, 0], px[:, :, 1], px[:, :, 2]
    green = (g > r + 15) & (g > b + 15) & (g > 60)
    yellow = (r > 140) & (g > 120) & (b < 110)
    brown = (r > 80) & (r > g + 20) & (g > b) & (r < 190)
    dark = (r < 60) & (g < 60) & (b < 60)
    total = px.shape[0] * px.shape[1]
    shares = {"green": float(green.mean()), "yellow": float(yellow.mean()),
              "brown": float(brown.mean()), "dark": float(dark.mean())}
    leaf = shares["green"] + shares["yellow"] + shares["brown"]
    health = round(100 * shares["green"] / leaf) if leaf > 0.05 else 0
    if leaf <= 0.05:
        label, advice = "No leaf detected", ["Use a close-up photo of a single leaf on a plain background."]
    elif shares["brown"] + shares["dark"] > 0.18:
        label = "Possible leaf spot / necrosis"
        advice = ["Remove badly affected leaves", "Avoid wetting foliage", "Check for fungal leaf-spot and consult a local agronomist"]
    elif shares["yellow"] > 0.22:
        label = "Yellowing (chlorosis)"
        advice = ["Check watering and drainage", "Possible nitrogen deficiency", "Inspect underside for pests"]
    elif health >= 70:
        label = "Looks healthy"
        advice = ["Keep current watering and light", "Monitor weekly for spots"]
    else:
        label = "Stressed leaf"
        advice = ["Check water, light and nutrients", "Photograph again in a few days to track change"]
    return {"label": label, "health_score": health, "shares": shares, "advice": advice}


def make_sample(kind):
    """Synthetic sample leaf images for the demo and tests."""
    img = Image.new("RGB", (256, 256), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    base = {"healthy": (40, 140, 50), "yellow": (190, 180, 60), "spotted": (50, 130, 55)}[kind]
    draw.ellipse([30, 60, 226, 200], fill=base)
    draw.line([30, 130, 226, 130], fill=(30, 90, 35), width=4)
    if kind == "spotted":
        for x, y in [(80, 100), (130, 150), (170, 95), (105, 165), (190, 145), (65, 150)]:
            draw.ellipse([x - 18, y - 14, x + 18, y + 14], fill=(130, 80, 35))
    return img

_orig_analyse = analyse_image


def analyse_image(image):  # noqa: F811 - thresholds relative to leaf area
    result = _orig_analyse(image)
    s = result['shares']
    leaf = s['green'] + s['yellow'] + s['brown']
    if leaf > 0.05 and (s['brown'] + s['dark']) / leaf > 0.12:
        result['label'] = 'Possible leaf spot / necrosis'
        result['advice'] = ['Remove badly affected leaves', 'Avoid wetting foliage', 'Check for fungal leaf-spot and consult a local agronomist']
    elif leaf > 0.05 and s['yellow'] / leaf > 0.35:
        result['label'] = 'Yellowing (chlorosis)'
    return result
