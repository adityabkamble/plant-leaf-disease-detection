"""Real trained CNN inference via a public ONNX MobileNetV2 model.

Model: onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX
(original: linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification,
38 PlantVillage classes). Weights are downloaded from Hugging Face on
first use and cached in /tmp; they are not committed to this repo.
This is a pre-trained community model, not trained by the author -
see README for attribution and limits. train.py is the author's own
training pipeline.
"""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import requests

BASE = "https://huggingface.co/onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX/resolve/main/"
CACHE = os.path.join(tempfile.gettempdir(), "plant_cnn")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_session = None
_labels = None


def preprocess(image):
    img = image.convert("RGB").resize((256, 256))
    left = (256 - 224) // 2
    img = img.crop((left, left, left + 224, left + 224))
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)[None].astype(np.float32)


def topk(logits, labels, k=3):
    logits = np.asarray(logits, dtype=np.float64).ravel()
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    order = probs.argsort()[::-1][:k]
    return [{"label": labels[str(i)], "confidence": float(probs[i])} for i in order]


def _download(name):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, os.path.basename(name))
    if not os.path.exists(path):
        response = requests.get(BASE + name, timeout=60)
        response.raise_for_status()
        open(path, "wb").write(response.content)
    return path


def predict(image):
    global _session, _labels
    if _session is None:
        import onnxruntime as ort
        _session = ort.InferenceSession(_download("onnx/model.onnx"), providers=["CPUExecutionProvider"])
        _labels = json.load(open(_download("config.json")))["id2label"]
    name = _session.get_inputs()[0].name
    logits = _session.run(None, {name: preprocess(image)})[0]
    return topk(logits, _labels)
