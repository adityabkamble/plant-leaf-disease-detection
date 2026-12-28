# Plant Leaf Disease Detection

Upload a leaf photo and get a health score, a likely issue label and
next steps. Easy to explain: image -> colour analysis -> health label.

## Honest scope
The live demo uses a transparent colour-analysis baseline
(green/yellow/brown/dark pixel shares in leaf_analysis.py). It is not a
trained diagnosis model and must not replace an agronomist.
`train.py` provides the real CNN path: MobileNetV2 transfer learning
with augmentation on PlantVillage-style class folders, saving
plant_model.keras with validation accuracy printed.

## Run
pip install -r requirements.txt && streamlit run app.py

## Train CNN
Download PlantVillage, arrange data/train/<class> and data/val/<class>,
then: pip install tensorflow && python train.py data

## Tests
python -m pytest test_leaf.py -q  (synthetic healthy/yellow/spotted leaves)

## Limitations
Baseline is sensitive to background and lighting; use a close-up single
leaf. No trained weights are committed because the dataset is large;
accuracy claims require training and evaluating on held-out data.
## CNN update
The live demo now also runs a real pre-trained MobileNetV2 CNN via ONNX Runtime (`cnn.py`), 38 PlantVillage classes, top-3 predictions with confidence. Weights: `onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX` (original `linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`), downloaded from Hugging Face on first use and cached; not committed, and not trained by the author. No accuracy is claimed here - evaluate on held-out data before quoting numbers. `train.py` remains the author's own MobileNetV2 transfer-learning pipeline. Synthetic sample leaves are out-of-distribution for the CNN, so sample predictions may be unreliable; use a real leaf photo.
## Screenshot
![Live app](https://image.thum.io/get/width/900/https://adityabkamble-plant-leaf.streamlit.app/)

## Architecture

`leaf photo → Streamlit upload → ONNX MobileNetV2 inference (38 PlantVillage classes, top-3) when the model file is present, otherwise transparent colour-analysis baseline → label, confidence and next steps`

Note: the "Honest scope" section above predates the ONNX path in `app.py`; the colour baseline remains the fallback when no model file is available.

## Differentiator

Computer vision rather than an LLM app: image preprocessing, transfer learning and ONNX serving, with an interpretable non-ML baseline for comparison.

## Limitations

- No held-out accuracy/F1 figure is published in this repository yet, so no accuracy claim is made.
- The colour baseline is a heuristic, not a diagnosis, and must not replace an agronomist.
- Predictions are limited to the 38 PlantVillage-style classes the model was trained on and may not generalise to field photos.

## Tests

5 pytest tests in `test_leaf.py`, run in CI.
