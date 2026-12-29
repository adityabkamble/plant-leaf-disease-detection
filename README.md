# Plant Leaf Disease Detection

Upload a leaf photo for top-3 disease predictions from a pre-trained MobileNetV2 CNN served via ONNX, shown beside a transparent colour-analysis baseline.

## Live demo
https://adityabkamble-plant-leaf.streamlit.app/

![Live app](https://image.thum.io/get/width/900/https://adityabkamble-plant-leaf.streamlit.app/)

## Honest scope
- The live CNN is a public pre-trained MobileNetV2 model (`onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX`, original `linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`), downloaded from Hugging Face on first use and cached. It covers 38 PlantVillage classes and was **not trained by the author**.
- No held-out accuracy/F1 figure is published in this repository, so **no measured accuracy is claimed**.
- The colour baseline (`leaf_analysis.py`: green/yellow/brown/dark pixel shares) is a heuristic, not a diagnosis.
- This is an educational screening demo and must not replace an agronomist. Synthetic sample leaves are out-of-distribution for the CNN; use a real close-up leaf photo.
- `train.py` is the author's own MobileNetV2 transfer-learning pipeline for PlantVillage-style class folders; `metrics.py` contains evaluation helpers.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Train CNN
Download PlantVillage, arrange `data/train/<class>` and `data/val/<class>`, then:
```bash
pip install tensorflow
python train.py data
```

## Architecture
`leaf photo -> Streamlit upload -> ONNX MobileNetV2 inference (38 classes, top-3) + colour baseline -> health label and next steps`

## Tests
5 pytest tests in `test_leaf.py` (synthetic healthy/yellow/spotted leaves and metrics helpers), run in CI.

## Limitations
Predictions are limited to the 38 PlantVillage-style classes and may not generalise to field photos, different lighting/backgrounds or unseen diseases. Accuracy claims require training and evaluating on held-out data.
