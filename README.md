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
