import os
FILES = {}
FILES['app.py'] = r'''
import streamlit as st
from PIL import Image
from leaf_analysis import analyse_image, make_sample
st.set_page_config(page_title='Plant Leaf Disease Detection', page_icon='🌿')
st.title('🌿 Plant Leaf Disease Detection')
st.caption('Upload a leaf photo. The live demo uses a transparent colour-analysis baseline; train.py provides the MobileNetV2 CNN pipeline for PlantVillage.')
st.warning('Baseline demo, not a medical/agricultural diagnosis. Confirm with a local agronomist.')
kind = st.selectbox('Try a sample leaf', ['Upload my photo', 'healthy', 'yellow', 'spotted'])
image = None
if kind == 'Upload my photo':
    up = st.file_uploader('Leaf image', type=['jpg', 'jpeg', 'png'])
    if up:
        image = Image.open(up)
else:
    image = make_sample(kind)
if image is not None:
    st.image(image, caption='Leaf image', width=320)
    result = analyse_image(image)
    st.metric('Health score', str(result['health_score']) + ' / 100')
    st.subheader(result['label'])
    st.write('Colour shares:', {k: round(v, 3) for k, v in result['shares'].items()})
    st.subheader('Suggested next steps')
    for step in result['advice']:
        st.write('-', step)
'''
FILES['train.py'] = r'''
# MobileNetV2 transfer learning on PlantVillage-style folders:
#   data/train/<class>/*.jpg  data/val/<class>/*.jpg
# Usage: pip install tensorflow && python train.py data
import sys
import tensorflow as tf
def main(root='data'):
    train = tf.keras.utils.image_dataset_from_directory(root + '/train', image_size=(224, 224), batch_size=32)
    val = tf.keras.utils.image_dataset_from_directory(root + '/val', image_size=(224, 224), batch_size=32)
    names = train.class_names
    base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
    base.trainable = False
    model = tf.keras.Sequential([
        tf.keras.layers.Rescaling(1.0 / 255),
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.1),
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(len(names), activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(train, validation_data=val, epochs=10)
    print('Classes:', names)
    print('Validation:', model.evaluate(val))
    model.save('plant_model.keras')
if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'data')
'''
FILES['requirements.txt'] = 'streamlit>=1.40\nnumpy\nPillow\n'
FILES['test_leaf.py'] = r'''
from leaf_analysis import analyse_image, make_sample
def test_healthy_sample():
    r = analyse_image(make_sample('healthy'))
    assert r['label'] == 'Looks healthy' and r['health_score'] >= 70
def test_yellow_sample():
    assert 'Yellowing' in analyse_image(make_sample('yellow'))['label']
def test_spotted_sample():
    assert 'spot' in analyse_image(make_sample('spotted'))['label']
'''
FILES['.github/workflows/ci.yml'] = r'''
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install pytest numpy Pillow
      - run: python -m py_compile app.py leaf_analysis.py train.py
      - run: python -m pytest test_leaf.py -q
'''
FILES['README.md'] = r'''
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
'''
for path, content in FILES.items():
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    open(path, 'w').write(content.lstrip('\n'))
print('wrote', list(FILES))
