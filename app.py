import streamlit as st
from PIL import Image
from leaf_analysis import analyse_image, make_sample
st.set_page_config(page_title='Plant Leaf Disease Detection', page_icon='🌿')
st.title('🌿 Plant Leaf Disease Detection')
st.caption('Upload a leaf photo. A real pre-trained MobileNetV2 CNN (ONNX, 38 PlantVillage classes) predicts the disease; a colour-analysis baseline is shown alongside.')
st.warning('Demo only, not an agricultural diagnosis. Confirm with a local agronomist.')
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
    st.subheader('CNN prediction (MobileNetV2, ONNX)')
    try:
        from cnn import predict
        with st.spinner('Running CNN (first run downloads weights)...'):
            for item in predict(image):
                st.write(item['label'], round(item['confidence'] * 100, 1), '%')
                st.progress(item['confidence'])
    except Exception as exc:
        st.error('CNN unavailable: ' + str(exc))
    result = analyse_image(image)
    st.subheader('Colour baseline: ' + result['label'])
    st.metric('Health score', str(result['health_score']) + ' / 100')
    st.write('Colour shares:', {k: round(v, 3) for k, v in result['shares'].items()})
    st.subheader('Suggested next steps')
    for step in result['advice']:
        st.write('-', step)
from metrics import DISCLAIMER
st.divider()
st.warning(DISCLAIMER)
st.caption('Metrics: no held-out accuracy/F1 is claimed for this demo until evaluate.py is run on a labelled test set; metrics.py computes accuracy, per-class precision/recall/F1 and confusion counts from true/predicted labels.')
