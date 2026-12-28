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
