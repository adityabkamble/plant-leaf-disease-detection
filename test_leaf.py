from leaf_analysis import analyse_image, make_sample
def test_healthy_sample():
    r = analyse_image(make_sample('healthy'))
    assert r['label'] == 'Looks healthy' and r['health_score'] >= 70
def test_yellow_sample():
    assert 'Yellowing' in analyse_image(make_sample('yellow'))['label']
def test_spotted_sample():
    assert 'spot' in analyse_image(make_sample('spotted'))['label']
def test_cnn_preprocess_shape():
    from cnn import preprocess
    assert preprocess(make_sample('healthy')).shape == (1, 3, 224, 224)
def test_cnn_topk():
    from cnn import topk
    out = topk([[0.1, 2.0, 0.5]], {'0': 'a', '1': 'b', '2': 'c'})
    assert out[0]['label'] == 'b' and out[0]['confidence'] > 0.5
