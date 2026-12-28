from leaf_analysis import analyse_image, make_sample
def test_healthy_sample():
    r = analyse_image(make_sample('healthy'))
    assert r['label'] == 'Looks healthy' and r['health_score'] >= 70
def test_yellow_sample():
    assert 'Yellowing' in analyse_image(make_sample('yellow'))['label']
def test_spotted_sample():
    assert 'spot' in analyse_image(make_sample('spotted'))['label']
