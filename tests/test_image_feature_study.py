import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from image_feature_study import (features, glcm_features, lbp_features,
                                 gabor_features, haar_features)


def test_handcrafted_feature_shapes_and_finiteness():
    image=np.arange(8*8*3,dtype=np.uint8).reshape(8,8,3)
    expected={glcm_features:20,lbp_features:10,gabor_features:16,haar_features:21}
    for fn,size in expected.items():
        vector=fn(image)
        assert vector.shape==(size,)
        assert np.isfinite(vector).all()
    assert features('GLCM + LBP',np.stack([image,image])).shape==(2,30)


def test_lbp_histogram_is_normalized():
    image=np.zeros((8,8,3),dtype=np.uint8)
    hist=lbp_features(image)
    np.testing.assert_allclose(hist.sum(),1)


def test_rgb_baseline_keeps_three_channels():
    image=np.zeros((2,8,8,3),dtype=np.uint8)
    assert features('Raw RGB',image).shape==(2,192)
