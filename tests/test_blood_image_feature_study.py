import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from blood_image_feature_study import load_originals, glcm, lbp, gabor, haar, evaluate


def test_original_binary_cohort_and_feature_dimensions():
    images,y,meta=load_originals()
    assert images.shape==(294,128,128,3)
    assert int(y.sum())==88
    assert len(meta.sha256.unique())==294
    assert set(meta['class'])=={'NEUTROPHIL','EOSINOPHIL'}
    im=images[0]
    assert [len(f(im)) for f in (glcm,lbp,gabor,haar)]==[20,10,16,30]


def test_confusion_and_derived_metrics():
    out=evaluate(np.array([0,0,1,1]),np.array([.1,.6,.7,.2]))
    assert [out[k] for k in ('tn','fp','fn','tp')]==[1,1,1,1]
    assert out['accuracy']==.5
    assert out['sensitivity']==out['specificity']==.5
    assert out['informedness']==out['markedness']==0
