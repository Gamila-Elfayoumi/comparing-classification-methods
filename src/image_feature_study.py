"""Image feature engineering study on the repository's HAM10000 8x8 RGB data.

GLCM, LBP, Gabor, Haar wavelet, and a supervised CNN embedding are evaluated
on identical lesion-separated held-out splits. SIFT/SURF receive a feasibility
audit because native 8x8 images may not support repeatable local keypoints.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from benchmark import load_dataset
from rbf_mlp_comparison import evaluate, outer_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "image_features"
SEEDS = (11, 23, 37)
METHODS = ("Raw RGB", "GLCM", "LBP", "GLCM + LBP", "Gabor", "Haar wavelet")
OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1))
torch.set_num_threads(1)


def gray8(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def glcm_features(rgb: np.ndarray) -> np.ndarray:
    q = gray8(rgb) // 32
    features = []
    i, j = np.indices((8, 8))
    for dy, dx in OFFSETS:
        a = q[max(0, -dy):8-max(0, dy), max(0, -dx):8-max(0, dx)]
        b = q[max(0, dy):8-max(0, -dy), max(0, dx):8-max(0, -dx)]
        counts = np.zeros((8, 8), dtype=np.float64)
        np.add.at(counts, (a.ravel(), b.ravel()), 1)
        counts += counts.T
        prob = counts / counts.sum()
        mu_i = (i * prob).sum()
        mu_j = (j * prob).sum()
        sd_i = np.sqrt((((i - mu_i) ** 2) * prob).sum())
        sd_j = np.sqrt((((j - mu_j) ** 2) * prob).sum())
        contrast = (((i - j) ** 2) * prob).sum()
        homogeneity = (prob / (1 + (i - j) ** 2)).sum()
        energy = (prob ** 2).sum()
        correlation = (((i - mu_i) * (j - mu_j) * prob).sum()
                       / max(sd_i * sd_j, 1e-12))
        entropy = -(prob[prob > 0] * np.log(prob[prob > 0])).sum()
        features.extend((contrast, homogeneity, energy, correlation, entropy))
    return np.asarray(features, dtype=np.float32)


def lbp_features(rgb: np.ndarray) -> np.ndarray:
    gray = gray8(rgb)
    center = gray[1:-1, 1:-1]
    offsets = ((-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1))
    bits = np.stack([(gray[1+dy:7+dy,1+dx:7+dx] >= center).astype(np.uint8)
                     for dy,dx in offsets], axis=-1)
    transitions = np.count_nonzero(bits != np.roll(bits, 1, axis=-1), axis=-1)
    ones = bits.sum(axis=-1)
    code = np.where(transitions <= 2, ones, 9)
    hist = np.bincount(code.ravel(), minlength=10).astype(np.float32)
    return hist / hist.sum()


def gabor_features(rgb: np.ndarray) -> np.ndarray:
    gray = gray8(rgb).astype(np.float32) / 255
    out = []
    for wavelength in (2.0, 4.0):
        for theta in np.linspace(0, np.pi, 4, endpoint=False):
            kernel = cv2.getGaborKernel((5,5), sigma=2, theta=float(theta),
                                        lambd=wavelength, gamma=0.5, psi=0)
            response = cv2.filter2D(gray, cv2.CV_32F, kernel.astype(np.float32))
            out.extend((response.mean(), response.std()))
    return np.asarray(out, dtype=np.float32)


def haar_features(rgb: np.ndarray) -> np.ndarray:
    arr = gray8(rgb).astype(np.float32) / 255
    bands = []
    for _ in range(2):
        low_row = (arr[:, ::2] + arr[:, 1::2]) / np.sqrt(2)
        high_row = (arr[:, ::2] - arr[:, 1::2]) / np.sqrt(2)
        ll = (low_row[::2] + low_row[1::2]) / np.sqrt(2)
        lh = (low_row[::2] - low_row[1::2]) / np.sqrt(2)
        hl = (high_row[::2] + high_row[1::2]) / np.sqrt(2)
        hh = (high_row[::2] - high_row[1::2]) / np.sqrt(2)
        bands.extend((lh, hl, hh))
        arr = ll
    bands.append(arr)
    return np.asarray([v for band in bands for v in
                       (band.mean(), band.std(), np.mean(band ** 2))], dtype=np.float32)


def features(method: str, images: np.ndarray) -> np.ndarray:
    if method == "Raw RGB":
        return images.reshape(len(images), -1).astype(np.float32) / 255
    extract = {"GLCM": glcm_features, "LBP": lbp_features,
               "Gabor": gabor_features, "Haar wavelet": haar_features}
    if method == "GLCM + LBP":
        return np.stack([np.r_[glcm_features(im), lbp_features(im)] for im in images])
    return np.stack([extract[method](im) for im in images])


class SmallCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, 3, padding=1), torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 32, 3, padding=1), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        self.embed = torch.nn.Sequential(torch.nn.Linear(32,32), torch.nn.ReLU())
        self.head = torch.nn.Linear(32,1)

    def embedding(self, x):
        return self.embed(self.conv(x))

    def forward(self, x):
        return self.head(self.embedding(x)).squeeze(1)


def tensor(images: np.ndarray, mean, sd):
    x = images.astype(np.float32) / 255
    x = (x - mean) / sd
    return torch.from_numpy(np.transpose(x, (0,3,1,2)))


def fit_cnn_embeddings(train_images, test_images, y, groups, seed):
    torch.manual_seed(seed)
    ti, vi = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                                    random_state=seed + 500).split(train_images, y, groups))
    assert set(groups[ti]).isdisjoint(groups[vi])
    mean = (train_images[ti].astype(np.float32)/255).mean(axis=(0,1,2),keepdims=True)
    sd = (train_images[ti].astype(np.float32)/255).std(axis=(0,1,2),keepdims=True)
    sd = np.maximum(sd, 1e-6)
    xt, xv = tensor(train_images[ti],mean,sd), tensor(train_images[vi],mean,sd)
    yt, yv = torch.tensor(y[ti],dtype=torch.float32), y[vi]
    pos_weight = torch.tensor((len(ti)-int(y[ti].sum()))/max(int(y[ti].sum()),1),dtype=torch.float32)
    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_loss, best_epoch, stale = float('inf'), 1, 0
    trace=[]
    for epoch in range(1,31):
        model.train()
        rng=np.random.default_rng(seed+epoch)
        for ix in np.array_split(rng.permutation(len(ti)),max(1,int(np.ceil(len(ti)/64)))):
            optimizer.zero_grad()
            loss=loss_fn(model(xt[ix]),yt[ix])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score=torch.sigmoid(model(xv)).numpy()
        validation_loss=log_loss(yv,score,labels=[0,1])
        trace.append((epoch,float(validation_loss)))
        if validation_loss < best_loss-1e-4:
            best_loss,best_epoch,stale=validation_loss,epoch,0
        else:
            stale+=1
        if stale>=5:break
    # Refit for the selected epoch count on all outer-training records.
    torch.manual_seed(seed)
    mean=(train_images.astype(np.float32)/255).mean(axis=(0,1,2),keepdims=True)
    sd=np.maximum((train_images.astype(np.float32)/255).std(axis=(0,1,2),keepdims=True),1e-6)
    xall=tensor(train_images,mean,sd)
    yall=torch.tensor(y,dtype=torch.float32)
    pos_weight=torch.tensor((len(y)-int(y.sum()))/max(int(y.sum()),1),dtype=torch.float32)
    model=SmallCNN()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for epoch in range(1,best_epoch+1):
        model.train()
        rng=np.random.default_rng(seed+1000+epoch)
        for ix in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/64)))):
            optimizer.zero_grad()
            loss=loss_fn(model(xall[ix]),yall[ix])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        ztrain=model.embedding(xall).numpy()
        ztest=model.embedding(tensor(test_images,mean,sd)).numpy()
    return ztrain,ztest,best_epoch,trace


def fit_score(xtr,xte,ytr):
    scaler=StandardScaler().fit(xtr)
    a,b=scaler.transform(xtr),scaler.transform(xte)
    model=LogisticRegression(max_iter=500,class_weight="balanced",solver="liblinear")
    model.fit(a,ytr)
    return model.predict_proba(b)[:,1]


def save_sample(images,y,metadata):
    # Choose a fixed real melanoma row, not a generated or enhanced lesion.
    index=int(np.flatnonzero(y==1)[0])
    sample=images[index]
    Image.fromarray(sample,'RGB').resize((480,480),Image.Resampling.NEAREST).save(OUT/'rgb_sample_nearest.png')
    (OUT/'rgb_sample_metadata.json').write_text(json.dumps(dict(
        row_index=index,image_id=str(metadata.iloc[index]['image_id']),
        diagnosis=str(metadata.iloc[index]['dx']),native_shape=list(sample.shape),
        display="nearest-neighbor enlargement of original 8x8 RGB values"),indent=2),encoding='utf-8')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    x,y,groups,_=load_dataset("HAM10000")
    images=np.rint(x.reshape(-1,8,8,3)*255).astype(np.uint8)
    metadata=pd.read_csv(ROOT/'data'/'ham'/'HAM10000_metadata.csv')
    save_sample(images,y,metadata)
    runs, predictions, diagnostics, loss_traces=[],[],[],[]
    surf_available=bool(hasattr(cv2,'xfeatures2d') and hasattr(cv2.xfeatures2d,'SURF_create'))
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            tr,te=outer_split(x,y,groups,seed)
            for method in METHODS:
                start=time.process_time()
                ztr,zte=features(method,images[tr]),features(method,images[te])
                extraction_cpu=time.process_time()-start
                start=time.process_time()
                score=fit_score(ztr,zte,y[tr])
                model_cpu=time.process_time()-start
                m,_=evaluate(y[te],score)
                runs.append(dict(dataset='HAM10000',seed=seed,method=method,
                                 n_features=ztr.shape[1],train_n=len(tr),test_n=len(te),
                                 feature_cpu_seconds=extraction_cpu,model_cpu_seconds=model_cpu,
                                 total_cpu_seconds=extraction_cpu+model_cpu,**m))
                predictions.extend(dict(seed=seed,method=method,row_index=int(idx),
                                        y_true=int(yy),probability=float(ss))
                                   for idx,yy,ss in zip(te,y[te],score))
                print(seed,method,'AP',round(m['average_precision'],3),
                      'CPU',round(extraction_cpu+model_cpu,3),flush=True)
            start=time.process_time()
            ztr,zte,epochs,trace=fit_cnn_embeddings(images[tr],images[te],y[tr],groups[tr],seed)
            extraction_cpu=time.process_time()-start
            start=time.process_time()
            score=fit_score(ztr,zte,y[tr])
            model_cpu=time.process_time()-start
            m,_=evaluate(y[te],score)
            runs.append(dict(dataset='HAM10000',seed=seed,method='CNN embedding',
                             n_features=ztr.shape[1],train_n=len(tr),test_n=len(te),
                             feature_cpu_seconds=extraction_cpu,model_cpu_seconds=model_cpu,
                             total_cpu_seconds=extraction_cpu+model_cpu,cnn_epochs=epochs,**m))
            predictions.extend(dict(seed=seed,method='CNN embedding',row_index=int(idx),
                                    y_true=int(yy),probability=float(ss))
                               for idx,yy,ss in zip(te,y[te],score))
            loss_traces.extend(dict(seed=seed,epoch=e,validation_log_loss=l) for e,l in trace)
            print(seed,'CNN embedding','AP',round(m['average_precision'],3),
                  'CPU',round(extraction_cpu+model_cpu,3),flush=True)
            sift=cv2.SIFT_create()
            start=time.process_time()
            counts=np.array([len(sift.detect(gray8(im),None)) for im in images[te]])
            sift_cpu=time.process_time()-start
            diagnostics.append(dict(seed=seed,method='SIFT',native_image='8x8 RGB',
                                    images_checked=len(te),zero_keypoint_fraction=float(np.mean(counts==0)),
                                    mean_keypoints=float(counts.mean()),
                                    detection_cpu_seconds=sift_cpu,
                                    status='diagnostic only; no classifier fitted'))
            diagnostics.append(dict(seed=seed,method='SURF',native_image='8x8 RGB',
                                    images_checked=0,zero_keypoint_fraction=np.nan,
                                    mean_keypoints=np.nan,detection_cpu_seconds=np.nan,
                                    status='OpenCV SURF_create unavailable' if not surf_available else 'available but not evaluated on 8x8'))
    df=pd.DataFrame(runs)
    df.to_csv(OUT/'runs.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'keypoint_feasibility.csv',index=False)
    pd.DataFrame(loss_traces).to_csv(OUT/'cnn_validation_loss.csv',index=False)
    agg=df.groupby('method')[["error_rate","precision","recall","average_precision",
                              "roc_auc","total_cpu_seconds","n_features"]].agg(['mean','std'])
    agg.columns=['_'.join(c) for c in agg.columns]
    agg.to_csv(OUT/'summary.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(
        dataset='HAM10000 8x8 RGB',positive_class='melanoma',seeds=list(SEEDS),
        train_n=750,test_n=300,split='lesion-disjoint outer split; stratified subsampling',
        classifier='StandardScaler then balanced logistic regression for each feature set',
        decision_threshold=0.5,cpu='process_time, one numerical thread, extraction plus fit plus prediction',
        cnn='supervised 8x8 CNN, 32-dimensional penultimate embedding; group-disjoint inner early stopping; refit on full outer train',
        sift='native 8x8 diagnostic only',surf='requires OpenCV SURF_create and suitable high-resolution images',
        blood='tabular-only source; image feature methods not applied'),indent=2),encoding='utf-8')
    print(agg.round(3).to_string(),flush=True)


if __name__=='__main__':main()
