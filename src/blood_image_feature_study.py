"""Reproducible feature comparison on original Blood Cell Images RGB microscopy.

Only original single-label neutrophil/eosinophil scenes are used. Augmented
derivatives are deliberately excluded to avoid train/test family leakage.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "blood_images_source.zip"
OUT = ROOT / "results" / "blood_image_features"
SEEDS = (11, 23, 37)
CLASSES = ("NEUTROPHIL", "EOSINOPHIL")
METHODS = ("RGB histogram", "GLCM", "LBP", "GLCM + LBP", "Gabor", "Haar wavelet", "SIFT BoVW", "CNN embedding")
torch.set_num_threads(1)
cv2.setNumThreads(1)


def load_originals():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Download the source archive first: {SOURCE}")
    with zipfile.ZipFile(SOURCE) as z:
        labels = pd.read_csv(io.BytesIO(z.read("dataset-master/dataset-master/labels.csv")))
        names = set(z.namelist())
        records, images, seen_hashes = [], [], set()
        for row in labels.itertuples():
            if row.Category not in CLASSES:
                continue
            name = f"dataset-master/dataset-master/JPEGImages/BloodImage_{int(row.Image):05d}.jpg"
            if name not in names:
                continue
            data = z.read(name)
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            if rgb.shape != (480, 640, 3):
                continue
            images.append(cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA))
            records.append((Path(name).name, row.Category, digest))
    metadata = pd.DataFrame(records, columns=["filename", "class", "sha256"])
    return np.stack(images), (metadata["class"] == "EOSINOPHIL").astype(int).to_numpy(), metadata


def gray(im):
    return cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)


def rgb_hist(im):
    hist = [np.histogram(im[:, :, c], bins=16, range=(0, 256))[0].astype(np.float32) for c in range(3)]
    return np.concatenate([h / h.sum() for h in hist])


def glcm(im):
    q = gray(im) // 32
    ii, jj = np.indices((8, 8))
    out = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = q[max(0, -dy):128-max(0, dy), max(0, -dx):128-max(0, dx)]
        b = q[max(0, dy):128-max(0, -dy), max(0, dx):128-max(0, -dx)]
        mat = np.zeros((8, 8), np.float64)
        np.add.at(mat, (a.ravel(), b.ravel()), 1)
        p = (mat + mat.T) / (2 * mat.sum())
        mi, mj = (ii*p).sum(), (jj*p).sum()
        si = np.sqrt(((ii-mi)**2*p).sum())
        sj = np.sqrt(((jj-mj)**2*p).sum())
        out.extend(((((ii-jj)**2)*p).sum(), (p/(1+(ii-jj)**2)).sum(),
                    (p*p).sum(), (((ii-mi)*(jj-mj)*p).sum()/max(si*sj, 1e-12)),
                    -(p[p>0]*np.log(p[p>0])).sum()))
    return np.asarray(out, np.float32)


def lbp(im):
    g = gray(im)
    c = g[1:-1, 1:-1]
    offsets = ((-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1))
    bits = np.stack([(g[1+dy:127+dy,1+dx:127+dx] >= c).astype(np.uint8) for dy,dx in offsets], -1)
    transitions = np.count_nonzero(bits != np.roll(bits, 1, axis=-1), axis=-1)
    codes = np.where(transitions <= 2, bits.sum(-1), 9)
    h = np.bincount(codes.ravel(), minlength=10).astype(np.float32)
    return h / h.sum()


def gabor(im):
    g = gray(im).astype(np.float32)/255
    out = []
    for wavelength in (4, 8):
        for angle in np.linspace(0, np.pi, 4, endpoint=False):
            k = cv2.getGaborKernel((15,15), 4, float(angle), wavelength, 0.5, 0, cv2.CV_32F)
            response = cv2.filter2D(g, cv2.CV_32F, k)
            out.extend((response.mean(), response.std()))
    return np.asarray(out, np.float32)


def haar(im):
    arr = gray(im).astype(np.float32)/255
    bands = []
    for _ in range(3):
        lr = (arr[:,::2]+arr[:,1::2])/np.sqrt(2)
        hr = (arr[:,::2]-arr[:,1::2])/np.sqrt(2)
        ll = (lr[::2]+lr[1::2])/np.sqrt(2)
        lh = (lr[::2]-lr[1::2])/np.sqrt(2)
        hl = (hr[::2]+hr[1::2])/np.sqrt(2)
        hh = (hr[::2]-hr[1::2])/np.sqrt(2)
        bands.extend((lh,hl,hh))
        arr = ll
    bands.append(arr)
    return np.asarray([v for b in bands for v in (b.mean(), b.std(), np.mean(b*b))], np.float32)


EXTRACT = {"RGB histogram":rgb_hist, "GLCM":glcm, "LBP":lbp,
           "Gabor":gabor, "Haar wavelet":haar}


def evaluate(y, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    sensitivity = tp/max(tp+fn,1)
    specificity = tn/max(tn+fp,1)
    precision = precision_score(y,pred,zero_division=0)
    npv = tn/max(tn+fn,1)
    return dict(accuracy=accuracy_score(y,pred), error=1-accuracy_score(y,pred),
                sensitivity=sensitivity, specificity=specificity, precision=precision,
                recall=sensitivity, f1=f1_score(y,pred,zero_division=0),
                roc_auc=roc_auc_score(y,prob), average_precision=average_precision_score(y,prob),
                log_loss=log_loss(y,prob,labels=[0,1]), kappa=(accuracy_score(y,pred)-((tp+fp)*(tp+fn)+(tn+fn)*(tn+fp))/len(y)**2)/(1-((tp+fp)*(tp+fn)+(tn+fn)*(tn+fp))/len(y)**2),
                informedness=sensitivity+specificity-1, markedness=precision+npv-1,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def score(xtr, xte, ytr):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000,class_weight="balanced",solver="liblinear"))
    model.fit(xtr,ytr)
    return model.predict_proba(xte)[:,1]


def sift_bovw(train, test):
    sift = cv2.SIFT_create(nfeatures=128)
    def descriptors(batch):
        return [sift.detectAndCompute(gray(im),None)[1] for im in batch]
    dtr,dte=descriptors(train),descriptors(test)
    pooled=np.concatenate([d for d in dtr if d is not None])
    codebook=MiniBatchKMeans(n_clusters=32,random_state=0,n_init=3,batch_size=512).fit(pooled)
    def encode(items):
        out=[]
        for d in items:
            h=np.zeros(32,np.float32)
            if d is not None:
                h=np.bincount(codebook.predict(d),minlength=32).astype(np.float32)
                h/=h.sum()
            out.append(h)
        return np.stack(out)
    return encode(dtr),encode(dte),[0 if d is None else len(d) for d in dtr+dte]


class SmallCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=torch.nn.Sequential(torch.nn.Conv2d(3,12,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),
                                          torch.nn.Conv2d(12,24,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),
                                          torch.nn.Conv2d(24,32,3,padding=1),torch.nn.ReLU(),torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten())
        self.embedding_layer=torch.nn.Sequential(torch.nn.Linear(32,24),torch.nn.ReLU())
        self.head=torch.nn.Linear(24,1)
    def embedding(self,x):return self.embedding_layer(self.backbone(x))
    def forward(self,x):return self.head(self.embedding(x)).squeeze(1)


def cnn_embeddings(train,test,y,seed):
    torch.manual_seed(seed)
    split=next(StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=seed+100).split(train,y))
    a,b=split
    train64=np.stack([cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA) for im in train])
    test64=np.stack([cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA) for im in test])
    def standardize(fit,other):
        mean=(fit.astype(np.float32).mean(axis=(0,1,2),keepdims=True)/255).astype(np.float32)
        sd=np.maximum(fit.astype(np.float32).std(axis=(0,1,2),keepdims=True)/255,1e-6).astype(np.float32)
        def tensor(im):return torch.from_numpy(((im.astype(np.float32)/255-mean)/sd).transpose(0,3,1,2).copy())
        return tensor(fit),tensor(other),mean,sd
    xt,xv,_,_=standardize(train64[a],train64[b])
    yt=torch.tensor(y[a],dtype=torch.float32)
    model=SmallCNN(); opt=torch.optim.Adam(model.parameters(),lr=.001)
    lossfn=torch.nn.BCEWithLogitsLoss()
    trace=[]; best=(float('inf'),1); stale=0
    for epoch in range(1,21):
        model.train(); rng=np.random.default_rng(seed+epoch)
        for ids in np.array_split(rng.permutation(len(a)),max(1,int(np.ceil(len(a)/32)))):
            opt.zero_grad(); loss=lossfn(model(xt[ids]),yt[ids]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): val=float(lossfn(model(xv),torch.tensor(y[b],dtype=torch.float32)))
        trace.append((epoch,val))
        if val<best[0]-1e-4:best=(val,epoch);stale=0
        else:stale+=1
        if stale>=4:break
    torch.manual_seed(seed)
    xall,xte,_,_=standardize(train64,test64)
    model=SmallCNN();opt=torch.optim.Adam(model.parameters(),lr=.001)
    yall=torch.tensor(y,dtype=torch.float32)
    for epoch in range(1,best[1]+1):
        model.train();rng=np.random.default_rng(seed+1000+epoch)
        for ids in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/32)))):
            opt.zero_grad();loss=lossfn(model(xall[ids]),yall[ids]);loss.backward();opt.step()
    model.eval()
    with torch.no_grad(): return model.embedding(xall).numpy(),model.embedding(xte).numpy(),best[1],trace


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    images,y,meta=load_originals()
    assert len(images)>250 and set(np.unique(y))=={0,1}
    meta.to_csv(OUT/'cohort.csv',index=False)
    sample=next(i for i in range(len(meta)) if y[i]==1)
    Image.fromarray(images[sample]).save(OUT/'rgb_sample_128.png')
    # Save the original-resolution image for the deck, not an upscaled proxy.
    with zipfile.ZipFile(SOURCE) as z:
        name='dataset-master/dataset-master/JPEGImages/'+meta.iloc[sample]['filename']
        (OUT/'rgb_sample_original.jpg').write_bytes(z.read(name))
    splits=StratifiedShuffleSplit(n_splits=3,test_size=.30,random_state=91)
    rows=[];predrows=[];lossrows=[];siftrows=[]
    with threadpool_limits(limits=1):
        for seed,(tr,te) in zip(SEEDS,splits.split(images,y)):
            for method in METHODS:
                start=time.process_time()
                if method=='SIFT BoVW':
                    xtr,xte,counts=sift_bovw(images[tr],images[te])
                    siftrows.append(dict(seed=seed,zero_keypoint_fraction=np.mean(np.asarray(counts)==0),mean_keypoints=np.mean(counts)))
                elif method=='CNN embedding':
                    xtr,xte,epoch,trace=cnn_embeddings(images[tr],images[te],y[tr],seed)
                    lossrows.extend(dict(seed=seed,epoch=e,validation_loss=v) for e,v in trace)
                elif method=='GLCM + LBP':
                    def combined(batch):return np.stack([np.r_[glcm(im),lbp(im)] for im in batch])
                    xtr,xte=combined(images[tr]),combined(images[te])
                else:
                    f=EXTRACT[method]
                    xtr=np.stack([f(im) for im in images[tr]])
                    xte=np.stack([f(im) for im in images[te]])
                prob=score(xtr,xte,y[tr]);seconds=time.process_time()-start
                row=dict(seed=seed,method=method,n_train=len(tr),n_test=len(te),n_features=xtr.shape[1],cpu_seconds=seconds,**evaluate(y[te],prob))
                if method=='CNN embedding':row['selected_epoch']=epoch
                rows.append(row)
                predrows.extend(dict(seed=seed,method=method,filename=meta.iloc[idx]['filename'],y_true=int(y[idx]),probability=float(p),y_pred=int(p>=.5)) for idx,p in zip(te,prob))
                print(seed,method,'AUC',round(row['roc_auc'],3),'CPU',round(seconds,2),flush=True)
    runs=pd.DataFrame(rows);runs.to_csv(OUT/'runs.csv',index=False)
    pd.DataFrame(predrows).to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(lossrows).to_csv(OUT/'cnn_validation_loss.csv',index=False)
    pd.DataFrame(siftrows).to_csv(OUT/'sift_feasibility.csv',index=False)
    metrics=['accuracy','error','sensitivity','specificity','precision','recall','f1','roc_auc','average_precision','log_loss','kappa','informedness','markedness','cpu_seconds']
    summary=runs.groupby('method',sort=False)[metrics].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary.to_csv(OUT/'summary.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(dataset='Blood Cell Images original dataset-master JPEGs',source='https://www.kaggle.com/datasets/paultimothymooney/blood-cells',classes=list(CLASSES),positive='EOSINOPHIL',n=len(y),class_counts=meta['class'].value_counts().to_dict(),image_original='640x480 RGB',image_features='128x128 RGB',cnn_input='64x64 RGB',seeds=list(SEEDS),split='three stratified image-level 70/30 splits; no patient identifiers supplied',classifier='training-only StandardScaler and balanced logistic regression',threshold=.5,cpu='process_time; single numerical thread; feature extraction or CNN training plus downstream fit and prediction',sift='32-word codebook fitted on training descriptors only',surf='unavailable in installed OpenCV build; no score claimed'),indent=2))

if __name__=='__main__': main()
