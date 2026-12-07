"""Figures for the original Blood Cell Images feature study."""
from pathlib import Path
import io
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from blood_image_feature_study import ROOT, SOURCE, OUT, CLASSES, gray

FIG=OUT/'figures';FIG.mkdir(parents=True,exist_ok=True)
COLORS=['#153B50','#23668A','#6C4F8C','#7767A2','#4B8F72','#9B6578','#B48242','#D17A42']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
runs=pd.read_csv(OUT/'runs.csv');summary=pd.read_csv(OUT/'summary.csv');pred=pd.read_csv(OUT/'predictions.csv')
methods=list(summary.method)

def save(name):
    plt.tight_layout();plt.savefig(FIG/name,bbox_inches='tight',facecolor='white');plt.close()

cohort=pd.read_csv(OUT/'cohort.csv')
fig,ax=plt.subplots(figsize=(7,4));counts=cohort['class'].value_counts().reindex(CLASSES)
ax.bar(counts.index,counts.values,color=COLORS[:2]);ax.set_ylabel('Original single-label RGB images');ax.set_title('Analyzed cohort (no augmented derivatives)')
for i,v in enumerate(counts.values):ax.text(i,v+3,str(v),ha='center')
save('class_counts.png')

with zipfile.ZipFile(SOURCE) as z:
    samples=[]
    for label in CLASSES:
        row=cohort[cohort['class']==label].iloc[0]
        data=z.read('dataset-master/dataset-master/JPEGImages/'+row.filename)
        samples.append(np.asarray(Image.open(io.BytesIO(data)).convert('RGB')))
fig,ax=plt.subplots(1,2,figsize=(10,4))
for i,(im,label) in enumerate(zip(samples,CLASSES)):
    ax[i].imshow(im);ax[i].set_title(f'{label} — real 640×480 RGB sample');ax[i].axis('off')
save('rgb_class_samples.png')

im=cv2.resize(samples[1],(128,128),interpolation=cv2.INTER_AREA)
g=gray(im);gabor=cv2.filter2D(g.astype(np.float32)/255,cv2.CV_32F,cv2.getGaborKernel((15,15),4,0,8,.5,0,cv2.CV_32F))
sift=cv2.SIFT_create(nfeatures=128);kp,_=sift.detectAndCompute(g,None)
views=[im,g,gabor,cv2.drawKeypoints(im,kp,None,flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)]
names=['RGB resized 128×128','Gray for texture','Gabor response','SIFT keypoints']
fig,ax=plt.subplots(1,4,figsize=(12,3.4))
for a,v,n in zip(ax,views,names):a.imshow(v,cmap=None if v.ndim==3 else 'gray');a.set_title(n);a.axis('off')
save('feature_views.png')

for measure,title,ylim in [('accuracy_mean','Accuracy at 0.5',1),('sensitivity_mean','Eosinophil sensitivity at 0.5',1),('roc_auc_mean','ROC AUC',1),('average_precision_mean','Average precision',1),('cpu_seconds_mean','CPU time per split (seconds)',None)]:
    fig,ax=plt.subplots(figsize=(11,5));v=summary[measure].to_numpy()
    ax.bar(range(len(v)),v,color=COLORS);ax.set_xticks(range(len(v)),methods,rotation=25,ha='right');ax.set_ylabel(title)
    if ylim:ax.set_ylim(0,ylim)
    for i,x in enumerate(v):ax.text(i,x+(0.015 if ylim else .15),f'{x:.2f}',ha='center',fontsize=9)
    save(measure.replace('_mean','')+'.png')

fig,ax=plt.subplots(figsize=(10,5))
for i,m in enumerate(methods):
    x=runs[runs.method==m];ax.plot(x.seed,x.roc_auc,'o-',label=m,color=COLORS[i])
ax.set_xticks([11,23,37]);ax.set_ylim(.45,.9);ax.set_ylabel('Held-out ROC AUC');ax.set_xlabel('Repeated image split');ax.legend(ncol=4,fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.36))
save('seed_variation.png')

fig,ax=plt.subplots(1,2,figsize=(11,4))
for i,m in enumerate(['RGB histogram','GLCM','SIFT BoVW','CNN embedding']):
    x=pred[(pred.seed==11)&(pred.method==m)]
    fpr,tpr,_=roc_curve(x.y_true,x.probability);pre,rec,_=precision_recall_curve(x.y_true,x.probability)
    ax[0].plot(fpr,tpr,label=m,color=COLORS[methods.index(m)])
    ax[1].plot(rec,pre,label=m,color=COLORS[methods.index(m)])
ax[0].plot([0,1],[0,1],'--',color='#aaaaaa');ax[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC — seed 11')
ax[1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall — seed 11')
for a in ax:a.legend(fontsize=8)
save('roc_pr_seed11.png')

fig,ax=plt.subplots(1,3,figsize=(10,3.4))
for a,m in zip(ax,['RGB histogram','SIFT BoVW','CNN embedding']):
    x=runs[(runs.seed==11)&(runs.method==m)].iloc[0]
    cm=np.array([[x.tn,x.fp],[x.fn,x.tp]],dtype=int)
    ConfusionMatrixDisplay(cm,display_labels=['Neut','Eos']).plot(ax=a,cmap='Blues',colorbar=False,values_format='d');a.set_title(m)
save('confusion_seed11.png')

loss=pd.read_csv(OUT/'cnn_validation_loss.csv')
fig,ax=plt.subplots(figsize=(8,4))
for seed,x in loss.groupby('seed'):ax.plot(x.epoch,x.validation_loss,'o-',label=f'Seed {seed}')
ax.set(xlabel='Epoch',ylabel='Inner-validation BCE loss',title='CNN epoch selection (training data only)');ax.legend()
save('cnn_validation_loss.png')
