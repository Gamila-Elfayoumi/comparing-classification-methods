"""Scientific figures for the 8x8 RGB feature-engineering presentation."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
import cv2

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results'/'image_features'
FIG=BASE/'figures';FIG.mkdir(parents=True,exist_ok=True)
RUN=pd.read_csv(BASE/'runs.csv')
PRED=pd.read_csv(BASE/'predictions.csv')
METHODS=['Raw RGB','GLCM','LBP','GLCM + LBP','Gabor','Haar wavelet','CNN embedding']
NAVY='#153B50';BLUE='#23668A';ORANGE='#D17A42';PURPLE='#6C4F8C';GREEN='#4B8F72'
COLORS=[NAVY,BLUE,'#A3A9AE',PURPLE,GREEN,'#9C6C6C',ORANGE]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titleweight':'bold','text.color':NAVY,
                     'axes.labelcolor':NAVY,'figure.facecolor':'white'})

def save(fig,name):
    fig.savefig(FIG/name,dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def metric_plot(metric,label,name,scale=1):
    fig,ax=plt.subplots(figsize=(10.4,4.5))
    means=np.array([RUN.loc[RUN.method==m,metric].mean() for m in METHODS])*scale
    std=np.array([RUN.loc[RUN.method==m,metric].std(ddof=1) for m in METHODS])*scale
    x=np.arange(len(METHODS))
    ax.bar(x,means,color=COLORS,yerr=std,capsize=3,width=.67)
    ax.set_xticks(x,METHODS,rotation=18,ha='right')
    ax.set_ylabel(label);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    ymax=max(means+std)
    ax.set_ylim(0,ymax*1.22)
    for xi,v in zip(x,means):ax.text(xi,v+ymax*.035,f'{v:.2f}',ha='center',fontsize=9)
    save(fig,name)

metric_plot('average_precision','Average precision','average_precision.png')
metric_plot('roc_auc','ROC AUC','roc_auc.png')
metric_plot('error_rate','Test error rate (%)','error_rate.png',100)
metric_plot('recall','Melanoma recall (%)','recall.png',100)
metric_plot('precision','Melanoma precision (%)','precision.png',100)
metric_plot('total_cpu_seconds','CPU seconds: extraction + classifier','cpu_time.png')

fig,ax=plt.subplots(figsize=(10.4,4.3))
for seed,marker in zip((11,23,37),('o','s','^')):
    sub=RUN[RUN.seed==seed].set_index('method').loc[METHODS]
    ax.plot(np.arange(len(METHODS)),sub.average_precision,marker=marker,lw=1.6,label=f'Seed {seed}')
ax.set_xticks(np.arange(len(METHODS)),METHODS,rotation=18,ha='right')
ax.set_ylabel('Held-out average precision');ax.grid(alpha=.16);ax.legend(frameon=False,ncol=3)
save(fig,'seed_variation.png')

fig,axes=plt.subplots(1,2,figsize=(10.4,4.3))
for method,color in [('Raw RGB',NAVY),('GLCM + LBP',PURPLE),('CNN embedding',ORANGE)]:
    p=PRED[(PRED.seed==11)&(PRED.method==method)]
    fpr,tpr,_=roc_curve(p.y_true,p.probability)
    precision,recall,_=precision_recall_curve(p.y_true,p.probability)
    axes[0].plot(fpr,tpr,lw=2,color=color,label=method)
    axes[1].plot(recall,precision,lw=2,color=color,label=method)
axes[0].plot([0,1],[0,1],'--',color='#AAAAAA',lw=1)
axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curve')
axes[1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall curve')
for ax in axes:ax.grid(alpha=.15);ax.legend(frameon=False)
save(fig,'roc_pr_seed11.png')

fig,axes=plt.subplots(1,3,figsize=(10.4,3.6))
for ax,method in zip(axes,['Raw RGB','GLCM + LBP','CNN embedding']):
    p=PRED[(PRED.seed==11)&(PRED.method==method)]
    cm=confusion_matrix(p.y_true,p.probability>=.5,labels=[0,1])
    ax.imshow(cm,cmap='Blues',vmin=0,vmax=300)
    for i in range(2):
        for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>140 else NAVY,fontsize=14)
    ax.set(xticks=[0,1],xticklabels=['Neg','Mel'],yticks=[0,1],yticklabels=['Neg','Mel'],xlabel='Predicted',ylabel='Actual',title=method)
fig.tight_layout();save(fig,'confusions_seed11.png')

sample=np.asarray(Image.open(BASE/'rgb_sample_nearest.png'))
native=sample[::60,::60]
fig,axes=plt.subplots(1,2,figsize=(8.6,4.2))
axes[0].imshow(native,interpolation='nearest');axes[0].set_title('Native 8 × 8 RGB values')
axes[1].imshow(sample,interpolation='nearest');axes[1].set_title('Enlarged for display only')
for ax in axes:ax.set_xticks([]);ax.set_yticks([])
fig.tight_layout();save(fig,'rgb_sample_explained.png')

gray=cv2.cvtColor(native,cv2.COLOR_RGB2GRAY)
kernel=cv2.getGaborKernel((5,5),sigma=2,theta=np.pi/4,lambd=4,gamma=.5,psi=0)
gabor=cv2.filter2D(gray.astype(np.float32)/255,cv2.CV_32F,kernel.astype(np.float32))
haar=(gray[::2,::2].astype(float)+gray[1::2,::2]+gray[::2,1::2]+gray[1::2,1::2])/4
fig,axes=plt.subplots(1,4,figsize=(11,3.25))
for ax,arr,title,cmap in zip(axes,[native,gray,gabor,haar],
                              ['RGB sample','Gray input','Gabor response','Haar low-frequency'],
                              [None,'gray','coolwarm','gray']):
    ax.imshow(arr,cmap=cmap,interpolation='nearest');ax.set_title(title)
    ax.set_xticks([]);ax.set_yticks([])
fig.tight_layout();save(fig,'sample_feature_views.png')

feas=pd.read_csv(BASE/'keypoint_feasibility.csv')
fig,ax=plt.subplots(figsize=(8.8,3.9))
s=feas[feas.method=='SIFT']
ax.bar([f'Seed {v}' for v in s.seed],s.zero_keypoint_fraction*100,color=PURPLE,width=.5)
ax.set_ylim(0,100);ax.set_ylabel('Images with zero SIFT keypoints (%)')
for i,v in enumerate(s.zero_keypoint_fraction):ax.text(i,v*100+3,f'{v*100:.1f}%',ha='center')
ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
save(fig,'sift_feasibility.png')

loss=pd.read_csv(BASE/'cnn_validation_loss.csv')
fig,ax=plt.subplots(figsize=(8.8,3.9))
for seed in (11,23,37):
    s=loss[loss.seed==seed]
    ax.plot(s.epoch,s.validation_log_loss,marker='o',lw=1.8,label=f'Seed {seed}')
ax.set(xlabel='Epoch',ylabel='Inner validation log loss')
ax.grid(alpha=.15);ax.legend(frameon=False)
save(fig,'cnn_validation_loss.png')

print('Created',len(list(FIG.glob('*.png'))),'figures')
