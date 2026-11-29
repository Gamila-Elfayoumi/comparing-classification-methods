"""Make publication-style figures from saved held-out predictions and runs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "rbf_mlp"
FIG = BASE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAVY, BLUE, ORANGE, PURPLE, GREEN = "#153B50", "#23668A", "#D17A42", "#6C4F8C", "#4B8F72"
COLORS = {"RBF network": BLUE, "MLP backprop": ORANGE,
          "Unpruned tree": PURPLE, "Pruned tree": GREEN}
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.labelcolor":NAVY, "text.color":NAVY,
                     "axes.titleweight":"bold", "figure.facecolor":"white"})

network = pd.read_csv(BASE / "runs.csv")
tree = pd.read_csv(BASE / "tree_runs.csv")
all_runs = pd.concat([network, tree], ignore_index=True)
datasets = ["HAM10000", "Blood cell"]
methods = ["Unpruned tree", "Pruned tree", "RBF network", "MLP backprop"]


def save(fig, name):
    fig.savefig(FIG / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grouped(metric, label, name, scale=1):
    fig, ax = plt.subplots(figsize=(10.8,4.6))
    xx=np.arange(2)
    for i, method in enumerate(methods):
        sub=all_runs[all_runs.method==method]
        means=np.array([sub[sub.dataset==d][metric].mean() for d in datasets])*scale
        std=np.array([sub[sub.dataset==d][metric].std(ddof=1) for d in datasets])*scale
        ax.bar(xx+(i-1.5)*.19,means,.17,color=COLORS[method],label=method,yerr=std,capsize=3)
        for x,v in zip(xx+(i-1.5)*.19,means): ax.text(x,v+max(means)*.025,f"{v:.1f}",ha="center",fontsize=8)
    ax.set_xticks(xx,datasets);ax.set_ylabel(label);ax.legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,1.17),frameon=False)
    ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True);save(fig,name)


grouped("error_rate","Held-out error rate (%)","error_rate.png",100)
grouped("recall","Recall / sensitivity (%)","recall.png",100)
grouped("precision","Precision (%)","precision.png",100)
grouped("average_precision","Average precision (PR area)","average_precision.png")
grouped("roc_auc","ROC AUC","roc_auc.png")
grouped("total_cpu_seconds","End-to-end CPU time per split (seconds)","cpu_time.png")

fig,axes=plt.subplots(1,2,figsize=(10.8,4.3),sharey=False)
for ax,d in zip(axes,datasets):
    t=tree[tree.dataset==d]
    for method in ("Unpruned tree","Pruned tree"):
        s=t[t.method==method]
        ax.scatter(s.leaves,s.error_rate*100,s=90,color=COLORS[method],label=method,zorder=3)
        for _,r in s.iterrows():ax.annotate(str(r.seed),(r.leaves,r.error_rate*100),xytext=(5,4),textcoords="offset points",fontsize=8)
    ax.set_title(d);ax.set_xlabel("Number of leaves");ax.grid(alpha=.15)
axes[0].set_ylabel("Test error rate (%)");axes[1].legend(frameon=False)
save(fig,"tree_size_error.png")

tune=pd.read_csv(BASE / "tree_tuning.csv")
fig,axes=plt.subplots(1,2,figsize=(10.8,4.3))
for ax,d in zip(axes,datasets):
    t=tune[tune.dataset==d].groupby("alpha").validation_balanced_error.agg(["mean","std"])
    ax.errorbar(np.arange(len(t)),t["mean"]*100,yerr=t["std"]*100,marker="o",color=GREEN,capsize=3)
    ax.set_xticks(np.arange(len(t)),[f"{a:g}" for a in t.index],rotation=35)
    ax.set_title(d);ax.set_xlabel("Cost-complexity alpha");ax.grid(alpha=.15)
axes[0].set_ylabel("Inner validation balanced error (%)")
save(fig,"pruning_validation.png")

curves=json.loads((BASE/"curves.json").read_text())
fig,axes=plt.subplots(2,2,figsize=(10.8,8.1))
for row,d in enumerate(datasets):
    for m in ("RBF network","MLP backprop"):
        c=curves[f"{d}|11|{m}"]
        axes[row,0].plot(c["fpr"],c["tpr"],color=COLORS[m],lw=2.3,label=m)
        axes[row,1].plot(c["recall"],c["precision"],color=COLORS[m],lw=2.3,label=m)
    axes[row,0].plot([0,1],[0,1],color="#AAAAAA",lw=1,ls="--")
    for col in (0,1):axes[row,col].set_title(d);axes[row,col].grid(alpha=.15);axes[row,col].legend(frameon=False)
axes[0,0].set_ylabel("True positive rate");axes[1,0].set_ylabel("True positive rate")
axes[0,0].set_xlabel("False positive rate");axes[1,0].set_xlabel("False positive rate")
axes[0,1].set_ylabel("Precision");axes[1,1].set_ylabel("Precision")
axes[0,1].set_xlabel("Recall");axes[1,1].set_xlabel("Recall")
fig.suptitle("First held-out split (seed 11)",fontweight="bold")
fig.subplots_adjust(hspace=.62,wspace=.28,top=.90,bottom=.08)
save(fig,"roc_pr_curves.png")

fig,axes=plt.subplots(2,2,figsize=(10,8))
for row,d in enumerate(datasets):
    for col,m in enumerate(("RBF network","MLP backprop")):
        r=network.query("dataset==@d and seed==11 and method==@m").iloc[0]
        cm=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int)
        disp=ConfusionMatrixDisplay(cm,display_labels=["Negative","Positive"])
        disp.plot(ax=axes[row,col],colorbar=False,cmap="Blues",values_format="d")
        axes[row,col].set_title(f"{d}: {m}")
fig.subplots_adjust(hspace=.56,wspace=.24,top=.91,bottom=.10)
save(fig,"confusion_matrices.png")

loss=pd.read_csv(BASE/"mlp_loss.csv")
fig,axes=plt.subplots(1,2,figsize=(10.8,4.3))
for ax,d in zip(axes,datasets):
    for seed in [11,23,37]:
        t=loss.query("dataset==@d and seed==@seed")
        ax.plot(t.iteration,t.training_loss,label=f"seed {seed}",lw=2)
    ax.set_title(d);ax.set_xlabel("Epoch");ax.grid(alpha=.15);ax.legend(frameon=False)
axes[0].set_ylabel("MLP training log loss");save(fig,"mlp_loss.png")

tune=pd.read_csv(BASE/"tuning.csv")
fig,axes=plt.subplots(1,2,figsize=(10.8,4.3))
for ax,d in zip(axes,datasets):
    for m in ("RBF network","MLP backprop"):
        sub=tune.query("dataset==@d and method==@m").groupby("size").average_precision.agg(["mean","std"])
        ax.errorbar(sub.index,sub["mean"],yerr=sub["std"],marker="o",lw=2,capsize=3,label=m,color=COLORS[m])
    ax.set_title(d);ax.set_xticks([16,32,64]);ax.set_xlabel("Hidden units / RBF centers");ax.grid(alpha=.15)
axes[0].set_ylabel("Inner validation average precision");axes[1].legend(frameon=False)
save(fig,"parameter_sensitivity.png")

print("Created",len(list(FIG.glob("*.png"))),"figures in",FIG)
