"""Reproducible RBF-network versus backpropagation-MLP experiment.

Run from the repository root: python src/rbf_mlp_comparison.py
The test partition is never used for model selection or preprocessing.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, log_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     StratifiedKFold, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

from benchmark import load_dataset, balanced_subsample

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rbf_mlp"
DATASETS = ("HAM10000", "Blood cell")
SEEDS = (11, 23, 37)
SIZES = (16, 32, 64)
TRAIN_N = 750
TEST_N = 300


class RBFNetwork:
    """Gaussian hidden layer with K-means centers and logistic output weights."""

    def __init__(self, n_centers: int, seed: int):
        self.n_centers = n_centers
        self.seed = seed

    def _features(self, x):
        distance2 = euclidean_distances(x, self.centers_, squared=True)
        return np.exp(-distance2 / (2 * self.sigma2_[None, :]))

    def fit(self, x, y):
        self.scaler_ = StandardScaler().fit(x)
        xs = self.scaler_.transform(x)
        km = KMeans(n_clusters=self.n_centers, n_init=3,
                    random_state=self.seed).fit(xs)
        self.centers_ = km.cluster_centers_
        center_d2 = euclidean_distances(self.centers_, squared=True)
        np.fill_diagonal(center_d2, np.inf)
        # Lecture 6: each center's width is the RMS distance to its K nearest
        # other centers. Gaussian denominator uses r_j^2, hence mean(d^2).
        k = min(3, self.n_centers - 1)
        self.sigma2_ = np.maximum(np.mean(np.sort(center_d2, axis=1)[:, :k], axis=1), 1e-8)
        self.output_ = LogisticRegression(max_iter=500, class_weight="balanced",
                                          random_state=self.seed).fit(self._features(xs), y)
        return self

    def predict_proba(self, x):
        return self.output_.predict_proba(self._features(self.scaler_.transform(x)))


class BackpropMLP:
    """One-hidden-layer ReLU MLP; Adam updates weights by backpropagation."""

    def __init__(self, n_hidden: int, seed: int):
        self.n_hidden = n_hidden
        self.seed = seed

    def fit(self, x, y):
        self.scaler_ = StandardScaler().fit(x)
        self.model_ = MLPClassifier(hidden_layer_sizes=(self.n_hidden,),
                                    activation="relu", solver="adam",
                                    alpha=1e-3, batch_size=64,
                                    learning_rate_init=1e-3,
                                    max_iter=180, early_stopping=True,
                                    validation_fraction=0.15,
                                    n_iter_no_change=12,
                                    random_state=self.seed)
        self.model_.fit(self.scaler_.transform(x), y)
        return self

    def predict_proba(self, x):
        return self.model_.predict_proba(self.scaler_.transform(x))


def outer_split(x, y, groups, seed):
    index = np.arange(len(y))
    if groups is None:
        tr, te = train_test_split(index, test_size=0.28, stratify=y,
                                  random_state=seed)
    else:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.28,
                                        random_state=seed).split(x, y, groups))
    tr = balanced_subsample(tr, y, TRAIN_N, seed)
    te = balanced_subsample(te, y, TEST_N, seed + 100)
    if groups is not None:
        assert not (set(groups[tr]) & set(groups[te]))
    assert len(np.unique(y[tr])) == len(np.unique(y[te])) == 2
    return tr, te


def model_for(method, size, seed):
    if method == "RBF network":
        return RBFNetwork(size, seed)
    return BackpropMLP(size, seed)


def select_size(method, x, y, groups, seed):
    if groups is None:
        folds = list(StratifiedKFold(n_splits=2, shuffle=True,
                                    random_state=seed).split(x, y))
    else:
        folds = list(StratifiedGroupKFold(n_splits=2, shuffle=True,
                                         random_state=seed).split(x, y, groups))
    rows = []
    for size in SIZES:
        for fold, (ti, vi) in enumerate(folds):
            model = model_for(method, size, seed + fold)
            start = time.process_time()
            model.fit(x[ti], y[ti])
            score = model.predict_proba(x[vi])[:, 1]
            cpu = time.process_time() - start
            rows.append(dict(method=method, size=size, fold=fold,
                             average_precision=average_precision_score(y[vi], score),
                             log_loss=log_loss(y[vi], score, labels=[0, 1]),
                             tuning_cpu_seconds=cpu))
    table = pd.DataFrame(rows)
    best = (table.groupby("size").average_precision.mean()
            .sort_values(ascending=False, kind="stable").index[0])
    return int(best), table


def evaluate(y, score):
    pred = (score >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y, score)
    precision_curve, recall_curve, _ = precision_recall_curve(y, score)
    return dict(accuracy=accuracy_score(y, pred), error_rate=1-accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                specificity=tn/(tn+fp), f1=2*tp/(2*tp+fp+fn) if tp else 0,
                roc_auc=roc_auc_score(y, score),
                average_precision=average_precision_score(y, score),
                log_loss=log_loss(y, score, labels=[0, 1]),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)), dict(
                fpr=fpr.tolist(), tpr=tpr.tolist(),
                recall=recall_curve.tolist(), precision=precision_curve.tolist())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs, tuning, curves, predictions, traces = [], [], {}, [], []
    with threadpool_limits(limits=1):
        for dataset in DATASETS:
            x, y, groups, features = load_dataset(dataset)
            for seed in SEEDS:
                tr, te = outer_split(x, y, groups, seed)
                for method in ("RBF network", "MLP backprop"):
                    best, table = select_size(method, x[tr], y[tr],
                                              None if groups is None else groups[tr], seed)
                    table.insert(0, "dataset", dataset)
                    table.insert(1, "seed", seed)
                    tuning.append(table)
                    model = model_for(method, best, seed)
                    start = time.process_time()
                    model.fit(x[tr], y[tr])
                    fit_cpu = time.process_time() - start
                    start = time.process_time()
                    score = model.predict_proba(x[te])[:, 1]
                    predict_cpu = time.process_time() - start
                    metrics, curve = evaluate(y[te], score)
                    run = dict(dataset=dataset, seed=seed, method=method,
                               selected_size=best, train_n=len(tr), test_n=len(te),
                               test_prevalence=float(y[te].mean()),
                               fit_cpu_seconds=fit_cpu,
                               predict_cpu_seconds=predict_cpu,
                               tuning_cpu_seconds=float(table.tuning_cpu_seconds.sum()),
                               total_cpu_seconds=fit_cpu+predict_cpu+float(table.tuning_cpu_seconds.sum()),
                               **metrics)
                    runs.append(run)
                    curves[f"{dataset}|{seed}|{method}"] = curve
                    predictions.extend(dict(dataset=dataset, seed=seed, method=method,
                                            row_index=int(idx), y_true=int(target),
                                            probability=float(prob))
                                       for idx, target, prob in zip(te, y[te], score))
                    if method == "MLP backprop":
                        traces.extend(dict(dataset=dataset, seed=seed, method=method,
                                           selected_size=best, iteration=i+1,
                                           training_loss=float(loss))
                                      for i, loss in enumerate(model.model_.loss_curve_))
                    print(dataset, seed, method, best,
                          f"error={metrics['error_rate']:.3f}",
                          f"AP={metrics['average_precision']:.3f}",
                          f"CPU={run['total_cpu_seconds']:.2f}s", flush=True)
    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(OUT / "runs.csv", index=False)
    pd.concat(tuning, ignore_index=True).to_csv(OUT / "tuning.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(traces).to_csv(OUT / "mlp_loss.csv", index=False)
    (OUT / "curves.json").write_text(json.dumps(curves), encoding="utf-8")
    summary = runs_df.groupby(["dataset", "method"]).agg(
        {c: ["mean", "std"] for c in ("error_rate", "accuracy", "precision", "recall",
                                     "specificity", "f1", "roc_auc", "average_precision",
                                     "log_loss", "fit_cpu_seconds", "predict_cpu_seconds",
                                     "tuning_cpu_seconds", "total_cpu_seconds")})
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(OUT / "summary.csv")
    (OUT / "protocol.json").write_text(json.dumps(dict(
        datasets=list(DATASETS), seeds=list(SEEDS), train_n=TRAIN_N, test_n=TEST_N,
        sizes=list(SIZES), positive_labels={"HAM10000":"melanoma", "Blood cell":"anomaly"},
        selection="two inner folds; highest mean average precision",
        decision_threshold=0.5, cpu="process_time; single thread; tuning plus final fit plus prediction",
        rbf="Gaussian K-means centers; per-center RMS width from three nearest centers; balanced logistic output",
        mlp="single ReLU hidden layer; Adam backpropagation; early stopping"), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
