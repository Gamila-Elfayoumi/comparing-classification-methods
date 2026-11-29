"""Decision-tree error estimation and cost-complexity pruning on both datasets."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from benchmark import load_dataset
from rbf_mlp_comparison import (DATASETS, OUT, SEEDS, evaluate,
                                outer_split)

ALPHAS = (0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)


def tree(alpha, seed):
    return DecisionTreeClassifier(criterion="gini", class_weight="balanced",
                                  ccp_alpha=alpha, random_state=seed)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs, tuning, predictions = [], [], []
    with threadpool_limits(limits=1):
        for dataset in DATASETS:
            x, y, groups, _ = load_dataset(dataset)
            for seed in SEEDS:
                tr, te = outer_split(x, y, groups, seed)
                yt = y[tr]
                gt = None if groups is None else groups[tr]
                if gt is None:
                    folds = list(StratifiedKFold(n_splits=2, shuffle=True,
                                                random_state=seed).split(x[tr], yt))
                else:
                    folds = list(StratifiedGroupKFold(n_splits=2, shuffle=True,
                                                     random_state=seed).split(x[tr], yt, gt))
                tuning_cpu = 0.0
                for alpha in ALPHAS:
                    for fold, (ti, vi) in enumerate(folds):
                        model = tree(alpha, seed + fold)
                        start = time.process_time()
                        model.fit(x[tr][ti], yt[ti])
                        pred = model.predict(x[tr][vi])
                        tuning_cpu += time.process_time() - start
                        tuning.append(dict(dataset=dataset, seed=seed, alpha=alpha,
                                           fold=fold, validation_error=1-np.mean(pred==yt[vi]),
                                           validation_balanced_error=1-balanced_accuracy_score(yt[vi], pred),
                                           leaves=model.get_n_leaves()))
                subset = pd.DataFrame(tuning).query("dataset == @dataset and seed == @seed")
                scores = subset.groupby("alpha").agg(
                    balanced_error=("validation_balanced_error", "mean"),
                    leaves=("leaves", "mean"))
                # Balance the minority class, then prefer the simpler tree for a tie.
                selected = float(scores.sort_values(["balanced_error", "leaves", "alpha"]).index[0])
                for method, alpha in (("Unpruned tree", 0.0), ("Pruned tree", selected)):
                    model = tree(alpha, seed)
                    start = time.process_time()
                    model.fit(x[tr], y[tr])
                    fit_cpu = time.process_time() - start
                    start = time.process_time()
                    prob = model.predict_proba(x[te])[:, 1]
                    predict_cpu = time.process_time() - start
                    metrics, _ = evaluate(y[te], prob)
                    runs.append(dict(dataset=dataset, seed=seed, method=method,
                                     selected_alpha=alpha, leaves=model.get_n_leaves(),
                                     depth=model.get_depth(), train_n=len(tr), test_n=len(te),
                                     test_prevalence=float(y[te].mean()),
                                     fit_cpu_seconds=fit_cpu,
                                     predict_cpu_seconds=predict_cpu,
                                     tuning_cpu_seconds=tuning_cpu if method == "Pruned tree" else 0.0,
                                     total_cpu_seconds=fit_cpu+predict_cpu+(tuning_cpu if method == "Pruned tree" else 0.0),
                                     **metrics))
                    predictions.extend(dict(dataset=dataset, seed=seed, method=method,
                                            row_index=int(idx), y_true=int(target),
                                            probability=float(score))
                                       for idx,target,score in zip(te,y[te],prob))
                    print(dataset, seed, method, alpha, model.get_n_leaves(),
                          f"error={metrics['error_rate']:.3f}",flush=True)
    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(OUT / "tree_runs.csv", index=False)
    pd.DataFrame(tuning).to_csv(OUT / "tree_tuning.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "tree_predictions.csv", index=False)
    (OUT / "tree_protocol.json").write_text(json.dumps(dict(
        datasets=list(DATASETS), seeds=list(SEEDS), alphas=list(ALPHAS),
        selection="two inner folds; minimum mean balanced error; ties prefer fewer leaves",
        pruning="CART minimal cost-complexity post-pruning", threshold=0.5,
        tree="Gini; balanced class weights; no scaling needed"),indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
