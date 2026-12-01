"""Run the replication experiments (replication spec §5-7).

    python src/run_experiments.py                    # R1-R4, seeds 0-4, full pool
    python src/run_experiments.py --dev              # same, on the 10,000-row dev subset
    python src/run_experiments.py --runs R3 --seeds 0
    python src/run_experiments.py --runs R4 R5 R5b --out-name dbscan
    python src/run_experiments.py --runs KM-iter DB-iter KM-k50 DB-k50 --out-name sweep

Runs:
    R1   LightGBM on every pool label (no active learning)
    R2   random 20% of the pool
    R3   K-Means focal AL, `paper` variant (replication check vs. Table 3)
    R4   K-Means focal AL, `realistic` variant (baseline for the DBSCAN comparison)
    R5   DBSCAN focal AL, `realistic` variant, with noise foci (our proposed method)
    R5b  same as R5 with no noise foci (shows whether the noise foci are what helps)
    R6   DBSCAN focal AL, `paper` variant (compare with R3)
    RND  random foci, then the same loop as R4 (does pre-clustering help at all?)
    GMM  Gaussian mixture foci on the same input as K-Means, then the same loop as R4
    DB-ms8  R5 with DBSCAN min_samples = 8 (2 x its 4 features) instead of 16
    KM-b1000, DB-b1000, GMM-b1000, RND-b1000   R4, R5, GMM and RND stopped at 1,000 labels
    KM-k<n>, DB-k<n>     R4 and R5 with n foci instead of 200 (ablation on k)
    KM-iter, DB-iter     R4 and R5, re-selecting the foci from the unlabeled rows each round

Each finished run is appended to runs.csv straight away, so a long job keeps
its progress; summary.csv holds mean and std across seeds.
"""

import argparse
import itertools
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from active_learning import BUDGET_FRACTION, run_focal_al
from focal import N_FOCI, select_foci
from preprocess import FEATURES, OUT_DIR as DATA_DIR, ROOT, TARGET

Z_COLS = [f"z_{f}" for f in FEATURES]
SEEDS = [0, 1, 2, 3, 4]
RUNS = {
    "R1": {"sampler": "full"},
    "R2": {"sampler": "random"},
    "R3": {"sampler": "focal", "method": "kmeans", "variant": "paper"},
    "R4": {"sampler": "focal", "method": "kmeans", "variant": "realistic"},
    "R5": {"sampler": "focal", "method": "dbscan", "variant": "realistic"},
    "R5b": {"sampler": "focal", "method": "dbscan_no_noise", "variant": "realistic"},
    "R6": {"sampler": "focal", "method": "dbscan", "variant": "paper"},
    "RND": {"sampler": "focal", "method": "random", "variant": "realistic"},
    "GMM": {"sampler": "focal", "method": "gmm", "variant": "realistic"},
    "DB-ms8": {"sampler": "focal", "method": "dbscan_ms8", "variant": "realistic"},
}
BASELINE_RUNS = ["R1", "R2", "R3", "R4"]
FOCI_COUNTS = [50, 100, 500, 1000, 2000]  # k = 200 is R4 and R5
for k in FOCI_COUNTS:
    RUNS[f"KM-k{k}"] = {**RUNS["R4"], "n_foci": k}
    RUNS[f"DB-k{k}"] = {**RUNS["R5"], "n_foci": k}
SMALL_BUDGET = 1_000
for name, base in [("KM", "R4"), ("DB", "R5"), ("GMM", "GMM"), ("RND", "RND")]:
    RUNS[f"{name}-b{SMALL_BUDGET}"] = {**RUNS[base], "budget": SMALL_BUDGET}
RUNS["KM-iter"] = {**RUNS["R4"], "refresh": True}
RUNS["DB-iter"] = {**RUNS["R5"], "refresh": True}
# Spec §5: the same small grid for every run (the paper does not give its grid).
GRID = {"n_estimators": [200, 500], "max_depth": [-1, 6], "learning_rate": [0.05, 0.1]}
PAPER_TABLE3 = {"accuracy": 0.9741, "precision": 0.9806, "recall": 0.9470, "f1": 0.9632}


def load(dev):
    """Load the pool, validation and test sets as (features, labels); --dev uses the 10,000-row sample as the pool."""
    pool = pd.read_csv(DATA_DIR / "pool.csv")
    if dev:
        ids = pd.read_csv(DATA_DIR / "dev_subset_ids.csv")["row_id"]
        pool = pool[pool["row_id"].isin(ids)].reset_index(drop=True)
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    return [(d[Z_COLS].to_numpy(), d[TARGET].to_numpy()) for d in (pool, val, test)]


def training_rows(spec, Z, y, seed, al_log, foci_info):
    """Return the pool rows a run trains its final model on: all of them, a random 20%, or the active learning result."""
    if spec["sampler"] == "full":
        return np.arange(len(y))
    if spec["sampler"] == "random":
        rng = np.random.default_rng(seed)
        return rng.choice(len(y), size=int(BUDGET_FRACTION * len(y)), replace=False)
    n_foci = spec.get("n_foci", N_FOCI)
    foci = select_foci(spec["method"], Z, n_foci=n_foci, seed=seed, info=foci_info)
    # Labels are only used here to report on the foci, not to choose them.
    foci_info.update(foci=foci.tolist(), foci_diabetic_share=round(float(y[foci].mean()), 4))
    refresh = None
    if spec.get("refresh"):
        # n_init=1: one K-Means start per round, since the loop re-clusters about 20 times.
        refresh = lambda Z_u, rnd: select_foci(spec["method"], Z_u, n_foci=n_foci, seed=seed + rnd, n_init=1)
    return run_focal_al(Z, y, foci, spec["variant"], seed=seed, log=al_log, refresh_foci=refresh, budget=spec.get("budget"))


def fit_final(Z_train, y_train, Z_val, y_val, seed):
    """Paper p. 9, 16: grid search with 5-fold cross-validation on F1, checked on validation."""
    search = GridSearchCV(
        lgb.LGBMClassifier(random_state=seed, verbose=-1),
        GRID,
        scoring="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
    ).fit(Z_train, y_train)
    val_f1 = float(f1_score(y_val, search.best_estimator_.predict(Z_val)))
    return val_f1, search.best_estimator_, search.best_params_


def evaluate(model, Z, y):
    """Test-set metrics for the positive (diabetic) class."""
    pred = model.predict(Z)
    prob = model.predict_proba(Z)[:, 1]
    # float(): older scikit-learn returns numpy scalars, which print as np.float64(...)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "pr_auc": float(average_precision_score(y, prob)),
    }


def main():
    """Parse the command line, run each requested experiment and seed, and save runs.csv and summary.csv."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=BASELINE_RUNS, choices=list(RUNS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--dev", action="store_true", help="use the dev subset as the pool")
    parser.add_argument("--out-name", default="replication", help="folder under results/")
    args = parser.parse_args()

    out_dir = ROOT / "results" / (f"{args.out_name}_dev" if args.dev else args.out_name)
    for sub in ("al_logs", "test_probs", "foci_info"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.csv"

    (Z, y), (Z_val, y_val), (Z_test, y_test) = load(args.dev)
    print(f"pool={len(y)} val={len(y_val)} test={len(y_test)}")

    for run, seed in itertools.product(args.runs, args.seeds):
        spec = RUNS[run]
        start = time.perf_counter()
        al_log, foci_info = [], {}
        rows = training_rows(spec, Z, y, seed, al_log, foci_info)
        sample_s = time.perf_counter() - start
        val_f1, model, params = fit_final(Z[rows], y[rows], Z_val, y_val, seed)
        result = {
            "run": run,
            "seed": seed,
            "n_labels": len(rows),
            "diabetic_share_train": round(float(y[rows].mean()), 4),
            **evaluate(model, Z_test, y_test),
            "val_f1": val_f1,
            "params": json.dumps(params),
            "sampling_s": round(sample_s, 1),
            "total_s": round(time.perf_counter() - start, 1),
        }
        if al_log:
            (out_dir / "al_logs" / f"{run}_seed{seed}.json").write_text(json.dumps(al_log))
            (out_dir / "foci_info" / f"{run}_seed{seed}.json").write_text(json.dumps(foci_info))
        # Test-set P(diabetic), row-aligned with test.csv, for confusion matrices and PR/ROC curves.
        np.save(out_dir / "test_probs" / f"{run}_seed{seed}.npy", model.predict_proba(Z_test)[:, 1])
        pd.DataFrame([result]).to_csv(runs_path, mode="a", header=not runs_path.exists(), index=False)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in result.items()})

    runs = pd.read_csv(runs_path)
    metrics = ["accuracy", "precision", "recall", "f1", "pr_auc", "diabetic_share_train", "total_s"]
    summary = runs.groupby("run")[metrics].agg(["mean", "std"]).round(4)
    summary.to_csv(out_dir / "summary.csv")
    print(summary.to_string())
    print("Paper Table 3 (LightGBM):", PAPER_TABLE3)


if __name__ == "__main__":
    main()
