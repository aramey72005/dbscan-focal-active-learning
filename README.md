# DBSCAN vs. K-Means for Focal Sample Selection

**A controlled comparison for diabetes prediction**

Team: Amber Ramey, Nairuti Vora, Jonus Ronquillo

## Overview

Diabetes prediction is a binary classification problem where datasets usually contain far more non-diabetic than diabetic cases. Zhang et al. (2025) handle this imbalance with **Focal Active Learning**: they cluster the training data with **K-Means**, choose a representative point ("focus") from each cluster, and build a smaller labeled sub-pool around those foci.

This project **replaces K-Means with DBSCAN** inside the same Focal Active Learning pipeline and checks whether that improves prediction, especially for the minority (diabetic) class.

### Research question

> Does the way the starting patients (foci) are chosen affect how many diabetic patients the model catches? Specifically, does DBSCAN improve on the paper's K-Means, and do other options (GMM or a random pick) do any better?

- **Hypothesis:** Foci selected by DBSCAN will improve diabetic-class recall and F1, because density-based clusters can handle noise and non-spherical structure.
- **Null hypothesis:** Replacing K-Means with DBSCAN gives no meaningful improvement in downstream classification.

### Result in one line

No method beat K-Means: K-Means, DBSCAN, GMM and random foci all reached recall ≈ 0.50 and F1 ≈ 0.65 (5 seeds, full data). A model trained on every label also reaches only 0.497 recall, so the limit is the data, not the choice of foci.

## Main file and how to run

**Main file: [`notebooks/02_dbscan_vs_kmeans_ar.ipynb`](notebooks/02_dbscan_vs_kmeans_ar.ipynb)** (Google Colab). It runs the main comparison (K-Means, DBSCAN, GMM and random foci) and charts every saved full-data result.

- **In Colab:** [open the main notebook](https://colab.research.google.com/github/aramey72005/dbscan-focal-active-learning/blob/amber/dbscan-focal/notebooks/02_dbscan_vs_kmeans_ar.ipynb), then *Runtime → Run all*. It downloads the code and the dataset itself; nothing to install by hand. `QUICK = True` (default) runs a 10,000-row sample with one seed in a few minutes; `QUICK = False` runs the full experiment.
- **Locally:** install the prerequisites below, then from `src/`:
  ```bash
  python preprocess.py                                   # clean and split the data (needs data/raw/Diabetes_prediction.csv)
  python run_experiments.py --runs R4 R5 R5b --out-name dbscan
  python run_experiments.py --runs RND GMM DB-ms8 --out-name alternatives
  python run_experiments.py --runs KM-iter DB-iter KM-k50 DB-k50 KM-k100 DB-k100 KM-k500 DB-k500 KM-k1000 DB-k1000 KM-k2000 DB-k2000 --out-name sweep
  python run_experiments.py --runs KM-b1000 DB-b1000 GMM-b1000 RND-b1000 --out-name small_budget
  python run_experiments.py                              # R1-R4 baseline runs, saved to results/replication
  ```
  Add `--dev` to any command for a quick run on the 10,000-row sample.

**Prerequisites:** Python 3.10 or newer and the packages in [`requirements.txt`](requirements.txt): numpy, pandas, scikit-learn, LightGBM, SHAP, matplotlib (xgboost, seaborn and jupyter are optional). The dataset is the public [Diabetes-Prediction-Analysis](https://github.com/AbiDanalyst/Diabetes-Prediction-Analysis) file `Diabetes_prediction.csv`.

### Code files

| File | What it does |
|---|---|
| `src/preprocess.py` | Cleans the data the way the paper does and splits it 70/15/15 |
| `src/focal.py` | The ways of choosing the 200 starting patients: K-Means (paper), DBSCAN (ours), GMM and random |
| `src/active_learning.py` | The active learning loop: scores unlabeled patients and labels 400 per round |
| `src/run_experiments.py` | Runs any experiment by name, tunes the final LightGBM model and saves results |
| `src/dbscan_precheck.py` | The early check of how DBSCAN groups this data |
| `notebooks/01_kmeans_baseline_ar.ipynb` | Colab notebook for the K-Means baseline alone |
| `notebooks/02_dbscan_vs_kmeans_ar.ipynb` | **Main file**: the full comparison in Colab |
| `results/*/runs.csv` | Every full-data run (5 seeds each); `summary.csv` holds means and standard deviations |

See [docs/project_overview.md](docs/project_overview.md) for the full experiment design and a summary of the paper. See [docs/replication_spec.md](docs/replication_spec.md) for exactly what we build, including every setting from the paper and our decision on each gap.

## Repository layout

```
.
├── data/
│   ├── raw/            # Original dataset (not committed; see data/README.md)
│   └── processed/      # Cleaned / standardized data (not committed)
├── docs/
│   ├── paper/          # Original paper (Zhang et al., 2025, PLOS One)
│   ├── proposal/       # Our project proposal deck
│   ├── project_overview.md
│   └── replication_spec.md
├── notebooks/          # Exploratory analysis and experiments
├── src/                # Reusable pipeline code (preprocessing, focal selection, training, evaluation)
├── results/
│   └── figures/        # Plots and tables for the final report
├── requirements.txt
└── CONTRIBUTING.md     # How we work together in this repo
```

## Getting started

1. Clone the repo:
   ```bash
   git clone <repo-url>
   cd dbscan-focal-active-learning
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Download the dataset into `data/raw/` (instructions in [data/README.md](data/README.md)).

## Run the K-Means baseline in Colab

[`notebooks/01_kmeans_baseline_ar.ipynb`](notebooks/01_kmeans_baseline_ar.ipynb) runs the replication of the paper's K-Means model (R3 and R4) from `src/` and plots the results. No local setup is needed: [open it in Colab](https://colab.research.google.com/github/aramey72005/dbscan-focal-active-learning/blob/amber/preprocessing-dbscan-precheck/notebooks/01_kmeans_baseline_ar.ipynb), then choose *Runtime → Run all*.

## Reference

Zhang W, Xia Z, Cai G, Wang J, Dong X (2025). *Enhancing diabetes risk prediction through focal active learning and machine learning models.* PLoS One 20(7): e0327120. https://doi.org/10.1371/journal.pone.0327120

The paper is open access under CC BY 4.0, and a copy is in [docs/paper/](docs/paper/).
