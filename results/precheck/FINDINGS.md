# DBSCAN pre-check: findings (replication spec §4)

Run on the 10,000-row stratified dev subset of the training pool, after the paper-faithful preprocessing: "No Info" rows, duplicates and IQR outliers removed. Features are standardized, and L2-normalized as in spec §3–4, unless noted.
To reproduce, run `python src/preprocess.py` and then `python src/dbscan_precheck.py`, both from `src/`.

| File | What it holds |
|---|---|
| `k_distance.png`, `dbscan_grid.csv` | Coarse grid around the k-distance knee, per the spec |
| `dbscan_fine_sweep.csv` | Finer eps steps (0.50–1.20 × knee) |
| `hdbscan_check.csv` | HDBSCAN |
| `cluster_makeup.csv` | What defines the largest clusters |
| `option_a_grid.csv` | Option A: continuous features only |
| `summary.json` | Totals, the spec-rule picks, and K-Means references |

## Bottom line

**With the current spec (all 8 features, cosine space), DBSCAN finds no real density clusters.** It just splits the data along gender × hypertension × heart_disease, and it puts diabetic patients in the noise, which the spec never picks as foci. Clustering on continuous features only (Option A) stops the category splitting, but still gives only a few clusters. It does show one useful property: in plain z-score space, **DBSCAN's noise points are 40–55% diabetic**. The team needs to choose a design before the DBSCAN arm is built.

## What we saw (all 8 features, the spec setup)

1. **The k-distance plot has no clear bend.** The curve rises smoothly; the only "knee" is the last few outliers.

2. **DBSCAN jumps from mostly noise to a few large clusters, with no useful setting in between.** For example, with `min_samples = 16`:

   | eps (× knee) | clusters | noise | largest cluster | silhouette |
   |---|---|---|---|---|
   | 0.50 | 27 | 77% | 5% | 0.30 |
   | 0.65 | 31 | 36% | 27% | −0.08 |
   | 0.75 | 12 | 16% | 47% | 0.00 |
   | 1.00 | 6 | 0.4% | 54% | 0.15 |

   - **No grid setting passes the spec rule** (noise ≤ 10%, at least 20 clusters, best silhouette).
   - **In the fine sweep, only `min_samples = 4` passes**, near the knee: 28 clusters, 3% noise. But its silhouette is **−0.21**, meaning the clusters are worse than a random split, and one cluster holds 52% of the points.

3. **The clusters copy the binary features.** At the k = 16 knee:

   | gender | hypertension | heart disease | share of points | share diabetic |
   |---|---|---|---|---|
   | female | no | no | 54% | 4% |
   | male | no | no | 34% | 7% |
   | female | yes | no | 5% | 16% |
   | mixed | no | yes | 3% | 21% |
   | male | yes | no | 3% | 20% |
   | mixed | yes | yes | 1% | 26% |

   K-Means with k = 200 also mostly follows these categories (stratum purity 0.74).

4. **Diabetic patients sit in the sparse regions.** Noise points are **10–26% diabetic**, versus **3–7%** in clusters (the base rate is 6.9%). The spec never picks noise points as foci, so DBSCAN's foci would under-sample diabetics.

5. **The 200-foci rule would mostly be farthest-point sampling.** DBSCAN never gives 200 clusters at a reasonable noise rate, so most foci would come from the farthest-point top-up inside a few giant clusters.

6. **HDBSCAN doesn't fix it.** It finds the same 3–8 category clusters, with 54–88% of points in one.

## Option A: continuous features only (age, BMI, HbA1c, glucose)

- **The category splitting stops.** Stratum purity drops to about 0.32, which is just the share of the largest category combination, so the clusters no longer follow categories.
- **Cosine (L2-normalized) space is worse.** With only 4 features, normalizing removes most of the information, and DBSCAN gives one giant cluster at the knee.
- **Plain z-score (Euclidean) space is the most promising so far:**

  | min_samples | eps (× knee) | clusters | noise | largest | silhouette | noise share diabetic |
  |---|---|---|---|---|---|---|
  | 8 | 0.75 | 26 | 10.8% | 37% | 0.00 | 26% |
  | 8 | 1.00 | 10 | 2.7% | 37% | **0.12** | **55%** |
  | 16 | 1.00 | 7 | 3.9% | 38% | **0.17** | **40%** |
  | 32 | 0.75 | 6 | 13.1% | 37% | **0.16** | 19% |

  - **These are the only positive-silhouette settings with low noise** across every check.
  - **Noise there is 40–55% diabetic.** DBSCAN's outlier detection picks out exactly the patients with extreme HbA1c and glucose.
  - **The catch: there are still only 7–10 clusters**, so foci would again come mostly from the top-up, and none of these settings meets the "20 or more clusters" rule.

## Options for the team

| Option | What changes | Trade-off |
|---|---|---|
| **A. Continuous features only** | §3 and §4 input space, for **both** methods (K-Means too, to stay fair) | Stops the category splitting, but gives few clusters. Works best in plain z-score space, which departs from the paper's cosine setup. |
| **B. Cluster within each category group** (hypertension × heart_disease) | §4 | Uses the categories directly. More complex to build, and each group may still lack density structure. |
| **C. Allow noise points as foci** (for example, the noise points closest to dense regions) | §4 noise row | Directly targets the diabetic-rich noise. Combined with A, this is the clearest way DBSCAN could beat K-Means on recall. |
| **D. Keep the spec and report the negative result** | Add a silhouette > 0 requirement; run R7 as a main run | An honest result, but weak if it's the only finding. |

**Suggestion: A + C.** Cluster on the 4 continuous features in z-score space, and let noise points be foci. That ties straight to the project's hypothesis, that DBSCAN handles noise and outliers better than K-Means. K-Means must then use the same 4 features and the same z-score space, so the only difference between the two arms stays the clustering method. Run this design on the dev subset before updating the spec.
