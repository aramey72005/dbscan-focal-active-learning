# Remaining work

Checklist for finishing the project, based on the instructor's proposal feedback and presentation questions. Tick items off as they're done.

## 1. Experiments

- [x] **Random foci.** Same pipeline, 200 foci picked at random, 5 seeds. Tests whether pre-clustering helps at all. *(feedback: try other algorithms)*
  Result (`results/alternatives/`): recall 0.500, F1 0.651, PR-AUC 0.747, the same as K-Means (F1 0.651) and DBSCAN (F1 0.648); no difference is significant (p > 0.1). Pre-clustering gave no measurable benefit on this data.
- [x] **GMM foci.** Gaussian mixture clustering, the paper's other suggested method, 5 seeds. *(feedback: try other algorithms)*
  Result (`results/alternatives/`): recall 0.495, F1 0.650, PR-AUC 0.740, the same as K-Means, DBSCAN and random foci. No difference from K-Means or DBSCAN is significant. Against random, recall is 0.005 lower (p = 0.02, unadjusted for multiple comparisons, about 3 patients). Same input as K-Means (8 features, L2-normalized), 200 full-covariance components; all converged, none empty.
- [ ] **Agglomerative foci** (optional). A third clustering method, 5 seeds. *(feedback: try other algorithms)*
- [x] **DBSCAN `min_samples` check.** Rerun DBSCAN with `min_samples` = 8 (2 × 4 features) to see if 16 matters. *(presentation question: where did hyperparameters come from)*
  Result (`results/alternatives/`, run `DB-ms8`): on the full pool, 32 clusters and 3.6% noise (vs. 16 clusters and 3.2% with 16); foci about 23% diabetic. Recall 0.496, F1 0.652, PR-AUC 0.751, the same as R5 (F1 0.648) and R4 (F1 0.651); no difference is significant (p > 0.1). The choice of 16 doesn't affect the conclusion.
- [x] **Small label budget** (optional). Stop at about 1,000 labels to see if foci matter more with fewer labels.
  Result (`results/small_budget/`): K-Means, DBSCAN, GMM and random foci, 5 seeds each, 1,000 labels. F1 0.636–0.652 and recall 0.486–0.501; no clustering method beats random. DBSCAN's labeled set stays 49% diabetic (others 30–32%), yet its scores don't improve; its recall is 0.009 below random (p = 0.014, unadjusted). GMM is unstable at this budget (F1 std 0.029). Fewer labels lowers PR-AUC (about 0.69 vs. 0.75), so the budget matters but the focal selection method still doesn't.
- [ ] **Second dataset** (optional). PIMA: ceiling first, then DBSCAN pre-check, then K-Means vs. DBSCAN vs. random.
- [ ] **Update the comparison notebook and slide** with the new runs.

## 2. Team and code

- [ ] **Review and merge PR #2**, the K-Means baseline. *(Nairuti and Jonus)*
- [ ] **Agree on the DBSCAN design** as a team: 4 continuous features, z-score space, 150 cluster + 50 noise foci.
- [ ] **Update spec §4** in `docs/replication_spec.md` to describe the agreed DBSCAN design.
- [ ] **Open a PR for `amber/dbscan-focal`** once PR #2 is merged.
- [ ] **Point both notebooks at `main`** (`BRANCH` setting) after merging.

## 3. Report

- [ ] **Motivation.** Why focal active learning uses pre-clustering (cold start, coverage of patient types), and why we tried DBSCAN (paper's future work, noise handling). *(feedback: motivation, why DBSCAN)*
- [ ] **Method.** The pipeline, with step 2 (choosing foci) as the only difference between K-Means and DBSCAN.
- [ ] **Hyperparameters.** Where each came from: paper, tuned, or chosen by us, including weak spots (`min_samples`, the 150/50 split, equal score weights). *(presentation question)*
- [ ] **Results.** Main comparison, foci-count ablation, iterative foci, and any runs from section 1. *(feedback: ablation on k, iterative approach)*
- [ ] **Why DBSCAN didn't help.** The recall limit (0.497 with every label), the overlap between diabetic and non-diabetic patients, and the foci evening out in the loop.
- [ ] **Replication gap.** Why the paper's 0.947 recall isn't reachable on this data.
- [ ] **Limitations.** DBSCAN uses 4 features and K-Means 8; one dataset; 5 seeds; design choices not tuned.
- [ ] **Future work.** Other datasets, better features, smaller budgets, learned representations.
- [ ] **References.** Verify, then cite: Zhang et al. (2025), Ester et al. (1996), Nguyen & Smeulders (2004), Settles (2009). *(feedback: include the reference)*
