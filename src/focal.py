"""Focal sample selection (replication spec §3-4).

Every method takes the standardized feature matrix of the training pool and
returns the row positions of exactly `n_foci` foci. The rest of the pipeline
does not care which method produced them; that is the one thing that differs
between the two experiment arms.
"""

from functools import partial

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from preprocess import CONTINUOUS, FEATURES

N_FOCI = 200  # paper p. 11, 17

# DBSCAN arm (results/precheck/FINDINGS.md, options A + C).
DBSCAN_INPUT = [FEATURES.index(f) for f in CONTINUOUS]  # clustering input: continuous features
DBSCAN_MIN_SAMPLES = 16
NOISE_FOCI_SHARE = 0.25  # 50 of the 200; the rest come from clusters
MEDOID_SAMPLE = 2_000


def kmeans_foci(Z, n_foci=N_FOCI, seed=0, n_init=10):
    """Paper's method (Eq. 2-5): cosine K-Means, then the real sample closest to each centroid.

    Rows are L2-normalized first; on unit vectors, Euclidean K-Means ranks points
    the same way cosine similarity does.
    """
    X = normalize(Z)
    km = KMeans(n_clusters=n_foci, n_init=n_init, random_state=seed).fit(X)
    centroids = normalize(km.cluster_centers_)

    foci = []
    for c in range(n_foci):
        members = np.flatnonzero(km.labels_ == c)
        foci.append(members[np.argmax(X[members] @ centroids[c])])
    return np.asarray(foci)


def k_distances(X, k):
    # n_neighbors=k includes the point itself, matching how sklearn's DBSCAN counts min_samples.
    dist, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    return np.sort(dist[:, -1])


def knee(sorted_d):
    """Point farthest from the straight line joining the curve's ends."""
    x = np.linspace(0, 1, len(sorted_d))
    y = (sorted_d - sorted_d[0]) / (sorted_d[-1] - sorted_d[0])
    return float(sorted_d[np.argmax(x - y)])


def medoid(X, rng):
    """Position of the point with the smallest total distance to the others (on a sample)."""
    sample = rng.permutation(len(X))[:MEDOID_SAMPLE]
    return sample[np.argmin(pairwise_distances(X[sample]).sum(axis=1))]


def farthest_points(X, start, n):
    """Greedy spread: `start`, then repeatedly the point farthest from those already chosen."""
    chosen = [start]
    dist = np.linalg.norm(X - X[start], axis=1)
    dist[start] = -1
    for _ in range(n - 1):
        chosen.append(int(np.argmax(dist)))
        dist = np.minimum(dist, np.linalg.norm(X - X[chosen[-1]], axis=1))
        dist[chosen] = -1
    return np.asarray(chosen)


def allocate(sizes, n):
    """Split n foci across clusters by size, at least 1 each; keep the n largest if there are more."""
    largest = np.argsort(-sizes)[:n]
    quota = np.zeros(len(sizes), dtype=int)
    quota[largest] = 1
    extra = n - len(largest)
    share = sizes[largest] / sizes[largest].sum() * extra
    whole = np.floor(share).astype(int)
    quota[largest] += whole
    leftover = extra - whole.sum()
    quota[largest[np.argsort(-(share - whole))[:leftover]]] += 1
    return quota


def dbscan_foci(Z, n_foci=N_FOCI, seed=0, n_noise=None, info=None, min_samples=DBSCAN_MIN_SAMPLES):
    """Our method: DBSCAN on the continuous features in z-score space (spec §4).

    Exactly n_foci: up to n_noise spread-out noise points (default 25% of n_foci),
    the rest shared across clusters by size (each cluster's medoid, then its most
    spread-out points). Labels are never used. eps is the k-distance knee of the pool.
    """
    if n_noise is None:
        n_noise = int(n_foci * NOISE_FOCI_SHARE)
    X = Z[:, DBSCAN_INPUT]
    eps = knee(k_distances(X, min_samples))
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    rng = np.random.default_rng(seed)

    noise = np.flatnonzero(labels == -1)
    n_noise = min(n_noise, len(noise))
    foci = []
    if n_noise:
        foci.append(noise[farthest_points(X[noise], int(rng.integers(len(noise))), n_noise)])

    clusters = [np.flatnonzero(labels == c) for c in range(labels.max() + 1)]
    sizes = np.array([len(c) for c in clusters])
    for members, quota in zip(clusters, allocate(sizes, n_foci - n_noise)):
        if quota:
            foci.append(members[farthest_points(X[members], int(medoid(X[members], rng)), quota)])

    if info is not None:
        info.update(
            eps=round(eps, 4),
            min_samples=min_samples,
            n_clusters=len(clusters),
            noise_rate=round(float((labels == -1).mean()), 4),
            largest_cluster_share=round(float(sizes.max() / len(labels)), 4),
            noise_foci=n_noise,
        )
    return np.concatenate(foci)


def gmm_foci(Z, n_foci=N_FOCI, seed=0, info=None):
    """Alternative: Gaussian mixture with n_foci components, the paper's other suggestion.

    Same input as K-Means (all features, L2-normalized rows), but each component is an
    ellipse with its own covariance. Each focus is the real point assigned to a component
    that is closest to its mean in Mahalanobis distance; a component with no assigned
    points takes the unchosen point it is most responsible for.
    """
    X = normalize(Z)
    gmm = GaussianMixture(n_components=n_foci, covariance_type="full", reg_covar=1e-3, random_state=seed).fit(X)
    labels = gmm.predict(X)
    chosen = np.zeros(len(X), dtype=bool)
    foci = []
    empty = []
    for c in range(n_foci):
        members = np.flatnonzero(labels == c)
        if len(members) == 0:
            empty.append(c)
            continue
        y = (X[members] - gmm.means_[c]) @ gmm.precisions_cholesky_[c]
        f = members[np.argmin((y**2).sum(axis=1))]
        foci.append(f)
        chosen[f] = True
    if empty:
        resp = gmm.predict_proba(X)
        for c in empty:
            r = np.where(chosen, -1, resp[:, c])
            f = int(np.argmax(r))
            foci.append(f)
            chosen[f] = True
    if info is not None:
        info.update(empty_components=len(empty), converged=bool(gmm.converged_))
    return np.asarray(foci)


def random_foci(Z, n_foci=N_FOCI, seed=0, info=None):
    """Control: n_foci rows picked uniformly at random, with no clustering."""
    return np.random.default_rng(seed).choice(len(Z), size=n_foci, replace=False)


METHODS = {
    "random": random_foci,
    "gmm": gmm_foci,
    "kmeans": kmeans_foci,
    "dbscan": dbscan_foci,
    "dbscan_no_noise": partial(dbscan_foci, n_noise=0),
    # min_samples = 2 x the 4 clustering features, instead of 2 x all 8.
    "dbscan_ms8": partial(dbscan_foci, min_samples=8),
}


def select_foci(method, Z, n_foci=N_FOCI, seed=0, info=None, n_init=10):
    """Run the chosen selection method and check it returned exactly n_foci different patients."""
    kwargs = {"n_init": n_init} if method == "kmeans" else {"info": info}
    foci = METHODS[method](Z, n_foci=n_foci, seed=seed, **kwargs)
    if len(set(foci)) != n_foci:
        raise ValueError(f"{method} returned {len(set(foci))} unique foci, expected {n_foci}")
    return foci
