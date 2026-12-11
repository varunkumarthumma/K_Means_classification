"""Helper functions for the K-Means Streamlit app (logic taken from the notebook)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

DEFAULT_SCORES = [35, 40, 42, 45, 55, 60, 65, 80, 85, 90]
DEFAULT_CENTROIDS = [40, 60, 85]


def manual_kmeans(scores, centroids, max_iter=20):
    """Step-by-step 1-D K-Means (distance -> assign -> update centroids).

    Returns a list of iterations; each has the distance/assignment table,
    the old centroids and the updated centroids.
    """
    scores = np.asarray(scores, dtype=float)
    centroids = np.asarray(centroids, dtype=float)
    k = len(centroids)
    history = []
    for it in range(1, max_iter + 1):
        dist = np.abs(scores[:, None] - centroids[None, :])
        assign = dist.argmin(axis=1)
        table = pd.DataFrame(dist, columns=[f"d{i+1}" for i in range(k)])
        table.insert(0, "Score", scores)
        table["Cluster"] = assign + 1
        new_centroids = np.array([
            scores[assign == i].mean() if np.any(assign == i) else centroids[i]
            for i in range(k)
        ])
        history.append({
            "iteration": it,
            "table": table,
            "old_centroids": centroids.copy(),
            "new_centroids": new_centroids,
        })
        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids
    return history


def run_sklearn_kmeans(scores, k, seed=42, n_init=10):
    X = np.asarray(scores, dtype=float).reshape(-1, 1)
    model = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
    labels = model.fit_predict(X)
    sil = silhouette_score(X, labels) if 1 < k < len(X) else float("nan")
    return model, labels, sil


def interpret_silhouette(score):
    """Same thresholds as the notebook."""
    if np.isnan(score):
        return "Not defined"
    if score > 0.7:
        return "Excellent clustering"
    if score > 0.5:
        return "Good clustering"
    if score > 0:
        return "Moderate clustering"
    return "Poor clustering"


def name_clusters(centroids):
    """Rank clusters by centroid; for k=3 use Poor / Average / Excellent."""
    order = np.argsort(np.ravel(centroids))
    k = len(order)
    names = {3: ["Poor", "Average", "Excellent"], 2: ["Low", "High"]}.get(
        k, [f"Level {i+1}" for i in range(k)]
    )
    return {int(c): names[r] for r, c in enumerate(order)}


def elbow_data(scores, k_max=6, seed=42):
    X = np.asarray(scores, dtype=float).reshape(-1, 1)
    k_max = min(k_max, len(X) - 1)
    rows = []
    for k in range(2, k_max + 1):
        m = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X)
        rows.append({"k": k, "Inertia": m.inertia_,
                     "Silhouette": silhouette_score(X, m.labels_)})
    return pd.DataFrame(rows)
