import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from kmeans_utils import (DEFAULT_CENTROIDS, DEFAULT_SCORES, elbow_data,
                          interpret_silhouette, manual_kmeans, name_clusters,
                          run_sklearn_kmeans)

st.set_page_config(page_title="K-Means Student Clustering", page_icon="🎓", layout="wide")
PALETTE = ["#e4572e", "#17bebb", "#7768ae", "#f3a712", "#2e86ab", "#76b041"]


def strip_plot(scores, labels, centers, names, title):
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for c in sorted(set(labels)):
        pts = scores[labels == c]
        ax.scatter(pts, np.zeros(len(pts)), s=140, color=PALETTE[c % len(PALETTE)],
                   edgecolor="white", label=names.get(c, f"Cluster {c}"), zorder=3)
    ax.scatter(centers, np.zeros(len(centers)), marker="X", s=320, color="black",
               label="Centroid", zorder=4)
    for x in centers:
        ax.annotate(f"{x:.1f}", (x, 0), textcoords="offset points", xytext=(0, 16),
                    ha="center", fontsize=9, fontweight="bold")
    ax.axhline(0, color="#ccc", lw=1, zorder=1)
    ax.set_yticks([])
    ax.set_xlabel("Student Score")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=k_legend(names) + 1, frameon=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def k_legend(names):
    return len(names)


# ---------------- Sidebar ----------------
st.sidebar.header("⚙️ Settings")
source = st.sidebar.radio("Data source", ["Notebook example", "Type my own scores",
                                           "Upload CSV", "Random scores"])

if source == "Notebook example":
    scores = np.array(DEFAULT_SCORES)
elif source == "Type my own scores":
    txt = st.sidebar.text_area("Comma-separated scores (0-100)", ", ".join(map(str, DEFAULT_SCORES)))
    try:
        scores = np.array([float(x) for x in txt.replace("\n", ",").split(",") if x.strip()])
    except ValueError:
        st.sidebar.error("Please enter numbers only.")
        st.stop()
elif source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV with a numeric column", type="csv")
    if up is None:
        st.info("Upload a CSV file in the sidebar to continue.")
        st.stop()
    raw = pd.read_csv(io.BytesIO(up.getvalue()))
    num_cols = raw.select_dtypes("number").columns.tolist()
    if not num_cols:
        st.sidebar.error("No numeric column found.")
        st.stop()
    col = st.sidebar.selectbox("Score column", num_cols)
    scores = raw[col].dropna().to_numpy()
else:
    n = st.sidebar.slider("Number of students", 10, 200, 30)
    seed_r = st.sidebar.number_input("Random seed", 0, 9999, 1)
    rng = np.random.default_rng(int(seed_r))
    scores = np.clip(np.concatenate([rng.normal(42, 6, n // 3), rng.normal(62, 6, n // 3),
                                     rng.normal(85, 5, n - 2 * (n // 3))]), 0, 100).round()

if len(scores) < 3:
    st.error("Need at least 3 data points.")
    st.stop()

k = st.sidebar.slider("Number of clusters (k)", 2, min(6, len(scores) - 1), 3)
seed = st.sidebar.number_input("random_state", 0, 9999, 42)

# ---------------- Header ----------------
st.title("🎓 K-Means Clustering – Student Performance")
st.caption("Group students into performance levels (Poor / Average / Excellent) with K-Means. "
           "Built from the notebook example: manual steps → scikit-learn → silhouette score.")

tabs = st.tabs(["📋 Dataset", "✍️ Manual K-Means", "🤖 scikit-learn", "📈 Evaluation"])

# ---------------- Dataset ----------------
with tabs[0]:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(pd.DataFrame({"Score": scores}), width="stretch", height=300)
    with c2:
        st.metric("Students", len(scores))
        m1, m2, m3 = st.columns(3)
        m1.metric("Min", f"{scores.min():.0f}")
        m2.metric("Mean", f"{scores.mean():.1f}")
        m3.metric("Max", f"{scores.max():.0f}")
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.hist(scores, bins=10, color="#2e86ab", edgecolor="white")
        ax.set_xlabel("Score"); ax.set_ylabel("Count")
        fig.tight_layout()
        st.pyplot(fig)

# ---------------- Manual ----------------
with tabs[1]:
    st.markdown("**Step 1 – pick initial centroids → Step 2 – measure distance `|x − c|` → "
                "Step 3 – assign nearest → Step 4 – recompute means → repeat until stable.**")
    default_c = DEFAULT_CENTROIDS if k == 3 else list(np.quantile(scores, np.linspace(0.1, 0.9, k)).round(1))
    cols = st.columns(k)
    init = [cols[i].number_input(f"Initial C{i+1}", value=float(default_c[i]), key=f"c{k}_{i}")
            for i in range(k)]
    history = manual_kmeans(scores, init)
    for h in history:
        with st.expander(f"Iteration {h['iteration']}", expanded=(h["iteration"] == 1)):
            st.dataframe(h["table"].round(2), width="stretch")
            st.write("Centroids:",
                     {f"C{i+1}": f"{o:.2f} → {n:.2f}"
                      for i, (o, n) in enumerate(zip(h["old_centroids"], h["new_centroids"]))})
    last = history[-1]
    st.success(f"Converged after {len(history)} iteration(s). "
               f"Final centroids: {np.round(last['new_centroids'], 2).tolist()}")

# ---------------- sklearn ----------------
model, labels, sil = run_sklearn_kmeans(scores, k, seed)
centers = model.cluster_centers_.ravel()
names = name_clusters(centers)

with tabs[2]:
    result = pd.DataFrame({"Score": scores, "Cluster": labels,
                           "Level": [names[l] for l in labels]}).sort_values("Score")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(result, width="stretch", height=360)
        st.download_button("⬇️ Download results (CSV)", result.to_csv(index=False),
                           "kmeans_results.csv", "text/csv")
    with c2:
        st.pyplot(strip_plot(scores, labels, centers, names, "K-Means Clustering"))
        summary = result.groupby("Level")["Score"].agg(["count", "min", "mean", "max"]).round(1)
        st.dataframe(summary.sort_values("mean"), width="stretch")
    st.subheader("🔮 Predict a new student")
    new = st.slider("Score", 0, 100, 70)
    pred = int(model.predict([[new]])[0])
    st.info(f"Score **{new}** belongs to cluster **{pred}** → **{names[pred]}**")

# ---------------- Evaluation ----------------
with tabs[3]:
    st.metric("Silhouette score", f"{sil:.4f}")
    verdict = interpret_silhouette(sil)
    (st.success if sil > 0.5 else st.warning)(verdict)
    st.caption("> 0.7 excellent · > 0.5 good · > 0 moderate · ≤ 0 poor")
    st.subheader("Choosing k")
    ed = elbow_data(scores, seed=int(seed))
    if not ed.empty:
        c1, c2 = st.columns(2)
        fig, ax = plt.subplots(figsize=(4.5, 3))
        ax.plot(ed["k"], ed["Inertia"], "o-", color="#e4572e")
        ax.set_xlabel("k"); ax.set_ylabel("Inertia"); ax.set_title("Elbow method")
        fig.tight_layout(); c1.pyplot(fig)
        fig, ax = plt.subplots(figsize=(4.5, 3))
        ax.plot(ed["k"], ed["Silhouette"], "o-", color="#17bebb")
        ax.set_xlabel("k"); ax.set_ylabel("Silhouette"); ax.set_title("Silhouette vs k")
        fig.tight_layout(); c2.pyplot(fig)
        st.dataframe(ed.round(4), width="stretch")
