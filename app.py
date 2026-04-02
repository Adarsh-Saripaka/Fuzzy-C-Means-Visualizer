import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

st.title("Fuzzy C-Means (FCM) Visualizer")

# -------------------------------
# FILE INPUT
# -------------------------------
uploaded_file = st.file_uploader("Upload Dataset (CSV or Excel)", type=["csv", "xlsx"])

if uploaded_file is not None:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.write("### Dataset Preview")
    st.dataframe(df)

    # Extract numeric columns (X, Y)
    data = df.select_dtypes(include=[np.number]).values

    n = len(data)

    # -------------------------------
    # PARAMETERS
    # -------------------------------
    c = st.sidebar.slider("Number of Clusters", 2, 5, 2)
    m = st.sidebar.slider("Fuzziness (m)", 1.5, 3.0, 2.0)

    # -------------------------------
    # INITIALIZE MEMBERSHIP MATRIX
    # -------------------------------
    np.random.seed(42)
    U = np.random.dirichlet(np.ones(c), size=n)

    # -------------------------------
    # FUNCTIONS
    # -------------------------------
    def compute_centers(U, data, m):
        um = U ** m
        return (um.T @ data) / np.sum(um.T, axis=1, keepdims=True)

    def compute_distance(data, centers):
        dist = np.zeros((len(data), len(centers)))
        for i in range(len(data)):
            for j in range(len(centers)):
                dist[i][j] = np.linalg.norm(data[i] - centers[j])
        return dist

    def update_membership(dist, m):
        new_U = np.zeros_like(dist)
        for i in range(len(dist)):
            for j in range(len(dist[0])):
                denom = sum((dist[i][j]/dist[i][k])**(2/(m-1)) for k in range(len(dist[0])))
                new_U[i][j] = 1 / denom
        return new_U

    # -------------------------------
    # ITERATION CONTROL
    # -------------------------------
    max_iter = st.sidebar.slider("Max Iterations", 1, 50, 10)

    for _ in range(max_iter):
        centers = compute_centers(U, data, m)
        dist = compute_distance(data, centers)
        U = update_membership(dist, m)

    # -------------------------------
    # OUTPUTS
    # -------------------------------

    st.write("### Final Cluster Centers")
    st.write(centers)

    st.write("### Final Membership Matrix")
    st.dataframe(pd.DataFrame(U))

    # Assign final cluster (max membership)
    cluster_labels = np.argmax(U, axis=1)

    st.write("### Cluster Assignment")
    st.write(cluster_labels)

    # -------------------------------
    # VISUALIZATION
    # -------------------------------
    st.write("### Visualization")

    fig, ax = plt.subplots()

    scatter = ax.scatter(data[:,0], data[:,1], c=cluster_labels, cmap='viridis', s=100)

    ax.scatter(centers[:,0], centers[:,1], c='red', marker='X', s=200, label='Centers')

    ax.set_title("Fuzzy C-Means Clustering")
    ax.legend()

    st.pyplot(fig)

else:
    st.info("Please upload a dataset file to proceed.")