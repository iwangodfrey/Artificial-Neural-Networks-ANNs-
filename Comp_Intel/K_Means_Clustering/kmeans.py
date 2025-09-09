import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from config import *

def load_data():
    dataset_path = os.path.join(DATASET_DIR, DATASET_FILENAME)
    
    columns = ['party', 'handicapped-infants', 'water-project-cost-sharing',
               'adoption-of-the-budget-resolution', 'physician-fee-freeze',
               'el-salvador-aid', 'religious-groups-in-schools',
               'anti-satellite-test-ban', 'aid-to-nicaraguan-contras',
               'mx-missile', 'immigration', 'synfuels-corporation-cutback',
               'education-spending', 'superfund-right-to-sue', 'crime',
               'duty-free-exports', 'export-administration-act-south-africa']
    
    data = pd.read_csv(dataset_path, names=columns)
    
    data['party'] = data['party'].map({'democrat': 0, 'republican': 1})
    
    for col in columns[1:]:
        data[col] = data[col].map({'y': 1, 'n': 0, '?': 0.5})
    
    X = data.iloc[:, 1:].values
    y = data.iloc[:, 0].values
    feature_names = columns[1:]
    
    return X, y, feature_names

def find_optimal_k(X):
    inertia_values = []
    k_values = range(1, MAX_K + 1)
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        kmeans.fit(X)
        inertia_values.append(kmeans.inertia_)
    
    plt.figure(figsize=FIGURE_SIZE)
    plt.plot(k_values, inertia_values, 'bo-')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method for Optimal K')
    plt.grid(True)
    plt.xticks(k_values)
    
    elbow_plot_path = os.path.join(KMEANS_RESULTS_DIR, 'elbow_method.png')
    plt.savefig(elbow_plot_path)
    plt.close()
    
    return inertia_values, k_values

def visualize_clusters(X, labels, k):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    plt.figure(figsize=FIGURE_SIZE)
    
    colors = ['purple', 'green']
    
    for i in range(k):
        plt.scatter(X_pca[labels == i, 0], X_pca[labels == i, 1], 
                   color=colors[i], marker='o', s=50, alpha=0.8, label=f'Cluster {i}')
    
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
    kmeans.fit(X)
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], c='red', marker='X', s=100, label='Centroids')
    
    plt.title(f'K-Means Clustering (K={k})')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend()
    
    clusters_plot_path = os.path.join(KMEANS_RESULTS_DIR, f'clusters_k{k}.png')
    plt.savefig(clusters_plot_path)
    plt.close()

def create_contingency_heatmap(y, labels, k):
    contingency = pd.DataFrame({'Party': y, 'Cluster': labels})
    
    contingency_table = pd.crosstab(
        contingency['Cluster'], 
        contingency['Party'], 
        rownames=['Cluster'], 
        colnames=['Party'],
        margins=True
    )
    
    contingency_table = contingency_table.rename(columns={0: 'Democrat', 1: 'Republican'})
    
    plt.figure(figsize=FIGURE_SIZE)
    
    heatmap_data = contingency_table.iloc[:-1, :2]
    
    sns.heatmap(heatmap_data, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Cluster vs. Party Distribution (K={k})')
    plt.tight_layout()
    
    heatmap_path = os.path.join(KMEANS_RESULTS_DIR, f'contingency_heatmap_k{k}.png')
    plt.savefig(heatmap_path)
    plt.close()

def run_kmeans(X, y, k):
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
    labels = kmeans.fit_predict(X)
    
    silhouette = silhouette_score(X, labels)
    
    visualize_clusters(X, labels, k)
    
    create_contingency_heatmap(y, labels, k)
    
    return labels, silhouette

def main():
    os.makedirs(KMEANS_RESULTS_DIR, exist_ok=True)
    
    X, y, feature_names = load_data()
    
    inertia_values, k_values = find_optimal_k(X)
    
    k = 2
    print(f"Running K-Means with K={k}")
    labels, silhouette = run_kmeans(X, y, k)
    print(f"Silhouette Score for K={k}: {silhouette:.4f}")
    
    contingency = pd.DataFrame({'Party': y, 'Cluster': labels})
    contingency_table = pd.crosstab(
        contingency['Cluster'], 
        contingency['Party'], 
        rownames=['Cluster'], 
        colnames=['Party'],
        margins=True
    )
    contingency_table = contingency_table.rename(columns={0: 'Democrat', 1: 'Republican'})
    
    dem_total = contingency_table.loc['All', 'Democrat']
    rep_total = contingency_table.loc['All', 'Republican']
    
    for i in range(k):
        if i in contingency_table.index:
            contingency_table.loc[i, 'Dem %'] = contingency_table.loc[i, 'Democrat'] / dem_total * 100
            contingency_table.loc[i, 'Rep %'] = contingency_table.loc[i, 'Republican'] / rep_total * 100
    
    print(f"Contingency Table for K={k}:")
    print(contingency_table)

if __name__ == "__main__":
    main()
