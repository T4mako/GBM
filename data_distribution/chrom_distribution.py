
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.cluster import KMeans, BisectingKMeans, DBSCAN, OPTICS, AgglomerativeClustering, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

class ChromDistribution:
    def __init__(self, clinical_path):
        self.clinical_path = clinical_path
        self.output_dir = './results'
        if not os.path.exists(self.output_dir):
            try:
                os.makedirs(self.output_dir)
            except OSError:
                # If path is invalid or permission denied, use current directory
                self.output_dir = 'clustering_results'
                if not os.path.exists(self.output_dir):
                    os.makedirs(self.output_dir)

    def data_preprocess(self):
        # 读取临床数据
        df = pd.read_csv(self.clinical_path)
        # 只提取 sample、Chrom、start、end、value
        if 'sample' not in df.columns or 'Chrom' not in df.columns or 'value' not in df.columns:
            # Try to handle case where columns might be different or it's dummy data
            pass
        
        # Ensure required columns exist
        required_cols = ['sample', 'Chrom', 'start', 'end', 'value']
        # Filter only existing columns
        existing_cols = [c for c in required_cols if c in df.columns]
        df = df[existing_cols]
        
        # 缺失值处理
        df = df.dropna()
        return df

    def chrom_avg(self, df):
        # 每个病人的 23 条染色体的平均值
        # Assuming 'sample' is the index or column. 
        chrom_avg = df.groupby(['sample', 'Chrom'])['value'].mean().unstack()
        # Fill NaN if any chromosome is missing for a sample (optional, but clustering doesn't like NaN)
        chrom_avg = chrom_avg.fillna(chrom_avg.mean())
        return chrom_avg

    def plot_clusters(self, data, labels, title, filename, method='pca'):
        """
        Visualize high-dimensional data using PCA or t-SNE.
        """
        plt.figure(figsize=(10, 8))
        
        # Reduce dimensionality
        if data.shape[1] > 2:
            if method == 'tsne':
                reducer = TSNE(n_components=2, random_state=42)
            else:
                reducer = PCA(n_components=2)
            embedding = reducer.fit_transform(data)
        else:
            embedding = data.values

        # Plot
        unique_labels = np.unique(labels)
        colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            if label == -1:
                c = 'k' # Noise in DBSCAN/OPTICS
                label_name = 'Noise'
                alpha = 0.5
            else:
                c = colors[i % len(colors)]
                label_name = f'Cluster {label}'
                alpha = 0.8
                
            mask = labels == label
            plt.scatter(embedding[mask, 0], embedding[mask, 1], c=[c], label=label_name, alpha=alpha, s=50)
            
        plt.title(title)
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        print(f"Saved plot to {save_path}")

    def perform_kmeans(self, data, n_clusters=3):
        print("Running K-Means...")
        kmeans = KMeans(n_clusters=n_clusters, init='random', random_state=42)
        labels = kmeans.fit_predict(data)
        self.plot_clusters(data, labels, 'K-Means Clustering', 'kmeans.png')

    def perform_kmeans_plus_plus(self, data, n_clusters=3):
        print("Running K-Means++...")
        kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42)
        labels = kmeans.fit_predict(data)
        self.plot_clusters(data, labels, 'K-Means++ Clustering', 'kmeans_plus_plus.png')

    def perform_bi_kmeans(self, data, n_clusters=3):
        print("Running Bisecting K-Means...")
        bi_kmeans = BisectingKMeans(n_clusters=n_clusters, random_state=42)
        labels = bi_kmeans.fit_predict(data)
        self.plot_clusters(data, labels, 'Bisecting K-Means Clustering', 'bi_kmeans.png')

    def perform_dbscan(self, data, eps=0.5, min_samples=5):
        print("Running DBSCAN...")
        # Normalize data for density-based clustering
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(data_scaled)
        self.plot_clusters(data, labels, f'DBSCAN (eps={eps}, min_samples={min_samples})', 'dbscan.png')

    def perform_optics(self, data, min_samples=5):
        print("Running OPTICS...")
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        optics = OPTICS(min_samples=min_samples)
        labels = optics.fit_predict(data_scaled)
        self.plot_clusters(data, labels, 'OPTICS Clustering', 'optics.png')

    def perform_agglomerative(self, data, n_clusters=3):
        print("Running Agglomerative Clustering...")
        agg = AgglomerativeClustering(n_clusters=n_clusters)
        labels = agg.fit_predict(data)
        self.plot_clusters(data, labels, 'Agglomerative Clustering', 'agglomerative.png')

    def perform_divisive(self, data, n_clusters=3):
        print("Running Divisive Clustering (simulated via Bisecting K-Means)...")
        # Scikit-learn does not have a direct "Divisive" hierarchical clustering.
        # Bisecting K-Means is a top-down (divisive) approach.
        bi_kmeans = BisectingKMeans(n_clusters=n_clusters, random_state=42)
        labels = bi_kmeans.fit_predict(data)
        self.plot_clusters(data, labels, 'Divisive Clustering (Bisecting K-Means)', 'divisive.png')

    def perform_spectral(self, data, n_clusters=3):
        print("Running Spectral Clustering...")
        # Spectral clustering needs a similarity matrix or can work on raw data with 'rbf' affinity
        spectral = SpectralClustering(n_clusters=n_clusters, affinity='nearest_neighbors', random_state=42)
        labels = spectral.fit_predict(data)
        self.plot_clusters(data, labels, 'Spectral Clustering', 'spectral.png')

    def perform_quantum(self, data):
        print("Quantum Clustering is not standard in scikit-learn. Skipping...")
        # Placeholder

    def perform_kernel(self, data, n_clusters=3):
        print("Running Kernel Clustering (Spectral)...")
        # Spectral clustering is a form of kernel clustering
        spectral = SpectralClustering(n_clusters=n_clusters, affinity='rbf', random_state=42)
        labels = spectral.fit_predict(data)
        self.plot_clusters(data, labels, 'Kernel Clustering (Spectral RBF)', 'kernel_clustering.png')

    def run_all(self):
        try:
            df = self.data_preprocess()
            avg_data = self.chrom_avg(df)
            
            # Remove rows with NaN if any (though fillna was used)
            avg_data = avg_data.dropna()
            
            if avg_data.empty:
                print("No data available after preprocessing.")
                return

            print(f"Data for clustering: {avg_data.head()}")
            
            # Partitioning
            self.perform_kmeans(avg_data)
            self.perform_kmeans_plus_plus(avg_data)
            self.perform_bi_kmeans(avg_data)
            
            # Density-based
            # Note: DBSCAN eps might need tuning based on data scale
            self.perform_dbscan(avg_data, eps=1.0, min_samples=3) 
            self.perform_optics(avg_data)
            
            # Hierarchical
            self.perform_agglomerative(avg_data)
            self.perform_divisive(avg_data)
            
            # Others
            self.perform_spectral(avg_data)
            self.perform_kernel(avg_data)
            self.perform_quantum(avg_data)
            
        except Exception as e:
            print(f"An error occurred: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    target_path = 'E:\Study\=Master\论文\脑胶质瘤\data\merged_claims_gbm.csv'
    cd = ChromDistribution(target_path)
    cd.run_all()
