import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.cluster import KMeans, BisectingKMeans, DBSCAN, OPTICS, AgglomerativeClustering, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, MDS
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
import scipy.cluster.hierarchy as sch

# Try importing UMAP, handle if not installed
try:
    import umap.umap_ as umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("UMAP not installed. Skipping UMAP visualizations.")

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
        # 只提取 sample、Chrom、Start、End、value
        if 'sample' not in df.columns or 'Chrom' not in df.columns or 'value' not in df.columns:
            # Try to handle case where columns might be different or it's dummy data
            pass
        
        # Ensure required columns exist
        required_cols = ['sample', 'Chrom', 'Start', 'End', 'value']
        # Filter only existing columns
        existing_cols = [c for c in required_cols if c in df.columns]
        df = df[existing_cols]
        
        # 缺失值处理
        df = df.dropna()
        return df

    def log2_transform(self, df):
        # 删除为 0 的值
        df = df[df['value'] != 0]
        # 对值进行 Log2 转换
        df['value_log2'] = np.log2(df['value'] / 2)
        return df

    # 绘制染色体热图
    def plot_chrom_heatmap(self, chrom_df, title='CNV Heatmap', filename='cnv_heatmap.png', sort_chrom=None, vmin=-2, vmax=2, bin_size=2000000):
        """
        Generate a comprehensive CNV heatmap across all chromosomes with Log2 transformation.
        Uses genomic binning to display segment-level data.
        
        Args:
            sort_chrom (list): List of chromosomes to sort samples by (e.g., ['chr7', 'chr10']). 
                               Sorting is based on the mean Log2 value of the original segments in these chromosomes.
                               Default is None (no sorting).
            vmin, vmax (float): Heatmap color range.
            bin_size (int): Size of genomic bins in base pairs.
        """
        import re
        print("Generating Heatmap...")
        
        # 1. Preprocessing
        # Filter valid values
        chrom_df = chrom_df[chrom_df['value'] > 0].copy()
        # Log2 transform
        chrom_df['value_log2'] = np.log2(chrom_df['value'] / 2)
        
        # 2. Setup Binning
        # Define Bin Size
        BIN_SIZE = bin_size
        
        samples = chrom_df['sample'].unique()
        
        # Sort Chromosomes naturally
        def natural_sort_key(s):
            return [int(text) if text.isdigit() else text.lower()
                    for text in re.split('([0-9]+)', str(s))]
        
        chroms = sorted(chrom_df['Chrom'].unique(), key=natural_sort_key)
        
        heatmap_dfs = []
        chrom_boundaries = [] # To store tick positions
        current_pos = 0
        
        print(f"Binning data (Bin Size: {BIN_SIZE/1e6} MB)...")
        
        # Map sample names to indices for fast matrix filling
        sample_to_idx = {s: i for i, s in enumerate(samples)}
        n_samples = len(samples)
        
        for chrom in chroms:
            cdf = chrom_df[chrom_df['Chrom'] == chrom]
            if cdf.empty:
                continue
                
            max_end = cdf['End'].max()
            n_bins = int(np.ceil(max_end / BIN_SIZE))
            
            # Initialize matrix for this chromosome: (Samples x Bins)
            # Fill with 0 (neutral/white) initially
            chrom_matrix = np.zeros((n_samples, n_bins))
            
            # Fill matrix
            # We iterate over segments.
            # Optimization: Use numpy array for iteration
            data_arr = cdf[['sample', 'Start', 'End', 'value_log2']].values
            
            for row in data_arr:
                s_name = row[0]
                if s_name not in sample_to_idx: continue
                
                s_idx = sample_to_idx[s_name]
                start_pos = row[1]
                end_pos = row[2]
                val = row[3]
                
                # Map to bins
                # Clip to ensure we don't exceed n_bins (though max_end should cover it)
                start_bin = int(start_pos // BIN_SIZE)
                end_bin = int(end_pos // BIN_SIZE)
                
                # Clamp end_bin
                end_bin = min(end_bin, n_bins - 1)
                
                # Fill
                if start_bin <= end_bin:
                    chrom_matrix[s_idx, start_bin:end_bin+1] = val
            
            # Store result
            # Use integer columns temporarily
            chrom_cols = [f"{chrom}_{i}" for i in range(n_bins)]
            hdf = pd.DataFrame(chrom_matrix, index=samples, columns=chrom_cols)
            heatmap_dfs.append(hdf)
            
            # Record boundary for plotting
            chrom_boundaries.append((chrom, current_pos + n_bins // 2)) # Label at center
            current_pos += n_bins

        if not heatmap_dfs:
            print("No data to plot.")
            return

        # Concatenate all chromosomes
        full_heatmap = pd.concat(heatmap_dfs, axis=1)
        print(f"Heatmap matrix shape: {full_heatmap.shape}")

        # 3. Sort Samples
        if sort_chrom:
            print(f"Sorting samples by mean value of: {sort_chrom}")
            # Filter for sort chromosomes in original data
            valid_chroms = [c for c in sort_chrom if c in chrom_df['Chrom'].unique()]
            
            if valid_chroms:
                sort_df = chrom_df[chrom_df['Chrom'].isin(valid_chroms)]
                # Calculate mean per sample
                sample_means = sort_df.groupby('sample')['value_log2'].mean()
                
                # Reindex to match heatmap samples and sort
                # Fill missing samples with lowest value (or 0) to put them at start/end
                sample_means = sample_means.reindex(full_heatmap.index).fillna(0)
                sorted_samples = sample_means.sort_values().index
                full_heatmap = full_heatmap.loc[sorted_samples]
            else:
                print(f"Warning: None of the sort chromosomes {sort_chrom} found in data.")
        else:
            print("No sorting requested (default order).")


        # 打印第一个病人的数据
        print(f"First sample data:\n{full_heatmap.index[0]}:\n{full_heatmap.loc[full_heatmap.index[0]]}")
        
        # 4. Plotting
        plt.figure(figsize=(15, 10))
        
        # Use 'bwr' (Blue-White-Red)
        ax = sns.heatmap(full_heatmap, cmap='bwr', center=0, vmin=vmin, vmax=vmax,
                    cbar_kws={'label': 'Log2(CNV Value)'},
                    xticklabels=False, yticklabels=False) # Hide x and y ticks
        
        plt.title(title)
        plt.xlabel('Chromosome')
        plt.ylabel('Sample')
        
        # Add Custom X-axis labels (Chromosomes)
        ax.set_xticks([x[1] for x in chrom_boundaries])
        ax.set_xticklabels([x[0] for x in chrom_boundaries], rotation=45, ha='right')
        
        # Add vertical lines between chromosomes
        cum_bins = 0
        for hdf in heatmap_dfs:
            cum_bins += hdf.shape[1]
            plt.axvline(cum_bins, color='black', linewidth=0.5, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Heatmap saved to {save_path}")
        
    
    # 计算每个病人的 23 条染色体的平均值
    def chrom_avg(self, df):
        # 每个病人的 23 条染色体的平均值
        # Assuming 'sample' is the index or column. 
        chrom_avg = df.groupby(['sample', 'Chrom'])['value'].mean().unstack()
        # Fill NaN if any chromosome is missing for a sample (optional, but clustering doesn't like NaN)
        chrom_avg = chrom_avg.fillna(chrom_avg.mean())
        return chrom_avg

    # ---------------------------------------------------------
    # 通用可视化函数 (Generic Visualization Functions)
    # ---------------------------------------------------------

    def plot_dim_reduction_scatter(self, embedding, labels, method_name, title_prefix):
        """
        Helper function to plot scatter plot for any dimensionality reduction method.
        """
        plt.figure(figsize=(8, 6))
        unique_labels = np.unique(labels)
        # Generate a colormap
        colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            if label == -1:
                c = 'k' # Noise
                label_name = 'Noise'
                alpha = 0.3
                marker = 'x'
            else:
                c = colors[i % len(colors)]
                label_name = f'Cluster {label}'
                alpha = 0.8
                marker = 'o'
                
            mask = labels == label
            plt.scatter(embedding[mask, 0], embedding[mask, 1], c=[c], label=label_name, 
                        alpha=alpha, s=60, edgecolor='w', marker=marker)
            
        plt.title(f'{title_prefix} - {method_name} Projection')
        plt.xlabel(f'{method_name} 1')
        plt.ylabel(f'{method_name} 2')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'{title_prefix}_{method_name}.png'))
        plt.close()

    def visualize_all_reductions(self, data, labels, title_prefix):
        """
        通用可视化函数：执行多种降维方法并绘制散点图。
        包括：PCA, t-SNE, UMAP, MDS。
        
        Args:
            data: 特征矩阵 (Samples x Features)
            labels: 聚类标签
            title_prefix: 标题前缀 (通常是聚类方法名称)
        """
        print(f"Generating dimensionality reduction plots for {title_prefix}...")
        
        # 1. PCA (Principal Component Analysis)
        # 线性降维，保留最大方差方向。适合观察全局结构。
        if data.shape[1] > 1:
            pca = PCA(n_components=2)
            embedding_pca = pca.fit_transform(data)
            self.plot_dim_reduction_scatter(embedding_pca, labels, "PCA", title_prefix)
        
        # 2. t-SNE (t-Distributed Stochastic Neighbor Embedding)
        # 非线性降维，擅长保留局部结构（即相似的点靠得近）。适合寻找簇。
        # perplexity 默认为 30，根据样本量可调整
        tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
        embedding_tsne = tsne.fit_transform(data)
        self.plot_dim_reduction_scatter(embedding_tsne, labels, "t-SNE", title_prefix)
        
        # 3. UMAP (Uniform Manifold Approximation and Projection)
        # 较新的非线性降维，速度快，能同时保留局部和全局结构。
        if UMAP_AVAILABLE:
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
            embedding_umap = reducer.fit_transform(data)
            self.plot_dim_reduction_scatter(embedding_umap, labels, "UMAP", title_prefix)
            
        # 4. MDS (Multidimensional Scaling)
        # 旨在保持样本间的距离（欧氏距离或其他）。
        # 运行较慢，适合小样本量。
        if len(data) < 1000: # Limit to smaller datasets for speed
            mds = MDS(n_components=2, random_state=42, normalized_stress='auto')
            embedding_mds = mds.fit_transform(data)
            self.plot_dim_reduction_scatter(embedding_mds, labels, "MDS", title_prefix)

    def plot_dendrogram_viz(self, data, title_prefix, method='ward', metric='euclidean'):
        """
        通用可视化函数：绘制树状图 (Dendrogram)。
        用于展示层次聚类 (Hierarchical Clustering) 的结构。
        
        Args:
            data: 特征矩阵
            title_prefix: 标题前缀
            method: 链接方法 ('ward', 'single', 'complete', 'average')
            metric: 距离度量
        """
        print(f"Generating dendrogram for {title_prefix}...")
        plt.figure(figsize=(12, 6))
        plt.title(f'{title_prefix} - Hierarchical Dendrogram')
        plt.xlabel('Samples')
        plt.ylabel('Distance')
        
        # 计算链接矩阵 (Linkage Matrix)
        linkage_matrix = sch.linkage(data, method=method, metric=metric)
        
        # 绘制树状图
        sch.dendrogram(
            linkage_matrix,
            leaf_rotation=90.,  # 旋转 x 轴标签
            leaf_font_size=8.,  # 字体大小
            show_contracted=True
        )
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'{title_prefix}_dendrogram.png'))
        plt.close()

    '''
    不同聚类方法并降维可视化
    '''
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

    def analyze_cluster_drivers(self, data, labels, title_prefix):
        """
        Analyze which features (chromosomes) are driving the clustering.
        Uses Random Forest Feature Importance and ANOVA F-value.
        """
        print(f"Analyzing cluster drivers for {title_prefix}...")
        
        # 1. Feature Importance using Random Forest
        # Use a simple classifier to see which features predict the cluster label best
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(data, labels)
        importances = rf.feature_importances_
        
        # 2. ANOVA F-value to check statistical significance of means across clusters
        f_scores, p_values = f_classif(data, labels)
        
        # Combine into a DataFrame
        features = data.columns
        importance_df = pd.DataFrame({
            'Feature': features,
            'RF_Importance': importances,
            'ANOVA_F': f_scores,
            'p_value': p_values
        })
        
        # Sort by RF Importance
        importance_df = importance_df.sort_values('RF_Importance', ascending=False)
        
        print("\nTop 5 Driving Features (Chromosomes):")
        print(importance_df.head(5))
        
        # Save importance table
        save_csv_path = os.path.join(self.output_dir, f'{title_prefix}_feature_importance.csv')
        importance_df.to_csv(save_csv_path, index=False)
        
        # 3. Visualization
        # A. Feature Importance Bar Plot
        plt.figure(figsize=(12, 6))
        sns.barplot(data=importance_df.head(15), x='RF_Importance', y='Feature', palette='viridis')
        plt.title(f'Top 15 Features Driving {title_prefix}')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'{title_prefix}_feature_importance.png'))
        plt.close()
        
        # B. Cluster Centroids Heatmap (What do the clusters look like?)
        # Add labels to data temporarily
        data_with_labels = data.copy()
        data_with_labels['Cluster'] = labels
        cluster_means = data_with_labels.groupby('Cluster').mean()
        
        # Plot Centroids
        plt.figure(figsize=(15, 6))
        # Center at 2.0 (normal ploidy) if data is raw CN, or 0 if centered. 
        # Based on data, it seems to be raw CN (around 2).
        sns.heatmap(cluster_means, cmap='RdBu_r', center=2.0, annot=True, fmt='.2f', 
                    cbar_kws={'label': 'Mean Copy Number'})
        plt.title(f'Cluster Centroids (Mean Copy Number) - {title_prefix}')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'{title_prefix}_cluster_centroids.png'))
        plt.close()
        
        # C. Boxplot of Top 1 Feature
        top_feature = importance_df.iloc[0]['Feature']
        plt.figure(figsize=(8, 6))
        sns.boxplot(data=data_with_labels, x='Cluster', y=top_feature, palette='Set2')
        plt.title(f'Distribution of Top Feature ({top_feature}) by Cluster')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'{title_prefix}_top_feature_boxplot.png'))
        plt.close()

    def perform_kmeans(self, data, n_clusters=3):
        print("Running K-Means...")
        kmeans = KMeans(n_clusters=n_clusters, init='random', random_state=42)
        labels = kmeans.fit_predict(data)
        # Use new generic visualization
        self.visualize_all_reductions(data, labels, 'KMeans')
        self.analyze_cluster_drivers(data, labels, 'KMeans')

    def perform_kmeans_plus_plus(self, data, n_clusters=3):
        print("Running K-Means++...")
        kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42)
        labels = kmeans.fit_predict(data)
        self.visualize_all_reductions(data, labels, 'KMeans++')

    def perform_bi_kmeans(self, data, n_clusters=3):
        print("Running Bisecting K-Means...")
        bi_kmeans = BisectingKMeans(n_clusters=n_clusters, random_state=42)
        labels = bi_kmeans.fit_predict(data)
        self.visualize_all_reductions(data, labels, 'Bisecting_KMeans')

    def perform_dbscan(self, data, eps=0.5, min_samples=5):
        print("Running DBSCAN...")
        
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(data)
        self.visualize_all_reductions(data, labels, f'DBSCAN_eps{eps}')

    def perform_optics(self, data, min_samples=5):
        print("Running OPTICS...")
        # Similar to DBSCAN, using raw Log2 data.
        
        optics = OPTICS(min_samples=min_samples)
        labels = optics.fit_predict(data)
        self.visualize_all_reductions(data, labels, 'OPTICS')

    def perform_agglomerative(self, data, n_clusters=3):
        print("Running Agglomerative Clustering...")
        # 1. Run Clustering
        agg = AgglomerativeClustering(n_clusters=n_clusters)
        labels = agg.fit_predict(data)
        
        # 2. Visualize Clusters (Scatter plots)
        self.visualize_all_reductions(data, labels, 'Agglomerative')
        
        # 3. Visualize Hierarchy (Dendrogram)
        self.plot_dendrogram_viz(data, 'Agglomerative', method='ward')

    def perform_divisive(self, data, n_clusters=3):
        print("Running Divisive Clustering (simulated via Bisecting K-Means)...")
        # Scikit-learn does not have a direct "Divisive" hierarchical clustering.
        # Bisecting K-Means is a top-down (divisive) approach.
        bi_kmeans = BisectingKMeans(n_clusters=n_clusters, random_state=42)
        labels = bi_kmeans.fit_predict(data)
        self.visualize_all_reductions(data, labels, 'Divisive')
        # Note: Dendrogram logic is complex for bisecting k-means as it's not a standard linkage matrix, skipping dendrogram.

    def perform_spectral(self, data, n_clusters=3):
        print("Running Spectral Clustering...")
        # Spectral clustering needs a similarity matrix or can work on raw data with 'rbf' affinity
        spectral = SpectralClustering(n_clusters=n_clusters, affinity='nearest_neighbors', random_state=42)
        labels = spectral.fit_predict(data)
        self.visualize_all_reductions(data, labels, 'Spectral')

    def perform_quantum(self, data):
        print("Quantum Clustering is not standard in scikit-learn. Skipping...")
        # Placeholder

    def perform_kernel(self, data, n_clusters=3):
        print("Running Kernel Clustering (Spectral)...")
        # Spectral clustering is a form of kernel clustering
        spectral = SpectralClustering(n_clusters=n_clusters, affinity='rbf', random_state=42)
        labels = spectral.fit_predict(data)
        self.visualize_all_reductions(data, labels, 'Kernel_Spectral_RBF')

    def log2_transform(self, data):
        """
        Apply Log2 transformation: log2(CN / 2).
        Handles zeros and prepares data for clustering/heatmap.
        """
        epsilon = 1e-4
        # Ensure we don't have negative values (shouldn't happen for CN)
        data = data.clip(lower=0)
        return np.log2((data + epsilon) / 2)

    def run_all(self, n_clusters=3):
        try:
            df = self.data_preprocess()
            avg_data = self.chrom_avg(df)
            
            # Remove rows with NaN
            avg_data = avg_data.dropna()
            
            if avg_data.empty:
                print("No data available after preprocessing.")
                return

            print(f"Data for clustering (Head): \n{avg_data.head()}")
            
            # Apply Log2 Transformation for Clustering
            # This is preferred over Z-score standardization for CNV data
            print("Applying Log2 transformation for clustering...")
            avg_data_log = self.log2_transform(avg_data)
            
            # Partitioning
            self.perform_kmeans(avg_data_log, n_clusters)
            self.perform_kmeans_plus_plus(avg_data_log, n_clusters)
            self.perform_bi_kmeans(avg_data_log, n_clusters)
            
            # Density-based
            # Note: DBSCAN eps might need tuning based on data scale
            # Log2 scale is smaller (-1 to 1 usually), so reduce eps
            self.perform_dbscan(avg_data_log, eps=0.3, min_samples=3) 
            self.perform_optics(avg_data_log, min_samples=5)
            
            # Hierarchical
            self.perform_agglomerative(avg_data_log, n_clusters)
            self.perform_divisive(avg_data_log, n_clusters)
            
            # Others
            self.perform_spectral(avg_data_log, n_clusters)
            
            # # 5. Generate Global Heatmap
            # self.plot_chrom_heatmap(df, 'Global CNV Heatmap', 'global_cnv_heatmap.png')
            # self.perform_kernel(avg_data, n_clusters)
            # self.perform_quantum(avg_data, n_clusters)
            
        except Exception as e:
            print(f"An error occurred: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    target_path = 'E:\Study\=Master\论文\脑胶质瘤\data\merged_claims_gbm.csv'
    cd = ChromDistribution(target_path)
    
    # Test Clustering and Feature Importance
    df = cd.data_preprocess()
    avg_data = cd.chrom_avg(df).dropna()
    
    # --- Exclude chr7 and chr10 as requested ---
    exclude_cols = ['chr7', '7', 'chr10', '10']
    present_excludes = [c for c in exclude_cols if c in avg_data.columns]
    if present_excludes:
        print(f"Excluding chromosomes: {present_excludes}")
        final_data = avg_data.drop(columns=present_excludes)
    else:
        print("Target chromosomes (7, 10) not found in data columns.")
    
    # if not final_data.empty:
    #     # Apply Log2 transformation before testing
    #     final_data_log = cd.log2_transform(final_data)
        
    #     # Print data for clustering
    #     print(f"Data for clustering (Head): \n{final_data_log.head()}")
    #     print(f"Data for clustering (Describe): \n{final_data_log.describe()}")
        
    #     cd.perform_kmeans(final_data_log, n_clusters=2)
    #     cd.perform_dbscan(final_data_log, eps=0.3, min_samples=2)
    #     cd.perform_agglomerative(final_data_log, n_clusters=2)
    #     cd.perform_spectral(final_data_log, n_clusters=2)
    
    cd.plot_chrom_heatmap(df, 'Global CNV Heatmap', 'cnv_heatmap_order_by_chr16_17.png', bin_size=2000000,sort_chrom=['chr16', 'chr17'])
