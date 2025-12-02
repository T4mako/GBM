
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.cluster import KMeans, BisectingKMeans, DBSCAN, OPTICS, AgglomerativeClustering, SpectralClustering
from sklearn.decomposition import PCA, NMF
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score

class GeneDistribution:
    def __init__(self, clinical_path):
        self.clinical_path = clinical_path
        self.output_dir = './results/gene'
        os.makedirs(self.output_dir, exist_ok=True)

      
    def data_preprocess(self, n=0.2):
        df = pd.read_csv(self.clinical_path, sep='\t')
        # 删除列缺失百分之 n 及以上的列
        df = df.dropna(thresh=len(df) * (1 - n), axis=1)
        
        # 1. 强制转换为数值型 (Coerce non-numeric/blank to NaN)
        # 避免 ' ' 或其他字符导致的类型错误
        for col in df.columns[1:]:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
        # 2. 缺失值填充和0值 填充列平均值并取整
        fill_values = df.iloc[:, 1:].mean().round()
        df.iloc[:, 1:] = df.iloc[:, 1:].fillna(fill_values)
        if (df.iloc[:,1:] == 0).any().any():
            df.iloc[:, 1:] = df.iloc[:, 1:].replace(0, fill_values).astype(int)
        
        # gene log2处理，第二列第二行开始，每个单元格数量除2，再取log2
        # 避免 log(0) 的情况，加一个极小值 epsilon 或者处理 0
        epsilon = 1e-4
        
        # 注意：对于基因数据，NMF 需要非负值，Log2 后可能会有负数 (如果原始值 < 2)。
        df.iloc[:, 1:] = np.log2((df.iloc[:, 1:] + epsilon) / 2)

        # 4. 检查是否有 NaN 或 Inf
        if df.iloc[:, 1:].isnull().any().any() or np.isinf(df.iloc[:, 1:]).any().any():
            raise ValueError("Data contains NaN or Inf values after preprocessing.")

        # 5. 检查是否有特大或特小值
        if (df.iloc[:, 1:] > 4).any().any() or (df.iloc[:, 1:] < -4).any().any():
            raise ValueError("Data contains extreme values (e.g., >4 or <-4) after preprocessing.")


        # 对已有数字做大概统计
        print(f"Data statistics: {df.iloc[:, 1:].describe()}")
        
        return df
        
    def filter_features(self, data, threshold=0.1):
        """
        Helper: Filter features based on variance.
        """
        print("Step 1: Variance Filtering...")
        selector = VarianceThreshold(threshold=threshold)
        data_filtered = selector.fit_transform(data)
        selected_genes = data.columns[selector.get_support()]
        data_filtered = pd.DataFrame(data_filtered, columns=selected_genes, index=data.index)
        print(f"Reduced features from {data.shape[1]} to {data_filtered.shape[1]}")
        return data_filtered

    def run_pca_kmeans(self, df, n_clusters=2, n_components=50):
        """
        Method 1: PCA + K-Means
        """
        print("\n=== Method 1: PCA + K-Means ===")
        data = df.iloc[:, 1:].copy()
        data_filtered = self.filter_features(data)
        print(f"Data after filtering: {data_filtered.head()}")
        
        pca = PCA(n_components=n_components) # Keep top n_components components
        data_pca = pca.fit_transform(data_filtered)
        
        print("Running K-Means...")
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels_pca = kmeans.fit_predict(data_pca)
        
        # Analyze drivers using post-hoc classification (RF/Lasso)
        self.evaluate_and_extract_features(data_filtered, labels_pca, "PCA_KMeans", n_top_features=5)

        # --- Heatmap of Top 50 Genes selected by PCA ---
        print("Generating PCA-based Heatmap...")
        
        # 1. Identify top 50 genes based on PCA weights
        # Sum of absolute loadings across all components
        loadings = np.abs(pca.components_) 
        gene_importance = np.sum(loadings, axis=0) 
        
        # Check if we have enough features
        n_top = min(50, len(data_filtered.columns))
        top_indices = np.argsort(gene_importance)[::-1][:n_top]
        top_genes = data_filtered.columns[top_indices]
        
        # 2. Prepare data for heatmap
        heatmap_data = data_filtered[top_genes].copy()
        
        # Sort samples by cluster label for better visualization
        heatmap_df_sorted = heatmap_data.assign(Cluster=labels_pca).sort_values('Cluster')
        
        # Remove cluster column for plotting
        plot_data = heatmap_df_sorted.drop(columns=['Cluster'])
        
        # 3. Plot
        plt.figure(figsize=(16, 10)) 
        # 0 is white, 2 is red, -2 is blue -> RdBu_r
        sns.heatmap(plot_data, 
                    cmap="RdBu_r", 
                    center=0, 
                    vmin=-2, 
                    vmax=2,
                    yticklabels=False, 
                    xticklabels=True)
        
        plt.title(f'Heatmap of Top {n_top} PCA-Selected Genes (Sorted by Cluster)')
        plt.xlabel('Genes (Top 50 PCA contributors)')
        plt.ylabel('Cases (Sorted by Cluster)')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'pca_top50_heatmap.png'), dpi=300)
        plt.close()
        print(f"Heatmap saved to {os.path.join(self.output_dir, 'pca_top50_heatmap.png')}")
        
        # Analyze PCA Loadings (Which genes contribute most to the Principal Components?)
        # print("\n[PCA Loadings Analysis]")
        # components_df = pd.DataFrame(pca.components_, columns=data_filtered.columns)
        # # Check top genes for the first 3 PCs
        # for i in range(min(3, 50)):
        #     # Get absolute weights
        #     top_genes = components_df.iloc[i].abs().nlargest(5).index.tolist()
        #     print(f"PC{i+1} Top Drivers: {top_genes}")

    def run_nmf(self, df, n_clusters=3):
        """
        Method 2: NMF (Non-negative Matrix Factorization)
        """
        print("\n=== Method 2: NMF (Topic Modeling style) ===")
        data = df.iloc[:, 1:].copy()
        data_filtered = self.filter_features(data)
        
        # Shift data to be non-negative
        min_val = data_filtered.min().min()
        data_non_neg = data_filtered - min_val if min_val < 0 else data_filtered
        
        nmf = NMF(n_components=n_clusters, init='nndsvd', random_state=42, max_iter=1000)
        W = nmf.fit_transform(data_non_neg) # Samples x Components
        H = nmf.components_ # Components x Features
        
        labels_nmf = W.argmax(axis=1)
        
        self.evaluate_and_extract_features(data_filtered, labels_nmf, "NMF", n_top_features=5)

    def run_spectral(self, df, n_clusters=3):
        """
        Method 3: Spectral Clustering
        """
        print("\n=== Method 3: Spectral Clustering ===")
        data = df.iloc[:, 1:].copy()
        data_filtered = self.filter_features(data)
        
        # Use PCA first to reduce noise/dimensions for Spectral
        pca = PCA(n_components=50)
        data_pca = pca.fit_transform(data_filtered)
        
        spectral = SpectralClustering(n_clusters=n_clusters, affinity='nearest_neighbors', random_state=42)
        labels_spectral = spectral.fit_predict(data_pca)
        
        self.evaluate_and_extract_features(data_filtered, labels_spectral, "Spectral", n_top_features=5)

    def analyze_high_dim_clustering(self, df, n_clusters=3):
        """
        Legacy method: Runs all
        """
        self.run_pca_kmeans(df, n_clusters)
        self.run_nmf(df, n_clusters)
        self.run_spectral(df, n_clusters)
        
    def evaluate_and_extract_features(self, data, labels, method_name, n_top_features=4):
        """
        评估聚类结果并提取关键驱动特征（基因）。
        使用 Random Forest / Logistic Regression / SVM 双重验证。
        """
        print(f"Evaluating {method_name}...")
        print(f"Data shape: {data.shape}")
        print(f"Data head: {data.head(1)}")
        
        # A. 可视化 (t-SNE)
        tsne = TSNE(n_components=2, random_state=42)
        embedding = tsne.fit_transform(data)
        
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=embedding[:, 0], y=embedding[:, 1], hue=labels, palette='viridis', s=60)
        plt.title(f'{method_name} Clustering (t-SNE Projection)')
        plt.savefig(os.path.join(self.output_dir, f'{method_name}_tsne.png'))
        plt.close()
        
        # B. 提取特征 (Feature Selection) & 准确率验证
        
        # 1. Random Forest (非线性特征重要性)
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # 计算准确率 (5-fold Cross Validation)
        rf_scores = cross_val_score(rf, data, labels, cv=5)
        print(f"[{method_name}] Random Forest Classification Accuracy: {rf_scores.mean():.4f} (+/- {rf_scores.std() * 2:.4f})")
        
        rf.fit(data, labels)
        importances = rf.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        top_rf = data.columns[indices[:n_top_features]].tolist()
        print(f"[{method_name}] Top {n_top_features} Genes (Random Forest): {top_rf}")
        
        # 2. Logistic Regression with L1 penalty (Lasso) (线性强特征)
        # L1 正则化会将不重要的特征系数压缩为 0，非常适合高维稀疏特征选择
        lr = LogisticRegression(penalty='l1', solver='liblinear', C=0.1, random_state=42)
        
        # 计算准确率 (5-fold Cross Validation)
        lr_scores = cross_val_score(lr, data, labels, cv=5)
        print(f"[{method_name}] Lasso (L1) Classification Accuracy: {lr_scores.mean():.4f} (+/- {lr_scores.std() * 2:.4f})")
        
        lr.fit(data, labels)
        
        # 对于多分类，coef_ 是 (n_classes, n_features)
        # 我们取所有类中系数最大的特征
        max_coef = np.abs(lr.coef_).max(axis=0)
        indices_lr = np.argsort(max_coef)[::-1]
        
        top_lr = data.columns[indices_lr[:n_top_features]].tolist()
        print(f"[{method_name}] Top {n_top_features} Genes (Lasso/Logistic): {top_lr}")


        # C. SVM (线性分类器)
        svm = SVC(kernel='linear', random_state=42)
        
        # 计算准确率 (5-fold Cross Validation)
        svm_scores = cross_val_score(svm, data, labels, cv=5)
        print(f"[{method_name}] SVM Classification Accuracy: {svm_scores.mean():.4f} (+/- {svm_scores.std() * 2:.4f})")
        
        svm.fit(data, labels)
        
        # 取 SVM 系数绝对值最大的特征
        max_coef_svm = np.abs(svm.coef_).max(axis=0)
        indices_svm = np.argsort(max_coef_svm)[::-1]
        
        top_svm = data.columns[indices_svm[:n_top_features]].tolist()
        print(f"[{method_name}] Top {n_top_features} Genes (SVM): {top_svm}")
        
        # D. 画图展示 Top 特征
        best_feature = top_rf[0]
        
        plt.figure(figsize=(8, 6))
        data_with_labels = data.copy()
        data_with_labels['Cluster'] = labels
        
        # 检查 best_feature 是否全为 0 或变化极小，如果是，则画图会很难看
        # 强制 y 轴范围，避免被某些极值压缩
        
        sns.boxplot(x='Cluster', y=best_feature, data=data_with_labels, palette='Set2')
        plt.title(f'Distribution of Top Gene ({best_feature}) in {method_name}')
        
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'{method_name}_top_gene_{best_feature}.png'))
        plt.close()
        
        # 保存结果
        result_df = pd.DataFrame({'Sample': data.index, 'Cluster': labels})
        result_df.to_csv(os.path.join(self.output_dir, f'{method_name}_labels.csv'), index=False)

if __name__ == "__main__":
    gene_distribution = GeneDistribution('E:\Study\=Master\论文\脑胶质瘤\data\encoding_genes_merged.tsv')
    
    df = gene_distribution.data_preprocess()
    
    # 只运行 PCA + KMeans 并分析特征
    gene_distribution.run_pca_kmeans(df, n_clusters=2,n_components=50)
    
    # 如果想运行其他方法，可以取消注释：
    # gene_distribution.run_nmf(df, n_clusters=3)
    # gene_distribution.run_spectral(df, n_clusters=3)