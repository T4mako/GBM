import logging
from pathlib import Path
import pandas as pd
import gc
import numpy as np

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def process_data():
    base_dir = Path(__file__).parent
    
    # ==================== Step 1-3: 处理临床和CNV数据 ====================
    logger.info("Step 1: Reading and merging CNV data...")
    lgg_path = base_dir / "TCGA-LGG.allele_cnv_ascat3.tsv"
    gbm_path = base_dir / "TCGA-GBM.allele_cnv_ascat3.tsv"
    
    if not lgg_path.exists() or not gbm_path.exists():
        logger.error(f"Input files missing: {lgg_path} or {gbm_path}")
        return

    lgg = pd.read_csv(lgg_path, sep="\t")
    gbm = pd.read_csv(gbm_path, sep="\t")
    logger.info(f"LGG shape: {lgg.shape}, GBM shape: {gbm.shape}")

    merged = pd.concat([lgg, gbm], ignore_index=True)
    del lgg, gbm
    gc.collect()

    merged['Case_ID'] = merged['sample'].apply(lambda x: "-".join(x.split("-")[:3]))
    
    # Step 2
    logger.info("Step 2: Reading clinical data and joining...")
    claims_path = base_dir / "LGG_GBM_CNS5.Cla.xlsx"
    
    if not claims_path.exists():
        logger.error(f"Clinical data file missing: {claims_path}")
        return

    try:
        claims = pd.read_excel(claims_path, engine='openpyxl')
    except Exception as e:
        logger.error(f"Failed to read excel file: {e}")
        return

    merged_claims = pd.merge(claims, merged, on='Case_ID', how='right')
    del merged, claims
    gc.collect()

    # Step 3
    logger.info("Step 3: Filtering for Glioblastoma, IDH-wildtype. Grade 4....")
    target_diagnosis = "Glioblastoma, IDH-wildtype. Grade 4."
    
    if 'WHO_CNS5_diagnosis' not in merged_claims.columns:
        logger.error("Column 'WHO_CNS5_diagnosis' not found in clinical data")
        return

    merged_claims_gbm = merged_claims[merged_claims['WHO_CNS5_diagnosis'] == target_diagnosis].copy()
    merged_claims_gbm = merged_claims_gbm.reset_index(drop=True)
    logger.info(f"Merged claims GBM shape: {merged_claims_gbm.shape}")
    
    del merged_claims
    gc.collect()

    # 获取需要的 Case_IDs
    gbm_case_ids = set(merged_claims_gbm['Case_ID'].unique())
    logger.info(f"Number of unique GBM Case_IDs: {len(gbm_case_ids)}")

    # ==================== Step 4: 处理基因数据 ====================
    logger.info("Step 4: Reading and merging gene-level absolute data...")
    lgg_gene_path = base_dir / "TCGA-LGG.gene-level_absolute.tsv"
    gbm_gene_path = base_dir / "TCGA-GBM.gene-level_absolute.tsv"

    # lgg_gene = pd.read_csv(lgg_gene_path, sep="\t")
    # print(f"LGG gene shape: {lgg_gene.shape}")
    # gbm_gene = pd.read_csv(gbm_gene_path, sep="\t")
    # print(f"GBM gene shape: {gbm_gene.shape}")
    
    if not lgg_gene_path.exists() or not gbm_gene_path.exists():
        logger.error(f"Gene-level files missing")
        return

    # 读取基因数据的表头，确定哪些样本列是我们需要的
    logger.info("Reading headers to identify relevant samples...")
    lgg_header = pd.read_csv(lgg_gene_path, sep="\t", nrows=0)
    gbm_header = pd.read_csv(gbm_gene_path, sep="\t", nrows=0)
    
    lgg_sample_cols = lgg_header.columns[2:].tolist()
    gbm_sample_cols = gbm_header.columns[2:].tolist()
    
    # 筛选出在 GBM 中的相关样本
    lgg_relevant_samples = [s for s in lgg_sample_cols if "-".join(s.split("-")[:3]) in gbm_case_ids]
    gbm_relevant_samples = [s for s in gbm_sample_cols if "-".join(s.split("-")[:3]) in gbm_case_ids]
    
    logger.info(f"Relevant samples - LGG: {len(lgg_relevant_samples)}, GBM: {len(gbm_relevant_samples)}")
    
    del lgg_header, gbm_header
    gc.collect()

    # 只读取需要的列
    lgg_usecols = ['Ensembl_ID', 'GeneSymbol'] + lgg_relevant_samples
    gbm_usecols = ['Ensembl_ID', 'GeneSymbol'] + gbm_relevant_samples
    
    logger.info("Reading LGG gene data (only relevant columns)...")
    lgg_gene = pd.read_csv(lgg_gene_path, sep="\t", usecols=lgg_usecols)
    print(f"LGG gene shape: {lgg_gene.shape}")
    
    logger.info("Reading GBM gene data (only relevant columns)...")
    gbm_gene = pd.read_csv(gbm_gene_path, sep="\t", usecols=gbm_usecols)
    print(f"GBM gene shape: {gbm_gene.shape}")
    
    # 合并基因数据
    logger.info("Merging gene data...")
    gene_merged = pd.merge(lgg_gene, gbm_gene, on=['Ensembl_ID', 'GeneSymbol'], how='outer')
    del lgg_gene, gbm_gene
    gc.collect()

    print(f"Gene merged shape: {gene_merged.shape}")

    # 只筛选GeneSymbol有值的行
    gene_merged = gene_merged.dropna(subset=['GeneSymbol']).drop(columns=['Ensembl_ID'])
    print(f"Encoding genes merged shape after dropping NaN GeneSymbol: {gene_merged.shape}")

    
    # # 创建组合ID列
    # gene_merged['Ensembl_ID_GeneSymbol'] = gene_merged['Ensembl_ID'] + '/' + gene_merged['GeneSymbol']
    # gene_merged = gene_merged.drop(columns=['Ensembl_ID', 'GeneSymbol'])
    
    # 将数值列转换为 float32 节省内存
    # logger.info("Converting to float32 to save memory...")
    # sample_columns = [c for c in gene_merged.columns if c != 'Ensembl_ID_GeneSymbol']
    # for col in sample_columns:
    #     if gene_merged[col].dtype == 'float64':
    #         gene_merged[col] = gene_merged[col].astype('float32')
    
    
    # # 将 Ensembl_ID_GeneSymbol 列移到最前面
    # cols = ['Ensembl_ID_GeneSymbol'] + sample_columns
    # gene_merged = gene_merged[cols]

    # 转置 gene 数据并保存
    gene_transposed_path = base_dir / "encoding_genes_merged.csv"
    logger.info("Transposing gene data...")
    # gene_transposed = gene_merged.set_index('Ensembl_ID_GeneSymbol').T
    gene_transposed = gene_merged.set_index('GeneSymbol').T
    gene_transposed.index.name = 'sample'
    gene_transposed.reset_index(inplace=True)

    print(f"Transposed gene shape: {gene_transposed.shape}")

    
    # logger.info(f"Transposed gene shape: {gene_transposed.shape}")
    gene_transposed.to_csv(gene_transposed_path, sep="\t", index=False)
    logger.info(f"Transposed gene data saved to {gene_transposed_path}")


if __name__ == "__main__":
    process_data()