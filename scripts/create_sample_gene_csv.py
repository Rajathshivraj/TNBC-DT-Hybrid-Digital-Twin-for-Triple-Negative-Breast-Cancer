"""
Create sample gene expression CSV for dashboard testing.
Run: python scripts/create_sample_gene_csv.py
Output: outputs/samples/sample_gene_expression_test.csv
"""
import os
import pandas as pd

os.makedirs("outputs/samples", exist_ok=True)
g = pd.read_parquet("data/processed/feature_selected_100gene.parquet")
s = g.iloc[:, 0]
out = pd.DataFrame({"gene": s.index, "expression": s.values})
out.to_csv("outputs/samples/sample_gene_expression_test.csv", index=False)
print(f"Created outputs/samples/sample_gene_expression_test.csv ({len(s)} genes)")
