# Phase 2: Partitioning & Hierarchical Segmentation

`mzansi_segmentation.py` scales numeric customer features, evaluates K-Means
cluster counts using inertia and silhouette scores, and builds and slices a
Ward hierarchical clustering tree. The repository includes the
`mzansi_customers.csv` generated in Milestone 1 (5,000 customer records).
Missing numeric feature values are imputed with their column median before
scaling so every customer is retained.

Install dependencies and run the pipeline from the repository root:

```bash
python -m pip install -r requirements.txt
python mzansi_segmentation.py
```
