# Phase 2: Partitioning & Hierarchical Segmentation

`mzansi_segmentation.py` scales numeric customer features, evaluates K-Means
cluster counts using inertia and silhouette scores, and builds and slices a
Ward hierarchical clustering tree. The repository includes a small sample
`mzansi_customers.csv`; replace it with the customer data generated in
Milestone 1 when available.

Install dependencies and run the pipeline from the repository root:

```bash
python -m pip install -r requirements.txt
python mzansi_segmentation.py
```
