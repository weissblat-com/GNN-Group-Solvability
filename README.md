# GNN-Group-Solvability
Python code, datasets, and Cayley graph constructions for predicting solvability of finite groups using graph neural networks.

## Cayley Graph Construction

The Cayley graphs used in this study can be reconstructed using `main.py`, `data1.csv`, and `generating-sets.docx`.

The repository provides the generating-set definitions for both Protocol 0 and Protocol 1. The preconstructed graph dataset is not included because of its large size.

## Dataset Generation

The Cayley graph dataset can be generated using the `data_create()` function in `main.py`.

**Protocol 0 (original generating sets):**
```python
data_create(R=1000, alt=False)
```

**Protocol 1 (alternative generating sets):**
```python
data_create(R=1000, alt=True, output_file="data2_alt.pt")
```

The function reads `data1.csv` and constructs the Cayley graphs, saving each group name, solvability label, and graph as a PyTorch Geometric dataset.
