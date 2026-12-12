# GNN-Group-Solvability

Research code accompanying the manuscript **Do Cayley-Graph Features Predict Finite-Group Solvability? Evidence of Generating-Set Dependence**.

The project investigates binary classification of finite groups as solvable or non-solvable using Cayley graph representations, graph neural networks (GNNs), and classical machine-learning baselines. It also examines generalization to reserved group families, sensitivity to generating sets, and the influence of structural graph features.

## Requirements

Python 3.8 or later (subject to the requirements of the installed dependencies). Install the required packages from the project directory:

```bash
python -m pip install -r requirements.txt
```

For GPU-specific PyTorch installations, follow the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

The optional `winsound` import and beep are guarded automatically on non-Windows systems. On Linux/macOS, the Windows-specific `os.system('cls')` command may be removed or replaced with `os.system('clear')`. Exact dependency versions are not pinned in `requirements.txt`.

## Files and data

| File | Description |
|---|---|
| `main.py` | Group constructions, graph generation, models, training, evaluation, and experimental modules. |
| `data.csv` | Input inventory of 300 group names and solvability labels (184 solvable, 116 non-solvable). |
| `requirements.txt` | Python dependencies. |
| `README.md` | Installation and reproduction instructions. |
| `generating-sets.pdf` | Mathematical definitions of the generating sets used in protocols P0 and P1. |
| `LICENSE` | MIT License for the research code. |

Generated datasets, model checkpoints and experimental results are not required as inputs.

### Input format

`data.csv` must contain at least the columns `group` and `solvable`, with labels 1 (solvable) and 0 (non-solvable). Illustrative rows:

```csv
group,solvable
C5,1
D7,1
A5,0
S5,0
PSL2_7,0
C3xA5,0
```

The supported group families are cyclic, dihedral, generalized quaternion, symmetric, alternating, SL(2,p), PSL(2,p), and the direct products C×C, C×D, C×Q, C×S, C×A, D×Q, D×S, D×A, Q×S, and Q×A. The notation `Dn` denotes a dihedral group of order 2n.

## Running the code

1. Place `main.py`, `data.csv`, and `requirements.txt` in the same working directory.
2. Install the dependencies.
3. Locate the desired experimental module in `main.py` using its comment heading.
4. Enable it by changing `if (0):` to `if (1):`, leaving unrelated modules disabled.
5. Inspect its experiment-specific parameters and run:

```bash
python main.py
```

All experimental modules are disabled by default. Each scientific experimental module is designed to run independently, using the shared functions and classes in `main.py` and the original `data.csv` inventory. Required graph datasets are constructed within the selected module. No preliminary experiment needs to be run for these scientific modules.

### Generated files

Experiments automatically create numbered output directories under `folder/exps/` (e.g., `exp-1`, `exp-2`). Generated datasets and experiment-specific text results are stored in the corresponding directory. Model checkpoints are stored under `folder/models/`; modules may clear or replace these checkpoints during execution. Preserve any checkpoints you wish to retain.

### Optional technical utilities

The disabled `average` and `combine images` blocks are auxiliary post-processing utilities, not independent scientific experiments. `average` requires `table_huge.txt`; `combine images` requires existing S- and A-reserved ROC, score-distribution and learning-curve PNG files (see the filenames in the block). These inputs are not part of the repository. Leave these utilities disabled unless the required files are available.

### Graph construction

`data_create` constructs a radius-R ball around the identity by breadth-first search and converts it to a PyTorch Geometric `Data` object. A sufficiently large radius is required to represent the entire group. Each saved entry is `(group_name, label, graph)`, where the graph contains `x` (node features) and `edge_index` (edge indices).

| Parameter | Meaning |
|---|---|
| `R` | Maximum distance from the identity. |
| `feature_type` | `both` (degree and distance), `degree`, `distance`, or `constant`. |
| `alt` | `False`: protocol 0; `True`: protocol 1. |

The mathematical generating-set definitions for both protocols are provided in `generating-sets.pdf`. Generating sets and edge construction conventions are defined separately in the group-specific `*_raw_data` functions. The alternative protocol changes the generators according to the group family; it need not yield a distinct graph for every group.

## Models and evaluation

- `GroupGCN`: two GCN layers with GELU activations, global mean pooling, and a two-layer classification head.
- `GroupGCN_Ablation`: configurable GCN, GIN, or GraphSAGE layers and mean, max, or sum pooling.
- Classical baselines: logistic regression (LR), decision tree (DT), random forest (RF), and gradient boosting (GB), depending on the experiment.
- Basic baseline features: node count and average degree (optional log node count).
- Enhanced baseline features: normalized growth series, node count, average degree, mean distance from identity, and maximum distance from identity. These correspond to group order and diameter when the full Cayley graph is represented.

Typical multi-seed GCN configuration:

```python
experiments = [((2, 32, 32), 10, 0.005),
               ((2, 32, 32), 5, 0.005)]
seeds = list(range(40))
para_split = {"ratios": (0.5, 0.2, 0.3),
              "seed": 17, "reserved_family": "S"}
```

Each experiment tuple specifies (input, hidden, embedding dimensions), epochs, and learning rate. Training uses Adam and class-weighted cross-entropy. The main metrics are balanced accuracy (BA) and ROC-AUC; several pipelines also report confusion matrices, class recalls, standard deviations, confidence intervals, and significance tests.

### Splitting protocols

- `data_split`: stratified random splitting or family-reserved evaluation. A reserved family, including matching direct-product factors, is assigned to the test set.
- `data_split_iso_groups`: keeps the explicitly listed isomorphism classes together and assigns any block containing a reserved-family member to the test set. This is a predefined list, not an exhaustive isomorphism detector; split sizes are approximate and the block allocation is not stratified.

Set `reserved_family` to `S`, `A`, `SL2`, `PSL2`, or `D` as appropriate, or `None` for no reserved family. Check that the selected dataset permits the requested split and contains both classes where needed.

## Experimental pipelines

The experimental modules cover:

- Single-seed and multi-seed evaluation, classical baselines, cross-validation, threshold selection and test-subset analysis.
- Node-feature, direct-product, architecture and pooling ablations.
- Hyperparameter sensitivity and training diagnostics.
- Family-reserved and isomorphism-controlled evaluation.
- Cross-generating-set evaluation under protocols P0 and P1.
- Group-order restrictions and diameter/growth-series analysis.
- Diameter-matched datasets, common generating-set sampling, validation-based model selection and enhanced baseline evaluation.
- Growth-series coefficient analysis and statistical significance tests.

Each scientific module specifies its own dataset construction, split protocol, seeds, model configurations and output paths as applicable. Inspect these settings before execution. The matched-dataset and cross-protocol experiments construct their required datasets internally rather than relying on outputs from earlier modules.

## Reproducibility notes

- Use the original group inventory and generating-set definitions to reproduce the manuscript's dataset.
- Preserve the experiment-specific settings; not every block uses the same hyperparameters or number of seeds.
- `set_seed` seeds Python, NumPy, and PyTorch. Exact numerical agreement across platforms and dependency versions is not guaranteed.
- Load only trusted `.pt` files: the script uses `torch.load(..., weights_only=False)`.
- The experimental modules have been reorganized to support independent execution. Full end-to-end verification of every refactored module has not been completed.

## License

- **Software (`main.py`):** MIT License (see [LICENSE](LICENSE)).
- **Dataset (`data.csv`) and mathematical documentation (`generating-sets.pdf`):** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Citation

If you use this code, please cite the accompanying article, accepted for publication in *Algorithms* (2026):

*Do Cayley-Graph Features Predict Finite-Group Solvability? Evidence of Generating-Set Dependence.*


Repository: https://github.com/weissblat-com/GNN-Group-Solvability

Code and data archive (Zenodo): https://doi.org/10.5281/zenodo.24833187
