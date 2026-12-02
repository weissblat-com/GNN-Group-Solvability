# GNN-Group-Solvability

Research code accompanying the manuscript **Graph Neural Networks for Predicting Solvability of Finite Groups from Cayley Graphs under a Fixed Generating-Set**.

The project investigates binary classification of finite groups as solvable or non-solvable using Cayley graph representations, graph neural networks (GNNs), and classical machine-learning baselines. It also examines generalization to reserved group families, sensitivity to generating sets, and the influence of structural graph features.

## Requirements

Python 3 with PyTorch, PyTorch Geometric, and the following packages:

```bash
python -m pip install torch torch-geometric numpy pandas networkx matplotlib scikit-learn scipy statsmodels
```

For GPU-specific PyTorch installations, follow the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

The supplied script uses Windows-specific `winsound` and `os.system('cls')`. On Linux/macOS, remove the `import winsound` statement and the final `winsound.Beep(...)` call; the screen-clearing command may also be removed. These are not part of the learning algorithm. Exact dependency versions are not specified in the source.

## Files and data

| File | Description |
|---|---|
| `main.py` | Group constructions, graph generation, models, training, evaluation, and experimental pipelines. |
| `data1.csv` | Required input inventory of group names and solvability labels. |
| `data2.pt` | Generated graph dataset using the default generating-set protocol. |
| `data_protocol_0.pt`, `data_protocol_1.pt` | Generated datasets for cross-generating-set experiments. |
| `models/` | Generated model checkpoints. |
| `results.txt` | Main experimental output; many blocks append to this file. |
| `C3_*.pt`, `C3_*.txt` | Isomorphism-controlled experiment datasets and outputs. |
| `C2_original.pt`, `C2_matched.pt` | Generated datasets for diameter-matched evaluation. |

Only `main.py` was available for preparing this documentation; the presence and contents of other repository files have not been verified.

### Input format

`data1.csv` must contain at least the columns `group` and `solvable`, with labels 1 (solvable) and 0 (non-solvable). Illustrative rows:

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

1. Place `main.py` and `data1.csv` in the same working directory.
2. Install the dependencies.
3. Locate the desired experimental block in `main.py` using its comment heading.
4. Change its `if (0):` to `if (1):`, leaving unrelated blocks disabled.
5. Run `python main.py` from that directory.

All experimental blocks in the supplied version are disabled by default. There is no command-line experiment selector. Run data preparation before dependent experiments. Some blocks delete and recreate `models/`; preserve any checkpoints you wish to retain.

### Generate the graph datasets

Enable the block `data : create` (or place the following calls after the function definitions in that block):

```python
data_create(R=2000, feature_type="both", input_file="data1.csv",
            output_file="data2.pt", alt=False)
data_create(R=2000, feature_type="both", input_file="data1.csv",
            output_file="data_protocol_0.pt", alt=False)
data_create(R=2000, feature_type="both", input_file="data1.csv",
            output_file="data_protocol_1.pt", alt=True)
```

`data_create` constructs a radius-R ball around the identity by breadth-first search and converts it to a PyTorch Geometric `Data` object. A sufficiently large radius is required to represent the entire group. Each saved entry is `(group_name, label, graph)`, where the graph contains `x` (node features) and `edge_index` (edge indices).

| Parameter | Meaning |
|---|---|
| `R` | Maximum distance from the identity. |
| `feature_type` | `both` (degree and distance), `degree`, `distance`, or `constant`. |
| `alt` | `False`: protocol 0; `True`: protocol 1. |

Generating sets and edge construction conventions are defined separately in the group-specific `*_raw_data` functions. The alternative protocol changes the generators according to the group family; it need not yield a distinct graph for every group.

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

Locate blocks by the following headings in `main.py`. Inspect the parameters within each block before execution, particularly the reserved family, dataset filename, and seed range.

| Experiment | Block heading / identifier |
|---|---|
| Single-seed evaluation | `single-seed : test` |
| Basic baseline comparison | `single-seed : baseline-models` |
| Cross-validation | `single-seed : cross-validation` |
| Threshold and subset evaluation | `best-threshold`, `reserved/non-reserved test-set` |
| Feature ablation | `ablation : feature-vector` |
| Direct-product ablation | `ablation : Direct-Product percentage` |
| Architecture and pooling | `ablation : GNN-type, num-layers, pooling-method` |
| Group-order restriction | `order >= 60 : A-reserved` |
| Training diagnostics | `Training & Diagnostic Analysis : 3 plots` |
| Hyperparameter sensitivity | `Hyperpar-Sensitivity-Analysis` |
| Original multi-seed comparison | `Original split : GCN vs LR/DT/RF` |
| Original significance tests | `Original split : Statistical-Significance` |
| Enhanced structural baselines | `Original split: GCN vs. LR/RF/GB (enhanced)` |
| Cross-generating-set evaluation | `R1-C4 : Cross-Generating-Set Evaluation : experiments` |
| Isomorphism-controlled evaluation | `Exp 1` through `Exp 9 : Iso-Controlled` |
| Diameter and growth-series analysis | `Ex-1 : Diameter-Matched Evaluation` |
| Matched dataset construction | `Ex-2 : Diameter-Matched Evaluation` |
| Matched-pair model evaluation | `Ex-3-ver1` / `Ex-3-ver2` |

### Cross-generating-set evaluation

Generate both `data_protocol_0.pt` and `data_protocol_1.pt` first. The multi-seed pipeline evaluates P0 → P1, P1 → P0, and random per-group protocol selection under S-reserved, A-reserved, and non-reserved settings.

### Isomorphism-controlled evaluation

The nine numbered blocks cover comparison with original splits, node-feature ablation, architecture and pooling ablation, direct-product ablation, generating-set robustness, influence of group order, model comparison, test-subset evaluation, and statistical significance.

Before Exp 2, generate the feature-specific datasets:

```python
for feature in ["both", "degree", "distance", "constant"]:
    data_create(R=2000, feature_type=feature,
                output_file=f"C3_{feature}.pt")
```

Before Exp 5, generate the protocol-specific datasets:

```python
for protocol in [0, 1]:
    data_create(R=2000, feature_type="both", alt=bool(protocol),
                output_file=f"C3_protocol_{protocol}.pt")
```

### Diameter-matched evaluation

Run Ex-1, Ex-2, and the desired Ex-3 version in sequence. Ex-1 generates `C2_original.pt` and analyzes diameter and normalized growth series. Ex-2 constructs solvable/non-solvable pairs matched by order, degree, and diameter, saves `C2_matched.pt`, and records the generating sets in `C2_generators.txt`. Ex-3 evaluates model performance on the matched pairs. The source contains two Ex-3 variants; select the one corresponding to the reported experiment.

## Reproducibility notes

- Use the original group inventory and generating-set definitions to reproduce the manuscript's dataset.
- Preserve the experiment-specific settings; not every block uses the same hyperparameters or number of seeds.
- `set_seed` seeds Python, NumPy, and PyTorch. Exact numerical agreement across platforms and dependency versions is not guaranteed.
- Load only trusted `.pt` files: the script uses `torch.load(..., weights_only=False)`.
- The implementation has been inspected for documentation, but the experiments have not been executed as part of preparing this README.

## Citation

If you use this code, please cite the accompanying manuscript:

*Graph Neural Networks for Predicting Solvability of Finite Groups from Cayley Graphs under a Fixed Generating-Set.*

