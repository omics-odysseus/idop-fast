# idop-fast

**Two epithelial cell populations can express a target gene at similar average levels. Do the same genes contribute to its expression in both populations?**

`idop-fast` reconstructs directed gene networks from single-cell expression data on a CPU. Fit the same gene panel in each population, find the incoming edges of a target, then compare each source's fitted contribution over the expression range shared by both populations.

On three 320-gene panels, idop-fast ran **4.66–5.95× faster** than the static [idopNetwork](https://github.com/Yu-Wang-0923/idopNetworkAPP/tree/d950073a70a72a5c978ce8bf2d141569bd59a3bf/packages/idopnetwork) workflow and used **8.7–11.0% less peak process memory**. Both implementations returned the same 1,010 directed edges and agreed on all 3,336,600 fitted contribution values.

![Runtime and peak memory, scaling and component tests, and agreement of inferred edge weights and contributions](benchmarks/performance.png)

[Run the example](#quick-start) · [Vector figure](benchmarks/performance.pdf) · [Paired runs](benchmarks/results.csv) · [Memory](benchmarks/peak_memory.csv) · [Component tests](benchmarks/components.csv) · [Edge and curve data](benchmarks/plot_pairs.csv) · [Reproduce the benchmarks](#reproduce-the-benchmarks)

**What does an edge mean?** In panel f, the mean weight of edge **3 → 60** in network 2 of GSE172577 is **+26.84**. Its fitted contribution rises from 0 to +57.76 across the gradient. Both implementations trace the same curve at all 30 points. The numbers identify genes within this network.

## What saves time?

The main gains came from **reusing the solver setup** and **skipping zero contributions**. On 4,000 cells and 192 genes from GSE215403, these two changes reduced the median time from **5.794 s to 1.212 s**. The full implementation took **1.176 s**.

| Implementation on the same panel | Median of three runs | Speedup |
|---|---:|---:|
| Reference | 5.794 s | 1.00× |
| Reuse solver templates alone | 4.497 s | 1.29× |
| Evaluate active coefficient blocks alone | 3.211 s | 1.80× |
| Combine both changes | 1.212 s | **4.78×** |
| Also reuse the integrated basis | 1.213 s | 4.78× |
| Also read sparse counts directly | 1.176 s | **4.93×** |

### From cells to edges

Each cell gets one expression index (EI) by summing the transformed values of its selected genes. The model fits gene expression along `ln(1 + EI)`, then separates each target's fitted expression into its own component and contributions from other genes. The mean contribution gives the edge weight; the curve shows where along the gradient that contribution is strongest.

- **Solver setup.** Each target keeps its own LASSO selection and coefficients. Targets with the same active design width and constraint direction share a parameterized CVXPY problem.
- **Contribution curves.** Evaluate only source–target blocks with a nonzero coefficient. Return zero curves in the original positions for all other blocks.
- **Integrated basis.** Fitting, prediction and decomposition reuse the same basis when the curves, order and scaling match. On this panel, adding basis reuse left runtime nearly unchanged.
- **Sparse input.** Compute cell-wise EI from sparse columns and fit power curves in gene blocks. With the default transformation, an implicit zero contributes `log10(2)` to EI. The sparse calculation includes that background in each cell's sum.

## Benchmark across three datasets

| Dataset | Cells | Reference | idop-fast | Speedup | Peak memory, reference → idop-fast | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| GSE172577 (GSM5258385) | 10,000 | 21.19 s | 3.56 s | **5.95×** | 471.0 → 422.9 MiB | 10.2% |
| GSE181919 | 12,000 | 16.76 s | 2.99 s | **5.61×** | 498.1 → 443.4 MiB | 11.0% |
| GSE103322 | 5,902 | 14.16 s | 3.04 s | **4.66×** | 418.1 → 381.8 MiB | 8.7% |

**Agreement on the 320-gene panels.** Both implementations assigned the same genes to each module and recovered the same edge directions and signs across 21 networks. The maximum absolute difference was **zero** over 111,220 adjacency entries and 3,336,600 contribution values.

**Across all 12 settings**, idop-fast finished first in **36 of 36 paired runs**. All 65 networks matched: 2,831 directed non-self edges, 307,519 adjacency entries and 9,225,570 contribution values.

<details>
<summary>How to read panels a–f</summary>

- **a, b — Time and memory.** Squares and circles mark the reference and optimized medians. Coloured segments span three technical replicates. Peak working sets come from separate fresh processes.
- **c — Scaling.** Each dataset contributes three hierarchical fits: 4,000 cells × 192 genes, N cells × 192 genes, and N cells × 320 genes. N is the larger cell count shown for that dataset. Points are ratios of median times; lines span the paired ratios.
- **d — Component tests.** The six configurations above use the same GSE215403 panel. Markers and ranges summarize three runs.
- **e — Edge weights.** All 1,010 directed non-self edges from panel a. The dashed line marks equality. Both axes use `asinh(weight / 0.2)` with labels in the original units.
- **f — Contribution curves.** These two edges have the largest positive and most negative within-module mean weights in GSE172577. Reference lines and optimized circles coincide at all 30 grid points. The horizontal axis is the cell-wise expression gradient.

</details>

<details>
<summary>Benchmark setup</summary>

For each dataset we tested three hierarchical settings (panel c) plus a flat 4,000-cell, 192-gene network. The three-dataset table describes the largest hierarchical setting. Each timing repeat used the same cells and genes.

We compared the static CPU workflow at reference revision `d950073a` with idop-fast on Windows 11 (Intel Core i7-14650HX, one numerical thread). We sampled 320 genes detected in at least 5% of source cells per dataset (seed 20261214), retained one expression index per cell, and used 30 grid points and `max_order=1`. We selected the lowest-BIC converged partition without empty modules among 2–6 modules (seed 42).

Times are medians of three runs after warm-up, from prepared in-memory input (reference CSV or sparse CSC) through fitting, clustering, reconstruction and contribution analysis. Peak working sets are medians of three fresh processes per implementation and dataset. Ratios use unrounded medians. The benchmarks exclude file preparation, plotting and path homology.

We counted non-self edges with absolute weight above `1e-12`. Numerical comparisons used every unrounded matrix entry and curve value, including zeros and diagonal entries. Each setting contributes once to the totals.

</details>

## Quick start

Use Python 3.10+ and Git. Clone this repository, enter the directory containing the two Python modules and install the reference revision:

```bash
git clone --branch v0.1.1 https://github.com/omics-odysseus/idop-fast.git
cd idop-fast
python -m pip install "idopnetwork @ git+https://github.com/Yu-Wang-0923/idopNetworkAPP.git@d950073a70a72a5c978ce8bf2d141569bd59a3bf#subdirectory=packages/idopnetwork"
```

The example starts with **500 simulated cells × 24 genes**. For your own data, supply raw nonnegative counts with one cell per row and one gene per column, and give each gene a unique name. By default, `fit_counts` trims the lowest 1% of cells by EI, leaving 495 here. Set `trim_percent=0` to keep all cells.

```python
import numpy as np
from scipy.sparse import csc_matrix
from idopnetwork.curve_fitting import get_power_function_params
from sparse_counts import fit_counts
from qd_fast import FastIDOP

rng = np.random.default_rng(20261214)
counts = csc_matrix(rng.poisson(0.4, size=(500, 24)))
genes = [f"g{i}" for i in range(counts.shape[1])]

data = fit_counts(counts, genes)
observed = data["quasi_dynamic"]
grid = data["curve_sample"]
params = get_power_function_params(observed)

model = FastIDOP(max_order=1)
model.fit(grid, observed, power_function_params=params)
weights = model.adjacency_matrix(grid, aggregation="mean")
curves = model.effect(grid)

# Inspect the strongest non-self edge and its contribution along EI.
magnitude = np.abs(weights.to_numpy())
np.fill_diagonal(magnitude, 0)
i, j = np.unravel_index(magnitude.argmax(), magnitude.shape)
source, target = weights.index[i], weights.columns[j]
print(f"{source} -> {target}: {weights.iloc[i, j]:.4g}")
print(curves[j][source].head())
```

In the simulated example, the strongest non-self edge was **g17 → g8**. Its mean weight was **−2.26**, while the fitted contribution went from **0** at the first grid point to **−4.73** at the last.

Rows of `weights` are sources and columns are targets. `curves[j][source]` gives that source’s contribution to target `j` at each grid point. Pass barcodes as `fit_counts(counts, genes, cell_ids=barcodes)` to retrieve the retained barcodes in EI order from `data["cell_ids"]`.

<details>
<summary>Check the example against the reference implementation</summary>

Run this after the example to compare all 576 weights and 17,280 contribution values on the same prepared input.

```python
import pandas as pd
from qd_fast import IDOPRegressor  # Upstream class used by FastIDOP

reference = IDOPRegressor(max_order=1)
reference.fit(grid, observed, power_function_params=params)
original = reference.adjacency_matrix(grid, aggregation="mean")
pd.testing.assert_frame_equal(weights, original, check_exact=True)
for a, b in zip(curves, reference.effect(grid), strict=True):
    pd.testing.assert_frame_equal(a, b, check_exact=True)
```

</details>

## Reproduce the benchmarks

**Redraw the figure without downloading expression data.** From the repository root, run the following with R, ggplot2 (3.5 or later), patchwork, pdftools and png. It reads the four published CSVs and writes `performance.pdf` and `performance.png` in the current directory.

```bash
Rscript benchmarks/figure.R benchmarks performance
```

**Rerun the comparison.** Install the core package from Quick start first. The benchmark also uses PyTorch for clustering, psutil for memory measurements and the CSV workflow from the same upstream app revision.

```bash
python -m pip install torch psutil
python -m pip install "idopnetwork-app @ git+https://github.com/Yu-Wang-0923/idopNetworkAPP.git@d950073a70a72a5c978ce8bf2d141569bd59a3bf#subdirectory=packages/idopnetwork-app"
```

Save these GEO supplementary files in a directory named `data`, keeping the original filenames and gzip compression.

| Public source | File | Use |
|---|---|---|
| [GSE172577 · GSM5258385](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5258385) | `GSM5258385_SYSMH1_matrix.mtx.gz` | 10x counts |
| [GSE181919](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE181919) | `GSE181919_UMI_counts.txt.gz` | UMI counts |
| [GSE103322](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103322) | `GSE103322_HNSCC_all_data.txt.gz` | Processed expression, fractional values retained |
| [GSE215403 · GSM6634869](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM6634869) | `GSM6634869_OSCC_matrix.mtx.gz` | Component tests only |

The [runner](benchmarks/benchmark.py) samples from the source matrices and writes aggregate results. For a single dataset add `--datasets GSE172577` to the timing command. For the entire figure, run these commands in order using a fresh output directory. The memory suite reads the timing results and uses Windows peak working set counters.

```bash
python benchmarks/benchmark.py data --suite time --out my-run
python benchmarks/benchmark.py data --suite components --out my-run
python benchmarks/benchmark.py data --suite memory --out my-run
Rscript benchmarks/figure.R my-run my-run/performance
```

<details>
<summary>Sampling, software and output columns</summary>

Each dataset uses a fresh NumPy random generator seeded with `20261214`. Gene eligibility is based on nonzero expression in at least 5% of all cells in the source matrix. Smaller tests use prefixes of the same sampled rows and columns. The expression index is computed per cell, after the reference transformations `Z_min_add1` and `Log10_1p`. The lowest 1% of cells by EI are trimmed. The processed GSE103322 values exercise both implementations on the same fractional input.

The reported runs used Python 3.12.14, NumPy 2.3.5, pandas 3.0.1, SciPy 1.16.3, scikit-learn 1.7.2, CPU PyTorch 2.9.1, CVXPY 1.7.5, Clarabel 0.11.1 and psutil 7.1.3. The original Windows measurements loaded the computational modules without the plotting interface. Peak working sets include imported libraries and the prepared input in each worker.

- `results.csv`: one row per paired trial. `original_wall_s` and `fast_wall_s` are elapsed seconds; `adj_max` and `effect_max` are maximum absolute differences. Compare the two median times within each setting to recover the reported speedup.
- `peak_memory.csv`: one row per fresh process. Compare medians of `peak_mib` for `origin` and `full` within dataset.
- `components.csv`: six settings on GSE215403. Panel d uses the 192-gene hierarchical runs. `core` combines solver templates and active blocks, `cached` also reuses the integrated design matrix, and `full` adds sparse input.
- `plot_pairs.csv`: matched weights and example curves. Each edge key is a zero-based `network:source:target` index local to that dataset. Network 0 links modules; the rest link genes within modules. For curves, `ei` is the plotted `ln(1 + EI)` grid.

</details>

## Credit and citation

**idop-fast v0.1.1** — Jiaqi Tang

This documentation release explains the component tests and illustrates how to interpret fitted contributions. The implementation, benchmark data and figure come from [v0.1.0](https://doi.org/10.5281/zenodo.25173493) · [Benchmark registration](https://doi.org/10.17605/OSF.IO/N3MVX).

The [idopNetwork framework](https://doi.org/10.1038/s41540-019-0116-1) and [quasi-dynamic game-graph theory](https://doi.org/10.1016/j.physrep.2023.07.006) provide the methodological background. This extension builds on Yu Wang’s [IDOPRegressor](https://github.com/Yu-Wang-0923/idopNetworkAPP/blob/d950073a70a72a5c978ce8bf2d141569bd59a3bf/packages/idopnetwork/src/idopnetwork/network/construction.py) (revision `d950073a`).

For this extension, use the [software citation](CITATION.cff) alongside the upstream method. [MIT license](LICENSE).
