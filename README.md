# Opening the Black Box of GridSFM: A Density-Based Explainability Approach

This research project extends Microsoft's [GridSFM](https://github.com/microsoft/GridSFM), a pretrained foundation model for alternating current optimal power flow (AC-OPF), to investigate the explainability of its feasibility predictions. The implementation combines adaptive Gaussian sampling, AC-OPF verification, density-based feature grouping, and KernelSHAP without retraining GridSFM or accessing its gradients.

The experiments use the **528-bus Mississippi topology (16h)** from the GridSFM US Power Grid Dataset across five perturbation modes: load, generator cost, voltage squeeze, generator outages, and transmission line derating. Grid components are grouped using local demand, generation-capacity, and transmission densities within a 25 km radius.

This repository is a research fork. The original model and topology solver pipeline remain Microsoft's work; the sampling notebooks, AC-OPF verifier, and density-grouped explainability notebooks implement the research extension.

**Stable branch:** [`main`](https://github.com/punrong/GridSFM/tree/main). Use this branch for installation and reproducing the reported experiments. The `develop` branch is reserved for ongoing research and development.

## 1. Repository structure

```text
GridSFM/
├── .github/
├── model/                              # Original GridSFM inference package
│   ├── gridsfm/                         # Model, graph loading, preprocessing
│   ├── checkpoints/                     # Downloaded pretrained model weights
│   │   └── gridsfm_open_v1.1.pt
│   ├── examples/
│   ├── samples/
│   └── pyproject.toml
├── notebook/                           # Research notebooks (Python)
│   ├── loads/
│   │   ├── load_gaussian_sampling.ipynb
│   │   └── load_density_kernelshap.ipynb
│   ├── cost/
│   │   ├── cost_gaussian_sampling.ipynb
│   │   └── cost_density_kernelshap.ipynb
│   ├── vsqueeze/
│   │   ├── voltage_squeeze_sampling.ipynb
│   │   └── voltage_squeeze_density_kernelshap.ipynb
│   ├── killgen/
│   │   ├── killgen_gaussian_sampling.ipynb
│   │   └── killgen_density_kernelshap.ipynb
│   └── derate/
│       ├── derate_gaussian_sampling.ipynb
│       └── derate_density_kernelshap.ipynb
├── power_grid/
│   └── US/
│       ├── gridsfm_data/               # Downloaded PowerModels JSON dataset
│       │   ├── 04h/                    # Optional additional operating hour
│       │   └── 16h/
│       │       └── mississippi_model.json
│       ├── topology_solver_pipeline/   # Original Julia pipeline
│       │   └── output/                 # Generated base graph and solved model
│       │       └── mississippi_16h/
│       │           ├── mississippi_model.solvable.json
│       │           └── mississippi_model.pyg.json
│       └── viewer/                     # Original interactive grid viewer
├── verifier/
│   └── acopf_verifier.jl               # Shared AC-OPF verifier for all five modes
├── results/                            # Generated experiment outputs
│   ├── load_gaussian_sampling/
│   ├── cost_gaussian_sampling/
│   ├── vsqueeze_gaussian_sampling/
│   ├── killgen_gaussian_sampling/
│   ├── derate_gaussian_sampling/
│   └── explainability/
├── .gitignore
├── LICENSE
├── README.md                           # Project documentation and setup guide
├── requirements.txt                    # Python dependencies; install from the root
└── SECURITY.md
```

The tree shows the repository layout, including files and directories created after downloading the dataset, generating the base graph, and running experiments. Keep `requirements.txt` at the repository root, alongside `README.md`; it is a tracked project file, not a generated output. The notebook filenames above use their canonical names; if a downloaded copy has a timestamp or `(7)` suffix, keep the current repository name or rename it accordingly. The notebooks use relative paths (`../../`), so preserve the two-level `notebook/<mode>/` layout.

## 2. Installation

### 2.1. Prerequisites

- Git
- Python 3.11 recommended (the research notebooks record Python 3.11.5)
- Julia 1.11.x recommended for the upstream topology solver pipeline
- GNU Make (for the local pipeline commands)
- Internet access for Python/Julia packages, dataset, and pretrained weights
- A CUDA-capable NVIDIA GPU is optional but recommended for full KernelSHAP experiments. The notebooks automatically fall back to CPU when CUDA is unavailable.

Install Julia from [julialang.org/downloads](https://julialang.org/downloads/) and ensure that `julia` is on your PATH. On macOS, the Xcode command-line tools provide `make`; on Linux, install Make through your distribution. The following shell examples target macOS/Linux. Windows users may use WSL2 or adapt the environment activation and paths.

```bash
python3.11 --version
julia --version
make --version
```

### 2.2. Clone the repository

Clone the stable `main` branch, which contains the research implementation documented in this README.

```bash
git clone --branch main https://github.com/punrong/GridSFM.git
cd GridSFM
```

If you already have a local checkout, review and preserve any uncommitted changes before switching to the stable branch:

```bash
git fetch origin
git switch main
git pull --ff-only origin main
```

All commands below start from the repository root unless otherwise indicated.

### 2.3. Install Python dependencies using `requirements.txt`

The root-level [`requirements.txt`](requirements.txt) lists the Python packages required by the research notebooks and the local GridSFM model package. Run the following commands from `GridSFM/` (the directory containing `README.md`, `requirements.txt`, and `model/`). There is no need to install each Python dependency individually.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --user --name gridsfm-xai --display-name "Python (GridSFM XAI)"
```

The command `python -m pip install -r requirements.txt` installs the local `model/` package in editable mode, its inference dependencies, and the packages used by the research notebooks. KernelSHAP is implemented using `captum.attr.KernelShap`; `shap` is also imported for explanation visualization. The Python environment uses PyTorch, PyTorch Geometric, NumPy, SciPy, pandas, NetworkX, PyProj, Matplotlib, JuliaCall, and Jupyter.

For GPU execution, install a PyTorch build compatible with your CUDA driver and the GridSFM package's version constraints; see the [PyTorch installation guide](https://pytorch.org/get-started/locally/). The current upstream model declares `torch>=2.6,<2.9` and `torch-geometric>=2.5,<3`. No CUDA toolkit is required for CPU inference.

Check imports in the same environment used for Jupyter:

```bash
python -c 'import torch, torch_geometric, gridsfm, captum, shap, pyproj, scipy, pandas, networkx, matplotlib; print("Imports OK"); print("CUDA available:", torch.cuda.is_available()); print("PROJ:", pyproj.datadir.get_data_dir())'
```

Julia packages are not installed by `requirements.txt`; complete Section 2.4 before running the sampling notebooks. Download the required dataset and checkpoint in Section 3 before running experiments.

The requirements are a dependency specification, not an exact lockfile of the original cluster environment. For reproducibility, record versions after confirming a successful run (e.g., `python -m pip freeze > environment-lock.txt`).

### 2.4. Install the Julia packages for AC-OPF verification

The sampling notebooks call `verifier/acopf_verifier.jl` using Python's `juliacall` package. Julia packages must be installed in the **Julia environment used by JuliaCall**, which may differ from the Julia environment used by the command-line topology solver pipeline.

From the activated Python environment, run:

```bash
python - <<'PY'
from juliacall import Main as jl
jl.seval('import Pkg')
jl.seval('Pkg.add(["PowerModels", "Ipopt", "JSON3", "JuMP"])')
jl.seval('using PowerModels, Ipopt, JSON3, JuMP')
print("Julia verifier dependencies OK")
PY
```

JuliaCall may provision its own compatible Julia installation and PythonCall environment during its first import. Allow its initialization and precompilation to finish. If you use a managed HPC Julia environment, configure JuliaCall for that installation according to the [JuliaCall documentation](https://juliapy.github.io/PythonCall.jl/stable/juliacall/), rather than installing the packages in an unrelated Julia project.

The separate topology solver pipeline has its own `Project.toml`/`Manifest.toml`; install those dependencies in Section 4 below.

## 3. Download the dataset and pretrained model

### 3.1. Grid dataset

Download the required PowerModels case from [microsoft/GridSFM_US_power_grid](https://huggingface.co/datasets/microsoft/GridSFM_US_power_grid). Only the Mississippi 16h model JSON is needed as the dataset input for the reported experiments.

```bash
hf download microsoft/GridSFM_US_power_grid 16h/mississippi_model.json \
    --repo-type dataset --local-dir power_grid/US/gridsfm_data
```

For other states/hours or the original viewer, optionally download the complete dataset instead:

```bash
hf download microsoft/GridSFM_US_power_grid --repo-type dataset \
    --local-dir power_grid/US/gridsfm_data
```

The expected input path is:

```text
power_grid/US/gridsfm_data/16h/mississippi_model.json
```

Keep the original file unchanged, including its numeric units, component IDs, and bus latitude/longitude coordinates. The sampling archive includes a SHA-256 fingerprint of this file, and the explanation notebooks check that fingerprint before proceeding. Do not replace it with a relaxed or perturbed topology after sampling.

### 3.2. Pretrained GridSFM checkpoint

Download the v1.1 model checkpoint from [microsoft/GridSFM_Open](https://huggingface.co/microsoft/GridSFM_Open):

```bash
hf download microsoft/GridSFM_Open gridsfm_open_v1.1.pt \
    --local-dir model/checkpoints
```

The expected checkpoint path is:

```text
model/checkpoints/gridsfm_open_v1.1.pt
```

No model training or fine-tuning is required. The five KernelSHAP notebooks load the checkpoint locally through `gridsfm.load_model`.

## 4. Generate the base PyG graph for explainability

**The raw `*_model.json` is not the same as the GridSFM `*.pyg.json` graph.** The raw case is used for AC-OPF verification and geographic density calculations. The base PyG graph is used for neural model inference. Both must refer to the same original operating case.

Use Microsoft's existing topology solver pipeline to generate the unperturbed base graph. The following targets and arguments are documented by the original pipeline; `local-solve` includes the compatibility patching stage, and `local-export` exports the solved model into GridSFM's native graph format.

From the repository root:

```bash
cd power_grid/US/topology_solver_pipeline
make local-install
make local-check

make local-solve STATE=mississippi HOUR=16h DATA_DIR="$(pwd)/../gridsfm_data"
make local-export STATE=mississippi HOUR=16h

cd ../../..
```

Expected output:

```text
power_grid/US/topology_solver_pipeline/output/mississippi_16h/
├── mississippi_model_patched.json
├── mississippi_model.solvable.json
└── mississippi_model.pyg.json
```

The notebooks specifically load `mississippi_model.pyg.json`. You do not need to run the upstream `local-perturb` or `local-verify` stages or generate one PyG JSON file per sampled scenario. The research sampling notebooks produce their own AC-OPF-labeled NumPy archives, and the explainability notebooks replay those perturbations on cloned base graphs in memory.

**Important:** The upstream solver pipeline can change a case's constraints when making a topology solvable. The research notebooks require the exported graph's original feature values, units, component IDs, and connectivity to match the raw case/sampling archive. If these consistency checks fail, investigate the patched/solved case and regenerate a consistent set of inputs; do not disable assertions or silently mix different cases. In particular, if solving required relaxation of bounds, costs, or ratings, the research run needs a consistent reference case and fresh sampling rather than a mismatched base graph. The reported Mississippi run is based on the original 16h case.

See the [upstream pipeline README](https://github.com/microsoft/GridSFM/tree/main/power_grid/US/topology_solver_pipeline) for Docker alternatives and individual stages.

## 5. Run the experiments

### 5.1. Notebook environment and paths

From the repository root, launch:

```bash
jupyter lab
```

Open a notebook under its original mode directory and select **Python (GridSFM XAI)**, or select the same Python environment in VS Code. Run cells from top to bottom. The working directory must be the notebook's own folder (e.g., `notebook/loads/`), not the repository root.

The sampling configuration uses `DATASET_NAME = "mississippi"` and `TIME_SLICE = "16h"`. The explainability notebooks use the matching case, archive, base graph, and checkpoint paths. Before running another topology/hour, update these settings and all corresponding paths together. Output directories currently include the dataset name but not the hour, so use distinct output directories or archive the previous results to prevent overwriting different experiments.

#### PROJ configuration (required portability check)

All five uploaded KernelSHAP notebooks contain a Compute Canada/Narval-specific PROJ data directory in their imports cell:

```python
from pyproj import Transformer, datadir
# Original notebooks set datadir to a /cvmfs/soft.computecanada.ca/... path.
```

Outside that cluster, remove/comment out the hard-coded `datadir.set_data_dir(...)` call and use PyProj's installed data directory. If PyProj cannot locate `proj.db`, set `PROJ_DATA` or use `datadir.set_data_dir()` with the actual PROJ data directory on your system before creating a transformer. Check it with:

```python
from pyproj import Transformer, datadir
print(datadir.get_data_dir())
transformer = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
```

The density calculations use geographic coordinates in EPSG:4326 and projected coordinates in EPSG:5070 (converted to kilometers). These are appropriate for the reported continental US experiments.

### 5.2. Step 1 — Gaussian sampling and AC-OPF verification

Run the sampling notebook for the mode you want to explain. Each notebook initializes the shared Julia verifier, checks the original case, samples 20 candidates per iteration for 10 iterations, verifies every candidate, and adapts the Gaussian parameters using accepted observations only. The default seed is 42, update smoothing is 0.30, and covariance diagonal regularization is `1e-8`.

| Mode | Sampling notebook (under `notebook/`) | Perturbation |
| --- | --- | --- |
| Load | `loads/load_gaussian_sampling.ipynb` | Joint Gaussian sampling of positive active/reactive demand (`pd`, `qd`) |
| Generator cost | `cost/cost_gaussian_sampling.ipynb` | Separate Gaussians for linear and quadratic polynomial cost coefficients |
| Voltage squeeze | `vsqueeze/voltage_squeeze_sampling.ipynb` | Tighten each eligible bus's voltage bounds by up to 10% of its original voltage-window width per bound |
| Generator outage | `killgen/killgen_gaussian_sampling.ipynb` | Gaussian-guided outage count (1–3) and preferred maximum-generation-capacity percentile; retain at least two online generators |
| Line derating | `derate/derate_gaussian_sampling.ipynb` | Direct line-specific Gaussian sampling of valid rating vectors within 70–95% of the original ratings for approximately 10% of eligible lines |

The verifier applies a sparse patch keyed by original component IDs to a fresh copy of the case, solves AC-OPF via PowerModels.jl and Ipopt, and returns verification status and acceptance labels. It accepts only `LOCALLY_SOLVED` or `OPTIMAL` with `FEASIBLE_POINT`. Nonaccepted scenarios are not necessarily proven infeasible; in particular, iteration limits and local solver failures are not global infeasibility certificates.

### 5.3. Step 2 — Density grouping and KernelSHAP

After sampling finishes, run the corresponding explanation notebook. The base graph must already exist (Section 4). Each notebook reads its own sampling archive; it selects AC-OPF-accepted scenarios using the archive labels, so do not substitute the optional accepted-only outage archive or another mode's file.

| Mode | Explainability notebook (under `notebook/`) | Required sampling archive (under `results/`) |
| --- | --- | --- |
| Load | `loads/load_density_kernelshap.ipynb` | `load_gaussian_sampling/mississippi/acopf_labeled_scenarios.npz` |
| Generator cost | `cost/cost_density_kernelshap.ipynb` | `cost_gaussian_sampling/mississippi/acopf_labeled_cost_scenarios.npz` |
| Voltage squeeze | `vsqueeze/voltage_squeeze_density_kernelshap.ipynb` | `vsqueeze_gaussian_sampling/mississippi/acopf_labeled_scenarios.npz` |
| Generator outage | `killgen/killgen_density_kernelshap.ipynb` | `killgen_gaussian_sampling/mississippi/acopf_labeled_scenarios.npz` |
| Line derating | `derate/derate_density_kernelshap.ipynb` | `derate_gaussian_sampling/mississippi/acopf_labeled_derate_scenarios.npz` |

The workflow:

1. Load the pretrained model, original base graph, raw network JSON, and the mode's sampling archive.
2. Validate component IDs/order, feature values, and graph connectivity against the original case, as applicable to each mode.
3. Use a randomly selected background pool of 40 accepted scenarios and choose three references near the 20th, 50th, and 80th severity percentiles. The remaining accepted scenarios are targets.
4. Compute demand, generation, and transmission densities within a 25 km neighborhood. Use the reference-bus median of each measure as the threshold for high/low density. Assign components to fixed density classes G1–G8 (D/G/T combinations).
5. Construct grouped feature masks (separate input variables except joint line ratings). Run Captum KernelSHAP using 128 coalition samples per target per reference and average attributions across the three references.
6. Clone the base graph, apply the current coalition's feature values (remove offline generator nodes and incident edges for outages), prepare it for inference, and explain the pretrained model's feasibility logit. No retraining or gradient access is required.
7. Export scenario-level and global explanations, group membership, plots, and run metadata.

The KernelSHAP notebooks save per-target progress under `progress/<run_id>/`. Keep those files to resume interrupted runs with the same configuration and input fingerprints. Changed inputs or settings produce a different run ID; do not manually merge incompatible cached explanations.

The five modes are independent. You may run one mode first; running all sampling notebooks and then all explanation notebooks reproduces the full workflow. Full experiments can require substantial CPU/GPU time; reduce settings only for a smoke test and restore the reported defaults for comparable results.

## 6. Experiment settings and reported results

| Parameter | Value |
| --- | --- |
| Case | Mississippi, 16h, 528 buses |
| Random seed | 42 |
| Sampling iterations | 10 per mode |
| Candidates per iteration | 20 |
| Gaussian update smoothing | 0.30 |
| Covariance regularization | 1e-8 |
| Density radius | 25 km |
| Density threshold | Reference-bus median (quantile 0.5) |
| Background pool | 40 accepted scenarios per mode |
| References | 3 per mode |
| KernelSHAP samples | 128 per target per reference |
| Explained output | Feasibility logit |

Reported run (the reference experiment; not a guarantee for every environment):

| Mode | Sampled | AC-OPF accepted | Explained targets | Grouped features |
| --- | ---: | ---: | ---: | ---: |
| Load | 200 | 200 | 160 | 16 |
| Generator cost | 200 | 200 | 160 | 21 |
| Voltage squeeze | 200 | 200 | 160 | 16 |
| Generator outage | 200 | 174 | 134 | 8 |
| Line derating | 200 | 192 | 152 | 8 |
| **Total** | **1,000** | **966** | **766** | — |

The reported acceptance rate is **96.6%**. Acceptance is a property of the sampling/verifier workflow, not the predictive accuracy of GridSFM. The explanation space is reduced to 8–21 grouped features per mode. The results indicate comparable active/reactive demand importance, larger contributions from quadratic cost coefficients and upper voltage limits within their respective modes, and varying outage and derating importance across density groups. Low transmission density is a recurring, but not universal, characteristic of groups with negative mean contributions.

## 7. Outputs and interpretation

Sampling outputs are written under `results/<mode>_gaussian_sampling/mississippi/` (see exact archive paths above). Typical files include:

- `verification_log.csv` — scenario-level AC-OPF results.
- `sampling_history.csv` — Gaussian adaptation and iteration statistics.
- `acopf_labeled*.npz` — all sampled candidates and acceptance labels; input to explainability.
- Sampling visualization PNGs. The derating notebook also exports `scenario_patches.jsonl`; the outage notebook exports `acopf_accepted_killgen_only.npz`.

Explanation outputs are written under `results/explainability/`:

| Mode | Output subdirectory |
| --- | --- |
| Load | `kernelshap_load_density/mississippi/` |
| Generator cost | `kernelshap_cost_density/mississippi/` |
| Voltage squeeze | `kernelshap_vsqueeze_density/mississippi/` |
| Generator outage | `kernelshap_killgen_density/mississippi/` |
| Line derating | `kernelshap_derate_gaussian_density/mississippi/` |

Common artifacts include `scenario_predictions.csv`, `scenario_shap_values.csv`, `global_group_importance.csv`, `feature_group_mapping.csv`, `density_thresholds.csv`, `reference_bus_density.csv`, `component_density_membership.csv`, `density_group_profiles.csv`, `density_shap_summary.csv`, `bootstrap_global_importance.csv`, `kernelshap_*_results.npz`, `run_settings.json`, `plots/`, and `progress/`.

- **Mean absolute SHAP** measures attribution magnitude regardless of sign.
- **Mean signed SHAP** summarizes whether a feature group tends to contribute positively or negatively relative to the chosen references.
- **Beeswarm plots** show scenario-level SHAP distributions; **heatmaps** show signed contributions ordered by predicted feasibility probability.

SHAP values explain the model's feasibility logit, not physical causality or an independent proof of AC-OPF feasibility. Positive/negative attributions are relative to the references, not guarantees that a perturbation makes the grid feasible/infeasible. Hybrid coalitions created during KernelSHAP are not individually AC-OPF verified. The experiments cover one topology/time and isolated perturbation modes with accepted targets, so generalization and robustness require further evaluation.

## 8. Troubleshooting

| Issue | What to check |
| --- | --- |
| `ModuleNotFoundError: gridsfm` | Activate the intended environment, install `requirements.txt` from the repository root, and select its Jupyter kernel. |
| Julia package not found | Install the verifier dependencies through the same Python/JuliaCall environment in Section 2.4. The pipeline's `make local-install` is separate. |
| `Grid case not found` / missing checkpoint | Check the dataset and checkpoint paths in Section 3, and verify the notebook working directory. |
| `Original PyG graph ... not found` | Generate the base graph with `make local-solve` and `make local-export` (Section 4). |
| `Sampling ... data not found` | Finish the corresponding Gaussian sampling notebook first; use the exact archive listed in Section 5.3. |
| `Grid case mismatch` / graph alignment assertion | Use the exact same raw case as sampling; check topology, graph feature schema, IDs, units and connectivity. Regenerate consistent artifacts rather than bypassing assertions. |
| `proj.db` or coordinate transformation error | Remove the cluster-specific PROJ path or point to your local PROJ database (Section 5.1). |
| CUDA unavailable / out of memory | Verify the GPU-enabled PyTorch installation and driver, or use CPU. |
| Too few accepted targets/references | Generate enough accepted scenarios for the background and target split; verify the baseline case and sampling settings. |

## 9. Reproducibility and Git hygiene

Keep the notebooks, verifier, dependency specification, and research documentation under version control. Avoid committing virtual environments, downloaded model weights, full datasets, generated PyG graphs, large archives, and per-scenario progress unless they are intentionally released. Add suitable entries to the existing `.gitignore` if not already present, for example:

```gitignore
.venv/
__pycache__/
.ipynb_checkpoints/
model/checkpoints/
power_grid/US/gridsfm_data/
power_grid/US/topology_solver_pipeline/output/
results/
*.backup
```

For a released experiment, retain the relevant commit, dataset/checkpoint versions and hashes, package versions, settings, and results separately. Review output files before staging and pushing. The original model, dataset, and pipeline remain available from their upstream repositories.

## 10. Acknowledgments and references

Research project: **Opening the Black Box of GridSFM: A Density-Based Explainability Approach**, Punrong Rany, ENEL 645, University of Calgary.

- Microsoft Research, [GridSFM: A Foundation Model for AC Optimal Power Flow](https://www.microsoft.com/en-us/research/publication/gridsfm-a-foundation-model-for-ac-optimal-power-flow/).
- [Microsoft GridSFM source repository](https://github.com/microsoft/GridSFM) and [pretrained model](https://huggingface.co/microsoft/GridSFM_Open).
- [GridSFM US Power Grid Dataset](https://huggingface.co/datasets/microsoft/GridSFM_US_power_grid) and [associated dataset paper](https://arxiv.org/abs/2605.04289).
- Coffrin et al., [PowerModels.jl: An Open-Source Framework for Exploring Power Flow Formulations](https://doi.org/10.23919/PSCC.2018.8442948).
- Lundberg and Lee, [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).
- [Captum KernelShap documentation](https://captum.ai/api/kernel_shap.html).

See the repository's `LICENSE` and the upstream model and dataset terms for licensing information. Preserve upstream attribution when redistributing the code.
