# LIB-SX Anomaly Detection

**Paper** — Simulator-assisted deep-learning framework for anomaly detection in continuous solvent extraction to support reliable metal recovery in lithium-ion battery recycling

These notebooks compare seven methods for detecting anomalies in simulated pH trajectories during continuous solvent extraction.

**Neural models**

- FNN-AE
- LSTM-AE
- MAD-GAN + DAE
- TadGAN-style DAE

**Classical monitors**

- Direct pH-CUSUM
- PCA-SPE
- PCA-T²

Notebook 07 compares [11 FNN-AE configurations](#ablation-design-in-notebook-07). The seven-model comparison covers two [evaluation noise levels](#study-conditions), 0.01 and 0.03 pH.

## Repository Structure

```text
working_directory/
├── Simulator-assisted-SX-anomaly-detection/
│   ├── 01_FNN_AE.ipynb … 08_Noise_Robustness.ipynb
│   ├── Training/                 # Four optional training notebooks
│   ├── calibration_metrics.py
│   ├── requirements.txt
│   ├── LICENSE
│   └── README.md
├── SX_dataset/
│   ├── 01_Raw_trajectories/     # Simulator output before measurement noise
│   ├── 02_Training_data/
│   ├── 03_Validation_Test_data/
│   ├── 04_Fault_data/
│   ├── checkpoints/
│   └── README.md
└── trained_models/               # Created only when training new models
```

## Data

Use the **36-scenario release** of the [companion dataset on Mendeley Data](https://doi.org/10.17632/ygcbs22yd4.2). Look for seven PKLs and the `checkpoints/` folder. Use the code and data from the same revision. The neural evaluation notebooks check the supplied weights against the SHA-256 hashes for this release.

Place the extracted `SX_dataset` folder and the GitHub repository in the same parent directory. The code folder may have any name, including the `-main` suffix added to a GitHub download. Keep the data folder named `SX_dataset` and open each notebook from its own folder. With this layout, all 12 notebooks locate the data automatically.

If the dataset has a different name or location, set `SX_DATA_DIR` to its absolute path before launching Jupyter. The path should point to the folder containing `02_Training_data/`, `03_Validation_Test_data/`, `04_Fault_data/` and `checkpoints/`.

Load notebooks, PKLs and PyTorch checkpoints only from trusted sources.

| Data folder | Files | Used for |
|---|---|---|
| `01_Raw_trajectories/` | `Normal_trajectories.xlsx`, `Fault_trajectories.xlsx` | Optional 12 s simulator outputs before measurement noise. The notebooks use the 1 min PKL inputs. |
| `02_Training_data/` | `Train_001.pkl`, `Train_003.pkl` | Fitting the statistical monitors and optional neural training |
| `02_Training_data/` | `Train_005.pkl` | Optional higher-noise neural training only |
| `03_Validation_Test_data/` | `Validation_Test_001.pkl`, `Validation_Test_003.pkl` | Normal validation and held-out normal tests in separate splits |
| `04_Fault_data/` | `Fault_001.pkl`, `Fault_003.pkl` | The 36 fault scenarios at each evaluation noise level |
| `checkpoints/` | 110 unique best-weight files | Two segments per fit across seeds 42–46 |

The suffixes `001`, `003` and `005` denote pH noise SDs of 0.01, 0.03 and 0.05. Reproducing all published comparisons uses six PKLs and the checkpoints. The seventh PKL, `Train_005.pkl`, is needed only to fit higher-noise neural models.

## Recommended Execution Order

Follow the [installation instructions](#environment) once before executing any notebook.

**To reproduce the paper, open [06](06_Seven_Model_Comparison.ipynb), [07](07_Ablation_Study.ipynb) or [08](08_Noise_Robustness.ipynb) and select Restart Kernel and Run All Cells.** The saved tables are visible when you open the notebook. Running all cells recomputes them. No prior execution, result CSVs or neural retraining are required. All eight evaluation notebooks keep results in memory and display tables inline.

| Notebook | Evaluation |
|---|---|
| [01 · FNN-AE](01_FNN_AE.ipynb) | Selected configuration (TS) and [pH and CUSUM plots](#visualization), including close-ups of fault detection |
| [02 · LSTM-AE](02_LSTM_AE.ipynb) | LSTM sequence reconstruction |
| [03 · MAD-GAN](03_MAD_GAN.ipynb) | Adversarial sequence reconstruction |
| [04 · TadGAN](04_TadGAN.ipynb) | TadGAN-style sequence reconstruction |
| [05 · Statistical benchmarks](05_Statistical_Benchmarks.ipynb) | Fit and evaluate direct pH-CUSUM, PCA-SPE and PCA-T² |
| [06 · Seven-model comparison](06_Seven_Model_Comparison.ipynb) | All seven methods at 0.01 pH |
| [07 · Ablation study](07_Ablation_Study.ipynb) | All 11 FNN-AE configurations at 0.01 pH |
| [08 · Noise robustness](08_Noise_Robustness.ipynb) | All seven methods side by side at 0.01 and 0.03 pH |

Keep the notebooks together with their original names and cell tags. Notebooks 06 and 08 read the evaluation definitions in 01–05. Notebook 07 reads the FNN-AE architecture from 01. No saved outputs or settings from those notebooks enter the calculations. The statistical monitors are fitted from the supplied normal training data for each condition.

**To reproduce the published results, retain the default checkpoint settings.**

- **Notebooks 01–04 and 07:** `CHECKPOINT_DIR = None`
- **Notebooks 06 and 08:** `LOCAL_FITS = {}`

In notebooks 01–05, the evaluation noise level can be selected using `EXPERIMENT`.

- `"primary"` — 0.01 pH
- `"robustness"` — 0.03 pH

## Study Conditions

The table gives the sensor-noise standard deviation (SD) used at each stage of the experiment.

| Experiment | Training noise SD (pH) | Checkpoint-selection SD (pH) | Detector validation, test and fault SD (pH) |
|---|---:|---:|---|
| Primary DL with denoising | 0.03 | 0.03 | 0.01 |
| Primary FNN without denoising | 0.01 | 0.01 | 0.01 |
| Primary classical monitors | 0.01 | — | 0.01 |
| Robustness DL | 0.05 | 0.03 | 0.03 |
| Robustness classical monitors | 0.03 | — | 0.03 |

## Ablation Design in Notebook 07

Configurations with the same weight family use the same released checkpoints for each seed.

| Configuration | Input | Denoising | Residual standardization | CUSUM | Weight family |
|---|---|---|---|---|---|
| T0 | Time + pH | on | on | on | T0 |
| TD | Time + pH | off | on | on | TD |
| TS | Time + pH | on | off | on | T0 |
| TC | Time + pH | on | on | off | T0 |
| P0 | pH only | on | on | on | P0 |
| PD | pH only | off | on | on | PD |
| PS | pH only | on | off | on | P0 |
| PC | pH only | on | on | off | P0 |
| TSC | Time + pH | on | off | off | T0 |
| TSD | Time + pH | off | off | on | TD |
| TSDC | Time + pH | off | off | off | TD |

## Evaluation Outputs

In 06–08, the first comparison shows the early window at the 1% validation FAR target. The other tables cover the remaining window and target combinations. To inspect the numerical records after execution, use the following in-memory objects.

| Object | Contents |
|---|---|
| `metrics` | Per-seed or single-fit results, including validation counts and evaluation metrics |
| `fault_times` | Detection status, first exceedance, confirmation, delay and first triggering channel for each scenario |
| `normal_events` | False-alarm events in independent normal tests |
| `channel_thresholds` | Limits by operating segment and channel or statistic |
| `tables["early", 1]` | Summary at the 1% validation target in 06–08 with full comparison settings |

Notebook 08 uses the four unprefixed record tables for 0.01 pH and the corresponding `robust_` names for 0.03 pH. Newly calculated outputs remain in the kernel until it is closed. Save a copy of the notebook to retain different outputs.

## Visualization

Open [01 · FNN-AE](01_FNN_AE.ipynb) and scroll to **Visualization**. Five plots are saved for normal test case 1 and faults F01 and F02 at 0.01 pH, seed 42 and a 1% validation FAR target.

| Section | Left panel | Right panel |
|---|---|---|
| Normal operating conditions | Measured pH | Channel-wise CUSUM with false alarms |
| Fault operating conditions | Measured pH | Channel-wise CUSUM with detection thresholds |
| CUSUM responses near fault injection | Full 48 h CUSUM | Close-up of injection and alarm confirmation |

The close-up highlights the first triggering channel and its threshold. If several channels trigger together, the plot highlights all of them. The time window expands to include late confirmations and temporary fault removal. Zooming changes only the displayed axis limits and channel emphasis.

To view another case, run the notebook once with `KEEP_SCORES = True` (the default). Edit **Settings** under **Visualization**, then rerun that cell and the cells below it. For example, to inspect the temporary fault F34, use

```python
SEED = 42
TARGET_FAR = 1
NORMAL_CASE = 1
FAULT_CASE = "F34"
```

Choose a seed from the evaluated `SEEDS`, a validation FAR target of `0` or `1` (%), and a normal test case from `1` to `20`. Set `FAULT_CASE` to one ID from `"F01"` to `"F36"` or a list such as `["F01", "F02"]`. To switch to 0.03 pH, set `EXPERIMENT = "robustness"` at the top and rerun the notebook.

Normal plots mark confirmed false alarms. Fault plots mark injection, the first qualifying alarm confirmation and its triggering channel, and removal for temporary faults (F33–F36). Shading begins at confirmation and ends with each alarm event.

## Evaluation Protocol

- **Alarm determination.** An alarm is confirmed after three consecutive threshold exceedances on the same channel or PCA statistic. Detection delay runs from injection to confirmation of the first new alarm that starts at or after injection. Pointwise labels include the first two samples of each qualifying run.
- **Threshold calibration.** Detection thresholds are determined separately for start-up and steady-state operation using normal validation data at pointwise false alarm rate (FAR) targets of 0% and 1%.
- **Evaluation windows.** Performance is evaluated over both the early window and the full 48 h trajectory. The early window ends at 900 min for normal and fixed-onset trajectories or 200 min after fault injection for random-onset scenarios.
- **Performance metrics.** For neural models and direct pH-CUSUM, AUROC and AUPRC (average precision) use the maximum of the seven channel scores divided individually by their respective thresholds. For PCA, each statistic is divided by its segment-specific threshold. Temporary faults are included only in event-level evaluation.

Detailed evaluation procedures are described in Sections 2.6.3 and 2.6.5 of the manuscript.

## Environment

Use a clean Python 3.10 environment. Checkpoint evaluation was verified with Python 3.10.9, PyTorch 2.5.1 (CUDA 12.1) and Matplotlib 3.7.0 on Windows. The supplied installation file targets the CUDA 12.1 build of PyTorch. Run the following commands from the code folder to install the [requirements](requirements.txt) and start JupyterLab.

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab ipykernel
python -m jupyterlab
```

## Optional Retraining

Training is separate from evaluation. The four notebooks in `Training/` reuse the network and input definitions from the matching evaluation notebook. They load only tagged definitions. There is no need to run an evaluation first.

1. Open the training notebook for the desired architecture. Choose `SEEDS = [42]` for a single run or `SEEDS = list(range(42, 47))` for the five paper seeds.
2. Run the **Setup** cells through **Setup complete**. These cells only prepare the training functions. You can select the first training heading and use **Run All Above**.
3. **Run only the launch cell under the desired heading.** Avoid Run All in training notebooks. Each section selects its own PKLs and trains both the start-up and steady-state models. Do not edit PKL paths to change the noise condition.
4. Follow the printed settings to [evaluate locally trained models](#evaluate-locally-trained-models).

### FNN-AE training sections

Open [Training/01_FNN_AE_Training.ipynb](Training/01_FNN_AE_Training.ipynb). The numbers in the file columns are the corresponding PKL suffixes.

| Heading | Purpose | Train | Validation_Test for checkpoint selection | Evaluation |
|---|---|---|---|---|
| A | Time + pH with denoising (T0 weights) | 003 | 003 | Selected TS in 01 and T0, TS, TC, TSC in 07 |
| B | Time + pH without denoising (TD) | 001 | 001 | TD, TSD, TSDC in 07 |
| C | pH only with denoising (P0) | 003 | 003 | P0, PS, PC in 07 |
| D | pH only without denoising (PD) | 001 | 001 | PD in 07 |
| E | All four baseline families in one call | As in A–D | As in A–D | All 11 configurations in 07 and the selected model in 01 |
| F | Higher-noise Time + pH with denoising | 005 | 003 | 0.03 pH in 01 and 08 |

**Use E once for all 11 ablations.** Each seed needs four families of two operating segments, giving eight checkpoint files. With five seeds this gives 40 files. Standardization and CUSUM only change scoring. If A has already been trained, run B, C and D to add the remaining families. Section F uses CUDA graphs and requires a CUDA-capable PyTorch installation. It is separate from the baseline ablation study.

### Sequence-model training sections

| Notebook | A · Baseline | B · Higher noise |
|---|---|---|
| [Training/02_LSTM_AE_Training.ipynb](Training/02_LSTM_AE_Training.ipynb) | Train_003 | Train_005 |
| [Training/03_MAD_GAN_Training.ipynb](Training/03_MAD_GAN_Training.ipynb) | Train_003 | Train_005 |
| [Training/04_TadGAN_Training.ipynb](Training/04_TadGAN_Training.ipynb) | Train_003 | Train_005 |

Both sections select weights using the validation split of `Validation_Test_003.pkl`. Evaluation uses 0.01 pH for A and 0.03 pH for B. Only the validation split enters checkpoint selection. The study used fault scenarios for configuration selection and evaluation. The independent normal test split was reserved for evaluation.

### Evaluate locally trained models

By default, training saves new checkpoints in `trained_models/` beside the code and data folders. The supplied weights in `SX_dataset/checkpoints/` remain unchanged. To select a different output location, set `SX_RESULTS_DIR` to an absolute path outside the code and data folders before starting Jupyter.

Each training notebook displays the settings for individual model evaluation. Enter the relevant settings in the first code cell of the evaluation notebook, then run all cells.

| Evaluation | Notebook | Settings |
|---|---|---|
| Individual model evaluation | 01–04 | `EXPERIMENT`, `CHECKPOINT_DIR`, `SEEDS` |
| FNN-AE ablation study | 07 | `CHECKPOINT_DIR`, `SEEDS`, `FAMILIES` |
| Seven-model comparison | 06, 08 | `LOCAL_FITS` |

In notebooks 06 and 08, each model listed in `LOCAL_FITS` requires checkpoints for all five training seeds (42–46). The remaining neural models use the distributed checkpoints.

### Reproducibility

To reproduce the results reported in the manuscript, use the distributed checkpoints and default evaluation settings. Retraining may yield different results even with the same random seeds because of differences in hardware, software and stochastic training processes. For locally trained models, the evaluation notebooks recalibrate detection thresholds on normal validation data at false alarm rate (FAR) targets of 0% and 1%.

## License

The [MIT license](LICENSE) covers the code. The companion dataset and model weights are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
