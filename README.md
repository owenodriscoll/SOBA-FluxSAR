# SOBA-FluxSAR
Training, inference and evaluation of the baseline models that estimate the sensible heat flux from Sentinel-1 SAR images, for the SAR Ocean Benchmark Analysis (SOBA). The method, the product and the benchmark scores are described in SOBA TN10, the input data in TN6.

| Model | Sentinel-1 mode | Model file |
|---|---|---|
| `SOBA_WV_sensible_v1` | WV | [SOBA/Data/WV/models](https://public.spider.surfsara.nl/project/fluxsar/SOBA/Data/WV/models/SOBA_WV_sensible_v1/) |
| `SOBA_IW_sensible_v1` | IW | [SOBA/Data/IW/models](https://public.spider.surfsara.nl/project/fluxsar/SOBA/Data/IW/models/SOBA_IW_sensible_v1/) |

The datasets and the predictions are in the folders [WV](https://public.spider.surfsara.nl/project/fluxsar/SOBA/Data/WV/) and [IW](https://public.spider.surfsara.nl/project/fluxsar/SOBA/Data/IW/).

## Files
`<mode>` is `WV` or `IW`.

| File | Purpose |
|---|---|
| **`cli/`** | |
| `SOBA_<mode>_training_v1.py` | Hyperparameter search and stacking of the model |
| `SOBA_<mode>_inference_v1.py` | Predictions for all test scenes, written as SOBA challenger dataset |
| `SOBA_benchmark_scores_v1.py` | Benchmark scores of TN10 (instantaneous, spatial, temporal and combined), with the summary figures |
| `SOBA_colocate_buoy_vignette.py` | Co-location of the WV scenes with the tropical moored buoys |
| **`notebooks/`** | |
| `SOBA_benchmark_scores_v1.ipynb` | The same benchmark scores and figures for WV and IW, to score your own predictions. Needs only the public files, not this package |
| `SOBA_<mode>_reference_inferences_v1.ipynb` | Evaluation against ERA5+COARE3.6; for IW also against CERRA, and across the swath |
| `SOBA_example_predictions_v1.ipynb` | Example IW scene and WV track |
| `SOBA_WV_buoy_comparison_v1.ipynb` | Comparison to the buoys, and the scores per sensor and swath |
| **`src/soba_fluxsar/`** | |
| `utils/variables.py` | Names and order of the SAR features |
| `utils/kmeans_resampling.py` | K-means selection of the training data |
| `metrics.py`, `plotting/` | Scores and figures of the notebooks |

## Installation
Use Python 3.12; other versions are not tested.

```bash
conda create -n ENVNAME -c conda-forge python=3.12 gdal
conda activate ENVNAME
git clone https://github.com/owenodriscoll/SOBA-FluxSAR.git
cd SOBA-FluxSAR
python3 -m pip install -e .
```

To load the trained models, use the package versions with which they were made:

```bash
python3 -m pip install py-automl-lib==2.2.14 scikit-learn==1.7.2 lightgbm==4.7.0 catboost==1.2.10 xgboost==3.4.1 cloudpickle==3.1.2
```

The example notebook also needs the package `hard`: install it with `python3 -m pip install -e ".[examples]"`.

## Usage
The input and output folders are set in each script and notebook, and refer to the Spider cluster. Replace them with your own folders: each one has a comment above it that starts with `# CHANGE PATH`, and says what the folder contains. To list them all:

```bash
grep -rn -A1 "CHANGE PATH" cli notebooks
```

Keep the names of the public files, because the scripts and notebooks search for them. Some input is not public, for example the SAR images of the example notebook. The comment says so.

```bash
python cli/SOBA_WV_training_v1.py
python cli/SOBA_WV_inference_v1.py
python cli/SOBA_benchmark_scores_v1.py WV      # or IW, which needs 64 GB of memory
```
