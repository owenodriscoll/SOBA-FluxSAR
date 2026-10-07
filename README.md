# SOBA-FluxSAR
<!-- ## Intro
Repository detailing the FluxSAR processing chain to estimate fluxes from Sentinel-1 SAR images. Summary notebooks are provided following:
- `TUTORIAL` These detail the download, processing and model development stages on a fraction of data, for illustrative purposes
- `RESULTS` These illustrate the generation of figures using the complete set of FluxSAR data available on Zenodo (see link below) -->

## Installation
Create a new environment to prevent pip install from breaking anything. Specify Python version 3.12 (it has not been tested for other versions).

```bash
conda create -n ENVNAME -c conda-forge python=3.12
```

Activate new environment
```bash
conda activate ENVNAME
```

Install GDAL (needed to open SAR scenes using `xsar`)
```bash
conda install gdal
```

Install other dependencies
```bash
git clone git@github.com:owenodriscoll/SOBA-FluxSAR.git
cd ../SOBA-FluxSAR
python3 -m pip install -e .
```

## Data preparation
<!-- Data for the demo notebooks can be retrieved from [10.5281/zenodo.19456077](https://doi.org/10.5281/zenodo.19456077). Thata data repository contains two directories (stored as `.zip`) and four `.parquet.zstd` files. Unzip the directories and place these, along with the `.parquet.zstd` files, in the `/FluxSAR-demo/data/` folder. From here they will be automatically called in the notebooks (you can of course also change the paths in the notebooks)

| File | Description |
|------|-------------|
| `WV_latent_v3_2022-05-12_2025-12-31.parquet.zstd` | Contains features, targets and latent heat flux predictions for global WV vignettes |
| `WV_sensible_v1_2022-05-12_2025-12-31.parquet.zstd` | Contains features, targets and sensible heat flux predictions for global WV vignettes |
| `IW_latent_v0_2014-01-01_2025-08-31.parquet.zstd` | Contains features, targets and latent heat flux predictions for subset of IW scenes (North Sea, Mediterranean, east coast of North America) |
| `IW_sensible_v0_2014-01-01_2025-08-31.parquet.zstd` | Contains features, targets and sensible heat flux predictions for subset of IW scenes (North Sea, Mediterranean, east coast of North America) |
| `WV_database.zip` | Contains features per WV vignette of entire WV archive from mid 2016 - end 2025. Note that scenes post and pre May 12th 2020 have significant calibration differences, and they should not be mixed without accounting for that (pending application of course). |
| `WV_classes.zip` | Contains classification labels for each WV vignette per satellite per year, using the operational classifier implemented at Ifremer based on Wang, C., et al., (2019). *A labelled ocean SAR imagery dataset of ten geophysical phenomena from Sentinel‐1 wave mode. Geoscience Data Journal*, 6(2), 105-115. |
| `TAOTRITON_PIRATA_RAMA_latent.parquet` | Sensible heat fluxes from available platforms in the tropical arrays |
| `TAOTRITON_PIRATA_RAMA_sensible.parquet` | Latent heat fluxes from available platforms in the tropical arrays | -->

