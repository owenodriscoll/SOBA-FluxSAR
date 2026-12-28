"""
Inference of SOBA_WV_sensible_v1 (sensible heat flux) as a SOBA challenger dataset, following "Format description for reference parquet
datasets" v1.3.0 (sections 1.3, 3.3 and 4):
https://soba.ifremer.fr/documents/dataset_description/SOBA_dataset_description_parquet_catalogue.pdf

Two files, S1_challenger_<challenger-name>_WV_<productiondate>_<version>.parquet, each for all platforms:
- FluxSAR: the challenger dataset, with the scenes from the update of the WV calibration (2020-05-12) onwards
- FluxSAR-pre-20200512: optional, with the scenes before the update. The model is trained on 2023, i.e. on the updated calibration
Together they have one row per scene of the S1?_reference_test_dataset_WV files (all years except the 2023 training year) and
only the columns `primary_key` and `hsb_predicted`. The reference values are not included: join on `primary_key`. There is no
conformal step, so no scenes are held out for calibration.
"""
import subprocess
import cloudpickle
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from datetime import datetime
from pathlib import Path

from soba_fluxsar.utils.variables import VARIABLES_TRAINING

###################################################
#################### INPUTS #######################
###################################################

experiment = '20261009_WV_SOBA_VV'
# CHANGE PATH (input): your folder with the public WV files (catalogues, datasets, predictions and models)
data_directory = Path('/project/fluxsar/Public/SOBA/Data/WV/')
# follows from data_directory: change it only to use your own model
model_path = data_directory / 'models/SOBA_WV_sensible_v1'
# CHANGE PATH (output): your folder for the new predictions
output_directory = Path(f'/project/fluxsar/Data/Sentinel-1/Products/Experiments/{experiment}/challenger/')

## -- challenger file name and content
challenger_name = 'FluxSAR'
model_name = 'SOBA_WV_sensible_v1'  # public name of the model, written to the file attributes
calibration_update = pd.Timestamp('2020-05-12')  # update of the WV calibration, scenes before it go to a separate file
challenger_version = 'v1'  # incremental: v1 is the first submission, v2 the second, etc.
prediction_column = 'hsb_predicted'  # upward sensible heat flux in W/m2
platforms = ['S1A', 'S1B', 'S1C']
sort_cols = ['sar_time', 'sar_lat', 'sar_lon']

## -- as in training: a WV1/WV2 flag instead of the incidence angle
SWATH_THRESHOLD = 30.0  # degrees; WV1 spans ~21.7-24.3 deg, WV2 ~35.7-37.3 deg
FEATURES = [v for v in VARIABLES_TRAINING if v != 'sar_incidence_angle'] + ['sar_wv_swath']

def add_swath_flag(df):
    return (df['sar_incidence_angle'] > SWATH_THRESHOLD).astype('int8')  # 0 = WV1, 1 = WV2

def find_file(pattern):
    files = list(data_directory.glob(pattern))
    assert len(files) == 1, f'expected one file for {pattern}, found {files}'
    return files[0]

def library_version():
    """Commit of this repository, with the suffix -dirty if it has uncommitted changes."""
    repository = str(Path(__file__).resolve().parents[1])
    command = ['git', '-c', f'safe.directory={repository}', '-C', repository, 'describe', '--always', '--dirty', '--abbrev=12']
    result = subprocess.run(command, capture_output=True, text=True)
    return f'commit {result.stdout.strip()}' if result.returncode == 0 else 'unknown'

####################################################
#################### PROCESSING ####################
####################################################
if __name__ == "__main__":

    with open(model_path / 'stacked_model.cloudpickle', 'rb') as f:
        model = cloudpickle.load(f)

    results = []
    for platform in platforms:
        df = pd.read_parquet(
            find_file(f'{platform}_coaligned_catalogue_WV_*_20261012_*ERA5_?.?.parquet'),
            columns=list(dict.fromkeys(['primary_key'] + sort_cols + VARIABLES_TRAINING)),
            filters=[('legacy_usage', '==', 'Test')],
        ).reset_index()

        ## -- the scenes must be exactly those of the reference test dataset
        test_keys = pd.read_parquet(
            find_file(f'{platform}_reference_test_dataset_WV_*_20261012_*ERA5_?.?.parquet'), columns=['primary_key'],
        ).reset_index()['primary_key']
        df = df.drop_duplicates('primary_key')
        assert set(df['primary_key']) == set(test_keys), f'{platform}: scenes differ from the reference test dataset'

        ## -- scenes with missing SAR features stay in the file, with an empty prediction
        df['sar_wv_swath'] = add_swath_flag(df)
        valid = np.isfinite(df[VARIABLES_TRAINING]).all(axis=1).to_numpy()
        df[prediction_column] = np.nan
        df.loc[valid, prediction_column] = np.asarray(model.predict(df.loc[valid, FEATURES]), dtype=float).reshape(-1)
        print(f'{platform}: {len(df)} scenes, {(~valid).sum()} without prediction (missing SAR features)')

        results.append(df[['primary_key', prediction_column] + sort_cols])

    result = pd.concat(results).sort_values(sort_cols)
    assert result['primary_key'].is_unique

    ## -- the optional epoch before the calibration update is saved separately
    before_update = result['sar_time'] < calibration_update
    date_update = calibration_update.strftime('%Y-%m-%d')
    epochs = {
        challenger_name: (result[~before_update], f'from {date_update} (update of the WV calibration)'),
        f"{challenger_name}-pre-{calibration_update.strftime('%Y%m%d')}": (
            result[before_update], f'before {date_update} (update of the WV calibration); optional addition to {challenger_name}'),
    }

    now = datetime.now()
    output_directory.mkdir(parents=True, exist_ok=True)
    for name, (df_epoch, epoch) in epochs.items():

        ## -- global attributes: table 11 of the format description, and the origin of the inferences (section 3.3)
        attributes = {
            'title': 'SENTINEL-1 Challenger dataset WV',
            'source era5': 'Hourly ERA5 at 0.25 degree grid, fluxes from COARE3.6 (training target only)',
            'source ancillary datasets': 'none',
            'library used to produce the parquet': 'SOBA-FluxSAR (https://github.com/owenodriscoll/SOBA-FluxSAR)',
            'library version': library_version(),
            'creation date': now.strftime('%Y-%m-%d'),
            'challenger name': name,
            'challenger version': challenger_version,
            'model': model_name,
            'SAR input product-type': 'SLC',
            'satellites': ', '.join(f'SENTINEL-{p[1:]}' for p in platforms if df_epoch['primary_key'].str.startswith(p).any()),
            'polarization': 'VV',
            'epoch': epoch,
            'training period': '2023-01-01 to 2023-12-31 (excluded from this dataset)',
            prediction_column: 'upward surface sensible heat flux [W m-2], reference: era5_coare_hsb',
        }

        table = pa.Table.from_pandas(df_epoch[['primary_key', prediction_column]].astype({prediction_column: 'float32'}), preserve_index=False)
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **{k.encode(): v.encode() for k, v in attributes.items()}})

        path_output = output_directory / f"S1_challenger_{name}_WV_{now.strftime('%Y%m%d')}_{challenger_version}.parquet"
        print(f'saving {len(df_epoch)} scenes to {path_output}')
        pq.write_table(table, path_output, compression='zstd', compression_level=3)
