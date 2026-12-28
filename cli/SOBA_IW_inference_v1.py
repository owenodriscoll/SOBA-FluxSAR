"""
Inference of SOBA_IW_sensible_v1 (sensible heat flux) as a SOBA challenger dataset, following "Format description for reference parquet
datasets" v1.3.0 (sections 1.3, 2.3 and 4):
https://soba.ifremer.fr/documents/dataset_description/SOBA_dataset_description_parquet_catalogue.pdf

One file for all platforms, S1_challenger_<challenger-name>_IW_<productiondate>_<version>.parquet, with one row per tile of the
S1?_reference_test_dataset_IW files up to the end of 2024 (all years except the 2023 training year). Later tiles are left out,
because the Mediterranean is not available after 2024; S1C only has data from 2025 and is therefore not included. There is no
conformal step, so no tiles are held out for calibration.

`primary_key` is not unique for IW: its coordinates are rounded to 0.1 degree, while neighbouring tiles are ~0.09 degree apart, so
~13 % of the tiles share their key with a neighbour. `sar_lat` and `sar_lon` are therefore added to the columns of the format
description. Join on `primary_key`, `sar_lat` and `sar_lon`; the reference values are not included.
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

experiment = '20261009_IW_SOBA_VV'
# CHANGE PATH (input): your folder with the public IW files (catalogues, datasets, predictions and models)
data_directory = Path('/project/fluxsar/Public/SOBA/Data/IW/')
# follows from data_directory: change it only to use your own model
model_path = data_directory / 'models/SOBA_IW_sensible_v1'
# CHANGE PATH (output): your folder for the new predictions
output_directory = Path(f'/project/fluxsar/Data/Sentinel-1/Products/Experiments/{experiment}/challenger/')

## -- production date of the catalogue of each platform (S1C only has data from 2025, after last_year)
catalogues = {'S1A': '20261223', 'S1B': '20261223'}
last_year = 2024  # the Mediterranean is not available after 2024

## -- challenger file name and content
challenger_name = 'FluxSAR'
model_name = 'SOBA_IW_sensible_v1'  # public name of the model, written to the file attributes
challenger_version = 'v1'  # incremental: v1 is the first submission, v2 the second, etc.
prediction_column = 'hsb_predicted'  # upward sensible heat flux in W/m2
key_cols = ['primary_key', 'sar_lat', 'sar_lon']
tile_cols = ['sar_safe_grd', 'sar_lat', 'sar_lon']  # identify a tile without the primary key
sort_cols = ['sar_time', 'sar_lat', 'sar_lon']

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

def tile_hashes(df):
    """Sorted hash per tile, to compare two sets of tiles."""
    return np.sort(pd.util.hash_pandas_object(df[tile_cols], index=False).to_numpy())

####################################################
#################### PROCESSING ####################
####################################################
if __name__ == "__main__":

    with open(model_path / 'stacked_model.cloudpickle', 'rb') as f:
        model = cloudpickle.load(f)

    ## -- global attributes: table 11 of the format description, and the origin of the inferences (section 2.3)
    now = datetime.now()
    attributes = {
        'title': 'SENTINEL-1 Challenger dataset IW',
        'source era5': 'Hourly ERA5 at 0.25 degree grid, fluxes from COARE3.6 (training target only)',
        'source ancillary datasets': 'none',
        'library used to produce the parquet': 'SOBA-FluxSAR (https://github.com/owenodriscoll/SOBA-FluxSAR)',
        'library version': library_version(),
        'creation date': now.strftime('%Y-%m-%d'),
        'challenger name': challenger_name,
        'challenger version': challenger_version,
        'model': model_name,
        'SAR input product-type': 'GRD',
        'satellites': ', '.join(f'SENTINEL-{p[1:]}' for p in catalogues),
        'polarization': 'VV',
        'period': f'up to {last_year}-12-31 (the Mediterranean is not available afterwards)',
        'training period': '2023-01-01 to 2023-12-31 (excluded from this dataset)',
        'primary_key': 'not unique: coordinates rounded to 0.1 degree; join on primary_key, sar_lat and sar_lon',
        prediction_column: 'upward surface sensible heat flux [W m-2], reference: era5_coare_hsb',
    }
    schema = pa.schema(
        [('primary_key', pa.string()), ('sar_lat', pa.float32()), ('sar_lon', pa.float32()), (prediction_column, pa.float32())],
        metadata=attributes,
    )

    output_directory.mkdir(parents=True, exist_ok=True)
    path_output = output_directory / f"S1_challenger_{challenger_name}_IW_{now.strftime('%Y%m%d')}_{challenger_version}.parquet"
    path_partial = path_output.with_suffix('.partial')  # renamed once all platforms are complete

    ## -- one year of one platform at a time, to limit the memory use
    n_total = 0
    with pq.ParquetWriter(path_partial, schema, compression='zstd', compression_level=3) as writer:
        for platform, date in catalogues.items():
            catalogue = find_file(f'{platform}_coaligned_catalogue_IW_*_{date}_*ERA5_CERRA_0.2.parquet')
            test_file = find_file(f'{platform}_reference_test_dataset_IW_*_{date}_*ERA5_CERRA_0.2.parquet')

            hashes = []
            for path_year in sorted(catalogue.glob('year=*')):
                if int(path_year.name.split('=')[1]) > last_year:
                    continue
                df = pd.read_parquet(
                    path_year,
                    columns=list(dict.fromkeys(['primary_key', 'sar_safe_grd'] + sort_cols + VARIABLES_TRAINING)),
                    filters=[('legacy_usage', '==', 'Test')],
                ).reset_index()
                if len(df) == 0:  # training year
                    continue
                df = df.sort_values(sort_cols, ignore_index=True)
                assert not df.duplicated(key_cols).any(), f'{platform} {path_year.name}: tiles are not unique'

                ## -- tiles with missing SAR features stay in the file, with an empty prediction
                valid = np.isfinite(df[VARIABLES_TRAINING]).all(axis=1).to_numpy()
                df[prediction_column] = np.nan
                df.loc[valid, prediction_column] = np.asarray(model.predict(df.loc[valid, VARIABLES_TRAINING]), dtype=float).reshape(-1)
                print(f'{platform} {path_year.name}: {len(df)} tiles, {(~valid).sum()} without prediction (missing SAR features)', flush=True)

                writer.write_table(pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False, safe=False))
                hashes.append(tile_hashes(df))
                n_total += len(df)

            ## -- the tiles must be exactly those of the reference test dataset up to the end of last_year
            test_tiles = pd.read_parquet(test_file, columns=tile_cols, filters=[('sar_time', '<', pd.Timestamp(f'{last_year + 1}-01-01'))])
            assert np.array_equal(np.sort(np.concatenate(hashes)), tile_hashes(test_tiles)), f'{platform}: tiles differ from the reference test dataset'

    path_partial.rename(path_output)
    print(f'saved {n_total} tiles to {path_output}')
