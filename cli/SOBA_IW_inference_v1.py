"""
Inference of SOBA_IW_sensible_v1 (sensible heat flux) as a SOBA challenger dataset, following "Format description for reference parquet
datasets" v1.3.0 (sections 1.3, 2.3 and 4):
https://soba.ifremer.fr/documents/dataset_description/SOBA_dataset_description_parquet_catalogue.pdf

One file for all platforms, S1_challenger_<challenger-name>_IW_<productiondate>_<version>.parquet, with one row per tile of the
S1_reference_test_dataset_IW file, in the same order (all years up to the end of 2024, except the 2023 training year). Later tiles are
left out, because the Mediterranean is not available after 2024; S1C only has data from 2025 and is therefore not included. There is
no conformal step, so no tiles are held out for calibration.

The only columns are `primary_key` and `hsb_predicted`. The reference values are not included: join on `primary_key`.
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

platforms = ['S1A', 'S1B']  # S1C only has data from 2025, after last_year
last_year = 2024  # the Mediterranean is not available after 2024

## -- challenger file name and content
challenger_name = 'FluxSAR'
model_name = 'SOBA_IW_sensible_v1'  # public name of the model, written to the file attributes
challenger_version = 'v2'  # incremental: v1 is the first submission, v2 the second, etc.
prediction_column = 'hsb_predicted'  # upward sensible heat flux in W/m2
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
        'satellites': ', '.join(f'SENTINEL-{p[1:]}' for p in platforms),
        'polarization': 'VV',
        'period': f'up to {last_year}-12-31 (the Mediterranean is not available afterwards)',
        'training period': '2023-01-01 to 2023-12-31 (excluded from this dataset)',
        'primary_key': 'sar_safe_grd, sar_lon and sar_lat (0.01 degree)',
        prediction_column: 'upward surface sensible heat flux [W m-2], reference: era5_coare_hsb',
    }
    schema = pa.schema([('primary_key', pa.large_string()), (prediction_column, pa.float32())], metadata=attributes)

    output_directory.mkdir(parents=True, exist_ok=True)
    path_output = output_directory / f"S1_challenger_{challenger_name}_IW_{now.strftime('%Y%m%d')}_{challenger_version}.parquet"
    path_partial = path_output.with_suffix('.partial')  # renamed once all years are complete

    catalogues = [find_file(f'{platform}_coaligned_catalogue_IW_*_20261229_*ERA5_CERRA_1.0.parquet') for platform in platforms]
    test_file = find_file('S1_reference_test_dataset_IW_20261229_sensible-heat-flux_1.0.parquet')

    ## -- one year of one platform at a time, to limit the memory use
    n_total = 0
    with pq.ParquetWriter(path_partial, schema, compression='zstd', compression_level=3) as writer:
        for year in range(2014, last_year + 1):
            results = []
            for path_year in [path for catalogue in catalogues for path in catalogue.glob(f'year={year}')]:
                df = pd.read_parquet(
                    path_year,
                    columns=list(dict.fromkeys(['primary_key'] + sort_cols + VARIABLES_TRAINING)),
                    filters=[('legacy_usage', '==', 'Test')],
                ).reset_index()
                if len(df) == 0:  # training year
                    continue

                ## -- tiles with missing SAR features stay in the file, with an empty prediction
                valid = np.isfinite(df[VARIABLES_TRAINING]).all(axis=1).to_numpy()
                df[prediction_column] = np.nan
                df.loc[valid, prediction_column] = np.asarray(model.predict(df.loc[valid, VARIABLES_TRAINING]), dtype=float).reshape(-1)
                print(f'{path_year.parent.name[:3]} {year}: {len(df)} tiles, {(~valid).sum()} without prediction (missing SAR features)', flush=True)
                results.append(df[['primary_key', prediction_column] + sort_cols])
            if not results:
                continue
            result = pd.concat(results).sort_values(sort_cols)

            ## -- the tiles must be exactly those of the reference test dataset, in the same order
            period = [('sar_time', '>=', pd.Timestamp(f'{year}-01-01')), ('sar_time', '<', pd.Timestamp(f'{year + 1}-01-01'))]
            test_keys = pd.read_parquet(test_file, columns=['primary_key'], filters=period).index
            assert result['primary_key'].is_unique, f'{year}: tiles are not unique'
            assert np.array_equal(result['primary_key'], test_keys), f'{year}: tiles differ from the reference test dataset'

            writer.write_table(pa.Table.from_pandas(result[schema.names], schema=schema, preserve_index=False, safe=False))
            n_total += len(result)

    assert n_total == pq.ParquetFile(test_file).metadata.num_rows, 'years are missing'
    path_partial.rename(path_output)
    print(f'saved {n_total} tiles to {path_output}')
