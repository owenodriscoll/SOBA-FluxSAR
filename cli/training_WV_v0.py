import numpy as np
import pandas as pd
import dask.dataframe as dd

from pathlib import Path
from automl import AutomatedRegression
from dask.distributed import Client, LocalCluster
from sklearn.metrics import root_mean_squared_error

from soba_fluxsar.utils.kmeans_resampling import modified_hkmeans_resample
from soba_fluxsar.metrics import signed_log
from soba_fluxsar.utils.variables import VARIABLES_TRAINING


###################################################
#################### INPUTS #######################
###################################################

## -- Data source and training output
experiment = 'training_WV_v0'
data_input = [str(i) for i in Path('/project/fluxsar/Public/SOBA/Data/WV/').rglob("*S1?_coaligned_catalogue*_20261009_*ERA5_?.?.parquet")]
write_folder = f'/project/fluxsar/Data/Sentinel-1/Products/Experiments/20261009_WV_SOBA_VV/models/{experiment}/'

## -- Training data selection
target = ['era5_coare_hsb', 'era5_coare_hlb']
training_start_date = pd.Timestamp('2023-01-01')
training_end_date = pd.Timestamp('2024-01-01')
classes_to_include = ['WS', 'MCC', 'POS', 'AF']

## -- Area of interest and optional training exclusion bounds
lat_max_aoi = 70
lat_min_aoi = -70
lon_max_aoi = 180
lon_min_aoi = -180

## -- Resampling
resamp_nc = 100000  # Samples used to estimate the distribution landscape
resamp_L = 3  # Successive k-means clustering layers
resamp_ki = [50, 25, 10]  # Neighbours at each layer
resamp_eta = 0.99  # Prioritize rare events
resamp_rho = 0.25  # Fraction of training data to retain

## -- Model search and evaluation
test_frac = 0.01
timeout_study_linear = 4500
timeout_study_boosted = 18000
timeout_trial_linear = 450
timeout_trial_boosted = 1800
n_weak_models_linear = 0
n_weak_models_boosted = 5
n_trial_linear = 20
n_trial_boosted = 60
overwrite_stacked_model = False
reload_study = True
reload_trial_cap = True
optimisation_direction = 'maximize'
models_to_optimize_linear = ['bayesianridge', 'lassolars', 'knn']
models_to_optimize_boosted = ['lightgbm', 'catboost', 'xgboost']
models_to_assess = ['bayesianridge', 'lassolars', 'knn', 'lightgbm', 'catboost', 'xgboost']
random_state = 42

## -- define an optimisation metric
def metric_optimise(y_true, y_pred):
    y_true = np.asarray(y_true).copy()
    y_pred = np.asarray(y_pred).copy()

    y_pred_log = signed_log(y_pred)
    y_true_log = signed_log(y_true)

    # RMSE for each target
    rmses = [
        root_mean_squared_error(y_true_log[:, i], y_pred_log[:, i])
        for i in range(y_true.shape[1])
    ]

    # Product of all target RMSEs (such that relevant changes remain)
    loss_total = -np.prod(rmses)

    return loss_total

## -- Dask worker resources
n_workers = 2
memory_limit = '45GiB'
threads_per_worker = 1

###################################################
################ DERIVED SETTINGS #################
###################################################

extent = [lon_min_aoi, lon_max_aoi, lat_min_aoi, lat_max_aoi]

## -- Apply these filters before loading the full dataset to reduce memory use.
filters = [
    ('sar_lat', '>=', lat_min_aoi),
    ('sar_lat', '<=', lat_max_aoi),
    ('sar_lon', '>=', lon_min_aoi),
    ('sar_lon', '<=', lon_max_aoi),
    ('sar_time', '>=', training_start_date),
    ('sar_time', '<=', training_end_date),
]

metric_assess = [metric_optimise]

####################################################
#################### PROCESSING ####################
####################################################
if __name__ == "__main__":

    with LocalCluster(n_workers = n_workers, memory_limit = memory_limit, threads_per_worker=threads_per_worker) as cluster, Client(cluster) as client:

        df_filt = dd.read_parquet(
            data_input,
            engine="pyarrow",
            filters=filters
        )

        df_filt = df_filt.drop_duplicates() 
        df_filt = df_filt.compute()
        df_filt = df_filt.reset_index(drop=True)

    ## -- select appropriate indixes
    idx_train = df_filt['sar_vignette_class_label'].isin(classes_to_include)

    ## -- prepare data for ML ingestion
    y = df_filt[target]
    X = df_filt[VARIABLES_TRAINING]

    ## -- remove NaN values
    mask = (np.isfinite(y).all(axis=1)) & (np.isfinite(X).all(axis=1))
    y_pre = y.loc[idx_train & mask]
    X_pre = X.loc[idx_train & mask]

    ## -- kmeans resampling of input data  
    _, indices_reduced = modified_hkmeans_resample(
        D=X_pre,
        nc=resamp_nc,
        L=resamp_L,
        ki=resamp_ki,
        eta=resamp_eta,
        rho=resamp_rho
    )

    ## -- this has to be iloc, as the indices_reduced are not related to the actual index values 
    X_pre_resamp = X_pre.iloc[indices_reduced].copy()
    y_pre_resamp = y_pre.iloc[indices_reduced].copy()

    ## -- prepare ML models
    results_linear = AutomatedRegression(
        y = y_pre_resamp, 
        X = X_pre_resamp, 
        test_frac = test_frac, 
        timeout_study = timeout_study_linear,
        timeout_trial= timeout_trial_linear,
        n_trial = n_trial_linear,
        n_weak_models = n_weak_models_linear,
        metric_optimise = metric_optimise,
        metric_assess = metric_assess,
        overwrite_stacked_model=overwrite_stacked_model,
        reload_study = reload_study,
        reload_trial_cap= reload_trial_cap,
        optimisation_direction = optimisation_direction, 
        write_folder = write_folder,
        models_to_optimize = models_to_optimize_linear,
        random_state = random_state)

    results_boosted = AutomatedRegression(
        y = y_pre_resamp, 
        X = X_pre_resamp, 
        test_frac = test_frac, 
        timeout_study = timeout_study_boosted,
        timeout_trial= timeout_trial_boosted,
        n_trial = n_trial_boosted,
        n_weak_models = n_weak_models_boosted,
        metric_optimise = metric_optimise,
        metric_assess = metric_assess,
        overwrite_stacked_model=overwrite_stacked_model,
        reload_study = reload_study,
        reload_trial_cap= reload_trial_cap,
        optimisation_direction = optimisation_direction, 
        write_folder = write_folder,
        models_to_optimize = models_to_optimize_boosted,
        models_to_assess = models_to_assess,
        random_state = random_state)

    ## -- perform machine learning
    results_linear.model_hyperoptimise()

    results_boosted.apply()
    results_boosted.summary   # NOTE to WANDB
