import numpy as np
import pandas as pd
import dask.dataframe as dd

from pathlib import Path
from automl import AutomatedRegression
from dask.distributed import Client, LocalCluster
from sklearn.metrics import root_mean_squared_error

from soba_fluxsar.utils.kmeans_resampling import modified_hkmeans_resample
from soba_fluxsar.utils.variables import VARIABLES_TRAINING


###################################################
#################### INPUTS #######################
###################################################

## -- Data source and training output
experiment = 'SOBA_WV_training_v1'
# CHANGE PATH (input): your folder with the public WV files, for the training datasets
data_input = [str(i) for i in Path('/project/fluxsar/Public/SOBA/Data/WV/').rglob("*S1?_reference_train_dataset_WV_*_20261229_*ERA5_?.?.parquet")]
# CHANGE PATH (output): your folder for the trained models
write_folder = f'/project/fluxsar/Data/Sentinel-1/Products/Experiments/20261009_WV_SOBA_VV/models/{experiment}/'

## -- Model search and evaluation
target = ['era5_coare_hsb']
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
stacking_meta_learner = 'loss'
random_state = 42

## -- define an optimisation metric
from scipy.stats import wasserstein_distance
from sklearn.metrics import r2_score

lam = 1  # weight of the average fit relative to the distributional fit

def metric_optimise(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).reshape(len(y_true), -1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(len(y_pred), -1)

    # Wasserstein distance (distributional fit), relative to the spread of the target, plus 1 - r2 (average fit),
    # on the flux in W/m2
    losses = [
        wasserstein_distance(
            y_true[:, i],
            y_pred[:, i]
        ) / np.std(y_true[:, i]) + lam * (1 - r2_score(y_true[:, i], y_pred[:, i]))
        for i in range(len(target))
    ]

    # Negative because the optimizer maximizes the objective
    loss_total = -np.sum(losses)

    return loss_total


## -- the incidence angle is withheld, because within a swath it tracks the orbit and so encodes latitude
## -- (corr(incidence, lat) = 0.89 within WV1 and within WV2). Only a WV1/WV2 flag is provided instead.
SWATH_THRESHOLD = 30.0  # degrees; WV1 spans ~21.7-24.3 deg, WV2 ~35.7-37.3 deg
FEATURES = [v for v in VARIABLES_TRAINING if v != 'sar_incidence_angle'] + ['sar_wv_swath']

def add_swath_flag(df):
    return (df['sar_incidence_angle'] > SWATH_THRESHOLD).astype('int8')  # 0 = WV1, 1 = WV2

## -- Dask worker resources
n_workers = 2
memory_limit = '45GiB'
threads_per_worker = 1

metric_assess = [metric_optimise]

####################################################
#################### PROCESSING ####################
####################################################
if __name__ == "__main__":

    with LocalCluster(n_workers = n_workers, memory_limit = memory_limit, threads_per_worker=threads_per_worker) as cluster, Client(cluster) as client:

        df_filt = dd.read_parquet(
            data_input,
            engine="pyarrow",
        )

        df_filt = df_filt.drop_duplicates() 
        df_filt = df_filt.compute()
        df_filt = df_filt.reset_index(drop=True)

    ## -- prepare data for ML ingestion
    y = df_filt[target]
    df_filt['sar_wv_swath'] = add_swath_flag(df_filt)
    X = df_filt[FEATURES]

    ## -- prepare ML models
    results_linear = AutomatedRegression(
        y = y, 
        X = X, 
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
        stacking_meta_learner = stacking_meta_learner,
        random_state = random_state)

    results_boosted = AutomatedRegression(
        y = y, 
        X = X, 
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
        stacking_meta_learner = stacking_meta_learner,
        random_state = random_state)

    ## -- perform machine learning
    results_linear.model_hyperoptimise()

    results_boosted.apply()
    results_boosted.summary
