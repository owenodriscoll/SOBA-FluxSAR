import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp


def envelope(df, param_x, param_y, begin, end, steps =25, log = True):
    """
    function to derive the median and quantiles for a pointcloud from a df with two specified parameters
    """
    
    placeholder = df.copy()
    
    if log == True:
        bins = np.logspace(begin, end, steps)
    else:
        bins=np.linspace(begin, end, steps)
        
    placeholder['bins_x'], _ = pd.cut(placeholder[param_x], bins=bins, include_lowest=True, retbins=True)
    placeholder['bins_y'], _ = pd.cut(placeholder[param_y], bins=bins, include_lowest=True, retbins=True)
        
    bin_center = (bins[:-1] + bins[1:]) /2
    bin_median = placeholder.groupby('bins_x', observed=False)[param_y].median()
    bin_count_x = placeholder.groupby('bins_x', observed=False)[param_x].count()
    bin_count_y = placeholder.groupby('bins_y', observed=False)[param_y].count()
    bin_std = placeholder.groupby('bins_x', observed=False)[param_y].std()
    bin_quantile_a = placeholder.groupby('bins_x', observed=False)[param_y].agg(lambda x: np.nanpercentile(x, q = 2.5))
    bin_quantile_b = placeholder.groupby('bins_x', observed=False)[param_y].agg(lambda x: np.nanpercentile(x, q = 16))
    bin_quantile_c = placeholder.groupby('bins_x', observed=False)[param_y].agg(lambda x: np.nanpercentile(x, q = 84))
    bin_quantile_d = placeholder.groupby('bins_x', observed=False)[param_y].agg(lambda x: np.nanpercentile(x, q = 97.5))
    return bin_center, bin_median, bin_count_x, bin_count_y, bin_std, bin_quantile_a, bin_quantile_b, bin_quantile_c, bin_quantile_d

def t_test(samples, objective: str, population_mean: float = 0):
    """
    Compares whether the difference between a prediction and reference is statistically different from a reference, usually 0
    """
    sample = samples[objective]
    
    # Perform Kolmogorov-Smirnov test
    n_samples = len(samples)
    stat, p_value = ttest_1samp(sample, population_mean)

    return pd.Series({'statistic': stat, 'p_value': p_value, 'n_samples': n_samples})


def normalize_angle(angle):
    """Normalize the angle to be between -180 and 180 degrees"""
    return (angle + 180) % 360 - 180
