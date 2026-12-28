import copy
import numpy as np
import pandas as pd
import cartopy as cart
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import ListedColormap, BoundaryNorm

from typing import Callable, Union, Optional
from scipy.stats import binned_statistic_2d
from sklearn.metrics import mean_squared_error, r2_score
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

from soba_fluxsar.utils.misc import envelope, t_test

def plot_timeseries(
    df: pd.DataFrame,
    time_column: str,
    estimate_column: str,
    target_column: str,
    y_label: str = "",
    freq: str = 'W',
    func_agg: Union[str, Callable] = 'mean',
    weight_column: Optional[str] = None,
    kwargs_fig: Optional[dict] = None,
    kwargs_plot1: Optional[dict] = None,
    kwargs_plot2: Optional[dict] = None,
    min_samples: bool = 1000,
) -> plt.Figure:
    """
    Plot a time series comparison between estimated and target values,
    aggregated at a specified frequency, with optional weighting.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing the time series data.
    time_column : str
        Column with timestamps.
    estimate_column : str
        Column with estimated values.
    target_column : str
        Column with target (true) values.
    y_label : str, optional
        Label for the y-axis.
    freq : str, optional
        Frequency for aggregation (e.g., 'D', 'W', 'M').
    func_agg : str or Callable, optional
        Aggregation function (default 'mean').
        If weights are provided, will attempt a weighted version.
    weight_column : str, optional
        Column with weights (e.g., inverse variance).
    kwargs_fig, kwargs_plot1, kwargs_plot2 : dict, optional
        Customization for figure and plots.
    """

    if kwargs_fig is None:
        kwargs_fig = dict(figsize=(12, 4))
    if kwargs_plot1 is None:
        kwargs_plot1 = dict(linewidth=2, label='Target')
    if kwargs_plot2 is None:
        kwargs_plot2 = dict(linewidth=2, label='Estimate', color='orange')

    # --- Weighted wrapper ------------------------------------------------
    def weighted_agg(x: pd.Series, weights: pd.Series, func: Union[str, Callable]):
        """Apply weighted aggregation (if supported)."""
        w = np.array(weights)
        v = np.array(x)

        if len(w) != len(v):
            raise ValueError("Weights and values must have the same length")

        if np.all(w == 0):  # avoid divide by zero
            return np.nan

        # If callable: try passing weights
        if callable(func):
            try:
                return func(v, weights=w)  # if user provided weighted-aware func
            except TypeError:
                pass  # fallback to custom implementations

        # If string: handle common cases
        if isinstance(func, str):
            if func == "mean":
                return np.average(v, weights=w)
            elif func == "sum":
                return np.sum(v * w)
            elif func == "median":
                # Weighted median
                sorter = np.argsort(v)
                v_sorted, w_sorted = v[sorter], w[sorter]
                cumsum = np.cumsum(w_sorted) / np.sum(w_sorted)
                return v_sorted[np.searchsorted(cumsum, 0.5)]
            else:
                # fallback to unweighted aggregation
                return getattr(np, func)(v)

        # If callable but no weight support: fallback
        return func(v)

    # --- Group and aggregate --------------------------------------------
    if weight_column:
        def agg_func(group):
            return pd.Series({
                target_column: weighted_agg(group[target_column], group[weight_column], func_agg),
                estimate_column: weighted_agg(group[estimate_column], group[weight_column], func_agg),
            })

        time_series = df.groupby(pd.Grouper(key=time_column, freq=freq)).apply(agg_func)

    else:
        time_series = (
            df.groupby(pd.Grouper(key=time_column, freq=freq))
              [[estimate_column, target_column]]
              .apply(func_agg)
        )
        time_series['n_samples'] = df.groupby(pd.Grouper(key=time_column, freq=freq)).size()

    time_series.loc[time_series['n_samples'] < min_samples] = np.nan
    mask = np.isfinite(time_series).all(axis = 1)

    # --- Metrics ---------------------------------------------------------
    RMSE = np.sqrt(mean_squared_error(time_series[target_column].loc[mask], time_series[estimate_column].loc[mask]))
    R2 = r2_score(time_series[target_column].loc[mask], time_series[estimate_column].loc[mask])
    BIAS = time_series[target_column].loc[mask].mean() - time_series[estimate_column].loc[mask].mean()

    # --- Plot ------------------------------------------------------------
    fig = plt.figure(**kwargs_fig)
    plt.plot(time_series.index, time_series[target_column], **kwargs_plot1)
    plt.plot(time_series.index, time_series[estimate_column], **kwargs_plot2)
    plt.ylabel(y_label)
    plt.legend()
    plt.title(f'RMSE: {RMSE:.2f}; R$^2$: {R2:.2f}; BIAS: {BIAS:.2f}')
    return fig, time_series


def plot_envelope_single(
    df_plot: pd.DataFrame,
    param_test: str,
    param_predict: str,
    hist_steps: int,
    title: str,
    x_axis_title: str,
    y_axis_title: str,
    alpha: float = 1,
    legend: bool = True,
    axis_scale: str = 'log',
    ax_min: float = 0.5,
    ax_max: float = 10000,
    figsize: tuple = (7, 6),
    fontsize_labels: int = 15,
    fontsize_legend: int = 12,
    ticks: list = [1000, 800, 600, 400, 200, 0]
):
    """
    Plot a single envelope plot with quantile shading and histogram overlays.

    Parameters
    ----------
    df_plot : pd.DataFrame
        DataFrame containing the data to plot.
    param_test : str
        Column name for the test/target variable.
    param_predict : str
        Column name for the predicted variable.
    hist_steps : int
        Number of histogram bins.
    title : str
        Plot title.
    x_axis_title : str
        X-axis label.
    y_axis_title : str
        Y-axis label.
    alpha : float, optional
        Alpha blending value for plot elements.
    legend : bool, optional
        Whether to show the legend.
    axis_scale : str, optional
        Axis scale ('log' or 'linear').
    ax_min : float, optional
        Minimum axis value.
    ax_max : float, optional
        Maximum axis value.
    figsize : tuple, optional
        Figure size.
    fontsize_labels : int, optional
        Font size for axis labels.
    fontsize_legend : int, optional
        Font size for legend.
    ticks : list, optional
        Y-axis ticks for the histogram.

    Returns
    -------
    tuple
        (bin_center, bin_median, bin_count_test, bin_count_pred, bin_std, ax2, ax2_2, fig)
    """
    fig, axes = plt.subplots(nrows=1, ncols=1, sharex=True, sharey=True, figsize=figsize)
    ax2 = axes
    ax2_2 = ax2.twinx()
    bin_center, bin_median, bin_count_pred, bin_count_test, bin_std, bin_quantile_a, bin_quantile_b, bin_quantile_c, bin_quantile_d = envelope(
        df_plot, param_predict, param_test, ax_min, ax_max, steps=hist_steps, log=axis_scale == 'log'
    )
    ax2.plot(bin_center, bin_median, 'k', label='Median')
    ax2.fill_between(bin_center, bin_quantile_b, bin_quantile_c, color='gray', alpha=0.8, label=r'$68\%%$')
    ax2.fill_between(bin_center, bin_quantile_a, bin_quantile_d, color='gray', alpha=0.6, label=r'$95\%%$')
    ax2.set_xscale(axis_scale)
    ax2.set_yscale(axis_scale)
    ax2.plot([ax_min, ax_max], [ax_min, ax_max], '--k')
    ax2.set_ylim(ax_min, ax_max)
    ax2.set_xlim(ax_min, ax_max)
    ax2.set_ylabel(y_axis_title, fontsize=fontsize_labels)
    ax2.set_xlabel(x_axis_title, fontsize=fontsize_labels)
    ax2.tick_params(which='major', width=3, length=6)
    ax2.tick_params(which='minor', width=1.5, length=3)
    ax2.tick_params(axis='both', which='major', labelsize=10)

    ax2_2.step(bin_center[1:], bin_count_pred.values[1:], where='mid', color='r', alpha=0.5, linewidth=3)
    ax2_2.step(bin_center[1:], bin_count_test.values[1:], where='mid', color='b', alpha=0.5, linewidth=3)
    ax2_2.tick_params(axis='y', colors='b')
    if axis_scale == 'log':
        ax2_2.set_xscale('log')
    ylim = int(bin_count_test.max() * 5)
    ax2_2.set_ylim(0, ylim)
    ax2_2.set_yticks(ticks=ticks)

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    if legend:
        legend_elements = [
            Line2D([0], [0], color='k', lw=4, label='Median'),
            Patch(facecolor='gray', alpha=0.8, edgecolor='none', label='68%'),
            Patch(facecolor='gray', alpha=0.6, edgecolor='none', label='95%'),
            Line2D([0], [0], color='r', alpha=0.5, linewidth=3, label='Est.'),
            Line2D([0], [0], color='b', alpha=0.5, linewidth=3, label='Val.')
        ]
        plt.legend(handles=legend_elements, framealpha=0.99, edgecolor='black', borderpad=0.2,
                   loc='upper left', ncol=2, fontsize=fontsize_legend)

    fig.tight_layout()
    fig.subplots_adjust(top=0.88)
    return bin_center, bin_median, bin_count_test, bin_count_pred, bin_std, ax2, ax2_2, fig


def world_maps_single(
    df_input: pd.DataFrame,
    variables: list,
    statistics: list,
    norms: list,
    cmaps: list,
    rows: int,
    columns: int,
    title: Optional[str] = None,
    cbar_title: Optional[str] = None,
    shrink: float = 0.85,
    resolution: int = 2,
    pad: float = 0.1,
    fontsize: int = 15,
    labelsize: int = 10,
    labelpad: int = 15,
    cbar_ticks: list = [-1, 0, 1],
    cbar_labels: list = ['-1', '0', '1'],
    extent: list = [-180, 180, -75, 75],
    xticks: list = [-180, -120, -60, 0, 60, 120, 180],
    yticks: list = [60, 30, 0, -30, -60],
    figsize: Optional[tuple] = None,
    proj: Optional[ccrs.Projection] = None,
    clip_to_extent: bool = False
):
    """
    Plot a grid of world maps for multiple variables/statistics.

    Parameters
    ----------
    df_input : pd.DataFrame
        DataFrame containing all variables and 'lon' and 'lat' columns.
    variables : list
        List of variable names as strings.
    statistics : list
        List of statistics as strings for each variable (e.g., ['mean', 'median']).
    norms : list
        List of colorbar norms per variable.
    cmaps : list
        List of colormap names to be used.
    rows : int
        Number of rows in the figure.
    columns : int
        Number of columns in the figure.
    title : str, optional
        Title for each subplot.
    cbar_title : str, optional
        Colorbar label.
    shrink : float, optional
        Shrinkage factor of the colorbars.
    resolution : int, optional
        Resolution of gridded 'lon' and 'lat'.
    pad : float, optional
        Padding for colorbar.
    fontsize : int, optional
        Font size for subplot titles.
    labelsize : int, optional
        Font size for axis labels.
    labelpad : int, optional
        Padding for colorbar label.
    cbar_ticks : list, optional
        Colorbar ticks.
    cbar_labels : list, optional
        Colorbar tick labels.
    extent : list, optional
        Map extent [lon_min, lon_max, lat_min, lat_max].
    xticks : list, optional
        X-axis ticks.
    yticks : list, optional
        Y-axis ticks.
    figsize : tuple, optional
        Figure size.
    proj : cartopy.crs.Projection, optional
        Cartopy projection.
    clip_to_extent : bool, optional
        Whether to clip axes to extent.

    Returns
    -------
    fig : plt.Figure
        The matplotlib Figure object.
    datas : list
        List of 2D binned data arrays for each variable.
    """
    if figsize is None:
        figsize = (columns * 10, rows * 5)
    proj = ccrs.PlateCarree() if proj is None else proj

    fig, axes = plt.subplots(
        nrows=rows, ncols=columns, sharex=True, sharey=True,
        figsize=figsize, subplot_kw={'projection': proj}
    )

    # Add coastlines and gridlines
    if len(np.shape(axes)) == 2:
        for x in np.arange(0, np.shape(axes)[0]):
            for y in np.arange(0, np.shape(axes)[1]):
                axes[x, y].add_feature(cart.feature.LAND, zorder=100, edgecolor='k')
                axes[x, y].gridlines(crs=proj, draw_labels=True, linewidth=2, color='gray', alpha=0.5, linestyle='--')
                axes[x, y].set_facecolor('silver')
    elif len(np.shape(axes)) == 1:
        for x in np.arange(0, np.shape(axes)[0]):
            axes[x].add_feature(cart.feature.LAND, zorder=100, edgecolor='k')
            axes[x].gridlines(crs=proj, draw_labels=True, linewidth=2, color='gray', alpha=0.5, linestyle='--')
            axes[x].set_facecolor('silver')
    else:
        axes.add_feature(cart.feature.LAND, zorder=100, edgecolor='k')
        gl = axes.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=2, color='gray', alpha=0.5, linestyle='--')
        axes.set_facecolor('silver')
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {'size': labelsize}
        gl.ylabel_style = {'size': labelsize}
        gl.ylocator = mticker.FixedLocator(yticks)
        gl.xlocator = mticker.FixedLocator(xticks)
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        axes.tick_params(axis='both', which='major', labelsize=labelsize)

    if clip_to_extent:
        axes.set_extent(extent)

    lat = np.arange(extent[2], extent[3], resolution)
    lon = np.arange(extent[0], extent[1], resolution)
    datas = []

    for idx, ax in enumerate(np.ravel(axes)):
        if idx <= len(np.ravel(variables)) - 1:
            data, _, _, _ = binned_statistic_2d(
                df_input.lon, df_input.lat, values=df_input[variables[idx]],
                statistic=statistics[idx], bins=[lon, lat], expand_binnumbers=True
            )
            data = data.T
            datas.append(data)
            if statistics[idx] == 'count':
                data = np.where(data == 0, np.nan, data)
            im = ax.imshow(
                data, origin="lower", cmap=cmaps[idx], norm=norms[idx],
                extent=extent, transform=ccrs.PlateCarree(), interpolation='none'
            )
            if title is None:
                title_text = str(statistics[idx]).replace('_', ' '), variables[idx].replace('_', ' ')
                ax.set_title(rf'$\mathbf{title_text}$', fontsize=fontsize)
            else:
                ax.set_title(title, fontsize=fontsize)
            cbar = fig.colorbar(im, ax=ax, shrink=shrink, pad=pad, ticks=cbar_ticks)
            if cbar_title is not None:
                cbar.set_label(cbar_title, rotation=270, labelpad=labelpad, fontsize=fontsize)
                cbar.ax.set_yticklabels(cbar_labels)
                cbar.ax.tick_params(labelsize=labelsize)

    fig.tight_layout()
    return fig, datas


def df_to_2dhist(
    df: pd.DataFrame,
    param_x: str,
    param_y: str,
    objective: str,
    n_bins: int,
    func_agg: Callable,
    bins_x: Optional[Union[int, list]] = None,
    bins_y: Optional[Union[int, list]] = None,
    t_test_alpha: Optional[float] = None,
    kwargs_plot: Optional[dict] = None
) -> tuple[pd.DataFrame, pd.DataFrame, plt.Figure, plt.Axes]:
    """
    Bin a DataFrame into a 2D histogram, aggregate an objective variable, and plot the result.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    param_x : str
        Column name for the x-axis variable.
    param_y : str
        Column name for the y-axis variable.
    objective : str
        Column name of the variable to aggregate in each bin.
    n_bins : int
        Number of bins for both axes (unless bins_x or bins_y are specified).
    func_agg : Callable
        Aggregation function (e.g., np.mean, np.median).
    bins_x : int or sequence, optional
        Bin specification for x-axis (default: n_bins).
    bins_y : int or sequence, optional
        Bin specification for y-axis (default: n_bins).
    t_test_alpha : float, optional
        If set, perform a t-test on each bin and mark bins not significantly different from zero.
    kwargs_plot : dict, optional
        Additional keyword arguments for the scatter plot.

    Returns
    -------
    df_temp : pd.DataFrame
        DataFrame with bin assignments.
    df_plot : pd.DataFrame
        DataFrame with aggregated results per bin.
    fig : plt.Figure
        The matplotlib Figure object.
    ax : plt.Axes
        The matplotlib Axes object.
    """
    if kwargs_plot is None:
        kwargs_plot = {}

    df_temp = df.copy()
    x_bin_col = f"{param_x}_bins"
    y_bin_col = f"{param_y}_bins"

    if bins_x is None:
        bins_x = n_bins
    if bins_y is None:
        bins_y = n_bins

    df_temp[x_bin_col], bins_x_edges = pd.cut(df_temp[param_x], bins=bins_x, include_lowest=True, retbins=True)
    df_temp[y_bin_col], bins_y_edges = pd.cut(df_temp[param_y], bins=bins_y, include_lowest=True, retbins=True)

    df_plot = (
        df_temp
        .groupby([x_bin_col, y_bin_col], observed=False)[objective]
        .agg(func_agg)
        .reset_index()
    )

    # Drop bins with missing aggregated values
    df_plot = df_plot.dropna(subset=[objective])

    # Add bin centers for plotting
    df_plot[param_x] = df_plot[x_bin_col].apply(lambda x: x.mid)
    df_plot[param_y] = df_plot[y_bin_col].apply(lambda x: x.mid)

    fig, ax = plt.subplots()
    df_plot.plot.scatter(
        x=param_x, y=param_y, c=objective, ax=ax, **kwargs_plot
    )

    # Optionally mark bins not significantly different from zero
    if t_test_alpha is not None:
        df_ttest = (
            df_temp
            .groupby([x_bin_col, y_bin_col], observed=False)
            .apply(lambda g: t_test(g, objective), include_groups=False)
            .reset_index()
        )
        idx_insignificant = df_ttest[
            (df_ttest.p_value > t_test_alpha) | (df_ttest.n_samples <= 1)
        ].index
        t_test_plot = dict(marker='x', c='w')
        df_plot.loc[idx_insignificant].plot.scatter(
            x=param_x, y=param_y, ax=ax, **{**kwargs_plot, **t_test_plot}
        )

    return df_temp, df_plot, fig, ax


def make_custom_outlier_colormap(
    low_dark,
    low_light,
    neutral_color,
    high_light,
    high_dark,
    vmin: float = -20,
    vmax: float = 20,
    low_thresh: float = -10,
    high_thresh: float = 10,
    step: float = 1,
    name: str = 'custom_outlier'
):
    """
    Creates a ListedColormap with aligned thresholds, bins, and colors.

    Parameters
    ----------
    low_dark : color
        Color for the lowest extreme.
    low_light : color
        Color for the low-to-neutral transition.
    neutral_color : color
        Color for the neutral region.
    high_light : color
        Color for the neutral-to-high transition.
    high_dark : color
        Color for the highest extreme.
    vmin : float, optional
        Minimum value for the colormap.
    vmax : float, optional
        Maximum value for the colormap.
    low_thresh : float, optional
        Lower threshold for the neutral region.
    high_thresh : float, optional
        Upper threshold for the neutral region.
    step : float, optional
        Step size for bins.
    name : str, optional
        Name for the colormap.

    Returns
    -------
    cmap : ListedColormap
        The custom colormap.
    norm : BoundaryNorm
        The normalization for the colormap.
    bounds : np.ndarray
        The bin edges.
    """
    bounds = np.arange(vmin, vmax + step, step)
    n_bins = len(bounds) - 1
    bin_centers = bounds[:-1] + step / 2

    low_mask = bin_centers < low_thresh
    mid_mask = (bin_centers >= low_thresh) & (bin_centers <= high_thresh)
    high_mask = bin_centers > high_thresh

    n_low = np.count_nonzero(low_mask)
    n_mid = np.count_nonzero(mid_mask)
    n_high = np.count_nonzero(high_mask)

    def interp_colors(c1, c2, n):
        if n == 0:
            return []
        if n == 1:
            return [plt.cm.colors.to_rgb(c1)]
        rgb1 = np.array(plt.cm.colors.to_rgb(c1))
        rgb2 = np.array(plt.cm.colors.to_rgb(c2))
        return [tuple(rgb1 * (1 - i / (n - 1)) + rgb2 * (i / (n - 1))) for i in range(n)]

    low_colors = interp_colors(low_dark, low_light, n_low)
    mid_colors = [plt.cm.colors.to_rgb(neutral_color)] * n_mid
    high_colors = interp_colors(high_light, high_dark, n_high)

    all_colors = low_colors + mid_colors + high_colors
    assert len(all_colors) == n_bins, f"{len(all_colors)} colors for {n_bins} bins"

    cmap = ListedColormap(all_colors, name=name)
    norm = BoundaryNorm(boundaries=bounds, ncolors=cmap.N, clip=True)
    return cmap, norm, bounds