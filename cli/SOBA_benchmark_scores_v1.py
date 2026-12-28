"""
Benchmark scores of the SOBA challenger datasets against ERA5+COARE3.6, with the summary figures of TN10.

usage: python SOBA_benchmark_scores_v1.py <WV or IW> [output folder]

- Selection: WV, sar_benchmark_flag of 0 and the classes WS, MCC, POS and AF. IW, sar_edge_flag of 0, up to the end of 2024.
- Scored metrics: instantaneous, L = 1 - R2 + W1 / std; spatial, RMSE / std of the map of mean fluxes, weighted by cell area;
  temporal, 1 - R2 of the weekly means. The combined score S is their mean. Lower is better, 0 is perfect.
"""
import sys
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmcrameri.cm as cmc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, LogNorm
from scipy.stats import wasserstein_distance

###################################################
#################### INPUTS #######################
###################################################

# CHANGE PATH (input): your folder with the public files, with the subfolders WV and IW
data_directory = Path('/project/fluxsar/Public/SOBA/Data')
# file names of the predictions in these subfolders, change them only to score your own predictions
challenger = {'WV': 'S1_challenger_FluxSAR_WV_20261222_v1.parquet', 'IW': 'S1_challenger_FluxSAR_IW_20261223_v1.parquet'}
production_date = {'WV': '20261228', 'IW': '20261223'}  # of the test datasets (WV) and the catalogues (IW), both version 0.2
target, prediction = 'era5_coare_hsb', 'hsb_predicted'

classes_to_include = ['WS', 'MCC', 'POS', 'AF']
last_year = 2024  # IW: the Mediterranean is not available after 2024
cell_size = {'WV': 2.5, 'IW': 0.25}  # degrees
min_images = 30  # per cell: scenes (WV) or SAFEs (IW)
min_samples_week = 100  # scenes (WV) or tiles (IW)

ink, orange = '#333333', '#d9730d'
unit = r'[W m$^{-2}$]'

####################################################
###################### DATA ########################
####################################################

def load_WV():
    """benchmark scenes, one row per scene"""
    columns = ['primary_key', 'sar_time', 'sar_lat', 'sar_lon', target]
    filters = [('sar_benchmark_flag', '==', 0), ('sar_vignette_class_label', 'in', classes_to_include)]
    files = sorted((data_directory / 'WV').glob(f"S1?_reference_test_dataset_WV_*_{production_date['WV']}_*"))
    df = pd.concat([pd.read_parquet(f, columns=columns, filters=filters).reset_index() for f in files])
    df = df.merge(pd.read_parquet(data_directory / 'WV' / challenger['WV']), on='primary_key', validate='one_to_one')
    df['image'] = np.arange(len(df))
    return df.dropna(subset=[target, prediction])


def load_IW():
    """all test tiles, including the edge tiles. The challenger file has the order of the catalogues, sorted per platform and year"""
    keys = ['primary_key', 'sar_lat', 'sar_lon']
    columns = keys + ['sar_time', 'sar_safe_grd', 'sar_tile_center_azimuth', 'sar_tile_center_range', 'sar_edge_flag', target]

    def read_year(path):
        table = pq.read_table(path, columns=columns, filters=[('legacy_usage', '==', 'Test')])
        return table.sort_by([(c, 'ascending') for c in ['sar_time', 'sar_lat', 'sar_lon']])

    paths = [path for platform in ['S1A', 'S1B']
             for path in sorted(next((data_directory / 'IW').glob(f"{platform}_coaligned_catalogue_IW_*_{production_date['IW']}_*")).glob('year=*'))
             if int(path.name[5:]) <= last_year]
    with ThreadPoolExecutor(4) as pool:
        reference = pa.concat_tables([t for t in pool.map(read_year, paths) if len(t)], promote_options='permissive')
    predictions = pq.read_table(data_directory / 'IW' / challenger['IW'])
    assert len(reference) == len(predictions)
    for c in keys:
        assert pc.all(pc.equal(reference[c], predictions[c].cast(reference.schema.field(c).type))).as_py(), f'{c} differs'

    safe = reference['sar_safe_grd'].combine_chunks().dictionary_encode()
    df = reference.drop(['primary_key', 'sar_safe_grd']).to_pandas()
    df['image'] = safe.indices.to_numpy()
    df['platform'] = pd.Categorical(np.array([s[:3] for s in safe.dictionary.to_pylist()])[df['image']])
    df[prediction] = predictions[prediction].to_numpy()
    return df.dropna(subset=[target, prediction])


def in_med(df):
    """Mediterranean: east of Gibraltar and south of 46N, without the Bay of Biscay"""
    return (df['sar_lon'] > -5.6) & (df['sar_lat'] < 46) & ~((df['sar_lon'] < 0) & (df['sar_lat'] > 41))

####################################################
##################### SCORES #######################
####################################################

def one_minus_r2(y, p, w=None):
    return np.average((y - p) ** 2, weights=w) / np.average((y - np.average(y, weights=w)) ** 2, weights=w)


def cell_means(df, size):
    """mean fluxes per cell with enough images, with the cell centre as index"""
    lat, lon = [((np.floor(df[c].astype(float) / size) + 0.5) * size).rename(c) for c in ['sar_lat', 'sar_lon']]
    groups = df.groupby([lat, lon])
    return groups[[target, prediction]].mean()[groups['image'].nunique() >= min_images]


def week_means(df):
    groups = df.groupby(pd.Grouper(key='sar_time', freq='W'))
    return groups[[target, prediction]].mean()[groups.size() >= min_samples_week]


def benchmark(df, mode):
    """scores, and the cell and week means on which they are based"""
    y, p = df[target].to_numpy(), df[prediction].to_numpy()
    cells, weeks = cell_means(df, cell_size[mode]), week_means(df)
    area = np.cos(np.deg2rad(cells.index.get_level_values('sar_lat')))
    w1 = wasserstein_distance(y, p)
    s = {'L': one_minus_r2(y, p) + w1 / y.std(),
         'RMSE_map / std_map': np.sqrt(one_minus_r2(cells[target], cells[prediction], area)),
         '1 - R2_week': one_minus_r2(weeks[target], weeks[prediction])}
    s['S'] = np.mean(list(s.values()))
    s |= {'bias': (p - y).mean(), 'RMSE': np.sqrt(((p - y) ** 2).mean()), 'R2': 1 - one_minus_r2(y, p), 'W1': w1,
          'n': len(y), 'cells': len(cells), 'weeks': len(weeks)}
    return s, cells, weeks

####################################################
##################### FIGURES ######################
####################################################

def plot_summary(df, scores, cells, weeks, mode, path):
    """(a) density of the scenes or tiles with the histograms, (b) map of the mean bias, (c) weekly means"""
    size, lim, step = cell_size[mode], (-100, 250), 5
    fig = plt.figure(figsize=(7.2, 5.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.75, 1], width_ratios=[1, 1.45], hspace=.33, wspace=.24, left=.11, right=.98, top=.95, bottom=.08)

    # (a)
    sub = grid[0, 0].subgridspec(2, 1, height_ratios=[.28, 1], hspace=.05)
    top = fig.add_subplot(sub[0])
    ax = fig.add_subplot(sub[1], sharex=top)
    bins = np.arange(-300, 601, step)
    density = np.histogram2d(df[prediction], df[target], bins=[bins, bins])[0]
    cmap = LinearSegmentedColormap.from_list('blues', ['#e3eefb', '#7fb0e8', '#2f78d0', '#0d3b7a', '#061d40'])
    im = ax.pcolormesh(bins, bins, np.where(density > 0, density, np.nan).T, cmap=cmap, norm=LogNorm(1, density.max()), rasterized=True)
    ax.plot(lim, lim, color=ink, lw=.8, ls='--', label='1:1')
    counts = density.sum(1)
    median = [np.interp(.5, np.cumsum(row) / n, bins[1:]) if n >= 100 else np.nan for row, n in zip(density, counts)]
    ax.plot((bins[1:] + bins[:-1]) / 2, median, color=orange, lw=1.4, label='Median')
    ax.set(xlim=lim, ylim=lim, xticks=range(-100, 201, 100), yticks=range(-100, 201, 100),
           xlabel=rf'FluxSAR $\hat{{H}}_s$ {unit}', ylabel=f'ERA5+COARE3.6 $H_s$ {unit}')
    ax.legend(loc='upper left', frameon=False, fontsize=7, handlelength=1.6)
    cb = fig.colorbar(im, cax=ax.inset_axes([.93, .05, .035, .4]))
    cb.ax.yaxis.set_ticks_position('left')
    cb.set_ticks(10. ** np.arange(0, int(np.log10(density.max())) + 1, 2 if density.max() > 3e5 else 1))
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=6, width=.4, length=2)
    cb.ax.set_title({'WV': 'Scenes', 'IW': 'Tiles'}[mode], fontsize=6.5, pad=3)
    cb.outline.set_visible(False)
    fine = np.arange(-300, 601, 2.5)
    for c, color, label in [(target, ink, 'ERA5+COARE3.6'), (prediction, orange, 'FluxSAR')]:
        top.stairs(np.histogram(df[c], fine)[0] / len(df) / 2.5 * 100, fine, color=color, lw=1, label=label)
    top.set_ylabel('% per\nW m$^{-2}$', fontsize=7)
    top.set(ylim=(0, 4.5), yticks=[0, 2, 4])
    top.tick_params(labelbottom=False)
    top.legend(frameon=False, fontsize=6.5, loc='upper right', borderaxespad=0, handlelength=1.4)
    top.spines[['top', 'right']].set_visible(False)
    top.set_title(rf"(a) Instantaneous: $\mathcal{{L}}$ = {scores['L']:.2f}", loc='left')
    fig.align_ylabels([top, ax])

    # (b)
    bias = (cells[prediction] - cells[target]).unstack().sort_index(axis=1)  # unstack does not sort the columns after the cell selection
    lat, lon = [np.arange(c.min(), c.max() + size / 2, size) for c in (bias.index, bias.columns)]
    bias = bias.reindex(index=lat, columns=lon, method='nearest', tolerance=size / 10)
    assert bias.notna().sum().sum() == len(cells)
    if mode == 'WV':
        projection, scale = ccrs.Robinson(central_longitude=210), '110m'
    else:
        projection, scale = ccrs.LambertConformal(central_longitude=5, central_latitude=50, standard_parallels=(38, 62)), '50m'
    ax = fig.add_subplot(grid[0, 1], projection=projection)
    if mode == 'WV':
        ax.set_global()
    else:
        ax.set_extent([-27, 37, 30, 70.5], ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature('physical', 'land', scale), facecolor='#d5d5d5', edgecolor='none', zorder=0)
    im = ax.pcolormesh(np.append(lon, lon[-1] + size) - size / 2, np.append(lat, lat[-1] + size) - size / 2, bias, cmap=cmc.vik,
                       norm=BoundaryNorm(np.arange(-11, 12, 2), 256, extend='both'), transform=ccrs.PlateCarree(), rasterized=True, zorder=1)
    ax.coastlines(scale, lw=.35, color='#555555', zorder=2)
    ax.spines['geo'].set_linewidth(.5)
    gl = ax.gridlines(draw_labels=['left', 'bottom'] if mode == 'IW' else False, x_inline=False, y_inline=False, lw=.3, color='#888888', alpha=.5)
    gl.xlabel_style = gl.ylabel_style = {'size': 6.5, 'color': ink, 'rotation': 0}
    gl.rotate_labels = False
    cb = fig.colorbar(im, ax=ax, orientation='horizontal', shrink=.75, pad=.09 if mode == 'IW' else .04, aspect=32, ticks=range(-8, 9, 4))
    cb.minorticks_off()
    cb.set_label(f'Mean bias, FluxSAR $-$ ERA5+COARE3.6 {unit}')
    cb.outline.set_visible(False)
    ax.set_title(rf"(b) Spatial: $\mathrm{{RMSE}}_\mathrm{{map}}/\sigma_\mathrm{{map}}$ = {scores['RMSE_map / std_map']:.2f}", loc='left')

    # (c)
    ax = fig.add_subplot(grid[1, :])
    weeks = weeks.asfreq('W')  # gaps in the lines for weeks without a mean
    ax.plot(weeks.index, weeks[target], color=ink, lw=1, label='ERA5+COARE3.6')
    ax.plot(weeks.index, weeks[prediction], color=orange, lw=1, label='FluxSAR')
    ax.axvspan(pd.Timestamp('2023-01-01'), pd.Timestamp('2023-12-31'), color='#eeeeee', lw=0, zorder=0)
    ax.text(pd.Timestamp('2023-07-02'), .5, 'training\nyear', transform=ax.get_xaxis_transform(), ha='center', va='center', fontsize=7, color='#777777')
    ax.set_xlim(weeks.index[0] - pd.Timedelta(days=10), weeks.index[-1] + pd.Timedelta(days=25))
    ax.set_ylabel(f'Weekly mean $H_s$ {unit}')
    ax.legend(frameon=False, ncol=2, loc='lower right', bbox_to_anchor=(1, 1), borderaxespad=.1, fontsize=7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', lw=.3, color='#cccccc')
    ax.set_title(rf"(c) Temporal: $1-R^2_\mathrm{{week}}$ = {scores['1 - R2_week']:.2f}", loc='left')
    fig.savefig(path, dpi=250)


def plot_swath_bias(df, path):
    """IW: mean bias per range and azimuth position of the tile, for all test tiles including the edges"""
    bias = (df[prediction] - df[target]).groupby([df['platform'], df['sar_tile_center_azimuth'] / 1000, df['sar_tile_center_range'] / 1000], observed=True).mean()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3), sharey=True, layout='constrained')
    for ax, platform in zip(axes, ['S1A', 'S1B']):
        table = bias[platform].unstack().loc[:150]  # positions beyond 150 km only occur in longer images
        im = ax.pcolormesh(table.columns, table.index, table, shading='nearest', cmap=cmc.vik, norm=BoundaryNorm(np.linspace(-3, 3, 16), 256),
                           edgecolors='white', linewidth=.4)
        ax.set_title(platform, loc='left', fontsize=11)
        ax.set(xlabel='Range position of tile [km]', aspect='equal', xticks=[10, 50, 100, 150, 200, 250], yticks=[10, 50, 100, 150])
    axes[0].set_ylabel('Azimuth position [km]')
    cb = fig.colorbar(im, ax=axes, shrink=.75, ticks=range(-3, 4))
    cb.minorticks_off()
    cb.set_label(f'Mean bias {unit}')
    cb.outline.set_visible(False)
    fig.savefig(path, dpi=250)

####################################################
#################### PROCESSING ####################
####################################################
if __name__ == "__main__":

    mode = sys.argv[1]
    output_directory = Path(sys.argv[2] if len(sys.argv) > 2 else 'figures')
    output_directory.mkdir(parents=True, exist_ok=True)
    colors = {'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink}

    df = {'WV': load_WV, 'IW': load_IW}[mode]().astype({target: 'float64', prediction: 'float64'})
    if mode == 'IW':
        with plt.rc_context({**colors, 'font.size': 10, 'axes.edgecolor': '#bbbbbb'}):
            plot_swath_bias(df, output_directory / 'SOBA_IW_swath_bias_v1.png')
        df = df[df['sar_edge_flag'] == 0]

    scores, cells, weeks = benchmark(df, mode)
    table = {'whole domain': scores}
    if mode == 'IW':
        table['Mediterranean'] = benchmark(df[in_med(df)], mode)[0]
    print(pd.DataFrame(table).map(lambda x: f'{x:.4f}' if isinstance(x, float) else str(x)).to_string())

    with plt.rc_context({**colors, 'font.size': 8, 'axes.edgecolor': '#999999', 'axes.linewidth': .6, 'axes.titlesize': 8.5,
                         'xtick.major.width': .6, 'ytick.major.width': .6}):
        plot_summary(df, scores, cells, weeks, mode, output_directory / f'SOBA_{mode}_summary_v1.png')
