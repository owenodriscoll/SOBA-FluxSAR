import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from scipy.spatial import cKDTree

from soba_fluxsar.utils.haversine import haversine


start_date = "2018-03-13"
end_date = "2026-05-31"
end_date_S1C_comissioning = "2025-05-21"

version = "1.0"  # 1.0: primary_key, ref_source, ref_id and ref_flag added

# CHANGE PATH (input and output): your folder with the public WV catalogues; the co-locations are written to the same folder
storage_directory = "/project/fluxsar/Public/SOBA/Data/WV/"

# CHANGE PATH (input): your folder with the buoy data (TAO/TRITON, PIRATA and RAMA)
path_buoy = Path(
    "/project/fluxsar/Data/Buoys/TAOTRITON_PIRATA_RAMA/"
)

path_sar = [
    f"{storage_directory}{i}"
    for i in [
        "S1A_coaligned_catalogue_WV_20180313_20260530_20261229_SV_ERA5_1.0.parquet",
        "S1B_coaligned_catalogue_WV_20180313_20211223_20261229_SV_ERA5_1.0.parquet",
        "S1C_coaligned_catalogue_WV_20250521_20260530_20261229_SV_ERA5_1.0.parquet",
    ]
]

# Temporary colocated SAR + buoy dataset
path_temp_buoy = Path(
    f"{storage_directory}_temp_buoy_{version}.parquet"
)


_columns_to_rename = {
    "buoy_time": "time",
    "buoy_id": "buoy",
    "buoy_depth": "depth",
    "buoy_lat": "lat",
    "buoy_lon": "lon",
    "buoy_shf": "QS_138",
    "buoy_quality_shf": "QQS_5138",
    "buoy_source_shf": "SQS_6138",
    "buoy_lhf": "QL_137",
    "buoy_quality_lhf": "QQL_5137",
    "buoy_source_lhf": "SQL_6137",
}

columns_to_rename = {v: k for k, v in _columns_to_rename.items()}


# -------------------------------
# COLOCATION PARAMETERS
# -------------------------------
tol_space = 3.5
tol_time = pd.Timedelta(minutes=29, seconds=59)
batch_size = 10_000
# -------------------------------


if __name__ == "__main__":

    # ============================================================
    # LOAD BUOY
    # ============================================================

    print("Loading buoy dataset...")

    df_buoy = pd.read_parquet(path_buoy)

    df_buoy["time"] = pd.to_datetime(df_buoy["time"])

    df_buoy = df_buoy[
        (df_buoy["time"] >= pd.to_datetime(start_date))
        & (abs(df_buoy["lat"]) < 30)
    ]

    print(f"Number of buoy observations: {len(df_buoy)}")


    # ============================================================
    # CHECK IF TEMPORARY COLOCATION DATASET ALREADY EXISTS
    # ============================================================

    if path_temp_buoy.exists():

        print(
            f"\nTemporary buoy colocation dataset already exists:\n"
            f"  {path_temp_buoy}"
        )

        print("Skipping SAR loading and batch colocation.")

        df_colocated = pd.read_parquet(path_temp_buoy)

        print(
            f"Reloaded {len(df_colocated)} existing SAR-buoy "
            f"co-locations."
        )

    else:

        print(
            "\nTemporary buoy colocation dataset does not exist."
        )
        print("Starting SAR loading and batch colocation...")

        # ========================================================
        # LOAD SAR
        # ========================================================

        print("Loading SAR dataset...")

        df_WV = pd.read_parquet(path_sar)

        df_WV["sar_time"] = pd.to_datetime(df_WV["sar_time"])

        df_buoy.reset_index(drop=True, inplace=True)
        df_WV.reset_index(drop=True, inplace=True)

        # ========================================================
        # BUILD KD-TREE
        # ========================================================

        print("Building KDTree...")

        tree = cKDTree(
            df_buoy[["lat", "lon"]].values
        )

        # ========================================================
        # BATCH PROCESS SAR DATASET
        # ========================================================

        matches = []

        for start in tqdm(
            range(0, len(df_WV), batch_size),
            desc="Batching SAR data"
        ):

            end = start + batch_size

            batch = df_WV.iloc[start:end]

            # Find all buoy points within spatial tolerance
            neighbors_list = tree.query_ball_point(
                batch[["sar_lat", "sar_lon"]].values,
                r=tol_space
            )

            # Iterate over SAR rows in this batch
            for j, buoy_indices in enumerate(neighbors_list):

                if not buoy_indices:
                    continue

                sar_row = batch.iloc[j:j + 1]

                sar_time = sar_row["sar_time"].values[0]
                sar_lat = sar_row["sar_lat"].values[0]
                sar_lon = sar_row["sar_lon"].values[0]

                # Subset buoy candidates
                buoy_subset = df_buoy.iloc[buoy_indices]

                # Temporal filtering
                time_diff = (
                    buoy_subset["time"] - sar_time
                ).abs()

                colocated_buoy = buoy_subset.loc[
                    time_diff <= tol_time
                ].copy()

                if colocated_buoy.empty:
                    continue

                # ------------------------------------------------
                # COMPUTE DISTANCES
                # ------------------------------------------------

                colocated_buoy["sar_buoy_dist_deg"] = np.sqrt(
                    (colocated_buoy["lat"] - sar_lat) ** 2
                    + (colocated_buoy["lon"] - sar_lon) ** 2
                )

                colocated_buoy["sar_buoy_dist_km"] = haversine(
                    sar_lat,
                    sar_lon,
                    colocated_buoy["lat"],
                    colocated_buoy["lon"],
                )

                colocated_buoy["sar_buoy_time_diff"] = (
                    colocated_buoy["time"] - sar_time
                )

                # Add SAR info to each matching buoy row
                sar_row_repeated = pd.concat(
                    [sar_row] * len(colocated_buoy),
                    ignore_index=True,
                )

                colocated_buoy = colocated_buoy.reset_index(
                    drop=True
                )

                # Combine SAR + buoy columns
                combined = pd.concat(
                    [
                        sar_row_repeated,
                        colocated_buoy,
                    ],
                    axis=1,
                )

                matches.append(combined)

        # ========================================================
        # COMBINE ALL MATCHES
        # ========================================================

        if matches:
            df_colocated = pd.concat(
                matches,
                ignore_index=True
            )
        else:
            df_colocated = pd.DataFrame()

        # ========================================================
        # SAVE TEMPORARY DATASET
        # ========================================================

        df_colocated.to_parquet(path_temp_buoy)

        print(
            f"\nSaved temporary colocation dataset to:\n"
            f"  {path_temp_buoy}"
        )

        print(
            f"Found {len(df_colocated)} SAR buoy co-locations."
        )


    # ============================================================
    # CONTINUE WITH MERGED DATASET
    # ============================================================

    print("\nPreparing merged dataset...")

    # Derive time difference in minutes
    if not df_colocated.empty:

        # Make sure this column exists when loading an old temp file
        if "sar_buoy_time_diff_min" not in df_colocated.columns:

            df_colocated["sar_buoy_time_diff_min"] = (
                df_colocated["sar_buoy_time_diff"]
                .dt.total_seconds()
                / 60.0
            )

    # Drop columns only if they exist
    columns_to_drop = [
        col
        for col in ["depth", "sar_buoy_time_diff"]
        if col in df_colocated.columns
    ]

    df_merged = (
        df_colocated
        .drop(columns=columns_to_drop)
        .rename(columns=columns_to_rename)
    )

    df_merged.drop_duplicates(inplace = True)

    # The buoy is the reference of these files. The key has the position of the
    # buoy, because a scene has one row for each buoy
    df_merged["primary_key"] = (
        df_merged["sar_safe_slc"]
        + "_"
        + df_merged["buoy_lon"].map("{:.1f}".format)
        + "_"
        + df_merged["buoy_lat"].map("{:.1f}".format)
    )
    df_merged["ref_source"] = "OceanSITES hourly buoy fluxes, COARE3.0"
    df_merged["ref_id"] = df_merged["buoy_id"]
    df_merged["ref_flag"] = df_merged["buoy_quality_shf"].astype("int8")
    df_merged.set_index("primary_key", inplace=True)
    assert df_merged.index.is_unique, "primary keys are not unique"


    print(
        f"Final merged dataset contains "
        f"{len(df_merged)} rows."
    )


    # ============================================================
    # WRITE SATELLITE-SPECIFIC DATASETS
    # ============================================================

    for sat in [
        "SENTINEL-1A",
        "SENTINEL-1B",
        "SENTINEL-1C",
        "SENTINEL-1D",
    ]:

        try:

            subset = df_merged[
                df_merged["sar_platform"] == sat
            ].copy()

            if subset.empty:
                print(
                    f"No data found for {sat}. Skipping."
                )
                continue

            subset_start = (
                subset["sar_time"]
                .min()
                .strftime("%Y%m%d")
            )

            subset_end = (
                subset["sar_time"]
                .max()
                .strftime("%Y%m%d")
            )

            production_date = datetime.now().strftime(
                "%Y%m%d"
            )

            subset_file = (
                f"S1{sat[-1]}_coaligned_catalogue_WV_"
                f"{subset_start}_{subset_end}_"
                f"{production_date}_"
                f"SV_ERA5_buoy_{version}.parquet"
            )

            path_subset = (
                f"{storage_directory}{subset_file}"
            )

            # ----------------------------------------------------
            # Sort the DataFrame
            # ----------------------------------------------------

            # Replace this with your desired sort columns
            # if sort_cols is defined elsewhere.
            #
            # subset = subset.sort_values(sort_cols)

            # ----------------------------------------------------
            # Convert to Arrow
            # ----------------------------------------------------

            table = pa.Table.from_pandas(
                subset,
                preserve_index=True,
            )

            # ----------------------------------------------------
            # Add metadata
            # ----------------------------------------------------

            metadata = dict(
                table.schema.metadata or {}
            )

            metadata.update(
                {
                    b"title": (
                        b"SENTINEL-1 co-aligned WV "
                        b"catalogue with buoys"
                    ),
                    b"satellite": sat.encode("utf-8"),
                    b"source ERA5": (
                        b"Hourly ERA5 on a 0.25 degree grid"
                    ),
                    b"source ERA5_coare": (
                        b"ERA5 with COARE3.6"
                    ),
                    b"source buoy": (
                        b"OceanSITES buoys (TAO/TRITON, PIRATA and RAMA), "
                        b"hourly fluxes from COARE3.0"
                    ),
                    b"source ancillary datasets": (
                        b"sar_vignette_class_label: "
                        b"TenGeoP SAR Sentinel-1 "
                        b"surface roughness classification"
                    ),
                    b"primary_key": (
                        b"sar_safe_slc, buoy_lon and buoy_lat (0.1 degree)"
                    ),
                    b"ref_id": b"buoy_id",
                    b"ref_flag": (
                        b"buoy_quality_shf: 1 = highest quality, "
                        b"2 = default quality"
                    ),
                    b"creation_date": (
                        production_date.encode("utf-8")
                    ),
                }
            )

            table = table.replace_schema_metadata(
                metadata
            )

            # ----------------------------------------------------
            # Write parquet
            # ----------------------------------------------------

            pq.write_table(
                table,
                path_subset,
                compression="snappy",
                use_dictionary=True,
                write_statistics=True,
            )

            print(
                f"Saved {sat} dataset to:\n"
                f"  {path_subset}"
            )

        except Exception as e:

            print(
                f"Error processing {sat}: {e}"
            )
