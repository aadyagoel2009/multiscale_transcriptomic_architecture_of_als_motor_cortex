from pathlib import Path
import pandas as pd

REQUIRED_COLS = ["patient_id", "data_file_id", "gene", "count", "tissue"]


def load_tissue_data(data_dir, file_names):
    """
    Adds sample_id col into long dataframe
    """
    data_dir = Path(data_dir)
    datafiles = []

    for file in file_names:
        file_pathway = data_dir / file
        if not file_pathway.exists():
            raise FileNotFoundError(f"Missing file: {file_pathway}")

        datafile = pd.read_csv(file_pathway)

        missing = [c for c in REQUIRED_COLS if c not in datafile.columns]
        if missing:
            raise ValueError(f"{file} missing columns: {missing}")

        # keep exactly the columns needed (order preserved)
        datafile = datafile[REQUIRED_COLS].copy()

        # make sample_id
        datafile["sample_id"] = (
            datafile["patient_id"].astype(str)
            + "|"
            + datafile["data_file_id"].astype(str)
        )

        datafiles.append(datafile)

    long_df = pd.concat(datafiles, ignore_index=True)

    # convert all NaN/NA to 0
    long_df["count"] = (
        pd.to_numeric(long_df["count"], errors="coerce").fillna(0.0).astype(float)
    )

    return long_df


def assert_one_tissue_per_sample(long_df: pd.DataFrame) -> None:
    """
    Ensure each sample maps to only one tissue (prevent problems in Multiindex matrix)
    """
    tissue_n = long_df.groupby("sample_id")["tissue"].nunique()
    bad = tissue_n[tissue_n > 1]
    if len(bad) > 0:
        raise ValueError(f"{len(bad)} sample_id values map to >1 tissue")


def make_counts_matrix(long_df):
    """
    Build wide counts matrix (sample_id x gene)
    """
    # sum any duplicates of (sample_id, gene)
    agg = long_df.groupby(["sample_id", "gene"], as_index=False)["count"].sum()

    counts_matrix = agg.pivot(index="sample_id", columns="gene", values="count").fillna(
        0.0
    )
    if counts_matrix.index.duplicated().any():
        raise ValueError("Duplicate sample_id rows in counts_matrix")
    return counts_matrix


def make_multiindex_counts(counts_matrix, long_df):
    """
    Convert wide counts matrix to MultiIndex rows (tissue, sample_id)
    Keep only gene columns
    """
    # sample_id -> tissue map
    tissue_map = (
        long_df[["sample_id", "tissue"]].drop_duplicates().set_index("sample_id")
    )

    # join tissue onto wide matrix as a temporary column
    multiindex_matrix = counts_matrix.join(tissue_map, how="inner")

    # make MultiIndex (tissue, sample_id)
    multiindex_matrix = (
        multiindex_matrix.set_index("tissue", append=True)  # (sample_id, tissue)
        .reorder_levels(["tissue", "sample_id"])  # (tissue, sample_id)
        .sort_index()
    )

    return multiindex_matrix


def build_data_multiindex_matrix(data_dir, file_names):
    long_df = load_tissue_data(data_dir, file_names)
    assert_one_tissue_per_sample(long_df)

    counts_matrix = make_counts_matrix(long_df)
    multiindex_matrix = make_multiindex_counts(counts_matrix, long_df)

    return long_df, counts_matrix, multiindex_matrix
