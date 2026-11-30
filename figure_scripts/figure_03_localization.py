#!/usr/bin/env python3
"""Map bulk C1–C7 programs to Pineda BA4 nuclei.

Run the audit before scoring programs. Donor identity, region, and diagnosis are
checked against the supplied annotations and the fixed BA4 sample roster."""
from __future__ import annotations

import os
import argparse
import importlib
import json
import logging
import re
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread, mminfo
from scipy.stats import ttest_ind

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "single_nucleus"
BULK_DIR = (
    Path(
        os.environ.get(
            "ALS_BULK_DATA",
            Path(__file__).resolve().parents[1] / "data" / "Postmortem_Tissue_Core",
        )
    )
    .expanduser()
    .resolve()
)
NUCLEUS_DIR = (
    Path(
        os.environ.get(
            "ALS_NUCLEUS_DATA",
            Path(__file__).resolve().parents[1] / "single_nucleus" / "data",
        )
    )
    .expanduser()
    .resolve()
)
RESULTS = ROOT / "results_motor_cortex"
OUT = RESULTS / "single_nucleus_program_mapping"
TISSUE_FILES = [
    "BA4_Motor_Cortex_counts.csv",
    "Cortex_Motor_BA4_counts.csv",
    "Cortex_Motor_Unspecified_counts.csv",
    "Lateral_Motor_Cortex_counts.csv",
    "Medial_Motor_Cortex_counts.csv",
    "Motor_Cortex_counts.csv",
    "Motor_Cortex_Lateral_counts.csv",
    "Motor_Cortex_Medial_counts.csv",
    "Primary_Motor_Cortex_L_counts.csv",
    "Primary_Motor_Cortex_M_counts.csv",
]
SUBTYPES = list(range(1, 8))
S01 = "S01_sample_information.xlsx"
S03 = "S03_annotation_mapping.csv"
LOG = logging.getLogger("map_subtypes")

# Explicit BA4 sample roster from the supplied download_ba4.py. The first 17
# are sporadic ALS, the next 16 C9ALS, and the final 16 PN. This grouping
# agrees with the Pineda cohort totals and GEO/BioSample spot checks (e.g.
# ALS_110 and ALS_124 = sALS; ALS_113 and ALS_114 = c9ALS). This is a
# fixed, auditable lookup, never a prefix-based disease inference.
STUDY_SAMPLE_GROUP = {
    "191112_ALS_110_snRNA-B9": "ALS",
    "191112_ALS_111_snRNA-B10": "ALS",
    "191112_ALS_112_snRNA-D1": "ALS",
    "191112_ALS_116_snRNA-C2": "ALS",
    "191112_ALS_117_snRNA-C3": "ALS",
    "191112_ALS_118_snRNA-C4": "ALS",
    "191112_ALS_120_snRNA-A1": "ALS",
    "191112_ALS_122_snRNA-D2": "ALS",
    "191112_ALS_124_snRNA-A3": "ALS",
    "191112_ALS_126_snRNA-A6": "ALS",
    "191112_ALS_127_snRNA-A4": "ALS",
    "201019_ALS_101_snRNA-B1": "ALS",
    "201019_ALS_102_snRNA-B2": "ALS",
    "201019_ALS_103_snRNA-B3": "ALS",
    "201019_ALS_104_snRNA-B4": "ALS",
    "201019_ALS_106_snRNA-B5": "ALS",
    "201019_ALS_108_snRNA-B6": "ALS",
    "191112_ALS_114_snRNA-B12": "C9ALS",
    "191112_ALS_115_snRNA-C1": "C9ALS",
    "191112_ALS_128_snRNA-A7": "C9ALS",
    "191112_ALS_129_snRNA-A2": "C9ALS",
    "191112_ALS_130_snRNA-A5": "C9ALS",
    "201019_ALS_113_snRNA-B7": "C9ALS",
    "210910_MCX_ALS_131_snRNA-C2": "C9ALS",
    "210910_MCX_ALS_132_snRNA-C3": "C9ALS",
    "210910_MCX_ALS_133_snRNA-C4": "C9ALS",
    "210910_MCX_ALS_134_snRNA-C5": "C9ALS",
    "210910_MCX_ALS_135_snRNA-C6": "C9ALS",
    "210910_MCX_ALS_136_snRNA-C7": "C9ALS",
    "210910_MCX_ALS_137_snRNA-C8": "C9ALS",
    "210910_MCX_ALS_138_snRNA-C9": "C9ALS",
    "210910_MCX_ALS_139_snRNA-D6": "C9ALS",
    "210910_MCX_ALS_140_snRNA-D7": "C9ALS",
    "191114_PN_301_snRNA-E7": "PN",
    "191114_PN_303_snRNA-E8": "PN",
    "191114_PN_304_snRNA-E9": "PN",
    "191114_PN_306_snRNA-E10": "PN",
    "191114_PN_307_snRNA-E11": "PN",
    "191114_PN_309_snRNA-F1": "PN",
    "191114_PN_317_snRNA-F2": "PN",
    "191114_PN_318_snRNA-F3": "PN",
    "191114_PN_319_snRNA-F4": "PN",
    "191114_PN_322_snRNA-F5": "PN",
    "191114_PN_323_snRNA-F6": "PN",
    "191114_PN_324_snRNA-F7": "PN",
    "191114_PN_325_snRNA-F8": "PN",
    "191114_PN_328_snRNA-F9": "PN",
    "200721_PN_302_snRNA-B4": "PN",
    "201019_PN_311_snRNA-B8": "PN",
}


def die(msg):
    raise RuntimeError(msg)


def mkdirs():
    for p in (
        "qc",
        "signatures",
        "program_scores",
        "cell_type_analysis",
        "disease_comparisons",
        "figures",
        "tables",
    ):
        (OUT / p).mkdir(parents=True, exist_ok=True)


def save_json(obj, name):
    (OUT / "qc" / name).write_text(json.dumps(obj, indent=2, default=str))


def read_tsv(path):
    return pd.read_csv(path, sep="\t", low_memory=False)


def col(df, choices, purpose, required=True):
    norm = lambda s: re.sub("[^a-z0-9]", "", str(s).lower())
    keys = {norm(c): c for c in df.columns}
    for candidate in choices:
        if norm(candidate) in keys:
            return keys[norm(candidate)]
    if required:
        die(
            f"Missing {purpose}. Expected one of {choices}; actual columns: {list(df.columns)}"
        )
    return None


def clean(series):
    return (
        series.astype("string")
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    )


def unique_match(values, target):
    result = values[clean(values).eq(str(target)).fillna(False)]
    if len(result) != 1:
        die(f"Expected exactly one mapping for {target!r}; got {len(result)}")
    return result.index[0]


def metadata_paths(data_dir, supplied, name):
    if supplied:
        path = Path(supplied).expanduser()
        if not path.is_file():
            die(f"Missing specified {name}: {path}")
        return path
    candidates = []
    for root in (data_dir, data_dir.parent, SCRIPT_DIR, SCRIPT_DIR / "outputs"):
        if root.exists():
            candidates += list(root.glob(name))
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        die(
            f'Expected exactly one {name}; found: {candidates}. Pass --{ "s01" if name == S01 else "s03"} PATH.'
        )
    return candidates[0]


def donor_key(value):
    """Canonicalize *simple* numeric or study-prefixed donor IDs for safe joins."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    match = re.fullmatch(
        r"(?:(?:sals|c9als|als|pn|donor|subject|patient)[\s_-]*)?0*([0-9]{3})(?:\.0+)?",
        text,
        flags=re.IGNORECASE,
    )
    return str(int(match.group(1))) if match else text.upper()


def group_key(value):
    """Only parse explicit disease labels. Generic ALS is not sporadic ALS."""
    if pd.isna(value):
        return None
    key = re.sub(r"[^a-z0-9]", "", str(value).lower())
    if not key or key in ("nan", "none", "na", "unknown", "missing"):
        return None
    if key in ("sals", "sporadicals", "sporadicamyotrophiclateralsclerosis"):
        return "ALS"
    if key in (
        "c9als",
        "c9orf72als",
        "c9orf72",
        "c9",
        "familialc9als",
        "c9orf72positiveals",
        "c9orf72associatedals",
    ):
        return "C9ALS"
    if key in (
        "pn",
        "control",
        "controls",
        "normal",
        "pathologicallynormal",
        "nonneurological",
        "nonneurologicalcontrol",
        "healthycontrol",
    ):
        return "PN"
    if key in ("als", "amyotrophiclateralsclerosis"):
        return "ALSBROAD"
    return None


def s01_maps(path, selected_sample_ids=None):
    """Resolve metadata without assuming S01 Group is populated or donor keys agree.

    Preserve exact sample-to-donor and brain-region links from S01. Disease-group
    metadata are checked against the fixed study roster, not guessed from 'ALS'
    folder prefixes. Unknown samples still require an explicit S01 group.
    """
    sheets = pd.read_excel(path, sheet_name=None)
    mapping = next(
        (v for k, v in sheets.items() if "sample" in k.lower() and "map" in k.lower()),
        None,
    )
    donors = next((v for k, v in sheets.items() if "donor" in k.lower()), None)
    if mapping is None or donors is None:
        die(
            f"S01 needs sample_mapping and donor_information sheets; found {list(sheets)}"
        )

    sm = col(mapping, ["Sample_ID", "SampleID", "Sample"], "S01 sample identifier")
    dm = col(mapping, ["Donor", "Donor_ID", "DonorID"], "S01 sample donor")
    rm = col(mapping, ["Region", "BrainRegion", "Tissue"], "S01 brain region")
    sd = col(donors, ["Donor", "Donor_ID", "DonorID"], "S01 donor identifier")
    gd = col(donors, ["Group", "Diagnosis", "DiseaseGroup"], "S01 donor group", False)
    mg = col(mapping, ["Group", "Diagnosis", "DiseaseGroup"], "S01 sample group", False)

    mp = mapping[[sm, dm, rm]].copy()
    mp.columns = ["sample_id", "donor", "region"]
    mp["sample_id"] = clean(mp["sample_id"])
    mp["donor"] = clean(mp["donor"])
    mp["region"] = clean(mp["region"])
    if mg:
        mp["sample_group"] = mapping[mg].map(group_key)
    else:
        mp["sample_group"] = None
    mp = mp.dropna(subset=["sample_id"])
    if selected_sample_ids is not None:
        requested = {str(x).strip() for x in selected_sample_ids}
        missing = sorted(requested - set(mp["sample_id"].dropna().astype(str)))
        if missing:
            die("Downloaded samples absent from S01 sample_mapping: " + repr(missing))
        mp = mp[mp["sample_id"].isin(requested)].copy()
    missing_links = mp[mp[["donor", "region"]].isna().any(axis=1)]
    if len(missing_links):
        die(
            "Selected sample donor/region links incomplete: "
            + repr(missing_links[["sample_id", "donor", "region"]].to_dict("records"))
        )
    mp["donor_key"] = mp["donor"].map(donor_key)
    conflicts = mp.groupby("sample_id")[["donor_key", "region"]].nunique()
    if (conflicts > 1).any().any():
        die(
            "Conflicting donor or region mapping in S01 selected sample rows: "
            + repr(mp[mp.duplicated("sample_id", keep=False)].to_dict("records")[:20])
        )
    mp = mp.drop_duplicates("sample_id").reset_index(drop=True)
    for row in mp.itertuples(index=False):
        if row.sample_id in STUDY_SAMPLE_GROUP:
            match = re.search(r"_(?:ALS|PN)_([0-9]{3})_snRNA-", row.sample_id)
            if match and row.donor_key != str(int(match.group(1))):
                die(
                    f"S01 maps {row.sample_id} to donor {row.donor_key}, "
                    f"but published sample ID contains donor {match.group(1)}."
                )

    dr = pd.DataFrame({"donor_key": donors[sd].map(donor_key)})
    dr["donor_raw"] = clean(donors[sd])
    dr["donor_group_raw"] = clean(donors[gd]) if gd else pd.NA
    dr["donor_group"] = dr["donor_group_raw"].map(group_key)
    # Avoid fabricating classifications from other clinical columns; those are
    # unrelated variables unless the authors explicitly label them as disease.
    dr = dr.dropna(subset=["donor_key"]).copy()
    dr = dr[dr["donor_key"].isin(set(mp["donor_key"]))].copy()
    dr = dr.drop_duplicates(["donor_key", "donor_group"])
    group_by_donor = {}
    for key, rows in dr.groupby("donor_key"):
        groups = set(rows["donor_group"].dropna())
        specific = groups - {"ALSBROAD"}
        if len(specific) > 1 or ("ALSBROAD" in groups and "PN" in specific):
            die(f"Conflicting S01 donor groups for donor {key}: {sorted(groups)}")
        group_by_donor[key] = (
            next(iter(specific)) if specific else ("ALSBROAD" if groups else None)
        )

    resolved = []
    for row in mp.itertuples(index=False):
        roster = STUDY_SAMPLE_GROUP.get(row.sample_id)
        donor_group = group_by_donor.get(row.donor_key)
        sample_group = row.sample_group
        evidence = [
            ("S01 donor_information", donor_group),
            ("S01 sample_mapping", sample_group),
        ]
        definite = [
            (source, g) for source, g in evidence if g not in (None, "ALSBROAD")
        ]
        definite_values = set(g for _, g in definite)
        if len(definite_values) > 1:
            die(f"Conflicting explicit disease groups for {row.sample_id}: {definite}")
        explicit = next(iter(definite_values)) if definite_values else None
        if explicit and roster and explicit != roster:
            die(
                f"S01 versus curated study-roster group mismatch for {row.sample_id}: "
                f"S01={explicit}, roster={roster}. Do not proceed before resolving."
            )
        if (donor_group == "ALSBROAD" or sample_group == "ALSBROAD") and (
            explicit == "PN" or roster == "PN"
        ):
            die(f"Generic ALS label conflicts with PN assignment for {row.sample_id}")
        final = explicit or roster
        if not final:
            die(
                f"No verified group for non-roster sample {row.sample_id}; "
                "provide an explicit disease label in S01."
            )
        source = definite[0][0] if explicit else "curated_selected_sample_roster"
        resolved.append((final, source, donor_group, sample_group))

    mp[
        ["group", "group_source", "donor_group", "sample_group_resolved"]
    ] = pd.DataFrame(resolved, index=mp.index)
    mp["raw_group"] = mp["donor_group"].fillna(mp["sample_group_resolved"])
    mp["is_ba4"] = mp["region"].map(
        lambda value: re.sub("[^a-z0-9]", "", str(value).lower())
        in ("ba4", "mcx", "motorcortex", "primarymotorcortex", "brodmannarea4")
    )
    if mp["donor_key"].isna().any():
        die("Missing usable donor IDs in selected S01 sample_mapping records")
    donor_conflicts = mp.groupby("donor_key")["group"].nunique()
    if donor_conflicts.max() > 1:
        die(
            "One donor assigned multiple disease groups: "
            + repr(donor_conflicts[donor_conflicts > 1].index.tolist())
        )
    mp["donor"] = mp["donor_key"]
    mp.to_csv(OUT / "qc" / "sample_group_provenance.csv", index=False)
    sources = mp["group_source"].value_counts().to_dict()
    if "curated_selected_sample_roster" in sources:
        LOG.warning(
            "S01 Group did not resolve %d selected samples; used exact "
            "study sample roster for these. See qc/sample_group_provenance.csv.",
            sources["curated_selected_sample_roster"],
        )
    LOG.info(
        "Resolved %d BA4 samples; donors=%d; disease groups=%s; sources=%s",
        len(mp),
        mp.donor.nunique(),
        mp.group.value_counts().to_dict(),
        sources,
    )
    return mp


def annotation_mapping(path):
    ann = pd.read_csv(path, low_memory=False)
    return ann


def find_annotation_columns(meta, ann):
    # Metadata sometimes already carries its own cell-class/type labels.
    class_col = col(
        meta, ["CellClass", "cell_class", "class", "cellclass"], "cell class", False
    )
    type_col = col(
        meta, ["CellType", "cell_type", "celltype", "type"], "cell type", False
    )
    if class_col and type_col:
        return meta, class_col, type_col, "direct_col_metadata"
    # Otherwise S03 provides the mapping from a nucleus annotation label to class/type.
    a_class = col(ann, ["CellClass", "cell_class"], "S03 cell class")
    a_type = col(ann, ["CellType", "cell_type"], "S03 cell type")
    for candidate in ("full_label", "SubType", "DGE_Group", "cluster", "annotation"):
        source_col = col(meta, [candidate], "cell annotation key", False)
        target_col = col(ann, [candidate], "S03 annotation key", False)
        if source_col and target_col:
            map_table = ann[[target_col, a_class, a_type]].copy().drop_duplicates()
            if (
                map_table.groupby(target_col)[[a_class, a_type]].nunique().max().max()
                > 1
            ):
                die(f"S03 key {target_col} maps to conflicting cell annotations")
            map_table = map_table.drop_duplicates(target_col)
            merged = meta.merge(
                map_table,
                left_on=source_col,
                right_on=target_col,
                how="left",
                validate="many_to_one",
            )
            return merged, a_class, a_type, f"S03:{candidate}"
    die(
        "Cannot derive cell classes/types: inspect col_metadata.tsv columns and S03 mapping. No guess-based annotation is permitted."
    )


def matrix_shape(path):
    nrow, ncol, nnz, _, _, _ = mminfo(str(path))
    return int(nrow), int(ncol), int(nnz)


def sample_dirs(data_dir):
    if not data_dir.is_dir():
        die(f"Single-nucleus data directory not found: {data_dir}")
    return sorted(
        p
        for p in data_dir.iterdir()
        if p.is_dir()
        and any(
            (p / x).exists()
            for x in ("counts_fil.mtx", "row_metadata.tsv", "col_metadata.tsv")
        )
    )


def audit(data_dir, s01, s03, expected=49):
    dirs = sample_dirs(data_dir)
    if len(dirs) != expected:
        die(
            f"Found {len(dirs)} single-nucleus sample folders, expected {expected}. See {data_dir}; explicitly use --expected-samples if a different count is intentional."
        )
    mapping = s01_maps(s01, selected_sample_ids=[p.name for p in dirs])
    if len(dirs) == 49 and set(STUDY_SAMPLE_GROUP) == set(p.name for p in dirs):
        observed = mapping.group.value_counts().to_dict()
        expected_groups = {"ALS": 17, "C9ALS": 16, "PN": 16}
        if observed != expected_groups:
            die(f"Group-count mismatch: {observed} vs published {expected_groups}")
    ann = annotation_mapping(s03)
    rows = []
    records = {}
    map_by_name = mapping.set_index("sample_id")
    for i, folder in enumerate(dirs, 1):
        LOG.info("Auditing %s (%d/%d)", folder.name, i, len(dirs))
        required = [
            folder / x
            for x in ("counts_fil.mtx", "row_metadata.tsv", "col_metadata.tsv")
        ]
        if not all(x.is_file() for x in required):
            die(f"Missing required sample files: {folder}")
        if folder.name not in map_by_name.index:
            die(
                f"S01 sample_mapping does not contain exact downloaded sample folder name {folder.name!r}"
            )
        rec = map_by_name.loc[folder.name]
        if not rec.is_ba4:
            die(f"Non-BA4 sample selected: {folder.name}, S01 region={rec.region}")
        genes = read_tsv(required[1])
        nuclei = read_tsv(required[2])
        shape = matrix_shape(required[0])
        if shape[:2] == (len(genes), len(nuclei)):
            orientation = "gene_by_nucleus"
        elif shape[:2] == (len(nuclei), len(genes)):
            orientation = "nucleus_by_gene"
        else:
            die(
                f"Matrix/metadata mismatch {folder.name}: {shape}, genes={len(genes)}, nuclei={len(nuclei)}"
            )
        gene_col = col(
            genes,
            [
                "gene_name",
                "gene_symbol",
                "GeneSymbol",
                "symbol",
                "gene",
                "feature_name",
                "name",
            ],
            "gene symbol",
            False,
        )
        if gene_col is None:
            die(
                f"Cannot identify gene symbols in {required[1]}; columns={list(genes)}. Ensembl-only features require an explicit verified mapping."
            )
        if clean(genes[gene_col]).notna().sum() == 0:
            die(f"No gene names for {folder.name}")
        nu, cc, tc, method = find_annotation_columns(nuclei, ann)
        n_good = int((clean(nu[cc]).notna() & clean(nu[tc]).notna()).sum())
        if n_good == 0:
            die(f"No mapped cell annotations in {folder.name}")
        barcode = col(
            nu,
            ["barcode", "cell_barcode", "CellBarcode", "cell_id", "CellID"],
            "nucleus barcode",
            False,
        )
        if barcode and clean(nu[barcode]).dropna().duplicated().any():
            die(f"Duplicate nucleus barcodes: {folder.name}")
        rows.append(
            dict(
                sample_id=folder.name,
                donor=str(rec.donor),
                group=rec.group,
                s01_region=rec.region,
                group_source=rec.group_source,
                n_genes=len(genes),
                n_nuclei=len(nuclei),
                nnz=shape[2],
                matrix_orientation=orientation,
                gene_column=gene_col,
                cell_class_column=cc,
                cell_type_column=tc,
                annotation_source=method,
                annotation_coverage=n_good / len(nu),
            )
        )
        records[folder.name] = (folder, rec, orientation, gene_col, cc, tc)
    inventory = pd.DataFrame(rows)
    inventory.to_csv(OUT / "qc" / "sample_inventory.csv", index=False)
    mapping[mapping.sample_id.isin(inventory.sample_id)].to_csv(
        OUT / "qc" / "validated_s01_sample_mapping.csv", index=False
    )
    save_json(
        {
            "n_sample_folders": len(dirs),
            "n_donors": int(inventory.donor.nunique()),
            "groups_by_sample": inventory.group.value_counts().to_dict(),
            "group_sources": inventory.group_source.value_counts().to_dict(),
            "groups_by_donor": inventory.groupby("group").donor.nunique().to_dict(),
            "annotation_coverage_min": float(inventory.annotation_coverage.min()),
        },
        "audit_summary.json",
    )
    LOG.info(
        "Audit passed: %d folders, %d donors. Report: %s",
        len(dirs),
        inventory.donor.nunique(),
        OUT / "qc" / "sample_inventory.csv",
    )
    return inventory, records, ann


def bh(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ids = np.flatnonzero(np.isfinite(p))
    n = len(ids)
    if not n:
        return out
    order = ids[np.argsort(p[ids])]
    vals = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    out[order] = np.clip(vals, 0, 1)
    return out


def load_labels(path):
    df = pd.read_csv(path, index_col=0)
    k = col(df, ["cluster", "label", "subtype"], "original subtype label")
    df.index = df.index.map(str)
    if df.index.duplicated().any():
        die("Duplicated original bulk sample IDs")
    labels = pd.to_numeric(df[k], errors="raise").astype(int)
    if set(labels.unique()) != set(SUBTYPES):
        die("Original labels must contain exactly C1-C7")
    return labels


def gmt_sets(path):
    result = {}
    with path.open() as h:
        for line in h:
            cells = line.rstrip("\n").split("\t")
            # GMT format is: pathway_name, description_or_id, gene1, gene2, ...
            # A valid gene set may contain a single gene, which gives exactly 3 fields.
            # The previous <4 check incorrectly discarded every one-gene Reactome pathway
            # (e.g. '3-hydroxyisobutyryl-CoA hydrolase deficiency' -> HIBCH).
            if len(cells) < 3:
                continue
            name = cells[0]
            genes = {x.strip().upper() for x in cells[2:] if x.strip()}
            if not genes:
                continue
            if name in result:
                die(f"Duplicate pathway name in GMT: {name}")
            result[name] = genes
    if not result:
        die(f"No usable gene sets: {path}")
    return result


def choose_gmt(args):
    if args.gmt:
        path = Path(args.gmt)
        if not path.is_file():
            die(f"GMT does not exist: {path}")
        return path
    # Do not silently choose a different Reactome release from the one used for discovery.
    paths = []
    for root in (ROOT, BULK_DIR):
        if root.exists():
            paths.extend(root.glob("*.gmt"))
            paths.extend(root.glob("**/*reactome*.gmt"))
    paths = sorted(set(p for p in paths if p.is_file()))
    if len(paths) != 1:
        die(
            "Cannot unambiguously identify the ORIGINAL Reactome GMT. Candidates: "
            + str(paths)
            + ". Pass --gmt /actual/path/to/original.gmt (do not substitute a newer release)."
        )
    return paths[0]


def make_sample_index(index, labels):
    # Bulk pipeline sample IDs are donor|data_file; exact alignment only.
    idx = pd.Index([str(x) for x in index])
    if idx.duplicated().any():
        die("Duplicate bulk sample IDs after string conversion")
    common = idx.intersection(labels.index)
    if len(common) != len(labels) or len(idx) != len(labels):
        die(
            f"Bulk GSVA sample IDs do not exactly match labels: bulk={len(idx)}, labels={len(labels)}, matched={len(common)}"
        )
    return list(labels.index)


def canonical_ensembl(value):
    """Version-stripped human Ensembl gene identifier; never infer from a symbol."""
    text = str(value).strip().upper()
    match = re.fullmatch(r"(ENSG[0-9]{11})(?:\.[0-9]+)?", text)
    return match.group(1) if match else None


def _feature_annotation_columns(frame, file_path):
    """Find ENSG and symbol columns by their actual contents, not a guessed name."""
    id_candidates = []
    symbol_candidates = []
    preferred_ids = (
        "ensembl_gene_id",
        "ensembl_id",
        "gene_id",
        "gene_ids",
        "geneid",
        "feature_id",
        "id",
        "gene",
        "Unnamed: 0",
    )
    preferred_symbols = (
        "gene_name",
        "gene_symbol",
        "GeneSymbol",
        "symbol",
        "feature_name",
        "name",
        "gene",
    )
    for name in frame.columns:
        values = clean(frame[name]).dropna()
        if len(values) == 0:
            continue
        examples = values.astype(str).head(min(2000, len(values)))
        ensembl_fraction = examples.map(
            lambda v: canonical_ensembl(v) is not None
        ).mean()
        if ensembl_fraction >= 0.80:
            id_candidates.append(
                (int(name in preferred_ids), float(ensembl_fraction), name)
            )
        else:
            symbols = examples.str.upper()
            plausible = symbols.str.fullmatch(r"[A-Z][A-Z0-9._\-]*", na=False)
            if (
                plausible.mean() >= 0.70
                and examples.nunique() >= min(50, len(examples)) * 0.5
            ):
                symbol_candidates.append(
                    (int(name in preferred_symbols), float(plausible.mean()), name)
                )
    if not id_candidates or not symbol_candidates:
        raise RuntimeError(
            f"Pineda row_metadata lacks identifiable Ensembl-ID AND gene-symbol columns: {file_path}; "
            f"columns={list(frame.columns)}; ENSG columns={[x[2] for x in id_candidates]}, "
            f"symbol columns={[x[2] for x in symbol_candidates]}. "
            "An explicit gene annotation source is required; will not guess gene names."
        )
    id_candidates.sort(reverse=True)
    symbol_candidates.sort(reverse=True)
    return id_candidates[0][2], symbol_candidates[0][2]


def build_ensembl_symbol_map(records):
    """Use the downloaded study's paired feature IDs and symbols as provenance.

    Cross-check annotations across ALL 49 selected BA4 samples. Conflicting ENSG
    annotations are excluded, never resolved using a random first match.
    """
    if not records:
        raise RuntimeError("No audited Pineda sample records for gene annotation.")
    evidence = defaultdict(set)
    sample_rows = []
    for sample, (folder, _rec, _orient, _gc, _cc, _tc) in records.items():
        path = folder / "row_metadata.tsv"
        frame = read_tsv(path)
        ensembl_col, symbol_col = _feature_annotation_columns(frame, path)
        ids = frame[ensembl_col].map(canonical_ensembl)
        symbols = clean(frame[symbol_col]).str.upper()
        valid_symbols = (
            symbols.notna()
            & symbols.str.fullmatch(r"[A-Z][A-Z0-9._\-]*", na=False)
            & ~symbols.str.startswith("ENSG", na=False)
        )
        valid = ids.notna() & valid_symbols
        pairs = pd.DataFrame({"ensembl": ids[valid], "symbol": symbols[valid]})
        for gene_id, symbol in pairs.drop_duplicates().itertuples(
            index=False, name=None
        ):
            evidence[gene_id].add(symbol)
        sample_rows.append(
            dict(
                sample_id=sample,
                rows=len(frame),
                ensembl_column=ensembl_col,
                symbol_column=symbol_col,
                valid_pairs=int(valid.sum()),
                unique_pairs=len(pairs.drop_duplicates()),
            )
        )
    overview = pd.DataFrame(sample_rows)
    overview.to_csv(OUT / "qc" / "pineda_feature_annotation_sources.csv", index=False)
    conflicts = {
        gene_id: sorted(symbols)
        for gene_id, symbols in evidence.items()
        if len(symbols) != 1
    }
    if conflicts:
        pd.DataFrame(
            [
                {"ensembl": key, "symbols": ";".join(val)}
                for key, val in sorted(conflicts.items())
            ]
        ).to_csv(OUT / "qc" / "conflicting_gene_annotations.csv", index=False)
        LOG.warning(
            "Excluded %d Ensembl IDs with conflicting Pineda symbol annotations; "
            "see qc/conflicting_gene_annotations.csv",
            len(conflicts),
        )
    mapping = {
        gene_id: next(iter(symbols))
        for gene_id, symbols in evidence.items()
        if len(symbols) == 1
    }
    if not mapping:
        raise RuntimeError(
            "No unambiguous ENSG-to-symbol mappings in the Pineda row metadata."
        )
    pd.DataFrame(sorted(mapping.items()), columns=["ensembl", "symbol"]).to_csv(
        OUT / "qc" / "verified_pineda_ensembl_to_symbol.csv", index=False
    )
    save_json(
        {
            "reference": "Pineda BA4 row_metadata.tsv paired Ensembl gene ID and symbol",
            "n_samples_checked": len(records),
            "n_unambiguous_ids": len(mapping),
            "n_ambiguous_ids_excluded": len(conflicts),
        },
        "ensembl_symbol_mapping_provenance.json",
    )
    LOG.info(
        "Verified Pineda Ensembl-symbol annotation: %d unambiguous IDs across %d samples",
        len(mapping),
        len(records),
    )
    return mapping


def bulk_expression(counts, sample_names, gene_map=None):
    """Project bulk expression onto the *Pineda-measurable* gene universe.

    Target ALS's raw feature catalog is much broader than the filtered Pineda
    snRNA feature catalog. Thus coverage of ALL bulk Ensembl IDs is not a valid
    cross-platform QC threshold. Check the fraction of Pineda genes represented
    in bulk, report bulk count mass retained, and validate final signatures.
    This does NOT assign symbols to unknown Ensembl IDs.
    """
    df = counts if isinstance(counts, pd.DataFrame) else None
    if df is None:
        die("Bulk counts_matrix must be a pandas DataFrame")
    rows = pd.Index([str(x) for x in df.index])
    cols = pd.Index([str(x) for x in df.columns])
    samples = set(sample_names)
    if set(cols) == samples and len(cols) == len(samples):
        expr = df.copy()
        expr.columns = cols
    elif set(rows) == samples and len(rows) == len(samples):
        expr = df.T.copy()
        expr.columns = rows
    else:
        die(
            "Cannot align bulk counts to exact sample IDs. "
            f"First row IDs={rows[:3].tolist()}, first column IDs={cols[:3].tolist()}"
        )
    expr = expr.loc[:, sample_names]
    # Use full original libraries to avoid inflating CPM by removing features.
    full_libraries = np.asarray(expr.sum(axis=0), dtype=np.float64)
    if (not np.isfinite(full_libraries).all()) or (full_libraries <= 0).any():
        die("Invalid original full-library sizes in bulk counts")

    original = pd.Index([str(x).strip() for x in expr.index])
    normalized_ids = [canonical_ensembl(x) for x in original]
    is_ens = np.array([x is not None for x in normalized_ids], dtype=bool)
    if is_ens.mean() > 0.50 and not gene_map:
        die(
            "Bulk features are Ensembl IDs; audited Pineda feature annotations are required."
        )

    mapped = []
    missing = []
    for raw, identifier in zip(original, normalized_ids):
        if identifier is not None:
            symbol = gene_map.get(identifier) if gene_map else None
            mapped.append(symbol)
            if symbol is None:
                missing.append(raw)
        else:
            symbol = raw.upper()
            mapped.append(
                symbol
                if re.fullmatch(r"[A-Z][A-Z0-9._\-]*", symbol)
                and not symbol.startswith("ENSG")
                else None
            )

    keep = np.asarray([name is not None for name in mapped], dtype=bool)
    if not keep.any():
        die(
            "No bulk gene identifiers match the verified single-nucleus feature universe."
        )
    kept = expr.iloc[np.flatnonzero(keep)].copy()
    retained_libraries = np.asarray(kept.sum(axis=0), dtype=np.float64)
    if not np.isfinite(retained_libraries).all() or (retained_libraries < 0).any():
        die("Invalid mapped bulk library totals")
    lib_fraction = retained_libraries / full_libraries

    reference_ids = set(gene_map) if gene_map else set()
    bulk_ids = set(x for x in normalized_ids if x is not None)
    matching_ids = bulk_ids.intersection(reference_ids)
    reference_coverage = (
        len(matching_ids) / len(reference_ids) if reference_ids else None
    )
    bulk_catalog_coverage = (
        (int(is_ens.sum()) - len(missing)) / int(is_ens.sum()) if is_ens.any() else None
    )

    pd.DataFrame({"unmapped_ensembl_id": missing}).to_csv(
        OUT / "qc" / "unmapped_bulk_ensembl_ids.csv", index=False
    )
    pd.DataFrame(
        {
            "sample_id": sample_names,
            "full_library_counts": full_libraries,
            "mapped_library_counts": retained_libraries,
            "retained_count_fraction": lib_fraction,
        }
    ).to_csv(OUT / "qc" / "bulk_mapped_count_fraction_by_sample.csv", index=False)
    save_json(
        {
            "reason_for_unmapped": "Bulk annotation has more features than filtered Pineda feature catalog; do not infer gene biotypes from ID alone",
            "annotation_source": "Verified pairs in all 49 Pineda row_metadata.tsv files",
            "bulk_total_features": len(original),
            "bulk_ensembl_features": int(is_ens.sum()),
            "mapped_bulk_ensembl_features": int(is_ens.sum()) - len(missing),
            "unmapped_bulk_ensembl_features": len(missing),
            "bulk_catalog_fraction_mapped_INFORMATIONAL_NOT_GATE": bulk_catalog_coverage,
            "pineda_reference_ids": len(reference_ids),
            "pineda_ids_present_in_bulk": len(matching_ids),
            "pineda_reference_coverage_PRIMARY_QC": reference_coverage,
            "min_retained_bulk_count_fraction": float(lib_fraction.min()),
            "median_retained_bulk_count_fraction": float(np.median(lib_fraction)),
            "max_retained_bulk_count_fraction": float(lib_fraction.max()),
        },
        "bulk_gene_mapping_summary.json",
    )
    LOG.info(
        "Catalog overlap: %d/%d bulk ENSG features (%.1f%%). This is NOT a "
        "valid pass/fail measure: Pineda has a smaller feature catalog.",
        int(is_ens.sum()) - len(missing),
        int(is_ens.sum()),
        100 * bulk_catalog_coverage
        if bulk_catalog_coverage is not None
        else float("nan"),
    )
    LOG.info(
        "Pineda reference coverage: %d/%d genes (%.1f%%); retained bulk "
        "count fraction: median %.1f%%, range %.1f-%.1f%%.",
        len(matching_ids),
        len(reference_ids),
        100 * reference_coverage if reference_coverage is not None else float("nan"),
        100 * np.median(lib_fraction),
        100 * lib_fraction.min(),
        100 * lib_fraction.max(),
    )
    # A real annotation mismatch would leave many Pineda-defined genes absent
    # from bulk; unlike catalog-wide coverage, this measure answers the right QC.
    if reference_ids and reference_coverage < 0.90:
        die(
            f"Only {reference_coverage:.1%} of Pineda annotated genes exist in bulk. "
            "This may reflect incorrect annotation columns or genome releases. "
            "Inspect qc/bulk_gene_mapping_summary.json; no guesswork allowed."
        )
    if (lib_fraction <= 0).any():
        die(
            "One or more bulk samples have zero mapped gene expression; inspect "
            "qc/bulk_mapped_count_fraction_by_sample.csv"
        )
    if (lib_fraction < 0.10).any():
        die(
            "At least one sample retains less than 10% of raw counts in the "
            "Pineda gene universe. Check annotation/normalization before scoring."
        )

    kept.index = pd.Index([mapped[i] for i in np.flatnonzero(keep)])
    # Multiple Ensembl loci with the same unambiguous symbol: combine raw counts.
    kept = kept.groupby(level=0, sort=False).sum()
    arr = kept.to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(arr).all() or (arr < 0).any():
        die("Negative or nonfinite bulk expression values")
    return pd.DataFrame(
        np.log2(1.0 + arr / full_libraries[None, :] * 1e6),
        index=kept.index,
        columns=kept.columns,
    )


def reactome_gene_sets_from_gseabase(gmt_path, expected_pathways=None):
    """Load Reactome membership with the SAME GSEABase::getGmt() used by prepare_data.py.

    This deliberately does not parse GMT in Python. The original project GSVA
    implementation already relies on GSEABase::getGmt(); this helper asks that
    same library for pathway -> gene membership and exports a temporary two-
    column table that Python can consume downstream.
    """
    import os
    import subprocess
    import tempfile
    import textwrap

    gmt_path = Path(gmt_path)
    if not gmt_path.is_file():
        die(f"Original Reactome GMT does not exist: {gmt_path}")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        out_path = td / "reactome_membership.tsv"
        r_code = textwrap.dedent(
            f"""
        suppressPackageStartupMessages(library(GSEABase))
        gset <- getGmt("{gmt_path.as_posix()}")
        nms <- names(gset)
        rows <- lapply(seq_along(gset), function(i) {{
            genes <- geneIds(gset[[i]])
            if (length(genes) == 0) {{
                data.frame(pathway=nms[[i]], gene=NA_character_, stringsAsFactors=FALSE)
            }} else {{
                data.frame(pathway=rep(nms[[i]], length(genes)), gene=genes,
                           stringsAsFactors=FALSE)
            }}
        }})
        out <- do.call(rbind, rows)
        write.table(out, file="{out_path.as_posix()}", sep="\t", quote=TRUE,
                    row.names=FALSE, col.names=TRUE, na="")
        """
        )
        env = os.environ.copy()
        try:
            subprocess.run(
                ["Rscript", "-e", r_code],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
        except FileNotFoundError:
            die(
                "Rscript not found while reading original Reactome gene sets with GSEABase."
            )
        except subprocess.CalledProcessError as exc:
            die(
                "GSEABase::getGmt() failed while reading the original Reactome GMT.\n"
                f"STDERR:\n{exc.stderr}\nSTDOUT:\n{exc.stdout}"
            )
        frame = pd.read_csv(out_path, sep="\t", dtype=str)

    if set(frame.columns) != {"pathway", "gene"}:
        die(f"Unexpected GSEABase export columns: {frame.columns.tolist()}")
    frame["pathway"] = frame["pathway"].astype(str)
    frame["gene"] = frame["gene"].fillna("").astype(str).str.strip()
    path_lookup = {
        name: set(grp.loc[grp["gene"] != "", "gene"].astype(str))
        for name, grp in frame.groupby("pathway", sort=False)
    }
    if expected_pathways is not None:
        expected = [str(x) for x in expected_pathways]
        expected_set = set(expected)
        missing = [x for x in expected if x not in path_lookup]
        extra = [x for x in path_lookup if x not in expected_set]
        pd.DataFrame({"missing_from_GSEABase": pd.Series(missing, dtype=str)}).to_csv(
            OUT / "qc" / "gsva_pathways_missing_from_gseabase.csv", index=False
        )
        save_json(
            {
                "gmt": str(gmt_path),
                "loader": "GSEABase::getGmt (same loader used by prepare_data.py)",
                "n_gsva_pathways": len(expected),
                "n_gseabase_pathways": len(path_lookup),
                "n_missing_gsva_pathways": len(missing),
                "n_extra_gseabase_pathways": len(extra),
            },
            "reactome_membership_provenance.json",
        )
        if missing:
            die(
                f"{len(missing)} GSVA pathway names were not returned by the SAME "
                "GSEABase::getGmt() source used by prepare_data.py. Inspect "
                "qc/gsva_pathways_missing_from_gseabase.csv."
            )
    return path_lookup


def signatures(args, records=None):
    """Derive C1-C7 genes using only the ORIGINAL bulk preprocessing/GSVA outputs.

    No independent Ensembl conversion, CPM normalization, or Python GMT parsing
    is performed here. prepare_data_for_clustering() supplies the symbol-level
    expression matrix and GSVA matrix, and GSEABase::getGmt() supplies pathway
    membership exactly as in the existing project pipeline.
    """
    LOG.info("Loading the original bulk pipeline; this may take time")
    sys.path.insert(0, str(ROOT))
    try:
        load = importlib.import_module("load_data")
        prep = importlib.import_module("prepare_data")
    except Exception as exc:
        die(f"Cannot import existing bulk pipeline: {exc!r}. Run with original .venv.")

    _long_df, counts, _ = load.build_data_multiindex_matrix(BULK_DIR, TISSUE_FILES)

    LOG.info("Running ORIGINAL prepare_data_for_clustering(counts)")
    prepared = prep.prepare_data_for_clustering(counts)

    pathways = prepared.pathway_activity.T.copy()  # samples x pathways
    expr_sample_gene = prepared.expr_logcpm.copy()  # samples x SYMBOL
    counts_symbol = prepared.counts_symbol.copy()  # samples x SYMBOL

    pathways.index = pathways.index.map(str)
    pathways.columns = pathways.columns.map(str)
    expr_sample_gene.index = expr_sample_gene.index.map(str)
    expr_sample_gene.columns = expr_sample_gene.columns.map(str)
    counts_symbol.index = counts_symbol.index.map(str)
    counts_symbol.columns = counts_symbol.columns.map(str)

    if pathways.index.has_duplicates or pathways.columns.has_duplicates:
        die("Duplicate sample IDs or pathway names in ORIGINAL GSVA matrix")
    if expr_sample_gene.index.has_duplicates or expr_sample_gene.columns.has_duplicates:
        die("Duplicate sample IDs or gene symbols in ORIGINAL expr_logcpm matrix")

    pathways.to_csv(OUT / "qc" / "original_gsva_matrix_for_reuse.csv")
    expr_sample_gene.to_csv(OUT / "qc" / "original_expr_logcpm_for_reuse.csv")
    pd.DataFrame({"gene": list(prepared.kept_genes)}).to_csv(
        OUT / "qc" / "original_kept_genes.csv", index=False
    )

    labels = load_labels(RESULTS / "labels_k7.csv")
    order = make_sample_index(pathways.index, labels)
    pathways = pathways.loc[order]

    missing_expr_samples = [
        sample for sample in order if sample not in expr_sample_gene.index
    ]
    if missing_expr_samples:
        die(
            f"Original expr_logcpm is missing {len(missing_expr_samples)} aligned samples: "
            f"{missing_expr_samples[:10]}"
        )
    expr_sample_gene = expr_sample_gene.loc[order]
    expr = expr_sample_gene.T  # SYMBOL x samples

    gmt = Path(getattr(prep, "REACTOME_GMT", ROOT / "ReactomePathways.gmt"))
    path_lookup = reactome_gene_sets_from_gseabase(gmt, pathways.columns)

    save_json(
        {
            "bulk_preprocessing": "prepare_data.prepare_data_for_clustering",
            "ensembl_to_symbol": "prepare_data.py -> ensembl_to_symbol.convert_counts_ensembl_to_symbol",
            "expression_for_gene_tests": "PreparedData.expr_logcpm",
            "pathway_activity": "PreparedData.pathway_activity",
            "reactome_membership": "GSEABase::getGmt on prepare_data.REACTOME_GMT",
            "gmt": str(gmt),
            "n_samples": len(pathways),
            "n_pathways": len(pathways.columns),
            "n_filtered_symbol_genes": expr.shape[0],
            "n_symbol_genes_before_filter": counts_symbol.shape[1],
        },
        "bulk_signature_input_provenance.json",
    )

    allgenes = set(expr.index.astype(str))
    pd.DataFrame(
        [
            {
                "pathway": name,
                "n_genes_original": len(path_lookup[name]),
                "n_genes_in_original_filtered_bulk_expression": len(
                    path_lookup[name] & allgenes
                ),
                "fraction_measurable": (
                    len(path_lookup[name] & allgenes) / len(path_lookup[name])
                    if path_lookup[name]
                    else 0.0
                ),
            }
            for name in pathways.columns
        ]
    ).to_csv(OUT / "qc" / "reactome_pathway_gene_coverage.csv", index=False)

    p_rows = []
    g_rows = []
    label_array = labels.loc[order].to_numpy()
    for subtype in SUBTYPES:
        mask = label_array == subtype

        a = pathways.iloc[np.where(mask)[0]].to_numpy(dtype=float)
        b = pathways.iloc[np.where(~mask)[0]].to_numpy(dtype=float)
        _, p = ttest_ind(a, b, axis=0, equal_var=False, nan_policy="omit")
        effect = np.nanmean(a, axis=0) - np.nanmean(b, axis=0)
        q = bh(p)
        for name, e, pv, qv in zip(pathways.columns, effect, p, q):
            p_rows.append(
                dict(
                    subtype=f"C{subtype}",
                    pathway=name,
                    effect=float(e),
                    p=float(pv),
                    fdr=float(qv),
                )
            )

        x = expr.iloc[:, np.where(mask)[0]].to_numpy(dtype=float)
        y = expr.iloc[:, np.where(~mask)[0]].to_numpy(dtype=float)
        _, pg = ttest_ind(x, y, axis=1, equal_var=False, nan_policy="omit")
        eg = np.nanmean(x, axis=1) - np.nanmean(y, axis=1)
        qg = bh(pg)
        for name, e, pv, qv in zip(expr.index, eg, pg, qg):
            g_rows.append(
                dict(
                    subtype=f"C{subtype}",
                    gene=name,
                    log2cpm_difference=float(e),
                    p=float(pv),
                    fdr=float(qv),
                )
            )

    path_df = pd.DataFrame(p_rows)
    gene_df = pd.DataFrame(g_rows)
    path_df.to_csv(OUT / "signatures" / "subtype_vs_rest_pathways.csv", index=False)
    gene_df.to_csv(OUT / "signatures" / "subtype_vs_rest_genes.csv", index=False)

    signatures = {}
    stats = []
    for subtype in SUBTYPES:
        label = f"C{subtype}"
        enriched = (
            path_df[
                (path_df.subtype == label)
                & (path_df.fdr <= args.pathway_fdr)
                & (path_df.effect >= args.pathway_effect)
            ]
            .sort_values(["fdr", "effect"], ascending=[True, False])
            .head(args.max_pathways)
        )

        pathway_genes = (
            set().union(*(path_lookup[x] for x in enriched.pathway))
            if len(enriched)
            else set()
        )
        gd = gene_df[
            (gene_df.subtype == label)
            & (gene_df.fdr <= args.gene_fdr)
            & (gene_df.log2cpm_difference >= args.gene_effect)
        ]
        selected = sorted(set(gd.gene.astype(str)) & pathway_genes & allgenes)

        stats.append(
            dict(
                subtype=label,
                n_enriched_pathways=len(enriched),
                n_genes=len(selected),
                signature_status="PASS"
                if len(selected) >= args.min_genes
                else "INSUFFICIENT",
                gmt=str(gmt),
                preprocessing="ORIGINAL prepare_data_for_clustering",
            )
        )
        signatures[label] = selected
        pd.DataFrame({"gene": selected}).to_csv(
            OUT / "signatures" / f"{label}_genes.csv", index=False
        )
        enriched.to_csv(
            OUT / "signatures" / f"{label}_enriched_pathways.csv", index=False
        )

    stat_df = pd.DataFrame(stats)
    stat_df.to_csv(OUT / "signatures" / "signature_validation.csv", index=False)
    if (stat_df.signature_status != "PASS").any():
        bad = stat_df.loc[stat_df.signature_status != "PASS", ["subtype", "n_genes"]]
        die(
            "At least one subtype signature has too few genes. Inspect "
            "signatures/signature_validation.csv. Failing signatures: "
            + ", ".join(f"{row.subtype}={row.n_genes}" for row in bad.itertuples())
        )
    return signatures


def existing_signatures(min_genes):
    out = {}
    for i in SUBTYPES:
        file = OUT / "signatures" / f"C{i}_genes.csv"
        if not file.exists():
            die(f"Missing derived signature: {file}. Run --stage signatures first.")
        genes = pd.read_csv(file).gene.astype(str).str.upper().tolist()
        if len(genes) < min_genes:
            die(f"C{i} signature has fewer than {min_genes} genes")
        out[f"C{i}"] = set(genes)
    return out


def sparse_scores(mat, features, signatures, min_genes):
    # Matrix has genes x nuclei; transform only sparse nonzeros, then sparse slicing.
    mat = mat.tocsc().astype(np.float32)
    if (mat.data < 0).any() or not np.isfinite(mat.data).all():
        die("Nonfinite/negative nuclei counts")
    # Collapse repeated gene symbols via sparse multiplication, without densifying.
    symbols = pd.Index(features).str.upper().str.strip()
    valid = np.asarray((symbols != "") & (symbols != "NAN"))
    symbols = symbols[valid]
    mat = mat[valid, :]
    codes, unique = pd.factorize(symbols, sort=False)
    collapse = sparse.coo_matrix(
        (np.ones(len(codes), dtype=np.float32), (codes, np.arange(len(codes)))),
        shape=(len(unique), len(codes)),
    ).tocsr()
    mat = collapse @ mat
    lib = np.asarray(mat.sum(axis=0)).ravel()
    if (lib <= 0).any():
        die("Zero-library nuclei found; explicit QC filtering needed")
    mat = mat.tocsc()
    mat = mat.multiply(1e4 / lib).tocsc()
    mat.data = np.log1p(mat.data)
    lookup = {g: i for i, g in enumerate(unique)}
    score = {}
    coverage = {}
    for label, genes in signatures.items():
        ids = [lookup[g] for g in sorted(genes) if g in lookup]
        coverage[label] = dict(
            n_signature=len(genes),
            n_detected=len(ids),
            fraction_detected=len(ids) / len(genes),
        )
        if len(ids) < min_genes:
            die(
                f"{label}: only {len(ids)} signature genes matched sample; minimum {min_genes}"
            )
        score[label] = np.asarray(mat[ids, :].sum(axis=0)).ravel() / len(ids)
    # Gene-set means are descriptive, not cross-signature probabilities or matched-control scores.
    return pd.DataFrame(score), coverage


def run_scoring(records, ann, signatures, args):
    coverage = []
    donor_chunks = []
    celltypes = Counter()
    for index, (sample, (folder, rec, orientation, gc, cc, tc)) in enumerate(
        records.items(), 1
    ):
        LOG.info("Scoring %s (%d/%d)", sample, index, len(records))
        features = read_tsv(folder / "row_metadata.tsv")
        meta = read_tsv(folder / "col_metadata.tsv")
        meta, cc, tc, source = find_annotation_columns(meta, ann)
        group = rec.group
        donor = str(rec.donor)
        mat = mmread(str(folder / "counts_fil.mtx"))
        if not sparse.issparse(mat):
            die(f"Expected sparse matrix: {sample}")
        if orientation == "nucleus_by_gene":
            mat = mat.T
        if mat.shape != (len(features), len(meta)):
            die(f"Matrix shape changed after audit: {sample}")
        scores, cov = sparse_scores(
            mat,
            clean(features[gc]).fillna("").to_numpy(),
            signatures,
            args.min_detected_genes,
        )
        for label, info in cov.items():
            coverage.append(dict(sample_id=sample, subtype=label, **info))
        classes = clean(meta[cc])
        types = clean(meta[tc])
        keep = (classes.notna() & types.notna()).to_numpy(dtype=bool)
        if not keep.any():
            die(f"No usable annotations for sample {sample}")
        scores = scores.loc[keep].reset_index(drop=True)
        scores.insert(0, "cell_type", types.loc[keep].astype(str).to_numpy())
        scores.insert(0, "cell_class", classes.loc[keep].astype(str).to_numpy())
        scores.insert(0, "group", group)
        scores.insert(0, "donor", donor)
        scores.insert(0, "sample_id", sample)
        # Per-nucleus scores can be large: separate on-disk file, never an all-sample dense matrix.
        scores.to_csv(
            OUT / "program_scores" / f"{sample}_scores.csv.gz",
            index=False,
            compression="gzip",
        )
        score_cols = [f"C{i}" for i in SUBTYPES]
        means = scores.groupby(
            ["sample_id", "donor", "group", "cell_class", "cell_type"], as_index=False
        )[score_cols].mean()
        sizes = scores.groupby(
            ["sample_id", "donor", "group", "cell_class", "cell_type"], as_index=False
        ).size()
        means = means.merge(
            sizes,
            on=["sample_id", "donor", "group", "cell_class", "cell_type"],
            validate="one_to_one",
        )
        means = means.rename(columns={"size": "n_nuclei"})
        donor_chunks.append(means)
        celltypes.update(zip(scores.cell_class, scores.cell_type))
        del mat, scores
    pd.DataFrame(coverage).to_csv(
        OUT / "qc" / "per_sample_gene_coverage.csv", index=False
    )
    raw = pd.concat(donor_chunks, ignore_index=True)
    raw.to_csv(
        OUT / "cell_type_analysis" / "sample_celltype_mean_scores.csv", index=False
    )
    # Average samples within each donor/cell type. Each donor contributes once to group inference.
    cs = [f"C{i}" for i in SUBTYPES]
    donor = raw.groupby(["donor", "group", "cell_class", "cell_type"], as_index=False)[
        cs
    ].mean()
    counts = raw.groupby(
        ["donor", "group", "cell_class", "cell_type"], as_index=False
    ).n_nuclei.sum()
    donor = donor.merge(
        counts, on=["donor", "group", "cell_class", "cell_type"], validate="one_to_one"
    )
    donor.to_csv(
        OUT / "cell_type_analysis" / "donor_celltype_mean_scores.csv", index=False
    )
    plot_localization(donor)
    long = donor.melt(
        id_vars=["donor", "group", "cell_class", "cell_type", "n_nuclei"],
        value_vars=cs,
        var_name="program",
        value_name="score",
    )
    summ = long.groupby(
        ["group", "cell_class", "cell_type", "program"], as_index=False
    ).agg(
        mean_score=("score", "mean"),
        sd_score=("score", "std"),
        n_donors=("donor", "nunique"),
        total_nuclei=("n_nuclei", "sum"),
    )
    summ.to_csv(
        OUT / "cell_type_analysis" / "group_celltype_program_summary.csv", index=False
    )
    # Cell localization is descriptive; no comparison across different program scales as probabilities.
    return donor


def plot_localization(donor):
    """Descriptive heatmaps within each disease group; no cross-program scaling."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        LOG.warning(
            "matplotlib unavailable; skipping heatmaps. Numeric tables were saved."
        )
        return
    for group, data in donor.groupby("group"):
        means = data.groupby(["cell_class", "cell_type"])[
            [f"C{i}" for i in SUBTYPES]
        ].mean()
        if means.empty:
            continue
        means = means.sort_index()
        fig, ax = plt.subplots(figsize=(9, max(4, 0.28 * len(means))))
        image = ax.imshow(means.to_numpy(), aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(7), [f"C{i}" for i in SUBTYPES])
        ax.set_yticks(
            np.arange(len(means)),
            [f"{cl} | {ct}" for cl, ct in means.index],
            fontsize=7,
        )
        ax.set_xlabel("Bulk-derived gene program")
        ax.set_title(
            f"{group}: mean log1p(CP10K) signature expression (donor averages)"
        )
        fig.colorbar(image, ax=ax, label="Mean normalized signature expression")
        fig.tight_layout()
        fig.savefig(OUT / "figures" / f"{group}_cell_type_program_heatmap.png", dpi=200)
        plt.close(fig)


def compare(donor, args):
    cs = [f"C{i}" for i in SUBTYPES]
    rows = []
    for (cell_class, cell_type), d in donor.groupby(["cell_class", "cell_type"]):
        for group_a, group_b in [("ALS", "PN"), ("C9ALS", "PN"), ("ALS", "C9ALS")]:
            a = d[d.group == group_a]
            b = d[d.group == group_b]
            for program in cs:
                if min(a.donor.nunique(), b.donor.nunique()) < args.min_donors:
                    rows.append(
                        dict(
                            cell_class=cell_class,
                            cell_type=cell_type,
                            contrast=f"{group_a}_vs_{group_b}",
                            program=program,
                            n_a=a.donor.nunique(),
                            n_b=b.donor.nunique(),
                            effect=np.nan,
                            p=np.nan,
                            status="INSUFFICIENT_DONORS",
                        )
                    )
                    continue
                va = a[program].to_numpy(float)
                vb = b[program].to_numpy(float)
                _, p = ttest_ind(va, vb, equal_var=False)
                rows.append(
                    dict(
                        cell_class=cell_class,
                        cell_type=cell_type,
                        contrast=f"{group_a}_vs_{group_b}",
                        program=program,
                        n_a=len(va),
                        n_b=len(vb),
                        effect=float(va.mean() - vb.mean()),
                        p=float(p),
                        status="TESTED",
                    )
                )
    tab = pd.DataFrame(rows)
    if not tab.empty:
        tab["fdr"] = bh(tab.p.to_numpy(float))
    tab.to_csv(OUT / "disease_comparisons" / "donor_level_welch_tests.csv", index=False)
    return tab


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--stage", choices=["audit", "signatures", "score", "all"], default="audit"
    )
    parser.add_argument("--data-dir", type=Path, default=NUCLEUS_DIR)
    parser.add_argument("--s01", default=None)
    parser.add_argument("--s03", default=None)
    parser.add_argument("--gmt", default=None)
    parser.add_argument(
        "--use-existing-pathway-matrix",
        type=Path,
        default=None,
        help="Optional original sample-by-pathway CSV (e.g. from donor-held-out analysis); exact sample IDs checked.",
    )
    parser.add_argument("--expected-samples", type=int, default=49)
    parser.add_argument("--pathway-fdr", type=float, default=0.05)
    parser.add_argument("--pathway-effect", type=float, default=0.25)
    parser.add_argument("--max-pathways", type=int, default=25)
    parser.add_argument("--gene-fdr", type=float, default=0.05)
    parser.add_argument("--gene-effect", type=float, default=0.20)
    parser.add_argument("--min-genes", type=int, default=12)
    parser.add_argument("--min-detected-genes", type=int, default=10)
    parser.add_argument("--min-donors", type=int, default=3)
    args = parser.parse_args()
    mkdirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUT / "qc" / "map_subtypes.log"),
        ],
    )
    try:
        if args.stage in ("audit", "signatures", "all", "score"):
            s01 = metadata_paths(args.data_dir, args.s01, S01)
            s03 = metadata_paths(args.data_dir, args.s03, S03)
            inventory, records, ann = audit(
                args.data_dir, s01, s03, args.expected_samples
            )
        if args.stage in ("signatures", "all"):
            sign = signatures(args, records=records)
        if args.stage in ("score", "all"):
            if args.stage == "score":
                sign = existing_signatures(args.min_genes)
            donor = run_scoring(records, ann, sign, args)
            compare(donor, args)
        LOG.info("Finished requested stage %s; results: %s", args.stage, OUT)
    except Exception as exc:
        LOG.error("FAILED: %s", exc)
        (OUT / "qc" / "last_error.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
