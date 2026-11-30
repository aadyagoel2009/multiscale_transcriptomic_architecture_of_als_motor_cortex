"""
Reliable downloader for the selected Pineda et al. BA4 single-nucleus samples.

This version is designed specifically for Bridges-2 / PSC and fixes the failure
mode seen in the previous run:

1. It refuses to put the large dataset in /jet/home by default. Bridges-2 HOME
   is small; the data and the Synapse cache should live on Ocean ($PROJECT).
2. It re-enables Synapse's multi-threaded S3 downloader. Synapse's chunked
   downloader refreshes expiring pre-signed URLs; disabling it caused long
   single-thread transfers to hit repeated S3 403 errors.
3. It validates files against the expected Synapse content size. A merely
   non-empty local file is NOT accepted as complete.
4. Disk-quota / no-space errors are fatal. They are not retried repeatedly.
5. The Synapse cache is placed on $PROJECT instead of ~/.synapseCache.
6. Completed files are skipped safely on reruns. Stale temp files from killed
   jobs are removed because Synapse's multi-threaded downloader does not resume
   those temp files across new invocations.
7. It writes an inventory and checkpoint reports so a rerun only needs missing
   files.

Typical Bridges-2 run:

    python \
      "./single_nucleus/download_ba4.py"

Authentication:
    If SYNAPSE_AUTH_TOKEN is not already set, the script securely prompts for
    the Synapse Personal Access Token at startup. Nothing is echoed on screen.
"""

from __future__ import annotations

import argparse
import csv
import errno
import getpass
import os
import shutil
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

if TYPE_CHECKING:
    import synapseclient


PROCESSED_PARENT_SYN_ID = "syn53421586"

REQUIRED_FILES: Tuple[str, ...] = (
    "col_metadata.tsv",
    "counts_fil.mtx",
    "row_metadata.tsv",
)

SAMPLE_IDS: Tuple[str, ...] = (
    "191112_ALS_110_snRNA-B9",
    "191112_ALS_111_snRNA-B10",
    "191112_ALS_112_snRNA-D1",
    "191112_ALS_116_snRNA-C2",
    "191112_ALS_117_snRNA-C3",
    "191112_ALS_118_snRNA-C4",
    "191112_ALS_120_snRNA-A1",
    "191112_ALS_122_snRNA-D2",
    "191112_ALS_124_snRNA-A3",
    "191112_ALS_126_snRNA-A6",
    "191112_ALS_127_snRNA-A4",
    "201019_ALS_101_snRNA-B1",
    "201019_ALS_102_snRNA-B2",
    "201019_ALS_103_snRNA-B3",
    "201019_ALS_104_snRNA-B4",
    "201019_ALS_106_snRNA-B5",
    "201019_ALS_108_snRNA-B6",
    "191112_ALS_114_snRNA-B12",
    "191112_ALS_115_snRNA-C1",
    "191112_ALS_128_snRNA-A7",
    "191112_ALS_129_snRNA-A2",
    "191112_ALS_130_snRNA-A5",
    "201019_ALS_113_snRNA-B7",
    "210910_MCX_ALS_131_snRNA-C2",
    "210910_MCX_ALS_132_snRNA-C3",
    "210910_MCX_ALS_133_snRNA-C4",
    "210910_MCX_ALS_134_snRNA-C5",
    "210910_MCX_ALS_135_snRNA-C6",
    "210910_MCX_ALS_136_snRNA-C7",
    "210910_MCX_ALS_137_snRNA-C8",
    "210910_MCX_ALS_138_snRNA-C9",
    "210910_MCX_ALS_139_snRNA-D6",
    "210910_MCX_ALS_140_snRNA-D7",
    "191114_PN_301_snRNA-E7",
    "191114_PN_303_snRNA-E8",
    "191114_PN_304_snRNA-E9",
    "191114_PN_306_snRNA-E10",
    "191114_PN_307_snRNA-E11",
    "191114_PN_309_snRNA-F1",
    "191114_PN_317_snRNA-F2",
    "191114_PN_318_snRNA-F3",
    "191114_PN_319_snRNA-F4",
    "191114_PN_322_snRNA-F5",
    "191114_PN_323_snRNA-F6",
    "191114_PN_324_snRNA-F7",
    "191114_PN_325_snRNA-F8",
    "191114_PN_328_snRNA-F9",
    "200721_PN_302_snRNA-B4",
    "201019_PN_311_snRNA-B8",
)

DOWNLOAD_REPORT_NAME = "pineda_selected_download_report.csv"
COMPLETENESS_REPORT_NAME = "pineda_selected_completeness_report.csv"
INVENTORY_REPORT_NAME = "pineda_selected_remote_file_inventory.csv"


class FatalStorageError(RuntimeError):
    """Raised for disk-full/quota errors that should stop the entire run."""


def gib(n: int) -> float:
    return float(n) / (1024.0**3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the processed Pineda BA4 files used in this study."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help=(
            "Destination data directory. Defaults to ALS_NUCLEUS_DATA, or "
            "data/ beside this script."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help=(
            "Synapse cache directory. Default on Bridges-2: "
            "$PROJECT/als_subtypes/.synapseCache"
        ),
    )
    parser.add_argument(
        "--parent-synapse-id",
        default=PROCESSED_PARENT_SYN_ID,
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="Build remote-size inventory but do not download files.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=2,
        help=(
            "Outer attempts per file. Synapse already has internal retries. "
            "Default: 2"
        ),
    )
    parser.add_argument(
        "--retry-wait-seconds",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--download-threads",
        type=int,
        default=4,
        help="Synapse transfer threads. Default: 4",
    )
    parser.add_argument(
        "--sample",
        action="append",
        default=None,
        help="Process only this selected sample; may be supplied multiple times.",
    )
    parser.add_argument(
        "--allow-home",
        action="store_true",
        help=(
            "Allow destination/cache under /jet/home. Strongly discouraged and "
            "disabled by default because Bridges-2 HOME has a small quota."
        ),
    )
    return parser.parse_args()


def project_root() -> Optional[Path]:
    value = os.environ.get("PROJECT", "").strip()
    if value:
        return Path(value).expanduser().resolve()

    return None


def resolve_paths(args: argparse.Namespace, script_dir: Path) -> Tuple[Path, Path]:
    proj = project_root()

    if args.data_dir:
        data_dir = Path(args.data_dir).expanduser()
        if not data_dir.is_absolute():
            data_dir = script_dir / data_dir
    else:
        data_dir = Path(
            os.environ.get("ALS_NUCLEUS_DATA", script_dir / "data")
        ).expanduser()

    if args.cache_dir:
        cache_dir = Path(args.cache_dir).expanduser()
        if not cache_dir.is_absolute():
            cache_dir = script_dir / cache_dir
    elif proj is not None:
        cache_dir = proj / "als_subtypes" / ".synapseCache"
    else:
        cache_dir = Path.home() / ".synapseCache"

    # strict=False is implicit in Path.resolve() on modern Python, but Python 3.8
    # accepts strict=False explicitly.
    data_dir = data_dir.resolve(strict=False)
    cache_dir = cache_dir.resolve(strict=False)

    if not args.allow_home:
        for label, path in (("data", data_dir), ("Synapse cache", cache_dir)):
            if str(path).startswith("/jet/home/"):
                raise RuntimeError(
                    "%s directory resolves inside Bridges-2 HOME:\n  %s\n"
                    "Do not store this dataset in /jet/home. Use $PROJECT/Ocean.\n"
                    "If you intentionally want HOME anyway, pass --allow-home."
                    % (label.capitalize(), path)
                )

    return data_dir, cache_dir


def validate_args(args: argparse.Namespace) -> None:
    if args.max_attempts < 1:
        raise ValueError("--max-attempts must be >= 1")
    if args.retry_wait_seconds < 0:
        raise ValueError("--retry-wait-seconds must be >= 0")
    if args.download_threads < 1:
        raise ValueError("--download-threads must be >= 1")


def select_samples(requested: Optional[Sequence[str]]) -> Tuple[str, ...]:
    if not requested:
        return SAMPLE_IDS
    requested_set: Set[str] = {str(x).strip() for x in requested if str(x).strip()}
    invalid = sorted(requested_set - set(SAMPLE_IDS))
    if invalid:
        raise ValueError("Unknown --sample value(s): %s" % ", ".join(invalid))
    return tuple(s for s in SAMPLE_IDS if s in requested_set)


def login_to_synapse(cache_dir: Path, threads: int) -> "synapseclient.Synapse":
    """Log in using a PAT from the environment or a simple secure prompt.

    This intentionally avoids relying on Synapse CLI session state or a
    .synapseConfig file. If the token is not already in SYNAPSE_AUTH_TOKEN,
    the user pastes it once when this script starts. getpass prevents the token
    from being displayed or written into shell history.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("SYNAPSE_AUTH_TOKEN", "").strip()
    if not token:
        print("Synapse authentication required.")
        token = getpass.getpass(
            "Paste your Synapse Personal Access Token and press Enter: "
        ).strip()

    if not token:
        raise RuntimeError("No Synapse Personal Access Token was provided.")

    # Keep the cache off /jet/home.
    import synapseclient

    syn = synapseclient.Synapse(cache_root_dir=str(cache_dir))

    try:
        syn.login(authToken=token, silent=True)
    except Exception as exc:
        raise RuntimeError(
            "Synapse login failed. Make sure you pasted a current Personal Access "
            "Token with View and Download permissions."
        ) from exc

    # Keep Synapse's chunked downloader enabled for large S3 files.
    syn.multi_threaded = True
    if hasattr(syn, "max_threads"):
        syn.max_threads = int(threads)

    print("Synapse login successful.")
    print("Synapse multi-threaded downloading: ENABLED")
    print("Synapse max_threads: %d" % threads)
    print("Synapse cache: %s" % cache_dir)
    return syn


def list_children_by_name(
    syn: "synapseclient.Synapse",
    parent_id: str,
    include_types: Sequence[str],
) -> Dict[str, dict]:
    children: Dict[str, dict] = {}
    for child in syn.getChildren(parent_id, includeTypes=list(include_types)):
        name = child.get("name")
        if name:
            children[str(name)] = child
    return children


def _attr_or_key(obj, *names):
    for name in names:
        if obj is None:
            continue
        if isinstance(obj, dict) and name in obj:
            return obj.get(name)
        if hasattr(obj, name):
            return getattr(obj, name)
    return None


def get_remote_file_metadata(
    syn: "synapseclient.Synapse", file_syn_id: str
) -> Tuple[int, str]:
    """Return (expected_size_bytes, expected_md5) without downloading content."""
    entity = syn.get(file_syn_id, downloadFile=False)

    fh = getattr(entity, "_file_handle", None)
    size = _attr_or_key(fh, "contentSize", "content_size")
    md5 = _attr_or_key(fh, "contentMd5", "content_md5")

    # Fallback for older Synapse client/entity representations.
    if not size:
        file_handle_id = _attr_or_key(entity, "dataFileHandleId", "data_file_handle_id")
        if file_handle_id and hasattr(syn, "_getFileHandleDownload"):
            result = syn._getFileHandleDownload(file_handle_id, file_syn_id)
            fh2 = result.get("fileHandle", {})
            size = fh2.get("contentSize", size)
            md5 = fh2.get("contentMd5", md5)

    try:
        size_int = int(size) if size is not None else 0
    except (TypeError, ValueError):
        size_int = 0

    return size_int, str(md5 or "")


def local_file_is_complete(path: Path, expected_size: int) -> bool:
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size <= 0:
            return False
        if expected_size > 0:
            return size == expected_size
        return True
    except OSError:
        return False


def cleanup_stale_temp_files(sample_dir: Path, file_name: Optional[str] = None) -> int:
    if not sample_dir.exists():
        return 0
    pattern = (
        "%s.synapse_download_*" % file_name if file_name else "*.synapse_download_*"
    )
    n = 0
    for path in sample_dir.glob(pattern):
        try:
            path.unlink()
            n += 1
        except FileNotFoundError:
            pass
    return n


def is_fatal_storage_exception(exc: BaseException) -> bool:
    if isinstance(exc, OSError):
        if exc.errno in {errno.ENOSPC, errno.EDQUOT}:
            return True
    text = str(exc).lower()
    return "disk quota exceeded" in text or "no space left on device" in text


def remove_incomplete_final(path: Path, expected_size: int) -> None:
    if path.exists() and not local_file_is_complete(path, expected_size):
        try:
            size = path.stat().st_size
        except OSError:
            size = -1
        print(
            "  Removing incomplete final file: %s (local=%s, expected=%s)"
            % (path.name, size, expected_size or "unknown")
        )
        path.unlink(missing_ok=True)


INVENTORY_FIELDS = (
    "sample_id",
    "sample_synapse_id",
    "file_name",
    "file_synapse_id",
    "expected_size_bytes",
    "expected_size_gib",
    "expected_md5",
)

REPORT_FIELDS = (
    "sample_id",
    "sample_synapse_id",
    "file_name",
    "file_synapse_id",
    "local_path",
    "expected_size_bytes",
    "local_size_bytes",
    "status",
    "attempts_used",
    "error",
)


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def build_inventory(
    syn: "synapseclient.Synapse",
    sample_names: Sequence[str],
    sample_folders: Dict[str, dict],
) -> Tuple[List[dict], Dict[Tuple[str, str], dict]]:
    rows: List[dict] = []
    lookup: Dict[Tuple[str, str], dict] = {}

    for idx, sample_name in enumerate(sample_names, start=1):
        sample_syn_id = str(sample_folders[sample_name]["id"])
        child_files = list_children_by_name(syn, sample_syn_id, include_types=("file",))
        print("Inventory %d/%d: %s" % (idx, len(sample_names), sample_name))

        for file_name in REQUIRED_FILES:
            child = child_files.get(file_name)
            if child is None:
                row = {
                    "sample_id": sample_name,
                    "sample_synapse_id": sample_syn_id,
                    "file_name": file_name,
                    "file_synapse_id": "",
                    "expected_size_bytes": 0,
                    "expected_size_gib": 0.0,
                    "expected_md5": "",
                }
            else:
                file_syn_id = str(child["id"])
                size, md5 = get_remote_file_metadata(syn, file_syn_id)
                row = {
                    "sample_id": sample_name,
                    "sample_synapse_id": sample_syn_id,
                    "file_name": file_name,
                    "file_synapse_id": file_syn_id,
                    "expected_size_bytes": size,
                    "expected_size_gib": round(gib(size), 6),
                    "expected_md5": md5,
                }
            rows.append(row)
            lookup[(sample_name, file_name)] = row

    return rows, lookup


def build_completeness_rows(
    sample_ids: Sequence[str],
    data_dir: Path,
    inventory_lookup: Dict[Tuple[str, str], dict],
) -> List[dict]:
    rows: List[dict] = []
    for sample_id in sample_ids:
        status = {}
        sizes = {}
        for file_name in REQUIRED_FILES:
            expected = int(
                inventory_lookup.get((sample_id, file_name), {}).get(
                    "expected_size_bytes", 0
                )
            )
            path = data_dir / sample_id / file_name
            status[file_name] = local_file_is_complete(path, expected)
            try:
                sizes[file_name] = path.stat().st_size if path.exists() else 0
            except OSError:
                sizes[file_name] = 0

        missing = [name for name in REQUIRED_FILES if not status[name]]
        rows.append(
            {
                "sample_id": sample_id,
                "complete": len(missing) == 0,
                "missing_or_incomplete_files": ";".join(missing),
                "col_metadata_complete": status["col_metadata.tsv"],
                "counts_fil_complete": status["counts_fil.mtx"],
                "row_metadata_complete": status["row_metadata.tsv"],
                "col_metadata_size_bytes": sizes["col_metadata.tsv"],
                "counts_fil_size_bytes": sizes["counts_fil.mtx"],
                "row_metadata_size_bytes": sizes["row_metadata.tsv"],
            }
        )
    return rows


COMPLETENESS_FIELDS = (
    "sample_id",
    "complete",
    "missing_or_incomplete_files",
    "col_metadata_complete",
    "counts_fil_complete",
    "row_metadata_complete",
    "col_metadata_size_bytes",
    "counts_fil_size_bytes",
    "row_metadata_size_bytes",
)


def download_one_file(
    syn: "synapseclient.Synapse",
    sample_name: str,
    sample_syn_id: str,
    file_name: str,
    file_syn_id: str,
    expected_size: int,
    sample_dir: Path,
    dry_run: bool,
    overwrite: bool,
    max_attempts: int,
    retry_wait_seconds: float,
) -> dict:
    local_path = sample_dir / file_name
    row = {
        "sample_id": sample_name,
        "sample_synapse_id": sample_syn_id,
        "file_name": file_name,
        "file_synapse_id": file_syn_id,
        "local_path": str(local_path),
        "expected_size_bytes": expected_size,
        "local_size_bytes": 0,
        "status": "",
        "attempts_used": 0,
        "error": "",
    }

    if dry_run:
        row["status"] = "dry_run"
        print(
            "  WOULD DOWNLOAD %s (%s), %.3f GiB"
            % (file_name, file_syn_id, gib(expected_size))
        )
        return row

    if local_file_is_complete(local_path, expected_size) and not overwrite:
        row["status"] = "already_complete"
        row["local_size_bytes"] = local_path.stat().st_size
        print("  SKIP complete: %s (%d bytes)" % (file_name, row["local_size_bytes"]))
        return row

    remove_incomplete_final(local_path, expected_size)

    # A killed multithreaded transfer may leave a temp file. Synapse's
    # multithreaded implementation truncates its temp file at the beginning of a
    # fresh invocation, so preserving that stale file cannot resume useful work.
    removed = cleanup_stale_temp_files(sample_dir, file_name)
    if removed:
        print("  Removed %d stale temp file(s) for %s." % (removed, file_name))

    last_error = ""
    for attempt in range(1, max_attempts + 1):
        row["attempts_used"] = attempt
        print(
            "  DOWNLOADING %s (%s), expected %.3f GiB -- attempt %d/%d"
            % (file_name, file_syn_id, gib(expected_size), attempt, max_attempts)
        )
        try:
            syn.get(
                file_syn_id,
                downloadLocation=str(sample_dir),
                ifcollision="overwrite.local",
            )

            if not local_file_is_complete(local_path, expected_size):
                local_size = local_path.stat().st_size if local_path.exists() else 0
                raise RuntimeError(
                    "Download returned but local size does not match Synapse: "
                    "local=%d expected=%d" % (local_size, expected_size)
                )

            row["status"] = "downloaded"
            row["local_size_bytes"] = local_path.stat().st_size
            print("  SUCCESS: %s (%d bytes)" % (file_name, row["local_size_bytes"]))
            return row

        except KeyboardInterrupt:
            raise
        except Exception as exc:
            last_error = "%s: %s" % (type(exc).__name__, exc)
            print("  Attempt %d failed: %s" % (attempt, last_error))

            if is_fatal_storage_exception(exc):
                raise FatalStorageError(
                    "Storage quota/space failure while writing %s. Stopping now "
                    "instead of repeatedly restarting downloads.\nOriginal error: %s"
                    % (local_path, last_error)
                ) from exc

            # Never treat a merely non-empty file as success. Validate exact size.
            if local_file_is_complete(local_path, expected_size):
                row["status"] = "downloaded_after_exception"
                row["local_size_bytes"] = local_path.stat().st_size
                row["error"] = last_error
                print("  File size is complete despite exception; keeping it.")
                return row

            remove_incomplete_final(local_path, expected_size)
            cleanup_stale_temp_files(sample_dir, file_name)

            if attempt < max_attempts:
                print(
                    "  Waiting %.1f seconds before one clean retry..."
                    % retry_wait_seconds
                )
                time.sleep(retry_wait_seconds)

    row["status"] = "failed"
    row["error"] = last_error
    try:
        row["local_size_bytes"] = (
            local_path.stat().st_size if local_path.exists() else 0
        )
    except OSError:
        row["local_size_bytes"] = 0
    print("  FAILED: %s" % file_name)
    return row


def print_storage_summary(data_dir: Path, cache_dir: Path) -> None:
    print("Data directory: %s" % data_dir)
    print("Synapse cache directory: %s" % cache_dir)
    try:
        usage = shutil.disk_usage(data_dir)
        print("Filesystem free space visible: %.1f GiB" % gib(usage.free))
    except OSError:
        pass
    print(
        "NOTE: filesystem free space is not the same as your project quota. "
        "On Bridges-2, run 'my_quotas' or 'projects' to verify Ocean quota."
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    script_dir = Path(__file__).resolve().parent
    selected_samples = select_samples(args.sample)
    data_dir, cache_dir = resolve_paths(args, script_dir)

    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("Base folder: %s" % script_dir)
    print_storage_summary(data_dir, cache_dir)
    print("Synapse processed parent: %s" % args.parent_synapse_id)
    print("Selected sample folders: %d" % len(selected_samples))
    print("Files per folder: %s" % ", ".join(REQUIRED_FILES))

    syn = login_to_synapse(cache_dir, args.download_threads)

    print("\nListing sample folders on Synapse...")
    sample_folders = list_children_by_name(
        syn, args.parent_synapse_id, include_types=("folder",)
    )
    missing_samples = [s for s in selected_samples if s not in sample_folders]
    found_samples = [s for s in selected_samples if s in sample_folders]
    print("Found sample folders: %d" % len(found_samples))
    print("Missing sample folders: %d" % len(missing_samples))
    if missing_samples:
        for s in missing_samples:
            print("  MISSING: %s" % s)

    print("\nReading remote file sizes before downloading...")
    inventory_rows, inventory_lookup = build_inventory(
        syn, found_samples, sample_folders
    )
    inventory_path = data_dir / INVENTORY_REPORT_NAME
    write_csv(inventory_path, INVENTORY_FIELDS, inventory_rows)

    total_expected = sum(int(r["expected_size_bytes"]) for r in inventory_rows)
    remaining_expected = 0
    for r in inventory_rows:
        expected = int(r["expected_size_bytes"])
        local = data_dir / r["sample_id"] / r["file_name"]
        if not local_file_is_complete(local, expected):
            remaining_expected += expected

    print("Remote inventory: %s" % inventory_path)
    print("Total selected remote size: %.2f GiB" % gib(total_expected))
    print("Estimated size still missing locally: %.2f GiB" % gib(remaining_expected))
    print("Before a large run, confirm Ocean has enough quota with: my_quotas")

    completeness_path = data_dir / COMPLETENESS_REPORT_NAME
    report_path = data_dir / DOWNLOAD_REPORT_NAME

    if args.inventory_only:
        comp = build_completeness_rows(selected_samples, data_dir, inventory_lookup)
        write_csv(completeness_path, COMPLETENESS_FIELDS, comp)
        print("Inventory-only run complete; no files downloaded.")
        return

    report_rows: List[dict] = []

    try:
        for index, sample_name in enumerate(found_samples, start=1):
            sample_syn_id = str(sample_folders[sample_name]["id"])
            sample_dir = data_dir / sample_name
            sample_dir.mkdir(parents=True, exist_ok=True)
            print(
                "\n[%d/%d] %s (%s)"
                % (index, len(found_samples), sample_name, sample_syn_id)
            )

            for file_name in REQUIRED_FILES:
                meta = inventory_lookup.get((sample_name, file_name), {})
                file_syn_id = str(meta.get("file_synapse_id", ""))
                expected_size = int(meta.get("expected_size_bytes", 0) or 0)

                if not file_syn_id:
                    print("  MISSING on Synapse: %s" % file_name)
                    report_rows.append(
                        {
                            "sample_id": sample_name,
                            "sample_synapse_id": sample_syn_id,
                            "file_name": file_name,
                            "file_synapse_id": "",
                            "local_path": str(sample_dir / file_name),
                            "expected_size_bytes": 0,
                            "local_size_bytes": 0,
                            "status": "missing_on_synapse",
                            "attempts_used": 0,
                            "error": "Required file not present in sample folder.",
                        }
                    )
                    continue

                row = download_one_file(
                    syn=syn,
                    sample_name=sample_name,
                    sample_syn_id=sample_syn_id,
                    file_name=file_name,
                    file_syn_id=file_syn_id,
                    expected_size=expected_size,
                    sample_dir=sample_dir,
                    dry_run=args.dry_run,
                    overwrite=args.overwrite,
                    max_attempts=args.max_attempts,
                    retry_wait_seconds=args.retry_wait_seconds,
                )
                report_rows.append(row)

            write_csv(report_path, REPORT_FIELDS, report_rows)
            comp = build_completeness_rows(selected_samples, data_dir, inventory_lookup)
            write_csv(completeness_path, COMPLETENESS_FIELDS, comp)

    except FatalStorageError as exc:
        write_csv(report_path, REPORT_FIELDS, report_rows)
        comp = build_completeness_rows(selected_samples, data_dir, inventory_lookup)
        write_csv(completeness_path, COMPLETENESS_FIELDS, comp)
        print("\nFATAL STORAGE ERROR:\n%s" % exc, file=sys.stderr)
        print(
            "Run 'my_quotas' and make sure both data and Synapse cache are on $PROJECT/Ocean.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    except KeyboardInterrupt:
        write_csv(report_path, REPORT_FIELDS, report_rows)
        comp = build_completeness_rows(selected_samples, data_dir, inventory_lookup)
        write_csv(completeness_path, COMPLETENESS_FIELDS, comp)
        raise

    comp = build_completeness_rows(selected_samples, data_dir, inventory_lookup)
    write_csv(completeness_path, COMPLETENESS_FIELDS, comp)
    write_csv(report_path, REPORT_FIELDS, report_rows)

    n_complete = sum(bool(r["complete"]) for r in comp)
    incomplete = [r for r in comp if not bool(r["complete"])]

    print("\n" + "=" * 78)
    print("FINAL DOWNLOAD AUDIT")
    print("=" * 78)
    print("Selected samples: %d" % len(selected_samples))
    print("Complete samples: %d" % n_complete)
    print("Incomplete samples: %d" % len(incomplete))
    print("Download report: %s" % report_path)
    print("Completeness report: %s" % completeness_path)

    if incomplete:
        for row in incomplete:
            print("  %s -> %s" % (row["sample_id"], row["missing_or_incomplete_files"]))
        print(
            "Rerunning the same command will skip files whose exact size is complete."
        )
    elif args.dry_run:
        print("Dry run complete.")
    else:
        print(
            "SUCCESS: all selected samples have all required files at expected sizes."
        )


if __name__ == "__main__":
    main()
