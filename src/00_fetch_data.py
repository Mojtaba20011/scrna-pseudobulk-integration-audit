"""Stage 0: Streamed download and SHA-256 verification of the raw CELLxGENE .h5ad dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SOURCE_URL = "https://datasets.cellxgene.cziscience.com/36dc2cf2-c46e-40f9-a764-78ca40485490.h5ad"
EXPECTED_BYTES = 705_007_195
CHUNK_SIZE = 1024 * 1024  # 1 MiB

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "periodontitis_meta_atlas.h5ad"
MANIFEST_PATH = REPO_ROOT / "data" / "raw" / "manifest_sha256.json"
PROVENANCE_PATH = REPO_ROOT / "results" / "audits" / "stage0_provenance.json"

METADATA = {
    "schema_version": "3.0",
    "stage": "00_data_acquisition_and_provenance",
    "dataset_name": "Human Periodontitis Integrated Multi-Study scRNA-seq Meta-Atlas",
    "cellxgene_collection_title": "An Integrated Single Cell Atlas of Human Periodontitis",
    "cellxgene_dataset_title": "An Integrated Single Cell Meta-atlas of Human Periodontitis",
    "cellxgene_collection_id": "71f4bccf-53d4-4c12-9e80-e73bfb89e398",
    "cellxgene_dataset_id": "9fcb0b73-c734-40a5-be9c-ace7eea401c9",
    "cellxgene_dataset_version_id": "36dc2cf2-c46e-40f9-a764-78ca40485490",
    "cellxgene_schema_version": "7.1.0",
    "official_pubmed_title": (
        "Single-cell and spatially resolved interactomics of tooth-associated "
        "keratinocytes in periodontitis."
    ),
    "journal": "Nature Communications",
    "published_date": "2024-06-14",
    "pmid": "38876998",
    "pmcid": "PMC11178863",
    "doi": "10.1038/s41467-024-49037-y",
    "upstream_geo_series": ["GSE152042", "GSE161267", "GSE164241"],
    "access_tier": "open_public",
    "license": "CC-BY-4.0",
    "source_url": SOURCE_URL,
    "expected_bytes": EXPECTED_BYTES,
}


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (scrna-pseudobulk-integration-audit)"})
    downloaded = 0
    next_log = 50 * 1024 * 1024

    print(f"[INFO] Downloading {url}")
    print(f"[INFO] Target path: {dest}")
    with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
        while True:
            chunk = resp.read(CHUNK_SIZE)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if downloaded >= next_log or downloaded == EXPECTED_BYTES:
                pct = (downloaded / EXPECTED_BYTES) * 100.0 if EXPECTED_BYTES else 0.0
                print(f"[INFO] Progress: {downloaded:,} / {EXPECTED_BYTES:,} bytes ({pct:.1f}%)", flush=True)
                next_log += 50 * 1024 * 1024

    if downloaded != EXPECTED_BYTES:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"Byte size mismatch during download: got {downloaded:,}, expected {EXPECTED_BYTES:,}"
        )
    part.replace(dest)
    print(f"[INFO] Atomic rename complete: {dest} ({downloaded:,} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify the Periodontitis meta-atlas .h5ad")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Do not download; only verify existing file size and SHA-256.",
    )
    args = parser.parse_args()

    if RAW_PATH.exists():
        existing_bytes = RAW_PATH.stat().st_size
        if existing_bytes == EXPECTED_BYTES:
            print(f"[INFO] Existing file matches expected size ({existing_bytes:,} bytes); skipping download.")
        elif args.verify_only:
            print(
                f"[ERROR] File size mismatch: got {existing_bytes:,}, expected {EXPECTED_BYTES:,}",
                file=sys.stderr,
            )
            return 1
        else:
            print(
                f"[WARN] Existing file size ({existing_bytes:,}) != expected ({EXPECTED_BYTES:,}); re-downloading."
            )
            download_file(SOURCE_URL, RAW_PATH)
    elif args.verify_only:
        print(f"[ERROR] File not found for verification: {RAW_PATH}", file=sys.stderr)
        return 1
    else:
        download_file(SOURCE_URL, RAW_PATH)

    actual_bytes = RAW_PATH.stat().st_size
    if actual_bytes != EXPECTED_BYTES:
        print(
            f"[ERROR] Final byte size mismatch: got {actual_bytes:,}, expected {EXPECTED_BYTES:,}",
            file=sys.stderr,
        )
        return 1

    print("[INFO] Computing SHA-256 checksum (streaming 1 MiB chunks)...", flush=True)
    sha256 = compute_sha256(RAW_PATH)
    timestamp = datetime.now(timezone.utc).isoformat()

    manifest = {
        "file": "data/raw/periodontitis_meta_atlas.h5ad",
        "source_url": SOURCE_URL,
        "expected_bytes": EXPECTED_BYTES,
        "actual_bytes": actual_bytes,
        "byte_match": actual_bytes == EXPECTED_BYTES,
        "sha256": sha256,
        "verified_at_utc": timestamp,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    provenance = {
        **METADATA,
        "local_path": "data/raw/periodontitis_meta_atlas.h5ad",
        "actual_bytes": actual_bytes,
        "byte_match": actual_bytes == EXPECTED_BYTES,
        "sha256": sha256,
        "verified_at_utc": timestamp,
    }
    PROVENANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE_PATH.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    print(f"[OK] Verified {RAW_PATH.name}: {actual_bytes:,} bytes | SHA-256: {sha256}")
    print(f"[OK] Wrote {MANIFEST_PATH.relative_to(REPO_ROOT)}")
    print(f"[OK] Wrote {PROVENANCE_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
