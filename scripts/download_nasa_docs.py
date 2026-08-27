"""
NASA/ISS public document downloader.

Downloads a curated set of publicly available NASA documents to data/raw/.
Skips files that already exist (safe to re-run).

Usage:
    python scripts/download_nasa_docs.py

Your teammate can add more documents to the DOCUMENTS list at the bottom of
this file — no other changes are needed. Each entry is a dict with:
    title:    Human-readable name used for logging
    url:      Direct URL to the PDF
    filename: What to save it as in data/raw/

If a URL returns 404, the script logs a warning and continues — it will NOT
crash the entire download. Check https://ntrs.nasa.gov for updated URLs.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

DATA_RAW = Path(__file__).parent.parent / "data" / "raw"


# ── Document catalogue ────────────────────────────────────────────────────────
# Add your teammate's documents here. Each entry needs title, url, filename.
# Confirmed publicly available from NASA as of 2026-08.
#
# If a URL stops working, find the replacement at:
#   https://ntrs.nasa.gov  (search by document title)
#   https://www.nasa.gov/technical-reports-server

DOCUMENTS: list[dict] = [
    {
        "title": "NASA-STD-3001 Vol. 2 Rev E — Human Factors, Habitability, and Environmental Health",
        "url": "https://ntrs.nasa.gov/api/citations/20250004555/downloads/NASA-STD-3001%20Vol%202%20Rev%20E%20FINAL_05022025.pdf",
        "filename": "nasa_std_3001_vol2_rev_e.pdf",
    },
    {
        "title": "Human System Risk Management for Space Flight",
        "url": "https://ntrs.nasa.gov/api/citations/20150004600/downloads/20150004600.pdf",
        "filename": "human_system_risk_management.pdf",
    },
    {
        "title": "Overview of Carbon Dioxide Control Issues During ISS/Space Shuttle Operations",
        "url": "https://ntrs.nasa.gov/api/citations/20100021976/downloads/20100021976.pdf",
        "filename": "iss_co2_control_issues.pdf",
    },
    {
        "title": "Human Integration Design Processes (HIDP)",
        "url": "https://ntrs.nasa.gov/api/citations/20140009559/downloads/20140009559.pdf",
        "filename": "hidp_human_integration_design.pdf",
    },
    # ── Your teammate can add more documents below this line ──────────────────
    # Each entry needs: title, url, filename
    # Find documents at: https://ntrs.nasa.gov
]


def download_document(doc: dict, dest_dir: Path) -> bool:
    """Download a single document. Returns True on success, False on failure."""
    dest = dest_dir / doc["filename"]

    if dest.exists():
        logger.info("SKIP  %s (already downloaded)", doc["filename"])
        return True

    logger.info("GET   %s", doc["title"])
    logger.info("      %s", doc["url"])

    try:
        response = requests.get(doc["url"], timeout=60, stream=True)
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        logger.warning("FAIL  %s — HTTP %s", doc["filename"], exc.response.status_code)
        logger.warning("      Try searching https://ntrs.nasa.gov for an updated URL.")
        return False
    except requests.exceptions.RequestException as exc:
        logger.warning("FAIL  %s — %s", doc["filename"], exc)
        return False

    # Stream to disk to handle large PDFs without loading into memory
    dest_dir.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    size_kb = dest.stat().st_size // 1024
    logger.info("DONE  %s  (%d KB)", doc["filename"], size_kb)
    return True


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %d NASA documents to %s", len(DOCUMENTS), DATA_RAW)

    succeeded, failed = 0, 0
    for doc in DOCUMENTS:
        if download_document(doc, DATA_RAW):
            succeeded += 1
        else:
            failed += 1

    logger.info("Done. %d succeeded, %d failed.", succeeded, failed)
    if failed:
        logger.warning(
            "%d document(s) could not be downloaded. "
            "Manually place PDFs in data/raw/ and run scripts/ingest.py.",
            failed,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
