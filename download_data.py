"""Download GEO source files and verify their recorded SHA-256 checksums."""

import concurrent.futures
from datetime import date
from functools import partial
import hashlib
import json
from pathlib import Path
import time
import urllib.request

D = Path(__file__).resolve().parent / "data"
URLS = {
    "GSE193581_celltype_annotation.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193581/suppl/GSE193581_celltype_annotation.txt.gz",
    "GSE193581_RAW.tar": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193581/suppl/GSE193581_RAW.tar",
    "GSE193581_family.soft.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193581/soft/GSE193581_family.soft.gz",
    "GSE33630_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE33nnn/GSE33630/matrix/GSE33630_series_matrix.txt.gz",
    "GSE65144_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE65nnn/GSE65144/matrix/GSE65144_series_matrix.txt.gz",
    "GPL570.annot.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz",
    "GSE76039_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE76nnn/GSE76039/matrix/GSE76039_series_matrix.txt.gz",
}


def fetch(item, prior, directory):
    """Verify a cached file or download and verify it before renaming."""
    name, url = item
    path = directory / name
    temporary = directory / (name + ".part")
    start = time.time()
    downloaded = not path.exists()
    previous = prior.get(name, {})
    try:
        if downloaded:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Academic secondary analysis; public GEO data"},
            )
            with urllib.request.urlopen(
                request, timeout=60
            ) as response, temporary.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
        candidate = temporary if downloaded else path
        with candidate.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        expected = previous.get("sha256")
        if expected and digest != expected:
            raise ValueError(
                f"SHA-256 mismatch: expected {expected}, received {digest}"
            )
        if downloaded:
            temporary.replace(path)
        original_date = previous.get("download_date") if expected == digest else None
        result = {
            "name": name,
            "url": url,
            "download_date": date.today().isoformat() if downloaded else original_date,
            "verified_date": date.today().isoformat(),
            "bytes": path.stat().st_size,
            "sha256": digest,
        }
        print(name, result["bytes"], round(time.time() - start, 1), flush=True)
        return result
    except Exception as error:
        if downloaded:
            temporary.unlink(missing_ok=True)
        print(name, str(error), flush=True)
        return {"name": name, "url": url, "error": str(error)}


def main():
    """Preserve the checksum manifest if any download or verification fails."""
    D.mkdir(exist_ok=True)
    manifest = D / "download_manifest.json"
    prior = (
        {
            record["name"]: record
            for record in json.loads(manifest.read_text(encoding="utf-8"))
        }
        if manifest.exists()
        else {}
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        results = list(
            executor.map(partial(fetch, prior=prior, directory=D), URLS.items())
        )
    (D / "download_report.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    if any("error" in item for item in results):
        raise SystemExit(
            "At least one source failed download or checksum verification; "
            "see data/download_report.json. The checksum manifest was not changed."
        )
    temporary_manifest = D / "download_manifest.json.part"
    temporary_manifest.write_text(json.dumps(results, indent=2), encoding="utf-8")
    temporary_manifest.replace(manifest)


if __name__ == "__main__":
    main()
