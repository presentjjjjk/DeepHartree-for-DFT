#!/usr/bin/env python3
"""
download_qm_dataset.py

Downloader for molecular dataset raw files used for PySCF/LCAO density
pretraining.

Default dataset: QM9.

Supported names:
    qm9
    qmugs          # direct raw QMugs download from ETH libdrive
    qmugs_openqdc  # optional OpenQDC backend
    vqm24
    oe62
    tmqm
    paton_radical
    all

Examples:
    python download_qm_dataset.py
    python download_qm_dataset.py --dataset tmqm
    python download_qm_dataset.py --dataset qmugs
    python download_qm_dataset.py --dataset qmugs_openqdc --install-openqdc --pip-user
    python download_qm_dataset.py --dataset all --install-openqdc --pip-user

Important:
    QMugs is downloaded directly from the official ETH libdrive links
    (summary.csv and structures.tar.gz). This avoids OpenQDC availability
    errors on some installations. If you explicitly want OpenQDC, use:
        python download_qm_dataset.py --dataset qmugs_openqdc --install-openqdc --pip-user
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests


# ---------------------------------------------------------------------------
# User-editable default.
# Change this line if you want a permanent default other than QM9.
# ---------------------------------------------------------------------------
DATASET_NAME = "qm9"


DIRECT_SINGLE_FILES: Dict[str, Dict[str, str]] = {
    "qm9": {
        "filename": "dsgdb9nsd.xyz.tar.bz2",
        "url": "https://ndownloader.figshare.com/files/3195389",
        "note": "QM9 / GDB-9 archive.",
    },
    "vqm24": {
        "filename": "DFT_uniques.npz",
        "url": "https://zenodo.org/records/15442257/files/DFT_uniques.npz?download=1",
        "note": "VQM24 single-conformer constitutional-isomer subset.",
    },
    "oe62": {
        "filename": "OE62_mediatum_download.zip",
        "url": "https://dataserv.ub.tum.de/index.php/s/m1507656/download",
        "note": "OE62 mediaTUM public-share archive.",
    },
}


DIRECT_MULTI_FILES: Dict[str, List[Dict[str, str]]] = {
    # Official QMugs raw files from ETH libdrive, as listed in the OpenQDC
    # QMugs dataset wrapper: summary.csv + structures.tar.gz.
    "qmugs": [
        {
            "filename": "summary.csv",
            "url": "https://libdrive.ethz.ch/index.php/s/X5vOBNSITAG5vzM/download?path=%2F&files=summary.csv",
        },
        {
            "filename": "structures.tar.gz",
            "url": "https://libdrive.ethz.ch/index.php/s/X5vOBNSITAG5vzM/download?path=%2F&files=structures.tar.gz",
        },
    ],

    # tmQM 2024 release from uiocompcat/tmQM.
    # The earlier script used archive refs/heads/main, but the repository's
    # branch is master, not main. Direct raw file download is more robust and
    # avoids downloading unrelated git history.
    "tmqm": [
        {
            "filename": "tmQM_X1.xyz.gz",
            "url": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_X1.xyz.gz",
        },
        {
            "filename": "tmQM_X2.xyz.gz",
            "url": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_X2.xyz.gz",
        },
        {
            "filename": "tmQM_X3.xyz.gz",
            "url": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_X3.xyz.gz",
        },
        {
            "filename": "tmQM_y.csv",
            "url": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_y.csv",
        },
    ],
}


OPENQDC_DATASETS: Dict[str, str] = {
    "qmugs_openqdc": "QMugs",
}


FIGSHARE_COLLECTIONS: Dict[str, Dict[str, str]] = {
    "paton_radical": {
        "collection_id": "4944855",
        "note": "Paton/St John organic radicals and closed-shell parents.",
    }
}


ALIASES = {
    "paton": "paton_radical",
    "radical": "paton_radical",
    "radicals": "paton_radical",
    "paton_radicals": "paton_radical",
    "q-mugs": "qmugs",
    "qmug": "qmugs",
    "qmugs_open": "qmugs_openqdc",
    "qmugs-op": "qmugs_openqdc",
    "vqm": "vqm24",
    "oe": "oe62",
    "tm": "tmqm",
}


def normalize_name(name: str) -> str:
    key = name.strip().lower().replace("-", "_")
    return ALIASES.get(key, key)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def human_size(n: Optional[int]) -> str:
    if n is None:
        return "unknown"
    size = float(n)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PB"


def request_with_retries(method: str, url: str, *, retries: int = 5, **kwargs) -> requests.Response:
    last_exc = None
    for i in range(retries):
        try:
            resp = requests.request(method, url, timeout=60, **kwargs)
            if resp.status_code in {429, 500, 502, 503, 504}:
                raise requests.HTTPError(f"temporary HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            wait = 2 ** i
            print(f"[warn] request failed: {exc}; retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Failed after {retries} retries: {url}") from last_exc


def stream_download(url: str, dest: Path, *, resume: bool = True, chunk_size: int = 1024 * 1024) -> None:
    ensure_dir(dest.parent)

    headers = {}
    mode = "wb"
    existing = 0
    if resume and dest.exists():
        existing = dest.stat().st_size
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"

    with requests.get(url, stream=True, headers=headers, timeout=60, allow_redirects=True) as r:
        if r.status_code == 200 and existing > 0:
            print(f"[info] server ignored resume; restarting {dest.name}")
            mode = "wb"
            existing = 0
        elif r.status_code not in (200, 206):
            r.raise_for_status()

        total_header = r.headers.get("Content-Length")
        if total_header and r.status_code == 206:
            total = int(total_header) + existing
        elif total_header:
            total = int(total_header)
        else:
            total = None

        print(f"[download] {url}")
        print(f"[target]   {dest}")
        print(f"[size]     {human_size(total)}")

        downloaded = existing
        t0 = time.time()
        with open(dest, mode) as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100.0 * downloaded / total
                    elapsed = max(time.time() - t0, 1e-6)
                    rate = downloaded / elapsed
                    print(
                        f"\r  {pct:6.2f}%  {human_size(downloaded)} / {human_size(total)}"
                        f"  {human_size(int(rate))}/s",
                        end="",
                        flush=True,
                    )
        print("\n[done]")


def maybe_extract(archive: Path, outdir: Path) -> None:
    suffixes = "".join(archive.suffixes).lower()
    extract_dir = outdir / "extracted"
    ensure_dir(extract_dir)

    if suffixes.endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2")):
        print(f"[extract] {archive} -> {extract_dir}")
        shutil.unpack_archive(str(archive), str(extract_dir))
    else:
        print(f"[skip] no built-in extractor for {archive.name}")


def write_manifest(outdir: Path, dataset: str, meta: dict) -> None:
    ensure_dir(outdir)
    manifest = outdir / "download_manifest.json"
    payload = {
        "dataset": dataset,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        **meta,
    }
    manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] {manifest}")


def download_single_file(dataset: str, out_root: Path, *, extract: bool, vqm24_file: str) -> None:
    cfg = DIRECT_SINGLE_FILES[dataset].copy()

    if dataset == "vqm24":
        cfg["filename"] = vqm24_file
        cfg["url"] = f"https://zenodo.org/records/15442257/files/{vqm24_file}?download=1"

    outdir = out_root / dataset / "raw"
    ensure_dir(outdir)
    dest = outdir / cfg["filename"]

    stream_download(cfg["url"], dest)

    if extract:
        maybe_extract(dest, out_root / dataset)

    write_manifest(out_root / dataset, dataset, {
        "backend": "direct_single_file",
        "url": cfg["url"],
        "filename": cfg["filename"],
        "note": cfg.get("note", ""),
    })


def download_multi_file(dataset: str, out_root: Path, *, extract: bool) -> None:
    files = DIRECT_MULTI_FILES[dataset]
    outdir = out_root / dataset / "raw"
    ensure_dir(outdir)
    downloaded = []

    for f in files:
        dest = outdir / f["filename"]
        stream_download(f["url"], dest)
        downloaded.append(f)

        if extract:
            try:
                maybe_extract(dest, out_root / dataset)
            except Exception as exc:
                print(f"[warn] extraction failed for {dest.name}: {exc}")

    write_manifest(out_root / dataset, dataset, {
        "backend": "direct_multi_file",
        "files": downloaded,
    })


def pip_install(package: str, *, user: bool = False) -> None:
    cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir"]
    if user:
        cmd.append("--user")
    cmd.append(package)
    print("[pip]", " ".join(cmd))
    subprocess.check_call(cmd)


def download_openqdc(dataset: str, out_root: Path, *, install_openqdc: bool, pip_user: bool) -> None:
    class_name = OPENQDC_DATASETS[dataset]

    dataset_dir = out_root / dataset
    cache_dir = dataset_dir / "openqdc_cache"
    ensure_dir(cache_dir)

    # These environment variables cover common cache conventions. OpenQDC may
    # still use its own defaults depending on its version, but these help keep
    # the cache local.
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
    os.environ.setdefault("OPENQDC_DATA_DIR", str(cache_dir))
    os.environ.setdefault("OPENQDC_CACHE_DIR", str(cache_dir))
    os.environ.setdefault("OPENQDC_ROOT", str(cache_dir))

    try:
        importlib.import_module("openqdc")
    except ImportError:
        if not install_openqdc:
            raise SystemExit(
                "OpenQDC is required for QMugs.\n"
                "Install it first:\n"
                "  python -m pip install --no-cache-dir --user openqdc\n"
                "Then rerun:\n"
                "  python download_qm_dataset.py --dataset qmugs\n"
                "Or try automatic install:\n"
                "  python download_qm_dataset.py --dataset qmugs --install-openqdc --pip-user"
            )

        try:
            pip_install("openqdc", user=pip_user)
        except subprocess.CalledProcessError:
            if not pip_user:
                print("[warn] normal pip install failed; trying --user install")
                pip_install("openqdc", user=True)
            else:
                raise

        importlib.import_module("openqdc")

    mod = importlib.import_module("openqdc.datasets")
    cls = getattr(mod, class_name)

    print(f"[openqdc] instantiating {class_name}(); download/cache may take a while")
    ds = cls()
    try:
        n = len(ds)
    except Exception:
        n = None

    write_manifest(dataset_dir, dataset, {
        "backend": "openqdc",
        "openqdc_class": class_name,
        "cache_dir_requested": str(cache_dir),
        "n_items_if_available": n,
        "note": "Use OpenQDC API to read/export geometries.",
    })


def figshare_collection_articles(collection_id: str) -> List[dict]:
    all_articles: List[dict] = []
    page = 1
    while True:
        url = (
            f"https://api.figshare.com/v2/collections/{collection_id}/articles"
            f"?page={page}&page_size=100"
        )
        resp = request_with_retries("GET", url)
        batch = resp.json()
        if not batch:
            break
        all_articles.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return all_articles


def figshare_article_files(article_id: int) -> List[dict]:
    url = f"https://api.figshare.com/v2/articles/{article_id}"
    resp = request_with_retries("GET", url)
    article = resp.json()
    return article.get("files", [])


def download_figshare_collection(dataset: str, out_root: Path, *, pattern: str, extract: bool) -> None:
    collection_id = FIGSHARE_COLLECTIONS[dataset]["collection_id"]
    outdir = out_root / dataset / "raw"
    ensure_dir(outdir)

    print(f"[figshare] collection {collection_id}")
    articles = figshare_collection_articles(collection_id)
    print(f"[figshare] found {len(articles)} articles")

    regex = re.compile(pattern, re.IGNORECASE) if pattern else None
    downloaded = []

    for art in articles:
        article_id = art.get("id")
        if article_id is None:
            continue
        files = figshare_article_files(article_id)
        for f in files:
            name = f.get("name") or f"figshare_file_{f.get('id')}"
            if regex and not regex.search(name):
                continue
            url = f.get("download_url")
            if not url:
                continue

            dest = outdir / f"{article_id}_{name}"
            stream_download(url, dest)
            downloaded.append({
                "article_id": article_id,
                "name": name,
                "url": url,
                "size": f.get("size"),
            })

            if extract:
                try:
                    maybe_extract(dest, out_root / dataset)
                except Exception as exc:
                    print(f"[warn] extraction failed for {dest.name}: {exc}")

    if not downloaded:
        print("[warn] no files downloaded. Try --figshare-pattern \"\" to download all files.")

    write_manifest(out_root / dataset, dataset, {
        "backend": "figshare_collection",
        "collection_id": collection_id,
        "pattern": pattern,
        "files": downloaded,
    })


def download_one(dataset: str, out_root: Path, args: argparse.Namespace) -> None:
    dataset = normalize_name(dataset)

    if dataset in DIRECT_SINGLE_FILES:
        download_single_file(dataset, out_root, extract=args.extract, vqm24_file=args.vqm24_file)
    elif dataset in DIRECT_MULTI_FILES:
        download_multi_file(dataset, out_root, extract=args.extract)
    elif dataset in OPENQDC_DATASETS:
        download_openqdc(
            dataset,
            out_root,
            install_openqdc=args.install_openqdc,
            pip_user=args.pip_user,
        )
    elif dataset in FIGSHARE_COLLECTIONS:
        download_figshare_collection(
            dataset,
            out_root,
            pattern=args.figshare_pattern,
            extract=args.extract,
        )
    else:
        valid = sorted(
            set(DIRECT_SINGLE_FILES)
            | set(DIRECT_MULTI_FILES)
            | set(OPENQDC_DATASETS)
            | set(FIGSHARE_COLLECTIONS)
            | {"all"}
        )
        raise SystemExit(f"Unknown dataset '{dataset}'. Valid choices: {valid}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download molecular dataset archives into the current directory.")
    parser.add_argument(
        "--dataset",
        "-d",
        default=DATASET_NAME,
        help="Dataset name: qm9, qmugs, qmugs_openqdc, vqm24, oe62, tmqm, paton_radical, or all. Default: qm9.",
    )
    parser.add_argument("--out", default=".", help="Output root directory. Default: current directory.")
    parser.add_argument("--extract", action="store_true", help="Extract archives after download when possible.")
    parser.add_argument("--install-openqdc", action="store_true", help="Install openqdc automatically if needed.")
    parser.add_argument(
        "--pip-user",
        action="store_true",
        help="When installing OpenQDC, use pip install --user. Useful on Windows/Conda permission errors.",
    )
    parser.add_argument(
        "--vqm24-file",
        default="DFT_uniques.npz",
        choices=["DFT_uniques.npz", "DFT_all.npz", "DFT_saddles.npz", "DMC.npz"],
        help="Which VQM24 file to download. Default is DFT_uniques.npz.",
    )
    parser.add_argument(
        "--figshare-pattern",
        default=r"\.sdf(\.gz)?$",
        help=(
            "Regex filter for Figshare collection files. Default downloads SDF/SDF.GZ only. "
            "Use an empty string '' to download all files."
        ),
    )

    args = parser.parse_args()
    out_root = Path(args.out).resolve()
    ensure_dir(out_root)

    dataset = normalize_name(args.dataset)
    if dataset == "all":
        names = ["qm9", "qmugs", "vqm24", "oe62", "tmqm", "paton_radical"]
        for name in names:
            print("\n" + "=" * 80)
            print(f"[dataset] {name}")
            print("=" * 80)
            download_one(name, out_root, args)
    else:
        download_one(dataset, out_root, args)


if __name__ == "__main__":
    main()
