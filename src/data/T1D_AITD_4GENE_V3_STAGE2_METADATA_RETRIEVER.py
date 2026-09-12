#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests

ROOT_DEFAULT = Path.home() / "Desktop" / "26.09.12 T1D_AITD_4GENE_V3"

HRA_PAGE = "https://ngdc.cncb.ac.cn/gsa-human/browse/HRA001684"
HRA_BASE = "https://download.cncb.ac.cn/gsa-human/HRA001684/"
PANK_ID_LOOKUP = "https://data.pankbase.org/id-search?id=PKBDS5236MJJT"


def log(x):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {x}", flush=True)


def get(session, url, **kwargs):
    r = session.get(url, timeout=60, allow_redirects=True, **kwargs)
    r.raise_for_status()
    return r


def find_xlsx_links(html, base_url):
    hrefs = re.findall(r'href\s*=\s*["\']([^"\']+)["\']', html, flags=re.I)
    urls = []
    for h in hrefs:
        if ".xlsx" in h.lower():
            urls.append(urljoin(base_url, h))

    urls += [
        urljoin(HRA_BASE, "HRA001684.xlsx"),
        "https://ngdc.cncb.ac.cn/gsa-human/download?accession=HRA001684&file=HRA001684.xlsx",
    ]

    seen = set()
    dedup = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            dedup.append(u)
    return dedup


def looks_like_xlsx(content: bytes):
    return len(content) > 5000 and content[:2] == b"PK"


def download_hra_metadata(session, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)

    r = get(session, HRA_PAGE)
    html = r.text
    (dest_dir / "HRA001684_browse_page.html").write_text(
        html, encoding="utf-8", errors="ignore"
    )

    attempts = []
    for url in find_xlsx_links(html, HRA_PAGE):
        try:
            rr = session.get(url, timeout=60, allow_redirects=True)
            attempts.append(
                {
                    "url": url,
                    "final_url": rr.url,
                    "status": rr.status_code,
                    "content_type": rr.headers.get("Content-Type", ""),
                    "bytes": len(rr.content),
                }
            )
            if rr.ok and looks_like_xlsx(rr.content):
                out = dest_dir / "HRA001684.xlsx"
                out.write_bytes(rr.content)
                pd.DataFrame(attempts).to_csv(
                    dest_dir / "HRA001684_METADATA_DOWNLOAD_ATTEMPTS.tsv",
                    sep="\t",
                    index=False,
                )
                log(f"HRA metadata downloaded: {out} ({len(rr.content)} bytes)")
                return out
        except Exception as e:
            attempts.append(
                {
                    "url": url,
                    "final_url": "",
                    "status": "ERROR",
                    "content_type": "",
                    "bytes": 0,
                    "error": repr(e),
                }
            )

    pd.DataFrame(attempts).to_csv(
        dest_dir / "HRA001684_METADATA_DOWNLOAD_ATTEMPTS.tsv",
        sep="\t",
        index=False,
    )
    return None


def normalize_cols(cols):
    out = []
    for c in cols:
        s = str(c).strip()
        s = re.sub(r"\s+", " ", s)
        out.append(s)
    return out


def parse_hra_xlsx(xlsx: Path, dest_dir: Path):
    xl = pd.ExcelFile(xlsx)

    summary = []
    for sheet in xl.sheet_names:
        df = pd.read_excel(xlsx, sheet_name=sheet)
        df.columns = normalize_cols(df.columns)

        summary.append(
            {
                "sheet": sheet,
                "rows": len(df),
                "cols": len(df.columns),
                "columns": " | ".join(map(str, df.columns[:50])),
            }
        )

        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", sheet)[:80]
        df.to_csv(
            dest_dir / f"HRA001684_{safe}.tsv",
            sep="\t",
            index=False,
        )

    pd.DataFrame(summary).to_csv(
        dest_dir / "HRA001684_XLSX_SHEETS.tsv",
        sep="\t",
        index=False,
    )

    bulk_candidates = []
    for sheet in xl.sheet_names:
        df = pd.read_excel(xlsx, sheet_name=sheet)
        df.columns = normalize_cols(df.columns)
        if df.empty:
            continue

        text = df.astype(str).agg(" | ".join, axis=1).str.lower()

        mask = (
            text.str.contains("thyroid", na=False)
            & (
                text.str.contains("bulk", na=False)
                | text.str.contains("rna", na=False)
            )
        )

        mask |= text.str.contains(r"tc\d+.*thyroid", regex=True, na=False)

        if mask.any():
            q = df.loc[mask].copy()
            q.insert(0, "__sheet__", sheet)
            bulk_candidates.append(q)

    if bulk_candidates:
        bulk = pd.concat(bulk_candidates, ignore_index=True, sort=False)
        bulk.to_csv(
            dest_dir / "HRA001684_BULK_THYROID_CANDIDATES.tsv",
            sep="\t",
            index=False,
        )
        log(f"HRA bulk-thyroid candidate rows={len(bulk)}")
    else:
        log("HRA bulk-thyroid candidate rows=0")


def recurse_strings(obj, prefix="$"):
    rows = []

    if isinstance(obj, dict):
        for k, v in obj.items():
            rows.extend(recurse_strings(v, f"{prefix}.{k}"))

    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            rows.extend(recurse_strings(v, f"{prefix}[{i}]"))

    elif isinstance(obj, str):
        rows.append((prefix, obj))

    return rows


def pankbase_inventory(session, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)

    r = get(session, PANK_ID_LOOKUP)
    final_url = r.url

    (dest_dir / "PANKBASE_ID_LOOKUP_FINAL_URL.txt").write_text(
        final_url, encoding="utf-8"
    )
    (dest_dir / "PANKBASE_ANALYSISSET_PAGE.html").write_text(
        r.text, encoding="utf-8", errors="ignore"
    )

    log(f"PanKbase ID final URL: {final_url}")

    sep = "&" if "?" in final_url else "?"
    json_url = final_url + sep + "format=json"

    jr = get(session, json_url)
    j = jr.json()

    (dest_dir / "PKBDS5236MJJT.json").write_text(
        json.dumps(j, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    strings = recurse_strings(j)

    rows = []
    for path, val in strings:
        low = val.lower()

        if any(
            x in low
            for x in [
                ".tsv",
                ".csv",
                ".xlsx",
                ".txt",
                ".json",
                ".gz",
                ".rds",
                ".h5",
                ".h5ad",
                "http://",
                "https://",
                "s3://",
                "pkbf",
                "file",
            ]
        ):
            rows.append({"json_path": path, "value": val})

    if rows:
        pd.DataFrame(rows).drop_duplicates().to_csv(
            dest_dir / "PKBDS5236MJJT_FILE_LINK_INVENTORY.tsv",
            sep="\t",
            index=False,
        )
    else:
        pd.DataFrame(columns=["json_path", "value"]).to_csv(
            dest_dir / "PKBDS5236MJJT_FILE_LINK_INVENTORY.tsv",
            sep="\t",
            index=False,
        )

    log(f"PanKbase file/link strings found={len(rows)}")

    report_url = (
        "https://data.pankbase.org/multireport/"
        "?type=HumanDonor&collections=HPAP"
    )
    rr = get(session, report_url)

    (dest_dir / "PANKBASE_HPAP_HUMANDONOR_REPORT.html").write_text(
        rr.text, encoding="utf-8", errors="ignore"
    )

    log("PanKbase HPAP HumanDonor report HTML saved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    args = ap.parse_args()

    root = Path(args.root)
    out = root / "02_METADATA"
    hra = out / "HRA001684"
    pank = out / "HPAP_PanKbase"

    hra.mkdir(parents=True, exist_ok=True)
    pank.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 "
                "T1D-AITD-V3-reproducibility-audit"
            )
        }
    )

    log("STAGE2A HRA001684 metadata retrieval")

    try:
        xlsx = download_hra_metadata(session, hra)
        if xlsx:
            parse_hra_xlsx(xlsx, hra)
        else:
            log(
                "HRA001684.xlsx automatic download failed; "
                "see attempts TSV."
            )
    except Exception as e:
        (hra / "HRA001684_ERROR.txt").write_text(
            repr(e), encoding="utf-8"
        )
        log(f"HRA metadata retrieval failed: {e!r}")

    log("STAGE2B PanKbase donor-metadata resource inventory")

    try:
        pankbase_inventory(session, pank)
    except Exception as e:
        (pank / "PANKBASE_ERROR.txt").write_text(
            repr(e), encoding="utf-8"
        )
        log(f"PanKbase inventory failed: {e!r}")

    log("STAGE2_METADATA_COMPLETE")
    log(f"HRA_DIR={hra}")
    log(f"PANKBASE_DIR={pank}")


if __name__ == "__main__":
    main()
