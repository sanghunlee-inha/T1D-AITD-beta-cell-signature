#!/usr/bin/env python
# -*- coding: utf-8 -*-

r"""
T1D/AITD 4-GENE V3 — STAGE 1 AUDIT + SAFE EXTRACTION
======================================================

Purpose:
- Verify downloaded public-data files
- Compute independent SHA256 manifest
- List TAR members before extraction
- Safely extract GEO RAW tar archives
- Parse GEO family SOFT sample metadata
- Inventory extracted matrices/CEL/MTX/TSV files
- Do NOT run downstream statistics yet

Root:
.
"""

from __future__ import annotations
import argparse, csv, gzip, hashlib, os, re, tarfile, time
from pathlib import Path
from collections import defaultdict

DEFAULT_ROOT = Path.home() / "Desktop" / "26.09.12 T1D_AITD_4GENE_V3"
DATASETS = ["GSE273597", "GSE138198", "GSE190726"]

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

def sha256_file(path: Path, chunk=8*1024*1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def safe_extract_tar(tar_path: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    base = dest.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(base)):
                raise RuntimeError(f"Unsafe tar path blocked: {m.name}")
        tf.extractall(dest)
    return members

def list_tar(tar_path: Path):
    rows=[]
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            rows.append({
                "member": m.name,
                "size_bytes": m.size,
                "size_mb": round(m.size/1024**2, 4),
                "is_file": m.isfile(),
            })
    return rows

def write_tsv(rows, path, cols=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if cols is None:
        cols = list(rows[0].keys()) if rows else ["empty"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        if rows:
            w.writerows(rows)

def parse_soft_samples(path: Path):
    opener = gzip.open if path.name.endswith(".gz") else open
    samples=[]
    current=None
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line=line.rstrip("\n\r")
            if line.startswith("^SAMPLE = "):
                if current:
                    samples.append(current)
                current={
                    "gsm": line.split("=",1)[1].strip(),
                    "title":"",
                    "source_name":"",
                    "platform_id":"",
                    "characteristics":"",
                    "description":"",
                    "relation":"",
                }
                continue
            if current is None:
                continue
            if line.startswith("!Sample_title = "):
                current["title"]=line.split("=",1)[1].strip()
            elif line.startswith("!Sample_source_name_ch1 = "):
                current["source_name"]=line.split("=",1)[1].strip()
            elif line.startswith("!Sample_platform_id = "):
                current["platform_id"]=line.split("=",1)[1].strip()
            elif line.startswith("!Sample_characteristics_ch1 = "):
                val=line.split("=",1)[1].strip()
                current["characteristics"] += (" | " if current["characteristics"] else "") + val
            elif line.startswith("!Sample_description = "):
                val=line.split("=",1)[1].strip()
                current["description"] += (" | " if current["description"] else "") + val
            elif line.startswith("!Sample_relation = "):
                val=line.split("=",1)[1].strip()
                current["relation"] += (" | " if current["relation"] else "") + val
    if current:
        samples.append(current)
    return samples

def infer_gse273597_stage(row):
    txt = " ".join(str(row.get(k,"")) for k in ["title","source_name","characteristics","description"]).lower()
    if re.search(r"auto.?antibody|aab\+|aab positive", txt):
        return "AAB"
    if re.search(r"\bt1d\b|type 1 diabetes|type1 diabetes", txt):
        return "T1D"
    if re.search(r"non.?diabetic|control|healthy", txt):
        return "CONTROL"
    return ""

def infer_gse138198_group(row):
    txt = " ".join(str(row.get(k,"")) for k in ["title","source_name","characteristics","description"]).lower()
    title = str(row.get("title","")).lower()
    if "ptc w/ ht" in title or "ptc with ht" in title:
        return "PTC_WITH_HT"
    if "ptc w/o ht" in title or "ptc without ht" in title:
        return "PTC_WITHOUT_HT"
    if "mptc" in title:
        return "MPTC"
    if re.search(r"\bht\b|hashimoto", title):
        return "HT"
    if re.search(r"\btn\b|normal thyroid|normal histology", txt):
        return "NORMAL"
    return ""

def classify_file(p: Path):
    n=p.name.lower()
    ext="".join(p.suffixes).lower()
    if ".cel" in n:
        return "CEL"
    if n.endswith(".mtx") or ".mtx." in n:
        return "MTX"
    if "barcodes" in n:
        return "BARCODES"
    if "features" in n or "genes" in n:
        return "FEATURES"
    if n.endswith(".h5") or n.endswith(".h5ad"):
        return "HDF5"
    if n.endswith(".csv") or n.endswith(".csv.gz"):
        return "CSV"
    if n.endswith(".tsv") or n.endswith(".tsv.gz"):
        return "TSV"
    if n.endswith(".txt") or n.endswith(".txt.gz"):
        return "TXT"
    return ext or "OTHER"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--mode", choices=["audit","extract"], default="audit")
    args=ap.parse_args()

    root=Path(args.root)
    raw=root/"00_RAW_PUBLIC"
    audit=root/"99_AUDIT"
    audit.mkdir(parents=True, exist_ok=True)

    log(f"ROOT={root}")
    log(f"MODE={args.mode}")

    manifest=[]
    for p in sorted(raw.rglob("*")):
        if p.is_file():
            log(f"HASH {p.relative_to(root)}")
            manifest.append({
                "relative_path": str(p.relative_to(root)),
                "size_bytes": p.stat().st_size,
                "size_mb": round(p.stat().st_size/1024**2,4),
                "sha256": sha256_file(p),
            })
    write_tsv(manifest, audit/"STAGE1_FILE_SHA256.tsv",
              ["relative_path","size_bytes","size_mb","sha256"])

    all_tar_rows=[]
    for ds in DATASETS:
        dsdir=raw/ds
        for tar_path in dsdir.glob("*.tar"):
            log(f"LIST TAR {tar_path.name}")
            rows=list_tar(tar_path)
            for r in rows:
                r["dataset"]=ds
                r["tar_file"]=tar_path.name
            write_tsv(rows, audit/f"{ds}_TAR_MEMBERS.tsv",
                      ["dataset","tar_file","member","size_bytes","size_mb","is_file"])
            all_tar_rows.extend(rows)
    write_tsv(all_tar_rows, audit/"STAGE1_ALL_TAR_MEMBERS.tsv",
              ["dataset","tar_file","member","size_bytes","size_mb","is_file"])

    metadata_summary=[]
    for ds in DATASETS:
        soft=list((raw/ds).glob("*family.soft.gz"))
        if not soft:
            continue
        samples=parse_soft_samples(soft[0])
        if ds=="GSE273597":
            for r in samples:
                r["inferred_group"]=infer_gse273597_stage(r)
        elif ds=="GSE138198":
            for r in samples:
                r["inferred_group"]=infer_gse138198_group(r)
        else:
            for r in samples:
                r["inferred_group"]=""
        write_tsv(samples, audit/f"{ds}_SOFT_SAMPLES.tsv",
                  ["gsm","title","source_name","platform_id","inferred_group",
                   "characteristics","description","relation"])

        groups=defaultdict(int)
        for r in samples:
            groups[r["inferred_group"] or "UNRESOLVED"] += 1
        metadata_summary.append({
            "dataset":ds,
            "n_samples":len(samples),
            "groups":"; ".join(f"{k}={v}" for k,v in sorted(groups.items()))
        })

    write_tsv(metadata_summary, audit/"STAGE1_SOFT_METADATA_SUMMARY.tsv",
              ["dataset","n_samples","groups"])

    if args.mode=="extract":
        for ds in DATASETS:
            dsdir=raw/ds
            extdir=dsdir/"EXTRACTED"
            for tar_path in dsdir.glob("*.tar"):
                sentinel=extdir/(tar_path.name+".EXTRACT_COMPLETE")
                if sentinel.exists():
                    log(f"SKIP COMPLETE {ds} {tar_path.name}")
                    continue
                log(f"EXTRACT {ds} {tar_path.name} -> {extdir}")
                members=safe_extract_tar(tar_path, extdir)
                sentinel.write_text(
                    f"completed={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"tar={tar_path}\n"
                    f"members={len(members)}\n",
                    encoding="utf-8"
                )

    inv=[]
    for ds in DATASETS:
        extdir=raw/ds/"EXTRACTED"
        if not extdir.exists():
            continue
        for p in sorted(extdir.rglob("*")):
            if p.is_file() and not p.name.endswith(".EXTRACT_COMPLETE"):
                inv.append({
                    "dataset":ds,
                    "file_type":classify_file(p),
                    "relative_path":str(p.relative_to(root)),
                    "size_mb":round(p.stat().st_size/1024**2,4)
                })
    write_tsv(inv, audit/"STAGE1_EXTRACTED_INVENTORY.tsv",
              ["dataset","file_type","relative_path","size_mb"])

    with (audit/"STAGE1_AUDIT_SUMMARY.txt").open("w",encoding="utf-8") as f:
        f.write("T1D/AITD 4-GENE V3 STAGE 1 AUDIT\n")
        f.write("="*70+"\n")
        f.write(f"MODE={args.mode}\n")
        f.write(f"FILES_HASHED={len(manifest)}\n")
        f.write(f"TAR_MEMBERS_TOTAL={len(all_tar_rows)}\n")
        f.write(f"EXTRACTED_FILES={len(inv)}\n\n")
        for r in metadata_summary:
            f.write(f"{r['dataset']}: n={r['n_samples']} | {r['groups']}\n")
        f.write("\nIMPORTANT:\n")
        f.write("- No downstream AUC/signature analysis has been run.\n")
        f.write("- GSE138198 groups are preserved; PTC groups are not treated as normal controls.\n")
        f.write("- HRA001684 bulk-thyroid metadata/download remains a separate required step.\n")

    log("STAGE1_COMPLETE")
    log(f"SUMMARY={audit/'STAGE1_AUDIT_SUMMARY.txt'}")
    log(f"SOFT_SUMMARY={audit/'STAGE1_SOFT_METADATA_SUMMARY.tsv'}")
    log(f"TAR_MEMBERS={audit/'STAGE1_ALL_TAR_MEMBERS.tsv'}")
    log(f"EXTRACTED_INVENTORY={audit/'STAGE1_EXTRACTED_INVENTORY.tsv'}")

if __name__=="__main__":
    main()
