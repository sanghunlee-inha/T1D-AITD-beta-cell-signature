#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import os
import re, json, hashlib, sys
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("T1D_AITD_ROOT", Path.cwd())).resolve()
MANIFEST = ROOT / "04_V3_PRIMARY71_LOCKED_PANEL" / "01_PRIMARY71_MANIFEST.tsv"
HPAP = ROOT / "03_PSEUDOBULK" / "HPAP_BETA_HISTORICAL" / "03_HPAP_BETA_NONZERO_RAW_COUNTS.tsv.gz"
NPOD = ROOT / "03_PSEUDOBULK" / "GSE273597_NPOD_BETA" / "02_PRIMARY_CELLTYPES_BETA_SINGLOME_RAW_COUNTS.tsv.gz"
OUT = ROOT / "11_V3_FIG2_71DONOR_INPUT"
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED = {"N":71, "CONTROL":38, "AAB":19, "T1D":14, "HPAP":45, "NPOD":26}

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def norm_group(x):
    s = str(x).strip().upper().replace("+","").replace("-","_").replace(" ","_")
    if s in {"CONTROL","CTRL","ND","HEALTHY","NON_DIABETIC","NONDIABETIC"}: return "CONTROL"
    if s in {"AAB","AAB_POS","AAB_POSITIVE","AUTOANTIBODY_POSITIVE"}: return "AAB"
    if s in {"T1D","TYPE1_DIABETES","TYPE_1_DIABETES","TYPE1DIABETES","LONG_T1D","LONGT1D"}: return "T1D"
    return s

def norm_source(x):
    s = str(x).strip().upper()
    if "HPAP" in s or "PANK" in s: return "HPAP"
    if "NPOD" in s or "273597" in s: return "NPOD"
    return s

def nkey(x):
    if pd.isna(x): return ""
    return re.sub(r"[^A-Z0-9]", "", str(x).upper())

def aliases(x):
    x = nkey(x)
    if not x: return set()
    a = {x}
    for p in ["HPAP","NPOD","DONOR","SUBJECT","SAMPLE","LIBRARY"]:
        if x.startswith(p) and len(x) > len(p):
            a.add(x[len(p):])
    m = re.search(r"(\d+)$", x)
    if m:
        z = m.group(1)
        a.add(z)
        try: a.add(str(int(z)))
        except: pass
    return {q for q in a if q}

def pick_col(df, names, required=True):
    low = {str(c).lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low: return low[n.lower()]
    for c in df.columns:
        cl = str(c).lower()
        if any(n.lower() in cl for n in names): return c
    if required:
        raise RuntimeError(f"Cannot resolve column from {names}; columns={list(df.columns)}")
    return None

def read_gene_by_sample(path):
    d = pd.read_csv(path, sep="\t", compression="infer", low_memory=False)
    print(f"READ={path.name} shape={d.shape}", flush=True)

    if d.shape[0] > d.shape[1]:
        gene_col = d.columns[0]
        genes = d[gene_col].astype(str).str.strip()
        x = d.iloc[:,1:].apply(pd.to_numeric, errors="coerce")
        x.index = genes
        x = x.loc[~x.index.duplicated(keep="first")].T
    else:
        sample_col = d.columns[0]
        x = d.set_index(sample_col).apply(pd.to_numeric, errors="coerce")

    x.index = x.index.astype(str)
    x.columns = [str(c).strip().upper() for c in x.columns]
    if pd.Index(x.columns).duplicated().any():
        x = x.T.groupby(level=0).sum().T
    if x.shape[0] < 2 or x.shape[1] < 100:
        raise RuntimeError(f"Unexpected pseudobulk shape after orientation: {path} -> {x.shape}")
    return x.fillna(0.0)

def map_manifest_to_matrix(sub, mat, donor_col):
    idcols = [c for c in sub.columns if re.search(r"donor|sample|library|subject|gsm|id|mm|hpap|npod", str(c), re.I)]
    if not idcols: idcols = list(sub.columns)

    sample_alias = {s: aliases(s) for s in mat.index}
    rows, used = [], set()

    for _, r in sub.iterrows():
        ra = set()
        for c in idcols:
            ra |= aliases(r[c])

        hits = [s for s, aa in sample_alias.items() if aa & ra]

        if len(hits) > 1:
            rv = {nkey(r[c]) for c in idcols if nkey(r[c])}
            exact = [s for s in hits if nkey(s) in rv]
            if len(exact) == 1:
                hits = exact

        if len(hits) != 1:
            raise RuntimeError(f"FAIL_CLOSED donor={r[donor_col]} matched matrix samples={hits}")

        s = hits[0]
        if s in used:
            raise RuntimeError(f"Matrix sample reused: {s}")
        used.add(s)
        rows.append((str(r[donor_col]), s))
    return rows

def extract(mat, mappings):
    samples = [s for _, s in mappings]
    donors = [d for d, _ in mappings]
    z = mat.loc[samples].copy()
    z.index = donors
    lib = z.sum(axis=1)
    if (lib <= 0).any():
        raise RuntimeError("Zero-library donor(s): " + ",".join(lib.index[lib <= 0].astype(str)))
    return np.log2(z.div(lib, axis=0) * 1e6 + 1.0)

def main():
    print("="*100)
    print("BUILD PRIMARY71 GENE MATRIX")
    print("="*100)

    for p in [MANIFEST, HPAP, NPOD]:
        if not p.exists():
            raise FileNotFoundError(p)

    m = pd.read_csv(MANIFEST, sep="\t", dtype=str)
    donor_col = pick_col(m, ["donor_id","donor","subject_id","subject"])
    group_col = pick_col(m, ["group","disease_group","condition","phenotype"])
    source_col = pick_col(m, ["source","dataset","cohort","study"])

    m[donor_col] = m[donor_col].astype(str)
    m[group_col] = m[group_col].map(norm_group)
    m[source_col] = m[source_col].map(norm_source)

    if m[donor_col].duplicated().any():
        raise RuntimeError("Duplicate donor IDs in PRIMARY71 manifest")

    m = m[m[group_col].isin(["CONTROL","AAB","T1D"])].copy()

    print("MANIFEST_N =", len(m))
    print("GROUP_COUNTS =", m[group_col].value_counts().to_dict())
    print("SOURCE_COUNTS =", m[source_col].value_counts().to_dict())

    if len(m) != EXPECTED["N"]:
        raise RuntimeError(f"Expected 71 donors, got {len(m)}")

    gc = m[group_col].value_counts().to_dict()
    for g in ["CONTROL","AAB","T1D"]:
        if gc.get(g,0) != EXPECTED[g]:
            raise RuntimeError(f"{g}: expected {EXPECTED[g]}, got {gc.get(g,0)}")

    hc = int((m[source_col] == "HPAP").sum())
    nc = int((m[source_col] == "NPOD").sum())
    if (hc,nc) != (45,26):
        raise RuntimeError(f"Expected HPAP45/NPOD26; got HPAP={hc}, NPOD={nc}")

    hp = read_gene_by_sample(HPAP)
    npd = read_gene_by_sample(NPOD)
    print("HPAP_MATRIX =", hp.shape)
    print("NPOD_MATRIX =", npd.shape)

    mh = m[m[source_col] == "HPAP"].copy()
    mn = m[m[source_col] == "NPOD"].copy()
    map_h = map_manifest_to_matrix(mh, hp, donor_col)
    map_n = map_manifest_to_matrix(mn, npd, donor_col)
    print("HPAP_MATCHED =", len(map_h))
    print("NPOD_MATCHED =", len(map_n))

    hp_norm = extract(hp, map_h)
    np_norm = extract(npd, map_n)

    common = sorted(set(hp_norm.columns) & set(np_norm.columns))
    print("COMMON_GENES =", len(common))
    if len(common) < 20000:
        raise RuntimeError(f"Too few common genes: {len(common)}")

    expr = pd.concat([hp_norm[common], np_norm[common]], axis=0)
    if expr.index.duplicated().any():
        raise RuntimeError("Duplicate donor after source merge")

    expr = expr.loc[m[donor_col].astype(str).tolist()]
    meta = pd.DataFrame({
        "donor_id": m[donor_col].astype(str).values,
        "group": m[group_col].values,
        "source": m[source_col].values,
    })

    out = pd.concat([meta.reset_index(drop=True), expr.reset_index(drop=True)], axis=1)
    out_file = OUT / "PRIMARY71_GENE_MATRIX_CPM_LOG2.tsv.gz"
    out.to_csv(out_file, sep="\t", index=False, compression="gzip")

    mapping_rows = (
        [{"source":"HPAP","donor_id":d,"matrix_sample":s} for d,s in map_h] +
        [{"source":"NPOD","donor_id":d,"matrix_sample":s} for d,s in map_n]
    )
    pd.DataFrame(mapping_rows).to_csv(OUT / "DONOR_SAMPLE_MAPPING.tsv", sep="\t", index=False)

    audit = {
        "status":"PASS",
        "n_donors":int(len(out)),
        "group_counts":meta.group.value_counts().to_dict(),
        "source_counts":meta.source.value_counts().to_dict(),
        "n_common_genes":int(len(common)),
        "normalization":"source raw donor pseudobulk -> per-donor CPM -> log2(CPM+1)",
        "manifest":str(MANIFEST),
        "manifest_sha256":sha256(MANIFEST),
        "hpap_raw":str(HPAP),
        "hpap_sha256":sha256(HPAP),
        "npod_raw":str(NPOD),
        "npod_sha256":sha256(NPOD),
        "output":str(out_file),
        "output_sha256":sha256(out_file),
        "fail_closed":True
    }
    with open(OUT / "PRIMARY71_GENE_MATRIX_AUDIT.json","w",encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("="*100)
    print("BUILD_STATUS=PASS")
    print("N_DONORS =", len(out))
    print("GROUP_COUNTS =", meta.group.value_counts().to_dict())
    print("SOURCE_COUNTS =", meta.source.value_counts().to_dict())
    print("COMMON_GENES =", len(common))
    print("OUTPUT =", out_file)
    print("="*100)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("BUILD_STATUS=FAIL", file=sys.stderr)
        raise
