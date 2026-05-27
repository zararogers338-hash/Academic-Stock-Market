# data_parser.py
from __future__ import annotations

import io
import os
import re
import json
import zipfile
import tempfile
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import docx
except ImportError:
    docx = None

STD_COLS = ["date", "p", "c", "r", "e", "g", "n_new", "x", "d"]
EPS = 1e-6

RE_WOS_PY = re.compile(r"^\s*PY\s+(\d{4})\s*$", re.IGNORECASE)
RE_BIB_YEAR = re.compile(r"year\s*=\s*[{\"](\d{4})[}\"]", re.IGNORECASE)
RE_GENERIC_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")

DATE_PATTERNS = [
    r"\b(19\d{2}|20\d{2})[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])\b",
    r"\b(19\d{2}|20\d{2})[-/](0[1-9]|1[0-2])\b",
    r"\b(19\d{2}|20\d{2})\b",
]

@dataclass
class ParseResult:
    df: Optional[pd.DataFrame]
    mode: Optional[str]
    msg: str
    source: str

def extract_text_lines_from_bytes(name: str, raw: bytes) -> List[str]:
    ext = os.path.splitext(name)[1].lower()
    if ext == ".pdf":
        return _extract_pdf_lines(raw)
    if ext == ".docx":
        return _extract_docx_lines(raw)
    try:
        text = raw.decode("utf-8", errors="ignore")
    except:
        text = raw.decode(errors="ignore")
    return [line.strip() for line in text.splitlines() if line.strip()]

def _extract_pdf_lines(raw: bytes) -> List[str]:
    lines = []
    if fitz:
        try:
            with fitz.open(stream=raw, filetype="pdf") as doc:
                for page in doc:
                    lines.extend(page.get_text("text").splitlines())
        except: pass
    if pdfplumber:
        try:
            with pdfplumber.open(io.BytesIO(raw)) as pdf:
                for page in pdf.pages:
                    lines.extend((page.extract_text() or "").splitlines())
        except: pass
    return lines

def _extract_docx_lines(raw: bytes) -> List[str]:
    if docx is None: return []
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        d = docx.Document(tmp_path)
        os.unlink(tmp_path)
        return [p.text for p in d.paragraphs if p.text.strip()]
    except: return []

def _looks_like_literature_list(sniff: str) -> bool:
    lines = [x.strip() for x in sniff.splitlines() if x.strip()][:30]
    if not lines: return False
    has_csv = sum("," in x or "\t" in x for x in lines)
    has_year = sum(bool(RE_GENERIC_YEAR.search(x)) for x in lines)
    has_wos = sum(x.upper().startswith(("PT ", "AU ", "TI ", "PY ")) for x in lines)
    return (has_year >= 5 and has_csv <= 2) or has_wos >= 3

def try_read_structured(name: str, raw: bytes) -> Optional[pd.DataFrame]:
    ext = os.path.splitext(name)[1].lower()
    if ext in (".xlsx", ".xls"):
        try: return pd.read_excel(io.BytesIO(raw))
        except: return None
    if ext == ".json":
        try:
            obj = json.loads(raw.decode("utf-8", errors="ignore"))
            return pd.DataFrame(obj) if isinstance(obj, (list, dict)) else None
        except: return None
    if ext == ".jsonl":
        try:
            lines = raw.decode("utf-8", errors="ignore").splitlines()
            recs = [json.loads(x) for x in lines if x.strip()]
            return pd.DataFrame(recs)
        except: return None
    if ext in (".csv", ".tsv", ".txt", ".md", ".bib"):
        if _looks_like_literature_list(raw[:4096].decode("utf-8", errors="ignore")):
            return None
        for sep in [",", "\t", ";", "|"]:
            try:
                df = pd.read_csv(io.BytesIO(raw), sep=sep, on_bad_lines="skip", engine="python")
                if df.shape[1] >= 2 and not df.empty: return df
            except: continue
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", on_bad_lines="skip")
            if df.shape[1] >= 2 and not df.empty: return df
        except: return None
    return None

def normalize_structured_df(df: pd.DataFrame, auto_fix_ratios: bool = True) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None

    try:
        df = df.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]

        col_map = {
            "date": ["date", "time", "datetime"],
            "year": ["year", "py"],
            "p": ["p", "papers", "count"],
            "c": ["c", "citations", "n_citations"],
            "r": ["r", "review", "review_ratio"],
            "e": ["e", "empirical", "empirical_ratio"],
            "g": ["g", "gini"],
            "n_new": ["n_new", "new"],
            "x": ["x", "social", "buzz"],
            "d": ["d", "duration"],
        }

        mapped = {}
        for std, opts in col_map.items():
            for k in opts:
                if k in df.columns:
                    mapped[std] = k
                    break

        if "date" in mapped:
            df["date"] = pd.to_datetime(df[mapped["date"]], errors="coerce")
        elif "year" in mapped:
            y = pd.to_numeric(df[mapped["year"]], errors="coerce")
            df["date"] = [datetime(int(v), 7, 1) if pd.notna(v) else pd.NaT for v in y]
        else:
            return None

        if "p" not in mapped:
            return None
        df["p"] = pd.to_numeric(df[mapped["p"]], errors="coerce")

        for std in STD_COLS[1:]:
            if std in mapped:
                df[std] = pd.to_numeric(df.get(mapped[std]), errors="coerce")

        df = df.dropna(subset=["date", "p"])
        if df.empty:
            return None

        if auto_fix_ratios:
            for col in ["r", "e"]:
                if col in df.columns and df[col].notna().any():
                    too_big = df[col] > 1.5
                    if too_big.any():
                        p_safe = df["p"].replace(0, np.nan)
                        df.loc[too_big, col] = (df.loc[too_big, col] / p_safe.loc[too_big]).clip(0, 1)

            if "g" in df.columns and df["g"].notna().any():
                too_big = df["g"] > 1.2
                if too_big.any():
                    df.loc[too_big, "g"] = (df.loc[too_big, "g"] / 100.0).clip(0, 1)

        return df.sort_values("date")

    except Exception:
        return None

def literature_list_to_df(lines: List[str], prefer_month: bool) -> Optional[pd.DataFrame]:
    dates: List[datetime] = []

    for line in lines:
        m = RE_WOS_PY.match(line)
        if m:
            dates.append(datetime(int(m.group(1)), 7, 1))
            continue
        mb = RE_BIB_YEAR.search(line)
        if mb:
            dates.append(datetime(int(mb.group(1)), 7, 1))
            continue

    if not dates:
        re_full = re.compile(DATE_PATTERNS[0])
        re_ym = re.compile(DATE_PATTERNS[1])
        re_year = re.compile(DATE_PATTERNS[2])
        for line in lines:
            line = line.strip()
            if not line: continue
            m = re_full.search(line)
            if m:
                try:
                    dates.append(pd.to_datetime(m.group(0).replace("/", "-")))
                except: pass
                continue
            if prefer_month:
                mm = re_ym.search(line)
                if mm:
                    y, mo = int(mm.group(1)), int(mm.group(2))
                    if mo == 12:
                        dates.append(datetime(y, 12, 31))
                    else:
                        d = datetime(y, mo + 1, 1) - pd.Timedelta(days=1)
                        dates.append(d)
                    continue
            my = re_year.search(line)
            if my:
                y = int(my.group(1))
                if 1900 <= y <= datetime.now().year + 10:
                    dates.append(datetime(y, 7, 1))

    if not dates:
        return None

    s = pd.Series(dates)
    if s.dt.day.nunique() > 1 and prefer_month:
        key = s.dt.to_period("M").dt.to_timestamp(how="end")
    else:
        key = s.dt.to_period("Y").dt.to_timestamp(how="end")

    p = key.value_counts().sort_index()
    df = pd.DataFrame({"date": p.index.to_pydatetime(), "p": p.values}).sort_values("date")
    return df

def infer_missing_metrics(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()

    inferred_cols = ["c", "r", "e", "g", "n_new", "x", "d"]

    for col in inferred_cols:
        if col not in out.columns:
            out[col] = np.nan

    out["c"] = pd.to_numeric(out["c"], errors="coerce").ffill().fillna(out["p"].cumsum() * 10.0)

    def fill_ratio(col, lo, hi, default=None):
        if out[col].isna().all():
            values = lo + rng.random(len(out)) * (hi - lo)
            out[col] = pd.Series(values).clip(0, 1)
        else:
            med = pd.to_numeric(out[col], errors="coerce").median()
            med = med if not pd.isna(med) else (default or (lo + hi)/2)
            out[col] = pd.to_numeric(out[col], errors="coerce").ffill().fillna(med).clip(0, 1)

    fill_ratio("r", 0.08, 0.18, 0.12)
    fill_ratio("e", 0.55, 0.90, 0.70)
    fill_ratio("g", 0.25, 0.60, 0.35)

    values_n_new = out["p"] * (0.5 + rng.random(len(out)) * 0.7)
    out["n_new"] = pd.to_numeric(out["n_new"], errors="coerce").ffill().fillna(pd.Series(values_n_new).clip(lower=0))

    values_x = rng.random(len(out)) * 2 - 1
    out["x"] = pd.to_numeric(out["x"], errors="coerce").ffill().fillna(pd.Series(values_x))

    values_d = np.linspace(1, len(out), len(out)) * 2
    out["d"] = pd.to_numeric(out["d"], errors="coerce").ffill().fillna(pd.Series(values_d))

    for c in ["p", "c", "n_new", "d"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).clip(lower=0)

    return out

def aggregate_time_series(dfs: List[pd.DataFrame], seed: int) -> pd.DataFrame:
    df = pd.concat(dfs, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "p"])
    df["p"] = pd.to_numeric(df["p"], errors="coerce").fillna(0).clip(0)

    sum_cols = ["p", "c", "n_new"]
    wavg_cols = ["r", "e", "g", "x"]
    max_cols = ["d"]

    def wavg(x, w):
        x = pd.to_numeric(x, errors="coerce")
        w = pd.to_numeric(w, errors="coerce").fillna(0)
        m = x.notna() & w.notna()
        if m.sum() == 0: return np.nan
        ww = w[m]
        if ww.sum() <= 0: return float(x[m].mean())
        return float((x[m] * ww).sum() / ww.sum())

    rows = []
    for dt, g in df.groupby("date"):
        row = {"date": dt}
        for c in sum_cols:
            row[c] = float(g[c].fillna(0).sum()) if c in g else 0.0
        for c in wavg_cols:
            row[c] = wavg(g[c], g["p"]) if c in g else np.nan
        for c in max_cols:
            row[c] = float(g[c].max()) if c in g else np.nan
        rows.append(row)

    out = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    out = infer_missing_metrics(out, seed)
    return out

def parse_one_file(name: str, raw: bytes, prefer_month: bool, infer_missing: bool, auto_fix_ratios: bool, seed: int) -> ParseResult:
    df0 = try_read_structured(name, raw)
    df = normalize_structured_df(df0, auto_fix_ratios) if df0 is not None else None

    if df is not None:
        if infer_missing:
            df = infer_missing_metrics(df, seed)
        return ParseResult(df, "structured", f"Structured mode success ({len(df)} rows)", name)

    lines = extract_text_lines_from_bytes(name, raw)
    df_l = literature_list_to_df(lines, prefer_month)
    if df_l is not None:
        for c in STD_COLS[1:]:
            df_l[c] = np.nan
        if infer_missing:
            df_l = infer_missing_metrics(df_l, seed)
        return ParseResult(df_l, "literature_list", f"Literature list mode success ({len(df_l)} time points)", name)

    return ParseResult(None, None, "Unrecognized file format", name)

def parse_uploaded(uploaded_files, field_name: str, prefer_month: bool, infer_missing: bool, auto_fix_ratios: bool, seed: int):
    results = []
    dfs = []

    def handle(name, raw):
        if name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    for info in z.infolist():
                        if info.is_dir(): continue
                        inner_name = info.filename
                        if inner_name.lower().endswith((".png",".jpg",".jpeg",".gif",".mp4",".avi",".webp",".svg")): continue
                        inner_raw = z.read(inner_name)
                        res = parse_one_file(f"{name}::{inner_name}", inner_raw, prefer_month, infer_missing, auto_fix_ratios, seed)
                        results.append(res)
                        if res.df is not None:
                            dfs.append(res.df.assign(_source=res.source, _mode=res.mode))
            except Exception as e:
                results.append(ParseResult(None, None, f"ZIP parsing failed: {str(e)}", name))
            return

        res = parse_one_file(name, raw, prefer_month, infer_missing, auto_fix_ratios, seed)
        results.append(res)
        if res.df is not None:
            dfs.append(res.df.assign(_source=res.source, _mode=res.mode))

    for f in uploaded_files:
        try:
            handle(f.name, f.getvalue())
        except Exception as e:
            results.append(ParseResult(None, None, f"File read error: {str(e)}", getattr(f, "name", "unknown")))

    if not dfs:
        return results, None, field_name

    combined = aggregate_time_series(dfs, seed)
    return results, combined, field_name
