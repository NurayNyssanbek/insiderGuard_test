"""Build the user-day feature table from the raw CERT logs.

Each log is read in chunks (http.csv of r5.2 is tens of GB), aggregated per (user, day) and joined.
Hour features stay NaN on days without logon events; they are imputed later from the training period only,
so no statistic of the validation/test period leaks into the features.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pandas as pd

from ..config import FeatureCfg
from .schema import CLOUD_PATTERN, COUNT_FEATURES, DATE_FORMAT, FEATURES, JOB_PATTERN, RAW_COLUMNS

Log = Callable[[str], None]


def _layout(path: Path, name: str) -> tuple[bool, list[str] | None, list[str]]:
    """Detect whether the CSV has a header and which columns it holds (layouts differ between releases)."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        first = fh.readline()
    has_header = first.lower().startswith("id,")
    if has_header:
        return True, None, first.strip().split(",")
    names = RAW_COLUMNS[name]
    n = len(first.split(","))
    if name == "http" and n < len(names):  # older releases: no activity column
        names = ["id", "date", "user", "pc", "url", "content"]
    elif n < len(names):
        names = names[:n]
    return False, names, names


def read_chunks(raw_path: Path, name: str, usecols: list[str], cfg: FeatureCfg) -> Iterator[pd.DataFrame]:
    """Yield chunks with parsed date, calendar day and an after-hours flag."""
    path = raw_path / f"{name}.csv"
    has_header, names, available = _layout(path, name)
    cols = [c for c in usecols if c in available]
    start, end = cfg.work_hours
    reader = pd.read_csv(path, header=0 if has_header else None, names=names, usecols=cols,
                         chunksize=cfg.chunk_size, dtype=str, on_bad_lines="skip")
    for ch in reader:
        ch["date"] = pd.to_datetime(ch["date"], format=DATE_FORMAT, errors="coerce")
        ch = ch.dropna(subset=["date", "user"])
        ch["day"] = ch["date"].dt.normalize()
        hour = ch["date"].dt.hour
        ch["ah"] = ((hour < start) | (hour >= end) | (ch["date"].dt.day_of_week >= 5)).astype("int8")
        yield ch


def _sum(parts: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(parts).groupby(["user", "day"]).sum()


def _logon(raw: Path, cfg: FeatureCfg) -> list[pd.DataFrame]:
    parts, pcs, hours = [], [], []
    for ch in read_chunks(raw, "logon", ["date", "user", "pc", "activity"], cfg):
        lg = ch[ch["activity"].str.contains("Logon", na=False)]
        parts.append(lg.groupby(["user", "day"]).agg(n_logon=("ah", "size"), n_logon_ah=("ah", "sum")))
        pcs.append(ch[["user", "day", "pc"]].drop_duplicates())
        hr = ch["date"].dt.hour + ch["date"].dt.minute / 60
        hours.append(ch.assign(hr=hr).groupby(["user", "day"])["hr"].agg(["min", "max"]))
    n_pc = pd.concat(pcs).drop_duplicates().groupby(["user", "day"]).size().rename("n_pc").to_frame()
    hh = pd.concat(hours).groupby(["user", "day"]).agg(first_hour=("min", "min"), last_hour=("max", "max"))
    hh["work_span"] = hh["last_hour"] - hh["first_hour"]
    return [_sum(parts), n_pc, hh]


def _device(raw: Path, cfg: FeatureCfg) -> pd.DataFrame:
    parts = []
    for ch in read_chunks(raw, "device", ["date", "user", "activity"], cfg):
        act = ch["activity"].fillna("")
        ch = ch[act.str.contains("Connect") & ~act.str.contains("Disconnect")]
        parts.append(ch.groupby(["user", "day"]).agg(n_usb=("ah", "size"), n_usb_ah=("ah", "sum")))
    return _sum(parts)


def _file(raw: Path, cfg: FeatureCfg) -> pd.DataFrame:
    parts = []
    for ch in read_chunks(raw, "file", ["date", "user", "to_removable_media"], cfg):
        flag = ch["to_removable_media"] if "to_removable_media" in ch else pd.Series("False", index=ch.index)
        usb = flag.astype(str).str.lower().eq("true").astype("int8")
        parts.append(ch.assign(usb=usb).groupby(["user", "day"])
                     .agg(n_file=("ah", "size"), n_file_ah=("ah", "sum"), n_file_usb=("usb", "sum")))
    return _sum(parts)


def _email(raw: Path, cfg: FeatureCfg) -> pd.DataFrame:
    parts = []
    internal = cfg.internal_domain.replace(".", r"\.")
    for ch in read_chunks(raw, "email", ["date", "user", "to", "cc", "bcc", "activity", "size", "attachments"], cfg):
        if "activity" in ch:  # r6.x logs both directions: keep sent mail only
            ch = ch[ch["activity"].fillna("Send").str.contains("Send")]
        rcpt = pd.Series("", index=ch.index)
        for c in ("to", "cc", "bcc"):
            if c in ch:
                rcpt = rcpt + ch[c].fillna("") + ";"
        ext = rcpt.str.contains(rf"@(?!{internal})", regex=True).astype("int8")
        att = ch["attachments"].fillna("").str.len().gt(0).astype("int8") if "attachments" in ch else 0
        kb = pd.to_numeric(ch["size"], errors="coerce").fillna(0) / 1024 if "size" in ch else 0.0
        parts.append(ch.assign(ext=ext, att=att, kb=kb).groupby(["user", "day"])
                     .agg(n_email=("ah", "size"), n_email_ah=("ah", "sum"), n_email_ext=("ext", "sum"),
                          n_email_att=("att", "sum"), email_kb=("kb", "sum")))
    return _sum(parts)


def _http(raw: Path, cfg: FeatureCfg, log: Log, t0: float) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for i, ch in enumerate(read_chunks(raw, "http", ["date", "user", "url", "activity"], cfg)):
        url = ch["url"].fillna("").str.lower()
        up = ch["activity"].fillna("").str.contains("Upload") if "activity" in ch else pd.Series(False, index=ch.index)
        parts.append(ch.assign(up=up.astype("int8"),
                               job=url.str.contains(JOB_PATTERN).astype("int8"),
                               cloud=url.str.contains(CLOUD_PATTERN).astype("int8"))
                     .groupby(["user", "day"]).agg(n_http=("ah", "size"), n_http_ah=("ah", "sum"),
                                                   n_upload=("up", "sum"), n_job=("job", "sum"),
                                                   n_cloud=("cloud", "sum")))
        if i and i % 5 == 0:  # keep memory flat on the largest log
            parts = [_sum(parts)]
            log(f"  http chunk {i}, {time.time() - t0:.0f} s")
    return _sum(parts)


def build_features(raw_path: str | Path, cfg: FeatureCfg | None = None, log: Log = print) -> pd.DataFrame:
    """Return one row per active (user, day) with the 21 FEATURES (hour features may be NaN)."""
    raw = Path(raw_path)
    cfg = cfg or FeatureCfg()
    t0 = time.time()
    out = _logon(raw, cfg)
    log(f"logon done, {time.time() - t0:.0f} s")
    out.append(_device(raw, cfg))
    log(f"device done, {time.time() - t0:.0f} s")
    out.append(_file(raw, cfg))
    log(f"file done, {time.time() - t0:.0f} s")
    out.append(_email(raw, cfg))
    log(f"email done, {time.time() - t0:.0f} s")
    out.append(_http(raw, cfg, log, t0))
    log(f"http done, {time.time() - t0:.0f} s")

    X = pd.concat(out, axis=1)
    X[COUNT_FEATURES] = X[COUNT_FEATURES].fillna(0)
    X = X[FEATURES].astype("float32").reset_index()
    return X.sort_values(["user", "day"]).reset_index(drop=True)
