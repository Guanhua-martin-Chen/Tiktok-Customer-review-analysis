"""
Clean raw scraped reviews: dedupe, filter by date, detect language, export CSV/parquet.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scrape.config import CUTOFF_DATE, DATA_DIR, RAW_DIR  # noqa: E402

DetectorFactory.seed = 0
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def latest_raw_file() -> Path:
    files = sorted(RAW_DIR.glob("reviews_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"No raw review files in {RAW_DIR}")
    return files[0]


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_language(text: str) -> str:
    if not text or len(text) < 15:
        return "unknown"
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


def make_fallback_id(row: pd.Series) -> str:
    import hashlib

    raw = f"{row.get('userName','')}|{row.get('at','')}|{row.get('content','')}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def clean(raw_path: Path | None = None) -> tuple[Path, Path]:
    raw_path = raw_path or latest_raw_file()
    logger.info("Loading %s", raw_path)
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    df = pd.DataFrame(payload.get("reviews", []))

    if df.empty:
        raise ValueError("No reviews in raw file")

    df["reviewId"] = df["reviewId"].fillna("").astype(str)
    mask_empty = df["reviewId"].str.len() == 0
    if mask_empty.any():
        df.loc[mask_empty, "reviewId"] = df[mask_empty].apply(make_fallback_id, axis=1)

    df["content"] = df["content"].fillna("").apply(normalize_text)
    df = df[df["content"].str.len() > 0]

    df["at"] = pd.to_datetime(df["at"], errors="coerce", utc=True)
    df = df[df["at"].notna()]
    cutoff_ts = pd.Timestamp(datetime.combine(CUTOFF_DATE, datetime.min.time()), tz="UTC")
    df = df[df["at"] >= cutoff_ts]

    df["score"] = pd.to_numeric(df["score"], errors="coerce").astype("Int64")
    df = df[df["score"].between(1, 5)]

    df["thumbsUpCount"] = pd.to_numeric(df.get("thumbsUpCount", 0), errors="coerce").fillna(0).astype(int)
    df["userName"] = df["userName"].fillna("").astype(str)
    df["replyContent"] = df.get("replyContent")

    df = df.drop_duplicates(subset=["reviewId"], keep="first")

    logger.info("Detecting language for %d reviews...", len(df))
    df["language"] = df["content"].str.slice(0, 200).apply(detect_language)
    df["review_date"] = df["at"].dt.date
    df["has_reply"] = df["replyContent"].notna() & (df["replyContent"].astype(str).str.len() > 0)
    df["content_length"] = df["content"].str.len()
    df["is_negative"] = df["score"] <= 2

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = DATA_DIR / "reviews.parquet"
    csv_path = DATA_DIR / "reviews.csv"

    export_cols = [
        "reviewId",
        "userName",
        "content",
        "score",
        "at",
        "review_date",
        "thumbsUpCount",
        "replyContent",
        "has_reply",
        "language",
        "content_length",
        "is_negative",
        "dateText",
    ]
    export_cols = [c for c in export_cols if c in df.columns]
    df[export_cols].to_parquet(parquet_path, index=False)
    df[export_cols].to_csv(csv_path, index=False, encoding="utf-8")

    logger.info("Wrote %d rows to %s and %s", len(df), parquet_path, csv_path)
    return parquet_path, csv_path


def main() -> None:
    parquet_path, csv_path = clean()
    print(f"Cleaned data: {parquet_path}, {csv_path}")


if __name__ == "__main__":
    main()
