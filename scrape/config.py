"""Shared configuration for the TikTok Google Play review pipeline."""
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

# TikTok on Google Play US (com.zhiliaopp.musically returns 404)
APP_ID = "com.zhiliaoapp.musically"
STORE_URL = (
    f"https://play.google.com/store/apps/details"
    f"?id={APP_ID}&hl=en&gl=us&showAllReviews=true"
)
LOOKBACK_DAYS = 180
CUTOFF_DATE = (datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)).date()

# Playwright selectors (verified July 2026)
SELECTORS = {
    "review_root": "div.RHo1pe",
    "review_id_attr": "data-review-id",
    "user_name": "div.X5PpBb",
    "review_body": "div.h3YV2d",
    "review_date": "span.bp9Aid",
    "see_all_reviews": "See all reviews",
}

SCROLL_PAUSE_MS = 1200
MAX_IDLE_SCROLLS = 10
BATCH_SAVE_EVERY = 40
REQUEST_TIMEOUT_MS = 90_000
GPS_SLEEP_MS = 300
