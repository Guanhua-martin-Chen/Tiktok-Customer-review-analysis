"""
Scrape TikTok Google Play reviews.

1. Playwright: open store page, confirm selectors, scroll review panel (newest first).
2. google-play-scraper: paginate API batches until reviews are older than CUTOFF_DATE.

Both paths merge into one raw JSON file.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scrape.config import (  # noqa: E402
    APP_ID,
    BATCH_SAVE_EVERY,
    CUTOFF_DATE,
    GPS_SLEEP_MS,
    MAX_IDLE_SCROLLS,
    RAW_DIR,
    SCROLL_PAUSE_MS,
    SELECTORS,
    STORE_URL,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EXTRACT_REVIEWS_JS = """
() => {
  const seen = new Set();
  const results = [];
  for (const root of document.querySelectorAll('div.RHo1pe')) {
    const idEl = root.querySelector('[data-review-id]');
    const reviewId = idEl ? idEl.getAttribute('data-review-id') : '';
    if (!reviewId || seen.has(reviewId)) continue;
    const user = root.querySelector('.X5PpBb');
    const body = root.querySelector('.h3YV2d');
    const date = root.querySelector('.bp9Aid');
    const rating = root.querySelector('[role="img"][aria-label*="star"]');
    const aria = rating ? (rating.getAttribute('aria-label') || '') : '';
    const starMatch = aria.match(/(\\d)/);
    if (!body || !body.textContent.trim()) continue;
    seen.add(reviewId);
    results.push({
      reviewId,
      userName: user ? user.textContent.trim() : '',
      content: body.textContent.trim(),
      dateText: date ? date.textContent.trim() : '',
      score: starMatch ? parseInt(starMatch[1], 10) : null,
      thumbsUpCount: 0,
      replyContent: null,
    });
  }
  return results;
}
"""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _make_review_id(item: dict) -> str:
    if item.get("reviewId"):
        return str(item["reviewId"])
    raw = f"{item.get('userName','')}|{item.get('dateText','')}|{item.get('content','')}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def parse_review_date(date_text: str, reference: datetime | None = None) -> datetime | None:
    reference = reference or _utcnow()
    if not date_text:
        return None
    text = date_text.strip()
    for fmt in ("%b %d, %Y", "%d %b %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    m = re.search(r"(\d+)\s+(second|minute|hour|day|week|month|year)s?\s+ago", text.lower())
    if m:
        from datetime import timedelta

        n, unit = int(m.group(1)), m.group(2)
        deltas = {
            "second": timedelta(seconds=n),
            "minute": timedelta(minutes=n),
            "hour": timedelta(hours=n),
            "day": timedelta(days=n),
            "week": timedelta(weeks=n),
            "month": timedelta(days=n * 30),
            "year": timedelta(days=n * 365),
        }
        return reference - deltas.get(unit, timedelta(days=n))
    return None


def review_to_record(review_id: str, item: dict, at: datetime | None = None) -> dict:
    if at is None:
        at = parse_review_date(item.get("dateText", ""))
    return {
        "reviewId": review_id,
        "userName": item.get("userName", ""),
        "content": item.get("content", ""),
        "score": item.get("score"),
        "thumbsUpCount": item.get("thumbsUpCount", 0),
        "replyContent": item.get("replyContent"),
        "dateText": item.get("dateText", ""),
        "at": at.isoformat() if at else None,
        "scrapedAt": _utcnow().isoformat(),
    }


def merge_reviews(store: dict[str, dict], batch: list[dict]) -> int:
    added = 0
    for item in batch:
        rid = _make_review_id(item)
        if rid in store:
            continue
        at = item.get("at")
        if isinstance(at, datetime):
            pass
        elif isinstance(at, str):
            at = datetime.fromisoformat(at.replace("Z", "+00:00"))
        else:
            at = parse_review_date(item.get("dateText", ""))
        store[rid] = review_to_record(rid, item, at)
        added += 1
    return added


def should_stop_by_cutoff(reviews: dict[str, dict]) -> bool:
    dates = []
    for r in reviews.values():
        if r.get("at"):
            dates.append(datetime.fromisoformat(r["at"]).date())
    if not dates:
        return False
    return min(dates) < CUTOFF_DATE


def save_raw(reviews: dict[str, dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scrapedAt": _utcnow().isoformat(),
        "cutoffDate": str(CUTOFF_DATE),
        "appId": APP_ID,
        "storeUrl": STORE_URL,
        "count": len(reviews),
        "reviews": list(reviews.values()),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved %d reviews to %s", len(reviews), path)


def scrape_playwright(store: dict[str, dict], max_scrolls: int | None) -> None:
    """Playwright: validate page, click See all reviews, scroll and extract DOM reviews."""
    idle = 0
    scroll_count = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            locale="en-US",
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()
        logger.info("[Playwright] Opening %s", STORE_URL)
        page.goto(STORE_URL, wait_until="domcontentloaded", timeout=90000)
        page.wait_for_timeout(3000)

        for label in ["Accept all", "Accept"]:
            try:
                btn = page.get_by_role("button", name=re.compile(label, re.I))
                if btn.count():
                    btn.first.click(timeout=2000)
                    page.wait_for_timeout(800)
                    break
            except Exception:
                pass

        try:
            page.get_by_role("button", name=SELECTORS["see_all_reviews"]).click(timeout=8000)
            page.wait_for_timeout(2000)
            logger.info("[Playwright] Opened full reviews panel.")
        except Exception as exc:
            logger.warning("[Playwright] Could not click 'See all reviews': %s", exc)

        while True:
            if max_scrolls is not None and scroll_count >= max_scrolls:
                break

            batch = page.evaluate(EXTRACT_REVIEWS_JS)
            added = merge_reviews(store, batch)
            logger.info(
                "[Playwright] scroll=%d visible=%d new=%d total=%d",
                scroll_count,
                len(batch),
                added,
                len(store),
            )

            if added == 0:
                idle += 1
            else:
                idle = 0

            if scroll_count > 0 and scroll_count % BATCH_SAVE_EVERY == 0:
                save_raw(store, RAW_DIR / "reviews_partial.json")

            if scroll_count > 5 and should_stop_by_cutoff(store):
                logger.info("[Playwright] Passed cutoff date %s", CUTOFF_DATE)
                break
            if idle >= MAX_IDLE_SCROLLS:
                logger.info("[Playwright] Idle limit reached.")
                break

            page.evaluate(
                """() => {
                window.scrollTo(0, document.body.scrollHeight);
                const dlg = document.querySelector('div[role="dialog"]');
                if (dlg) dlg.scrollTop = dlg.scrollHeight;
            }"""
            )
            page.wait_for_timeout(SCROLL_PAUSE_MS + random.randint(0, 400))
            scroll_count += 1

        browser.close()


def scrape_gps(store: dict[str, dict]) -> None:
    """google-play-scraper: paginate until cutoff (bulk 6-month collection)."""
    from google_play_scraper import Sort, reviews

    logger.info("[GPS] Fetching reviews via google-play-scraper until %s", CUTOFF_DATE)
    token = None
    page_num = 0

    while True:
        batch, token = reviews(
            APP_ID,
            lang="en",
            country="us",
            sort=Sort.NEWEST,
            count=200,
            continuation_token=token,
        )
        page_num += 1
        if not batch:
            break

        gps_batch = []
        stop = False
        for r in batch:
            at = r["at"]
            if at.tzinfo is None:
                at = at.replace(tzinfo=timezone.utc)
            if at.date() < CUTOFF_DATE:
                stop = True
                continue
            gps_batch.append(
                {
                    "reviewId": r.get("reviewId"),
                    "userName": r.get("userName", ""),
                    "content": r.get("content", ""),
                    "score": r.get("score"),
                    "thumbsUpCount": r.get("thumbsUpCount", 0),
                    "replyContent": r.get("replyContent"),
                    "dateText": at.strftime("%b %d, %Y"),
                    "at": at,
                }
            )

        added = merge_reviews(store, gps_batch)
        dates = [r["at"] for r in batch if r.get("at")]
        oldest = min(dates).date() if dates else None
        logger.info(
            "[GPS] page=%d batch=%d added=%d total=%d oldest=%s",
            page_num,
            len(batch),
            added,
            len(store),
            oldest,
        )

        if stop or oldest is None or oldest < CUTOFF_DATE:
            logger.info("[GPS] Reached cutoff.")
            break
        if token is None:
            break

        time.sleep(GPS_SLEEP_MS / 1000.0)


def scrape_reviews(max_scrolls: int | None = None, skip_gps: bool = False) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"reviews_{_utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    partial = RAW_DIR / "reviews_partial.json"
    store: dict[str, dict] = {}

    scrape_playwright(store, max_scrolls=max_scrolls)

    if not skip_gps:
        scrape_gps(store)

    save_raw(store, out_path)
    partial.unlink(missing_ok=True)
    return out_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Scrape Google Play reviews")
    parser.add_argument("--max-scrolls", type=int, default=40, help="Playwright scroll limit")
    parser.add_argument("--skip-gps", action="store_true", help="Playwright only (dev)")
    args = parser.parse_args()
    path = scrape_reviews(max_scrolls=args.max_scrolls, skip_gps=args.skip_gps)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
