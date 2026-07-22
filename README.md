# TikTok Google Play Review Analysis

Scrapes TikTok (`com.zhiliaoapp.musically`) reviews from the US Google Play storefront, cleans and stores them, runs English-language TF-IDF/NMF pain-point analysis, and generates an interactive `review.html` report. Older links using `com.zhiliaopp.musically` may return 404.

## Hosted report (GitHub Pages)

[Open review.html](https://guanhua-martin-chen.github.io/Tiktok-Customer-review-analysis/review.html)

## Requirements

- Python 3.10+
- Windows / macOS / Linux

## Setup

```bash
cd "C:\Users\Guanhua Chen\Documents\Guanhua\Tiktok-Customer-review-analysis"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

## Run pipeline

```bash
# 1. Scrape reviews (6-month window, may take 10–30+ min for high-volume apps)
python scrape/scrape_google_play_reviews.py

# Dev: limit scrolls
python scrape/scrape_google_play_reviews.py --max-scrolls 30

# 2. Clean and export data/reviews.parquet + data/reviews.csv
python scrape/clean_reviews.py

# 3. Analyze and build review.html
python scrape/analyze_reviews.py
```

Open `review.html` in a browser for charts and insights.

## Outputs

| File | Description |
|------|-------------|
| `data/raw/reviews_*.json` | Raw scrape payload |
| `data/reviews.parquet` | Cleaned reviews (recommended) |
| `data/reviews.csv` | Cleaned reviews (CSV) |
| `data/analysis_summary.json` | Metrics and topic model results |
| `review.html` | Interactive Plotly report |

## Configuration

Edit `scrape/config.py`:

- `LOOKBACK_DAYS` — default `180` (6 months)
- `SELECTORS` — Playwright DOM selectors for review cards
- `MAX_IDLE_SCROLLS` — stop after N scrolls with no new reviews

## Selectors (confirmed)

Playwright validates the live page; bulk pagination uses `google-play-scraper` until the 6-month cutoff. Review cards use `div.RHo1pe` with a nested `data-review-id`. Fields:

- User: `div.X5PpBb`
- Body: `div.h3YV2d`
- Date: `span.bp9Aid`
- Rating: `div[role="img"][aria-label*="star"]`

Cutoff: scraping stops when parsed review dates fall before `CUTOFF_DATE`, or after `MAX_IDLE_SCROLLS` scrolls with no new reviews.

## Analysis approach

- Rating, volume, and trend metrics use all cleaned reviews.
- Pain points, representative quotes, and product recommendations use English 1–2 star reviews only.
- TF-IDF features feed a six-component NMF model. Each review is assigned to its strongest topic, and duplicate human-readable labels are merged.
- Topic cards report assigned review counts and shares rather than treating NMF weights as mention counts.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Limitations

- Google Play UI pagination may not expose every review in the window.
- DOM selectors can break if Google changes the store layout.
- `langdetect` is approximate for short texts; non-English and ambiguous reviews are excluded from narrative text analysis.
