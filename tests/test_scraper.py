import unittest
from datetime import datetime, timezone

from scrape.config import SELECTORS
from scrape.scrape_google_play_reviews import EXTRACT_REVIEWS_JS, parse_review_date


class ScraperTests(unittest.TestCase):
    def test_current_review_card_selector_is_used_consistently(self) -> None:
        self.assertEqual(SELECTORS["review_root"], "div.RHo1pe")
        self.assertIn("document.querySelectorAll('div.RHo1pe')", EXTRACT_REVIEWS_JS)

    def test_relative_review_date_parsing(self) -> None:
        reference = datetime(2026, 7, 22, tzinfo=timezone.utc)
        parsed = parse_review_date("2 days ago", reference=reference)
        self.assertEqual(parsed.date().isoformat(), "2026-07-20")


if __name__ == "__main__":
    unittest.main()
