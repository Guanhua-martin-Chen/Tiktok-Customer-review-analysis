import unittest
from unittest.mock import patch

import pandas as pd

from scrape.analyze_reviews import (
    _keyword_share,
    compute_pain_points,
    human_topic_label,
    merge_duplicate_topics,
    sample_quotes,
)


class TopicAnalysisTests(unittest.TestCase):
    def test_topic_label_uses_exact_words(self) -> None:
        self.assertNotEqual(
            human_topic_label(["bad", "bad app", "keeps", "open"]),
            "Ads & feed quality",
        )
        self.assertEqual(
            human_topic_label(["ads", "advertisement", "feed"]),
            "Ads & feed quality",
        )

    def test_duplicate_human_labels_are_merged(self) -> None:
        topics = [
            {
                "human_label": "App stability & performance",
                "terms": ["crash", "lag"],
                "review_count": 30,
                "example": {"content": "crashes every day"},
            },
            {
                "human_label": "App stability & performance",
                "terms": ["freeze", "lag"],
                "review_count": 20,
                "example": {"content": "freezes on launch"},
            },
        ]

        merged = merge_duplicate_topics(topics, total_reviews=100)

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["review_count"], 50)
        self.assertEqual(merged[0]["share_pct"], 50.0)
        self.assertEqual(merged[0]["terms"], ["crash", "lag", "freeze"])

    def test_keyword_share_does_not_match_substrings(self) -> None:
        reviews = pd.DataFrame({"content": ["bad experience", "too many ads"]})
        self.assertEqual(_keyword_share(reviews, ["ad"]), 0.0)
        self.assertEqual(_keyword_share(reviews, ["ads"]), 50.0)

    @patch("scrape.analyze_reviews.extract_nmf_topics", return_value=[])
    def test_pain_points_model_english_only(self, mock_extract) -> None:
        reviews = pd.DataFrame(
            {
                "content": ["crashes often", "account banned", "no funciona", "খুব খারাপ"],
                "language": ["en", "en", "es", "bn"],
                "is_negative": [True, True, True, True],
            }
        )

        result = compute_pain_points(reviews)

        modeled = mock_extract.call_args.args[0]
        self.assertEqual(set(modeled["language"]), {"en"})
        self.assertEqual(result["english_negative_count"], 2)
        self.assertEqual(result["excluded_from_text_analysis"], 2)

    def test_representative_quotes_never_fall_back_to_other_languages(self) -> None:
        reviews = pd.DataFrame(
            {
                "content": ["English complaint", "queja"],
                "language": ["en", "es"],
                "is_negative": [True, True],
                "thumbsUpCount": [1, 999],
                "score": [1, 1],
                "at": pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True),
            }
        )

        quotes = sample_quotes(reviews, n=6)

        self.assertEqual(len(quotes), 1)
        self.assertEqual(quotes[0]["language"], "en")


if __name__ == "__main__":
    unittest.main()
