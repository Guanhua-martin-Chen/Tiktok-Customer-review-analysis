"""
Analyze cleaned reviews: volume, trends, TF-IDF + NMF pain points, Plotly HTML report.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scrape.config import DATA_DIR, LOOKBACK_DAYS, PROJECT_ROOT, STORE_URL  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MIN_TOPIC_REVIEWS = 20
N_TOPICS = 6
N_TOP_TERMS = 8
QUOTE_MAX_LEN = 320

# Generic product words add little information to a topic model for one app.
CUSTOM_STOP_WORDS = frozenset(
    {
        "tiktok", "tik", "tok", "app", "apps", "like", "just", "don", "dont", "really",
        "good", "bad", "people", "time", "want", "team", "hello", "got", "didn", "doesn",
        "work", "working", "new", "fix", "problem",
    }
)

# Exact tokens and phrases keep labels explainable and avoid substring errors
# such as matching "ad" inside "bad".
TOPIC_LABEL_RULES: list[tuple[str, frozenset[str]]] = [
    ("Account bans & appeals", frozenset({"ban", "banned", "suspend", "suspended", "appeal", "violation", "moderation"})),
    ("App stability & performance", frozenset({"crash", "crashes", "crashing", "lag", "lagging", "bug", "bugs", "freeze", "freezing", "frozen", "glitch", "slow", "load", "loading", "download", "downloading"})),
    ("Creator reach & For You feed", frozenset({"view", "views", "zero views", "fyp", "for you", "reach", "algorithm", "shadowban", "shadowbanned", "viral"})),
    ("Ads & feed quality", frozenset({"ad", "ads", "advertising", "advertisement", "advertisements", "feed", "repetitive", "irrelevant"})),
    ("Messaging & notifications", frozenset({"message", "messages", "messaging", "dm", "dms", "notification", "notifications", "inbox"})),
    ("Login & account access", frozenset({"account", "log", "login", "log in", "sign in", "password", "locked", "account access"})),
    ("Video & feed experience", frozenset({"video", "videos", "feed", "sound", "audio", "mute", "muted", "playback", "upload", "uploading", "camera", "quality"})),
    ("LIVE & device compatibility", frozenset({"live", "phone", "device", "android", "available", "availability"})),
    ("AI & privacy controls", frozenset({"ai", "remix", "generative", "privacy", "data", "location", "permission", "permissions", "opt out"})),
    ("Shop & payments", frozenset({"shop", "order", "orders", "payment", "refund", "purchase", "coins"})),
    ("Updates & compatibility", frozenset({"update", "updates", "version", "install", "android", "device"})),
    ("Support & reporting", frozenset({"support", "response", "respond", "report", "reports", "service"})),
]

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="#141414",
        plot_bgcolor="#1a1a1a",
        font=dict(color="#e8e8e8", family="Segoe UI, system-ui, sans-serif", size=13),
        title=dict(font=dict(size=16, color="#ffffff")),
        xaxis=dict(gridcolor="#2a2a2a", linecolor="#333"),
        yaxis=dict(gridcolor="#2a2a2a", linecolor="#333"),
        margin=dict(l=48, r=24, t=56, b=48),
        hoverlabel=dict(bgcolor="#252525", font_size=12),
    )
)


def load_reviews() -> pd.DataFrame:
    path = DATA_DIR / "reviews.parquet"
    if not path.exists():
        path = DATA_DIR / "reviews.csv"
        if not path.exists():
            raise FileNotFoundError("Run clean_reviews.py first.")
        return pd.read_csv(path, parse_dates=["at"])
    return pd.read_parquet(path)


def compute_volume_metrics(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["at"] = pd.to_datetime(df["at"], utc=True)
    daily = df.groupby(df["at"].dt.date).agg(count=("reviewId", "count"), avg_score=("score", "mean"))
    daily = daily.reset_index().rename(columns={"at": "date"})
    daily["date"] = daily["date"].astype(str)

    weekly = df.set_index("at").resample("W").agg(count=("reviewId", "count"), avg_score=("score", "mean"))
    weekly = weekly.reset_index()
    weekly["week"] = weekly["at"].dt.date.astype(str)

    busiest_day = daily.loc[daily["count"].idxmax()] if len(daily) else None
    rating_dist = df["score"].value_counts().sort_index().to_dict()
    rating_dist = {int(k): int(v) for k, v in rating_dist.items()}

    return {
        "total_reviews": int(len(df)),
        "avg_rating": round(float(df["score"].mean()), 2),
        "pct_negative": round(float((df["score"] <= 2).mean() * 100), 1),
        "date_min": str(df["at"].min().date()) if len(df) else None,
        "date_max": str(df["at"].max().date()) if len(df) else None,
        "busiest_day": str(busiest_day["date"]) if busiest_day is not None else None,
        "busiest_day_count": int(busiest_day["count"]) if busiest_day is not None else 0,
        "daily": daily.to_dict(orient="records"),
        "weekly": weekly[["week", "count", "avg_score"]].to_dict(orient="records"),
        "rating_distribution": rating_dist,
    }


def human_topic_label(top_terms: list[str]) -> str:
    normalized_terms = [term.lower().strip() for term in top_terms]
    best_label = ""
    best_score = 0
    for label, keywords in TOPIC_LABEL_RULES:
        score = 0
        for term in normalized_terms:
            if term in keywords:
                score += 2
            score += sum(1 for token in term.split() if token in keywords)
        if score > best_score:
            best_label, best_score = label, score
    if best_label:
        return best_label

    clean = [term for term in normalized_terms if term not in CUSTOM_STOP_WORDS]
    if clean:
        return clean[0].replace("_", " ").title() + " & related issues"
    return "General dissatisfaction"


def truncate_text(text: str, max_len: int = QUOTE_MAX_LEN) -> str:
    text = (text or "").strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def review_to_quote_dict(row: pd.Series, alias: str) -> dict:
    at = row["at"]
    date_str = at.strftime("%b %d, %Y") if pd.notna(at) else ""
    return {
        "alias": alias,
        "score": int(row["score"]),
        "content": truncate_text(str(row["content"])),
        "thumbsUpCount": int(row.get("thumbsUpCount", 0)),
        "language": str(row.get("language", "")),
        "date": date_str,
    }


def find_example_review(group: pd.DataFrame, top_terms: list[str]) -> dict | None:
    if group.empty:
        return None
    terms = [t.lower() for t in top_terms[:6]]
    content_lower = group["content"].str.lower()

    def match_score(text: str) -> int:
        return sum(1 for t in terms if t in text)

    scores = content_lower.apply(match_score)
    candidates = group.loc[scores > 0]
    if candidates.empty:
        pick = group.sort_values("thumbsUpCount", ascending=False).iloc[0]
    else:
        pick = candidates.assign(_m=scores[candidates.index]).sort_values(
            ["_m", "thumbsUpCount"], ascending=[False, False]
        ).iloc[0]
    return review_to_quote_dict(pick, "Example")


def extract_nmf_topics(group: pd.DataFrame, n_topics: int = N_TOPICS) -> list[dict]:
    texts = group["content"].tolist()
    if len(texts) < MIN_TOPIC_REVIEWS:
        return []
    n_topics = min(n_topics, max(2, len(texts) // 15))
    vectorizer = TfidfVectorizer(
        max_df=0.9,
        min_df=2,
        max_features=5000,
        stop_words=sorted(ENGLISH_STOP_WORDS.union(CUSTOM_STOP_WORDS)),
        ngram_range=(1, 2),
    )
    try:
        X = vectorizer.fit_transform(texts)
    except ValueError:
        return []
    if X.shape[1] < n_topics:
        return []

    nmf = NMF(n_components=n_topics, random_state=42, max_iter=300)
    W = nmf.fit_transform(X)
    H = nmf.components_
    terms = vectorizer.get_feature_names_out()
    dominant_topic = W.argmax(axis=1)
    topics = []
    for i, topic_vec in enumerate(H):
        top_idx = topic_vec.argsort()[::-1][:N_TOP_TERMS]
        top_terms = [terms[j] for j in top_idx]
        review_count = int((dominant_topic == i).sum())
        top_doc_idx = int(W[:, i].argmax())
        example_row = group.iloc[top_doc_idx]
        example = review_to_quote_dict(example_row, "Example")
        topics.append(
            {
                "topic_id": i + 1,
                "terms": top_terms,
                "label": ", ".join(top_terms[:4]),
                "human_label": human_topic_label(top_terms),
                "review_count": review_count,
                "example": example,
            }
        )
    return merge_duplicate_topics(topics, total_reviews=len(group))


def merge_duplicate_topics(topics: list[dict], total_reviews: int) -> list[dict]:
    """Merge NMF components that map to the same human-readable theme."""
    merged: dict[str, dict] = {}
    for topic in topics:
        label = topic["human_label"]
        if label not in merged:
            merged[label] = {
                "human_label": label,
                "terms": [],
                "review_count": 0,
                "example": topic.get("example"),
            }
        target = merged[label]
        target["review_count"] += topic["review_count"]
        for term in topic["terms"]:
            if term not in target["terms"]:
                target["terms"].append(term)
        if topic["review_count"] > target.get("_largest_component", -1):
            target["example"] = topic.get("example")
            target["_largest_component"] = topic["review_count"]

    ordered = sorted(merged.values(), key=lambda topic: topic["review_count"], reverse=True)
    for rank, topic in enumerate(ordered, start=1):
        topic.pop("_largest_component", None)
        topic["topic_id"] = rank
        topic["share_pct"] = round(100 * topic["review_count"] / max(total_reviews, 1), 1)
        topic["terms"] = topic["terms"][:N_TOP_TERMS]
    return ordered


def compute_pain_points(df: pd.DataFrame) -> dict:
    negative = df[df["is_negative"]].copy()
    lang_counts = negative["language"].value_counts()
    english = negative[negative["language"] == "en"].copy()
    topics = extract_nmf_topics(english)

    return {
        "analysis_language": "English",
        "topics": topics,
        "negative_count": int(len(negative)),
        "english_negative_count": int(len(english)),
        "excluded_from_text_analysis": int(len(negative) - len(english)),
        "lang_counts": {k: int(v) for k, v in lang_counts.items()},
    }


def sample_quotes(df: pd.DataFrame, n: int = 6) -> list[dict]:
    pool = df[(df["is_negative"]) & (df["language"] == "en")].copy()
    pool = pool.sort_values("thumbsUpCount", ascending=False)
    samples = []
    for i, (_, row) in enumerate(pool.head(n).iterrows()):
        samples.append(review_to_quote_dict(row, f"User {chr(65 + i)}"))
    return samples


def _keyword_share(neg_en: pd.DataFrame, keywords: list[str]) -> float:
    if neg_en.empty:
        return 0.0
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(keyword.lower()) for keyword in keywords) + r")(?!\w)",
        re.IGNORECASE,
    )
    return float(neg_en["content"].astype(str).str.contains(pattern, regex=True).mean() * 100)


def build_recommendations(df: pd.DataFrame, pain: dict, volume: dict) -> list[dict]:
    neg_en = df[(df["is_negative"]) & (df["language"] == "en")]
    en_topics = pain.get("topics", [])
    recs: list[dict] = []

    def add(title: str, body: str, priority: str) -> None:
        recs.append({"title": title, "body": body, "priority": priority})

    ban_pct = _keyword_share(neg_en, ["banned", "ban", "suspended", "permanently banned"])
    ai_pct = _keyword_share(neg_en, ["ai", "remix", "generative", "opt out", "opt-out"])
    crash_pct = _keyword_share(
        neg_en, ["crash", "crashes", "lag", "lagging", "freeze", "frozen", "glitch", "bug"]
    )
    views_pct = _keyword_share(
        neg_en, ["0 views", "zero views", "no views", "fyp", "for you", "algorithm", "reach"]
    )
    update_pct = _keyword_share(neg_en, ["update", "after update", "new update", "latest update"])

    if ban_pct >= 8 or any("ban" in t.get("human_label", "").lower() for t in en_topics):
        add(
            "Improve ban transparency & appeals",
            f"About {ban_pct:.0f}% of English 1–2★ reviews mention bans or suspensions. "
            "Provide clearer violation reasons, in-app appeal status, and faster human review for mistaken bans.",
            "High",
        )
    if ai_pct >= 5 or any("ai" in t.get("human_label", "").lower() for t in en_topics[:3]):
        add(
            "Make AI features truly opt-in",
            f"Roughly {ai_pct:.0f}% of negative English reviews reference AI, remix, or data/location controls. "
            "Ship an obvious off-switch, explain data use plainly, and avoid surfacing AI summaries by default.",
            "High",
        )
    if crash_pct >= 10 or any("performance" in t.get("human_label", "").lower() or "Crash" in t.get("human_label", "") for t in en_topics[:4]):
        add(
            "Stabilize core app performance",
            f"Approximately {crash_pct:.0f}% of English negative reviews cite crashes, lag, or bugs. "
            "Prioritize crash-free sessions on mid-range Android devices and add regression tests before releases.",
            "High",
        )
    if views_pct >= 3 or any("reach" in t.get("human_label", "").lower() or "For You" in t.get("human_label", "") for t in en_topics[:4]):
        add(
            "Address creator reach & 0-view reports",
            f"About {views_pct:.0f}% of English negative reviews mention views, FYP, or algorithm issues. "
            "Investigate distribution bugs, communicate known issues, and offer creator-facing diagnostics after upload.",
            "Medium",
        )
    if update_pct >= 8:
        add(
            "Communicate product changes before rollout",
            f"Around {update_pct:.0f}% of negative English reviews tie pain to recent updates. "
            "Use in-app changelogs, optional feature flags, and rollback paths when engagement metrics drop post-release.",
            "Medium",
        )

    if volume.get("pct_negative", 0) >= 25 and len(recs) < 3:
        add(
            "Close the loop on high-visibility complaints",
            f"With {volume['pct_negative']}% of all reviews at 1–2★, prioritize responses on highly upvoted negative threads "
            "and track resolution publicly to rebuild trust.",
            "Medium",
        )

    return recs[:5]


def build_insights(volume: dict, pain: dict, recommendations: list[dict]) -> list[str]:
    insights = [
        f"Analyzed {volume['total_reviews']:,} Google Play reviews ({volume['date_min']} to {volume['date_max']}).",
        f"Overall sentiment sits at {volume['avg_rating']} / 5.0, with {volume['pct_negative']}% of reviews at 1–2 stars — "
        "significant headroom for product and support improvements.",
    ]
    if volume.get("busiest_day"):
        insights.append(
            f"Peak review volume hit {volume['busiest_day_count']:,} posts on {volume['busiest_day']}, "
            "useful for correlating spikes with releases or incidents."
        )

    en_topics = pain.get("topics", [])
    if en_topics:
        themes = [t["human_label"] for t in en_topics[:4]]
        insights.append(
            "Top English pain themes: " + "; ".join(themes) + "."
        )

    daily = volume.get("daily", [])
    if len(daily) >= 14:
        first_week = sum(d["count"] for d in daily[:7])
        last_week = sum(d["count"] for d in daily[-7:])
        if last_week > first_week * 1.1:
            insights.append(
                "Review volume rose in the most recent week — monitor whether rating or topic mix worsened alongside the spike."
            )
        elif last_week < first_week * 0.9:
            insights.append("Review volume eased recently; check if recent fixes correlate with fewer 1–2★ posts.")
        else:
            insights.append("Review volume is relatively steady week-over-week.")

    if recommendations:
        insights.append(
            f"{len(recommendations)} product recommendations below are derived from English negative-review patterns "
            "and interpretable topic-model results."
        )
    return insights


def _apply_chart_style(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    layout = {**PLOTLY_TEMPLATE["layout"], "title": dict(font=dict(size=16, color="#ffffff"), text=title), "height": height}
    fig.update_layout(**layout)
    return fig


def fig_daily_volume(daily: list[dict]) -> go.Figure:
    dates = [d["date"] for d in daily]
    counts = [d["count"] for d in daily]
    fig = go.Figure(
        go.Bar(
            x=dates,
            y=counts,
            marker=dict(color="#fe2c55", line=dict(width=0)),
            name="Reviews",
            hovertemplate="%{x}<br>%{y:,} reviews<extra></extra>",
        )
    )
    return _apply_chart_style(fig, "Daily review volume")


def fig_daily_rating(daily: list[dict]) -> go.Figure:
    dates = [d["date"] for d in daily]
    scores = [round(d["avg_score"], 2) for d in daily]
    fig = go.Figure(
        go.Scatter(
            x=dates,
            y=scores,
            mode="lines",
            line=dict(color="#25f4ee", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(37, 244, 238, 0.12)",
            hovertemplate="%{x}<br>Avg %{y:.2f}★<extra></extra>",
        )
    )
    fig.update_layout(yaxis=dict(range=[1, 5]))
    return _apply_chart_style(fig, "Daily average rating")


def fig_rating_dist(dist: dict) -> go.Figure:
    stars = sorted(dist.keys())
    counts = [dist[s] for s in stars]
    colors = ["#ef4444", "#f97316", "#eab308", "#84cc16", "#22c55e"]
    fig = go.Figure(
        go.Bar(
            x=[f"{s} star" for s in stars],
            y=counts,
            marker_color=colors[: len(stars)],
            hovertemplate="%{x}<br>%{y:,} reviews<extra></extra>",
        )
    )
    return _apply_chart_style(fig, "Rating distribution", height=340)


def fig_topic_terms(topics: list[dict]) -> go.Figure:
    labels = [t["human_label"][:48] for t in topics[:6]]
    counts = [t["review_count"] for t in topics[:6]]
    shares = [t["share_pct"] for t in topics[:6]]
    fig = go.Figure(
        go.Bar(
            x=counts,
            y=labels,
            orientation="h",
            marker=dict(color="#a855f7", line=dict(width=0)),
            customdata=shares,
            hovertemplate="%{y}<br>%{x:,.0f} reviews (%{customdata:.1f}%)<extra></extra>",
        )
    )
    return _apply_chart_style(fig, "English pain themes (1–2★)", height=300)


def _render_topic_cards(topics: list[dict]) -> str:
    cards = []
    for t in topics[:6]:
        ex = t.get("example") or {}
        ex_html = ""
        if ex.get("content"):
            ex_html = (
                f'<p class="topic-example"><span class="ex-label">Example</span> '
                f'“{escape(ex["content"])}”</p>'
            )
        terms = escape(", ".join(t["terms"][:6]))
        cards.append(
            f"""<article class="topic-card">
              <div class="topic-head">
                <span class="topic-pill">Topic {t['topic_id']}</span>
                <span class="topic-weight">{t['review_count']:,} reviews · {t['share_pct']:.1f}%</span>
              </div>
              <h4>{escape(t['human_label'])}</h4>
              <p class="topic-keywords"><strong>Keywords:</strong> {terms}</p>
              {ex_html}
            </article>"""
        )
    chart = pio.to_html(fig_topic_terms(topics), full_html=False, include_plotlyjs=False)
    return f"""<section class="lang-block">
      <h3>English</h3>
      <div class="chart half">{chart}</div>
      <div class="topic-grid">{''.join(cards)}</div>
    </section>"""


def _render_quote_cards(quotes: list[dict]) -> str:
    cards = []
    for q in quotes:
        stars = "★" * q["score"] + "☆" * (5 - q["score"])
        meta = f"{q.get('date', '')} · 👍 {q['thumbsUpCount']:,} found helpful"
        if q.get("language"):
            meta += f" · {q['language'].upper()}"
        cards.append(
            f"""<article class="quote-card">
              <header>
                <span class="quote-user">{q['alias']}</span>
                <span class="quote-stars" title="{q['score']} stars">{stars}</span>
              </header>
              <p class="quote-body">{escape(q['content'])}</p>
              <footer>{meta}</footer>
            </article>"""
        )
    return f'<div class="quote-grid">{"".join(cards)}</div>'


def _render_recommendations(recs: list[dict]) -> str:
    if not recs:
        return "<p class='muted'>No recommendations generated.</p>"
    items = []
    for r in recs:
        pri = r.get("priority", "Medium")
        cls = pri.lower()
        items.append(
            f"""<article class="rec-card {cls}">
              <span class="rec-priority">{pri}</span>
              <h4>{r['title']}</h4>
              <p>{r['body']}</p>
            </article>"""
        )
    return f'<div class="rec-grid">{"".join(items)}</div>'


def build_html_report(df: pd.DataFrame, summary: dict) -> Path:
    volume = summary["volume"]
    pain = summary["pain_points"]
    insights = summary["insights"]
    quotes = summary["sample_quotes"]
    recommendations = summary.get("recommendations", [])

    charts_html = [
        pio.to_html(fig_daily_volume(volume["daily"]), full_html=False, include_plotlyjs="inline"),
        pio.to_html(fig_daily_rating(volume["daily"]), full_html=False, include_plotlyjs=False),
        pio.to_html(fig_rating_dist(volume["rating_distribution"]), full_html=False, include_plotlyjs=False),
    ]

    topics = pain.get("topics", [])
    topic_section = _render_topic_cards(topics) if topics else ""
    five_star_pct = round(
        100 * volume["rating_distribution"].get(5, 0) / max(volume["total_reviews"], 1), 1
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>TikTok Google Play Review Analysis</title>
  <style>
    :root {{
      --bg: #0a0a0a;
      --surface: #141414;
      --surface2: #1c1c1c;
      --border: #2a2a2a;
      --text: #f3f3f3;
      --muted: #9ca3af;
      --pink: #fe2c55;
      --cyan: #25f4ee;
      --purple: #a855f7;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      font-size: 15px;
    }}
    .hero {{
      background: linear-gradient(135deg, #1a0a10 0%, #0a1214 50%, #0a0a0a 100%);
      border-bottom: 1px solid var(--border);
      padding: 2.5rem 1.5rem 2rem;
    }}
    .hero-inner {{ max-width: 1200px; margin: 0 auto; }}
  .hero h1 {{
      margin: 0 0 0.5rem;
      font-size: 2rem;
      font-weight: 700;
      background: linear-gradient(90deg, var(--pink), var(--cyan));
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
    }}
    .hero .sub {{ color: var(--muted); margin: 0; font-size: 0.95rem; }}
    .hero .sub a {{ color: var(--cyan); text-decoration: none; }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 2rem 1.5rem 3rem; }}
    .section {{
      margin-bottom: 2.5rem;
    }}
    .section-title {{
      font-size: 1.35rem;
      font-weight: 600;
      margin: 0 0 1.25rem;
      padding-bottom: 0.5rem;
      border-bottom: 2px solid var(--border);
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }}
    .section-title::before {{
      content: "";
      width: 4px;
      height: 1.2rem;
      background: linear-gradient(var(--pink), var(--cyan));
      border-radius: 2px;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.25rem 1.5rem;
    }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }}
    .kpi {{
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem 1rem;
      text-align: center;
    }}
    .kpi .val {{
      font-size: 1.85rem;
      font-weight: 700;
      color: var(--cyan);
      line-height: 1.2;
    }}
    .kpi .lbl {{ color: var(--muted); font-size: 0.8rem; margin-top: 0.35rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .insight-list {{
      margin: 0;
      padding-left: 1.25rem;
      color: #d1d5db;
    }}
    .insight-list li {{ margin-bottom: 0.65rem; }}
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 1rem;
    }}
    .chart {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 0.75rem;
      overflow: hidden;
    }}
    .chart.full {{ grid-column: 1 / -1; }}
    .lang-block {{ margin-top: 2rem; }}
    .lang-block h3 {{ color: var(--cyan); margin: 0 0 1rem; font-size: 1.1rem; }}
    .topic-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 1rem;
      margin-top: 1rem;
    }}
    .topic-card {{
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.15rem;
    }}
    .topic-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem; }}
    .topic-pill {{ font-size: 0.75rem; color: var(--pink); font-weight: 600; }}
    .topic-weight {{ font-size: 0.75rem; color: var(--muted); }}
    .topic-card h4 {{ margin: 0 0 0.5rem; font-size: 1rem; }}
    .topic-keywords {{ font-size: 0.85rem; color: var(--muted); margin: 0 0 0.5rem; }}
    .topic-example {{ font-size: 0.85rem; color: #c4c4c4; margin: 0; font-style: italic; border-left: 2px solid var(--purple); padding-left: 0.75rem; }}
    .ex-label {{ color: var(--purple); font-style: normal; font-weight: 600; font-size: 0.75rem; }}
    .rec-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 1rem;
    }}
    .rec-card {{
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.15rem 1.25rem;
      border-left: 4px solid var(--muted);
    }}
    .rec-card.high {{ border-left-color: var(--pink); }}
    .rec-card.medium {{ border-left-color: #f59e0b; }}
    .rec-priority {{
      display: inline-block;
      font-size: 0.7rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 0.35rem;
    }}
    .rec-card h4 {{ margin: 0 0 0.5rem; font-size: 1.05rem; }}
    .rec-card p {{ margin: 0; color: #c4c4c4; font-size: 0.92rem; }}
    .quote-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 1rem;
    }}
    .quote-card {{
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.15rem;
      border-top: 3px solid var(--pink);
    }}
    .quote-card header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 0.65rem;
    }}
    .quote-user {{ font-weight: 600; color: var(--cyan); font-size: 0.9rem; }}
    .quote-stars {{ color: #fbbf24; letter-spacing: 1px; font-size: 0.85rem; }}
    .quote-body {{ margin: 0 0 0.75rem; color: #e5e5e5; font-size: 0.92rem; }}
    .quote-card footer {{ font-size: 0.78rem; color: var(--muted); }}
    .methodology {{ font-size: 0.9rem; color: var(--muted); }}
    .muted {{ color: var(--muted); }}
    @media (max-width: 640px) {{
      .hero h1 {{ font-size: 1.5rem; }}
      .kpi .val {{ font-size: 1.5rem; }}
    }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="hero-inner">
      <h1>TikTok — Google Play Review Intelligence</h1>
      <p class="sub">
        <a href="{STORE_URL}">Google Play · US storefront</a> ·
        Data {volume['date_min']} to {volume['date_max']} ·
        Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
      </p>
    </div>
  </header>

  <main class="wrap">
    <section class="section">
      <h2 class="section-title">Executive Summary</h2>
      <div class="kpis">
        <div class="kpi"><div class="val">{volume['total_reviews']:,}</div><div class="lbl">Reviews analyzed</div></div>
        <div class="kpi"><div class="val">{volume['avg_rating']}</div><div class="lbl">Avg rating</div></div>
        <div class="kpi"><div class="val">{volume['pct_negative']}%</div><div class="lbl">1–2 star share</div></div>
        <div class="kpi"><div class="val">{five_star_pct}%</div><div class="lbl">5 star share</div></div>
        <div class="kpi"><div class="val">{pain['english_negative_count']:,}</div><div class="lbl">English negative reviews</div></div>
      </div>
      <div class="card">
        <ul class="insight-list">{"".join(f"<li>{i}</li>" for i in insights)}</ul>
      </div>
    </section>

    <section class="section">
      <h2 class="section-title">Product Recommendations</h2>
      {_render_recommendations(recommendations)}
    </section>

    <section class="section">
      <h2 class="section-title">Review Volume &amp; Trends</h2>
      <div class="chart-grid">
        <div class="chart full">{charts_html[0]}</div>
        <div class="chart">{charts_html[1]}</div>
        <div class="chart">{charts_html[2]}</div>
      </div>
    </section>

    <section class="section">
      <h2 class="section-title">English Pain Points (TF-IDF + NMF · 1–2★ reviews)</h2>
      <p class="muted">Text analysis uses {pain['english_negative_count']:,} English negative reviews. {pain['excluded_from_text_analysis']:,} non-English or ambiguous negative reviews are included in overall KPIs but excluded from topic modeling. Each review is assigned to its strongest NMF topic.</p>
      {topic_section if topic_section else '<p class="muted">Not enough English negative reviews for topic modeling.</p>'}
    </section>

    <section class="section">
      <h2 class="section-title">Representative Negative Reviews</h2>
      <p class="muted">English 1–2★ reviews with the highest community visibility (by helpful votes). Names anonymized.</p>
      {_render_quote_cards(quotes) if quotes else '<p class="muted">No samples available.</p>'}
    </section>

    <section class="section">
      <h2 class="section-title">Methodology</h2>
      <div class="card methodology">
        <p>Reviews were collected from the public Google Play storefront (Playwright session validation + paginated fetch), sorted newest-first, with the scraper configured for a {LOOKBACK_DAYS}-day rolling window. This dataset covers {volume['date_min']} to {volume['date_max']}. Overall rating and volume metrics include every cleaned review. Text was deduplicated and language-tagged with <code>langdetect</code>; short texts can be misclassified. To keep the narrative interpretable, pain points, representative quotes, and product recommendations use only English 1–2★ reviews. Pain themes use TF-IDF features and a six-component NMF model. Each review is assigned to its highest-loading component, duplicate human-readable labels are merged, and the report shows review counts and shares. Recommendations combine these themes with transparent keyword rates. This is not an official Google export; coverage depends on pagination and public-page availability.</p>
      </div>
    </section>
  </main>
</body>
</html>"""

    out = PROJECT_ROOT / "review.html"
    out.write_text(html, encoding="utf-8")
    logger.info("Wrote report to %s", out)
    return out


def analyze() -> Path:
    df = load_reviews()
    df["at"] = pd.to_datetime(df["at"], utc=True)

    volume = compute_volume_metrics(df)
    pain = compute_pain_points(df)
    recommendations = build_recommendations(df, pain, volume)
    insights = build_insights(volume, pain, recommendations)
    quotes = sample_quotes(df)

    summary = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "volume": volume,
        "pain_points": pain,
        "insights": insights,
        "recommendations": recommendations,
        "sample_quotes": quotes,
    }

    summary_path = DATA_DIR / "analysis_summary.json"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote %s", summary_path)

    return build_html_report(df, summary)


def main() -> None:
    path = analyze()
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
