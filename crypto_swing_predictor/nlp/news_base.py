"""
News-based features dla intraday prediction.

ARCHITEKTURA:
  1. News Ingestion - łapanie newsów (RSS, API, scraping)
  2. Ticker Matching - który news dotyczy którego ticker'a
  3. Sentiment Scoring - FinBERT classification
  4. Novelty Detection - "ten news już był" (deduplication)
  5. Relevance Filtering - "to fluff czy market-moving"
  6. Aggregation - per ticker, per timestamp -> features

KLUCZOWE WYZWANIA:
  - Latency: news musi być przetworzony przed cena zareaguje (sekundy do minut)
  - Timestamp publikacji != timestamp dostępności (ważne dla treningu!)
  - Same headline vs full article - różne sygnały
  - Reuters vs random blog - różne wagi
  - Same news, różne wyceny: "Beat earnings BUT lowered guidance" - mixed signal
"""
from __future__ import annotations
import logging
import re
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================
# DATA STRUCTURES
# ============================================================
@dataclass
class NewsItem:
    """Pojedynczy news item."""
    timestamp: datetime          # KIEDY NEWS SIĘ POJAWIŁ (UTC)
    headline: str
    body: Optional[str] = None
    source: str = "unknown"
    url: Optional[str] = None
    tickers: list[str] = field(default_factory=list)  # zlinkowane tickery
    raw_id: Optional[str] = None
    # Wypełnione przez pipeline:
    sentiment: Optional[float] = None        # -1 (bearish) ... +1 (bullish)
    sentiment_confidence: Optional[float] = None
    relevance: Optional[float] = None        # 0..1
    novelty: Optional[float] = None          # 0..1, 1 = całkowicie nowy
    category: Optional[str] = None
    embedding: Optional[np.ndarray] = None   # do dedup i nowelty

    def hash_id(self) -> str:
        """Stabilne ID na podstawie content."""
        if self.raw_id:
            return self.raw_id
        content = f"{self.timestamp.isoformat()}|{self.headline}|{self.source}"
        return hashlib.md5(content.encode()).hexdigest()


# ============================================================
# TICKER MATCHING
# ============================================================
class TickerMatcher:
    """
    Mapuje newsy do tickerów.

    Naive: regex na ticker symbols + nazwy firm.
    Lepsze: NER + entity linking (spaCy z ticker dictionary).
    Najlepsze: model fine-tuned (Llama z funkcją search po znanej liście).

    Tu zaczynamy od regex+aliases, łatwo wymienić na lepsze później.
    """

    def __init__(self, ticker_aliases: dict[str, list[str]]):
        """
        ticker_aliases: {'AAPL': ['Apple', 'Apple Inc', 'iPhone maker'], ...}
        """
        self.aliases = ticker_aliases
        # Compile regex patterns - case insensitive, word boundaries
        self._compile_patterns()

    def _compile_patterns(self):
        self.patterns: dict[str, re.Pattern] = {}
        for ticker, aliases in self.aliases.items():
            # Ticker sam (z $ lub w nawiasach lub jako $TICKER) + aliases
            terms = [re.escape(ticker)] + [re.escape(a) for a in aliases]
            # \b dla nazw firm, ale tickery mogą być w $AAPL lub (AAPL)
            pattern = r"(?:\$" + re.escape(ticker) + r"\b|\b" + r"\b|\b".join(terms) + r"\b)"
            self.patterns[ticker] = re.compile(pattern, re.IGNORECASE)

    def match(self, text: str) -> list[str]:
        """Zwraca listę tickerów wzmiankowanych w tekście."""
        if not text:
            return []
        matched = []
        for ticker, pattern in self.patterns.items():
            if pattern.search(text):
                matched.append(ticker)
        return matched


# Domyślne aliasy dla głównych tickerów
DEFAULT_TICKER_ALIASES: dict[str, list[str]] = {
    "AAPL": ["Apple", "Apple Inc", "iPhone maker"],
    "MSFT": ["Microsoft", "Microsoft Corp"],
    "NVDA": ["Nvidia", "NVIDIA"],
    "GOOGL": ["Google", "Alphabet", "Alphabet Inc"],
    "AMZN": ["Amazon", "Amazon.com"],
    "META": ["Meta Platforms", "Facebook", "Instagram parent"],
    "TSLA": ["Tesla", "Tesla Inc", "Tesla Motors"],
    "JPM": ["JPMorgan", "JP Morgan", "JPMorgan Chase"],
    "BAC": ["Bank of America", "BofA"],
    "GS": ["Goldman Sachs", "Goldman"],
    "MS": ["Morgan Stanley"],
    "WFC": ["Wells Fargo"],
    "UNH": ["UnitedHealth", "UnitedHealth Group"],
    "JNJ": ["Johnson & Johnson", "J&J"],
    "LLY": ["Eli Lilly", "Lilly"],
    "PFE": ["Pfizer"],
    "WMT": ["Walmart", "Wal-Mart"],
    "COST": ["Costco"],
    "HD": ["Home Depot"],
    "MCD": ["McDonald's", "McDonalds"],
    "NKE": ["Nike"],
    "XOM": ["Exxon", "ExxonMobil", "Exxon Mobil"],
    "CVX": ["Chevron"],
    "CAT": ["Caterpillar"],
    "BA": ["Boeing"],
    "GE": ["General Electric"],
}


# ============================================================
# SENTIMENT SCORING (FinBERT wrapper)
# ============================================================
class SentimentScorer:
    """
    Wrapper na model klasyfikacji sentymentu.

    Domyślnie FinBERT (ProsusAI/finbert) - finance-specific.
    Klasy: positive / neutral / negative.

    Konwersja na continuous score:
        sentiment = P(positive) - P(negative)
        confidence = max(P) - 1/3 (margines nad uniform)
    """

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        device: Optional[str] = None,
        batch_size: int = 16,
        max_length: int = 256,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None
        self._tokenizer = None
        self._device = device

    def _lazy_load(self):
        """Lazy load żeby import modułu był szybki."""
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)

            if self._device is None:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = self._model.to(self._device)
            self._model.eval()
            self._torch = torch

            # Mapowanie klas FinBERT
            label2id = self._model.config.label2id  # {'positive': 0, 'negative': 1, 'neutral': 2}
            id2label = self._model.config.id2label
            self._pos_idx = label2id.get("positive", 0)
            self._neg_idx = label2id.get("negative", 1)
            self._neu_idx = label2id.get("neutral", 2)
            logger.info(f"Loaded {self.model_name} on {self._device}, labels: {id2label}")
        except ImportError:
            raise ImportError(
                "Install: pip install transformers torch --break-system-packages"
            )

    def score(self, texts: list[str]) -> pd.DataFrame:
        """
        Returns DataFrame: ['sentiment', 'confidence', 'p_pos', 'p_neg', 'p_neu']
        """
        self._lazy_load()
        torch = self._torch

        results: list[dict] = []
        for batch_start in range(0, len(texts), self.batch_size):
            batch = texts[batch_start : batch_start + self.batch_size]
            inputs = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self._device)

            with torch.no_grad():
                outputs = self._model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu().numpy()

            for p in probs:
                p_pos = float(p[self._pos_idx])
                p_neg = float(p[self._neg_idx])
                p_neu = float(p[self._neu_idx])
                sentiment = p_pos - p_neg
                confidence = max(p_pos, p_neg, p_neu) - 1.0 / 3.0
                results.append({
                    "sentiment": sentiment,
                    "confidence": confidence,
                    "p_pos": p_pos,
                    "p_neg": p_neg,
                    "p_neu": p_neu,
                })

        return pd.DataFrame(results)


# ============================================================
# RELEVANCE & NOVELTY (lekkie heurystyki + embeddings)
# ============================================================
class RelevanceFilter:
    """
    Czy news jest "market-moving" czy fluff?

    Heurystyki:
      - Keywords: earnings, guidance, M&A, downgrade, upgrade,
                  recall, lawsuit, FDA, fed, ...
      - Source weight (Reuters > random blog)
      - Length, specificity
    """

    HIGH_IMPACT_KEYWORDS = [
        # Earnings
        "earnings", "beat", "miss", "guidance", "eps", "revenue",
        "quarterly", "results", "outlook", "forecast",
        # M&A
        "acquisition", "merger", "acquires", "to buy", "buyout",
        "takeover", "bid",
        # Analyst
        "upgrade", "downgrade", "price target", "rating",
        "outperform", "underperform", "buy rating", "sell rating",
        # Regulatory
        "fda approval", "fda rejection", "antitrust", "investigation",
        "subpoena", "settlement", "lawsuit",
        # Insider/ownership
        "insider", "stake", "stake increase", "activist",
        # Macro
        "fed", "fomc", "rate hike", "rate cut", "cpi", "inflation",
        # Product
        "recall", "launch", "unveil", "patent",
        # Market
        "halt", "circuit breaker", "delisted", "split",
    ]

    SOURCE_WEIGHTS = {
        "reuters": 1.0, "bloomberg": 1.0, "wsj": 0.95,
        "ft": 0.9, "cnbc": 0.85, "marketwatch": 0.8,
        "benzinga": 0.7, "finnhub": 0.6, "seeking alpha": 0.5,
        "twitter": 0.3, "reddit": 0.3, "rss_general": 0.4,
    }

    def __init__(self):
        self._kw_pattern = re.compile(
            r"\b(" + "|".join(re.escape(k) for k in self.HIGH_IMPACT_KEYWORDS) + r")\b",
            re.IGNORECASE,
        )

    def score(self, item: NewsItem) -> float:
        text = (item.headline or "") + " " + (item.body or "")
        if not text.strip():
            return 0.0

        # Keyword density
        n_kw = len(self._kw_pattern.findall(text))
        n_words = max(len(text.split()), 1)
        kw_density = min(n_kw / max(n_words / 50, 1), 1.0)

        # Source weight
        source_weight = self.SOURCE_WEIGHTS.get(item.source.lower(), 0.5)

        # Has tickers?
        has_tickers = 1.0 if item.tickers else 0.3

        return float(kw_density * 0.5 + source_weight * 0.3 + has_tickers * 0.2)


class NoveltyDetector:
    """
    Detekcja czy news jest nowy czy duplikat/recycle.

    Strategia: hash headline (po normalizacji) + embedding similarity
    do okna ostatnich N newsów.
    """

    def __init__(self, similarity_window_minutes: int = 120, threshold: float = 0.85):
        self.window_minutes = similarity_window_minutes
        self.threshold = threshold
        self._recent: list[tuple[datetime, str, np.ndarray | None]] = []

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def score(self, item: NewsItem) -> float:
        """Returns 0..1, 1 = całkowicie nowy."""
        # Cleanup window
        cutoff = item.timestamp.timestamp() - self.window_minutes * 60
        self._recent = [(t, h, e) for t, h, e in self._recent if t.timestamp() >= cutoff]

        norm = self._normalize(item.headline or "")
        if not norm:
            return 0.0

        # Exact match check
        for _, h, _ in self._recent:
            if h == norm:
                self._recent.append((item.timestamp, norm, item.embedding))
                return 0.0

        # Embedding similarity (jeśli mamy)
        if item.embedding is not None:
            for _, _, emb in self._recent:
                if emb is None:
                    continue
                cos_sim = float(np.dot(item.embedding, emb) /
                                (np.linalg.norm(item.embedding) * np.linalg.norm(emb) + 1e-9))
                if cos_sim > self.threshold:
                    self._recent.append((item.timestamp, norm, item.embedding))
                    return max(0.0, 1.0 - cos_sim)

        self._recent.append((item.timestamp, norm, item.embedding))
        return 1.0


# ============================================================
# AGGREGATION TO PER-TICKER FEATURES
# ============================================================
def aggregate_news_to_features(
    news_items: list[NewsItem],
    bar_index: pd.DatetimeIndex,
    ticker: str,
    window_minutes: int = 60,
    decay_minutes: int = 30,
) -> pd.DataFrame:
    """
    Z listy newsów buduje features per bar dla danego tickera.

    Optymalizowane: zamiast O(n_bars * n_news) używamy posortowanych wskaźników
    i incrementalnie suwamy okno [t-window, t].

    Output columns:
      - news_count, news_sentiment_weighted, news_sentiment_max,
        news_relevance_max, news_novelty_avg,
        has_high_impact_news, minutes_since_last_news
    """
    if bar_index.tz is None:
        bar_index = bar_index.tz_localize("UTC")

    out_cols = [
        "news_count", "news_sentiment_weighted", "news_sentiment_max",
        "news_relevance_max", "news_novelty_avg",
        "has_high_impact_news", "minutes_since_last_news",
    ]

    # Filter relevantne newsy + sortuj
    relevant = [n for n in news_items if ticker in n.tickers]
    if not relevant:
        return pd.DataFrame(0.0, index=bar_index, columns=out_cols)

    relevant.sort(key=lambda n: n.timestamp)

    # Build news arrays
    news_ts = pd.to_datetime([n.timestamp for n in relevant], utc=True)
    news_sent = np.array([n.sentiment if n.sentiment is not None else 0.0 for n in relevant])
    news_conf = np.array([n.sentiment_confidence if n.sentiment_confidence is not None else 0.0 for n in relevant])
    news_rel = np.array([n.relevance if n.relevance is not None else 0.5 for n in relevant])
    news_nov = np.array([n.novelty if n.novelty is not None else 1.0 for n in relevant])

    # Sliding window via two pointers
    bar_arr = bar_index.values  # numpy datetime64
    news_arr = news_ts.values
    window_td = np.timedelta64(window_minutes, "m")

    n_bars = len(bar_arr)
    n_news = len(news_arr)

    # searchsorted dla każdego bar_t: znajdź indeks pierwszego newsa w oknie
    # Window = (bar_t - window, bar_t]
    left_idxs = np.searchsorted(news_arr, bar_arr - window_td, side="right")
    right_idxs = np.searchsorted(news_arr, bar_arr, side="right")  # inclusive

    out_data = np.zeros((n_bars, 7))
    out_data[:, 6] = 9999.0  # default minutes_since_last_news

    last_news_idx = -1
    for i in range(n_bars):
        l, r = left_idxs[i], right_idxs[i]
        if r > 0:
            last_news_idx = r - 1
            if last_news_idx >= 0:
                ts_last = news_arr[last_news_idx]
                mins = (bar_arr[i] - ts_last) / np.timedelta64(1, "m")
                out_data[i, 6] = float(mins)

        if l == r:
            continue  # no news in window

        # Time-decay weights
        ages_min = (bar_arr[i] - news_arr[l:r]) / np.timedelta64(1, "m")
        decay = np.exp(-ages_min / decay_minutes)
        quality = news_conf[l:r] * news_rel[l:r] * news_nov[l:r]
        weights = decay * quality

        sent_slice = news_sent[l:r]
        rel_slice = news_rel[l:r]
        nov_slice = news_nov[l:r]

        out_data[i, 0] = r - l  # news_count
        if weights.sum() > 0:
            out_data[i, 1] = (sent_slice * weights).sum() / weights.sum()
        max_abs = np.argmax(np.abs(sent_slice))
        out_data[i, 2] = sent_slice[max_abs]
        out_data[i, 3] = rel_slice.max()
        out_data[i, 4] = nov_slice.mean()
        out_data[i, 5] = float((rel_slice > 0.7).any())

    return pd.DataFrame(out_data, index=bar_index, columns=out_cols)


# ============================================================
# E2E PIPELINE
# ============================================================
def process_news_batch(
    news_items: list[NewsItem],
    sentiment_scorer: SentimentScorer | None = None,
    ticker_matcher: TickerMatcher | None = None,
    relevance_filter: RelevanceFilter | None = None,
    novelty_detector: NoveltyDetector | None = None,
) -> list[NewsItem]:
    """End-to-end processing batcha newsów - dodaje sentiment/relevance/novelty."""
    if sentiment_scorer is None:
        sentiment_scorer = SentimentScorer()
    if ticker_matcher is None:
        ticker_matcher = TickerMatcher(DEFAULT_TICKER_ALIASES)
    if relevance_filter is None:
        relevance_filter = RelevanceFilter()
    if novelty_detector is None:
        novelty_detector = NoveltyDetector()

    # Sort chronologically (novelty potrzebuje porządku!)
    news_items = sorted(news_items, key=lambda n: n.timestamp)

    # Ticker matching
    for n in news_items:
        text = (n.headline or "") + " " + (n.body or "")
        if not n.tickers:
            n.tickers = ticker_matcher.match(text)

    # Sentiment - batch
    headlines = [(n.headline or "") for n in news_items]
    if headlines:
        sent_df = sentiment_scorer.score(headlines)
        for n, (_, row) in zip(news_items, sent_df.iterrows()):
            n.sentiment = float(row["sentiment"])
            n.sentiment_confidence = float(row["confidence"])

    # Relevance i novelty (sequential)
    for n in news_items:
        n.relevance = relevance_filter.score(n)
        n.novelty = novelty_detector.score(n)

    return news_items


# ============================================================
# SMOKE TEST (bez modelu - tylko struktura)
# ============================================================
if __name__ == "__main__":
    matcher = TickerMatcher(DEFAULT_TICKER_ALIASES)

    test_headlines = [
        "Apple beats Q4 earnings, raises guidance for fiscal 2026",
        "Tesla recalls 1.2M vehicles over autopilot software",
        "Goldman Sachs upgrades $NVDA to Strong Buy, price target $200",
        "Random news about weather in Florida",
        "Microsoft and OpenAI announce strategic partnership extension",
    ]

    print("=== TICKER MATCHING TEST ===")
    for h in test_headlines:
        tickers = matcher.match(h)
        print(f"  [{', '.join(tickers) if tickers else 'NONE'}] {h}")

    print("\n=== RELEVANCE TEST ===")
    rf = RelevanceFilter()
    for h in test_headlines:
        item = NewsItem(
            timestamp=datetime.now(timezone.utc),
            headline=h,
            source="reuters",
            tickers=matcher.match(h),
        )
        score = rf.score(item)
        print(f"  {score:.3f}  {h}")

    print("\n=== NOVELTY TEST ===")
    nd = NoveltyDetector()
    base_t = datetime.now(timezone.utc)
    items = [
        NewsItem(timestamp=base_t, headline="Apple beats Q4 earnings"),
        NewsItem(timestamp=base_t + pd.Timedelta(minutes=5), headline="Apple beats Q4 earnings"),
        NewsItem(timestamp=base_t + pd.Timedelta(minutes=10), headline="Tesla announces new factory"),
    ]
    for item in items:
        nov = nd.score(item)
        print(f"  novelty={nov:.2f}  {item.headline}")
