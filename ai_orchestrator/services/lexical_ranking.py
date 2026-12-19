"""BM25 over a bounded, already permission-filtered PostgreSQL candidate set."""
from collections import Counter
import math
import re

from django.contrib.postgres.search import SearchQuery, SearchRank
from django.db.models import F


def tokens(text):
    text = re.sub(r"\b(fy|cy|ay)\s*(?:20)?(\d{2})\b", r"\1\2", text.casefold())
    return re.findall(r"\w+", text)


def bm25_order(query, rows):
    if not rows:
        return []
    terms = set(tokens(query))
    documents = [Counter(tokens(row.search_text or row.content)) for row in rows]
    lengths = [sum(doc.values()) for doc in documents]
    mean_length = max(1, sum(lengths) / len(rows))
    df = Counter(token for doc in documents for token in terms.intersection(doc))
    weights = {term: math.log1p((len(rows) - freq + 0.5) / (freq + 0.5))
               for term, freq in df.items()}

    def score(index):
        doc = documents[index]
        norm = 1.5 * (0.25 + 0.75 * lengths[index] / mean_length)
        return sum(weights[t] * doc[t] * 2.5 / (doc[t] + norm)
                   for t in sorted(weights.keys() & doc.keys()))

    return [rows[i] for i in sorted(range(len(rows)), key=score, reverse=True)]


def lexical_candidates(queryset, query, limit, *, use_bm25):
    def search(expression, count, *, include_text=False):
        qs = queryset
        if include_text:
            qs = qs.defer(None).defer("embedding", "search_vector")
        return list(qs.filter(search_vector=expression)
                    .annotate(search_rank=SearchRank(F("search_vector"), expression))
                    .order_by("-search_rank", "id")[:count])

    strict = SearchQuery(query, config="english", search_type="websearch")
    if not use_bm25 or re.search(r'"|(?:^|\s)-\w|\bOR\b', query):
        return search(strict, limit)

    # Keep exact matches ahead of the broader branch. Never relax database
    # filters or an explicit phrase/exclusion to compensate for an empty hit set.
    exact = search(strict, limit, include_text=True)
    ordered = bm25_order(query, exact)
    if len(ordered) >= limit:
        return ordered
    words = list(dict.fromkeys(re.findall(r"\w{2,}", query.casefold())))[:24]
    if len(words) < 2:
        return ordered
    broad = SearchQuery(" OR ".join(words), config="english", search_type="websearch")
    pool = search(broad, min(500, max(60, limit * 3)), include_text=True)
    seen = {row.pk for row in exact}
    extra = bm25_order(query, [row for row in pool if row.pk not in seen])
    for row in extra:
        row.lexical_relaxed = True
    return (ordered + extra)[:limit]
