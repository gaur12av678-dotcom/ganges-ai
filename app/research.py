"""Multi-source web research for Ganges AI.

This first version returns search-engine snippets with their source URLs.
It deliberately does not pretend the small scratch-trained model can verify
or synthesize facts reliably.
"""
from __future__ import annotations

from ddgs import DDGS


class ResearchUnavailableError(RuntimeError):
    """Raised when the web search provider cannot return results."""


def research(query: str, max_results: int = 5) -> dict:
    cleaned_query = " ".join(query.split()).strip()
    if not cleaned_query:
        raise ValueError("Research query cannot be empty.")

    try:
        with DDGS() as search:
            results = list(search.text(cleaned_query, max_results=max_results))
    except Exception as exc:
        raise ResearchUnavailableError(
            "Web search is temporarily unavailable. Please try again later."
        ) from exc

    sources = []
    seen_urls = set()
    for item in results:
        url = str(item.get("href") or "").strip()
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("body") or "").strip()
        if not url or not title or url in seen_urls:
            continue
        if not url.startswith(("https://", "http://")):
            continue
        seen_urls.add(url)
        sources.append({
            "title": title[:300],
            "url": url[:2000],
            "snippet": snippet[:1200],
        })

    return {
        "query": cleaned_query,
        "source_count": len(sources),
        "sources": sources,
        "note": (
            "These are search-result excerpts, not independently verified facts. "
            "Open the source links and compare the original pages before relying on them."
        ),
    }
