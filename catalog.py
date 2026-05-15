"""
catalog.py
Singleton that loads the FAISS index at startup and provides semantic search.
Lazy-loads the SentenceTransformer model on first use.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Optional

import numpy as np

DATA_DIR = Path(__file__).parent / "data"
MODEL_NAME = "all-MiniLM-L6-v2"
_catalog: Optional["CatalogSearch"] = None


class CatalogSearch:
    """Semantic + keyword search over SHL Individual Test Solutions."""

    def __init__(self):
        import faiss
        from sentence_transformers import SentenceTransformer

        faiss_path = DATA_DIR / "catalog.faiss"
        meta_path = DATA_DIR / "catalog_meta.pkl"

        # Build index on-the-fly if it hasn't been built yet
        if not faiss_path.exists() or not meta_path.exists():
            print("Index not found — building now (first-run)…")
            from build_index import build_index
            build_index()

        self.index = faiss.read_index(str(faiss_path))
        with open(meta_path, "rb") as f:
            self.catalog: list[dict] = pickle.load(f)

        self.model = SentenceTransformer(MODEL_NAME)

        # Build quick-lookup dict by name (lowercase) and by URL
        self._by_name: dict[str, dict] = {
            item["name"].lower(): item for item in self.catalog
        }
        self._by_url: dict[str, dict] = {
            item["url"]: item for item in self.catalog
        }

    # ── Public API ────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 10,
        type_filter: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Return up to top_k catalog items most relevant to `query`.
        Optionally filter by test-type codes (e.g. ['A', 'P']).
        """
        vec = self.model.encode([query], normalize_embeddings=True).astype("float32")

        # Over-fetch to account for type filtering
        fetch_k = min(top_k * 4, self.index.ntotal)
        scores, indices = self.index.search(vec, fetch_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = self.catalog[idx]
            if type_filter:
                if not any(t in item.get("test_types", []) for t in type_filter):
                    continue
            results.append({**item, "_score": float(score)})
            if len(results) >= top_k:
                break

        return results

    def lookup_by_name(self, name: str) -> Optional[dict]:
        """Exact or fuzzy name lookup."""
        key = name.lower().strip()
        if key in self._by_name:
            return self._by_name[key]
        # Partial match
        for k, v in self._by_name.items():
            if key in k or k in key:
                return v
        return None

    def lookup_by_url(self, url: str) -> Optional[dict]:
        return self._by_url.get(url)

    def all_items(self) -> list[dict]:
        return self.catalog

    def catalog_summary(self) -> str:
        """One-liner catalog summary for the system prompt."""
        types: dict[str, int] = {}
        for item in self.catalog:
            for t in item.get("test_types", []):
                types[t] = types.get(t, 0) + 1
        breakdown = ", ".join(f"{v} {_TYPE_LABELS.get(k, k)}" for k, v in sorted(types.items()))
        return f"{len(self.catalog)} Individual Test Solutions — {breakdown}."


_TYPE_LABELS = {
    "A": "Ability/Aptitude",
    "B": "Situational Judgement",
    "C": "Competency",
    "D": "Development/360",
    "E": "Exercises",
    "K": "Knowledge/Technical",
    "M": "Motivation",
    "P": "Personality",
    "S": "Simulation",
}


def get_catalog() -> CatalogSearch:
    """Return the singleton CatalogSearch, initializing it if needed."""
    global _catalog
    if _catalog is None:
        _catalog = CatalogSearch()
    return _catalog
