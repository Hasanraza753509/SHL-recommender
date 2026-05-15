"""
build_index.py
Loads catalog.json (or fallback), creates sentence-transformer embeddings,
and saves a FAISS index + metadata to data/.

Run once before starting the API:
    python build_index.py
"""

import json
import pickle
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data"
MODEL_NAME = "all-MiniLM-L6-v2"   # 384-dim, fast, good quality


def load_catalog() -> list[dict]:
    """Load scraped catalog, fall back to bundled data if not available."""
    main_path = DATA_DIR / "catalog.json"
    fallback_path = DATA_DIR / "catalog_fallback.json"

    if main_path.exists():
        with open(main_path) as f:
            data = json.load(f)
        if data:
            print(f"Loaded {len(data)} items from catalog.json")
            return data

    with open(fallback_path) as f:
        data = json.load(f)
    print(f"Using fallback catalog: {len(data)} items")
    return data


def build_document(item: dict) -> str:
    """Create a rich text document for embedding from a catalog item."""
    parts = [item["name"]]

    type_labels = [
        {
            "A": "Ability Aptitude",
            "B": "Biodata Situational Judgement",
            "C": "Competencies",
            "D": "Development 360",
            "E": "Assessment Exercises",
            "K": "Knowledge Skills Technical",
            "M": "Motivation",
            "P": "Personality Behavior",
            "S": "Simulation",
        }.get(t, t)
        for t in item.get("test_types", [])
    ]
    if type_labels:
        parts.append("Type: " + " ".join(type_labels))

    if item.get("description"):
        parts.append(item["description"])

    return " | ".join(parts)


def build_index():
    """Main build function. Saves index and metadata to data/."""
    import faiss
    from sentence_transformers import SentenceTransformer

    catalog = load_catalog()
    model = SentenceTransformer(MODEL_NAME)

    docs = [build_document(item) for item in catalog]

    print(f"Encoding {len(docs)} documents with {MODEL_NAME}…")
    embeddings = model.encode(docs, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    # Inner-product index (cosine similarity because embeddings are normalized)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # Persist
    faiss.write_index(index, str(DATA_DIR / "catalog.faiss"))
    with open(DATA_DIR / "catalog_meta.pkl", "wb") as f:
        pickle.dump(catalog, f)

    print(f"✓ Index built: {index.ntotal} vectors, dim={dim}")
    print(f"  Saved to {DATA_DIR}/catalog.faiss + catalog_meta.pkl")


if __name__ == "__main__":
    build_index()
