"""
Migrate to a New Vendor (Portability Proof)
------------------------------------------------
Takes your exported data (my_exported_data.json) and rebuilds full
retrieval capability using ONLY local, open-source tools -- no Pinecone,
no Groq, no Gemini, no vendor of any kind required.

This is the strongest possible proof of "no vendor lock-in": your
corrections and interaction history are not just exportable as text,
they remain fully USABLE (searchable, retrievable) outside every vendor
your original system depended on.

Storage: a local .npz file (embeddings) + a local .json file (metadata).
Search: brute-force cosine similarity, computed locally with numpy.
Embeddings: the same local sentence-transformers model used throughout
this project (no new dependency, no new vendor).

Run with:
    python migrate_to_new_vendor.py
"""

import json
import os

import numpy as np
from sentence_transformers import SentenceTransformer

EXPORTED_FILE = "my_exported_data.json"
VECTOR_STORE_FILE = "portable_vector_store.npz"
METADATA_FILE = "portable_vector_store_metadata.json"

model = SentenceTransformer("all-MiniLM-L6-v2")


def build_local_store():
    if not os.path.exists(EXPORTED_FILE):
        print(f"{EXPORTED_FILE} not found. Run export_data.py first.")
        return

    with open(EXPORTED_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries = data.get("entries", [])
    if not entries:
        print("No entries found in exported data.")
        return

    print(f"Rebuilding a fully vendor-independent vector store from {len(entries)} interactions...")

    prompts = [e["prompt"] for e in entries]
    embeddings = model.encode(prompts, show_progress_bar=True)

    np.savez_compressed(VECTOR_STORE_FILE, embeddings=embeddings)
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Your data now lives in TWO plain local files:")
    print(f"  {VECTOR_STORE_FILE}      (the embeddings)")
    print(f"  {METADATA_FILE}  (the actual prompts, responses, corrections)")
    print("No Pinecone account, no API key, no vendor of any kind is required to use this.")


def search_local_store(query: str, top_k: int = 3):
    if not os.path.exists(VECTOR_STORE_FILE) or not os.path.exists(METADATA_FILE):
        print("No local vector store found. Run build_local_store() first (or just run this script).")
        return []

    stored = np.load(VECTOR_STORE_FILE)["embeddings"]
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        entries = json.load(f)

    query_vec = model.encode([query])[0]

    # Cosine similarity, computed with plain numpy -- no vendor, no external call.
    norms = np.linalg.norm(stored, axis=1) * np.linalg.norm(query_vec)
    norms[norms == 0] = 1e-10  # avoid division by zero
    scores = (stored @ query_vec) / norms

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        entry = entries[idx]
        results.append(
            {
                "score": float(scores[idx]),
                "prompt": entry["prompt"],
                "response": entry["response"],
                "correction": entry.get("correction"),
                "feedback": entry.get("feedback"),
            }
        )
    return results


def main():
    build_local_store()

    print("\n" + "=" * 70)
    print("PROOF: searching your migrated data with ZERO vendor dependency")
    print("=" * 70)

    test_query = "What is FastAPI?"
    print(f"\nSearching for: '{test_query}'\n")
    results = search_local_store(test_query, top_k=3)

    for r in results:
        print(f"Score: {round(r['score'], 3)}  |  Feedback: {r['feedback']}")
        print(f"  Prompt: {r['prompt']}")
        if r.get("correction"):
            print(f"  Stored correction: {r['correction'][:150]}...")
        print()


if __name__ == "__main__":
    main()