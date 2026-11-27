"""
Read-only: print, per source file, the Chroma chunk count and its cache entry.
Does NOT import Jarvis. Paths match Jarvis.py's CHROMA_PATH / INDEX_CACHE.

Usage: python3 inspect_index.py
"""
import json
import os

CHROMA_PATH = os.path.expanduser("~/.jarvis/chroma_db")
INDEX_CACHE = os.path.expanduser("~/.jarvis/index_cache.json")
COLLECTION  = "jarvis_files"


def load_cache() -> dict:
    try:
        with open(INDEX_CACHE, "r") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def main():
    import chromadb

    if not os.path.isdir(CHROMA_PATH):
        print(f"No Chroma directory at {CHROMA_PATH}")
        return
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        col = client.get_collection(COLLECTION)   # does not create anything
    except Exception as e:
        print(f"Collection '{COLLECTION}' not found: {e}")
        return

    cache = load_cache()
    counts = {}
    for meta in col.get(include=["metadatas"]).get("metadatas") or []:
        src = meta.get("source", "<unknown>") if isinstance(meta, dict) else "<unknown>"
        counts[src] = counts.get(src, 0) + 1

    for src in sorted(set(counts) | set(cache)):
        print(f"{src}: chroma_chunks={counts.get(src, 0)} cache={cache.get(src, '<no entry>')}")
    if not counts and not cache:
        print("(empty)")


if __name__ == "__main__":
    main()
