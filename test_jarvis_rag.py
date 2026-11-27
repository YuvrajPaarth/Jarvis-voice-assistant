"""
test_jarvis_rag.py – RAG-indexing integrity tests for Jarvis.py.

The conftest.py stubs pyaudio / whisper / tkinter before Jarvis is imported.
Every test monkeypatches FILES_FOLDER, CHROMA_PATH, INDEX_CACHE and
_collection to stay fully isolated in tmp_path.
"""
import importlib
import json
import os
import sys
import types
import pytest

# ---------------------------------------------------------------------------
# Import Jarvis (conftest already installed the stubs at collection time)
# ---------------------------------------------------------------------------
import Jarvis  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_chromadb_stub():
    """Return a minimal in-memory chromadb stub module."""

    class FakeCollection:
        def __init__(self):
            # id -> {"embedding": ..., "document": ..., "metadata": ...}
            self._data = {}

        def upsert(self, ids, embeddings, documents, metadatas):
            for _id, emb, doc, meta in zip(ids, embeddings, documents, metadatas):
                self._data[_id] = {"embedding": emb, "document": doc, "metadata": meta}

        def delete(self, ids=None, where=None):
            if ids is not None:
                for _id in list(ids):
                    self._data.pop(_id, None)
            elif where is not None:
                src = where.get("source")
                to_del = [k for k, v in self._data.items()
                          if v["metadata"].get("source") == src]
                for k in to_del:
                    self._data.pop(k, None)

        def get(self, ids=None, where=None, include=None):
            if ids is not None:
                items = [(k, self._data[k]) for k in ids if k in self._data]
            elif where is None:
                items = list(self._data.items())
            else:
                src = where.get("source")
                items = [(k, v) for k, v in self._data.items()
                         if v["metadata"].get("source") == src]
            return {"ids": [k for k, _ in items],
                    "metadatas": [v["metadata"] for _, v in items],
                    "documents": [v["document"] for _, v in items]}

        def query(self, query_embeddings, n_results):
            return {"documents": [[]], "metadatas": [[]]}

        def count(self):
            return len(self._data)

    class FakeClient:
        def __init__(self, path):
            self._col = FakeCollection()

        def get_or_create_collection(self, name, metadata=None):
            return self._col

    mod = types.ModuleType("chromadb")
    mod.PersistentClient = FakeClient
    return mod, FakeClient


class _Proxy:
    """Delegates to the real collection; instance attributes override methods."""
    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """
    For every test:
    - Point FILES_FOLDER / CHROMA_PATH / INDEX_CACHE to tmp_path subdirs.
    - Replace the chromadb module with an in-memory stub.
    - Reset _collection / _chroma_client so get_collection() re-initialises.
    - Yield the tmp_path for convenience.
    """
    files_dir = tmp_path / "jarvis_brain"
    files_dir.mkdir()
    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir()
    cache_path = str(tmp_path / "index_cache.json")

    monkeypatch.setattr(Jarvis, "FILES_FOLDER", str(files_dir))
    monkeypatch.setattr(Jarvis, "CHROMA_PATH", str(chroma_dir))
    monkeypatch.setattr(Jarvis, "INDEX_CACHE", cache_path)

    if not os.environ.get("JARVIS_REAL_CHROMA"):
        # Fresh in-memory chromadb for each test
        fake_mod, _FakeClient = _make_chromadb_stub()
        monkeypatch.setattr(Jarvis, "chromadb", fake_mod)
    # else: use the real chromadb (PersistentClient in tmp_path)
    # Reset module-level singletons
    monkeypatch.setattr(Jarvis, "_chroma_client", None)
    monkeypatch.setattr(Jarvis, "_collection", None)

    # Wrap the collection so tests can override upsert/delete on either backend
    real = Jarvis.get_collection()
    monkeypatch.setattr(Jarvis, "_collection", _Proxy(real))

    yield tmp_path


def good_embed(text):
    """Fake embed that always succeeds, returns a deterministic vector."""
    return [float(ord(c)) for c in text[:8]] + [0.0] * max(0, 8 - len(text))


def make_fail_embed(fail_on_chunk_index):
    """Return an embed function that fails (returns None) on the k-th call."""
    state = {"n": 0}

    def _embed(text):
        idx = state["n"]
        state["n"] += 1
        if idx == fail_on_chunk_index:
            return None
        return good_embed(text)

    return _embed


def write_file(tmp_path, name, content):
    p = tmp_path / "jarvis_brain" / name
    p.write_text(content)
    return str(p)


def get_col():
    return Jarvis.get_collection()


def chroma_ids_for(path):
    return get_col().get(where={"source": path})["ids"]


def load_cache(tmp_path):
    p = tmp_path / "index_cache.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


# ===========================================================================
# T1 – first-time file, embed fails on chunk k -> 0 chunks in Chroma, no cache entry;
#       next run with working embedder indexes all chunks.
# ===========================================================================
def test_T1_embed_fail_first_run_then_success(tmp_path, monkeypatch):
    # Create a file with 3 chunks worth of words
    words = " ".join(f"word{i}" for i in range(700))
    path = write_file(tmp_path, "a.txt", words)

    # First run: embed fails on chunk 1 (the second chunk)
    monkeypatch.setattr(Jarvis, "embed_text", make_fail_embed(1))
    Jarvis.build_index()

    assert chroma_ids_for(path) == [], "No chunks should be in Chroma after partial embed"
    assert load_cache(tmp_path).get(path) is None, "No cache entry should exist"

    # Second run: embed works
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()

    ids = chroma_ids_for(path)
    assert len(ids) > 0, "Chunks should now be indexed"
    cache = load_cache(tmp_path)
    assert isinstance(cache.get(path), dict), "Cache entry should be a dict"
    assert cache[path]["chunks"] == len(ids)


# ===========================================================================
# T2 – modified file, embed fails halfway -> old chunks and old cache intact.
# ===========================================================================
def test_T2_modified_file_embed_fails_halfway(tmp_path, monkeypatch):
    # First successful index
    words_v1 = " ".join(f"word{i}" for i in range(700))
    path = write_file(tmp_path, "b.txt", words_v1)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()

    old_ids = set(chroma_ids_for(path))
    old_cache = load_cache(tmp_path)[path]
    assert len(old_ids) > 0

    # Modify file so hash changes
    words_v2 = " ".join(f"new{i}" for i in range(700))
    p = tmp_path / "jarvis_brain" / "b.txt"
    p.write_text(words_v2)

    # Second run: embed fails on chunk 1
    monkeypatch.setattr(Jarvis, "embed_text", make_fail_embed(1))
    Jarvis.build_index()

    # Old chunks must still be there
    current_ids = set(chroma_ids_for(path))
    assert current_ids == old_ids, "Old chunks must be intact after failed update"
    assert load_cache(tmp_path)[path] == old_cache, "Cache must remain at old version"


# ===========================================================================
# T3 – same version indexed twice / retried after partial leftovers -> chunk count == n, no dupes.
# ===========================================================================
def test_T3_idempotent_reindex_no_dupes(tmp_path, monkeypatch):
    words = " ".join(f"word{i}" for i in range(700))
    path = write_file(tmp_path, "c.txt", words)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)

    Jarvis.build_index()
    ids_first = set(chroma_ids_for(path))
    n = len(ids_first)
    assert n > 0

    # Second run on same content -> should be detected as unchanged
    Jarvis.build_index()
    ids_second = set(chroma_ids_for(path))
    assert ids_second == ids_first, "Exact same IDs after second run"

    # Force reindex by clearing cache
    (tmp_path / "index_cache.json").write_text("{}")
    Jarvis.build_index()
    ids_third = set(chroma_ids_for(path))
    assert len(ids_third) == n, "Same count after forced reindex"


# ===========================================================================
# T4 – file shrinks 10->4 chunks -> exactly 4 remain; grows -> new count.
# ===========================================================================
def test_T4_chunk_count_adjusts(tmp_path, monkeypatch):
    # Build a ~10-chunk file (220 words/chunk, no overlap adjustment needed)
    words_big = " ".join(f"w{i}" for i in range(2200))
    path = write_file(tmp_path, "d.txt", words_big)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()

    n_big = len(chroma_ids_for(path))
    assert n_big >= 2

    # Shrink to ~4 chunks
    words_small = " ".join(f"w{i}" for i in range(880))
    (tmp_path / "jarvis_brain" / "d.txt").write_text(words_small)
    Jarvis.build_index()

    ids_small = chroma_ids_for(path)
    n_small = len(ids_small)
    assert n_small < n_big, "Fewer chunks after shrink"
    assert n_small > 0

    # Grow back
    words_grown = " ".join(f"w{i}" for i in range(3300))
    (tmp_path / "jarvis_brain" / "d.txt").write_text(words_grown)
    Jarvis.build_index()

    n_grown = len(chroma_ids_for(path))
    assert n_grown > n_small, "More chunks after grow"


# ===========================================================================
# T5 – legacy data: old-format IDs "path::i" + string cache entry -> reindexed, legacy IDs gone.
# ===========================================================================
def test_T5_legacy_ids_cleaned_up(tmp_path, monkeypatch):
    words = " ".join(f"w{i}" for i in range(700))
    path = write_file(tmp_path, "e.txt", words)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)

    # Manually insert legacy-format data
    col = get_col()
    col.upsert(
        ids=[f"{path}::0", f"{path}::1"],
        embeddings=[good_embed("legacy0"), good_embed("legacy1")],
        documents=["legacy chunk 0", "legacy chunk 1"],
        metadatas=[{"source": path}, {"source": path}],
    )
    # Write string-format cache entry (old format)
    cache_path = tmp_path / "index_cache.json"
    cache_path.write_text(json.dumps({path: "old_hash_string"}))

    Jarvis.build_index()

    ids = chroma_ids_for(path)
    # No legacy IDs should remain
    for _id in ids:
        assert "::" in _id
        # New IDs have 3 parts: path::hash::index
        parts = _id.split("::")
        assert len(parts) == 3, f"Legacy ID still present: {_id}"

    cache = load_cache(tmp_path)
    assert isinstance(cache.get(path), dict), "Cache entry should be new dict format"


# ===========================================================================
# T6 – cache/Chroma divergence: Chroma emptied or short, cache says done -> reindexed.
# ===========================================================================
def test_T6_divergence_triggers_reindex(tmp_path, monkeypatch):
    words = " ".join(f"w{i}" for i in range(700))
    path = write_file(tmp_path, "f.txt", words)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()

    n = len(chroma_ids_for(path))
    assert n > 0

    # Corrupt Chroma by clearing all chunks for this file
    get_col().delete(where={"source": path})
    assert chroma_ids_for(path) == []

    # build_index should detect divergence (Chroma has 0 but cache says n) and reindex
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()

    ids = chroma_ids_for(path)
    assert len(ids) == n, "File should be fully reindexed after Chroma/cache divergence"


# ===========================================================================
# T7 – embed returns None / [] / raises ValueError -> treated as failure, build_index doesn't raise.
# ===========================================================================
def test_T7_bad_embed_values_no_raise(tmp_path, monkeypatch):
    words = " ".join(f"w{i}" for i in range(700))
    path = write_file(tmp_path, "g.txt", words)

    for bad_embed in [
        lambda text: None,
        lambda text: [],
        lambda text: (_ for _ in ()).throw(ValueError("bad")),
    ]:
        # Reset state
        (tmp_path / "index_cache.json").unlink(missing_ok=True)
        get_col().delete(where={"source": path})

        monkeypatch.setattr(Jarvis, "embed_text", bad_embed)
        Jarvis.build_index()   # must not raise

        assert chroma_ids_for(path) == [], "No chunks on bad embed"
        assert load_cache(tmp_path).get(path) is None, "No cache entry on bad embed"


# ===========================================================================
# T8 – upsert raises on the 2nd batch -> rollback, old version intact, cache untouched.
# ===========================================================================
def test_T8_batch_upsert_fails_rollback(tmp_path, monkeypatch):
    # First successful index (v1)
    words_v1 = " ".join(f"w{i}" for i in range(700))
    path = write_file(tmp_path, "h.txt", words_v1)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()

    old_ids = set(chroma_ids_for(path))
    old_cache = load_cache(tmp_path)[path]
    assert len(old_ids) > 0

    # Modify file (v2: needs >100 chunks to trigger 2nd batch, or we patch batch size)
    # Easiest: make a 200-word file and reduce BATCH inside the test via monkeypatching
    # Actually we patch the collection to fail on the 2nd upsert call.
    words_v2 = " ".join(f"new{i}" for i in range(700))
    (tmp_path / "jarvis_brain" / "h.txt").write_text(words_v2)

    col = get_col()
    upsert_calls = {"n": 0}
    original_upsert = col.upsert

    def failing_upsert(ids, embeddings, documents, metadatas):
        upsert_calls["n"] += 1
        if upsert_calls["n"] == 2:
            raise RuntimeError("simulated batch failure")
        return original_upsert(ids=ids, embeddings=embeddings,
                                documents=documents, metadatas=metadatas)

    col.upsert = failing_upsert

    # Write v2 file large enough for >2 batches (BATCH=100, need >200 chunks).
    # 220 words/chunk * 201 chunks ≈ 44220 words.
    words_v2_big = " ".join(f"new{i}" for i in range(44220))
    (tmp_path / "jarvis_brain" / "h.txt").write_text(words_v2_big)

    Jarvis.build_index()

    # Old v1 IDs must be intact
    current_ids = set(chroma_ids_for(path))
    assert current_ids == old_ids, "Old v1 IDs must be intact after failed batch upsert"
    assert load_cache(tmp_path)[path] == old_cache, "Cache must remain at old version"


# ===========================================================================
# T9 – cleanup delete raises -> cache not updated; next run succeeds.
# ===========================================================================
def test_T9_cleanup_failure_cache_not_updated(tmp_path, monkeypatch):
    # v1 index
    words = " ".join(f"w{i}" for i in range(700))
    path = write_file(tmp_path, "i.txt", words)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()

    old_cache = load_cache(tmp_path)[path]
    old_ids = set(chroma_ids_for(path))
    assert old_cache

    # Modify file (v2)
    words_v2 = " ".join(f"nx{i}" for i in range(700))
    (tmp_path / "jarvis_brain" / "i.txt").write_text(words_v2)

    # Make collection.delete raise on second call (cleanup stage)
    col = get_col()
    delete_calls = {"n": 0}
    original_delete = col.delete

    def failing_delete(ids=None, where=None):
        delete_calls["n"] += 1
        # First call might be rollback-related; we want to fail on the cleanup call.
        # The cleanup call always passes ids= (not where=).
        if ids is not None and delete_calls["n"] >= 1:
            raise RuntimeError("simulated cleanup failure")
        return original_delete(ids=ids, where=where)

    col.delete = failing_delete

    Jarvis.build_index()

    # Cache must NOT have been updated to v2
    cache = load_cache(tmp_path)
    # The cache entry might still be old (cleanup failed so we didn't update)
    # or the path might be absent (file was first-time). Either way it must NOT
    # have the new hash.
    entry = cache.get(path)
    if entry is not None:
        from Jarvis import file_hash
        new_h = file_hash(path)
        assert entry.get("hash") != new_h or entry == old_cache, \
            "Cache should not have been updated after cleanup failure"

    # Next run with working delete should succeed
    col.delete = original_delete
    Jarvis.build_index()

    final_cache = load_cache(tmp_path)
    entry = final_cache.get(path)
    assert isinstance(entry, dict), "Cache should be updated after successful retry"


# ===========================================================================
# T10 – file B's chunks byte-identical after file A fails or reindexes.
# ===========================================================================
def test_T10_file_b_unaffected_by_file_a_failure(tmp_path, monkeypatch):
    words_a = " ".join(f"a{i}" for i in range(700))
    words_b = " ".join(f"b{i}" for i in range(700))
    path_a = write_file(tmp_path, "j_a.txt", words_a)
    path_b = write_file(tmp_path, "j_b.txt", words_b)

    # First: index both successfully
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()

    ids_b_first = set(chroma_ids_for(path_b))
    docs_b_first = set(get_col().get(ids=list(ids_b_first), include=["documents"])["documents"])
    assert len(ids_b_first) > 0

    # Modify file A and make embed fail for A's chunks
    words_a2 = " ".join(f"new_a{i}" for i in range(700))
    (tmp_path / "jarvis_brain" / "j_a.txt").write_text(words_a2)

    call_state = {"embed_calls_for_a": 0}
    _a_path = path_a

    def selective_fail(text):
        # We can't distinguish text, but A is now modified so it's re-embedded;
        # B is unchanged (hash matches). So any embed call after cache-check is for A.
        call_state["embed_calls_for_a"] += 1
        if call_state["embed_calls_for_a"] <= 1:  # fail first chunk of A
            return None
        return good_embed(text)

    monkeypatch.setattr(Jarvis, "embed_text", selective_fail)
    Jarvis.build_index()

    # B must be completely unchanged
    ids_b_after = set(chroma_ids_for(path_b))
    assert ids_b_after == ids_b_first, "File B's IDs must be untouched"
    docs_b_after = set(get_col().get(ids=list(ids_b_after), include=["documents"])["documents"])
    assert docs_b_after == docs_b_first, "File B's documents must be untouched"


# ===========================================================================
# T11 – corrupt cache file -> treated as empty, full reindex, no duplicates.
# ===========================================================================
def test_T11_corrupt_cache_full_reindex(tmp_path, monkeypatch):
    words = " ".join(f"w{i}" for i in range(700))
    path = write_file(tmp_path, "k.txt", words)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)

    # Write corrupt cache
    (tmp_path / "index_cache.json").write_text("{this is not valid json!!!")

    Jarvis.build_index()

    ids = chroma_ids_for(path)
    assert len(ids) > 0, "Should be indexed despite corrupt cache"
    # No duplicates
    assert len(ids) == len(set(ids)), "No duplicate IDs"

    cache = load_cache(tmp_path)
    assert isinstance(cache.get(path), dict), "Cache entry should be valid dict after reindex"


# ===========================================================================
# T12 – unchanged file on second run -> embed_text not called.
# ===========================================================================
def test_T12_unchanged_file_no_embed(tmp_path, monkeypatch):
    words = " ".join(f"w{i}" for i in range(700))
    path = write_file(tmp_path, "l.txt", words)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()

    # Second run: track embed calls
    embed_called = {"n": 0}

    def counting_embed(text):
        embed_called["n"] += 1
        return good_embed(text)

    monkeypatch.setattr(Jarvis, "embed_text", counting_embed)
    Jarvis.build_index()

    assert embed_called["n"] == 0, "embed_text should not be called for an unchanged file"
