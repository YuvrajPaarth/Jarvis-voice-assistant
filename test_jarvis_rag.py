"""
test_jarvis_rag.py – RAG-indexing integrity tests for Jarvis.py.

The conftest.py stubs pyaudio / whisper / tkinter before Jarvis is imported.
Every test monkeypatches FILES_FOLDER, CHROMA_PATH, INDEX_CACHE and
_collection to stay fully isolated in tmp_path.
"""
import importlib
import json
import math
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

        def query(self, query_embeddings, n_results, include=None):
            q = query_embeddings[0]

            def dist(v):
                num = sum(a * b for a, b in zip(q, v))
                den = math.sqrt(sum(a * a for a in q)) * math.sqrt(sum(b * b for b in v))
                return 1.0 - num / den if den else 1.0

            ranked = sorted(((dist(v["embedding"]), k, v) for k, v in self._data.items()),
                            key=lambda t: t[0])[:n_results]
            return {"ids": [[k for _, k, _ in ranked]],
                    "documents": [[v["document"] for _, _, v in ranked]],
                    "metadatas": [[v["metadata"] for _, _, v in ranked]],
                    "distances": [[d for d, _, _ in ranked]]}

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
    monkeypatch.setattr(Jarvis, "_config", {})          # never read the user's real config
    monkeypatch.setattr(Jarvis, "RELEVANCE_MAX_DISTANCE", 0.50, raising=False)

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


# ###########################################################################
# P2 – stale-data cleanup tests (S1..S12)
# ###########################################################################
WORDS = " ".join(f"w{i}" for i in range(700))   # -> 4 chunks


def brain(tmp_path, name=""):
    return str(tmp_path / "jarvis_brain" / name) if name else str(tmp_path / "jarvis_brain")


def docs_for(path):
    ids = chroma_ids_for(path)
    got = get_col().get(ids=ids, include=["documents"])
    return dict(zip(got["ids"], got["documents"]))


def put_chunks(path, n=2, tag="x"):
    """Insert chunks straight into Chroma for `path` (no cache entry)."""
    get_col().upsert(
        ids=[f"{path}::{tag}::{i}" for i in range(n)],
        embeddings=[good_embed(f"{tag}{i}") for i in range(n)],
        documents=[f"{tag} doc {i}" for i in range(n)],
        metadatas=[{"source": path} for _ in range(n)],
    )


def summary(capsys):
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.startswith("[index] indexed=")]
    return out, (lines[-1] if lines else "")


def test_S1_deleted_file_removed_others_identical(tmp_path, monkeypatch, capsys):
    a = write_file(tmp_path, "a.txt", WORDS)
    b = write_file(tmp_path, "b.txt", WORDS.replace("w", "b"))
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    b_before = docs_for(b)
    assert b_before and chroma_ids_for(a)

    os.remove(a)
    capsys.readouterr()
    Jarvis.build_index()
    out, line = summary(capsys)

    assert chroma_ids_for(a) == []
    assert a not in load_cache(tmp_path)
    assert docs_for(b) == b_before
    assert "removed=1" in line
    assert f"removed stale entry: {a}" in out


def test_S2_rename_no_duplicates(tmp_path, monkeypatch):
    old = write_file(tmp_path, "old.txt", WORDS)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    n = len(chroma_ids_for(old))
    assert n > 0

    new = brain(tmp_path, "new.txt")
    os.rename(old, new)
    Jarvis.build_index()

    assert chroma_ids_for(old) == []
    assert len(chroma_ids_for(new)) == n
    assert set(load_cache(tmp_path).keys()) == {new}
    assert load_cache(tmp_path)[new]["chunks"] == n


def test_S3_rename_while_embed_fails(tmp_path, monkeypatch):
    old = write_file(tmp_path, "old.txt", WORDS)
    keep = write_file(tmp_path, "keep.txt", WORDS.replace("w", "k"))
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    n = len(chroma_ids_for(old))

    new = brain(tmp_path, "new.txt")
    os.rename(old, new)
    monkeypatch.setattr(Jarvis, "embed_text", lambda t: None)
    Jarvis.build_index()

    assert chroma_ids_for(old) == []
    assert chroma_ids_for(new) == []
    cache = load_cache(tmp_path)
    assert old not in cache and new not in cache
    assert keep in cache

    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    assert len(chroma_ids_for(new)) == n
    assert isinstance(load_cache(tmp_path)[new], dict)


def test_S4_similar_sibling_names_untouched(tmp_path, monkeypatch):
    a = write_file(tmp_path, "a.txt", WORDS)
    bak = write_file(tmp_path, "a.txt.bak", "sibling bak")
    two = write_file(tmp_path, "a.txt2", "sibling two")
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    # siblings have non-indexable extensions: put their chunks + cache entries in by hand
    put_chunks(bak, 2, "bak")
    put_chunks(two, 2, "two")
    cache = load_cache(tmp_path)
    cache[bak] = {"hash": "h", "chunks": 2}
    cache[two] = {"hash": "h", "chunks": 2}
    Jarvis.save_index_cache(cache)
    bak_before, two_before = docs_for(bak), docs_for(two)

    os.remove(a)
    Jarvis.build_index()

    assert chroma_ids_for(a) == []
    assert docs_for(bak) == bak_before and bak_before
    assert docs_for(two) == two_before and two_before
    cache = load_cache(tmp_path)
    assert a not in cache and bak in cache and two in cache


def test_S5_missing_folder_and_walk_error_delete_nothing(tmp_path, monkeypatch, capsys):
    a = write_file(tmp_path, "a.txt", WORDS)
    b = write_file(tmp_path, "b.txt", WORDS.replace("w", "b"))
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    a_before, b_before = docs_for(a), docs_for(b)
    cache_before = load_cache(tmp_path)
    assert a_before and b_before

    # (a) FILES_FOLDER missing
    monkeypatch.setattr(Jarvis, "FILES_FOLDER", str(tmp_path / "does_not_exist"))
    capsys.readouterr()
    Jarvis.build_index()
    out, _ = summary(capsys)
    assert "WARNING" in out
    assert docs_for(a) == a_before and docs_for(b) == b_before
    assert load_cache(tmp_path) == cache_before

    # (b) injected os.walk error, with a.txt really deleted (it would be stale)
    monkeypatch.setattr(Jarvis, "FILES_FOLDER", brain(tmp_path))
    os.remove(a)
    real_walk = os.walk

    def walk_with_error(top, topdown=True, onerror=None, followlinks=False):
        if onerror is not None:
            onerror(OSError("injected walk error"))
        return real_walk(top, topdown=topdown, onerror=onerror, followlinks=followlinks)

    monkeypatch.setattr(os, "walk", walk_with_error)
    capsys.readouterr()
    Jarvis.build_index()
    out, _ = summary(capsys)
    assert "WARNING" in out and "injected walk error" in out
    assert docs_for(a) == a_before, "nothing may be deleted after a walk error"
    assert a in load_cache(tmp_path)


def test_S6_empty_folder_nonempty_index_delete_nothing(tmp_path, monkeypatch, capsys):
    a = write_file(tmp_path, "a.txt", WORDS)
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    a_before = docs_for(a)
    cache_before = load_cache(tmp_path)
    assert a_before

    os.remove(a)
    capsys.readouterr()
    Jarvis.build_index()
    out, line = summary(capsys)

    assert "WARNING" in out
    assert docs_for(a) == a_before
    assert load_cache(tmp_path) == cache_before
    assert "removed=0" in line


def test_S7_cache_entry_without_chunks_removed(tmp_path, monkeypatch, capsys):
    b = write_file(tmp_path, "b.txt", WORDS)
    ghost = brain(tmp_path, "ghost.txt")
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    cache = load_cache(tmp_path)
    cache[ghost] = {"hash": "h", "chunks": 3}
    Jarvis.save_index_cache(cache)
    assert chroma_ids_for(ghost) == []

    capsys.readouterr()
    Jarvis.build_index()
    out, line = summary(capsys)

    cache = load_cache(tmp_path)
    assert ghost not in cache and b in cache
    assert "removed=1" in line and "failed=0" in line


def test_S8_orphan_chunks_without_cache_entry_removed(tmp_path, monkeypatch):
    b = write_file(tmp_path, "b.txt", WORDS)
    ghost = brain(tmp_path, "deleted.txt")
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    put_chunks(ghost, 3, "orph")
    assert len(chroma_ids_for(ghost)) == 3
    assert ghost not in load_cache(tmp_path)
    b_before = docs_for(b)

    Jarvis.build_index()

    assert chroma_ids_for(ghost) == []
    assert docs_for(b) == b_before


def test_S9_legacy_string_cache_entry_removed(tmp_path, monkeypatch):
    b = write_file(tmp_path, "b.txt", WORDS)
    ghost = brain(tmp_path, "old_legacy.txt")
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    put_chunks(ghost, 2, "leg")
    cache = load_cache(tmp_path)
    cache[ghost] = "legacy_md5_string"
    Jarvis.save_index_cache(cache)

    Jarvis.build_index()

    assert chroma_ids_for(ghost) == []
    cache = load_cache(tmp_path)
    assert ghost not in cache and b in cache


def test_S10_delete_failure_for_one_stale_file(tmp_path, monkeypatch, capsys):
    a = write_file(tmp_path, "a.txt", WORDS)
    b = write_file(tmp_path, "b.txt", WORDS.replace("w", "b"))
    c = write_file(tmp_path, "c.txt", WORDS.replace("w", "c"))
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    c_before = docs_for(c)
    a_before = docs_for(a)

    os.remove(a)
    os.remove(b)
    col = get_col()
    original_delete = col.delete

    def failing_delete(ids=None, where=None):
        if ids and any(i.startswith(a + "::") for i in ids):
            raise RuntimeError("simulated delete failure")
        return original_delete(ids=ids, where=where)

    col.delete = failing_delete
    capsys.readouterr()
    Jarvis.build_index()
    out, line = summary(capsys)

    assert docs_for(a) == a_before, "a's chunks stay when its delete fails"
    assert a in load_cache(tmp_path), "a's cache entry is kept"
    assert chroma_ids_for(b) == [] and b not in load_cache(tmp_path)
    assert docs_for(c) == c_before
    assert "failed=1" in line and "removed=1" in line

    col.delete = original_delete
    capsys.readouterr()
    Jarvis.build_index()
    out, line = summary(capsys)
    assert chroma_ids_for(a) == [] and a not in load_cache(tmp_path)
    assert "failed=0" in line and "removed=1" in line


def test_S11_second_run_removes_nothing(tmp_path, monkeypatch, capsys):
    a = write_file(tmp_path, "a.txt", WORDS)
    b = write_file(tmp_path, "b.txt", WORDS.replace("w", "b"))
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    os.remove(a)
    Jarvis.build_index()

    b_before, cache_before = docs_for(b), load_cache(tmp_path)
    capsys.readouterr()
    Jarvis.build_index()
    out, line = summary(capsys)

    assert "removed=0" in line and "failed=0" in line
    assert docs_for(b) == b_before
    assert load_cache(tmp_path) == cache_before


def test_S12_unreadable_empty_oversized_files_keep_chunks(tmp_path, monkeypatch):
    big = write_file(tmp_path, "big.txt", "word " * 230000)   # ~1.1 MB
    empty = write_file(tmp_path, "empty.txt", WORDS.replace("w", "e"))
    locked = write_file(tmp_path, "locked.txt", WORDS.replace("w", "l"))
    monkeypatch.setattr(Jarvis, "embed_text", good_embed)
    Jarvis.build_index()
    before = {p: docs_for(p) for p in (big, empty, locked)}
    assert all(before.values())

    monkeypatch.setattr(Jarvis, "MAX_FILE_MB", 1)            # big.txt (~1.1 MB) is now "too large"
    open(empty, "w").close()                                  # empty now
    with open(locked, "a") as f:                              # content changes, then unreadable
        f.write(" more")
    os.chmod(locked, 0)
    try:
        Jarvis.build_index()
    finally:
        os.chmod(locked, 0o644)

    for p in (big, empty, locked):
        assert docs_for(p) == before[p], f"chunks of {p} must be untouched"


# ###########################################################################
# P3 – retrieval relevance threshold tests (R1..R8)
# Vectors are 2-D; the query is always [1, 0]. A chunk stored at
# vec_at(d) has cosine distance d from the query.
# ###########################################################################
QVEC = [1.0, 0.0]


def vec_at(d):
    c = 1.0 - d
    return [c, math.sqrt(1.0 - c * c)]


def seed(tmp_path, items):
    """items: list of (filename, text, distance). Stores one chunk per item."""
    col = get_col()
    for name, text, d in items:
        path = brain(tmp_path, name)
        col.upsert(ids=[f"{path}::seed::0"], embeddings=[vec_at(d)],
                   documents=[text], metadatas=[{"source": path}])


def use_query_vec(monkeypatch):
    monkeypatch.setattr(Jarvis, "embed_text", lambda t: list(QVEC))


class StubCollection:
    """Returns canned query results and records the call arguments."""
    def __init__(self, results):
        self.results, self.calls = results, []

    def query(self, **kw):
        self.calls.append(kw)
        return self.results


def use_stub(monkeypatch, results):
    stub = StubCollection(results)
    monkeypatch.setattr(Jarvis, "_collection", stub)
    return stub


def block(name, text):
    return f"--- {name} ---\n{text}"


def test_R1_threshold_boundary(tmp_path, monkeypatch):
    use_query_vec(monkeypatch)
    seed(tmp_path, [("near.txt", "near text", 0.30),
                    ("edge.txt", "edge text", 0.50),
                    ("far.txt", "far text", 0.70)])

    out = Jarvis.retrieve_context("q")           # default threshold 0.50
    assert "near text" in out and "far text" not in out

    # exactly-equal: use the distance Chroma actually reports for edge.txt as the threshold
    res = get_col().query(query_embeddings=[QVEC], n_results=3,
                          include=["metadatas", "distances"])
    d_edge = next(d for m, d in zip(res["metadatas"][0], res["distances"][0])
                  if m["source"].endswith("edge.txt"))
    monkeypatch.setattr(Jarvis, "_config", {"relevance_max_distance": d_edge})
    out = Jarvis.retrieve_context("q")
    assert "near text" in out and "edge text" in out, "distance == threshold must be kept"
    assert "far text" not in out


def test_R2_all_above_threshold(tmp_path, monkeypatch, capsys):
    use_query_vec(monkeypatch)
    seed(tmp_path, [("a.txt", "aaa", 0.70), ("b.txt", "bbb", 0.90)])
    capsys.readouterr()
    assert Jarvis.retrieve_context("q") == ""
    out = capsys.readouterr().out
    assert "[rag] kept 0/2 best=0.700 threshold=0.500" in out


def test_R3_config_override_and_invalid_values(tmp_path, monkeypatch, capsys):
    use_query_vec(monkeypatch)
    seed(tmp_path, [("near.txt", "near text", 0.30), ("far.txt", "far text", 0.70)])

    monkeypatch.setattr(Jarvis, "_config", {"relevance_max_distance": 0.8})
    out = Jarvis.retrieve_context("q")
    assert "near text" in out and "far text" in out

    monkeypatch.setattr(Jarvis, "_config", {"relevance_max_distance": 0.2})
    assert Jarvis.retrieve_context("q") == ""

    for bad in ["0.9", 0, -1, float("nan"), None, float("inf"), True]:
        monkeypatch.setattr(Jarvis, "_config", {"relevance_max_distance": bad})
        capsys.readouterr()
        out = Jarvis.retrieve_context("q")
        printed = capsys.readouterr().out
        assert "invalid relevance_max_distance" in printed, f"no warning for {bad!r}"
        assert "threshold=0.500" in printed, f"constant not used for {bad!r}"
        assert "near text" in out and "far text" not in out


def test_R4_cap_of_k(tmp_path, monkeypatch, capsys):
    use_query_vec(monkeypatch)
    assert Jarvis.TOP_K == 4
    seed(tmp_path, [(f"f{i}.txt", f"text {i}", 0.05 * (i + 1)) for i in range(6)])
    out = Jarvis.retrieve_context("q")
    assert len(out.split("\n\n")) == 4                               # exactly 4 blocks
    assert "text 0" in out and "text 3" in out and "text 4" not in out
    assert len(Jarvis.retrieve_context("q", k=2).split("\n\n")) == 2


def test_R5_format_and_ascending_order(tmp_path, monkeypatch):
    use_query_vec(monkeypatch)
    # real/fake backend ordering
    seed(tmp_path, [("x.txt", "text x", 0.40), ("y.txt", "text y", 0.10),
                    ("z.txt", "text z", 0.25)])
    expected = "\n\n".join([block("y.txt", "text y"), block("z.txt", "text z"),
                            block("x.txt", "text x")])
    assert Jarvis.retrieve_context("q") == expected

    # unsorted results from the collection must still come out ascending
    stub = use_stub(monkeypatch, {
        "documents": [["t_far", "t_near", "t_mid"]],
        "metadatas": [[{"source": "/p/far.txt"}, {"source": "/p/near.txt"},
                       {"source": "/p/mid.txt"}]],
        "distances": [[0.4, 0.1, 0.2]],
    })
    assert Jarvis.retrieve_context("q") == "\n\n".join(
        [block("near.txt", "t_near"), block("mid.txt", "t_mid"), block("far.txt", "t_far")])
    assert stub.calls[0]["include"] == ["documents", "metadatas", "distances"]
    assert stub.calls[0]["n_results"] == Jarvis.TOP_K


def test_R6_failures_return_empty(tmp_path, monkeypatch):
    # embed fails
    monkeypatch.setattr(Jarvis, "embed_text", lambda t: None)
    assert Jarvis.retrieve_context("q") == ""

    # empty collection
    use_query_vec(monkeypatch)
    assert Jarvis.retrieve_context("q") == ""

    # query raises
    col = get_col()

    def boom(**kw):
        raise RuntimeError("query exploded")

    col.query = boom
    assert Jarvis.retrieve_context("q") == ""

    # chromadb missing
    monkeypatch.setattr(Jarvis, "chromadb", None)
    assert Jarvis.retrieve_context("q") == ""


def test_R7_missing_or_bad_distances_dropped(monkeypatch, capsys):
    use_query_vec(monkeypatch)
    metas = [[{"source": "/p/a.txt"}, {"source": "/p/b.txt"},
              {"source": "/p/c.txt"}, {"source": "/p/d.txt"}]]
    docs = [["A", "B", "C", "D"]]

    use_stub(monkeypatch, {"documents": docs, "metadatas": metas,
                           "distances": [[0.2, None, "bad", float("nan")]]})
    capsys.readouterr()
    assert Jarvis.retrieve_context("q") == block("a.txt", "A")
    assert "[rag] kept 1/4 best=0.200" in capsys.readouterr().out

    # distances list shorter than documents
    use_stub(monkeypatch, {"documents": docs, "metadatas": metas, "distances": [[0.2]]})
    assert Jarvis.retrieve_context("q") == block("a.txt", "A")

    # no distances key at all
    use_stub(monkeypatch, {"documents": docs, "metadatas": metas})
    capsys.readouterr()
    assert Jarvis.retrieve_context("q") == ""
    assert "kept 0/4 best=none" in capsys.readouterr().out

    # distances is None
    use_stub(monkeypatch, {"documents": docs, "metadatas": metas, "distances": None})
    assert Jarvis.retrieve_context("q") == ""


def test_R8_collection_metric_is_cosine():
    if not os.environ.get("JARVIS_REAL_CHROMA"):
        pytest.skip("needs real Chroma (JARVIS_REAL_CHROMA=1)")
    col = Jarvis.get_collection()
    assert col.metadata.get("hnsw:space") == "cosine"
    assert col.configuration["hnsw"]["space"] == "cosine"
    # behavioural check: identical vectors -> 0, orthogonal -> 1 (L2 would give 0 and 2)
    col.upsert(ids=["i", "o"], embeddings=[[1.0, 0.0], [0.0, 1.0]],
               documents=["i", "o"], metadatas=[{"source": "s"}, {"source": "s"}])
    r = col.query(query_embeddings=[[1.0, 0.0]], n_results=2, include=["distances"])
    assert r["distances"][0] == pytest.approx([0.0, 1.0], abs=1e-6)
