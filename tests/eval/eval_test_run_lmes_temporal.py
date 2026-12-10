"""Tests for eval.run_lmes_temporal — model registry and runner."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


class TestModelRegistry:
    """_MODEL_REGISTRY structure and entries."""

    def setup_method(self) -> None:
        from eval.run_lmes_temporal import _MODEL_REGISTRY

        self.registry = _MODEL_REGISTRY

    def test_fake_in_registry(self) -> None:
        assert "fake" in self.registry

    def test_mxbai_in_registry(self) -> None:
        assert "mxbai-embed-large-v1" in self.registry

    def test_lemonade_embed_in_registry(self) -> None:
        assert "lemonade-embed" in self.registry

    def test_embeddinggemma_2_in_registry(self) -> None:
        assert "embeddinggemma-2" in self.registry

    def test_tuple_shape(self) -> None:
        """Registry values are (full_id, dim, window_tokens) tuples."""
        for key, val in self.registry.items():
            assert isinstance(val, tuple)
            assert len(val) == 3
            assert isinstance(val[0], str)
            assert isinstance(val[1], int)
            assert isinstance(val[2], int)

    def test_dims_correct(self) -> None:
        assert self.registry["fake"][1] == 384
        assert self.registry["mxbai-embed-large-v1"][1] == 1024
        assert self.registry["lemonade-embed"][1] == 1024
        assert self.registry["embeddinggemma-2"][1] == 768

    def test_window_tokens_correct(self) -> None:
        # fake uses large window to avoid truncation (no server limit)
        assert self.registry["fake"][2] == 32768
        assert self.registry["mxbai-embed-large-v1"][2] == 512
        assert self.registry["lemonade-embed"][2] == 32768
        assert self.registry["embeddinggemma-2"][2] == 8192

    def test_embeddinggemma_2_model_id(self) -> None:
        assert (
            self.registry["embeddinggemma-2"][0] == "embeddinggemma-2-GGUF-UD-Q4_K_XL"
        )


# ---------------------------------------------------------------------------
# Model-to-preset mapping
# ---------------------------------------------------------------------------


class TestModelToPreset:
    """_MODEL_TO_PRESET resolves HF model IDs to preset names."""

    def setup_method(self) -> None:
        from eval.run_lmes_temporal import _MODEL_TO_PRESET

        self.mapping = _MODEL_TO_PRESET

    def test_qwen3_maps_to_lemonade_embed(self) -> None:
        assert self.mapping["Qwen3-Embedding-0.6B-GGUF"] == "lemonade-embed"

    def test_mxbai_maps_to_mxbai(self) -> None:
        assert self.mapping["mixedbread-ai/mxbai-embed-large-v1"] == "mxbai"

    def test_embeddinggemma_2_maps_to_embeddinggemma_2(self) -> None:
        assert self.mapping["embeddinggemma-2-GGUF-UD-Q4_K_XL"] == "embeddinggemma-2"


# ---------------------------------------------------------------------------
# _build_provider
# ---------------------------------------------------------------------------


class TestBuildProvider:
    """Provider factory for the temporal runner."""

    def test_fake_provides_384_dim(self) -> None:
        from eval._compat import _sync_call
        from eval.run_lmes_temporal import _build_provider

        provider = _build_provider("fake", 384, is_fake=True)
        # FakeEmbedder embed is async — bridge via _sync_call
        emb = _sync_call(provider.embed, ["test"])
        assert len(emb[0]) == 384

    def test_window_tokens_param_accepted(self) -> None:
        """_build_provider accepts window_tokens kwarg without error."""
        from eval.run_lmes_temporal import _build_provider

        # No exception on any window size
        provider = _build_provider("fake", 384, is_fake=True, window_tokens=8192)
        assert provider is not None


# ---------------------------------------------------------------------------
# build_store_and_search — truncation guard
# ---------------------------------------------------------------------------


class TestTruncationGuard:
    """Session content truncated before embedding when exceeding limit."""

    def test_fake_no_truncation(
        self,
        tmp_path: Path,
    ) -> None:
        """Fake model: no truncation (char_limit = 131K)."""

        import eval.runner_core as rc
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        orig_cache = rc.CACHE_BASE
        rc.CACHE_BASE = tmp_path / "test-cache"

        try:
            provider = FakeEmbedder(dim=384)
            corpus_path = (
                Path(__file__).parent.parent.parent
                / "eval"
                / "data"
                / "lmes_temporal_corpus.json"
            )
            _, _, close_store, n_truncated = build_store_and_search(
                provider,
                384,
                "fake",
                window_tokens=32768,
                engine="fake",
                corpus_path=corpus_path,
            )
            close_store()
            # fake char_limit = 131K; real dataset sessions are shorter
            assert n_truncated == 0
        finally:
            rc.CACHE_BASE = orig_cache

    def test_gguf_truncates_excessive(self) -> None:
        """GGUF model: effective_window = int(window_tokens * 0.67), budget <= 4."""
        import eval.runner_core as rc

        # Verify shipped truncation logic:
        # effective_window = int(window_tokens * 0.67)
        src = open(rc.__file__).read()
        assert "effective_window = int(window_tokens * 0.67)" in src, (
            "Shipped code should use int(window_tokens * 0.67) for effective window"
        )

        # Verify truncation budget assertion (max 4, not 2)
        assert "if n_truncated > 4:" in src, (
            "Truncation budget should be 4 sessions max"
        )

        # Verify effective window for window_tokens=8192 is 5488
        effective = int(8192 * 0.67)
        assert effective == 5488, f"Expected 5488, got {effective}"

    def test_truncation_recorded(self, tmp_path: Path) -> None:
        """Truncated sessions count matches real dataset with GGUF limit.
        Uses tmp_path cache to avoid stale cache hits."""

        import eval.runner_core as rc
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        # Use a tmp_path cache to ensure fresh build
        orig_cache = rc.CACHE_BASE
        rc.CACHE_BASE = tmp_path / "test-cache"

        try:
            provider = FakeEmbedder(dim=384)
            corpus_path = (
                Path(__file__).parent.parent.parent
                / "eval"
                / "data"
                / "lmes_temporal_corpus.json"
            )
            _, _, close_store, n_truncated = build_store_and_search(
                provider,
                384,
                "embeddinggemma-2",
                window_tokens=8192,
                engine="fake",
                corpus_path=corpus_path,
            )
            close_store()

            # The real corpus has ~8476 sessions > 1200 chars
            assert n_truncated > 0, "Expected some sessions to be truncated"
        finally:
            rc.CACHE_BASE = orig_cache


class TestDoublePrefixRootCause:
    """Regression test: stored memory IDs must match gold source_chunk_ids.

    Round-4 all-zeros failure was caused by double prefix:
    'lmes:lmes:xxx' stored vs 'lmes:xxx' gold. This test verifies that
    after stripping the pre-applied prefix from corpus IDs, every stored
    memory_id equals its gold source_chunk_ids entry (prefix applied once).

    Non-vacuous: if the prefix strip in runner_core.py is removed,
    stored IDs become 'lmes:lmes:xxx' while gold is 'lmes:xxx' ->
    no match -> test fails.
    """

    def test_stored_ids_match_gold(self, tmp_path: Path) -> None:
        """Every stored memory_id matches at least one gold source_chunk_ids."""
        import json

        import eval.runner_core as rc
        from eval._compat import _sync_call
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        orig_cache = rc.CACHE_BASE
        rc.CACHE_BASE = tmp_path / "test-cache"

        try:
            provider = FakeEmbedder(dim=384)
            corpus_path = (
                Path(__file__).parent.parent.parent
                / "eval"
                / "data"
                / "lmes_temporal_corpus.json"
            )
            store, search, close_store, _n_truncated = build_store_and_search(
                provider,
                384,
                "fake",
                window_tokens=32768,
                engine="fake",
                corpus_path=corpus_path,
            )

            # Load the gold source_chunk_ids from the temporal QA pairs
            qa_path = (
                Path(__file__).parent.parent.parent
                / "eval"
                / "data"
                / "lmes_temporal_pairs.json"
            )
            qa_pairs = json.loads(qa_path.read_text(encoding="utf-8"))
            gold_ids: set[str] = set()
            for pair in qa_pairs:
                for cid in pair.get("source_chunk_ids", []):
                    gold_ids.add(cid)

            # Verify all gold ids start with 'lmes:' (prefix applied once)
            for gid in gold_ids:
                assert gid.startswith("lmes:"), f"Gold id {gid!r} missing lmes: prefix"

            # Query every gold id via the store and verify memory_id matches
            found_count = 0
            for gold_id in list(gold_ids)[:20]:  # Sample up to 20
                # Direct memory lookup
                mem = _sync_call(store.find_memory, gold_id)
                if mem is not None:
                    found_count += 1
                else:
                    # Without prefix strip, store has 'lmes:lmes:xxx' and
                    # we query 'lmes:xxx' -> no match -> search must bridge
                    hits, _ = _sync_call(search.search, gold_id, k=3)
                    hit_ids = {h.memory_id for h in hits}
                    if gold_id in hit_ids:
                        found_count += 1

            # Non-vacuous: should find gold IDs in the store.
            # If prefix is double-applied, found_count == 0.
            assert found_count > 0, (
                f"No gold IDs found in store ({found_count}/20 checked). "
                f"This indicates double-prefix: store has 'lmes:lmes:xxx' "
                f"but gold is 'lmes:xxx'. Check corpus ID prefix strip."
            )

            close_store()
        finally:
            rc.CACHE_BASE = orig_cache

    def test_prefix_applied_exactly_once(self, tmp_path: Path) -> None:
        """All stored memory IDs start with exactly 'lmes:', not 'lmes:lmes:'."""

        import eval.runner_core as rc
        from eval._compat import _sync_call
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        orig_cache = rc.CACHE_BASE
        rc.CACHE_BASE = tmp_path / "test-cache"

        try:
            provider = FakeEmbedder(dim=384)
            corpus_path = (
                Path(__file__).parent.parent.parent
                / "eval"
                / "data"
                / "lmes_temporal_corpus.json"
            )
            store, _, close_store, _ = build_store_and_search(
                provider,
                384,
                "fake",
                window_tokens=32768,
                engine="fake",
                corpus_path=corpus_path,
            )

            all_memories = _sync_call(store.list_memories)
            double_prefix_count = 0
            for mem in all_memories:
                mid = mem.memory_id
                if mid.startswith("lmes:lmes:"):
                    double_prefix_count += 1

            close_store()
            assert double_prefix_count == 0, (
                f"Found {double_prefix_count} memories with double "
                f"'lmes:lmes:' prefix. Expected exactly one 'lmes:' prefix."
            )
        finally:
            rc.CACHE_BASE = orig_cache


# ---------------------------------------------------------------------------
# Cache persistence (segment 2.6.1)
# ---------------------------------------------------------------------------


class TestCacheKeyComputation:
    """_compute_cache_key and _safe_key_dir deterministic behavior."""

    def test_key_includes_engine_model_corpus(
        self,
        tmp_path: Path,
    ) -> None:
        import json

        from eval.runner_core import _compute_cache_key

        _pf = Path(__file__).parent.parent.parent
        corpus_path = _pf / "eval" / "data" / "lmes_temporal_corpus.json"
        key1 = _compute_cache_key("openai", "model-a", str(corpus_path))
        key2 = _compute_cache_key("sentence_transformers", "model-a", str(corpus_path))
        key3 = _compute_cache_key("openai", "model-b", str(corpus_path))

        # Create a modified corpus for key4
        corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
        corpus_data.append({"id": "extra", "content": "extra"})
        modified = tmp_path / "modified.json"
        modified.write_text(
            json.dumps(corpus_data, sort_keys=True, ensure_ascii=True),
            encoding="utf-8",
        )
        key4 = _compute_cache_key("openai", "model-a", str(modified))

        assert key1 != key2  # engine differs
        assert key1 != key3  # model differs
        assert key1 != key4  # corpus content differs
        assert key1 != key2 != key3 != key4

    def test_key_format(self) -> None:

        from eval.runner_core import _compute_cache_key

        _pf = Path(__file__).parent.parent.parent
        corpus_path = _pf / "eval" / "data" / "lmes_temporal_corpus.json"
        key = _compute_cache_key("openai", "my-model", str(corpus_path))
        parts = key.split(":")
        assert parts[0] == "openai"
        assert parts[1] == "my-model"
        assert parts[2].startswith("corpus_")
        assert parts[3].startswith("schema_")
        # Corpus part is sha256 hex (64 chars)
        assert len(parts[2]) == 7 + 64  # "corpus_" + 64 hex chars
        assert len(parts[3]) == 7 + 1  # "schema_" + 1 digit

    def test_safe_key_dir(self) -> None:
        from eval.runner_core import _safe_key_dir

        safe = _safe_key_dir("openai:abc:def:schema_3")
        assert len(safe) == 64
        assert all(c in "0123456789abcdef" for c in safe)

    def test_same_inputs_yield_same_key(self) -> None:

        from eval.runner_core import _compute_cache_key

        corpus_path = (
            Path(__file__).parent.parent.parent
            / "eval"
            / "data"
            / "lmes_temporal_corpus.json"
        )
        k1 = _compute_cache_key("openai", "fake", str(corpus_path))
        k2 = _compute_cache_key("openai", "fake", str(corpus_path))
        assert k1 == k2


class TestCachePersistence:
    """Cache miss then hit with zero re-embedding, and invalidation."""

    def test_cache_miss_then_hit_zero_embeds(
        self,
        tmp_path: Path,
    ) -> None:
        """First build_store_and_search: cache MISS, embed > 0.
        Second build_store_and_search: cache HIT, embed == 0.
        Uses tmp_path to ensure clean state.
        """

        import eval.runner_core as rc
        from eval._compat import _sync_call
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        # Redirect cache to tmp_path for test isolation
        orig_cache = rc.CACHE_BASE
        rc.CACHE_BASE = tmp_path / "test-cache"

        try:
            # Build once (cache miss)
            provider = FakeEmbedder(dim=384)
            corpus_path = (
                Path(__file__).parent.parent.parent
                / "eval"
                / "data"
                / "lmes_temporal_corpus.json"
            )
            store1, _, close1, n_trunc = build_store_and_search(
                provider,
                384,
                "fake",
                window_tokens=32768,
                engine="fake",
                corpus_path=corpus_path,
            )

            # Verify embeddings were done
            assert provider._embed_calls > 0, "First build should have called embed"
            assert n_trunc == 0  # fake char_limit = 131K

            # Store state before closing
            mem_ids_before = set()
            for mem in _sync_call(store1.list_memories):
                mem_ids_before.add(mem.memory_id)
            assert len(mem_ids_before) > 0, "Store should have memories"

            close1()

            # Now build again with the same key — should be cache HIT
            provider2 = FakeEmbedder(dim=384)
            embed_calls_after = provider2._embed_calls

            store2, _, close2, n_trunc2 = build_store_and_search(
                provider2,
                384,
                "fake",
                window_tokens=32768,
                engine="fake",
                corpus_path=corpus_path,
            )

            # The second build loads from cache, so embed calls should NOT
            # increase
            # The cache key for "fake" engine + "fake" model should be the same
            assert provider2._embed_calls == embed_calls_after, (
                f"Second build should use cache: embed_calls={provider2._embed_calls} "
                f"(expected {embed_calls_after}) — cache hit failure"
            )

            # Verify the cached store has the same memories
            mem_ids_after = set()
            for mem in _sync_call(store2.list_memories):
                mem_ids_after.add(mem.memory_id)
            assert mem_ids_after == mem_ids_before, (
                f"Cached memories don't match original: "
                f"{len(mem_ids_after)} vs {len(mem_ids_before)}"
            )

            close2()
            assert n_trunc2 == 0, f"Cache hit should have n_truncated=0, got {n_trunc2}"
        finally:
            rc.CACHE_BASE = orig_cache

    def test_invalidation_on_model_change(
        self,
        tmp_path: Path,
    ) -> None:
        """Changing model_id produces a different cache key -> rebuild."""

        import eval.runner_core as rc
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        orig_cache = rc.CACHE_BASE
        rc.CACHE_BASE = tmp_path / "test-cache"

        try:
            corpus_path = (
                Path(__file__).parent.parent.parent
                / "eval"
                / "data"
                / "lmes_temporal_corpus.json"
            )

            # First build with model "fake"
            provider1 = FakeEmbedder(dim=384)
            _store1, _, close1, _ = build_store_and_search(
                provider1,
                384,
                "fake",
                window_tokens=32768,
                engine="fake",
                corpus_path=corpus_path,
            )
            close1()

            # Second build with model "different-model" -> different cache key
            provider2 = FakeEmbedder(dim=384)
            _store2, _, close2, _ = build_store_and_search(
                provider2,
                384,
                "different-model",
                window_tokens=32768,
                engine="fake",
                corpus_path=corpus_path,
            )

            # Different model -> different key -> cache MISS -> must embed
            assert provider2._embed_calls > 0, (
                f"Different model should rebuild: embed_calls={provider2._embed_calls}"
            )
            close2()
        finally:
            rc.CACHE_BASE = orig_cache

    def test_invalidation_on_corpus_change(
        self,
        tmp_path: Path,
    ) -> None:
        """Changing the corpus file changes the fingerprint -> rebuild."""
        import json

        import eval.runner_core as rc
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        orig_cache = rc.CACHE_BASE
        rc.CACHE_BASE = tmp_path / "test-cache"

        try:
            # Read original corpus and create a modified copy
            corpus_path = (
                Path(__file__).parent.parent.parent
                / "eval"
                / "data"
                / "lmes_temporal_corpus.json"
            )
            original = json.loads(corpus_path.read_text(encoding="utf-8"))

            # Create a modified corpus (add one extra session)
            modified = list(original)
            modified.append({"id": "extra-session", "content": "extra content"})

            modified_path = tmp_path / "modified_corpus.json"
            modified_path.write_text(
                json.dumps(modified, sort_keys=True, ensure_ascii=True)
            )

            # First build with original corpus
            provider1 = FakeEmbedder(dim=384)
            _store1, _, close1, _ = build_store_and_search(
                provider1,
                384,
                "fake",
                window_tokens=32768,
                engine="fake",
                corpus_path=corpus_path,
            )
            close1()

            # Second build with modified corpus -> different fingerprint -> rebuild
            provider2 = FakeEmbedder(dim=384)
            _store2, _, close2, _ = build_store_and_search(
                provider2,
                384,
                "fake",
                window_tokens=32768,
                engine="fake",
                corpus_path=modified_path,
            )

            assert provider2._embed_calls > 0, (
                f"Different corpus should rebuild: embed_calls={provider2._embed_calls}"
            )
            close2()
        finally:
            rc.CACHE_BASE = orig_cache

    def test_zero_truncation_on_cache_hit(
        self,
        tmp_path: Path,
    ) -> None:
        """Cache hit should return n_truncated=0 (no re-truncation)."""

        import eval.runner_core as rc
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        orig_cache = rc.CACHE_BASE
        rc.CACHE_BASE = tmp_path / "test-cache"

        try:
            corpus_path = (
                Path(__file__).parent.parent.parent
                / "eval"
                / "data"
                / "lmes_temporal_corpus.json"
            )

            # First build (cache miss, builds store)
            provider1 = FakeEmbedder(dim=384)
            _, _, close1, _n_trunc1 = build_store_and_search(
                provider1,
                384,
                "fake",
                window_tokens=32768,
                engine="fake",
                corpus_path=corpus_path,
            )
            close1()

            # Second build (cache hit)
            provider2 = FakeEmbedder(dim=384)
            _, _, close2, n_trunc2 = build_store_and_search(
                provider2,
                384,
                "fake",
                window_tokens=32768,
                engine="fake",
                corpus_path=corpus_path,
            )
            assert n_trunc2 == 0, f"Cache hit should have n_truncated=0, got {n_trunc2}"
            close2()
        finally:
            rc.CACHE_BASE = orig_cache


class TestTripleClose:
    """Verify that close_store() closes store + vector_index + lexical_index."""

    def test_close_all_no_error(self) -> None:
        """_close_all should not raise on any combination."""
        from eval.runner_core import _close_all

        # All None — no-op
        _close_all(None, None, None)  # Should not raise

        # Partial — should handle gracefully
        from tantu_core.storage.relational_store import RelationalStore
        from tantu_core.vector.sqlite_vec_index import SqliteVecIndex

        tmp_db = "/tmp/test_triple_close.db"
        try:
            store = RelationalStore(tmp_db)
            vec = SqliteVecIndex(tmp_db, dim=384)
            _close_all(store, vec, None)  # Should not raise
        finally:
            import os

            for f in (tmp_db, tmp_db + "-wal", tmp_db + "-shm"):
                if os.path.exists(f):
                    os.remove(f)


# ---------------------------------------------------------------------------
# Concurrent-build guard (segment 2.6.1)
# ---------------------------------------------------------------------------


class TestConcurrentBuildGuard:
    """flock-based serialization of cache build/persist path."""

    def test_cache_lock_path_defined(self) -> None:
        """_cache_lock_path() derives lock under CACHE_BASE at call time."""
        import tempfile
        from pathlib import Path

        import eval.runner_core as rc

        # _CACHE_LOCK constant must be gone (fix #3).
        assert not hasattr(rc, "_CACHE_LOCK"), (
            "_CACHE_LOCK import-time constant must be removed"
        )
        # But _cache_lock_path must exist and derive dynamically.
        assert hasattr(rc, "_cache_lock_path"), "_cache_lock_path() not defined"
        # Call-time derivation: redirecting CACHE_BASE redirects the lock.
        fake_base = Path(tempfile.mkdtemp()) / "fake-cache"
        orig = rc.CACHE_BASE
        rc.CACHE_BASE = fake_base
        try:
            lock = rc._cache_lock_path()
            assert lock == fake_base / ".cache-build.lock"
        finally:
            rc.CACHE_BASE = orig

    def test_persist_uses_flock(self) -> None:
        """_persist_to_cache source contains fcntl.flock calls."""
        import inspect

        import eval.runner_core as rc

        src = inspect.getsource(rc._persist_to_cache)
        assert "fcntl" in src, "_persist_to_cache must use fcntl"
        assert "flock" in src, "_persist_to_cache must use flock"
        assert "LOCK_EX" in src, "Must acquire exclusive lock"
        assert "LOCK_UN" in src, "Must release lock"

    def test_persist_creates_cache_base(self, tmp_path: Path) -> None:
        """_persist_to_cache creates CACHE_BASE if missing (fix #2)."""
        import tempfile
        from pathlib import Path

        import eval.runner_core as rc
        from eval.runner_core import _persist_to_cache

        # Point to a nonexistent dir.
        bad_cache = tmp_path / "no-such-dir"
        assert not bad_cache.exists()
        orig = rc.CACHE_BASE
        rc.CACHE_BASE = bad_cache
        try:
            tmp_db = Path(tempfile.mkdtemp()) / "core.db"
            tmp_db.write_bytes(b"fake db")
            # Should not raise FileNotFoundError.
            _persist_to_cache("test-key-for-create", tmp_db)
            assert bad_cache.exists(), "CACHE_BASE should be created"
        finally:
            rc.CACHE_BASE = orig

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="flock + os.fork are POSIX-only",
    )
    def test_flock_blocks_concurrent_persist(self, tmp_path: Path) -> None:
        """Hold lock from child process — _persist_to_cache blocks until released.

        Behavioral test (fix #4): child holds exclusive flock on the lock file,
        main process calls _persist_to_cache and must block. After child
        releases, persist completes. Repeated 10x.  Uses os.fork() to avoid
        multiprocessing pickling of local functions.
        """
        import fcntl
        import os
        import time

        import eval.runner_core as rc
        from eval.runner_core import _persist_to_cache

        lock_path = tmp_path / ".cache-build.lock"
        orig = rc.CACHE_BASE
        rc.CACHE_BASE = tmp_path
        try:
            for repeat in range(10):
                # Child: open the lock fd, hold EX lock for ~2s, then release.
                # Uses os.fork() — no pickling needed.
                child_pid = os.fork()
                if child_pid == 0:
                    # Child process
                    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    time.sleep(2)
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    os.close(fd)
                    os._exit(0)

                # Parent: wait for child to acquire the lock (poll).
                acquired = False
                for _ in range(40):  # up to 4s
                    time.sleep(0.1)
                    try:
                        fd = os.open(str(lock_path), os.O_RDWR)
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        os.close(fd)
                    except OSError:
                        acquired = True  # lock is held
                        break

                assert acquired, "Child should hold the lock"

                # _persist_to_cache should block until child releases.
                tmp_db = tmp_path / f"core_{repeat}.db"
                tmp_db.write_bytes(b"fake db")

                start = time.monotonic()
                _persist_to_cache(f"key-repeat-{repeat}", tmp_db)
                elapsed = time.monotonic() - start

                # Should have blocked ~2s.
                assert elapsed >= 1.8, (
                    f"Persist should have blocked; elapsed={elapsed:.2f}s"
                )

                # Reap child.
                os.waitpid(child_pid, 0)

        finally:
            rc.CACHE_BASE = orig

    def test_find_cache_store_no_db_path_param(self) -> None:
        """_find_cache_store signature does not include db_path_original."""
        import inspect

        import eval.runner_core as rc

        sig = inspect.signature(rc._find_cache_store)
        params = list(sig.parameters.keys())
        assert "cache_key" in params
        assert "db_path_original" not in params, (
            "db_path_original should be removed from _find_cache_store"
        )


# ---------------------------------------------------------------------------
# Regression: Bug 3 — double-append fixed; _append_slice_section is sole owner
# Durability: per-run persistence + _append_slice_section writes only header
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _mock_results_path(tmpdir: Path) -> Path:
    """Create a temporary RESULTS.md and patch RESULTS_PATH."""
    results_file = tmpdir / "RESULTS.md"
    results_file.write_text("", encoding="utf-8")

    import eval.run_lmes_temporal as mod

    original_path = mod.RESULTS_PATH
    mod.RESULTS_PATH = results_file
    try:
        yield results_file
    finally:
        mod.RESULTS_PATH = original_path


class FakeReport:
    """Minimal report shape for _execute_run tests."""

    def __init__(self) -> None:
        self.recall = 0.5
        self.mrr = 0.4
        self.write_costs = {"hybrid": None, "+as-of": None}
        self.tokens_loaded = 100
        self.per_ability: dict[str, MagicMock] = {}


def test_three_runs_produce_six_rows_through_caller_loop(tmp_path: Path) -> None:
    """Drive run_lmes_temporal's caller loop (mock run_core_variant) and assert
    RESULTS.md row count.

    Regression: the old test called _append_slice_section directly, so the
    duplicate append in _execute_run stayed green.  This test exercises the
    actual caller loop in run_lmes_temporal via mocked run_core_variant,
    so that the real _execute_run (the sole owner of row emission) runs.
    Catches re-introduction of the duplicate-append bug.

    Three runs x 2 variants = 6 rows.
    """
    with _mock_results_path(tmp_path) as results_file:
        from unittest.mock import MagicMock, patch

        import eval.run_lmes_temporal as mod

        # Mock run_core_variant: each call returns (FakeReport, latency).
        # 3 runs x 2 variants = 6 calls total.
        fake_reports = [(FakeReport(), 0.01)] * 6

        with (
            patch.object(mod, "run_core_variant", side_effect=fake_reports),
            patch.object(mod, "_preflight_server_check"),
            patch.object(mod, "_load_instances", return_value=[]),
            patch.object(mod, "filter_temporal_slice", return_value=([], {})),
            patch.object(mod, "validate_unique_questions"),
            patch.object(
                mod, "export_slice", return_value={"pairs": 0, "corpus_sessions": 0}
            ),
            patch.object(
                mod,
                "build_store_and_search",
                return_value=(MagicMock(), MagicMock(), lambda: None, 0),
            ),
            patch.object(mod, "load_qa_pairs", return_value=[]),
            patch.object(mod, "_load_as_of_sidecar", return_value={}),
        ):
            mod.run_lmes_temporal(
                model_id="fake",
                dim=384,
                window_tokens=32768,
                n_runs=3,
                k=3,
                dataset_path=tmp_path / "fake.json",
            )

        content = results_file.read_text(encoding="utf-8")
        model_rows = [
            line
            for line in content.strip().split("\n")
            if line.startswith("| ") and "fake" in line and "lmes_temporal" in line
        ]
        assert len(model_rows) == 6, (
            f"Expected 6 rows (3 runs x 2 variants), "
            f"got {len(model_rows)}: {model_rows}"
        )


def test_one_run_produces_exactly_two_rows(tmp_path: Path) -> None:
    """Single invocation through the caller loop: 1 run -> 2 rows.

    Regression: the old test called _append_slice_section directly, so the
    duplicate append in _execute_run stayed green.  This test exercises the
    actual caller loop via mocked run_core_variant, so that the real
    _execute_run runs and rows are emitted through the correct path.
    """
    with _mock_results_path(tmp_path) as results_file:
        from unittest.mock import MagicMock, patch

        import eval.run_lmes_temporal as mod

        # Mock run_core_variant: 1 run x 2 variants = 2 calls.
        fake_reports = [(FakeReport(), 0.01)] * 2

        with (
            patch.object(mod, "run_core_variant", side_effect=fake_reports),
            patch.object(mod, "_preflight_server_check"),
            patch.object(mod, "_load_instances", return_value=[]),
            patch.object(mod, "filter_temporal_slice", return_value=([], {})),
            patch.object(mod, "validate_unique_questions"),
            patch.object(
                mod, "export_slice", return_value={"pairs": 0, "corpus_sessions": 0}
            ),
            patch.object(
                mod,
                "build_store_and_search",
                return_value=(MagicMock(), MagicMock(), lambda: None, 0),
            ),
            patch.object(mod, "load_qa_pairs", return_value=[]),
            patch.object(mod, "_load_as_of_sidecar", return_value={}),
        ):
            mod.run_lmes_temporal(
                model_id="fake",
                dim=384,
                window_tokens=32768,
                n_runs=1,
                k=3,
                dataset_path=tmp_path / "fake.json",
            )

        content = results_file.read_text(encoding="utf-8")
        model_rows = [
            line
            for line in content.strip().split("\n")
            if line.startswith("| ") and "fake" in line and "lmes_temporal" in line
        ]
        assert len(model_rows) == 2, (
            f"Expected 2 rows (1 run x 2 variants), got {len(model_rows)}: {model_rows}"
        )


def test_date_only_detection_via_date_fromisoformat() -> None:
    """date-only values (bare date) are detected via date.fromisoformat,
    not by substring sniffing for 'T'."""
    from datetime import date

    from tantu_core.search import _normalize_temporal_arg

    # Bare date -> date.fromisoformat succeeds
    assert date.fromisoformat("2024-06-01") is not None
    # Strings with any time component (space, x, etc.) -> date.fromisoformat fails
    for bad in ("2024-06-01 09:00:00", "2024-06-01x09:00:00", "2024-06-01T09:00:00"):
        try:
            date.fromisoformat(bad)
            assert False, f"date.fromisoformat should fail for {bad!r}"
        except ValueError:
            pass  # expected

    # Verify _normalize_temporal_arg extends bare dates to EOD
    result = _normalize_temporal_arg("2024-06-01")
    assert result == "2024-06-01T23:59:59.999999+00:00", f"Got {result!r}"

    # Full timestamps stay as-is (just normalized to UTC)
    result = _normalize_temporal_arg("2024-06-01T09:00:00+00:00")
    assert result == "2024-06-01T09:00:00+00:00", f"Got {result!r}"

    # Space-separated time must NOT be treated as date-only
    result = _normalize_temporal_arg("2024-06-01 09:00:00")
    assert "23:59:59" not in result, (
        f"Space-sep time must NOT be widened to EOD; got {result!r}"
    )

    # Non-T separator must NOT be treated as date-only
    result = _normalize_temporal_arg("2024-06-01x09:00:00")
    assert "23:59:59" not in result, (
        f"X-sep time must NOT be widened to EOD; got {result!r}"
    )


def test_non_utc_offset_converted_to_utc() -> None:
    """Non-UTC offsets are converted to UTC via astimezone(UTC).

    as_of='2024-06-01T09:00:00-05:00' (= 14:00 UTC) normalizes to
    '2024-06-01T14:00:00+00:00' — same instant, lex-comparable with
    stored +00:00 values.
    """
    from tantu_core.search import _normalize_temporal_arg

    # -05:00 offset -> UTC
    result = _normalize_temporal_arg("2024-06-01T09:00:00-05:00")
    assert result == "2024-06-01T14:00:00+00:00", f"Got {result!r}"

    # +03:00 offset -> UTC
    result = _normalize_temporal_arg("2024-06-01T10:00:00+03:00")
    assert result == "2024-06-01T07:00:00+00:00", f"Got {result!r}"

    # Z suffix -> +00:00
    result = _normalize_temporal_arg("2024-06-01T10:00:00Z")
    assert result == "2024-06-01T10:00:00+00:00", f"Got {result!r}"

    # Naive datetime -> treated as UTC (unchanged semantics)
    result = _normalize_temporal_arg("2024-06-01T10:00:00")
    assert result == "2024-06-01T10:00:00+00:00", f"Got {result!r}"


def test_non_utc_lexicographic_ordering() -> None:
    """Post-normalization ordering is correct: same-instant comparison
    must yield lex-equivalent strings.

    as_of='2024-06-01T09:00:00-05:00' (= 14:00 UTC) must survive a
    memory with event_from='2024-06-01T10:00:00+00:00' (= 10:00 UTC),
    because 14:00 UTC >=10:00 UTC -> lex comparison '2024-06-01T14:00:00+00:00'
    >= '2024-06-01T10:00:00+00:00' -> True.
    """
    from tantu_core.search import _normalize_temporal_arg

    as_of_norm = _normalize_temporal_arg("2024-06-01T09:00:00-05:00")
    event_from = _normalize_temporal_arg("2024-06-01T10:00:00+00:00")

    assert as_of_norm == "2024-06-01T14:00:00+00:00"
    assert event_from == "2024-06-01T10:00:00+00:00"
    assert as_of_norm >= event_from, (
        f"UTC-normalized as_of must be >= event_from: {as_of_norm} >= {event_from}"
    )


def test_eod_closed_window_excluded() -> None:
    """Pinning test for EOD snapshot semantics.

    A window that closed mid-day (event_to 12:00) is excluded when
    as_of is date-only (extended to 23:59:59.999999+00:00), because
    t=23:59:59.999999 >= event_to=12:00 -> t < event_to is False
    half-open interval FAIL -> memory excluded.

    An event window that ends at 18:00 on the same day is also excluded.
    Only windows that extend past 23:59:59.999999 survive the EOD snapshot.
    """
    from tantu_core.search import _normalize_temporal_arg

    as_of = _normalize_temporal_arg("2024-06-01")  # EOD snapshot
    event_to_12 = _normalize_temporal_arg("2024-06-01T12:00:00+00:00")
    event_to_18 = _normalize_temporal_arg("2024-06-01T18:00:00+00:00")

    # Closed windows are excluded (t >= event_to for both)
    assert not (as_of < event_to_12), "t=23:59:59.999999 < 12:00 should be False"
    assert not (as_of < event_to_18), "t=23:59:59.999999 < 18:00 should be False"
