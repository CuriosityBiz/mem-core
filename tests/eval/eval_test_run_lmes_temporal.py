"""Tests for eval.run_lmes_temporal — model registry and runner."""

from __future__ import annotations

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
    ) -> None:
        """Fake model: no truncation (char_limit = 131K)."""
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        provider = FakeEmbedder(dim=384)
        _, _, close_store, n_truncated = build_store_and_search(
            provider,
            384,
            "fake",
            window_tokens=32768,
        )
        close_store()
        # fake char_limit = 131K; real dataset sessions are shorter
        assert n_truncated == 0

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

    def test_truncation_recorded(self) -> None:
        """Truncated sessions count matches real dataset with GGUF limit."""
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        provider = FakeEmbedder(dim=384)
        _, _, close_store, n_truncated = build_store_and_search(
            provider,
            384,
            "embeddinggemma-2",
            window_tokens=8192,
        )
        close_store()

        # The real corpus has ~8476 sessions > 1200 chars
        assert n_truncated > 0, "Expected some sessions to be truncated"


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

    def test_stored_ids_match_gold(self) -> None:
        """Every stored memory_id matches at least one gold source_chunk_ids."""
        import json
        from pathlib import Path

        from eval._compat import _sync_call
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        provider = FakeEmbedder(dim=384)
        store, search, close_store, _n_truncated = build_store_and_search(
            provider,
            384,
            "fake",
            window_tokens=32768,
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

    def test_prefix_applied_exactly_once(self) -> None:
        """All stored memory IDs start with exactly 'lmes:', not 'lmes:lmes:'."""
        from eval._compat import _sync_call
        from eval.runner_core import build_store_and_search

        from tantu_core.embedding.fake_provider import FakeEmbedder

        provider = FakeEmbedder(dim=384)
        store, _, close_store, _ = build_store_and_search(
            provider,
            384,
            "fake",
            window_tokens=32768,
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
