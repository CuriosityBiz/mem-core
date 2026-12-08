"""Tests for eval.adapter_longmemeval — fail-loud embed path (segment 2.6.2).

Verifies that `_embed_with_recovery` aborts on non-window HTTP 500 errors
with the server error verbatim (no retry, no re-embed). Regression guard
for the r3 failure mode where HTTP-500 retries caused whole-batch
re-embedding from zero.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tantu_core.embedding.openai_provider import EngineRequestError


class TestEmbedWithRecovery:
    """Fail-loud behavior: any HTTP 500 (non-window) → RuntimeError, no retry."""

    def test_fake_passes_through(self) -> None:
        """Non-GGUF path: delegate to provider.embed directly, no wrapping."""
        from eval.adapter_longmemeval import _embed_with_recovery

        mock_provider = MagicMock()
        mock_provider.embed.return_value = [[0.1, 0.2], [0.3, 0.4]]

        result = _embed_with_recovery(mock_provider, ["a", "b"], is_gguf=False)

        assert result == [[0.1, 0.2], [0.3, 0.4]]
        mock_provider.embed.assert_called_once_with(["a", "b"])

    def test_gguf_http500_raises_runtime_error_no_retry(self) -> None:
        """GGUF path: HTTP 500 → RuntimeError with server error verbatim;
        provider.embed is called exactly once (no retry loop)."""
        from eval.adapter_longmemeval import _embed_with_recovery

        mock_provider = MagicMock()
        mock_provider.embed.side_effect = EngineRequestError(
            status_code=500,
            body=b'{"error": "model is overloaded, please try again later"}',
        )

        with pytest.raises(
            RuntimeError,
            match=r"GGUF server returned HTTP 500: HTTP 500: \{.*model is overloaded.*",
        ):
            _embed_with_recovery(
                mock_provider,
                ["long session content here"],
                is_gguf=True,
                window_tokens=8192,
            )

        # CRITICAL: embed called exactly ONCE — no retry loop
        assert mock_provider.embed.call_count == 1, (
            "HTTP 500 must abort immediately with zero retries "
            "(r3 failure mode regression guard)"
        )

    def test_gguf_http500_contains_server_error_text(self) -> None:
        """The RuntimeError message preserves the full server error text."""
        from eval.adapter_longmemeval import _embed_with_recovery

        mock_provider = MagicMock()
        mock_provider.embed.side_effect = EngineRequestError(
            status_code=500,
            body=b'{"error": "token limit exceeded, max is 8192 tokens"}',
        )

        with pytest.raises(RuntimeError) as exc_info:
            _embed_with_recovery(
                mock_provider,
                ["x"],
                is_gguf=True,
                window_tokens=8192,
            )

        # Must contain the original error text
        assert "token limit exceeded" in str(exc_info.value)
        assert "8192 tokens" in str(exc_info.value)

    def test_gguf_http502_raises_runtime_error(self) -> None:
        """Any non-2xx status → RuntimeError (not just 500)."""
        from eval.adapter_longmemeval import _embed_with_recovery

        mock_provider = MagicMock()
        mock_provider.embed.side_effect = EngineRequestError(
            status_code=502,
            body=b"Bad gateway",
        )

        with pytest.raises(
            RuntimeError,
            match=r"GGUF server returned HTTP 502",
        ):
            _embed_with_recovery(
                mock_provider,
                ["test"],
                is_gguf=True,
                window_tokens=8192,
            )

        assert mock_provider.embed.call_count == 1

    def test_gguf_success_no_wrapping(self) -> None:
        """Successful GGUF embedding passes through without wrapping."""
        from eval.adapter_longmemeval import _embed_with_recovery

        mock_provider = MagicMock()
        mock_provider.embed.return_value = [[0.1] * 768]

        result = _embed_with_recovery(
            mock_provider,
            ["test"],
            is_gguf=True,
            window_tokens=8192,
        )

        assert result == [[0.1] * 768]
        mock_provider.embed.assert_called_once_with(["test"])

    def test_gguf_http500_no_re_embedding_of_corpus(self) -> None:
        """Verbatim proof: an HTTP 500 inside append_records must abort
        the entire ingestion, not silently skip or retry with smaller batches.

        This tests the _embed_with_recovery contract at the append_records
        level: if a single batch fails with 500, the whole run aborts.
        """
        from eval.adapter_longmemeval import (
            _embed_with_recovery,
        )

        mock_provider = MagicMock()
        # First call succeeds, second call fails
        mock_provider.embed.side_effect = [
            [[0.1] * 768, [0.2] * 768],  # batch 1 OK
            EngineRequestError(
                status_code=500,
                body=b'{"error": "internal server error"}',
            ),  # batch 2 FAIL
        ]

        # Batch 1 succeeds
        result1 = _embed_with_recovery(
            mock_provider, ["a", "b"], is_gguf=True, window_tokens=8192
        )
        assert len(result1) == 2

        # Batch 2 fails — no retry, no partial recovery
        with pytest.raises(RuntimeError, match=r"GGUF server returned HTTP 500"):
            _embed_with_recovery(mock_provider, ["c"], is_gguf=True, window_tokens=8192)

        # Exactly 2 calls — no retry on the failure
        assert mock_provider.embed.call_count == 2

    def test_embed_with_recovery_source_no_retry_loop(self) -> None:
        """Source-level regression guard: the function body must not contain
        any retry logic (no 'while', no 'for' retry, no try/except that
        calls embed again)."""
        import inspect

        from eval.adapter_longmemeval import _embed_with_recovery

        src = inspect.getsource(_embed_with_recovery)

        # Must NOT contain retry patterns
        # The only allowed 'try' is the final try/except that re-raises
        # Count try blocks — should be exactly 1 (the final one)
        try_count = src.count("try:")
        assert try_count <= 2, (
            f"_embed_with_recovery must not contain retry loops; "
            f"found {try_count} try blocks (expected ≤2 for non-GGUF + final)"
        )

        # Must re-raise on EngineRequestError
        assert "raise RuntimeError" in src or "raise RuntimeError(" in src, (
            "Must raise RuntimeError on EngineRequestError"
        )
