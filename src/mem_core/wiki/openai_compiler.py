"""OpenAI-compatible wiki compiler adapter (design §3.3, §10 segment W8).

Wraps an OpenAI-compatible chat-completions endpoint behind the
:class:`~mem_core.wiki.compile.WikiCompiler` protocol — the real
endpoint for W7's compile pass, preset-driven exactly like the sync
judge's OpenAI adapter ``openai_judge.py`` (same field scheme as
:class:`~mem_core.config.WikiPreset`, which mirrors
:class:`~mem_core.config.JudgePreset` field for field).

Design notes (W8 rulings):

- **Endpoint** — ``POST {base_url}/chat/completions`` carrying the
  pinned ``wiki-compile/1`` system prompt (``request.system_prompt``)
  and the assembled user prompt (``request.prompt``) from W7's prompt
  assembly.  The wire shape mirrors the judge: ``{model, temperature:
  0, messages}`` — ``temperature=0`` is the judge precedent and keeps
  the compiled text as stable as the endpoint allows (§3.4
  anti-thrash).
- **One request per page, no retry** — :meth:`WikiOpenAICompiler.
  wiki_compile` issues exactly ONE HTTP request; every failure raises
  a typed error after the single attempt.  W7's reject-whole machinery
  catches it: the page keeps its old body and counts one rejection.
  Timeouts come from the preset ``timeout`` field (explicit overrides
  beat the preset, judge precedent).
- **Neutralisation stays in W7** — the adapter wraps nothing itself:
  ``request.prompt`` goes on the wire byte-for-byte.  W7's prompt
  assembly already escapes forged delimiter triples (its
  ``_neutralise`` rule); re-escaping here would double-wrap and
  corrupt legitimate text.  The tests assert the wire body equals the
  assembled prompt exactly.
- **Counts** — ``response.usage`` (prompt/completion/total tokens)
  accumulates per issued request on the adapter itself
  (:attr:`WikiOpenAICompiler.counts`, a frozen
  :class:`WikiCompilerCounts` snapshot — the ``JudgeCounts``
  precedent).  The run report reads counts only; page content never
  enters the counts.  A request is counted BEFORE it is issued (judge
  review fix): a 429/500 storm must show up in the report.
- **Errors** — the error family is module-local (the sync judge's
  ``openai_judge.py`` precedent):
  :class:`WikiNetworkError` (transport failure incl. timeout),
  :class:`WikiEngineRequestError` (non-2xx),
  :class:`WikiMalformedResponseError` (body not valid JSON),
  :class:`WikiEmptyChoiceError` (no usable content).  All derive from
  :class:`WikiCompilerError`.  ``sync/errors.py`` is untouched.
- **Key-only logging** — logs carry model, page key, status and
  counts; page text never appears in a log record or an exception
  message (W7's log rule).  :class:`WikiEngineRequestError` keeps the
  response body OFF the message — a misbehaving endpoint can echo the
  request prompt (page content) in its error body (the judge's review
  fix); the status code is the safe signal.
- **Preset resolution** — ``preset=None`` resolves
  ``sync.wiki.active_preset`` from :func:`~mem_core.config.
  get_settings` into the ``wiki_presets`` table; the shipped default
  names ``lemonade-qwen4`` (W6).  An empty or missing key raises
  ``ValueError`` at construction — the pass is opt-in and ships gated
  (judge precedent).  ``api_key_env`` names the environment variable
  to read, the judge's resolution convention: ``os.environ.get``,
  empty resolved key → no ``Authorization`` header.  The preset
  carries the variable name, so ``LEMONADE_API_KEY`` /
  ``OLLAMA_CLOUD_API_KEY`` work with no code change.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import httpx

from mem_core.config import Settings, WikiPreset
from mem_core.wiki.compile import CompileRequest

_LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error family (module-local, judge precedent — sync/errors.py untouched)
# ---------------------------------------------------------------------------


class WikiCompilerError(Exception):
    """Base of the wiki compiler's module-local error family.

    W7's reject-whole machinery catches every ``wiki_compile`` failure
    and keeps the page's old body, so no caller has to distinguish the
    subclasses to stay safe — the typed names exist for the run report
    and for callers that want to react differently (a timeout may be
    worth retrying by hand; a malformed response is not).
    """


class WikiNetworkError(WikiCompilerError):
    """Transport-level failure: connection refused, DNS, timeout.

    Raised after a single attempt (never retried).  The message
    carries the httpx exception TYPE NAME only — httpx messages can
    carry request context, and W7's reject path logs exception
    messages, so page content must never reach one (W7's log rule).
    The original exception stays available as ``__cause__``.
    """


class WikiEngineRequestError(WikiCompilerError):
    """Non-2xx HTTP response from the compile endpoint.

    Mirrors the judge's ``EngineRequestError`` ruling: ``body_summary``
    stays OFF the exception message — a misbehaving endpoint or proxy
    can echo the request prompt (page content) in its error body, and
    W7 logs exception messages.  Logs carry ids and counts only; the
    status code is the safe signal.  The attribute remains for callers
    that opt in.

    Attributes:
        status_code: The HTTP status code from the failed response.
        body_summary: First 200 characters of the response body,
            truncated with an ellipsis if longer — deliberately NOT
            part of ``str(exc)`` (see above).
    """

    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        decoded = body.decode("utf-8", errors="replace")
        truncated = decoded[:200]
        self.body_summary = truncated + "…" if len(decoded) > 200 else truncated
        super().__init__(f"HTTP {status_code}")


class WikiMalformedResponseError(WikiCompilerError):
    """The response body is not valid JSON (or not a JSON object).

    A 200 with an unparseable body is a typed failure, not a crash —
    raised after the single attempt, never retried.
    """


class WikiEmptyChoiceError(WikiCompilerError):
    """The response carries no usable page text.

    Raised when ``choices`` is missing or empty, the choice carries no
    message, the content is not a string, or the content is empty /
    whitespace-only (the adapter's "empty -> typed error" rule).
    """


# ---------------------------------------------------------------------------
# Report counts (JudgeCounts precedent — counts only, never content)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WikiCompilerCounts:
    """Call and token counts for the run report.

    The :class:`~mem_core.wiki.compile.WikiCompiler` port returns only
    the raw page text; the counts for the report live on the adapter
    itself and are snapshotted here.  Token counts come from
    ``response.usage``; a response without usage contributes zero.
    ``calls`` counts HTTP requests actually issued — a failed request
    counts too (it WAS issued).

    Attributes:
        calls: Number of HTTP requests actually issued.
        prompt_tokens: Summed ``usage.prompt_tokens`` across calls.
        completion_tokens: Summed ``usage.completion_tokens``.
        total_tokens: Summed ``usage.total_tokens``.
    """

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------


class WikiOpenAICompiler:
    """Compile one wiki page via an OpenAI-compatible chat endpoint.

    Implements :class:`~mem_core.wiki.compile.WikiCompiler` against
    ``POST {base_url}/chat/completions`` with the pinned
    ``wiki-compile/1`` system prompt and W7's assembled user prompt
    (judge wire precedent, ``temperature=0``).  All communication is
    async via ``httpx.AsyncClient`` — no ``asyncio.to_thread``
    anywhere.

    Explicit constructor overrides beat preset values.  When
    ``api_key`` is ``None`` and ``preset.api_key_env`` is non-empty,
    the value is read from ``os.environ[preset.api_key_env]``; when
    the resolved API key is empty, the ``Authorization`` header is
    omitted entirely (same resolution as the sync judge's
    ``OpenAIJudge``).

    One :meth:`wiki_compile` call makes exactly **one** HTTP request
    for one page; failures raise a typed error after the single
    attempt (never retried) and W7's reject-whole machinery keeps the
    page's old body.

    Args:
        preset: Wiki compiler preset carrying model_id, base_url,
            api_key_env and timeout.  If ``None``, the active preset
            named by ``sync.wiki.active_preset`` is resolved from
            :func:`~mem_core.config.get_settings` — the shipped
            default names ``lemonade-qwen4`` (W6).  A ``ValueError``
            is raised when no active wiki preset is configured (the
            pass is opt-in; it ships gated).
        base_url: Optional explicit override for the API base URL.
            Falls back to ``preset.base_url`` when ``None``.  An empty
            result raises ``ValueError`` — no provider default exists
            for the compile endpoint.
        api_key: Optional explicit API key.  When ``None``, reads from
            ``os.environ[preset.api_key_env]`` (when
            ``preset.api_key_env`` is non-empty).  When the resolved
            key is empty, no ``Authorization`` header is sent.
        timeout: Optional explicit timeout in seconds.  Falls back to
            ``preset.timeout`` when ``None``.

    Example:
        >>> from mem_core.config import WikiPreset
        >>> from mem_core.wiki.openai_compiler import WikiOpenAICompiler
        >>> preset = WikiPreset(
        ...     model_id="Qwen4-35B-A3B-UD-Q6_K_XL-Loom",
        ...     base_url="http://localhost:13305/v1",
        ... )
        >>> compiler = WikiOpenAICompiler(preset)
    """

    def __init__(
        self,
        preset: WikiPreset | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
    ) -> None:
        from mem_core.config import get_settings

        if preset is None:
            preset = _resolve_active_preset(get_settings())
        self._preset: WikiPreset = preset
        self._model_id = preset.model_id
        # Both harness families in the plan are OpenAI-compatible
        # endpoints (WikiPreset docstring), so the engine label never
        # branches — same as the judge adapter.
        self._engine = preset.engine

        # Resolve overrides: explicit > preset.  An empty base URL has
        # no provider default for the compile endpoint, so it is a
        # configuration error rather than a silent request failure.
        self._base_url = (base_url if base_url is not None else preset.base_url).rstrip(
            "/"
        )
        if not self._base_url:
            raise ValueError(
                "wiki compiler base_url is empty — set it on the preset or "
                "pass an explicit override (the compile pass has no provider "
                "default)"
            )
        self._timeout = timeout if timeout is not None else preset.timeout

        # API key resolution (openai_judge.py precedent): the preset
        # names the environment variable; an empty resolved key sends
        # no Authorization header (Lemonade accepts keyless requests).
        raw_key = api_key
        if raw_key is None and preset.api_key_env:
            raw_key = os.environ.get(preset.api_key_env)
        # Treat empty string as None (no header).
        self._api_key = raw_key if raw_key else None

        self._client: httpx.AsyncClient | None = None

        # Counts for the run report — updated per issued request.
        self._calls: int = 0
        self._prompt_tokens: int = 0
        self._completion_tokens: int = 0
        self._total_tokens: int = 0

    # -- WikiCompiler ---------------------------------------------------------

    async def wiki_compile(self, request: CompileRequest) -> str:
        """Compile one page with exactly one chat-completions request.

        The request carries the pinned ``wiki-compile/1`` system
        prompt and W7's assembled user prompt — the adapter wraps
        nothing itself (W7's prompt assembly already neutralises
        forged delimiter triples; re-escaping here would double-wrap).

        Only the request *shape* is logged (model, page key, status,
        content character count) — the assembled prompt, the atoms and
        the response text are never logged (W7's log rule).

        Args:
            request: The fully assembled page request from W7.

        Returns:
            The raw model output (markdown, exactly as the prompt's
            rule 5 shapes it).  Validation happens in W7, pre-storage.

        Raises:
            WikiNetworkError: On a transport failure (incl. timeout).
            WikiEngineRequestError: On a non-2xx HTTP response.
            WikiMalformedResponseError: When the body is not valid JSON.
            WikiEmptyChoiceError: When the response carries no usable
                page text.
        """
        client = self._ensure_client()
        _LOG.info(
            "wiki compile: model=%s page_key=%s",
            self._model_id,
            request.page_key,
        )
        # Counted BEFORE the request (judge review fix): the request
        # WAS issued — a 429/500 storm must show up in the report.
        self._calls += 1
        try:
            response = await client.post(
                f"{self._base_url}/chat/completions",
                json={
                    "model": self._model_id,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": request.system_prompt},
                        {"role": "user", "content": request.prompt},
                    ],
                },
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise WikiEngineRequestError(
                exc.response.status_code, exc.response.content
            ) from exc
        except httpx.HTTPError as exc:
            # Transport failure (incl. the preset timeout).  Type name
            # only: W7's reject path logs exception messages, so page
            # content must never reach one (W7's log rule).
            raise WikiNetworkError(
                f"wiki compile endpoint error: {type(exc).__name__}"
            ) from exc

        try:
            body: Any = response.json()
        except ValueError as exc:
            raise WikiMalformedResponseError(
                "wiki compile response body is not valid JSON"
            ) from exc
        # Usage is recorded BEFORE content extraction (judge order):
        # the request was issued and the tokens were spent, even when
        # the response carries no usable page text.
        self._record_usage(body)

        text = _extract_content(body)
        _LOG.info(
            "wiki compile: status=%d page_key=%s content_chars=%d",
            response.status_code,
            request.page_key,
            len(text),
        )
        return text

    # -- Report counts ---------------------------------------------------------

    @property
    def counts(self) -> WikiCompilerCounts:
        """Frozen snapshot of call and token counts for the report.

        Read by the compile run report after the pass (the judge's
        ``counts`` precedent).  ``calls`` counts HTTP requests
        actually issued; failures count too — they were issued.
        """
        return WikiCompilerCounts(
            calls=self._calls,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            total_tokens=self._total_tokens,
        )

    # -- Lifecycle ---------------------------------------------------------------

    async def close(self) -> None:
        """Close the underlying HTTP client.

        Call this in tests or at shutdown to avoid resource leaks.
        """
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # -- Internal -----------------------------------------------------------------

    def _record_usage(self, body: Any) -> None:
        """Accumulate ``response.usage`` token counts (missing → zero)."""
        usage = body.get("usage") if isinstance(body, dict) else None
        if not isinstance(usage, dict):
            return
        self._prompt_tokens += _as_token_count(usage.get("prompt_tokens"))
        self._completion_tokens += _as_token_count(usage.get("completion_tokens"))
        self._total_tokens += _as_token_count(usage.get("total_tokens"))

    def _ensure_client(self) -> httpx.AsyncClient:
        """Return the HTTP client, creating it lazily on first call.

        Sets the ``Authorization: Bearer <key>`` header only when
        :attr:`_api_key` is non-empty, and applies the bounded
        ``timeout`` from the preset or the explicit override.

        Returns:
            Configured :class:`httpx.AsyncClient`.
        """
        if self._client is None:
            kwargs: dict[str, Any] = {
                "base_url": self._base_url,
                "timeout": self._timeout,
                "follow_redirects": False,
            }
            if self._api_key:
                kwargs["headers"] = {"Authorization": f"Bearer {self._api_key}"}
            self._client = httpx.AsyncClient(**kwargs)
        return self._client


# ---------------------------------------------------------------------------
# Response parsing — judge extraction, empty content is a typed error
# ---------------------------------------------------------------------------


def _extract_content(body: Any) -> str:
    """Pull ``choices[0].message.content`` out of a completions body.

    Extraction mirrors the judge's ``_extract_content`` step for step;
    the addition is the adapter's "empty -> typed error" rule: content
    that is missing, not a string, or empty/whitespace-only raises
    :class:`WikiEmptyChoiceError` instead of returning an empty page.

    Raises:
        WikiEmptyChoiceError: When the body is not a JSON object or
            carries no usable content string.
    """
    if not isinstance(body, dict):
        raise WikiEmptyChoiceError("wiki compile response body is not a JSON object")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise WikiEmptyChoiceError("wiki compile response has no choices")
    choice: Any = choices[0]
    if not isinstance(choice, dict):
        raise WikiEmptyChoiceError("wiki compile response choice is not an object")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise WikiEmptyChoiceError("wiki compile response choice has no message")
    text = message.get("content")
    if not isinstance(text, str):
        raise WikiEmptyChoiceError(
            "wiki compile response message has no content string"
        )
    if not text.strip():
        raise WikiEmptyChoiceError("wiki compile response content is empty")
    return text


def _as_token_count(value: Any) -> int:
    """Coerce a ``usage`` field to a token count (bools and junk → 0)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value


# ---------------------------------------------------------------------------
# Preset resolution
# ---------------------------------------------------------------------------


def _resolve_active_preset(settings: Settings) -> WikiPreset:
    """Resolve the active wiki compiler preset from *settings*.

    Reads ``sync.wiki.active_preset`` into the top-level
    ``wiki_presets`` table.  Raises ``ValueError`` when no preset is
    named or the named preset is missing — the compile pass is opt-in
    (invariant 1: the atom write path stays deterministic) and an
    unconfigured compiler must fail loudly at construction rather than
    issue requests.
    """
    name: str = settings.sync.wiki.active_preset
    if not name:
        raise ValueError(
            "no active wiki compiler preset — set sync.wiki.active_preset "
            "(the wiki compile pass is opt-in and ships gated)"
        )
    preset: WikiPreset | None = settings.wiki_presets.get(name)
    if preset is None:
        raise ValueError(f"wiki preset {name!r} not found in wiki_presets")
    return preset
