"""Export guard — credential-pattern scan for the push plan (segment 3.21).

A memory that leaves the machine cannot be recalled from a shared repo
(plan §7.5), which is why the guard was kept: it is the plan's last
line against a secret reaching a shared repo (plan §6 risk row —
"A secret or a private memory reaches a shared repo").  Until this
segment landed, the cluster project list was the only gate.

The guard is a **pure text scan**: module-level compiled patterns, no
filesystem access, no settings, no clock and no LLM (invariant 1 —
the zero-LLM write path).  :func:`scan` returns **pattern names only,
never the matched text** — the return type enforces "reported by id
only" downstream: push.py carries held ids in the plan and report,
the logs carry ids and counts, and the secret itself never travels
further than the memory that holds it (design.md §13.6, AGENT.md
"never log memory content at info level or above").

Detection scope — common credential patterns only:

* vendor-anchored prefixes (AWS access key id, GitHub token, Slack
  token, Google API key, Stripe secret key, OpenAI-style secret key),
* private key blocks (``-----BEGIN … PRIVATE KEY-----``),
* JWTs (three base64url segments), bearer tokens,
* context-keyword secret assignments (``api_key = …``,
  ``AWS_SECRET_ACCESS_KEY=…`` and friends — the keyword may sit inside
  a longer identifier; value ≥16 chars, placeholder values excluded),
* ``scheme://user:password@`` URIs — the leak path when provenance
  ``source_uri`` is shared verbatim (``sync.source_paths=True``).

**No naked-entropy scanning.**  Memory ids are 64-hex sha256 digests
and logs carry hashes, so an entropy rule would false-positive on the
repo's own identifiers; the vendor and context anchors above carry
their own signal.  Placeholder and documentation-example values
(``AKIAIOSFODNN7EXAMPLE``, ``your-key-here``, all-same-char runs) are
excluded on the captured secret group.

A held memory is not dropped and never deleted by the guard — it is
held back from the push and can be pushed deliberately through the
``allow_holdbacks`` override on the push chain (build_plan →
build_push_plan → run_push → run_cycle → ``mem sync
--allow-holdbacks``).  The guard reports; the user decides.
"""

from __future__ import annotations

import re
from typing import NamedTuple


#: Vendor-anchored and context-anchored credential patterns.  Each
#: rule names what it caught — the name is the only thing :func:`scan`
#: ever returns.  ``group`` is the capture group carrying the secret
#: value, checked against :func:`_is_placeholder`; ``None`` when the
#: whole match is the signal (vendor prefixes and key blocks are
#: distinctive enough to need no value check).
class _Rule(NamedTuple):
    name: str
    pattern: re.Pattern[str]
    group: int | None = None


_RULES: tuple[_Rule, ...] = (
    _Rule(
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    _Rule("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    _Rule(
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    ),
    _Rule(
        "bearer_token",
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]{20,}={0,2}"),
    ),
    _Rule("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    _Rule("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    _Rule("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}")),
    # Stripe before OpenAI-style: ``sk_live_``/``sk_test_`` must not be
    # eaten by the ``sk-`` rule (the hyphen keeps them disjoint anyway,
    # but the order documents the intent).
    _Rule("stripe_secret_key", re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    _Rule("openai_secret_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    _Rule(
        "secret_assignment",
        re.compile(
            # Vendor-tolerant keyword: the keyword may sit inside a
            # longer identifier — ``AWS_SECRET_ACCESS_KEY=``,
            # ``SECRET_KEY=``, ``API_TOKEN=`` and friends all match
            # (review fix: the old ``\b`` anchors around the bare
            # keyword missed every vendor-qualified name).  The value
            # class admits ``=`` for base64 padding.
            r"(?i)\b[A-Za-z0-9_]*(?:api[_-]?key|apikey|secret|token|passw(?:or)?d|pwd)"
            r"[A-Za-z0-9_]*\b\s*[:=]\s*['\"]?([A-Za-z0-9\-._~+/=]{16,})"
        ),
        group=1,
    ),
    _Rule(
        # ``scheme://user:password@host`` — also catches a credential
        # leak through a provenance ``source_uri`` shared verbatim.
        # The colon between user and ``@`` is the signal: a bare
        # ``user@host`` URL carries no password and never matches.
        "uri_userinfo_password",
        re.compile(r"[a-z][a-z0-9+.-]*://[^/\s:@]+:([^/\s@]+)@"),
        group=1,
    ),
)

#: Documentation-example values that must never hold a memory back —
#: the AWS docs' canonical example key is the one users paste into
#: samples and tests.
_KNOWN_DOC_EXAMPLES = frozenset({"AKIAIOSFODNN7EXAMPLE"})

#: Substrings marking a captured value as a template rather than a
#: real secret.  Matched as whole tokens or leading runs only (see
#: :func:`_is_placeholder`): a false hold is recoverable (the user
#: overrides), but the guard should not hold clean memories back — and
#: a real value merely *containing* a placeholder word must still hold.
_PLACEHOLDER_WORDS = ("example", "dummy", "changeme", "placeholder", "redacted")

_PLACEHOLDER_WORD = re.compile(
    r"(?:^|[^a-z0-9])(?:example|dummy|changeme|placeholder|redacted)(?:[^a-z0-9]|$)"
)
"""A placeholder word as a whole token — delimited by the value's start,
end or a non-alphanumeric character.  ``my-example-key`` carries one;
``myexamplekey123`` (a real value whose letters happen to spell
``example``) does not.
"""


def _is_placeholder(value: str) -> bool:
    """True when a captured secret value is a template or dummy.

    Excludes all-same-char runs, ``xxxx``-style padding, angle-bracket
    or shell-substitution templates (``<your-key>``, ``${TOKEN}``),
    values leading with ``test``/``sample``/``fake``/``your`` or a
    placeholder word, and placeholder words as whole tokens.  Applied
    only to capture groups — vendor-prefixed matches carry their own
    signal.
    """
    if len(set(value)) == 1:
        return True
    lowered = value.lower()
    if "xxxx" in lowered or "<" in value or "${" in value or "$(" in value:
        return True
    if lowered.startswith(("test", "sample", "fake", "your", *_PLACEHOLDER_WORDS)):
        return True
    return bool(_PLACEHOLDER_WORD.search(lowered))


def scan(text: str) -> tuple[str, ...]:
    """Return the names of the credential patterns matched in *text*.

    Args:
        text: The verbatim text to scan — a memory's content and,
            when provenance is shared verbatim, its source URI.

    Returns:
        The matched patterns' names, in table order, deduplicated —
        **names only, never the matched text**.  One name per rule at
        most: the caller reports holds by memory id, so the number of
        matches carries nothing the name does not.
    """
    hits: list[str] = []
    for rule in _RULES:
        for match in rule.pattern.finditer(text):
            value = (
                match.group(rule.group) if rule.group is not None else match.group(0)
            )
            if value in _KNOWN_DOC_EXAMPLES:
                continue
            if rule.group is not None and _is_placeholder(value):
                continue
            hits.append(rule.name)
            break
    return tuple(hits)
