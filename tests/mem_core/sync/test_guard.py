"""Export guard tests — segment 3.21.

Per-pattern positive and negative coverage, the placeholder and
documentation-example exclusions, the id-only contract (``scan``
returns pattern names, never matched text) and scan purity —
deterministic, stateless, names only — including the hypothesis
properties.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mem_core.sync import guard

#: The pattern names the table may return — the subset property of
#: :func:`test_scan_is_pure` asserts every hit is one of these.
_PATTERN_NAMES = frozenset(
    {
        "aws_access_key",
        "private_key_block",
        "jwt",
        "bearer_token",
        "github_token",
        "slack_token",
        "google_api_key",
        "stripe_secret_key",
        "openai_secret_key",
        "secret_assignment",
        "uri_userinfo_password",
    }
)

# ---------------------------------------------------------------------------
# Positives — one match per pattern, plus the shape variants
# ---------------------------------------------------------------------------

_POSITIVES: list[tuple[str, str]] = [
    (
        "rotate the deploy key AKIAABCDEFGHIJKLMNOP before friday",
        "aws_access_key",
    ),
    (
        "temporary credential ASIAABCDEFGHIJKLMNOP expires at midnight",
        "aws_access_key",
    ),
    ("-----BEGIN RSA PRIVATE KEY-----", "private_key_block"),
    ("-----BEGIN OPENSSH PRIVATE KEY-----", "private_key_block"),
    ("-----BEGIN EC PRIVATE KEY-----", "private_key_block"),
    (
        "session token "
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
        "jwt",
    ),
    ("Authorization: Bearer abcdef0123456789abcdef", "bearer_token"),
    # The keyword is case-insensitive.
    ("bearer abcdef0123456789abcdef", "bearer_token"),
    (
        "classic token ghp_16CharTestTokenAAAAAAAAAAAAAAAAAAAAA",
        "github_token",
    ),
    ("slack integration xoxb-123456789012-abcdef", "slack_token"),
    ("AIzaSyAAAAAAAAAABBBBBBBBBBCCCCCCCCCCCD12", "google_api_key"),
    ("billing key sk_live_abcdef1234567890", "stripe_secret_key"),
    ("billing key sk_test_abcdef1234567890", "stripe_secret_key"),
    ("openai key sk-abcdef1234567890abcdef", "openai_secret_key"),
    ('config has api_key = "abc123def456ghi789"', "secret_assignment"),
    ("password: hunter2hunter2hunter2", "secret_assignment"),
    ("TOKEN=SuPerSeCrEtVaLuE123", "secret_assignment"),
    # Vendor-qualified assignment names (review fix: the old bare-keyword
    # ``\b`` anchors missed every one of these).
    (
        "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI0123456789abcdef",
        "secret_assignment",
    ),
    ("SECRET_KEY=abcdefghijklmnopqrstuvwxyz012345", "secret_assignment"),
    ("API_TOKEN=abcdef0123456789abcdef", "secret_assignment"),
    ("AUTH_TOKEN=abcdef0123456789abcdef", "secret_assignment"),
    # A base64 value's ``=`` padding belongs to the captured value.
    ("base64token=QUJDREVGR0hJSktMTU5PUFFSU1ZVWy05OA==", "secret_assignment"),
    # A real value merely containing a placeholder word still holds
    # (the substring rule used to exclude it — review fix).
    ("api_key=myexamplekey12345678", "secret_assignment"),
    (
        "db postgres://admin:hunter2secret@db.internal:5432/mem",
        "uri_userinfo_password",
    ),
]

# ---------------------------------------------------------------------------
# Negatives — clean text, the repo's own ids, placeholders, doc examples
# ---------------------------------------------------------------------------

_NEGATIVES: list[str] = [
    "a clean memory about gardens and the weather",
    # A 64-hex sha256 memory id — the repo's own identifiers must never
    # hold a memory back (no naked-entropy scanning).
    "the memory id is " + "a1b2c3d4" * 16,
    # The AWS docs' canonical example key.
    "key AKIAIOSFODNN7EXAMPLE is the documentation example",
    # Placeholder values on the secret-assignment capture group.
    "api_key = aaaaaaaaaaaaaaaaaaaa",
    "api_key = your_api_key_here",
    "api_key=changeme123456789012",
    "password: placeholder_value_here",
    "token: test1234567890abcdef",
    "secret = sample-secret-value-0001",
    # Values too short to be a secret.
    "api_key = abc",
    "the token is short",
    # URLs without a password — the colon between user and ``@`` is
    # the signal; these never match.
    "https://example.com:443/path",
    "https://user@example.com/repo",
    "git@github.com:alice/repo.git",
    "ssh://git@github.com:alice/repo",
    # A URI whose password is a placeholder.
    "https://admin:CHANGEME@db.internal",
    # Ordinary prose that mentions credential words.
    "meeting notes: rotate the api key and review the token policy",
    # Prose that looks like an assignment but carries no value.
    "my token is not a secret here",
    "the answer is 42",
]


@pytest.mark.parametrize(("text", "expected"), _POSITIVES)
def test_scan_matches_credential_patterns(text: str, expected: str) -> None:
    """Each credential pattern fires on its shape — and on nothing
    else in the text (the result is exactly the one expected name)."""
    assert guard.scan(text) == (expected,)


@pytest.mark.parametrize("text", _NEGATIVES)
def test_scan_ignores_clean_text(text: str) -> None:
    """Clean text, documentation examples, placeholders and the
    repo's own 64-hex ids never hold a memory back."""
    assert guard.scan(text) == ()


# ---------------------------------------------------------------------------
# The id-only contract and purity
# ---------------------------------------------------------------------------


def test_scan_returns_names_never_matched_text() -> None:
    """The scan result carries pattern names only — the secret itself
    never travels in the return value ("reported by id only")."""
    secret = "AKIAABCDEFGHIJKLMNOP"
    result = guard.scan(f"deploy key {secret} now")
    assert result == ("aws_access_key",)
    assert secret not in result


def test_scan_orders_names_by_table_and_deduplicates() -> None:
    """Multiple matches of one pattern yield its name once; names come
    back in table order."""
    text = (
        "ghp_16CharTestTokenAAAAAAAAAAAAAAAAAAAAA "
        "AKIAABCDEFGHIJKLMNOP "
        "ghp_16CharTestTokenAAAAAAAAAAAAAAAAAAAAA"
    )
    assert guard.scan(text) == ("aws_access_key", "github_token")


@given(st.text())
def test_scan_is_pure(text: str) -> None:
    """Deterministic, stateless, names only: the same text scans to
    the same tuple, and every name is a table name."""
    first = guard.scan(text)
    assert guard.scan(text) == first
    assert set(first) <= _PATTERN_NAMES


# ---------------------------------------------------------------------------
# Placeholder adjacency — the docs example beside a real key (review fix)
# ---------------------------------------------------------------------------


def test_real_key_beside_the_doc_example_still_fires() -> None:
    """A real key embedded in text that also carries the documentation
    example is found: the aws rule carries no placeholder check, and
    the known-example exclusion is exact-value, never adjacency."""
    text = "compare AKIAIOSFODNN7EXAMPLE with AKIAZQ9LMNO3PLM456AB done"
    assert guard.scan(text) == ("aws_access_key",)


def test_doc_example_alone_never_fires() -> None:
    """The documentation example is excluded on its own and when it is
    the value of an assignment — the exclusion is exact-value only."""
    assert guard.scan("key AKIAIOSFODNN7EXAMPLE is the documentation example") == ()
    assert guard.scan("api_key=AKIAIOSFODNN7EXAMPLE") == ()
