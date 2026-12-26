"""Deterministic wiki lint pass (wiki plan §5.3, segment W9).

``lint_wiki`` reads the ``pages`` rows and the atoms beside them and
reports quality findings — no model calls, no embeddings unless the
caller opts into :func:`lint_wiki` with ``embed_check=True``.  The pass
is read-only: it never writes a page row, an outbox row or a file.

Checks (task list for W9, design §5.3 subset):

1. **Dangling citation** (ERROR) — a body citation whose 8-hex prefix
   matches no atom file in the topic tree.  The topic tree is derived
   from the store: every stored atom maps to its cluster path via
   :func:`mem_core.sync.layout.memory_path`, and a prefix is grounded
   when it prefixes a stored atom id.
2. **Missing atom** (ERROR) — ``atom_ids`` holds an id the store no
   longer knows (the same condition :meth:`PageStore.page_status`
   marks stale; the next compile drops the citation, §12.4).
3. **Stale page** (WARN) — :meth:`PageStore.page_status` staleness,
   surfaced with the count of atoms created since the last routing.
4. **Broken link** (ERROR) — a relative markdown link target in the
   body that does not resolve in the checkout (checked only when the
   caller passes ``checkout_root``; external and anchor-only links are
   skipped).
5. **Unsupported literal** (ERROR) — a body bullet whose 2+ digit
   numbers or ISO dates (outside the citation brackets) appear in no
   cited atom's text.  Dates are checked before numbers — the same
   ordering as the compile validator, which subsumes every ISO date in
   the number pass and names the violation more precisely.
6. **Summary embedding check** (WARN, opt-in) — behind
   ``embed_check=True`` (the design marks it optional): the page
   summary's best cosine against its cited atoms must reach
   :data:`EMBED_CHECK_COSINE`.  Default off — the flag-off path makes
   zero embedding calls.
7. **Unassigned atoms** (listed) — stored atoms routed to no page,
   from the union of ``routed_ids`` across all pages, as the index's
   Unassigned section would (§5.1).

Report discipline (§5.3, W10 gate): the report carries counts, page
keys and specific findings — never page content.  ``render`` prints
one line per finding; literal tokens named in a finding are the
smallest unit needed to act on it, never body excerpts.

See Also: :mod:`mem_core.wiki.compile` (the grounding rules this pass
re-checks live in ``_validate_output`` there); :mod:`mem_core.storage.page_store`
(:meth:`~mem_core.storage.page_store.PageStore.page_status`); the
design document's §5.3 and §12.3.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mem_core.storage.page_store import PageRecord, PageStore
from mem_core.sync.layout import WIKI_ROOT, memory_path
from mem_core.types import Memory
from mem_core.wiki.compile import AtomStore, QueryEmbedder

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEVERITY_ERROR: Final[str] = "ERROR"
SEVERITY_WARN: Final[str] = "WARN"

CHECK_DANGLING_CITATION: Final[str] = "dangling-citation"
CHECK_MISSING_ATOM: Final[str] = "missing-atom"
CHECK_STALE_PAGE: Final[str] = "stale-page"
CHECK_BROKEN_LINK: Final[str] = "broken-link"
CHECK_UNSUPPORTED_LITERAL: Final[str] = "unsupported-literal"
CHECK_EMBED_SUMMARY: Final[str] = "embed-summary"

#: Deterministic finding order: check order above, then page key, then
#: detail.  A run over the same store always prints the same report.
_CHECK_ORDER: Final[dict[str, int]] = {
    CHECK_DANGLING_CITATION: 0,
    CHECK_MISSING_ATOM: 1,
    CHECK_STALE_PAGE: 2,
    CHECK_BROKEN_LINK: 3,
    CHECK_UNSUPPORTED_LITERAL: 4,
    CHECK_EMBED_SUMMARY: 5,
}

EMBED_CHECK_COSINE: Final[float] = 0.95
"""The opt-in summary check's floor (task list item 6, design §5.3
optional): a page summary whose best cosine against its cited atoms is
below this is reported as a WARN."""

# The token rules mirror the compile validator's grounding subset
# (compile.py ``_ID8_RE`` / ``_CITATION_BRACKET_RE`` / ``_DATE_TOKEN_RE``
# / ``_NUMBER_TOKEN_RE``) — kept local so the two modules can drift
# apart deliberately, and lint never imports compile's privates.
_ID8_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{8}")
_CITATION_BRACKET_RE: Final[re.Pattern[str]] = re.compile(r"\[([^\[\]]*)\]")
_NUMBER_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\d{2,}")
_DATE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\d{4}-\d{2}-\d{2}")
_MD_LINK_RE: Final[re.Pattern[str]] = re.compile(r"\[[^\[\]]*\]\(([^()\s]+)\)")
_EXTERNAL_SCHEME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


# ---------------------------------------------------------------------------
# Errors and report types
# ---------------------------------------------------------------------------


class WikiLintError(Exception):
    """Raised when the lint pass is asked for something impossible.

    The only current cause: ``embed_check=True`` with no ``embedder``
    injected.  Finding-producing conditions are never raised — a lint
    run always returns a report.
    """


@dataclass(frozen=True, slots=True)
class LintFinding:
    """One specific finding.  Never carries page body content.

    Attributes:
        check: The check id (one of the ``CHECK_*`` constants).
        severity: ``"ERROR"`` or ``"WARN"``.
        page_key: The page the finding is about (every W9 check is
            page-scoped; the unassigned-atom list lives on the report,
            not as findings).
        detail: The actionable line — a missing prefix, an atom id, a
            line number and the literal token, a link target, a cosine.
            The smallest unit needed to act on the finding.
    """

    check: str
    severity: str
    page_key: str
    detail: str


@dataclass(frozen=True, slots=True)
class LintReport:
    """The outcome of one :func:`lint_wiki` call.

    Attributes:
        pages_checked: Number of page rows read.
        findings: Deterministically ordered findings (check order,
            then page key, then detail).
        unassigned_atom_ids: Sorted stored atom ids routed to no page
            (from the union of ``routed_ids``), the index's Unassigned
            section.
    """

    pages_checked: int
    findings: tuple[LintFinding, ...]
    unassigned_atom_ids: tuple[str, ...]

    @property
    def errors(self) -> int:
        """Count of ERROR findings."""

        return sum(1 for f in self.findings if f.severity == SEVERITY_ERROR)

    @property
    def warnings(self) -> int:
        """Count of WARN findings."""

        return sum(1 for f in self.findings if f.severity == SEVERITY_WARN)

    def render(self) -> str:
        """The report as text: counts, page keys, specific findings.

        Never prints page content — findings carry only the smallest
        actionable units (prefixes, ids, line numbers, link targets,
        cosines).
        """

        lines = [
            f"wiki lint: {self.pages_checked} page(s) checked, "
            f"{self.errors} error(s), {self.warnings} warning(s), "
            f"{len(self.unassigned_atom_ids)} unassigned atom(s)"
        ]
        for finding in self.findings:
            lines.append(
                f"{finding.severity} {finding.check} "
                f"page={finding.page_key}: {finding.detail}"
            )
        if self.unassigned_atom_ids:
            ids = " ".join(atom_id[:8] for atom_id in self.unassigned_atom_ids)
            lines.append(f"unassigned atoms: {ids}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _atom_file_index(
    memories: Sequence[Memory],
    topics: Sequence[tuple[str, str, str, str | None, str | None]],
) -> dict[str, str]:
    """Map every stored atom to its topic-tree file path.

    The path comes from :func:`mem_core.sync.layout.memory_path` — the
    same rule the cluster write path uses — so check 1 knows exactly
    which atom files exist in the topic tree without touching the
    filesystem.  An atom whose id violates the 64-hex rule cannot live
    in the tree and is skipped; an unknown ``topic_id`` falls back to
    the id as the topic segment.

    Args:
        memories: Every stored atom.
        topics: ``(topic_id, name, project, category, subcategory)``
            tuples from :meth:`AtomStore.list_topics`.

    Returns:
        ``memory_id`` -> cluster-relative file path, insertion order.
    """

    topic_names = {topic_id: name for topic_id, name, *_ in topics}
    index: dict[str, str] = {}
    for memory in memories:
        topic = topic_names.get(memory.topic_id, memory.topic_id)
        try:
            index[memory.memory_id] = memory_path(
                topic=topic,
                category=memory.category,
                subcategory=memory.subcategory,
                memory_id=memory.memory_id,
            )
        except ValueError:
            # Id outside the 64-hex rule: no tree location, no grounding.
            continue
    return index


def _cited_tokens(body: str) -> list[str]:
    """Bracketed 8-hex citation tokens of a body, deduped, in order.

    Malformed bracket contents are ignored here — a malformed token is
    not a citation (the compile validator refuses the page at storage
    time; lint re-checks only well-formed prefixes).
    """

    seen: set[str] = set()
    tokens: list[str] = []
    for content in _CITATION_BRACKET_RE.findall(body):
        for token in content.split():
            if _ID8_RE.fullmatch(token) and token not in seen:
                seen.add(token)
                tokens.append(token)
    return tokens


def _resolve_bullet_citations(text: str, atom_map: dict[str, Memory]) -> list[str]:
    """Stored atom ids a bullet's bracket tokens resolve to.

    A token resolves to every stored atom id it prefixes (sorted, so
    the grounding text order is deterministic); a token matching no
    stored atom contributes nothing — the dangling citation is check 1's
    finding, and an unciteable literal is check 5's.
    """

    resolved: list[str] = []
    for content in _CITATION_BRACKET_RE.findall(text):
        for token in content.split():
            if not _ID8_RE.fullmatch(token):
                continue
            for atom_id in sorted(
                atom_id for atom_id in atom_map if atom_id.startswith(token)
            ):
                if atom_id not in resolved:
                    resolved.append(atom_id)
    return resolved


def _check_links(
    body: str, page_key: str, checkout_root: str | Path
) -> list[LintFinding]:
    """Check 4: relative body links must resolve in the checkout.

    Links resolve relative to the page file's directory in the
    checkout (``<checkout>/_wiki/``).  External schemes (``https:``,
    ``mailto:``, …), anchor-only targets and absolute paths are
    skipped — only checkout-relative targets are linted.
    """

    findings: list[LintFinding] = []
    wiki_dir = Path(checkout_root) / WIKI_ROOT
    for lineno, line in enumerate(body.split("\n"), start=1):
        for target in _MD_LINK_RE.findall(line):
            file_part = target.split("#", 1)[0]
            if not file_part or file_part.startswith("/"):
                continue
            if _EXTERNAL_SCHEME_RE.match(target):
                continue
            if not (wiki_dir / file_part).exists():
                findings.append(
                    LintFinding(
                        check=CHECK_BROKEN_LINK,
                        severity=SEVERITY_ERROR,
                        page_key=page_key,
                        detail=(
                            f"line {lineno}: link target {target!r} "
                            "does not resolve in the checkout"
                        ),
                    )
                )
    return findings


def _check_literals(
    body: str, page_key: str, atom_map: dict[str, Memory]
) -> list[LintFinding]:
    """Check 5: every number/date of a bullet must appear in a cited atom.

    Mirrors the compile validator's grounding subset: literals outside
    the citation brackets, checked DATES FIRST then numbers (an ISO
    date contains 2+ digit runs, so the number pass subsumes it — the
    date pass only names the violation more precisely).  A bullet
    citing atoms the store no longer knows grounds against the atoms
    that remain.
    """

    findings: list[LintFinding] = []
    for lineno, line in enumerate(body.split("\n"), start=1):
        if not line.startswith("- "):
            continue
        text = line[2:]
        text_without_citations = _CITATION_BRACKET_RE.sub(" ", text)
        cited_text = "\n".join(
            atom_map[atom_id].content
            for atom_id in _resolve_bullet_citations(text, atom_map)
        )
        for literal in _DATE_TOKEN_RE.findall(text_without_citations):
            if literal not in cited_text:
                findings.append(
                    LintFinding(
                        check=CHECK_UNSUPPORTED_LITERAL,
                        severity=SEVERITY_ERROR,
                        page_key=page_key,
                        detail=(
                            f"line {lineno}: date {literal!r} "
                            "absent from the cited atoms"
                        ),
                    )
                )
        for literal in _NUMBER_TOKEN_RE.findall(text_without_citations):
            if literal not in cited_text:
                findings.append(
                    LintFinding(
                        check=CHECK_UNSUPPORTED_LITERAL,
                        severity=SEVERITY_ERROR,
                        page_key=page_key,
                        detail=(
                            f"line {lineno}: number {literal!r} "
                            "absent from the cited atoms"
                        ),
                    )
                )
    return findings


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of two vectors; ``0.0`` when either is a zero vector."""

    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


async def _embed_findings(
    pages: Sequence[PageRecord],
    atom_map: dict[str, Memory],
    embedder: QueryEmbedder,
) -> list[LintFinding]:
    """Check 6 (opt-in): summary-vs-cited-atoms cosine floor.

    Two embedding calls per run — one for all page summaries, one for
    all distinct cited atom texts — never one per page.  A page with no
    body or no resolvable cited atom is skipped (there is nothing to
    compare).
    """

    embeddable = [
        page
        for page in pages
        if page.body is not None and any(aid in atom_map for aid in page.atom_ids)
    ]
    if not embeddable:
        return []
    summaries = await embedder.embed_query([page.summary for page in embeddable])
    atom_ids = sorted(
        {aid for page in embeddable for aid in page.atom_ids if aid in atom_map}
    )
    vectors = await embedder.embed_query(
        [atom_map[atom_id].content for atom_id in atom_ids]
    )
    vector_of = dict(zip(atom_ids, vectors, strict=True))
    findings: list[LintFinding] = []
    for page, summary_vector in zip(embeddable, summaries, strict=True):
        # Every embeddable page has ≥1 cited atom in atom_map, hence a
        # vector: cited is never empty here.
        cited = [vector_of[aid] for aid in page.atom_ids if aid in vector_of]
        best = max(_cosine(summary_vector, vector) for vector in cited)
        if best < EMBED_CHECK_COSINE:
            findings.append(
                LintFinding(
                    check=CHECK_EMBED_SUMMARY,
                    severity=SEVERITY_WARN,
                    page_key=page.page_key,
                    detail=(
                        f"best summary cosine {best:.2f} is under {EMBED_CHECK_COSINE}"
                    ),
                )
            )
    return findings


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------


async def lint_wiki(
    page_store: PageStore,
    atom_store: AtomStore,
    *,
    checkout_root: str | Path | None = None,
    embed_check: bool = False,
    embedder: QueryEmbedder | None = None,
) -> LintReport:
    """One deterministic lint run over the stored pages.

    Read-only: no page row, outbox row or file is written, and no model
    call is made unless ``embed_check=True`` (then exactly two
    embedding calls per run, :func:`_embed_findings`).

    Args:
        page_store: The ``pages`` store (read: ``list_pages``,
            ``page_status``).
        atom_store: The narrow atom-side surface (read:
            ``list_memories``, ``list_topics``).
        checkout_root: Cluster checkout root for check 4 (link
            resolution).  ``None`` skips the link check — checks 1-3,
            5-7 are store-only.
        embed_check: Opt-in check 6 (design §5.3 optional).  Default
            ``False``: the flag-off path makes zero embedding calls.
        embedder: The embedding port check 6 needs; required exactly
            when ``embed_check`` is true.

    Returns:
        A :class:`LintReport` — counts, page keys, specific findings,
        never page content.

    Raises:
        WikiLintError: When ``embed_check`` is true and no ``embedder``
            was injected.
    """

    if embed_check and embedder is None:
        raise WikiLintError("embed_check=True needs an embedder")

    memories = await atom_store.list_memories()
    pages = await page_store.list_pages()
    atom_map: dict[str, Memory] = {memory.memory_id: memory for memory in memories}
    atom_files = _atom_file_index(memories, await atom_store.list_topics())
    known_prefixes = {memory_id[:8] for memory_id in atom_files}
    statuses = {
        status.page_key: status
        for status in await page_store.page_status([page.page_key for page in pages])
    }

    findings: list[LintFinding] = []
    routed_union: set[str] = set()
    for page in pages:
        routed_union.update(page.routed_ids)

        # Check 2 — a cited atom the store no longer knows.  Reported
        # even for a body-less (proposed) row: the citation exists in
        # atom_ids either way.
        for atom_id in page.atom_ids:
            if atom_id not in atom_map:
                findings.append(
                    LintFinding(
                        check=CHECK_MISSING_ATOM,
                        severity=SEVERITY_ERROR,
                        page_key=page.page_key,
                        detail=f"cited atom {atom_id} is no longer stored",
                    )
                )

        # Check 3 — §12.3 staleness via page_status, with the new-atom
        # count.  A page stale only through missing citations is also
        # ERROR-reported by check 2; the WARN still surfaces the status
        # the loci layer shows.
        status = statuses.get(page.page_key)
        if status is not None and status.stale:
            findings.append(
                LintFinding(
                    check=CHECK_STALE_PAGE,
                    severity=SEVERITY_WARN,
                    page_key=page.page_key,
                    detail=(
                        f"page stale: {status.new_since_routing} atom(s) "
                        f"created since routing, "
                        f"{status.missing_citations} missing citation(s)"
                    ),
                )
            )

        if page.body is None:
            # Proposed, never compiled: nothing to cite, link or ground.
            continue

        # Check 1 — dangling citations: a bracketed 8-hex prefix that
        # matches no atom file in the topic tree (the index built above
        # via layout.memory_path from the store's atoms).
        for token in _cited_tokens(page.body):
            if token not in known_prefixes:
                findings.append(
                    LintFinding(
                        check=CHECK_DANGLING_CITATION,
                        severity=SEVERITY_ERROR,
                        page_key=page.page_key,
                        detail=f"citation [{token}] matches no atom file",
                    )
                )

        # Check 4 — relative links resolve in the checkout (skipped
        # without one).
        if checkout_root is not None:
            findings.extend(_check_links(page.body, page.page_key, checkout_root))

        # Check 5 — unsupported literals (dates before numbers).
        findings.extend(_check_literals(page.body, page.page_key, atom_map))

    # Check 6 — opt-in summary cosine floor (zero calls when off).
    if embed_check and embedder is not None:
        findings.extend(await _embed_findings(pages, atom_map, embedder))

    # Check 7 — atoms routed to no page, from the routed_ids union.
    unassigned = sorted(set(atom_map) - routed_union)

    findings.sort(key=lambda f: (_CHECK_ORDER.get(f.check, 99), f.page_key, f.detail))
    report = LintReport(
        pages_checked=len(pages),
        findings=tuple(findings),
        unassigned_atom_ids=tuple(unassigned),
    )
    # Run summary: counts only — never page content (report discipline).
    _LOG.info(
        "wiki lint run: pages=%d errors=%d warnings=%d unassigned=%d",
        report.pages_checked,
        report.errors,
        report.warnings,
        len(report.unassigned_atom_ids),
    )
    return report
