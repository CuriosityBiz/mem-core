"""Tests for eval.judge_dedup — the segment 3.20 stage gate J runner.

Zero network by construction: the runner's judge is wired to an
``httpx.MockTransport`` fake server (the house precedent in
``tests/mem_core/sync/test_openai_judge.py`` — the lazily-built client
is replaced with one carrying the mock transport), and every other
unit under test (fixture loading, metrics, cost, rendering, append)
is pure.  **No test in this file touches the network.**

Covers:

1. Fixture integrity — the tracked fixture loads, has 48 pairs with
   12 per category, and every gold label matches its category mapping.
2. ``load_pairs`` validation — bad categories, gold mismatches and
   duplicate ids are rejected.
3. ``compute_metrics`` — precision/recall of ``same`` and the
   per-category interpretation (positive: recall of ``same``;
   negative: correct-non-``same`` rate), including the missing-verdict
   counting rule.
4. ``judge_pair`` retry semantics — one retry on a transient 5xx, no
   retry on a non-transient 4xx, parse failures recorded not raised.
5. ``run_pairs`` end-to-end over the real fixture with the fake
   server — one request per pair, verdict wiring through the prompt.
6. ``render_section`` / ``append_section`` — the RESULTS.md append is
   append-only: the segment header appears exactly once.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import httpx
import pytest
from eval.judge_dedup import (
    ALL_CATEGORIES,
    CATEGORY_FLOOR,
    DEFAULT_FIXTURE,
    PRECISION_FLOOR,
    SECTION_HEADER,
    Metrics,
    Pair,
    PairResult,
    append_section,
    compute_cost,
    compute_metrics,
    gate_meets_floor,
    judge_pair,
    load_pairs,
    render_section,
    run_pairs,
)

from mem_core.config import JudgePreset
from mem_core.sync.judge.openai_judge import JudgeCounts, OpenAIJudge

_CANDIDATE_ID_RE = re.compile(r"CANDIDATE id=(\S+) ")


def _make_judge(handler: Any) -> OpenAIJudge:
    """Build an OpenAIJudge wired to the mock server (house style).

    Mirrors ``test_openai_judge.py``: the lazily-built client is
    replaced with one carrying the ``MockTransport``.
    """
    preset = JudgePreset(
        model_id="calib-test",
        base_url="http://fake.test/v1",
        api_key_env="",
        timeout=5.0,
    )
    judge = OpenAIJudge(preset)
    judge._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return judge


def _verdict_line(candidate_id: str, label: str, confidence: float = 0.9) -> str:
    return json.dumps(
        {"candidate_id": candidate_id, "label": label, "confidence": confidence}
    )


def _chat_body(content: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


# ---------------------------------------------------------------------------
# 1. Fixture integrity
# ---------------------------------------------------------------------------


def test_fixture_loads_with_expected_shape() -> None:
    """The tracked fixture: 48 pairs, 12 per category, valid golds."""
    pairs = load_pairs(DEFAULT_FIXTURE)

    assert len(pairs) == 48
    for category in ALL_CATEGORIES:
        assert sum(1 for p in pairs if p.category == category) == 12
    assert len({p.id for p in pairs}) == 48
    for pair in pairs:
        assert pair.memory.strip() and pair.candidate.strip()
        assert len(pair.memory) < 500 and len(pair.candidate) < 500


def test_fixture_golds_match_category_mapping() -> None:
    """Positive categories are gold ``same``; negatives are not."""
    from eval.judge_dedup import GOLD_BY_CATEGORY

    pairs = load_pairs(DEFAULT_FIXTURE)
    for pair in pairs:
        assert pair.gold == GOLD_BY_CATEGORY[pair.category]
    same_pairs = [p for p in pairs if p.gold == "same"]
    assert len(same_pairs) == 24  # the two positive categories
    positives = ("same-meaning-different-words", "same-fact-different-detail")
    assert all(p.category in positives for p in same_pairs)


# ---------------------------------------------------------------------------
# 2. load_pairs validation
# ---------------------------------------------------------------------------


def _write_jsonl(tmp_path: Any, lines: list[dict[str, Any]]) -> Any:
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return path


def test_load_pairs_rejects_unknown_category(tmp_path: Any) -> None:
    path = _write_jsonl(
        tmp_path,
        [
            {
                "id": "x1",
                "category": "nonsense",
                "memory": "a",
                "candidate": "b",
                "gold": "same",
            }
        ],
    )
    with pytest.raises(ValueError, match="unknown category"):
        load_pairs(path)


def test_load_pairs_rejects_gold_mismatch(tmp_path: Any) -> None:
    path = _write_jsonl(
        tmp_path,
        [
            {
                "id": "x2",
                "category": "contradictory",
                "memory": "a",
                "candidate": "b",
                "gold": "same",
            }
        ],
    )
    with pytest.raises(ValueError, match="disagrees"):
        load_pairs(path)


def test_load_pairs_rejects_duplicate_ids(tmp_path: Any) -> None:
    line = {
        "id": "dup",
        "category": "related-but-distinct",
        "memory": "a",
        "candidate": "b",
        "gold": "related",
    }
    path = _write_jsonl(tmp_path, [line, dict(line)])
    with pytest.raises(ValueError, match="duplicate"):
        load_pairs(path)


# ---------------------------------------------------------------------------
# 3. compute_metrics
# ---------------------------------------------------------------------------


def _result(
    category: str, gold: str, predicted: str | None, parse_failed: bool = False
) -> PairResult:
    return PairResult(
        pair_id="x",
        category=category,
        gold=gold,
        predicted=predicted,
        parse_failed=parse_failed,
    )


def test_metrics_perfect_model() -> None:
    """A model that always matches gold scores 1.0 everywhere."""
    results = [
        _result("same-meaning-different-words", "same", "same"),
        _result("same-fact-different-detail", "same", "same"),
        _result("related-but-distinct", "related", "related"),
        _result("contradictory", "distinct", "distinct"),
    ]
    metrics = compute_metrics(results)
    assert metrics.precision_same == 1.0
    assert metrics.recall_same == 1.0
    assert all(score == 1.0 for score in metrics.category_scores.values())
    assert gate_meets_floor(metrics)


def test_metrics_counts_missing_verdict_as_nonsame() -> None:
    """A missing verdict is a recall miss and a non-link — not a crash."""
    results = [
        _result("same-meaning-different-words", "same", None, parse_failed=True),
        _result("same-fact-different-detail", "same", "same"),
        _result("related-but-distinct", "related", "same"),  # false link
        _result("contradictory", "distinct", None, parse_failed=True),
    ]
    metrics = compute_metrics(results)
    assert metrics.true_positives == 1
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.precision_same == pytest.approx(0.5)
    assert metrics.recall_same == pytest.approx(0.5)
    # Positive category 1: 0/1 same; category 2: 1/1 same.
    assert metrics.category_scores["same-meaning-different-words"] == 0.0
    assert metrics.category_scores["same-fact-different-detail"] == 1.0
    # Negative category 1: the false link scores 0; category 2: 1/1.
    assert metrics.category_scores["related-but-distinct"] == 0.0
    assert metrics.category_scores["contradictory"] == 1.0
    assert metrics.parse_failures == 2
    assert not gate_meets_floor(metrics)


def test_metrics_zero_when_model_never_says_same() -> None:
    """No ``same`` predictions → precision 0.0, recall 0.0, floor fails."""
    results = [
        _result("same-meaning-different-words", "same", "distinct"),
        _result("same-fact-different-detail", "same", "related"),
        _result("related-but-distinct", "related", "related"),
        _result("contradictory", "distinct", "distinct"),
    ]
    metrics = compute_metrics(results)
    assert metrics.precision_same == 0.0
    assert metrics.recall_same == 0.0
    assert not gate_meets_floor(metrics)


def test_gate_floor_boundaries() -> None:
    """The floor is precision >= 0.90 AND every category >= 0.80."""
    scores = {category: 1.0 for category in ALL_CATEGORIES}
    metrics = Metrics(
        pairs=4,
        true_positives=9,
        false_positives=1,
        false_negatives=0,
        precision_same=0.90,
        recall_same=1.0,
        category_scores=scores,
        predicted_same=10,
        parse_failures=0,
        retries=0,
    )
    assert gate_meets_floor(metrics)  # precision exactly at the floor
    assert metrics.precision_same >= PRECISION_FLOOR
    scores["contradictory"] = CATEGORY_FLOOR - 0.01
    assert not gate_meets_floor(metrics)  # one category just below the floor
    scores["contradictory"] = CATEGORY_FLOOR
    metrics.precision_same = PRECISION_FLOOR - 0.01
    assert not gate_meets_floor(metrics)  # precision just below the floor


# ---------------------------------------------------------------------------
# 4. judge_pair — retry semantics against the fake server
# ---------------------------------------------------------------------------


def test_judge_pair_retries_transient_5xx_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """One 503 followed by a valid answer → success after one retry."""
    monkeypatch.setattr("eval.judge_dedup._RETRY_DELAY_SECONDS", 0.0)
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] == 1:
            return httpx.Response(503, json={"error": "busy"})
        body = json.loads(request.content)
        pair_id = _CANDIDATE_ID_RE.search(body["messages"][0]["content"]).group(1)
        return httpx.Response(200, json=_chat_body(_verdict_line(pair_id, "same")))

    judge = _make_judge(handler)
    pair = Pair(
        id="p1",
        category="same-meaning-different-words",
        memory="the cat sits",
        candidate="the cat is seated",
        gold="same",
    )
    result = asyncio.run(judge_pair(judge, pair))

    assert state["calls"] == 2
    assert result.predicted == "same"
    assert result.retries == 1
    assert not result.parse_failed
    asyncio.run(judge.close())


def test_judge_pair_no_retry_on_non_transient_4xx() -> None:
    """A 401 is recorded as a failed prediction — never retried."""
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        return httpx.Response(401, json={"error": "bad key"})

    judge = _make_judge(handler)
    pair = Pair(
        id="p2",
        category="contradictory",
        memory="a",
        candidate="b",
        gold="distinct",
    )
    result = asyncio.run(judge_pair(judge, pair))

    assert state["calls"] == 1
    assert result.predicted is None
    assert result.parse_failed
    assert result.retries == 0
    asyncio.run(judge.close())


def test_judge_pair_records_parse_failure() -> None:
    """A wholly unparseable answer is recorded, not raised."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_body("I cannot help with that."))

    judge = _make_judge(handler)
    pair = Pair(
        id="p3",
        category="related-but-distinct",
        memory="a",
        candidate="b",
        gold="related",
    )
    result = asyncio.run(judge_pair(judge, pair))

    assert result.predicted is None
    assert result.parse_failed
    asyncio.run(judge.close())


# ---------------------------------------------------------------------------
# 5. run_pairs end-to-end over the real fixture (fake server)
# ---------------------------------------------------------------------------


def test_run_pairs_one_request_per_pair_and_gold_labels() -> None:
    """48 pairs → 48 requests; a gold-following model scores 1.0."""
    golds = {p.id: p.gold for p in load_pairs(DEFAULT_FIXTURE)}
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        body = json.loads(request.content)
        assert body["temperature"] == 0
        pair_id = _CANDIDATE_ID_RE.search(body["messages"][0]["content"]).group(1)
        return httpx.Response(
            200, json=_chat_body(_verdict_line(pair_id, golds[pair_id]))
        )

    judge = _make_judge(handler)
    pairs = load_pairs(DEFAULT_FIXTURE)
    results = asyncio.run(run_pairs(judge, pairs))

    assert state["calls"] == 48
    assert len(results) == 48
    metrics = compute_metrics(results)
    assert metrics.precision_same == 1.0
    assert metrics.recall_same == 1.0
    assert all(score == 1.0 for score in metrics.category_scores.values())
    assert gate_meets_floor(metrics)
    assert judge.counts == JudgeCounts(
        calls=48, prompt_tokens=480, completion_tokens=240, total_tokens=720
    )
    asyncio.run(judge.close())


def test_run_pairs_false_same_lowers_precision() -> None:
    """A model that calls everything ``same`` fails the precision floor."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        pair_id = _CANDIDATE_ID_RE.search(body["messages"][0]["content"]).group(1)
        return httpx.Response(200, json=_chat_body(_verdict_line(pair_id, "same")))

    judge = _make_judge(handler)
    results = asyncio.run(run_pairs(judge, load_pairs(DEFAULT_FIXTURE)))
    metrics = compute_metrics(results)

    assert metrics.precision_same == pytest.approx(0.5)  # 24 TP / 48 predicted
    assert metrics.recall_same == 1.0
    assert metrics.category_scores["related-but-distinct"] == 0.0
    assert metrics.category_scores["contradictory"] == 0.0
    assert not gate_meets_floor(metrics)
    asyncio.run(judge.close())


# ---------------------------------------------------------------------------
# 6. render / append — RESULTS.md stays append-only
# ---------------------------------------------------------------------------


def test_render_section_carries_key_facts() -> None:
    metrics = compute_metrics(
        [
            _result("same-meaning-different-words", "same", "same"),
            _result("same-fact-different-detail", "same", "same"),
            _result("related-but-distinct", "related", "related"),
            _result("contradictory", "distinct", "distinct"),
        ]
    )
    section = render_section(
        label="candidate 1: Lemonade local",
        model_id="test-model",
        host="http://127.0.0.1:13305/v1",
        timestamp="2026-12-19T00:00:00+00:00",
        metrics=metrics,
        counts=JudgeCounts(
            calls=4, prompt_tokens=40, completion_tokens=20, total_tokens=60
        ),
        plan_prices=(0.0, 0.0),
        gen_prices=(0.15, 0.5),
        cost_plan=0.0,
        cost_gen=0.007,
    )
    assert "candidate 1: Lemonade local" in section
    assert "test-model" in section
    assert "precision(same): 1.0000" in section
    assert "recall(same): 1.0000" in section
    for category in ALL_CATEGORIES:
        assert category in section
    assert "MEETS FLOOR" in section
    assert "$0.0070" in section


def test_append_section_writes_header_once(tmp_path: Any) -> None:
    results_path = tmp_path / "RESULTS.md"
    results_path.write_text(
        "# Existing content\n\nSome earlier segment.\n", encoding="utf-8"
    )

    append_section(results_path, "### first\n")
    append_section(results_path, "### second\n")

    text = results_path.read_text(encoding="utf-8")
    assert text.count(SECTION_HEADER) == 1
    assert "### first" in text and "### second" in text
    # Append-only: the pre-existing content is untouched and above.
    assert text.startswith("# Existing content")
    assert text.index("# Existing content") < text.index(SECTION_HEADER)


def test_compute_cost_arithmetic() -> None:
    assert compute_cost(1_000_000, 0, 0.074, 0.24) == pytest.approx(0.074)
    assert compute_cost(0, 1_000_000, 0.074, 0.24) == pytest.approx(0.24)
    assert compute_cost(500_000, 100_000, 1.40, 4.40) == pytest.approx(0.70 + 0.44)
    assert compute_cost(0, 0, 1.40, 4.40) == 0.0
