"""Tests for :mod:`eval.usefulness.write_phase` — segment W1.

Gate of segment W1 (plan §5.8, §6 seam S5): the launcher's write cell pins the
extractor, declares ``loci_save`` and is the only cell with a writable store;
the capture scorer counts a missing gold fact as a capture failure; the frozen
store carries the fingerprint of what was written; and the reader cells run
against a ``0444`` copy.

No test starts a container, calls a model or touches the network: the store
fixtures are throwaway SQLite files seeded through ``mem_core`` itself, the
launcher's agent command is never executed (``prepare`` stages only), and the
grader, the judge and the runner are fakes.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from eval.usefulness import files_arm as files_arm_module
from eval.usefulness import store_sandbox
from eval.usefulness import write_phase as wp
from eval.usefulness.launchers import pi as launcher
from eval.usefulness.run import CellOutcome, Task, TasksFile

from mem_core.storage.relational_store import RelationalStore
from mem_core.types import Memory

Extension = "/opt/src/loci/extensions/orca-loci-memory"
SECRET = "sk-" + "A1b2C3d4" * 5


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def agent_dir(tmp_path: Path) -> Path:
    """Return an agent home with the credential files and the provider package."""
    home = tmp_path / "owner-agent"
    package = home / launcher.PROVIDER_PACKAGE
    if package.is_dir():
        return home
    package.mkdir(parents=True)
    (package / "package.json").write_text('{"name": "pi-ollama-cloud"}')
    (home / "auth.json").write_text(
        json.dumps({"ollama-cloud": {"type": "api_key", "key": SECRET}})
    )
    (home / "auth.json").chmod(0o600)
    (home / "models.json").write_text(
        json.dumps({"providers": {"Lemonade": {"apiKey": "local", "models": []}}})
    )
    (home / "models-store.json").write_text(
        json.dumps({"ollama-cloud": {"models": [{"id": "glm-5.4"}], "checkedAt": 1}})
    )
    return home


def seed_store(path: Path, contents: Sequence[str] = ("[decision] fact one",)) -> Path:
    """Seed a throwaway store with one topic and one row per content string."""
    path.parent.mkdir(parents=True, exist_ok=True)
    store = RelationalStore(path)
    try:
        import asyncio

        asyncio.run(store.upsert_topic("topic-1", "mem-core", "fixture topic"))
        for index, content in enumerate(contents):
            asyncio.run(
                store.append(
                    Memory(
                        memory_id=f"mem-{index}",
                        project="mem-core",
                        topic_id="topic-1",
                        content=content,
                        embedding=None,
                        idempotency_key=f"idem-{index}",
                        embedding_model_id="fake-0",
                        created_at=f"2026-12-31T00:00:0{index}+00:00",
                    )
                )
            )
    finally:
        store.close()
    return path


def source_store(tmp_path: Path) -> Path:
    """Return the seed store a source cell copies (one row, emptied later)."""
    return seed_store(tmp_path / "source" / "mem-core.db")


def pilot_task(task_id: str = "m-01") -> Task:
    """Return one pilot M task with a checkable gold answer."""
    return Task(
        task_id=task_id,
        subset="m",
        question="Which embedder does the loci machine build use?",
        gold_answer="The loci machine build uses the Qwen3-Embedding-0.6B embedder.",
        id_token="Qwen3-Embedding-0.6B",
        source_memory_id=None,
        recall_rank=1,
        generator_model="ollama-cloud/glm-5.4",
        provenance={"project": "loci"},
        audit={},
    )


PROMPT_TEMPLATE = (
    "Answer the question from what you know about this project. "
    "End with a line `Answer: <answer>`.\n\nQuestion: {question}"
)


def pilot_case() -> wp.WriteCase:
    """Return a one-task write case built through the module's builder."""
    return wp.pilot_case(pilot_task(), PROMPT_TEMPLATE)


def beam_question(
    question_id: str = "beam:01:temporal_reasoning:00",
    chat: int = 1,
    question: str = "When does sprint two end?",
    ideal: str = "Sprint two ends on April 19, 2024.",
    rubric: Sequence[str] = ("Sprint two ends on April 19, 2024",),
    gold_ids: Sequence[int] = (2,),
) -> Any:
    """Return a stand-in for :class:`eval.bridge.corpus.BridgeQuestion`."""
    from eval.bridge.corpus import BridgeQuestion

    return BridgeQuestion(
        question_id=question_id,
        chat=chat,
        ability="temporal_reasoning",
        ordinal=0,
        question=question,
        ideal=ideal,
        rubric=tuple(rubric),
        gold_ids=tuple(gold_ids),
    )


def beam_chat() -> dict[str, Any]:
    """Return a two-batch chat payload in BEAM's nesting."""
    return {
        "turns": [
            [
                {
                    "role": "user",
                    "content": (
                        "I am planning the sprint. Sprint two ends on April 19, 2024."
                    ),
                    "time_anchor": "March-15-2024",
                },
                {
                    "role": "assistant",
                    "content": "Noted: sprint two ends on April 19, 2024.",
                },
            ],
            [
                {
                    "role": "user",
                    "content": "We also discussed the landing page copy for a while.",
                }
            ],
        ]
    }


def written_rows(*contents: str) -> list[wp.StoreRow]:
    """Return rows as a source session would have written them."""
    return [
        wp.StoreRow(
            memory_id=f"w-{index}",
            project="eval-m-01",
            topic="session",
            content=content,
            created_at=f"2026-12-31T01:00:0{index}+00:00",
            category="decision",
        )
        for index, content in enumerate(contents)
    ]


def make_spec(tmp_path: Path, **overrides: Any) -> launcher.RunSpec:
    """Return a run spec outside every checkout."""
    base: dict[str, Any] = {
        "model": "ollama-cloud/deepseek-v4.1-flash",
        "task_id": "beam-01",
        "condition": "on",
        "prompt": "write the notes",
        "run_dir": tmp_path / "runs" / "cell",
        "arm": wp.SOURCE_ARM,
        "extractor": "ollama-cloud/deepseek-v4.1-flash",
        "write_store": True,
        "write_env": wp.SOURCE_GATE_ENV,
        "isolation": launcher.ISOLATION_UNENFORCED,
    }
    base.update(overrides)
    return launcher.RunSpec(**base)


def prepared(tmp_path: Path, spec: launcher.RunSpec, store: Path | None = None) -> Any:
    """Stage a run in the unenforced mode (no agent command is executed)."""
    return launcher.prepare(
        spec,
        agent_dir=agent_dir(tmp_path),
        store_source=store if store is not None else source_store(tmp_path),
        loci_command="/usr/local/bin/loci",
        extension_dir=Extension,
    )


def fake_outcome(run_dir: Path, **metrics: Any) -> CellOutcome:
    """Return a launcher outcome whose record carries ``metrics``."""
    record = {
        "turns": 3,
        "tool_calls": 2,
        "usage": {
            "in_uncached": 1000,
            "cached_in": 500,
            "cache_write": 0,
            "in_billed": 1500,
            "out": 200,
            "final_text": "Answer: April 19, 2024",
        },
        "final_text": "Answer: April 19, 2024",
        "wall_clock_s": 1.0,
    }
    record.update(metrics)
    payload = {
        "post_run": {"record": record},
        "launch": {"launch_wall_clock_s": 1.0},
        "isolation": {"label": "container"},
    }
    return CellOutcome(
        run_dir=run_dir,
        run_json_path=run_dir / "out" / "run.json",
        run_json=payload,
        valid=True,
        violations=(),
        marks=(),
    )


# ---------------------------------------------------------------------------
# Source cell: env, tools, extension, store mode
# ---------------------------------------------------------------------------


def test_write_cell_pins_extractor_hooks_and_gate(tmp_path: Path) -> None:
    """The source cell runs hooks ``all`` with the pinned model-backed extractor."""
    prepared_cell = prepared(tmp_path, make_spec(tmp_path))
    env = prepared_cell.env_delta
    assert env["LOCI_MEMORY_HOOKS"] == "all"
    assert env["LOCI_MEMORY_EXTRACTOR"] == "ollama-cloud/deepseek-v4.1-flash"
    assert env["LOCI_MEMORY_CLOUD_BRIEF"] == "1"
    assert env["LOCI_MEMORY_DB"] == launcher.STORE_DB_NAME
    # the gate the source prompt has to exceed, pinned rather than inherited
    assert env["LOCI_MEMORY_EXTRACT_MIN_MSGS"] == str(wp.EXTRACT_MIN_MSGS)
    assert env["LOCI_MEMORY_EXTRACT_INTERVAL_S"] == "0"
    assert env["LOCI_MEMORY_EXTRACT_INPUT_CHARS"] == "24000"
    assert env["LOCI_MEMORY_MCP_JSON"].endswith("mcp.json")


def test_write_cell_declares_loci_save_and_readers_do_not(tmp_path: Path) -> None:
    """Only the source cell's tool allowlist carries the save tool."""
    write_cmd = launcher.pi_command(prepared(tmp_path, make_spec(tmp_path)))
    tools = write_cmd[write_cmd.index("--tools") + 1].split(",")
    assert "mcp__loci__loci_save" in tools
    assert tools[:2] == ["read", "bash"]

    brief = make_spec(
        tmp_path,
        arm="on-brief",
        write_store=False,
        write_env=(),
        extractor="none",
        run_dir=tmp_path / "runs" / "brief",
    )
    brief_cmd = launcher.pi_command(prepared(tmp_path, brief))
    brief_tools = brief_cmd[brief_cmd.index("--tools") + 1].split(",")
    assert "mcp__loci__loci_save" not in brief_tools
    assert "mcp__loci__loci_recall" in brief_tools


def test_only_the_source_cell_gets_a_writable_store(tmp_path: Path) -> None:
    """The write arm's store copy is 0644; every reader copy is frozen at 0444."""
    write_cell = prepared(tmp_path, make_spec(tmp_path))
    assert write_cell.store_db is not None
    assert wp.store_mode(write_cell.store_db) == 0o644

    brief = make_spec(
        tmp_path,
        arm="on-brief",
        write_store=False,
        write_env=(),
        extractor="none",
        run_dir=tmp_path / "runs" / "brief",
    )
    brief_cell = prepared(tmp_path, brief)
    assert brief_cell.store_db is not None
    assert wp.store_mode(brief_cell.store_db) == store_sandbox.READ_ONLY_MODE


def test_write_cell_loads_the_extension(tmp_path: Path) -> None:
    """A write cell loads the loci extension exactly as an ON brief cell does."""
    assert prepared(tmp_path, make_spec(tmp_path)).extension_dir == Extension
    brief = make_spec(
        tmp_path,
        arm="on-brief",
        write_store=False,
        write_env=(),
        extractor="none",
        run_dir=tmp_path / "runs" / "brief",
    )
    assert prepared(tmp_path, brief).extension_dir == Extension


def test_write_spec_rejects_mixed_arms(tmp_path: Path) -> None:
    """A writable store belongs to the write arm and to an ON condition only."""
    with pytest.raises(ValueError, match="writable store belongs to the on-write"):
        make_spec(tmp_path, arm="on-brief")
    with pytest.raises(ValueError, match="must pass write_store=True"):
        make_spec(tmp_path, write_store=False, write_env=())
    with pytest.raises(ValueError, match="write arm is an on cell"):
        make_spec(tmp_path, condition="off")
    with pytest.raises(ValueError, match="write_env belongs to a write cell"):
        make_spec(tmp_path, write_store=False, arm="on-brief")


def test_source_spec_pins_the_extractor_to_the_agent_model(tmp_path: Path) -> None:
    """The default extractor is the agent's own model; a pin and ``none`` win."""
    case = pilot_case()
    spec = wp.source_spec(case, model="ollama-cloud/glm-5.4", run_dir=tmp_path / "r")
    assert spec.arm == wp.SOURCE_ARM
    assert spec.condition == "on"
    assert spec.write_store is True
    assert spec.extractor == "ollama-cloud/glm-5.4"
    assert dict(spec.write_env)["LOCI_MEMORY_EXTRACT_MIN_MSGS"] == "12"

    pinned = wp.source_spec(
        case,
        model="ollama-cloud/glm-5.4",
        run_dir=tmp_path / "r2",
        extractor="Lemonade/Qwen4-35B-A3B-UD-Q6_K_XL-Loom",
    )
    assert pinned.extractor == "Lemonade/Qwen4-35B-A3B-UD-Q6_K_XL-Loom"
    none = wp.source_spec(
        case, model="ollama-cloud/glm-5.4", run_dir=tmp_path / "r3", extractor="none"
    )
    assert none.extractor == "none"
    assert wp.extractor_for("glm-5.4") == "ollama-cloud/glm-5.4"


# ---------------------------------------------------------------------------
# The extraction gate and the source prompt
# ---------------------------------------------------------------------------


def test_source_prompts_exceed_the_extraction_gate() -> None:
    """The scripted session holds more text messages than the gate needs."""
    prompts = wp.source_prompts("eval-beam-01", "one\ntwo\nthree")
    assert len(prompts) == wp.SOURCE_PROMPTS
    assert "Step 1 of" in prompts[0]
    assert f"Step {wp.SOURCE_PROMPTS} of" in prompts[-1]
    # each prompt is a user message plus an assistant message in one session
    assert wp.SOURCE_MESSAGE_TARGET == 2 * wp.SOURCE_PROMPTS
    assert wp.SOURCE_MESSAGE_TARGET > wp.EXTRACT_MIN_MSGS
    with pytest.raises(wp.WritePhaseError, match="cannot"):
        wp.source_prompts("eval-x", "material", prompts=wp.EXTRACT_MIN_MSGS // 2)


def test_split_material_covers_every_line_within_the_step_count() -> None:
    """The splitter keeps every line, in order, in at most ``steps`` blocks."""
    material = "\n".join(f"line {index}" for index in range(40))
    blocks = wp._split_material(material, 6)
    assert 0 < len(blocks) <= 6
    assert "\n".join(blocks).splitlines() == material.splitlines()
    assert wp._split_material("", 6) == ()
    assert wp._split_material(material, 1) == (material,)


# ---------------------------------------------------------------------------
# Session probes: the gate count, the extraction entries, the extractor spend
# ---------------------------------------------------------------------------


def session_file(tmp_path: Path, messages: int, *, extract: bool = True) -> Path:
    """Write a synthetic session JSONL with ``messages`` text messages."""
    path = tmp_path / "sessions" / "s.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[dict[str, Any]] = []
    for index in range(messages):
        role = "user" if index % 2 == 0 else "assistant"
        lines.append(
            {
                "type": "message",
                "message": {
                    "role": role,
                    "content": [{"type": "text", "text": f"text {index}"}],
                },
            }
        )
    # a tool-only assistant message holds no text and never counts
    lines.append(
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "content": [{"type": "toolCall", "name": "bash"}],
            },
        }
    )
    if extract:
        lines.append(
            {
                "type": "custom_message",
                "customType": "loci-memory-extract",
                "data": {"saved": ["abc12345"], "queued": 1, "dropped": 2},
            }
        )
    lines.append(
        {"type": "usage", "usage": {"input": 900, "cacheRead": 100, "output": 40}}
    )
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    return path


def test_session_text_messages_matches_the_gate(tmp_path: Path) -> None:
    """The probe counts user+assistant text messages the way the gate does."""
    short = session_file(tmp_path / "a", wp.EXTRACT_MIN_MSGS - 1)
    long = session_file(tmp_path / "b", wp.SOURCE_MESSAGE_TARGET)
    assert wp.session_text_messages(short) == wp.EXTRACT_MIN_MSGS - 1
    assert wp.session_text_messages(long) == wp.SOURCE_MESSAGE_TARGET
    assert wp.session_text_messages(short) < wp.EXTRACT_MIN_MSGS
    assert wp.session_text_messages(long) >= wp.EXTRACT_MIN_MSGS


def test_session_probes_read_extractions_and_usage(tmp_path: Path) -> None:
    """The extraction entry and the nested call's usage are both readable."""
    path = session_file(tmp_path, 14)
    entries = wp.extraction_entries(path)
    assert entries == ({"saved": ["abc12345"], "queued": 1, "dropped": 2},)
    usage = wp.usage_entries(path)
    assert usage == {
        "calls": 1,
        "input": 900,
        "cache_read": 100,
        "cache_write": 0,
        "output": 40,
    }
    assert wp.session_messages(path)
    assert wp.session_file(tmp_path) == path
    assert wp.session_file(tmp_path / "nothing") is None


def test_extraction_windows_measure_what_the_extractor_read(tmp_path: Path) -> None:
    """The extractor's spend is reconstructed from the window it was sent."""
    path = session_file(tmp_path, 14)
    windows = wp.extraction_windows(path)
    assert len(windows) == 1
    assert windows[0] > 0
    usage = wp.extractor_usage(path)
    assert usage["calls"] == 1
    assert usage["in_tokens_est"] == windows[0] // wp.CHARS_PER_TOKEN
    assert usage["out_tokens_bound"] == wp.EXTRACT_MAX_OUTPUT_TOKENS
    assert wp.extraction_windows(tmp_path / "nothing.jsonl") == ()


def test_usage_usd_prices_the_extractor_separately() -> None:
    """The extractor's nested call is costed from its own counters."""
    usage = {"calls": 1, "input": 1_000_000, "cache_read": 0, "output": 0}
    assert wp.usage_usd("ollama-cloud/deepseek-v4.1-flash", usage) == pytest.approx(
        0.15
    )
    assert wp.usage_usd("ollama-cloud/unknown-model", usage) is None


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


def test_topup_prompt_keeps_the_session_working() -> None:
    """A top-up prompt is one more step over the same material."""
    prompt = wp.topup_prompt(8, "block text")
    assert "step 8" in prompt
    assert "notes/08.md" in prompt
    assert "block text" in prompt


def test_capture_counts_present_and_missing_facts() -> None:
    """A fact in one row is captured; a fact split across rows is not."""
    case = pilot_case()
    fact = case.gold_facts[0]
    hit = wp.score_capture(case, written_rows(f"[decision] {fact.statement}"))
    assert hit.facts_total == 1
    assert hit.present == ((fact.fact_id, "w-0"),)
    assert hit.missing == ()
    assert hit.capture_rate == 1.0
    assert hit.passed is True

    split = wp.score_capture(case, written_rows("[decision] uses the", "0.6B embedder"))
    assert split.present == ()
    assert split.missing == (fact.fact_id,)
    assert split.capture_rate == 0.0
    assert split.passed is False
    assert split.to_dict()["missing"] == [fact.fact_id]


def test_capture_is_case_insensitive_and_token_exact() -> None:
    """Capture matches tokens, case-insensitively, never substrings."""
    case = pilot_case()
    tokens = case.gold_facts[0].tokens
    upper = " ".join(token.upper() for token in tokens)
    assert wp.score_capture(case, written_rows(upper)).passed is True
    # a token glued onto another word is not the token
    glued = " ".join(f"x{token}" for token in tokens)
    assert wp.score_capture(case, written_rows(glued)).passed is False


def test_capture_rate_is_reported_per_case() -> None:
    """The batch summary reports each case's rate and names the failures."""
    good = source_result(pilot_case(), written=pilot_case().gold_facts[0].statement)
    bad = source_result(pilot_case(), written="nothing relevant here", case_id="m-02")
    summary = wp.summarize_sources([good, bad])
    assert summary["cases"] == 2
    assert summary["facts_total"] == 2
    assert summary["facts_present"] == 1
    assert summary["capture_rate"] == 0.5
    assert summary["capture_failures"] == [bad.case.case_id]
    assert summary["gate_passed"] == [good.case.case_id, "m-02"]
    assert summary["rows_written"] == 2
    assert summary["extractor_calls"] == 2
    assert summary["extractor_usd"] is not None


def test_diff_store_reports_added_changed_and_removed() -> None:
    """The diff is the capture's input: ids, topics and counts."""
    before = {
        "a": wp.StoreRow("a", "p", "t", "old", "2026-12-30"),
        "b": wp.StoreRow("b", "p", "t", "gone", "2026-12-30"),
    }
    after = {
        "a": wp.StoreRow("a", "p", "t", "new", "2026-12-30"),
        "c": wp.StoreRow("c", "p", "session", "fresh", "2026-12-31"),
        "d": wp.StoreRow("d", "p", "decisions", "more", "2026-12-31"),
    }
    diff = wp.diff_store(before, after)
    assert diff.started_rows == 2
    assert diff.added_ids == ("c", "d")
    assert diff.changed == ("a",)
    assert diff.removed == ("b",)
    assert diff.topics == ("decisions", "session")
    payload = diff.to_dict()
    assert payload["added_count"] == 2
    assert payload["started_rows"] == 2


def test_empty_seed_store_keeps_the_schema_and_drops_every_row(
    tmp_path: Path,
) -> None:
    """The source store starts empty: schema copied, rows deleted, 0644."""
    seed = seed_store(tmp_path / "seed" / "mem-core.db", ("one", "two", "three"))
    empty = wp.empty_seed_store(seed, tmp_path / "empty")
    assert empty.name == "mem-core.db"
    assert wp.read_store(empty) == {}
    assert wp.store_mode(empty) == 0o644
    with sqlite3.connect(str(empty)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    assert {"memories", "topics"} <= tables


def test_read_store_resolves_the_topic_name(tmp_path: Path) -> None:
    """A row's topic comes from ``topics.name``, its created_at from the row."""
    db = seed_store(tmp_path / "store" / "mem-core.db", ("[decision] keep this",))
    rows = wp.read_store(db)
    assert len(rows) == 1
    row = next(iter(rows.values()))
    assert row.topic == "fixture topic"
    assert row.memory_id == "mem-0"
    assert row.created_at.startswith("2026-12-31")


# ---------------------------------------------------------------------------
# Freeze and fingerprint
# ---------------------------------------------------------------------------


def test_freeze_checkpoints_the_wal_and_sets_0444(tmp_path: Path) -> None:
    """Freezing checkpoints the sidecar, fingerprints the rows and freezes."""
    db = seed_store(tmp_path / "written" / "mem-core.db", ("[decision] one",))
    frozen = wp.freeze_store(db)
    assert frozen.path == db
    assert frozen.mode == store_sandbox.READ_ONLY_MODE
    assert wp.store_mode(db) == store_sandbox.READ_ONLY_MODE
    assert frozen.fingerprint.row_count == 1
    assert frozen.fingerprint == store_sandbox.fingerprint(db)
    payload = frozen.to_dict()
    assert payload["read_only"] is True
    assert payload["mode"] == "0o444"
    assert payload["fingerprint"]["row_count"] == 1


def test_freeze_copies_to_the_written_directory(tmp_path: Path) -> None:
    """A frozen copy keeps the source store writable and the copy read-only."""
    db = seed_store(tmp_path / "run-store" / "mem-core.db", ("[decision] one",))
    dest = tmp_path / "written" / "case" / "mem-core.db"
    frozen = wp.freeze_store(db, dest)
    assert frozen.path == dest
    assert wp.store_mode(db) == 0o644
    assert wp.store_mode(dest) == store_sandbox.READ_ONLY_MODE
    assert wp.read_store(dest)


# ---------------------------------------------------------------------------
# Reader cells
# ---------------------------------------------------------------------------


def test_reader_specs_cover_the_three_arms(tmp_path: Path) -> None:
    """OFF has no memory, FILES stages history, ON briefs over a frozen store."""
    case = pilot_case()
    question = case.questions[0]
    off = wp.reader_spec(
        model="m", condition="off", question=question, case=case, run_dir=tmp_path / "o"
    )
    assert off.memory_off is True
    assert off.workspace == "empty"

    with pytest.raises(wp.WritePhaseError, match="needs its staged history"):
        wp.reader_spec(
            model="m",
            condition="files",
            question=question,
            case=case,
            run_dir=tmp_path / "f",
        )
    files = wp.reader_spec(
        model="m",
        condition="files",
        question=question,
        case=case,
        run_dir=tmp_path / "f",
        history_source=tmp_path / "history",
    )
    assert files.workspace == launcher.HISTORY_NAME
    assert files.history_source == str(tmp_path / "history")

    on = wp.reader_spec(
        model="m", condition="on", question=question, case=case, run_dir=tmp_path / "n"
    )
    assert on.memory_off is False
    assert on.arm == "on-brief"
    assert on.write_store is False
    assert on.extractor == "none"
    assert on.prompt == question.prompt
    with pytest.raises(wp.WritePhaseError, match="unknown reader condition"):
        wp.reader_spec(
            model="m",
            condition="nope",
            question=question,
            case=case,
            run_dir=tmp_path / "x",
        )


def test_reader_cells_run_against_a_read_only_store(tmp_path: Path) -> None:
    """The ON reader stages the frozen written store, so its copy is 0444."""
    db = seed_store(tmp_path / "written" / "case" / "mem-core.db", ("[decision] x",))
    wp.freeze_store(db)
    case = pilot_case()
    spec = wp.reader_spec(
        model="m",
        condition="on",
        question=case.questions[0],
        case=case,
        run_dir=tmp_path / "runs" / "reader",
    )
    cell = prepared(tmp_path, spec, store=db)
    assert cell.store_db is not None
    assert wp.store_mode(cell.store_db) == store_sandbox.READ_ONLY_MODE


def test_run_reader_reports_the_store_mode_it_ran_with(tmp_path: Path) -> None:
    """The cell record carries the mode of the copy the run actually used."""
    db = seed_store(tmp_path / "written" / "case" / "mem-core.db", ("[decision] x",))
    wp.freeze_store(db)
    case = pilot_case()
    batch = wp.Batch(root=tmp_path / "batch", model="m", workers=1)

    def runner(spec: launcher.RunSpec, store: Path | None) -> CellOutcome:
        """Stage nothing: report the store the caller passed."""
        assert store is not None
        run_store = wp.store_path_for_run(spec.run_dir)
        run_store.parent.mkdir(parents=True, exist_ok=True)
        run_store.write_bytes(b"x")
        run_store.chmod(store_sandbox.READ_ONLY_MODE)
        return fake_outcome(spec.run_dir)

    cell = wp.run_reader(
        case,
        case.questions[0],
        "on",
        batch=batch,
        runner=runner,
        isolation="unenforced",
    )
    assert cell.store_mode == store_sandbox.READ_ONLY_MODE
    assert wp.readers_read_only(cell) is True
    assert cell.answer.startswith("Answer:")
    assert cell.metrics["turns"] == 3

    off = wp.run_reader(
        case,
        case.questions[0],
        "off",
        batch=batch,
        runner=lambda spec, store: fake_outcome(spec.run_dir),
        isolation="unenforced",
    )
    assert off.store_mode is None
    assert wp.readers_read_only(off) is True


def test_reader_retries_an_invalid_cell_once(tmp_path: Path) -> None:
    """An invalid reader cell is run again; the valid attempt is recorded."""
    db = seed_store(tmp_path / "written" / "case" / "mem-core.db", ("[decision] x",))
    wp.freeze_store(db)
    case = pilot_case()
    batch = wp.Batch(root=tmp_path / "batch", model="m", workers=1)
    seen: list[Path] = []

    def runner(spec: launcher.RunSpec, store: Path | None) -> CellOutcome:
        """Fail the first attempt, pass the second."""
        seen.append(spec.run_dir)
        if len(seen) == 1:
            return CellOutcome(
                run_dir=spec.run_dir,
                run_json_path=spec.run_dir / "out" / "run.json",
                run_json={},
                valid=False,
                violations=({"code": "credential_in_output"},),
                marks=(),
            )
        return fake_outcome(spec.run_dir)

    cell = wp.run_reader(
        case,
        case.questions[0],
        "off",
        batch=batch,
        runner=runner,
        isolation="unenforced",
    )
    assert len(seen) == 2
    assert cell.valid is True
    assert cell.attempts == 2
    assert cell.to_dict()["attempts"] == 2


def test_reader_resumes_a_finished_attempt_and_skips_a_staged_one(
    tmp_path: Path,
) -> None:
    """A finished attempt is read back; a staging that never ran is skipped."""
    db = seed_store(tmp_path / "written" / "case" / "mem-core.db", ("[decision] x",))
    wp.freeze_store(db)
    case = pilot_case()
    batch = wp.Batch(root=tmp_path / "batch", model="m", workers=1)
    staged_dir = batch.reader_dir(case, case.questions[0], "off", 1)
    (staged_dir / "home").mkdir(parents=True)
    launched: list[Path] = []

    def runner(spec: launcher.RunSpec, store: Path | None) -> CellOutcome:
        """Record the directory the launch used."""
        launched.append(spec.run_dir)
        return fake_outcome(spec.run_dir)

    cell = wp.run_reader(
        case,
        case.questions[0],
        "off",
        batch=batch,
        runner=runner,
        isolation="unenforced",
    )
    assert [path.name for path in launched] == ["2"]
    assert cell.attempts == 2
    assert cell.valid is True

    # now a finished run.json in attempt 2 is read back rather than relaunched
    payload = {
        "valid": True,
        "violations": [],
        "post_run": {"record": {"turns": 7, "usage": {"in_billed": 9}}},
        "launch": {},
        "isolation": {},
    }
    cell.run_dir.joinpath("out").mkdir(parents=True, exist_ok=True)
    cell.run_dir.joinpath("out", "run.json").write_text(json.dumps(payload))
    again = wp.run_reader(
        case,
        case.questions[0],
        "off",
        batch=batch,
        runner=runner,
        isolation="unenforced",
    )
    assert again.run_dir == cell.run_dir
    assert again.metrics["turns"] == 7
    assert len(launched) == 1


def test_run_source_diffs_scores_and_freezes(tmp_path: Path) -> None:
    """A source run ends with a diff, a capture report and a frozen store."""
    case = pilot_case()
    batch = wp.Batch(root=tmp_path / "batch", model="ollama-cloud/glm-5.4", workers=1)
    seed = wp.empty_seed_store(source_store(tmp_path), batch.root / "seed")

    def runner(spec: launcher.RunSpec, store: Path | None) -> CellOutcome:
        """Write one memory into the run's own store copy, as loci would."""
        assert store is not None
        run_store = wp.store_path_for_run(spec.run_dir)
        run_store.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(store, run_store)
        inserted = RelationalStore(run_store)
        try:
            import asyncio

            asyncio.run(inserted.upsert_topic("t", case.slug, "session"))
            asyncio.run(
                inserted.append(
                    Memory(
                        memory_id="m-1",
                        project=case.slug,
                        topic_id="t",
                        content=f"[decision] {case.gold_facts[0].statement}",
                        embedding=None,
                        idempotency_key="idem-1",
                        embedding_model_id="fake-0",
                        created_at="2026-12-31T02:00:00+00:00",
                    )
                )
            )
        finally:
            inserted.close()
        transcript = spec.run_dir / launcher.SESSIONS_NAME / "s.jsonl"
        transcript.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "user" if index % 2 == 0 else "assistant",
                        "content": [{"type": "text", "text": f"line {index}"}],
                    },
                }
            )
            for index in range(wp.SOURCE_MESSAGE_TARGET)
        ]
        transcript.write_text("\n".join(lines) + "\n")
        return fake_outcome(spec.run_dir)

    result = wp.run_source(
        case, batch=batch, seed_store=seed, runner=runner, isolation="unenforced"
    )
    assert result.gate_passed is True
    assert result.text_messages == wp.SOURCE_MESSAGE_TARGET
    assert len(result.diff.added) == 1
    assert result.capture.passed is True
    assert result.diff.topics == ("session",)
    assert wp.store_mode(result.frozen.path) == store_sandbox.READ_ONLY_MODE
    assert result.frozen.fingerprint.row_count == 1
    payload = result.to_dict()
    assert payload["case"] == case.case_id
    assert payload["capture"]["capture_rate"] == 1.0
    assert payload["frozen"]["read_only"] is True
    assert payload["gate_passed"] is True


# ---------------------------------------------------------------------------
# Cases: pilot and BEAM
# ---------------------------------------------------------------------------


def test_pilot_case_states_the_gold_facts() -> None:
    """A pilot case states the gold answer and pins the id token as a fact."""
    case = pilot_case()
    assert case.kind == "pilot"
    assert case.gold_facts[0].statement == pilot_task().gold_answer
    assert "qwen3-embedding-0.6b" in case.gold_facts[0].tokens
    assert "embedder" in case.gold_facts[0].tokens
    script = "\n".join(case.source_prompts)
    for line in case.material.splitlines():
        assert line in script
    assert len(case.source_prompts) == wp.SOURCE_PROMPTS
    assert case.questions[0].prompt == PROMPT_TEMPLATE.replace(
        "{question}", pilot_task().question
    )
    assert case.questions[0].text == pilot_task().question
    assert case.slug == "eval-m-01"
    payload = case.to_dict()
    assert payload["kind"] == "pilot"
    assert payload["questions"][0]["text"]


def test_pilot_cases_read_the_m_subset_only() -> None:
    """The pilot builder takes the M subset in file order and refuses an empty one."""
    tasks = TasksFile(
        path=Path("tasks.json"),
        sha256="0" * 64,
        prompt_template=PROMPT_TEMPLATE,
        tasks=(pilot_task("m-01"), pilot_task("m-02"), pilot_task("c-01")),
    )
    cases = wp.pilot_cases(tasks, limit=2)
    assert [case.case_id for case in cases] == ["m-01", "m-02"]
    with pytest.raises(wp.WritePhaseError, match="no m tasks"):
        wp.pilot_cases(tasks, limit=0)


def test_beam_turns_flatten_the_batches() -> None:
    """BEAM's nested batches flatten in file order, empty text dropped."""
    turns = wp.beam_turns(beam_chat())
    assert [turn.role for turn in turns] == ["user", "assistant", "user"]
    assert turns[0].anchor == "March-15-2024"
    assert turns[0].line().startswith("user (March-15-2024): ")
    assert wp.beam_turns({"turns": "not a list"}) == ()
    # the file itself is a list of batch objects, not a mapping
    nested = [{"batch_number": 1, "turns": beam_chat()["turns"]}]
    assert len(wp.beam_turns(nested)) == 3
    assert len(wp.beam_turns(list(beam_chat()["turns"]))) == 3


def test_select_material_prefers_the_messages_with_the_gold_tokens() -> None:
    """The material slice is chosen by token overlap and kept in file order."""
    turns = wp.beam_turns(beam_chat())
    material, indices = wp.select_material(turns, ["april", "19", "sprint"])
    assert "April 19, 2024" in material
    assert indices == (0, 1)
    everything, indices = wp.select_material(turns, [], limit=10_000)
    assert len(indices) == 3
    assert everything.count("\n") == 2


def test_beam_case_builds_facts_from_the_panel_and_bounds_the_material() -> None:
    """Gold facts are the rubric parts whose tokens survive the material slice."""
    case = wp.beam_case(
        1,
        beam_chat(),
        [beam_question()],
        lambda question: PROMPT_TEMPLATE.replace("{question}", question),
    )
    assert case.kind == "beam"
    assert case.case_id == "beam-01"
    assert case.slug == "eval-beam-01"
    assert case.gold_facts
    for fact in case.gold_facts:
        for token in fact.tokens:
            assert token in case.material.lower()
    assert case.questions[0].gold_ids == ("2",)
    assert len(case.material) <= wp.MATERIAL_CHARS
    with pytest.raises(wp.WritePhaseError, match="no gold fact"):
        wp.beam_case(
            1,
            beam_chat(),
            [beam_question(ideal="Zzyzx quuxplinth frobnicate.", rubric=())],
            lambda question: question,
        )


# ---------------------------------------------------------------------------
# Grading, tables and report
# ---------------------------------------------------------------------------


def reader_cell(
    case_id: str = "m-01",
    question_id: str = "m-01",
    condition: str = "on",
    score: float | None = None,
    answer: str = "Answer: Qwen3-Embedding-0.6B",
    turns: int = 2,
    billed: int = 1200,
) -> wp.ReaderCell:
    """Return one reader cell as the driver records it."""
    return wp.ReaderCell(
        case_id=case_id,
        question_id=question_id,
        condition=condition,
        run_dir=Path("/tmp/run"),
        valid=True,
        violations=(),
        metrics={"turns": turns, "in_billed": billed, "out": 100},
        answer=answer,
        store_mode=store_sandbox.READ_ONLY_MODE,
        score=score,
    )


class FakeJudge:
    """A blind judge that scores every answer 1.0."""

    def __init__(self) -> None:
        self.calls: list[Mapping[str, Any]] = []

    def judge(
        self,
        *,
        question: str,
        ideal: str,
        rubric: Sequence[str],
        candidate: str,
    ) -> Any:
        """Return a fixed verdict and record the call."""
        from eval.bridge.judge import Verdict

        self.calls.append({"question": question, "candidate": candidate})
        return Verdict(
            score=1.0,
            abstained=False,
            hallucinated=False,
            rubric_hit=len(rubric),
            rubric_total=len(rubric),
            model="fake",
        )


class FakeGrader:
    """An async grader that scores every answer 0.5."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    async def grade(self, question: str, gold: str, candidate: str) -> Any:
        """Return a fixed verdict and record the call."""
        from eval.usefulness.grader import GradeVerdict

        self.calls.append((question, gold, candidate))
        return GradeVerdict(score=0.5, abstained=False, hallucinated=False)


def test_scorable_excludes_only_hard_violations() -> None:
    """A soft scan hit says nothing about the arm; a hard one excludes the cell."""
    soft = reader_cell()
    soft.violations = ({"code": "path_outside_sandbox", "class": "soft"},)
    assert wp.scorable(soft) is True
    hard = reader_cell()
    hard.violations = ({"code": "store_written"},)
    assert wp.scorable(hard) is False
    assert wp.scorable(reader_cell()) is True


def test_grade_beam_scores_answers_and_stars_empty_ones() -> None:
    """The BEAM grader asks with the bare question and zeroes a silent cell."""
    case = wp.beam_case(
        1,
        beam_chat(),
        [beam_question()],
        lambda question: PROMPT_TEMPLATE.replace("{question}", question),
    )
    wp.register_cases([case])
    cell = reader_cell(case_id=case.case_id, question_id=case.questions[0].question_id)
    empty = reader_cell(
        case_id=case.case_id,
        question_id=case.questions[0].question_id,
        condition="off",
        answer="",
    )
    hard = reader_cell(
        case_id=case.case_id,
        question_id=case.questions[0].question_id,
        condition="files",
    )
    hard.violations = ({"code": "credential_in_output"},)
    judge = FakeJudge()
    wp.grade_beam([cell, empty, hard], judge=judge, workers=2)
    assert cell.score == 1.0
    assert cell.rubric_hit == 1
    assert empty.score == 0.0
    assert hard.score is None
    assert judge.calls[0]["question"] == case.questions[0].text
    assert len(judge.calls) == 1


def test_grade_pilot_uses_the_rubric_grader() -> None:
    """The pilot grader sees the bare question and keeps a 0.5 partial."""
    case = pilot_case()
    wp.register_cases([case])
    cell = reader_cell(case_id=case.case_id, question_id=case.questions[0].question_id)
    grader = FakeGrader()
    wp.grade_pilot([cell], grader=grader, workers=2)
    assert cell.score == 0.5
    assert grader.calls[0][0] == case.questions[0].text


def test_arm_and_reader_tables_report_the_three_arms() -> None:
    """The tables carry each arm's accuracy, turns and billed input."""
    case = pilot_case()
    rows = [
        reader_cell(condition="off", score=0.0, turns=4, billed=900),
        reader_cell(condition="files", score=0.5, turns=3, billed=1000),
        reader_cell(condition="on", score=1.0, turns=2, billed=800),
    ]
    totals = wp.arm_totals(rows)
    assert totals["on"]["accuracy"] == 1.0
    assert totals["on"]["turns"] == 2.0
    assert totals["off"]["in_billed"] == 900.0
    arm_table = wp.render_arm_table(rows)
    assert "| on | 1 | 1 | 1.00 | 2.00 | 800 |" in arm_table
    assert totals["on"]["cost_usd"] is not None
    reader_table = wp.render_reader_table(rows, [case])
    assert f"| {case.case_id} | 0.00 | 0.50 | 1.00 | 1.00 |" in reader_table
    assert wp.read_readers(rows)["m-01"]["files"] == 0.5


def test_mined_comparison_joins_the_bridge_grades(tmp_path: Path) -> None:
    """The written arms are joined with the bridge's mined verdicts per question."""
    grades = tmp_path / "grades.json"
    grades.write_text(
        json.dumps(
            {
                "rows": [
                    {"task_id": "m-01", "condition": "on", "score": 1.0},
                    {"task_id": "m-01", "condition": "off", "score": 0.0},
                ]
            }
        )
    )
    rows = [
        reader_cell(condition="on", score=1.0),
        reader_cell(condition="off", score=0.5),
    ]
    joined = wp.mined_comparison(rows, grades)
    assert joined["available"] is True
    assert joined["questions"] == 1
    assert joined["written_mean"] == pytest.approx(0.75)
    assert joined["mined_mean"] == pytest.approx(0.5)

    missing = wp.mined_comparison(rows, tmp_path / "nope.json")
    assert missing["available"] is False


def test_report_renders_the_capture_and_arm_rows() -> None:
    """The ≤40-line report carries capture, both tables and the deviations."""
    source = source_result(pilot_case(), written=pilot_case().gold_facts[0].statement)
    rows = [
        reader_cell(condition=condition, score=1.0)
        for condition in wp.READER_CONDITIONS
    ]
    payload = {
        "model": "ollama-cloud/glm-5.4",
        "extractor": "ollama-cloud/glm-5.4",
        "workers": 4,
        "gate": wp.SOURCE_MESSAGE_TARGET,
        "capture_summary": wp.summarize_sources([source]),
        "capture_table": wp.render_capture_table([source]),
        "arm_table": wp.render_arm_table(rows),
        "reader_table": wp.render_reader_table(rows, [pilot_case()]),
        "mined": {"available": False},
        "deviations": wp.deviations_payload(),
    }
    report = wp.render_report(payload)
    assert "capture: 1/1" in report
    assert "| arm | cells | scored | accuracy |" in report
    assert "deviations:" in report
    assert len(report.splitlines()) <= 40


# ---------------------------------------------------------------------------
# Batch, pool and CLI
# ---------------------------------------------------------------------------


def source_result(
    case: wp.WriteCase, *, written: str, case_id: str | None = None
) -> wp.SourceResult:
    """Return a source result as the driver records it (no launcher involved)."""
    rows = written_rows(written)
    if case_id is not None:
        rows = [
            wp.StoreRow(
                memory_id=row.memory_id,
                project=row.project,
                topic=row.topic,
                content=row.content,
                created_at=row.created_at,
                category=row.category,
            )
            for row in rows
        ]
        case = wp.WriteCase(
            case_id=case_id,
            kind=case.kind,
            task_id=case.task_id,
            material=case.material,
            source_prompts=case.source_prompts,
            gold_facts=case.gold_facts,
            questions=case.questions,
        )
    fingerprint = store_sandbox.Fingerprint(
        sha256="0" * 64,
        row_count=len(rows),
        max_created_at=rows[0].created_at,
        wal_bytes=0,
    )
    return wp.SourceResult(
        case=case,
        model="ollama-cloud/glm-5.4",
        run_dir=Path("/tmp/source"),
        valid=True,
        violations=(),
        text_messages=wp.SOURCE_MESSAGE_TARGET,
        gate_passed=True,
        extractions=({"saved": ["w-0"]},),
        extractor_usage={
            "calls": 1,
            "window_chars": 4000,
            "in_tokens_est": 1000,
            "out_tokens_bound": 1500,
        },
        diff=wp.StoreDiff(started_rows=0, added=tuple(rows), changed=(), removed=()),
        capture=wp.score_capture(case, rows),
        frozen=wp.FrozenStore(
            path=Path("/tmp/written/mem-core.db"),
            fingerprint=fingerprint,
            mode=store_sandbox.READ_ONLY_MODE,
        ),
        metrics={"turns": 13, "in_uncached": 1000, "cached_in": 0, "out": 100},
    )


def test_parallel_map_bounds_concurrency_and_keeps_order() -> None:
    """At most ``workers`` cells run at once and results keep the input order."""
    live = 0
    peak = 0
    lock = threading.Lock()

    def work(item: int) -> int:
        """Record how many items are in flight."""
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.02)
        with lock:
            live -= 1
        return item * 2

    results = wp.parallel_map(3, list(range(9)), work)
    assert results == [item * 2 for item in range(9)]
    assert 1 < peak <= 3
    assert wp.parallel_map(2, [], work) == []
    with pytest.raises(wp.WritePhaseError, match="at least 1"):
        wp.parallel_map(0, [1], work)


def test_budget_guard_stops_the_phase_that_would_cross_the_cap() -> None:
    """The cap is checked before a phase, never inside one."""
    assert wp._budget_guard(None, 25.0) is True
    assert wp._budget_guard(24.9, 25.0) is True
    assert wp._budget_guard(25.0, 25.0) is False
    assert wp._budget_guard(30.0, 25.0) is False


def test_second_generation_adds_one_fact_to_the_same_project() -> None:
    """A compounding pair keeps the slug, splits the case and adds the fact."""
    first = pilot_case()
    second = wp.second_generation(first, extra_fact="The API budget is 800 a day.")
    assert second.case_id == f"{first.case_id}-g2"
    assert second.slug == first.slug
    assert second.task_id == first.task_id
    assert len(second.gold_facts) == len(first.gold_facts) + 1
    assert second.gold_facts[-1].fact_id == f"{first.case_id}:new"
    assert {"budget", "800"} <= set(second.gold_facts[-1].tokens)
    assert "The API budget is 800 a day." in second.material
    assert second.questions == first.questions
    with pytest.raises(wp.WritePhaseError, match="no first-generation store"):
        wp.run_compound(
            first,
            batch=wp.Batch(root=Path("/tmp/nowhere"), model="m"),
            runner=lambda spec, store: (_ for _ in ()).throw(AssertionError("run")),
            extra_fact="x",
            isolation="unenforced",
        )


def test_batch_directories_and_store_path() -> None:
    """The batch lays sources, written stores and readers out predictably."""
    batch = wp.Batch(root=Path("/tmp/b"), model="ollama-cloud/glm-5.4", workers=4)
    case = pilot_case()
    question = case.questions[0]
    assert batch.manifest_path == Path("/tmp/b/write-phase.json")
    assert (
        batch.source_run_dir(case)
        .as_posix()
        .endswith("/sources/ollama-cloud_glm-5.4/m-01/1")
    )
    assert batch.written_dir(case) == Path("/tmp/b/written/m-01")
    assert (
        batch.reader_dir(case, question, "on")
        .as_posix()
        .endswith("/readers/ollama-cloud_glm-5.4/m-01/m-01/on/1")
    )
    assert (
        wp.store_path_for_run(Path("/tmp/b/runs/x/on/1"))
        .as_posix()
        .endswith("/runs/x/on/1-store/mem-core.db")
    )


def test_cli_plan_prints_the_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan command lists each case with its facts and questions."""
    tasks = tmp_path / "tasks.json"
    tasks.write_text(
        json.dumps(
            {
                "schema": "usefulness-tasks-v1",
                "counts": {"m": 1},
                "prompt_template": PROMPT_TEMPLATE,
                "tasks": [
                    {
                        "task_id": "m-01",
                        "subset": "m",
                        "question": pilot_task().question,
                        "gold_answer": pilot_task().gold_answer,
                        "id_token": pilot_task().id_token,
                        "provenance": {"project": "loci"},
                    }
                ],
            }
        )
    )
    assert (
        wp.main(
            [
                "plan",
                "--tasks-file",
                str(tasks),
                "--tasks-sha256",
                "none",
                "--pilot-limit",
                "1",
            ]
        )
        == 0
    )
    printed = json.loads(capsys.readouterr().out)
    assert printed[0]["case_id"] == "m-01"
    assert printed[0]["gold_facts"]


def test_cli_reports_a_write_phase_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing case source is an error, not a silent empty batch."""
    assert wp.main(["plan", "--pilot-limit", "1"]) == 2
    assert "no cases" in capsys.readouterr().err
    assert wp.main(["plan", "--beam-dir", str(tmp_path), "--beam-chats", "x"]) == 2


# ---------------------------------------------------------------------------
# Resume, the staged FILES arm and the batch guard
# ---------------------------------------------------------------------------


def test_read_source_rebuilds_the_record_from_the_batch(tmp_path: Path) -> None:
    """A finished source is rebuilt from its frozen store, session and run.json."""
    case = pilot_case()
    batch = wp.Batch(root=tmp_path / "batch", model="ollama-cloud/glm-5.4", workers=1)
    assert wp.read_source(batch, case) is None

    frozen_dir = batch.written_dir(case)
    db = seed_store(
        frozen_dir / "mem-core.db", (f"[decision] {case.gold_facts[0].statement}",)
    )
    wp.freeze_store(db)

    run_dir = batch.source_run_dir(case, 1)
    session = run_dir / launcher.SESSIONS_NAME / "s.jsonl"
    session.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "user" if index % 2 == 0 else "assistant",
                    "content": [{"type": "text", "text": f"line {index}"}],
                },
            }
        )
        for index in range(wp.SOURCE_MESSAGE_TARGET)
    ]
    lines.append(json.dumps({"type": "usage", "usage": {"input": 400, "output": 40}}))
    session.write_text("\n".join(lines) + "\n")
    (run_dir / "out").mkdir(parents=True, exist_ok=True)
    (run_dir / "out" / "run.json").write_text(
        json.dumps(
            {
                "valid": True,
                "violations": [],
                "post_run": {"record": {"turns": 12, "usage": {"in_billed": 500}}},
                "launch": {"launch_wall_clock_s": 1.0},
                "isolation": {"label": "container"},
            }
        )
    )

    rebuilt = wp.read_source(batch, case)
    assert rebuilt is not None
    assert rebuilt.gate_passed is True
    assert rebuilt.text_messages == wp.SOURCE_MESSAGE_TARGET
    assert len(rebuilt.diff.added) == 1
    assert rebuilt.capture.passed is True
    assert rebuilt.frozen.mode == store_sandbox.READ_ONLY_MODE
    assert rebuilt.metrics["turns"] == 12


def test_stage_files_arm_renders_the_written_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FILES arm reads a writable copy of the frozen store, not the frozen one."""
    case = pilot_case()
    batch = wp.Batch(root=tmp_path / "batch", model="m", workers=1)
    db = seed_store(batch.written_dir(case) / wp.STORE_DB_NAME, ("[decision] x",))
    wp.freeze_store(db)
    seen: dict[str, Any] = {}

    async def fake_generate(**kwargs: Any) -> Mapping[str, Any]:
        """Record the store the arm was given and write a history file."""
        seen.update(kwargs)
        history = Path(kwargs["cwd"]) / launcher.HISTORY_NAME
        history.mkdir(parents=True, exist_ok=True)
        (history / "2026-12-31-x.md").write_text("x")
        return {"parity": {"ok": True}}

    monkeypatch.setattr(files_arm_module, "generate", fake_generate)
    history, record = wp.stage_files_arm(case, case.questions[0], batch=batch)
    assert history.is_dir()
    assert record["parity"]["ok"] is True
    assert wp.store_mode(seen["store_db"]) == 0o644
    assert wp.store_mode(db) == store_sandbox.READ_ONLY_MODE


def test_beam_cases_narrow_the_reader_cells_by_chat(tmp_path: Path) -> None:
    """A source chat whose questions are not read keeps its capture facts."""
    from eval.bridge import corpus as bridge_corpus

    calls: dict[str, Any] = {}

    def fake_load_panel(path: Path) -> Any:
        """Return a one-question panel without touching the slice."""
        calls["path"] = path
        return type(
            "Panel",
            (),
            {
                "questions": (
                    beam_question(question_id="beam:01:temporal_reasoning:00"),
                )
            },
        )()

    beam_dir = tmp_path / "beam"
    chat_path = beam_dir / "chats" / "100K" / "1" / "chat.json"
    chat_path.parent.mkdir(parents=True)
    chat_path.write_text(json.dumps(list(beam_chat()["turns"])))
    import eval.bridge.corpus as corpus_module

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(corpus_module, "load_panel", fake_load_panel)
        cases = wp.beam_cases(beam_dir, chats=(1,), reader_chats=())
    assert calls["path"] == bridge_corpus.DEFAULT_PANEL_PATH
    assert len(cases) == 1
    assert cases[0].gold_facts
    assert cases[0].questions == ()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(corpus_module, "load_panel", fake_load_panel)
        with pytest.raises(wp.WritePhaseError, match="missing BEAM chat file"):
            wp.beam_cases(beam_dir, chats=(9,))
