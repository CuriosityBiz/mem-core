"""Tests for the BEAM corpus fetch and its SHA-256 manifest (eval/scale/fetch.py).

No test opens a socket: :func:`eval.scale.fetch.fetch` is driven through an
``httpx.MockTransport`` that serves a fixture repository, and every digest and
size in the fixtures is computed from the bytes themselves.  What is checked:

- the acquisition list is the plan's slice: 20 chats x 2 files, pinned ref only
- a first fetch writes every file and a manifest whose totals match the bytes
- a second fetch on an intact tree makes zero requests and still verifies
- a corrupted file is fetched again and must hash-verify against the manifest
- bytes that disagree with the manifest (or a non-200 response) fail loudly
- :func:`verify` catches missing, resized, rewritten and unlisted files
- the manifest parser refuses foreign schemas, bad digests and bad totals
- ``python -m eval.scale.fetch`` prints the summary and exits 1 on a bad tree
"""

from __future__ import annotations

import json
import os
import runpy
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest
from eval.scale import fetch as beam

#: The real client class, kept because some tests monkeypatch ``httpx.Client``.
_REAL_CLIENT = httpx.Client


def fixture_files() -> dict[str, bytes]:
    """A small stand-in repository: the real path list, 40 distinct bodies."""
    return {
        path: f"fixture body for {path}\n".encode() * (index % 3 + 1)
        for index, path in enumerate(beam.expected_paths())
    }


class FakeRepo:
    """``httpx.MockTransport`` handler that counts requests and can misbehave."""

    def __init__(self, files: Mapping[str, bytes]) -> None:
        self.files = dict(files)
        self.requests: list[str] = []
        self.status: int = httpx.codes.OK
        self.drop: set[str] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        if self.status != httpx.codes.OK:
            return httpx.Response(self.status, text="nope")
        assert request.url.path.startswith("/mohammadtavakoli78/BEAM/")
        _, _, tail = request.url.path.partition("/BEAM/")
        _ref, _, path = tail.partition("/")
        assert _ref and path, request.url.path
        if path not in self.files or path in self.drop:
            return httpx.Response(httpx.codes.NOT_FOUND, text="missing")
        return httpx.Response(httpx.codes.OK, content=self.files[path])

    def client(self) -> httpx.Client:
        return _REAL_CLIENT(transport=httpx.MockTransport(self))


def test_expected_paths_are_the_pinned_slice() -> None:
    paths = beam.expected_paths()
    assert len(paths) == 40
    assert len(set(paths)) == 40
    assert paths[0] == "chats/100K/1/chat.json"
    assert paths[-1] == "chats/100K/20/probing_questions/probing_questions.json"
    assert {path.split("/")[2] for path in paths} == set(beam.BEAM_CHAT_IDS)
    assert all(path.endswith(beam.BEAM_CHAT_FILES) for path in paths)


def test_source_url_is_the_pinned_commit() -> None:
    path = "chats/100K/7/chat.json"
    assert beam.source_url(path) == (
        "https://raw.githubusercontent.com/mohammadtavakoli78/BEAM/"
        f"{beam.BEAM_REF}/{path}"
    )
    assert beam.BEAM_REF in beam.source_url(path, beam.BEAM_REF)


def test_default_data_dir_is_the_git_ignored_scale_root() -> None:
    relative = beam.DEFAULT_DATA_DIR.relative_to(beam._REPO_ROOT)
    assert relative.as_posix() == "eval/data/scale/beam"
    assert beam.manifest_path(beam.DEFAULT_DATA_DIR).name == beam.MANIFEST_NAME


def test_sha256_helpers_agree(tmp_path: Path) -> None:
    payload = b"beam slice\n"
    target = tmp_path / "chat.json"
    target.write_bytes(payload)
    assert beam.sha256_bytes(payload) == beam.sha256_file(target)
    assert len(beam.sha256_bytes(payload)) == 64


def test_manifest_roundtrip_carries_identity_and_totals() -> None:
    files = fixture_files()
    records = tuple(
        beam.FileRecord(path=path, bytes=len(body), sha256=beam.sha256_bytes(body))
        for path, body in files.items()
    )
    manifest = beam.Manifest(files=records, fetched_at="2026-12-31T00:00:00+00:00")
    document = json.loads(manifest.to_json())
    assert document["schema"] == beam.MANIFEST_SCHEMA
    assert document["dataset"] == "BEAM"
    assert "arXiv:2510.27246" in document["citation"]
    assert document["repo"] == "https://github.com/mohammadtavakoli78/BEAM"
    assert document["ref"] == beam.BEAM_REF
    assert document["tier"] == "100K"
    assert document["licenses"] == {"code": "MIT", "data": "CC BY-SA 4.0"}
    assert document["totals"] == {"files": 40, "bytes": manifest.total_bytes}
    assert set(document["files"][0]) == {"path", "bytes", "sha256"}
    parsed = beam.Manifest.from_json(manifest.to_json())
    assert parsed == manifest
    assert parsed.by_path()[beam.expected_paths()[0]] == records[0]


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda doc: doc.update(schema="other/1"), id="schema"),
        pytest.param(lambda doc: doc.pop("ref"), id="no-ref"),
        pytest.param(lambda doc: doc.pop("tier"), id="no-tier"),
        pytest.param(lambda doc: doc.update(fetched_at=7), id="fetched-at"),
        pytest.param(lambda doc: doc.update(files={}), id="files-not-list"),
        pytest.param(lambda doc: doc["files"].append("x"), id="entry-not-object"),
        pytest.param(
            lambda doc: doc["files"].append(
                {"path": "README.md", "bytes": 1, "sha256": "0" * 64}
            ),
            id="path-not-slice-file",
        ),
        pytest.param(lambda doc: doc["files"].append(doc["files"][0]), id="duplicate"),
        pytest.param(lambda doc: doc["files"][0].update(bytes="12"), id="bytes-str"),
        pytest.param(lambda doc: doc["files"][0].update(sha256="zz"), id="digest"),
        pytest.param(lambda doc: doc["totals"].update(files=39), id="totals"),
    ],
)
def test_manifest_parser_refuses_foreign_documents(
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    files = fixture_files()
    records = tuple(
        beam.FileRecord(path=path, bytes=len(body), sha256=beam.sha256_bytes(body))
        for path, body in files.items()
    )
    document = json.loads(beam.Manifest(files=records).to_json())
    mutate(document)
    with pytest.raises(beam.ManifestFormatError):
        beam.Manifest.from_json(json.dumps(document))


def test_manifest_parser_refuses_non_json() -> None:
    with pytest.raises(beam.ManifestFormatError):
        beam.Manifest.from_json("{not json")
    with pytest.raises(beam.ManifestFormatError):
        beam.Manifest.from_json("[]")


def test_fetch_writes_every_file_and_a_manifest(tmp_path: Path) -> None:
    files = fixture_files()
    repo = FakeRepo(files)
    manifest = beam.fetch(tmp_path, client=repo.client())
    assert len(repo.requests) == 40
    assert {record.path for record in manifest.files} == set(files)
    assert manifest.total_bytes == sum(len(body) for body in files.values())
    assert manifest.ref == beam.BEAM_REF
    assert manifest.tier == "100K"
    assert manifest.fetched_at.endswith("+00:00")
    for path, body in files.items():
        assert (tmp_path / path).read_bytes() == body
    written = beam.load_manifest(beam.manifest_path(tmp_path))
    assert written.files == manifest.files
    beam.verify(tmp_path, written)
    assert not list(tmp_path.rglob(".chat.json.*"))


def test_second_fetch_touches_no_network_and_verifies(tmp_path: Path) -> None:
    repo = FakeRepo(fixture_files())
    first = beam.fetch(tmp_path, client=repo.client())
    repo.requests.clear()
    again = beam.fetch(tmp_path, client=repo.client())
    assert repo.requests == []
    assert again.files == first.files


def test_corrupted_file_is_refetched_and_hash_verified(tmp_path: Path) -> None:
    files = fixture_files()
    repo = FakeRepo(files)
    manifest = beam.fetch(tmp_path, client=repo.client())
    victim = beam.expected_paths()[5]
    (tmp_path / victim).write_bytes(b"corrupted")
    repo.requests.clear()
    again = beam.fetch(tmp_path, client=repo.client())
    assert len(repo.requests) == 1
    assert repo.requests[0].endswith(victim)
    assert (tmp_path / victim).read_bytes() == files[victim]
    beam.verify(tmp_path, again)
    assert again.by_path()[victim] == manifest.by_path()[victim]


def test_downloaded_bytes_must_match_the_manifest(tmp_path: Path) -> None:
    repo = FakeRepo(fixture_files())
    beam.fetch(tmp_path, client=repo.client())
    victim = beam.expected_paths()[2]
    (tmp_path / victim).unlink()
    repo.files[victim] = b"upstream moved"
    with pytest.raises(beam.ManifestMismatchError, match="manifest has"):
        beam.fetch(tmp_path, client=repo.client())
    assert not (tmp_path / victim).exists()


def test_force_redownloads_everything(tmp_path: Path) -> None:
    repo = FakeRepo(fixture_files())
    beam.fetch(tmp_path, client=repo.client())
    repo.requests.clear()
    beam.fetch(tmp_path, client=repo.client(), force=True)
    assert len(repo.requests) == 40


def test_new_pin_ignores_the_old_manifest(tmp_path: Path) -> None:
    files = fixture_files()
    repo = FakeRepo(files)
    beam.fetch(tmp_path, client=repo.client())
    other = "0" * 40
    repo.files = {path: f"{other}:{path}".encode() for path in files}
    manifest = beam.fetch(tmp_path, ref=other, client=repo.client())
    assert manifest.ref == other
    assert manifest.by_path()[beam.expected_paths()[0]].sha256 == beam.sha256_bytes(
        repo.files[beam.expected_paths()[0]]
    )
    beam.verify(tmp_path, manifest)


@pytest.mark.parametrize(
    ("status", "match"),
    [
        (httpx.codes.NOT_FOUND, "404 from"),
        (httpx.codes.FORBIDDEN, "403 from"),
    ],
)
def test_non_200_response_fails_loudly(tmp_path: Path, status: int, match: str) -> None:
    repo = FakeRepo(fixture_files())
    repo.status = status
    with pytest.raises(beam.BeamFetchError, match=match):
        beam.fetch(tmp_path, client=repo.client())
    assert repo.requests[0].startswith("https://raw.githubusercontent.com/")


def test_missing_file_in_the_repository_fails_loudly(tmp_path: Path) -> None:
    repo = FakeRepo(fixture_files())
    repo.drop = {beam.expected_paths()[9]}
    with pytest.raises(beam.BeamFetchError, match="404"):
        beam.fetch(tmp_path, client=repo.client())


def test_fetch_owns_and_closes_its_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = FakeRepo(fixture_files())
    created: list[httpx.Client] = []

    def factory(**kwargs: object) -> httpx.Client:
        assert kwargs["timeout"] == beam.FETCH_TIMEOUT_S
        client = repo.client()
        created.append(client)
        return client

    monkeypatch.setattr(httpx, "Client", factory)
    manifest = beam.fetch(tmp_path)
    assert len(created) == 1
    assert created[0].is_closed
    assert len(manifest.files) == 40


def test_verify_reports_missing_resized_rewritten_and_unlisted(tmp_path: Path) -> None:
    repo = FakeRepo(fixture_files())
    manifest = beam.fetch(tmp_path, client=repo.client())
    good = beam.expected_paths()
    (tmp_path / good[0]).unlink()
    (tmp_path / good[1]).write_bytes(b"short")
    rewritten = tmp_path / good[2]
    body = rewritten.read_bytes()
    rewritten.write_bytes(bytes([body[0] ^ 0xFF]) + body[1:])
    (tmp_path / "chats" / "100K" / "1" / "plan.txt").write_text("stray")
    with pytest.raises(beam.ManifestMismatchError) as caught:
        beam.verify(tmp_path, manifest)
    message = str(caught.value)
    assert f"missing: {good[0]}" in message
    assert f"size: {good[1]}" in message
    assert f"sha256: {good[2]}" in message
    assert "unlisted: chats/100K/1/plan.txt" in message


def test_verify_ignores_a_missing_chats_tree(tmp_path: Path) -> None:
    files = fixture_files()
    records = tuple(
        beam.FileRecord(path=path, bytes=len(body), sha256=beam.sha256_bytes(body))
        for path, body in files.items()
    )
    with pytest.raises(beam.ManifestMismatchError, match="missing"):
        beam.verify(tmp_path, beam.Manifest(files=records))
    assert not (tmp_path / "chats").exists()


def test_summary_reports_counts_bytes_and_digest_head(tmp_path: Path) -> None:
    repo = FakeRepo(fixture_files())
    manifest = beam.fetch(tmp_path, client=repo.client())
    report = beam.summary(manifest)
    assert report["dataset"] == "BEAM"
    assert report["ref"] == beam.BEAM_REF
    assert report["tier"] == "100K"
    assert report["files"] == 40
    assert report["bytes"] == manifest.total_bytes
    assert report["sha256_head"] == [record.sha256 for record in manifest.files[:5]]
    assert len(beam.summary(manifest, head=2)["sha256_head"]) == 2


def test_main_fetches_and_prints_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = FakeRepo(fixture_files())
    monkeypatch.setattr(httpx, "Client", lambda **_: repo.client())
    assert beam.main(["--data-dir", str(tmp_path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["files"] == 40
    assert len(printed["sha256_head"]) == 5


def test_main_verify_only_passes_then_fails_on_damage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = FakeRepo(fixture_files())
    beam.fetch(tmp_path, client=repo.client())
    assert beam.main(["--data-dir", str(tmp_path), "--verify-only"]) == 0
    capsys.readouterr()
    (tmp_path / beam.expected_paths()[0]).write_bytes(b"damaged")
    assert beam.main(["--data-dir", str(tmp_path), "--verify-only"]) == 1
    failure = capsys.readouterr()
    assert failure.out == ""
    assert f"size: {beam.expected_paths()[0]}" in failure.err


def test_write_failure_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = FakeRepo(fixture_files())

    def broken_fsync(_fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", broken_fsync)
    with pytest.raises(OSError, match="disk full"):
        beam.fetch(tmp_path, client=repo.client())
    leftovers = [path.name for path in tmp_path.rglob("*") if path.is_file()]
    assert leftovers == []
    assert not beam.manifest_path(tmp_path).exists()


def test_module_entry_point_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = FakeRepo(fixture_files())
    beam.fetch(tmp_path, client=repo.client())
    monkeypatch.setattr(sys, "argv", ["fetch", "--data-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as caught:
        runpy.run_module("eval.scale.fetch", run_name="__main__")
    assert caught.value.code == 0
    assert json.loads(capsys.readouterr().out)["files"] == 40
