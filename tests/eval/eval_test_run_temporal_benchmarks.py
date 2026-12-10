"""Verify pinned model discovery and interrupted benchmark acquisition."""

from io import BytesIO
from pathlib import Path
from tarfile import TarInfo
from tarfile import open as open_tar

import pytest

from eval import run_temporal_benchmarks as runner


def test_pinned_snapshot_does_not_move_main(tmp_path: Path) -> None:
    model = tmp_path / f"models--{runner.MODEL_ID.replace('/', '--')}"
    snapshot = model / "snapshots" / runner.MODEL_REVISION
    ref = model / "refs/main"
    ref.parent.mkdir(parents=True)
    ref.write_text("existing-revision", encoding="ascii")
    for name in runner.MODEL_FILES:
        file = snapshot / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"model data")
    assert runner.prepare_minilm(tmp_path, offline=True) == snapshot.resolve()
    assert ref.read_text(encoding="ascii") == "existing-revision"
    (snapshot / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete MiniLM snapshot"):
        runner.prepare_minilm(tmp_path, offline=True)


def test_incomplete_memops_archive_preserves_cached_histories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "MEMOPS_FILES", 2)
    dest = tmp_path / "memops/generated_result" / runner.MEMOPS_DIR
    dest.mkdir(parents=True)
    cached = dest / "a.json"
    cached.write_bytes(b'{"before": true}')
    archive = tmp_path / "memops-312af65.tar.gz"

    def write_archive(*names: str) -> None:
        with open_tar(archive, "w:gz") as bundle:
            for name in names:
                payload = b'{"after": true}'
                item = TarInfo(f"root/generated_result/{runner.MEMOPS_DIR}/{name}")
                item.size = len(payload)
                bundle.addfile(item, BytesIO(payload))

    write_archive("a.json")
    with pytest.raises(ValueError, match="archive did not contain"):
        runner.acquire("memops", tmp_path, "full", offline=True)
    assert cached.read_bytes() == b'{"before": true}'
    assert not (dest / "b.json").exists()

    write_archive("a.json", "b.json")
    assert runner.acquire("memops", tmp_path, "full", offline=True) == dest
    assert cached.read_bytes() == (dest / "b.json").read_bytes() == b'{"after": true}'
