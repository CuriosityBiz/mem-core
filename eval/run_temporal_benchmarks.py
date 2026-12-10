"""Acquire pinned public inputs and run Tantu's temporal retrieval benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen

DATASETS = ("longmemeval", "locomo", "beam", "memops")
DEFAULT_DATA = Path("eval/data/temporal-public")

LONGMEM_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
    "98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
)
LONGMEM_SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
LOCOMO_URL = (
    "https://raw.githubusercontent.com/snap-research/locomo/"
    "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json"
)
LOCOMO_SHA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
BEAM_BASE = (
    "https://raw.githubusercontent.com/mohammadtavakoli78/BEAM/"
    "b2da22eac88bb0874c64665f13457eb99835774a/chats/100K"
)
MEMOPS_URL = (
    "https://codeload.github.com/MemTensor/MemOps/tar.gz/"
    "312af65e2c7b6d1b70f062ffa8b4cde32aaf6f35"
)
MEMOPS_DIR = "4-inject_evidence_with_distractors"
MEMOPS_FILES = 403
TOKENIZER_URL = (
    "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
)
TOKENIZER_SHA = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = (
    "1_Pooling/config.json",
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)


def _valid(path: Path, digest: str | None) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if digest is None:
        return True
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def _fetch(url: str, path: Path, offline: bool, digest: str | None = None) -> Path:
    if _valid(path, digest):
        return path
    if offline:
        raise FileNotFoundError(f"Missing or invalid cached input: {path}")
    print(f"Downloading {path.name}", file=sys.stderr, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        for attempt in range(3):
            try:
                with (
                    urlopen(url, timeout=90) as response,
                    temporary.open("wb") as stream,
                ):
                    shutil.copyfileobj(response, stream)
                if not _valid(temporary, digest):
                    raise ValueError(f"Checksum or content check failed: {url}")
                temporary.replace(path)
                return path
            except OSError, ValueError:
                if attempt == 2:
                    raise
    raise AssertionError("Download retries exhausted")


def acquire(dataset: str, root: Path, scope: str, offline: bool) -> Path:
    """Return the path to the requested locally available official input."""
    if dataset == "longmemeval":
        return _fetch(
            LONGMEM_URL, root / "longmemeval_s_cleaned.json", offline, LONGMEM_SHA
        )
    if dataset == "locomo":
        return _fetch(LOCOMO_URL, root / "locomo/locomo10.json", offline, LOCOMO_SHA)
    if dataset == "beam":
        dest = root / "beam/100K"
        paths = [
            f"{n}/{name}"
            for n in range(1, (2 if scope == "pilot" else 20) + 1)
            for name in ("chat.json", "probing_questions/probing_questions.json")
        ]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(
                pool.map(
                    lambda rel: _fetch(f"{BEAM_BASE}/{rel}", dest / rel, offline), paths
                )
            )
        return dest
    dest = root / "memops/generated_result" / MEMOPS_DIR
    cached = list(dest.glob("*.json"))
    if len(cached) == MEMOPS_FILES and all(_valid(path, None) for path in cached):
        return dest
    archive = _fetch(MEMOPS_URL, root / "memops-312af65.tar.gz", offline)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as directory:
        staged = Path(directory)
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle:
                parts = PurePosixPath(member.name).parts
                if (
                    len(parts) == 4
                    and parts[1:3] == ("generated_result", MEMOPS_DIR)
                    and member.isfile()
                    and parts[-1].endswith(".json")
                    and member.size > 0
                    and Path(parts[-1]).name == parts[-1]
                    and ":" not in parts[-1]
                ):
                    source = bundle.extractfile(member)
                    assert source is not None
                    with source, (staged / parts[-1]).open("xb") as target:
                        shutil.copyfileobj(source, target)
        histories = list(staged.iterdir())
        if len(histories) != MEMOPS_FILES:
            raise ValueError("The pinned MemOps archive did not contain 403 histories")
        names = {path.name for path in histories}
        if any(path.name not in names for path in cached):
            raise ValueError(
                f"Unexpected MemOps files in {dest}; use a clean data path"
            )
        dest.mkdir(exist_ok=True)
        for history in histories:
            history.replace(dest / history.name)
    return dest


def prepare_minilm(cache: Path, *, offline: bool) -> Path:
    """Resolve the benchmark revision without modifying the cache's main ref."""
    model_dir = f"models--{MODEL_ID.replace('/', '--')}"
    snapshot = cache / model_dir / "snapshots" / MODEL_REVISION
    if all(_valid(snapshot / name, None) for name in MODEL_FILES):
        return snapshot.resolve()
    if offline or os.environ.get("HF_HUB_OFFLINE", "").upper() in {
        "1",
        "ON",
        "YES",
        "TRUE",
    }:
        raise FileNotFoundError(f"Missing or incomplete MiniLM snapshot: {snapshot}")
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir=cache,
            allow_patterns=list(MODEL_FILES),
        )
    ).resolve()


def main() -> None:
    """Acquire inputs and write one compact JSON report per selected dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--model", choices=("fake", "minilm"), default="fake")
    parser.add_argument("--dataset", choices=DATASETS, help="Omit to run all four")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--offline", action="store_true", help="Use existing cache files only"
    )
    args = parser.parse_args()
    root = args.data_dir.resolve()
    output = (
        args.output_dir or root / "results" / f"{args.scope}-{args.model}"
    ).resolve()
    env = os.environ.copy()
    tokenizer = Path(env.setdefault("TIKTOKEN_CACHE_DIR", str(root / "tokenizer")))
    env.setdefault("DYNACONF_CACHE_DIR", str(root / "models"))
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    datasets = (args.dataset,) if args.dataset else DATASETS
    try:
        inputs = {
            name: acquire(name, root, args.scope, args.offline) for name in datasets
        }
        token_key = hashlib.sha1(TOKENIZER_URL.encode()).hexdigest()
        _fetch(TOKENIZER_URL, tokenizer / token_key, args.offline, TOKENIZER_SHA)
        if args.offline:
            env["HF_HUB_OFFLINE"] = "1"
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"Pinned benchmark input unavailable: {error}\n")

    output.mkdir(parents=True, exist_ok=True)
    for dataset, path in inputs.items():
        command = [
            sys.executable,
            "-m",
            "eval.temporal_retrieval",
            "--dataset",
            dataset,
            "--input",
            str(path),
            "--model",
            args.model,
            "--progress",
        ]
        if args.scope == "pilot":
            command.extend(
                {
                    "longmemeval": ("--max-per-category", "3"),
                    "locomo": ("--max-histories", "2"),
                    "beam": ("--max-histories", "2"),
                    "memops": ("--max-histories", "6"),
                }[dataset]
            )
        if args.model == "minilm":
            command.extend(("--latency-repeats", "2"))
        print(
            f"Running {dataset} ({args.scope}, {args.model})",
            file=sys.stderr,
            flush=True,
        )
        with TemporaryDirectory(dir=output) as directory:
            temporary = Path(directory) / f"{dataset}.json"
            with temporary.open("w", encoding="utf-8") as stream:
                subprocess.run(command, env=env, stdout=stream, check=True)
            report = json.loads(temporary.read_text(encoding="utf-8"))
            report["scope"] = args.scope
            temporary.write_text(
                json.dumps(report, separators=(",", ":")), encoding="utf-8"
            )
            final = output / temporary.name
            temporary.replace(final)
        print(final, flush=True)


if __name__ == "__main__":
    main()
