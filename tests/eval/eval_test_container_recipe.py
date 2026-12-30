"""Tests for the eval-usefulness container recipe (eval/usefulness/container/).

Verifies what can be checked without podman or a network:
- the image tag digest is a pure function of the build inputs (same inputs, same tag; a
  changed input, a different tag), so a batch never silently reuses a stale image
- the pinned versions in the Containerfile are the exact ones of the recipe
- the recipe carries nothing from any home directory (plan §4.2: no owner dotfiles)
- the shell script parses and the smoke run disables every tool and discovery flag
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

RECIPE_DIR = Path(__file__).resolve().parents[2] / "eval" / "usefulness" / "container"
CONTAINERFILE = RECIPE_DIR / "Containerfile"
SCRIPT = RECIPE_DIR / "eval-container.sh"

bash = shutil.which("bash")
pytestmark = pytest.mark.skipif(bash is None, reason="bash is not installed")


def run_bash(*args: str, cwd: Path | None = None) -> str:
    proc = subprocess.run(
        [bash, *args],  # type: ignore[list-item]
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    output = proc.stdout
    assert isinstance(output, str)
    return output


def containerfile_args() -> dict[str, str]:
    text = CONTAINERFILE.read_text(encoding="utf-8")
    return dict(re.findall(r"^ARG (\w+)=(\S+)$", text, flags=re.MULTILINE))


def test_digest_is_twelve_hex_and_stable() -> None:
    first = run_bash(str(SCRIPT), "digest").strip()
    second = run_bash(str(SCRIPT), "digest").strip()
    assert re.fullmatch(r"[0-9a-f]{12}", first), first
    assert first == second


def test_digest_follows_the_build_inputs(tmp_path: Path) -> None:
    before = run_bash(str(SCRIPT), "digest").strip()
    copy = tmp_path / "container"
    shutil.copytree(RECIPE_DIR, copy)
    dockerfile_text = (copy / "Containerfile").read_text(encoding="utf-8")
    (copy / "Containerfile").write_text(
        f"{dockerfile_text}\n# one changed build input\n", encoding="utf-8"
    )
    after = run_bash(str(copy / "eval-container.sh"), "digest").strip()
    assert after != before


def test_pins_are_exact_and_the_base_is_the_plan_base() -> None:
    args = containerfile_args()
    assert args["BASE"] == "python:3.14-slim"
    assert re.fullmatch(r"\d+\.\d+\.\d+", args["NODE_VERSION"])
    assert re.fullmatch(r"[0-9a-f]{64}", args["NODE_SHA256"])
    assert re.fullmatch(r"\d+\.\d+\.\d+", args["PI_VERSION"])
    assert re.fullmatch(r"\d+\.\d+\.\d+", args["PI_OLLAMA_CLOUD_VERSION"])
    assert re.fullmatch(r"\d+\.\d+\.\d+", args["UV_VERSION"])
    assert re.fullmatch(r"[0-9a-f]{40}", args["MEM_CORE_REF"])
    assert re.fullmatch(r"[0-9a-f]{40}", args["LOCI_REF"])


def test_node_tarball_is_checked_against_its_sha256() -> None:
    text = CONTAINERFILE.read_text(encoding="utf-8")
    assert "sha256sum -c -" in text
    assert (
        "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz"
        in text
    )


@pytest.mark.parametrize(
    "path", [CONTAINERFILE, SCRIPT], ids=["Containerfile", "eval-container.sh"]
)
def test_recipe_carries_no_home_directory_content(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    # The host side names the home to copy credentials from; the image itself must
    # not take any file from a home.
    # /run/home and <run dir>/home are agent homes inside the container; a host home
    # would start a path: whitespace, a quote or an equals sign, then /home/.
    assert not re.search(r'[\s"=]/home/', text), "a host home path"
    for forbidden in ("trooteye", "COPY --from", "ADD http"):
        assert forbidden not in text, forbidden


def test_image_runs_as_the_non_root_eval_user_with_the_sandbox_environment() -> None:
    text = CONTAINERFILE.read_text(encoding="utf-8")
    assert "USER eval" in text
    assert "useradd --uid 1000" in text
    for var in (
        "HOME=/run/sandbox-home",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "PI_CODING_AGENT_DIR=/run/home",
    ):
        assert var in text, var


def test_script_parses_and_the_smoke_disables_tools_and_discovery() -> None:
    run_bash("-n", str(SCRIPT))
    text = SCRIPT.read_text(encoding="utf-8")
    smoke = text[text.index("smoke_pi()") : text.index("smoke_orca()")]
    for flag in (
        "--no-tools",
        "--no-extensions",
        "-e /run/home/npm/node_modules/pi-ollama-cloud",
        "--no-skills",
        "--no-mcp",
    ):
        assert flag in smoke, flag
