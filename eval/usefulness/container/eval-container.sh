#!/usr/bin/env bash
# eval-usefulness container recipe — docs/plan/2026-12-30-loci-usefulness-eval.md §4.2,
# appendix docs/plan/container.md. The Containerfile beside this script builds the image;
# this script tags, runs and probes it, and is the image entrypoint.
#
# Host side (rootless podman):
#   eval-container.sh digest            print the 12-hex digest of the build inputs
#   eval-container.sh build             build eval-usefulness:<digest> (network: apt, PyPI,
#                                       nodejs.org, npm, GitHub); a reused digest skips the build
#   eval-container.sh run RUN_DIR [args...]
#                                       start one run container with RUN_DIR mounted at /run
#                                       (read-write); extra args go to `podman run`
#   eval-container.sh smoke-pi          one headless pi answer with tools disabled, inside a
#                                       run container; prints the answer and the usage
#   eval-container.sh smoke-orca        start a run container, wait for its Orca, run
#                                       `orca status` inside it and upgrade a websocket on the
#                                       port published to the host
# Container side:
#   eval-container.sh entry [cmd...]    entrypoint: make the sandbox directories, seed the
#                                       agent home, start the in-container Orca when its
#                                       artifacts are mounted, exec cmd
#
# Host environment: EVAL_SMOKE_MODEL (default ollama-cloud/glm-5.4), EVAL_SMOKE_PROMPT,
# EVAL_ORCA_ARTIFACTS (the host directory mounted read-only at /orcad; default
# $ORCA_USER_DATA_PATH/orcad-artifacts, else ~/.config/orca/orcad-artifacts; empty = mount none),
# PI_CODING_AGENT_DIR (where the smoke run copies auth.json, models.json and models-store.json
# from; default ~/.pi/agent).
# Container environment: EVAL_ORCA=0 starts no Orca even when /orcad is mounted;
# EVAL_ORCA_BIND (default 127.0.0.1, loopback of the container: reachable through `podman exec`
# only; 0.0.0.0 plus a published `-p 127.0.0.1::6768` makes the endpoint reachable from the host).
set -euo pipefail

IMAGE=eval-usefulness
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
CONTAINERFILE=$HERE/Containerfile
SELF=$HERE/eval-container.sh

die() { echo "eval-container: $*" >&2; exit 1; }

usage() {
	cat >&2 <<'EOF'
usage: eval-container.sh digest | build | run RUN_DIR [podman-run args...] | smoke-pi | smoke-orca | entry [cmd...]
EOF
}

# The digest covers exactly the build inputs: the Containerfile (with its pins) and this
# script (the entrypoint the image copies). Content only, so the same inputs in another
# checkout get the same tag.
digest() { cat "$CONTAINERFILE" "$SELF" | sha256sum | cut -c1-12; }
tag() { echo "$IMAGE:$(digest)"; }

build() {
	local tag
	tag=$(tag)
	if podman image exists "$tag"; then
		echo "exists: $tag (build inputs unchanged)"
		return 0
	fi
	podman build --security-opt label=disable -f "$CONTAINERFILE" -t "$tag" "$HERE"
	echo "built: $tag"
}

# RUN_DIR [podman-run args...]
# One container per run (plan §4.2): the run directory is the only writable mount; the Orca
# runtime artifacts are mounted read-only when their host directory exists. SELinux
# enforcing on this host denies bind mounts from /home without `--security-opt label=disable`;
# `--userns=keep-id` maps the image's uid 1000 (`eval`) to the calling host user, so the run
# directory stays readable by the driver.
run() {
	local run_dir=$1 name=${EVAL_RUN_NAME:-eval-$(basename "$run_dir")-$$} tag mounts artifacts
	shift
	tag=$(tag)
	podman image exists "$tag" || die "no image $tag; run 'build' first"
	[ -d "$run_dir" ] || die "run directory not found: $run_dir"
	artifacts=$(orca_artifacts_default)
	mounts=(-v "${run_dir%/}:/run:rw")
	if [ -n "$artifacts" ] && [ -d "$artifacts" ]; then
		mounts+=(-v "${artifacts%/}:/orcad:ro")
	fi
	podman run -d --rm --name "$name" --userns=keep-id --security-opt label=disable \
		"${mounts[@]}" "$@" "$tag"
}

orca_artifacts_default() {
	if [ -n "${EVAL_ORCA_ARTIFACTS+x}" ]; then
		echo "$EVAL_ORCA_ARTIFACTS"
	elif [ -n "${ORCA_USER_DATA_PATH:-}" ]; then
		echo "$ORCA_USER_DATA_PATH/orcad-artifacts"
	else
		echo "$HOME/.config/orca/orcad-artifacts"
	fi
}

# --- container side -----------------------------------------------------------

entry() {
	mkdir -p "$HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_CACHE_HOME" "$XDG_STATE_HOME" \
		"$PI_CODING_AGENT_DIR" "$PI_CODING_AGENT_SESSION_DIR" /run/out
	seed_agent_home
	if [ "${EVAL_ORCA:-1}" = 1 ] && [ -d /orcad/linux-x64-glibc ]; then
		start_orca || exit 1
	fi
	exec "$@"
}

# The per-run agent home gets the provider package from the image's seed home (the driver
# supplies auth.json, models.json and the models-store.json catalog snapshot). What the
# driver wrote itself (settings.json included) is left alone.
seed_agent_home() {
	if [ -d /opt/pi-seed/npm ] && [ ! -e "$PI_CODING_AGENT_DIR/npm" ]; then
		cp -a /opt/pi-seed/npm "$PI_CODING_AGENT_DIR/"
	fi
	if [ ! -e "$PI_CODING_AGENT_DIR/settings.json" ] && [ -f /opt/pi-seed/settings.json ]; then
		cp /opt/pi-seed/settings.json "$PI_CODING_AGENT_DIR/settings.json"
	fi
}

# Orca inside the container without the desktop app (the daemon-direct route of §4.2): the
# same Node server the host `orca serve` runs — `<node> orcad-server.js --bind … --no-pairing`
# under ORCA_USER_DATA_PATH — started straight from the mounted artifacts, and the plain-Node
# `orca` CLI of the same artifacts on the same profile. The profile is container-local, so
# nothing is registered on the host; `orca status` reports it ready.
start_orca() {
	local slot node version
	slot=$(ls -d /orcad/linux-x64-glibc/[0-9]*/ | sort -V | tail -1)
	node=/orcad/linux-x64-glibc/runtimes/node-$(cat "$slot/.runtime-node")/bin/node
	version=$(cat "$slot/.version")
	[ -x "$node" ] || die "Orca node runtime missing: $node (mount the whole orcad-artifacts directory at /orcad)"
	nohup "$node" "${slot}orcad-server.js" --bind "${EVAL_ORCA_BIND:-127.0.0.1}" --no-pairing \
		>"$ORCA_USER_DATA_PATH-serve.log" 2>&1 &
	echo $! >/run/out/orca.pid
	cat >/opt/eval/bin/orca <<EOF
#!/bin/sh
# Written by the eval-container entrypoint: the Orca CLI of the mounted artifacts, on this container's profile.
ORCA_VERSION=$version exec '$node' '${slot}out/cli/index.js' "\$@"
EOF
	chmod +x /opt/eval/bin/orca
	local i
	for i in $(seq 1 60); do
		if orca status --json 2>/dev/null | grep -q '"reachable": true'; then
			orca status --json >/run/out/orca-status.json
			echo "eval-container: in-container Orca ready (build $version, pid $(cat /run/out/orca.pid), bind ${EVAL_ORCA_BIND:-127.0.0.1})"
			return 0
		fi
		sleep 1
	done
	echo "eval-container: in-container Orca not ready after 60s; last log lines:" >&2
	tail -n 20 "$ORCA_USER_DATA_PATH-serve.log" >&2
	return 1
}

# --- host side: smoke runs ----------------------------------------------------

new_run_dir() {  # $1 = label; prints a fresh run directory outside every checkout
	local root=${XDG_DATA_HOME:-$HOME/.local/share}/loci-eval/smoke
	mkdir -p "$root"
	mktemp -d "$root/$(date -u +%Y%m%dT%H%M%SZ)-$1-XXXXXX"
}

# events.jsonl -> the final assistant text and the usage of the last assistant message
summarize_events() {
	python3 - "$1" <<'PY'
import json, sys
text, usage, errors = None, None, []
with open(sys.argv[1], encoding="utf-8") as fh:
	for line in fh:
		line = line.strip()
		if not line:
			continue
		try:
			event = json.loads(line)
		except json.JSONDecodeError:
			errors.append(line)
			continue
		if event.get("type") == "message_end" and event.get("message", {}).get("role") == "assistant":
			usage = event["message"].get("usage")
			text = "".join(p.get("text", "") for p in event["message"].get("content", []) if p.get("type") == "text").strip()
print(f"answer: {text!r}")
print(f"usage: {json.dumps(usage)}")
if errors:
	print(f"non-JSON stderr-ish lines: {len(errors)}")
sys.exit(0 if text else 1)
PY
}

smoke_pi() {
	local model=${EVAL_SMOKE_MODEL:-ollama-cloud/glm-5.4} slug=eval-smoke-0
	local agent_dir=${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}
	local run_dir name events
	export EVAL_ORCA_ARTIFACTS=${EVAL_ORCA_ARTIFACTS-}   # pi only: no Orca unless the caller names the artifacts
	run_dir=$(new_run_dir pi)
	name=eval-smoke-pi-$$
	# shellcheck disable=SC2064
	trap "podman rm -f $name >/dev/null 2>&1 || true; rm -rf '$run_dir'" EXIT
	mkdir -p "$run_dir/home" "$run_dir/sessions" "$run_dir/out" "$run_dir/sandbox-home" "$run_dir/cwd/$slug"
	# The credential files and the provider's persisted model catalog are copied into the
	# per-run home for the run and deleted with it (plan §4.2). The provider package is seeded
	# from the image; the catalog snapshot carries the current model ids (glm-5.4 is not in the
	# package's baked-in list).
	for f in auth.json models.json models-store.json; do
		[ -f "$agent_dir/$f" ] || die "$agent_dir/$f not found"
		cp "$agent_dir/$f" "$run_dir/home/"
	done
	EVAL_RUN_NAME=$name run "$run_dir" >/dev/null
	events=$run_dir/out/events.jsonl
	podman exec -w "/run/cwd/$slug" "$name" pi --mode json --no-tools --no-extensions \
		-e /run/home/npm/node_modules/pi-ollama-cloud --no-skills --no-context-files --no-mcp --session-dir /run/sessions \
		--model "$model" "${EVAL_SMOKE_PROMPT:-Reply with exactly one word: PONG}" >"$events" 2>"$run_dir/out/stderr.txt" || true
	cat "$run_dir/out/stderr.txt" >&2
	echo "image: $(tag)  run dir: $run_dir (removed on exit)  model: $model"
	summarize_events "$events"
}

smoke_orca() {
	local run_dir name port
	[ -n "$(orca_artifacts_default)" ] || die "no Orca runtime artifacts to mount; set EVAL_ORCA_ARTIFACTS"
	run_dir=$(new_run_dir orca)
	mkdir -p "$run_dir/out"
	name=eval-smoke-orca-$$
	# shellcheck disable=SC2064
	trap "podman rm -f $name >/dev/null 2>&1 || true; rm -rf '$run_dir'" EXIT
	EVAL_RUN_NAME=$name run "$run_dir" -e EVAL_ORCA_BIND=0.0.0.0 -p 127.0.0.1::6768 >/dev/null
	local i
	for i in $(seq 1 90); do
		[ -s "$run_dir/out/orca-status.json" ] && break
		podman inspect -f '{{.State.Running}}' "$name" | grep -q true || break
		sleep 1
	done
	echo "waited ${i}s"
	podman logs "$name" 2>&1 | tail -n 5
	echo "--- orca status (inside the container)"
	podman exec "$name" orca status
	port=$(podman port "$name" 6768/tcp | head -n 1)
	code=000
	for i in $(seq 1 6); do
		code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 \
			-H 'Connection: Upgrade' -H 'Upgrade: websocket' -H 'Sec-WebSocket-Version: 13' \
			-H 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==' "http://$port/" || true)
		[ "$code" = 101 ] && break
		sleep 3
	done
	# The driver's route is `podman exec` (plan §4.2); the published port is the optional
	# host-side route, and pasta's port forwarding has been intermittent on this host.
	echo "--- published endpoint from the host: ws://$port -> HTTP $code (101 = websocket upgraded)"
	[ "$code" = 101 ] || echo "eval-container: the published endpoint was not reached in 6 tries; podman exec still reaches the runtime" >&2
	echo "--- serve log"
	podman exec "$name" sh -c 'head -n 12 "$ORCA_USER_DATA_PATH-serve.log"'
	[ -s "$run_dir/out/orca-status.json" ]
}

case "${1:-}" in
	digest) digest ;;
	build) build ;;
	run) shift; run "$@" ;;
	smoke-pi) smoke_pi ;;
	smoke-orca) smoke_orca ;;
	entry) shift; entry "$@" ;;
	*)
		usage >&2
		exit 2
		;;
esac
