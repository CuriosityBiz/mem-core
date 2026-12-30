# Container — the per-run sandbox image (appendix to the loci usefulness eval plan)

**Date:** 2026-12-30 · **Status:** built and probed on this host (rootless podman 5.8.11, SELinux enforcing). Plan: [2026-12-30-loci-usefulness-eval.md](2026-12-30-loci-usefulness-eval.md) §4.2, §4.5. This note is the recipe's appendix: what the image holds, how one run container is started, the two smoke results, and the answer to "can Orca run inside the container".

**Verdict: Orca in container: WORKS (path 2, daemon-direct).** The Orca Node server starts inside the slim image from a read-only mount of the host's Orca runtime artifacts, with a container-local profile; `orca status` inside the container reports it ready and connected, and the host reaches its websocket endpoint through a published port. The 789 MB desktop app and its libraries are not needed. Evidence in §4; what B8 still has to solve in §4.5.

## 1. Recipe

Two files, both under `eval/usefulness/container/`:

| File | Role |
|---|---|
| `Containerfile` | the image: `python:3.14-slim` + system tools + pinned `uv`, Node, pi CLI, the `pi-ollama-cloud` provider package, and the loci tool built from the pinned mem-core and loci sources; non-root user `eval` (uid 1000); the sandbox environment as image environment |
| `eval-container.sh` | on the host: `digest`, `build`, `run`, `smoke-pi`, `smoke-orca`; in the image: the entrypoint (`entry`) that makes the sandbox directories, seeds the agent home and starts the in-container Orca |

```sh
eval-container.sh digest        # 12-hex sha256 of the two build files' contents
eval-container.sh build         # podman build; tag eval-usefulness:<digest>; a reused digest skips the build
eval-container.sh smoke-pi      # one headless pi answer, tools disabled
eval-container.sh smoke-orca     # in-container Orca + orca status + published-port websocket upgrade
```

**Pins** (Containerfile `ARG`s, also image labels `eval.*`): Node 22.23.3 (tarball sha256 checked against the published `SHASUMS256.txt`), pi `@earendil-works/pi-coding-agent` 1.6.0, `pi-ollama-cloud` 0.13.1, uv 0.13.1, mem-core `nkanish2002/loci-eval-design` at `fa88f447e3d80e1a24e0e1dcde8872fd3014af0f`, loci `main` at `b5bd781fde610c9aabeab706a8b01df84e603d2c`. The build reaches the network (apt, PyPI, nodejs.org, npm, GitHub); no test does.

**Image on this host:** `eval-usefulness:720b3bdc830d`, 1.86 GB. Measured inside the image: the loci tool environment 1.2 GB (mem-core's dependencies, CPU-only torch 2.16.0+cpu); the Node 22.23.3 tree 361 MB, of which the globally installed pi CLI 1.6.0 is 162 MB; the apt tools layer 105 MB; the source checkouts 7.2 MB; the provider package seed 204 KB.

**Not in the image:** anything from a home directory (no dotfiles, settings, skills, sessions, credentials), the Orca runtime (mounted read-only at run time, §4), the desktop app, its 26 shared libraries. One deliberate choice: `UV_TORCH_BACKEND=cpu`, so the image carries the CPU wheels of torch; the default Linux wheels add about 5 GB of CUDA libraries that nothing inside a run container uses (the embedder is Lemonade on the host).

## 2. One run container

```sh
R=<batch>/runs/<model>/<task>/<condition>/<n>     # outside every git checkout
eval-container.sh run "$R" [--network none | -p 127.0.0.1::6768 -e EVAL_ORCA_BIND=0.0.0.0 | …]
podman exec -w /run/cwd/<slug> eval-…  pi --mode json …
podman exec eval-…  orca status
```

`run` starts the container detached with three host-side decisions baked in, each a verified fact of this host:

- The run directory is mounted read-write at `/run` and is the only writable mount. The Orca runtime artifacts (`$ORCA_USER_DATA_PATH/orcad-artifacts`, else `~/.config/orca/orcad-artifacts`, 289 MB) are mounted read-only at `/orcad` when that directory exists; `EVAL_ORCA_ARTIFACTS=` (empty) mounts nothing.
- `--userns=keep-id` maps the image's uid 1000 to the calling host user, so the driver can read and write the run directory. Without it the container's `eval` user would map to a subordinate uid.
- `--security-opt label=disable`, because SELinux enforcing denies bind mounts from `/home` to a rootless container otherwise. User and mount namespaces still separate the container from the owner's files.

The sandbox environment of plan §4.2 is image environment, so every `podman exec` process inherits it and nothing outside the container is consulted: `HOME`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_CACHE_HOME`, `XDG_STATE_HOME` under `/run/sandbox-home`, `PI_CODING_AGENT_DIR=/run/home`, `PI_CODING_AGENT_SESSION_DIR=/run/sessions`, `LOCI_EXTENSION_DIR=/opt/src/loci/extensions/orca-loci-memory`, `ORCA_USER_DATA_PATH=/var/lib/eval/orca` (container-local: the Orca profile dies with the container and registers nothing on the host). `loci`, `mem-core` and `pi` are on `PATH` (`/usr/local/bin`); the tool interpreter that holds `mem_core` is `/opt/uv-tools/loci/bin/python`.

The entrypoint (`eval-container entry`) makes those directories, then seeds the agent home: `/run/home/npm/` (the `pi-ollama-cloud` package) is copied from the image when absent, and `/run/home/settings.json` (only `packages`) is copied when the driver wrote none. What the driver supplies stays untouched. Then, when `/orcad` is mounted and `EVAL_ORCA` is not `0`, it starts the in-container Orca (§4.3) and fails the container loudly if it is not ready within 60 s. Finally it execs the command (`sleep infinity` by default).

**Per-run agent home — what B4 must put there.** The driver copies three files from the owner's agent directory and deletes them with the run directory: `auth.json` and `models.json` (the plan's credential files) and `models-store.json` (the provider's persisted model catalog, see §5.1).

## 3. pi smoke result

`eval-container.sh smoke-pi` on the final image, 2026-12-30:

```
image: eval-usefulness:720b3bdc830d  model: ollama-cloud/glm-5.4
answer: 'PONG'
usage: {"input": 23, "output": 45, "cacheRead": 384, "cacheWrite": 0, "reasoning": 0, "totalTokens": 452, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0, "totalFromProvider": false}}
```

The command inside the run container (run directory mounted at `/run`, working directory `/run/cwd/eval-smoke-0`, sandbox `HOME` and `XDG_*` from the image):

```
pi --mode json --no-tools --no-extensions -e /run/home/npm/node_modules/pi-ollama-cloud \
   --no-skills --no-context-files --no-mcp --session-dir /run/sessions \
   --model ollama-cloud/glm-5.4 "Reply with exactly one word: PONG"
```

A fresh run container starts, answers and exits in about 4 s wall-clock. The `cost` fields are 0, as the plan already records for ollama-cloud models.

## 4. Orca in container — the evidence

### 4.1 How `orca serve` resolves (read from the installed CLI 1.4.317, bundle `out/cli/index.js`)

Two launchers exist on the host. `~/.config/orca/cli/bin/orca` (the session's CLI) runs the plain Node runtime: `<artifacts>/runtimes/node-<hash>/bin/node <artifacts>/0.1.0+a4282332fb16/out/cli/index.js "$@"` with `ORCA_USER_DATA_PATH` set. The installed command `~/.local/bin/orca-ide` ends with `ELECTRON_RUN_AS_NODE=1 exec /opt/Orca/orca-ide /opt/Orca/resources/app.asar.unpacked/out/cli/index.js "$@"`: the same CLI bundle, run by the desktop binary in Node mode. The host's real server is the systemd user unit `orca-serve.service`, `ExecStart=/home/trooteye/.local/bin/orca-ide serve --supervise --no-pairing`.

`orca serve` in the bundle does this:

1. `ZD()` names the "app executable": `ORCA_APP_EXECUTABLE` if set, else `process.execPath` when the CLI runs under Electron-as-Node (`ELECTRON_RUN_AS_NODE=1`), Bun-as-Bun, or a Bun runtime. Otherwise it throws `runtime_serve_failed` with the message below. The plain-Node launcher therefore cannot `serve` on its own, on the host or in a container.
2. `ORCA_SERVE_RUNTIME=electron` serves through Electron. Otherwise `Wgn()` asks the app which serve host to use: `Gqe()` runs `<appRoot>/out/main/orcad/orcad-local-serve-selection-entry.js` (inside the app package's `app.asar`) with the Electron binary in Node mode (`--user-data <profile> --app-root <appRoot>`), where `appRoot` is `../../..` of the CLI bundle (`/opt/Orca/resources` inside the app package), and reads one `ORCA_SERVE_RUNTIME {json}` line from its stdout: `{"kind":"orcad","runtime":…,"entry":…,"version":…}` or `{"kind":"electron","reason":…}`. `ORCA_SERVE_RUNTIME=orcad` in the environment does not skip this on Linux; it only steers the macOS update handoff and the update controller.
3. For `kind: "orcad"` the CLI prints `[serve] running on orcad <version>` and starts `<node runtime> <profile>/orcad-artifacts/linux-x64-glibc/<build>/orcad-server.js --bind … --no-pairing …` with `ORCA_USER_DATA_PATH`, `ORCA_USER_DATA`, `ORCA_VERSION` in its environment (read from the live host server's `/proc/<pid>/environ`). The orcad server then starts the terminal daemon (`daemon-entry.js`) and `bin/orca-terminal-host` itself.

So "serve asks the desktop app which host to use" is `Gqe()` spawning the selection entry inside the Electron binary, and "it needs libglib" is that binary failing to load in the slim image.

### 4.2 Path 1 — slim + libraries + `/opt/Orca`

Probe image: `python:3.14-slim` plus the 26 packages Electron's binary needs (`libglib2.0-0t64 libnss3 libnspr4 libatk1.0-0t64 libatk-bridge2.0-0t64 libatspi2.0-0t64 libcups2t64 libdbus-1-3 libdrm2 libgbm1 libgtk-3-0t64 libx11-6 libxcomposite1 libxdamage1 libxext6 libxfixes3 libxrandr2 libxkbcommon0 libxcb1 libasound2t64 libpango-1.0-0 libcairo2 libexpat1`); `/opt/Orca` mounted read-only; a fresh profile on a tmpfs; `--network none`. Three runs:

```
$ orca serve --bind 127.0.0.1 --no-pairing --json        # plain-Node launcher, no ORCA_APP_EXECUTABLE
{"id":"local","ok":false,"error":{"code":"runtime_serve_failed","message":"This `orca` command isn't running from an installed Orca app. On a host Orca reaches over SSH, it belongs to that connection's server and can't start one of its own. Install the Orca app on this machine and run `orca-ide serve` from a plain login shell, or set ORCA_APP_EXECUTABLE to the Orca app executable."},"_meta":{"runtimeId":null}}
```

Without the libraries, `/opt/Orca/orca-ide` fails before anything else:

```
/opt/Orca/orca-ide: error while loading shared libraries: libglib-2.0.so.0: cannot open shared object file: No such file or directory
```

With the libraries, `ELECTRON_RUN_AS_NODE=1 /opt/Orca/orca-ide …/app.asar.unpacked/out/cli/index.js serve --bind 127.0.0.1 --no-pairing --json` (what the systemd unit runs) gets past the selection: the app answers for orcad, the orcad slot is prepared by copying the 84 MB artifacts into the fresh profile, and then the Node runtime for that slot is fetched from the network. Offline (the probe ran as root), after 14 s:

```
[ssh] Node download failed; retrying in 1000ms (attempt 2): fetch failed
…
[serve] using Electron serve: the orcad slot for linux-x64-glibc could not be prepared: fetch failed
[1230/154647.973104:FATAL:electron/shell/app/electron_main_delegate.cc:224] Running as root without --no-sandbox is not supported. See https://crbug.com/638180.
{"id":"local","ok":false,"error":{"code":"runtime_serve_failed","message":"Orca serve exited via SIGTRAP."},"_meta":{"runtimeId":null}}
```

Path 1 is therefore possible in principle, but it needs the app mounted, the 26 libraries in the image, network egress to a Node download on the first start of every fresh profile (or a pre-seeded `orcad-artifacts` slot), and it still ends in the Electron serve path when anything in that chain fails. The daemon-direct route needs none of it.

### 4.3 Path 2 — daemon-direct

The image mounts the host's `orcad-artifacts` read-only at `/orcad`. The entrypoint starts exactly the server the host runs, minus the supervisor-only parts:

```sh
export ORCA_USER_DATA_PATH=/var/lib/eval/orca ORCA_USER_DATA=/var/lib/eval/orca ORCA_VERSION=0.1.0+a4282332fb16
nohup /orcad/linux-x64-glibc/runtimes/node-a7ec1b37…/bin/node \
     /orcad/linux-x64-glibc/0.1.0+a4282332fb16/orcad-server.js --bind 127.0.0.1 --no-pairing \
     >"$ORCA_USER_DATA_PATH-serve.log" 2>&1 &
```

and writes `/opt/eval/bin/orca` as `ORCA_VERSION=<build> exec <same node> <same artifacts>/out/cli/index.js "$@"`, so the CLI inside the container reads and writes the same profile. `orca status --json` is polled until `"reachable": true` (ready after 4 s in every run), then saved to `/run/out/orca-status.json`.

First probe (probe image, `--network none`, fresh profile on a tmpfs), verbatim:

```
Orca server ready
Bound endpoint: ws://127.0.0.1:6768
Advertised endpoint: ws://127.0.0.1:6768
Build: 0.1.0+a4282332fb16 (795c997fd0a52b0b), Node 24.22.3 ABI 137
Terminal daemon: live — PTY self-test passed (pty-spawn: healthy); terminals survive an orcad restart: yes
Terminal process ceiling: off (disabled)
Pairing unavailable: disabled_by_operator
```

```
$ orca status
appRunning: true
runtimeState: ready
runtimeReachable: true
runtimeConnectionState: connected
runtimeId: 2fbf2b45-ce2b-4c4c-9e4d-eb7ca6d1a512
graphState: ready
degraded: Browser automation has no backend on this host. Install the Orca desktop app, or set ORCA_BROWSER_EXECUTABLE to a Chromium executable.
```

The profile created inside the container was 268 KB; nothing was written under the host's `~/.config/orca`. The only network line in the server log is non-fatal: `[agent-state-rules] download failed: fetch failed`.

`eval-container.sh smoke-orca` on the final image, three consecutive runs, each with `EVAL_ORCA_BIND=0.0.0.0` and `-p 127.0.0.1::6768`: `runtimeState: ready`, `runtimeReachable: true` each time, and from the host `ws://127.0.0.1:<port> -> HTTP 101` (the websocket upgrade succeeded) each time. With the default `--bind 127.0.0.1` the server listens on the container's loopback only and is reachable through `podman exec`, not through a published port (`HTTP 000` from the host); that is the driver's route in plan §4.2. The published-port route needed up to three tries in one earlier run (pasta's port forwarding was late once), so the smoke retries.

### 4.4 Verdict

**Orca in container: WORKS (path 2).** The mechanism that blocked path 1 is not a missing capability of Orca: `orca serve` is a supervisor wrapped around the app package, and the server it ultimately runs is a plain Node program that accepts a profile directory and a bind address. Starting that program directly, with the same environment the host server gets, gives an in-container Orca that the plain-Node `orca` CLI of the same artifacts reports as ready and connected. No pairing, no desktop app, no display, no root, no network beyond what the run itself needs.

Plan consequence: `in-container-orca` rows (plan §4.2, §4.5, B8) stay planned; no scored row is dropped. B8 starts from this entrypoint, not from `orca serve`.

### 4.5 What B8 still has to solve (seen in the launch probe, not solved here)

One `orca orchestration worker-start --agent pi --model ollama-cloud/glm-5.4 --spec … --worktree path:/run/cwd/eval-smoke-0 --json` was attempted inside a started run container; it did not launch, for two reasons outside B0's scope:

1. `{"ok":false,"error":{"code":"no_active_sender_terminal","message":"Could not determine the calling terminal for this orchestration command. Pass --from with your own terminal's handle — another pane's handle would act on its mailbox — or run the command inside a live Orca terminal with ORCA_TERMINAL_HANDLE set."}}` — the driver must create a terminal (`orca terminal create --json`) and pass its `result.terminal.handle` as `--from` (or `--terminal`).
2. `orca agent models` reports `pi (unavailable: The provider account is signed out.)` in a fresh in-container profile, although `/run/home` holds the credentials and pi itself answers with them under the same sandbox environment (§3). Orca's availability probe for pi reads the account from somewhere other than `PI_CODING_AGENT_DIR`; symlinking `~/.pi/agent` of both the sandbox `HOME` and the account home to `/run/home` did not change it. B8 has to find that probe's agent-home seam (Orca keeps per-agent runtime homes under `agent-session-runtimes/` of its profile) and point it at the per-run home, or the Orca-launched pi runs without the run's credentials.

Until both are solved, the in-container serve is a working runtime and the `in-container-headless` rows keep the headline numbers, exactly as the plan already says.

## 5. Findings that amend the plan

### 5.1 The eval's model provider is a pi package, not part of pi 1.6.0

pi 1.6.0 has no bundled `ollama-cloud` provider; the host lists its 28 ollama-cloud models because the owner's agent home installs the package `npm:pi-ollama-cloud` (0.13.1) and names it in `settings.json` (`packages`). Consequences, verified in the run container:

- `--no-extensions`, a flag of the plan's launch command (§4.3), disables that package too: `pi --no-extensions … --list-models glm-5.4` answers `No models matching "glm-5.4"`.
- An explicit path loads it under `--no-extensions`: `-e /run/home/npm/node_modules/pi-ollama-cloud` makes `ollama-cloud glm-5.4` listable, with or without `packages` in `settings.json`. The launch command of §4.3 gains that `-e` in every arm.
- The package's baked-in model list (22 models) does not contain `glm-5.4`; the live catalog does (30 models at `https://ollama.com/v1/models`, the same from host and container). pi persists the live catalog in `models-store.json` of the agent home (`ollama-cloud.models`, `checkedAt`). A fresh per-run home starts from the baked-in list, and neither `pi update --models` nor a run populated the store in the container. The driver therefore copies the owner's `models-store.json` into the per-run home beside `auth.json` and `models.json`, and records it in `run.json`. The `checkedAt` snapshot (4-hour freshness window) also keeps the model list fixed across a batch instead of following the live catalog.

### 5.2 Amendment to the plan text

- §4.2 "Agent home": the per-run home holds `auth.json`, `models.json`, `models-store.json`, the `npm/node_modules/pi-ollama-cloud` package seeded from the image, and `settings.json`.
- §4.3 launch command: add `-e /run/home/npm/node_modules/pi-ollama-cloud`.
- §4.2 "Orca inside the container" and seam S13: the in-container Orca is the daemon-direct server of §4.3 above, started by the image entrypoint; `orca serve` is not used.

## 6. Deviations and what is left to B0-proper and B4

- No `eval/usefulness/container.py` yet: this is the recipe and its proof. The per-run container driver (mount list in `run.json`, the bwrap fallback, the egress allowlist) is B0/B4 work.
- The image builds from pushed commits on GitHub; a local, unpushed change to mem-core is not in the image until pushed and the `MEM_CORE_REF` pin is moved.
- The image is not hermetic in network terms: the model provider is reached at run time, and pi's catalog refresh would reach pi.dev if the store were missing (it is copied instead). The egress allowlist stays B4 verification; the runs so far are labeled `egress: unrestricted`.
- Electron's libraries are listed in §4.2 for the record only; they are not in the image.
- Rebuild rule: any change to the two recipe files changes the digest and therefore the tag; the smokes were last run on `eval-usefulness:720b3bdc830d`.

## 7. B4 launcher facts (recorded 2026-12-30, `eval/usefulness/launchers/pi.py`)

Two seams the launcher closes and one finding from the first real probe, all measured on `eval-usefulness:720b3bdc830d`:

- **Lemonade from the container.** The container's loopback is its own (`http://127.0.0.1:13305` answers `000`); the host's embedder answers `200` through podman's host-gateway address, `http://host.containers.internal:13305`. The ON run's `mcp.json` therefore carries `DYNACONF_PRESETS__lemonade-embed__BASE_URL=http://host.containers.internal:13305` beside `DYNACONF_ACTIVE_PRESET=lemonade-embed`, written as the preset's exact hyphenated key. The plain upper-case override (`DYNACONF_PRESETS__LEMONADE_EMBED__BASE_URL`) creates a different key and fails pydantic validation of the presets table. Embedder parity is unchanged: the same host Lemonade serves the run.
- **Credential key names in the provider package.** `home/npm/node_modules/pi-ollama-cloud/**` names `OLLAMA_API_KEY`, `apiKey` and `api_key` in its source (16 key-name hits on the first scan). The launcher permits key *names* under that one pinned seed and still fails any credential *value* or token-shaped string anywhere; the three copied files (`auth.json`, `models.json`, `models-store.json`) are the only other permitted paths.
- **The container mount table names the launching user's home.** `mount` inside the run container prints the overlay options `lowerdir=/home/<user>/.local/share/containers/storage/overlay/...` — rootless podman's storage lives under the owner's home, and `/proc/self/mountinfo` carries that path as a string. No owner file is reachable (the run directory is the only bind mount, and the probe agent reached only `/run/**`, `/opt/**` and scratch), but the account name and storage path leak into the transcript. The probe's marker check flags it, so the verdict of that probe run is FAIL and says why. The fix belongs to the host's storage layout, not the image: run podman with a storage root outside `/home` (`--root` / a storage.conf `graphroot` outside the home directory, with the image loaded there), after which the overlay options carry no home path.

The same probe run showed the loci server creating `mem-core.db-shm`, `-wal`, `.migration.lock` and the outbox sidecars beside the frozen copy while B1's fingerprint stayed unchanged (`sha256` equal, `wal_bytes` 0): the launcher allows exactly those files in the store directory and judges writes by the fingerprint alone.
