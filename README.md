# Tracewright — GPU orthogonal autorouter for KiCad

A native KiCad 10 plugin (Rust) that routes a board's nets with a GPU maze search and
negotiated congestion. Orthogonal (Manhattan) routing on up to 8 copper layers (the engine
handles 32), driven by the board's own design rules, with output that is DRC-clean by
construction.

## Using it

1. In KiCad: **Preferences → Plugins → Enable KiCad API** (must be on).
2. Install, then restart the PCB Editor. Pick one:
   * **From the Tracewright repository (one click, with updates).** In the KiCad project
     manager, open **Plugin and Content Manager → Manage…**, add
     `https://github.com/alexraddas/tracewright/releases/latest/download/repository.json`,
     select the *Tracewright* repository, and install **Tracewright GPU Autorouter**. Updates
     then appear in the Plugin and Content Manager.
   * **From a file.** Download `tracewright-<version>-<macos|windows|linux>.zip` from the
     [latest release](https://github.com/alexraddas/tracewright/releases/latest) and use
     **Plugin and Content Manager → Install from File…**. The macOS build is universal
     (Apple Silicon and Intel).
   * **From source** (development): `cargo build --release`, then
     `tools/install_plugin.sh` on macOS / Linux or `tools\install_plugin.ps1` on Windows. They
     copy the binary, manifest and icons to the user plugins folder
     (`Documents/KiCad/10.0/plugins/com.tracewright.router` on macOS and Windows,
     `~/.local/share/kicad/10.0/plugins/...` on Linux). On macOS the script also clears
     Gatekeeper's quarantine flag from a downloaded binary. Remove this copy if you later
     install through the Plugin and Content Manager: KiCad loads the user-folder copy over the
     managed one.
3. Click **Tracewright: Autoroute** in the PCB Editor toolbar. The window shows:
   * **Design rules** per net class (clearance, track width, via size/drill), copper-to-edge,
     hole clearance, hole-to-hole, pre-filled from the board and its `.kicad_pro`.
   * **Layers**: routable on/off, preferred direction (H/V/any), or *plane* for a net
     (inner layers covering most of the board with a zone are detected as planes; their net is
     fanned out to them with vias).
   * **Routing quality**: grid pitch (auto), via cost, bend cost, wrong-way factor, comfort
     margin, minimum neck-down width, 90° or 45° corners, end tracks at pad centres, via-in-pad,
     automatic pad escape (optionally with via-in-pad for blocked pads only), direct plane fanout.
   * **Nets**: keep existing tracks and finish the rest, *force re-route* of connections whose
     existing tracks are narrower than the minimum neck-down (their old copper is deleted in the
     same undo step), delete unused existing vias and dangling tracks, skip / only-route globs.
   * **Engine**: Auto / GPU / CPU, iteration cap, congestion schedule, seed.
4. **Route** shows the routing converge live; **Apply to KiCad** adds all tracks and vias as one
   undo step and refills zones. Settings are remembered per user.

Headless: `tracewright-cli route board.json --svg out.svg [--min-neck 0.15 --force-reroute]`, `tracewright-cli route-live`
(route the board open in KiCad), `tracewright-cli dump`, `tracewright-cli diff a.json b.json`, `tracewright-cli gpu-info`.
See [Headless routing](#headless-routing) for the full workflow.

## Headless routing

`tools/route_board.sh [--strip | --strip-locked] board.kicad_pcb routed.kicad_pcb [route options]`
runs dump → route → apply and stops at the first failing step. Existing tracks and vias are kept
as fixed copper unless `--strip` is given; `--strip` removes the unlocked ones (locked hand
routing stays) and `--strip-locked` removes everything. Do not strip when some nets are left out
of routing (`skip_nets`, `only_nets`): their copper would be gone. The CLI warns about such nets
when their pads end up unconnected, and `--strict` makes that an error. Route options are passed
through; `--out FILE` keeps the route result in `FILE` (by default it is a temporary file). Every step prints its errors to stderr and exits
non-zero (`kicad_dump.py` / `kicad_apply.py`: 1 = error, 2 = bad arguments; the CLI: 1 = error,
2 = `--strict` and something is left unrouted, fails DRC, or a skipped net is unconnected), so do not redirect stderr to
`/dev/null`. `kicad_apply.py` checks that the result belongs to the board (net and layer
indices, layer names) before writing anything, and never leaves a half-written file.

**Net classes come from the KiCad project.** `tracewright-cli route` reads the net classes,
their rules and the net assignments (explicit and pattern) from the `.kicad_pro` next to the
board's `.kicad_pcb` (or the only one next to the board JSON, or `--kicad-pro FILE`). Net-class
values in a `--settings` file are then ignored with a note, so they no longer need to be kept in
two places (`--netclasses-from-settings` restores the old behaviour, `--no-kicad-pro` skips the
project). Settings mistakes (unknown layer or pad names, patterns that match nothing) are
reported as warnings. A settings file only needs the keys it changes; see
[`examples/route_settings.json`](examples/route_settings.json).

| Setting | Default | What it does |
|---|---|---|
| `auto_escape` | `true` | When a pad cannot be reached, its net is retried with escape vias next to the pad (within `escape_radius`, 1 mm), the nets around it ripped up and re-routed after it. Kept only if fewer connections fail; only escape vias the routes use are emitted. |
| `escape_via_in_pad` | `false` | Escape vias may sit inside the blocked pad itself (CLI: `--escape-via-in-pad`). Via-in-pad stays off for every other pad. |
| `remove_dangling` | `true` | Routed copper that dead-ends is removed, so no dangling-track DRC warnings. |
| `remove_unused_existing` | `false` | Existing vias that connect only one layer and existing tracks that dead-end (e.g. hand-placed escape vias the routes did not need, and their stubs) are deleted when applying, and an existing track whose end hangs free past the last copper it touches is replaced by a shortened one (CLI: `--remove-unused-existing`). Nothing is removed that joins two pieces of copper. |
| `direct_fanout` | `true` | Plane nets (a layer with `plane_net`) are fanned out with the shortest legal stub + via per pad (≤ `fanout_max_length`, 2 mm) before signal routing; only pads with no room use the maze-search fanout. Do not put plane nets in `skip_nets`. |
| `layers[].cost` | `1` | Cost multiplier for every track on that layer. |
| `layer_prefs` | `[]` | Per net class (`netclass` glob) and/or net (`nets` glob): preferred `layers` and/or `reference_plane` (the signal layers next to that net's plane); other layers cost `penalty` (4) times more. E.g. `{"netclass": "Clock", "reference_plane": "GND"}` keeps clocks over ground. Packing a large class onto fewer layers makes negotiation work harder: on a dense board expect up to 2–3x the routing time; a lower `penalty` (e.g. 2) trades some of the preference for speed. |
| `topology` | `[]` | Per net (`nets` glob) and/or net class: `"tree"` (Steiner, default), `"star"` (each load its own branch from the root) or `"daisy_chain"` (one chain, no branches); `root` pad (e.g. `"U1.12"`), `max_stub` mm (a tree whose longest stub is longer is re-routed as a daisy chain), `center_entry` (default true: pads are entered at their centre). |
| `seed` | `0` | 0 = canonical net order; other values explore alternative solutions. The same input and seed always give the same output (CLI: `--seed N`). |

Reports: `--net-report` prints per net the total length, vias, longest branch, longest stub,
junctions and length per layer; the same data is in `result.json` (`net_reports`). Each result
carries fingerprints of its input (board + settings; the GPU/CPU choice is left out because both
give identical results) and of its output. `--compare previous.json` (or
`tracewright-cli diff a.json b.json`) says whether the inputs were identical and what changed:
totals and per-net length/via/stub changes. If two runs of the same input ever differ, the diff
shows it directly; please report it with both result files.

## How it works

* **Grid + exact clearance.** Tracks run node-to-node on a grid whose pitch and origin are
  chosen so most pad centres sit on nodes and tracks can pack at exactly minimum spacing
  (whole-nanometre pitch). For each probe class (track or via of a net class) every node is
  pre-classified as free / owned by one net / blocked. Static obstacles (pads from KiCad's own
  polygons, holes, copper text and graphics, keepouts, board edge) are inflated by
  `sqrt(R² + p²/4)`, which makes node checks also cover the segments between nodes; routed copper
  is exact at nodes. An independent geometric DRC re-checks every result.
* **GPU maze search** (`src/search`). State = (layer, node, facing H/V). One min-plus prefix
  scan per row and column line (a 256-thread workgroup each, Hillis–Steele with carry) relaxes
  bends, per-layer direction costs and vias; a via pass connects layer spans. Integer saturating
  costs make the wgpu (Vulkan/DX12/Metal) backend bit-identical to the multithreaded CPU
  fallback. Target selection and the path trace also run on the GPU, so only paths come back.
* **Router** (`src/router.rs`). Steiner growth per net with warm-started searches (star and
  daisy-chain nets: one two-terminal link at a time, each avoiding the net's earlier links);
  plane nets get a direct fanout (shortest legal stub + via per pad, a small local search) and
  the rest fan out in clusters, with vias only where they land inside the plane's actual copper
  (zone fill, so no-pour areas are respected); per-layer and per-class layer costs; graduated neck-down only next to pads the class
  width cannot reach or enter side by side, per pad and only as far as that pad needs
  (0.05 mm steps from just under the class width down to the minimum neck-down); PathFinder negotiation (present + history
  congestion, growing windows for stuck nets); a final hard legalisation pass; own-net via
  hole spacing; an automatic pad-escape pass and a max-stub pass after negotiation (each kept
  only if it loses no connection); segments merged, axis-aligned pad-centre stubs, optional 45°
  mitres — every off-grid addition validated geometrically; dead-end copper pruned
  (`src/cleanup.rs`); per-net reports and fingerprints (`src/report.rs`).
* **KiCad link** (`src/kicad`). A small NNG REQ client (named pipe / Unix socket) speaking the
  KiCad IPC protobuf API; bindings are generated from a descriptor set extracted from kipy
  (`tools/extract_kicad_proto.py`), so no `protoc` is needed.

## Results (KiCad demo boards, all tracks stripped and rerouted, checked with `kicad-cli pcb drc --refill-zones`)

| Board | Layers | Nets | Result | Time (RTX 5080) |
|---|---|---|---|---|
| multichannel_mixer | 2 | 79 | 0 violations; all on-board nets connected (20 nets have parts parked off the board) | 0.8 s |
| kit-dev-coldfire-xilinx | 4 (2 planes) | 209 | 209/209 routed, 0 violations, 0 unconnected | ~16 s |
| RoyalBlue54L-Feather | 8 (6 planes) | 68 | **not solved yet**: ~44 nets stay in conflict around the WLCSP/QFN area | — |

Live test: board read over IPC matches KiCad's own geometry for all 327 pads; routes committed
into the running PCB editor as one undo step and saved; KiCad DRC clean.

## Building

Needs Rust 1.95 or newer (egui/eframe 0.37). CI (`.github/workflows/ci.yml`) builds and runs
`cargo test --lib` on macOS arm64 (Metal, GPU tests required to run), Linux and Windows (no GPU on
those runners, so only the CPU tests run there).

macOS (Apple Silicon): `cargo build --release`; the GPU backend uses Metal. Linux:
`cargo build --release` (needs `libfontconfig1-dev`, `libwayland-dev`, `libxkbcommon-dev`);
the GPU backend uses Vulkan.

Rust (GNU toolchain) on Windows without Visual Studio: `~/.cargo/config.toml` points rustc at
LLVM's dlltool and links with LLD (`lld-as-ld\ld.exe`, a copy of `rust-lld.exe`) because GNU ld
mis-links LLVM import libraries. Then `cargo build --release` and copy `tracewright.exe` to
`dist\`. `cargo test --lib` runs the CPU-vs-Dijkstra, GPU-vs-CPU (distances, pick and trace) and
geometry tests, plus end-to-end scenario tests (`src/scenarios.rs`) that route synthetic
boards on the CPU backend and check DRC, connectivity, dangling copper and each feature's
promise (pad escape, plane fanout, layer preference, topology, repeatability, project net
classes). `python3 -m unittest discover -s tools/tests` tests the KiCad helper scripts' error
handling against a fake `pcbnew`.

Dev tools (KiCad's Python): `tools/kicad_dump.py` (board → JSON), `tools/kicad_apply.py`
(result → .kicad_pcb), `tools/verify_board.ps1` (dump, route, apply, kicad-cli DRC, PNG),
`tools/render_png.py`, `tools/drc_summary.py`.

## Known limitations

* **Toolbar button on Windows not confirmed yet.** In early testing the "Tracewright: Autoroute"
  button did not appear in the KiCad 10.0.8 PCB Editor on Windows. The cause was
  `install_plugin.ps1` writing an absolute `entrypoint`: KiCad 10 skips such actions
  (`common/api/api_plugin.cpp`, "action contains abs path; skipping"). The script and the
  release packages now keep it relative; re-test on Windows.
* Pads outside the board outline are skipped and reported separately ("pads outside the board
  outline skipped"); they are not counted as routing failures.
* macOS: the engine, tests and headless CLI are verified on Apple M4 Pro (Metal):
  kit-dev-coldfire-xilinx routes 209/209 with output byte-identical to the CPU backend. The
  plugin has not yet been launched from KiCad's toolbar on macOS. Throughput is about 3.5× below
  the RTX 5080 (that board takes ~57 s on Metal vs ~37 s on the M4 Pro's CPU backend, all in the
  relaxation kernels, not CPU-GPU round trips), so on Apple Silicon **Engine: CPU** can be
  faster. Linux builds in CI but is untested on a real GPU.
* Through vias only in the router (the engine supports blind/buried spans; not exposed yet).
* Very dense boards with 2 signal layers and fine-pitch parts (RoyalBlue54L) do not converge yet.
* **Auto pitch** starts from the design rules and refines automatically (down to 0.04 mm,
  within the node budget) when some pads have no legal grid node, e.g. 0.5 mm-pitch MSOPs.
* **Force re-route** rips each too-thin track's copper run (same net, stopping at pads) and,
  if a pad then cannot be reached at the minimum neck-down, the nearby runs of other nets too.
  A connection that still cannot be completed keeps its existing copper; the final copper is
  checked for connectivity before anything is reported as routed.
* Net-class widths are used as given: boards whose classes keep KiCad's stock 0.25 mm / 0.8 mm
  values but were designed with smaller sizes need the sizes set in the dialog.
* No diff-pair, length matching or custom DRC rule (`.kicad_dru`) support.
* Star topology: spokes may share copper right at the root pad where they leave it; beyond the
  pad each spoke avoids the others. A pad's net class only comes from the project's explicit
  assignments and wildcard patterns (`*`, `?`, case-insensitive), not KiCad's regex patterns.
* `remove_unused_existing` also deletes locked items it finds unused; it only touches nets that
  are routed in this run.

## Releasing

Bump `version` in `Cargo.toml`, merge to `main`, then tag and push:

```sh
git tag v0.2.0 && git push origin v0.2.0
```

`.github/workflows/release.yml` checks that the tag matches `Cargo.toml`, then:

1. builds macOS (universal, ad-hoc signed), Linux x86_64 (Ubuntu 22.04, for older glibc) and
   Windows x64 (static CRT);
2. packages each platform with `tools/package_pcm.py`;
3. publishes a GitHub Release with the plugin zips, the CLI zips, and the PCM repository
   files (`packages.json`, `repository.json`).

The repository URL above always points at the latest release, so the Plugin and Content
Manager offers the update. Running the workflow by hand (*workflow_dispatch*) builds and
packages without publishing; download the `release` artifact to test a package with
**Install from File…** first.
