//! Headless command-line front end: route board JSON files, benchmark, inspect the GPU.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use tracewright::board::Board;
use tracewright::router::RouteResult;
use tracewright::settings::{BackendChoice, Settings};

#[derive(Parser)]
#[command(name = "tracewright-cli", version, about = "GPU-accelerated orthogonal PCB autorouter")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Route a board JSON (from tools/kicad_dump.py or `dump`).
    Route {
        board: PathBuf,
        /// Settings JSON (defaults derived from the board when omitted).
        #[arg(long)]
        settings: Option<PathBuf>,
        #[arg(long, default_value = "result.json")]
        out: PathBuf,
        #[arg(long)]
        svg: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "auto")]
        backend: Backend,
        /// Override the grid pitch (mm).
        #[arg(long)]
        pitch: Option<f64>,
        /// Write the effective settings used.
        #[arg(long)]
        dump_settings: Option<PathBuf>,
        /// Never neck down narrower than this (mm).
        #[arg(long)]
        min_neck: Option<f64>,
        /// Rip up and re-route nets whose existing tracks are narrower than --min-neck.
        #[arg(long)]
        force_reroute: bool,
        /// KiCad project file to take net classes from (default: the .kicad_pro next to the
        /// board's .kicad_pcb, or the only one next to the board JSON).
        #[arg(long)]
        kicad_pro: Option<PathBuf>,
        /// Do not read net classes from a .kicad_pro.
        #[arg(long)]
        no_kicad_pro: bool,
        /// Keep the net-class values saved in --settings even when a project file is found.
        #[arg(long)]
        netclasses_from_settings: bool,
        /// 0 = canonical order; other values explore alternative solutions reproducibly.
        #[arg(long)]
        seed: Option<u64>,
        /// Allow escape vias inside blocked pads (via-in-pad) for the automatic pad escape.
        #[arg(long)]
        escape_via_in_pad: bool,
        /// Delete existing vias/tracks left unused or dangling (e.g. hand-placed escape vias).
        #[arg(long)]
        remove_unused_existing: bool,
        /// Print the per-net report (length, vias, longest branch and stub, per-layer length).
        #[arg(long)]
        net_report: bool,
        /// Compare with an earlier result.json and print what changed.
        #[arg(long)]
        compare: Option<PathBuf>,
        /// Exit with status 2 if any connection is left unrouted, DRC finds a violation, or a net
        /// left out of routing (skip_nets / only_nets) is not connected.
        #[arg(long)]
        strict: bool,
    },
    /// Compare two result JSON files: input fingerprints, totals and per-net changes.
    Diff { a: PathBuf, b: PathBuf },
    /// Show the GPU adapter the router would use.
    GpuInfo,
    /// Connect to a running KiCad (IPC API) and dump the open board to JSON.
    Dump { out: PathBuf },
    /// Low-level check of the NNG transport against an NNG REP echo server.
    #[command(hide = true)]
    NngTest { url: String, msg: String },
    /// Print the running KiCad's version over the IPC API.
    Ping,
    /// Save the board open in KiCad.
    Save,
    /// Connect to a running KiCad and route the open board, committing the result.
    RouteLive {
        #[arg(long)]
        settings: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "auto")]
        backend: Backend,
        /// Route and report without changing the board.
        #[arg(long)]
        dry_run: bool,
        /// Save the board in KiCad after committing.
        #[arg(long)]
        save: bool,
        /// Keep the net-class values saved in --settings instead of the board's.
        #[arg(long)]
        netclasses_from_settings: bool,
    },
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Backend {
    Auto,
    Gpu,
    Cpu,
}

impl From<Backend> for BackendChoice {
    fn from(b: Backend) -> Self {
        match b {
            Backend::Auto => BackendChoice::Auto,
            Backend::Gpu => BackendChoice::Gpu,
            Backend::Cpu => BackendChoice::Cpu,
        }
    }
}

/// Settings for a board: the settings file reconciled with the board, or defaults derived from
/// it. With `adopt`, the board's net classes (the KiCad project's) replace the file's.
fn load_settings(board: &Board, path: &Option<PathBuf>, adopt: bool) -> Result<Settings> {
    let mut s = match path {
        Some(p) => {
            let text = std::fs::read_to_string(p).with_context(|| format!("cannot read settings file {}", p.display()))?;
            serde_json::from_str::<Settings>(&text).with_context(|| format!("settings file {} is not valid tracewright settings JSON", p.display()))?
        }
        None => Settings::from_board(board),
    };
    if path.is_some() {
        s.reconcile(board);
        if adopt {
            for m in s.adopt_board_netclasses(board) {
                eprintln!("note: {m}");
            }
        }
    }
    for w in s.check(board) {
        eprintln!("warning: {w}");
    }
    Ok(s)
}

fn load_board(path: &PathBuf) -> Result<Board> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read board file {}", path.display()))?;
    let mut b: Board = serde_json::from_str(&text).with_context(|| format!("board file {} is not a valid board JSON (make it with tools/kicad_dump.py or `tracewright-cli dump`)", path.display()))?;
    b.normalize();
    if b.layers.is_empty() {
        anyhow::bail!("board file {} has no copper layers", path.display());
    }
    Ok(b)
}

fn load_result(path: &PathBuf) -> Result<RouteResult> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read result file {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("{} is not a tracewright result JSON", path.display()))
}

fn run_route(board: &Board, settings: &Settings) -> Result<tracewright::router::RouteResult> {
    let mut backend = tracewright::search::make_backend(settings.backend);
    eprintln!("backend: {}", backend.name());
    let cancel = AtomicBool::new(false);
    let mut last = std::time::Instant::now();
    let res = tracewright::router::route_board(board, settings, backend.as_mut(), &cancel, &mut |p| {
        if p.iteration <= 1 || last.elapsed().as_secs_f64() > 0.5 || p.conflicts == 0 {
            eprintln!("[{}] {}", p.phase, p.message);
            last = std::time::Instant::now();
        }
    })?;
    Ok(res)
}

fn report(res: &tracewright::router::RouteResult) {
    let s = &res.stats;
    for l in &res.log {
        eprintln!("  {l}");
    }
    eprintln!(
        "routed {}/{} nets ({} of {} connections failed, {} skipped: pads off the board), {} segments, {} vias, {:.1} mm, {} iterations, {} searches in {} batches, {:.2}s",
        s.nets_complete,
        s.nets_total,
        s.connections_failed,
        s.connections_total,
        s.connections_offboard,
        res.segs.len(),
        s.vias,
        s.wirelength_mm,
        s.iterations,
        s.searches,
        s.batches,
        s.seconds
    );
    eprintln!(
        "time: build {:.2}s, relax {:.2}s, readback {:.2}s, trace {:.2}s; {:.1} M nodes searched",
        s.t_build, s.t_relax, s.t_read, s.t_trace, s.nodes_searched as f64 / 1e6
    );
    if !res.incomplete_nets.is_empty() {
        eprintln!("could not route: {}", res.incomplete_nets.join(", "));
    }
    if !res.offboard_pads.is_empty() {
        eprintln!("skipped {} pads outside the board outline: {}", res.offboard_pads.len(), res.offboard_pads.join(", "));
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Route {
            board,
            settings,
            out,
            svg,
            backend,
            pitch,
            dump_settings,
            min_neck,
            force_reroute,
            kicad_pro,
            no_kicad_pro,
            netclasses_from_settings,
            seed,
            escape_via_in_pad,
            remove_unused_existing,
            net_report,
            compare,
            strict,
        } => {
            let board_path = board;
            let mut b = load_board(&board_path)?;
            // Net classes: the KiCad project is the single source of truth when it can be found.
            let pro = match (no_kicad_pro, kicad_pro) {
                (true, _) => None,
                (false, Some(p)) => {
                    if !p.is_file() {
                        anyhow::bail!("--kicad-pro {}: no such file", p.display());
                    }
                    Some(p)
                }
                (false, None) => tracewright::project::find_project(&board_path, &b),
            };
            if let Some(p) = &pro {
                let pnc = tracewright::project::read_netclasses(p)?;
                eprintln!("net classes: {} ({} classes)", p.display(), pnc.classes.len());
                for m in tracewright::project::apply_netclasses(&mut b, &pnc) {
                    eprintln!("note: {m}");
                }
            }
            let prev = compare.as_ref().map(load_result).transpose()?;
            let mut s = load_settings(&b, &settings, pro.is_some() && !netclasses_from_settings)?;
            s.backend = backend.into();
            if let Some(x) = seed {
                s.seed = x;
            }
            if escape_via_in_pad {
                s.escape_via_in_pad = true;
            }
            if remove_unused_existing {
                s.remove_unused_existing = true;
            }
            if let Some(p) = pitch {
                s.grid_pitch = p;
            }
            if let Some(w) = min_neck {
                s.min_neck_width = w;
            }
            if force_reroute {
                s.force_reroute = true;
            }
            if let Some(p) = dump_settings {
                std::fs::write(&p, serde_json::to_string_pretty(&s)?).with_context(|| format!("cannot write {}", p.display()))?;
            }
            let res = run_route(&b, &s)?;
            report(&res);
            if net_report {
                eprint!("{}", tracewright::report::format_net_reports(&res.net_reports, &b.layers));
            }
            if !res.rerouted_nets.is_empty() {
                eprintln!("force re-route: {} net(s) ripped up ({} existing items to delete): {}", res.rerouted_nets.len(), res.removed_ids.len(), res.rerouted_nets.join(", "));
            }
            let b = tracewright::router::board_after(&b, &res);
            let viol = tracewright::drc::check_clearance(&b, &s, &res.segs, &res.vias, 1e-6);
            eprintln!("geometric DRC: {} clearance violations", viol.len());
            for v in viol.iter().take(10) {
                eprintln!("  {} nets {}/{} layer {} at ({:.3},{:.3}): {:.4} < {:.4}", v.kind, b.net_name(v.net_a), b.net_name(v.net_b), v.layer, v.at.x, v.at.y, v.actual, v.required);
            }
            std::fs::write(&out, serde_json::to_string(&res)?).with_context(|| format!("cannot write {}", out.display()))?;
            if let Some(p) = svg {
                std::fs::write(&p, tracewright::render::svg(&b, &res.segs, &res.vias)).with_context(|| format!("cannot write {}", p.display()))?;
            }
            eprintln!("fingerprints: input {}, output {} (seed {})", res.input_hash, res.output_hash, res.seed);
            // Nets that were not routed (skip_nets / only_nets) but are not connected either, e.g.
            // because the dump was made with --strip.
            let open = tracewright::report::disconnected_unrouted_nets(&b, &s, &res.segs, &res.vias);
            if !open.is_empty() {
                let list: Vec<String> = open.iter().take(10).map(|(n, g, _)| format!("{n} ({g} pad groups)")).collect();
                let bare = open.iter().filter(|o| o.2).count();
                eprintln!(
                    "warning: {} net(s) left out of routing are not connected: {}{}{}",
                    open.len(),
                    list.join(", "),
                    if open.len() > 10 { ", ..." } else { "" },
                    if bare > 0 { format!(" ({bare} of them have no tracks or vias at all: was the board dumped with --strip? stripping removes their copper)") } else { String::new() }
                );
            }
            if let Some(prev) = prev {
                eprint!("compared with {}:\n{}", compare.as_ref().unwrap().display(), tracewright::report::diff_results(&prev, &res));
            }
            if strict && (!res.incomplete_nets.is_empty() || !viol.is_empty() || !open.is_empty()) {
                eprintln!(
                    "error: {} incomplete net(s), {} DRC violation(s), {} unconnected skipped net(s) (--strict)",
                    res.incomplete_nets.len(),
                    viol.len(),
                    open.len()
                );
                std::process::exit(2);
            }
        }
        Cmd::Diff { a, b } => {
            let (ra, rb) = (load_result(&a)?, load_result(&b)?);
            print!("{}", tracewright::report::diff_results(&ra, &rb));
        }
        Cmd::NngTest { url, msg } => {
            let mut s = tracewright::kicad::nng::ReqSocket::connect(&url)?;
            for i in 0..3 {
                let r = s.request(format!("{msg}{i}").as_bytes())?;
                println!("{}", String::from_utf8_lossy(&r));
            }
        }
        Cmd::Ping => {
            let mut k = tracewright::kicad::Kicad::connect("tracewright-cli")?;
            println!("KiCad {}", k.version()?);
        }
        Cmd::Save => {
            let mut k = tracewright::kicad::Kicad::connect("tracewright-cli")?;
            let (_, ctx) = k.read_board()?;
            k.save(&ctx)?;
            eprintln!("saved");
        }
        Cmd::GpuInfo => match tracewright::search::gpu::GpuBackend::new() {
            Ok(g) => println!("{}", g.adapter_name()),
            Err(e) => println!("no usable GPU: {e:#}"),
        },
        Cmd::Dump { out } => {
            let mut k = tracewright::kicad::Kicad::connect("tracewright-cli")?;
            let (b, _) = k.read_board()?;
            std::fs::write(&out, serde_json::to_string(&b)?)?;
            eprintln!("{}: {} layers, {} nets, {} pads", out.display(), b.layers.len(), b.nets.len(), b.pads.len());
        }
        Cmd::RouteLive { settings, backend, dry_run, save, netclasses_from_settings } => {
            let mut k = tracewright::kicad::Kicad::connect("tracewright-cli")?;
            let (b, ctx) = k.read_board()?;
            let mut s = load_settings(&b, &settings, !netclasses_from_settings)?;
            s.backend = backend.into();
            let res = run_route(&b, &s)?;
            report(&res);
            if !dry_run {
                k.commit_routes(&b, &ctx, &res, true)?;
                eprintln!("committed to KiCad (one undo step)");
                if save {
                    k.save(&ctx)?;
                    eprintln!("saved");
                }
            }
        }
    }
    Ok(())
}
