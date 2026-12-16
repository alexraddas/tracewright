//! Per-net route reports (length, vias, longest branch and stub), run fingerprints and a
//! comparison of two route results.

use crate::board::{Board, NetId, PadKind};
use crate::drc::{Dsu, Seg, ViaOut};
use crate::geom::{P2, point_seg_dist};
use crate::router::RouteResult;
use crate::settings::Settings;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write;

/// Summary of one net's final copper.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct NetReport {
    pub net: String,
    pub netclass: String,
    /// Requested topology ("tree", "star", "daisy_chain").
    pub topology: String,
    /// Pads of the net (excluding NPTH).
    pub pads: usize,
    /// Total track length (mm), routed and kept existing copper.
    pub length_mm: f64,
    /// Track length per copper layer (mm).
    pub layer_mm: Vec<f64>,
    pub vias: usize,
    /// Longest run of track between two pads / junctions / ends (mm).
    pub longest_branch_mm: f64,
    /// Longest stub (mm): a run from a pad that is a leaf to the junction where it joins the
    /// rest of the net. 0 for a daisy chain.
    pub longest_stub_mm: f64,
    /// Junctions (points where three or more runs meet away from a pad).
    pub junctions: usize,
    pub complete: bool,
    /// Fingerprint of the net's geometry (changes whenever its copper changes).
    pub geometry_hash: String,
}

/// FNV-1a 64-bit hash, as hex.
pub fn fnv_hex(data: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

/// Fingerprint of everything that determines a route: the board and the routing settings
/// (the GPU/CPU choice is left out because both backends give identical results).
pub fn input_hash(board: &Board, settings: &Settings) -> String {
    let mut s = settings.clone();
    s.backend = crate::settings::BackendChoice::Auto;
    fnv_hex(format!("{board:?}\n{s:?}").as_bytes())
}

/// Fingerprint of a route's output geometry.
pub fn output_hash(segs: &[Seg], vias: &[ViaOut], removed_ids: &[String]) -> String {
    let mut t = String::new();
    for s in segs {
        let _ = writeln!(t, "s {} {} {:.6} {:.6} {:.6} {:.6} {:.6}", s.net, s.layer, s.a.x, s.a.y, s.b.x, s.b.y, s.width);
    }
    for v in vias {
        let _ = writeln!(t, "v {} {:.6} {:.6} {:.6} {:.6} {} {}", v.net, v.pos.x, v.pos.y, v.diameter, v.drill, v.from_layer, v.to_layer);
    }
    for id in removed_ids {
        let _ = writeln!(t, "r {id}");
    }
    fnv_hex(t.as_bytes())
}

/// Branch statistics of one net's copper: (longest branch, longest stub, junctions).
/// `segs` are the net's tracks, `vias` its via positions with radius and layer span, `pads` the
/// net's pad indices into `board.pads`.
pub fn branch_stats(board: &Board, segs: &[Seg], vias: &[(P2, f64, usize, usize)], pads: &[usize]) -> (f64, f64, usize) {
    // Tracks that run through a pad join it there: cut them at the pad centre's projection.
    let pad_pts: Vec<(usize, P2)> = pads
        .iter()
        .flat_map(|&pi| {
            let pad = &board.pads[pi];
            pad.shapes.iter().map(move |sh| (sh.layer, pad.pos, &sh.poly))
        })
        .flat_map(|(l, c, poly)| segs.iter().filter(move |s| s.layer == l).filter_map(move |s| {
            let len2 = (s.b - s.a).dot(s.b - s.a);
            if len2 < 1e-18 {
                return None;
            }
            let t = ((c - s.a).dot(s.b - s.a) / len2).clamp(0.0, 1.0);
            let q = s.a + (s.b - s.a) * t;
            poly.contains(q).then_some((l, q))
        }))
        .collect();
    let segs = split_at_tees(segs, &pad_pts);
    // Nodes: segment endpoints (per layer), then one node per via and per pad.
    let key = |l: usize, p: P2| (l, (p.x * 1e4).round() as i64, (p.y * 1e4).round() as i64);
    let mut ids: HashMap<(usize, i64, i64), usize> = HashMap::new();
    let mut pts: Vec<(usize, P2)> = Vec::new();
    let mut ends: Vec<(usize, usize, f64)> = Vec::with_capacity(segs.len());
    for s in &segs {
        let mut id = |l: usize, p: P2| {
            *ids.entry(key(l, p)).or_insert_with(|| {
                pts.push((l, p));
                pts.len() - 1
            })
        };
        let a = id(s.layer, s.a);
        let b = id(s.layer, s.b);
        ends.push((a, b, s.a.dist(s.b)));
    }
    let np = pts.len();
    let via0 = np;
    let pad0 = np + vias.len();
    let mut dsu = Dsu::new(pad0 + pads.len());
    for (vi, &(c, r, l0, l1)) in vias.iter().enumerate() {
        for (i, &(l, p)) in pts.iter().enumerate() {
            if l >= l0 && l <= l1 && p.dist(c) <= r + 1e-6 {
                dsu.union(i, via0 + vi);
            }
        }
    }
    for (k, &pi) in pads.iter().enumerate() {
        let pad = &board.pads[pi];
        for (i, &(l, p)) in pts.iter().enumerate() {
            if pad.shape_on(l).is_some_and(|poly| poly.dist(p) <= 1e-4) {
                dsu.union(i, pad0 + k);
            }
        }
        // A pad drilled through all layers sits on every layer of any via at its centre.
        for (vi, &(c, r, _, _)) in vias.iter().enumerate() {
            if pad.shapes.iter().any(|s| s.poly.dist(c) <= r) {
                dsu.union(via0 + vi, pad0 + k);
            }
        }
    }
    let n = pad0 + pads.len();
    let root: Vec<usize> = (0..n).map(|i| dsu.find(i)).collect();
    let mut terminal = vec![false; n];
    for k in 0..pads.len() {
        terminal[root[pad0 + k]] = true;
    }
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n]; // (other node, edge index)
    for (ei, &(a, b, _)) in ends.iter().enumerate() {
        let (ra, rb) = (root[a], root[b]);
        if ra != rb {
            adj[ra].push((rb, ei));
            adj[rb].push((ra, ei));
        }
    }
    let deg = |v: usize| adj[v].len();
    let stop = |v: usize| terminal[v] || deg(v) != 2;
    let junctions = (0..n).filter(|&v| root[v] == v && !terminal[v] && deg(v) >= 3).count();
    let mut used = vec![false; ends.len()];
    let (mut longest, mut stub) = (0.0f64, 0.0f64);
    for v in 0..n {
        if root[v] != v || !stop(v) {
            continue;
        }
        for k in 0..adj[v].len() {
            let (mut cur, ei) = adj[v][k];
            if used[ei] {
                continue;
            }
            used[ei] = true;
            let mut len = ends[ei].2;
            let mut prev_edge = ei;
            let mut guard = 0;
            while !stop(cur) && guard <= ends.len() {
                guard += 1;
                let Some(&(next, e2)) = adj[cur].iter().find(|&&(_, e)| e != prev_edge && !used[e]) else { break };
                used[e2] = true;
                len += ends[e2].2;
                prev_edge = e2;
                cur = next;
            }
            longest = longest.max(len);
            // A leaf pad joining at a junction is a stub.
            let leaf = |x: usize| terminal[x] && deg(x) == 1;
            if (leaf(v) && deg(cur) >= 3) || (leaf(cur) && deg(v) >= 3) {
                stub = stub.max(len);
            }
        }
    }
    (longest, stub, junctions)
}

/// Split segments where another segment's end (or an `extra` point) touches their interior
/// (T-junctions), so every connection point is a segment end.
fn split_at_tees(segs: &[Seg], extra: &[(usize, P2)]) -> Vec<Seg> {
    let mut out = Vec::with_capacity(segs.len());
    for (i, s) in segs.iter().enumerate() {
        let len = s.a.dist(s.b);
        let mut cuts: Vec<f64> = Vec::new();
        if len > 1e-9 {
            let others = segs.iter().enumerate().filter(|&(j, o)| i != j && o.layer == s.layer).flat_map(|(_, o)| [o.a, o.b]);
            let pts = extra.iter().filter(|e| e.0 == s.layer).map(|e| e.1);
            for q in others.chain(pts) {
                {
                    if point_seg_dist(q, s.a, s.b) < 1e-4 {
                        let t = (q - s.a).dot(s.b - s.a) / (len * len);
                        if t * len > 1e-4 && (1.0 - t) * len > 1e-4 {
                            cuts.push(t);
                        }
                    }
                }
            }
        }
        cuts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        cuts.dedup_by(|a, b| (*a - *b).abs() * len < 1e-4);
        let mut from = s.a;
        for t in cuts {
            let p = s.a + (s.b - s.a) * t;
            out.push(Seg { a: from, b: p, ..s.clone() });
            from = p;
        }
        out.push(Seg { a: from, b: s.b, ..s.clone() });
    }
    out
}

/// Reports for every routed or selected net with pads to connect, from the final copper
/// (`board` is the board as it will be after applying, i.e. with `removed_ids` taken out).
pub fn net_reports(board: &Board, settings: &Settings, segs: &[Seg], vias: &[ViaOut], incomplete: &[String]) -> Vec<NetReport> {
    let nl = board.layers.len();
    let pads_by_net = board.pads_by_net();
    let mut seg_by: HashMap<NetId, Vec<Seg>> = HashMap::new();
    for s in segs {
        seg_by.entry(s.net).or_default().push(s.clone());
    }
    if settings.keep_existing {
        for t in &board.tracks {
            seg_by.entry(t.net).or_default().push(Seg { net: t.net, layer: t.layer, a: t.a, b: t.b, width: t.width });
        }
    }
    let mut via_by: HashMap<NetId, Vec<(P2, f64, usize, usize)>> = HashMap::new();
    for v in vias {
        via_by.entry(v.net).or_default().push((v.pos, v.diameter / 2.0, v.from_layer, v.to_layer));
    }
    if settings.keep_existing {
        for v in &board.vias {
            via_by.entry(v.net).or_default().push((v.pos, v.diameter / 2.0, v.from_layer, v.to_layer));
        }
    }
    let mut out = Vec::new();
    for (net, pads) in pads_by_net.iter().enumerate() {
        let net = net as NetId;
        let name = board.net_name(net);
        if net == 0 || pads.len() < 2 && !seg_by.contains_key(&net) || !settings.net_selected(name) {
            continue;
        }
        let ss = seg_by.get(&net).cloned().unwrap_or_default();
        let vs = via_by.get(&net).cloned().unwrap_or_default();
        if ss.is_empty() && vs.is_empty() && pads.len() < 2 {
            continue;
        }
        let mut layer_mm = vec![0.0; nl];
        for s in &ss {
            if s.layer < nl {
                layer_mm[s.layer] += s.a.dist(s.b);
            }
        }
        let (longest, stub, junctions) = branch_stats(board, &ss, &vs, pads);
        let mut g = String::new();
        let mut lines: Vec<String> = ss.iter().map(|s| format!("{} {:.5} {:.5} {:.5} {:.5} {:.5}", s.layer, s.a.x, s.a.y, s.b.x, s.b.y, s.width)).collect();
        lines.extend(vs.iter().map(|v| format!("v {:.5} {:.5} {:.5} {} {}", v.0.x, v.0.y, v.1, v.2, v.3)));
        lines.sort();
        for l in lines {
            g.push_str(&l);
            g.push('\n');
        }
        let ci = board.nets.get(net as usize).map(|n| n.netclass).unwrap_or(0);
        out.push(NetReport {
            net: name.to_string(),
            netclass: board.netclasses.get(ci).map(|c| c.name.clone()).unwrap_or_default(),
            topology: settings.topology_for(board, net).map(|r| r.topology).unwrap_or_default().name().to_string(),
            pads: pads.iter().filter(|&&p| board.pads[p].kind != PadKind::Npth).count(),
            length_mm: layer_mm.iter().sum(),
            layer_mm,
            vias: vs.len(),
            longest_branch_mm: longest,
            longest_stub_mm: stub,
            junctions,
            complete: !incomplete.iter().any(|n| n == name),
            geometry_hash: fnv_hex(g.as_bytes()),
        });
    }
    out
}

/// Human-readable per-net table.
pub fn format_net_reports(reports: &[NetReport], layer_names: &[String]) -> String {
    let mut t = String::new();
    let _ = writeln!(t, "{:<24} {:<10} {:<11} {:>4} {:>9} {:>5} {:>9} {:>8}  per layer (mm)", "net", "class", "topology", "pads", "length", "vias", "branch", "stub");
    for r in reports {
        let per: Vec<String> = r.layer_mm.iter().enumerate().filter(|(_, m)| **m > 0.0).map(|(l, m)| format!("{} {:.1}", layer_names.get(l).map(|s| s.as_str()).unwrap_or("?"), m)).collect();
        let _ = writeln!(
            t,
            "{:<24} {:<10} {:<11} {:>4} {:>9.2} {:>5} {:>9.2} {:>8.2}  {}{}",
            r.net,
            r.netclass,
            r.topology,
            r.pads,
            r.length_mm,
            r.vias,
            r.longest_branch_mm,
            r.longest_stub_mm,
            per.join(", "),
            if r.complete { "" } else { "  [INCOMPLETE]" }
        );
    }
    t
}

/// Totals of a result for comparisons.
fn totals(r: &RouteResult) -> (f64, usize, usize, usize, usize) {
    (r.stats.wirelength_mm, r.vias.len(), r.segs.len(), r.stats.connections_failed, r.incomplete_nets.len())
}

/// What changed between two route results of (normally) the same board.
pub fn diff_results(a: &RouteResult, b: &RouteResult) -> String {
    let mut t = String::new();
    match (a.input_hash.is_empty() || b.input_hash.is_empty(), a.input_hash == b.input_hash) {
        (true, _) => {
            let _ = writeln!(t, "input: unknown (a result has no input fingerprint; re-route with this version to compare inputs)");
        }
        (false, true) => {
            let _ = writeln!(t, "input: identical (fingerprint {})", a.input_hash);
        }
        (false, false) => {
            let _ = writeln!(t, "input: DIFFERENT (fingerprints {} vs {}): board or settings changed between the runs", a.input_hash, b.input_hash);
        }
    }
    if a.seed != b.seed {
        let _ = writeln!(t, "seed: {} -> {}", a.seed, b.seed);
    }
    let same_out = !a.output_hash.is_empty() && a.output_hash == b.output_hash;
    let (la, va, sa, fa, ia) = totals(a);
    let (lb, vb, sb, fb, ib) = totals(b);
    let _ = writeln!(t, "output: {}", if same_out { "identical" } else { "different" });
    let _ = writeln!(t, "track length: {la:.2} -> {lb:.2} mm ({:+.2})", lb - la);
    let _ = writeln!(t, "vias: {va} -> {vb} ({:+})", vb as i64 - va as i64);
    let _ = writeln!(t, "segments: {sa} -> {sb} ({:+})", sb as i64 - sa as i64);
    let _ = writeln!(t, "failed connections: {fa} -> {fb}; incomplete nets: {ia} -> {ib}");
    let ra: HashMap<&str, &NetReport> = a.net_reports.iter().map(|r| (r.net.as_str(), r)).collect();
    let rb: HashMap<&str, &NetReport> = b.net_reports.iter().map(|r| (r.net.as_str(), r)).collect();
    let mut names: Vec<&str> = ra.keys().chain(rb.keys()).copied().collect();
    names.sort_unstable();
    names.dedup();
    let mut changed: Vec<(f64, String)> = Vec::new();
    let mut unchanged = 0usize;
    for n in &names {
        match (ra.get(n), rb.get(n)) {
            (Some(x), Some(y)) => {
                if x.geometry_hash == y.geometry_hash {
                    unchanged += 1;
                    continue;
                }
                let mut line = format!("  {n}: length {:.2} -> {:.2} ({:+.2}), vias {} -> {}", x.length_mm, y.length_mm, y.length_mm - x.length_mm, x.vias, y.vias);
                if (x.longest_stub_mm - y.longest_stub_mm).abs() > 1e-6 {
                    let _ = write!(line, ", longest stub {:.2} -> {:.2}", x.longest_stub_mm, y.longest_stub_mm);
                }
                if x.complete != y.complete {
                    line.push_str(if y.complete { ", now COMPLETE" } else { ", now INCOMPLETE" });
                }
                changed.push(((y.length_mm - x.length_mm).abs() + if x.complete != y.complete { 1e9 } else { 0.0 }, line));
            }
            (Some(_), None) => changed.push((1e12, format!("  {n}: only in the first result"))),
            (None, Some(_)) => changed.push((1e12, format!("  {n}: only in the second result"))),
            (None, None) => {}
        }
    }
    if ra.is_empty() && rb.is_empty() {
        let _ = writeln!(t, "(no per-net reports in these results)");
        return t;
    }
    let _ = writeln!(t, "nets changed: {} ({} unchanged)", changed.len(), unchanged);
    changed.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap().then(x.1.cmp(&y.1)));
    for (_, l) in changed.iter().take(25) {
        let _ = writeln!(t, "{l}");
    }
    if changed.len() > 25 {
        let _ = writeln!(t, "  ... and {} more", changed.len() - 25);
    }
    t
}

/// Nets left out of routing (`skip_nets` / `only_nets`) whose pads the board's copper does not
/// join, with the number of separate pad groups and whether the net has no track or via at all
/// (as after a stripped dump). `board` is the board as it will be after applying. Filled zones
/// of a net connect everything of that net that lands in them, plane layer or not, so pads joined
/// only through a plane count as connected.
pub fn disconnected_unrouted_nets(board: &Board, settings: &Settings, segs: &[Seg], vias: &[ViaOut]) -> Vec<(String, usize, bool)> {
    let mut zl: Vec<(usize, NetId)> = board.zones.iter().filter(|z| z.net != 0).flat_map(|z| z.layers.iter().map(move |&l| (l, z.net))).collect();
    zl.extend(settings.layers.iter().enumerate().filter_map(|(l, c)| c.plane_net.as_ref().and_then(|n| board.net_by_name(n)).map(|n| (l, n))));
    zl.sort_unstable();
    zl.dedup();
    let polys = crate::drc::plane_polys(board, &zl);
    let items = crate::drc::collect_items(board, settings, segs, vias, true);
    let mut dsu = crate::drc::copper_components(&items, &zl, &polys);
    let mut roots: HashMap<NetId, Vec<usize>> = HashMap::new();
    for (i, it) in items.iter().enumerate() {
        if it.kind == crate::drc::ItemKind::Pad && it.net != 0 && !settings.net_selected(board.net_name(it.net)) {
            roots.entry(it.net).or_default().push(dsu.find(i));
        }
    }
    let mut v: Vec<(String, usize, bool)> = roots
        .into_iter()
        .filter_map(|(n, mut r)| {
            r.sort_unstable();
            r.dedup();
            let bare = !board.tracks.iter().any(|t| t.net == n) && !board.vias.iter().any(|x| x.net == n);
            (r.len() > 1).then(|| (board.net_name(n).to_string(), r.len(), bare))
        })
        .collect();
    v.sort();
    v
}
