//! End-to-end scenario tests on synthetic boards (CPU backend). Each scenario routes a small
//! board that reproduces one situation from issue #6 and checks the output geometrically:
//! clearance DRC, connectivity, dangling copper and the feature's own promise.

use crate::board::{Board, NetId};
use crate::cleanup::prune;
use crate::drc::{Seg, ViaOut};
use crate::geom::P2;
use crate::report::{branch_stats, diff_results};
use crate::settings::{LayerDir, LayerPref, Topology, TopologyRule};
use crate::testkit::*;

const F: usize = 0;

// ---------------------------------------------------------------------------------------------
// Baseline: the harness itself.
// ---------------------------------------------------------------------------------------------

fn two_layer_basic() -> Board {
    let mut k = Kit::new(20.0, 15.0, &["F.Cu", "B.Cu"]);
    let a = k.net("A");
    let b = k.net("B");
    let c = k.net("C");
    k.smd("U1.1", a, 3.0, 3.0, 1.0, 0.6, F);
    k.smd("U2.1", a, 16.0, 11.0, 1.0, 0.6, F);
    k.smd("U1.2", b, 3.0, 11.0, 1.0, 0.6, F);
    k.smd("U2.2", b, 16.0, 3.0, 1.0, 0.6, F);
    k.smd("U3.1", c, 10.0, 2.0, 0.6, 1.0, F);
    k.smd("U3.2", c, 10.0, 13.0, 0.6, 1.0, F);
    k.pth("J1.1", c, 5.0, 7.5, 1.6, 0.9);
    k.finish()
}

#[test]
fn baseline_routes_clean_and_reports() {
    let b = two_layer_basic();
    let s = settings_for(&b);
    let r = route(&b, &s);
    assert_clean(&b, &s, &r);
    assert_eq!(r.stats.nets_complete, 3);
    assert_eq!(r.net_reports.len(), 3);
    for n in ["A", "B", "C"] {
        let rep = report(&r, n);
        assert!(rep.complete && rep.length_mm > 5.0, "{rep:?}");
        assert!((rep.layer_mm.iter().sum::<f64>() - rep.length_mm).abs() < 1e-9);
    }
    // The report totals agree with the result.
    let total: f64 = r.net_reports.iter().map(|x| x.length_mm).sum();
    assert!((total - r.stats.wirelength_mm).abs() < 1e-6, "{total} vs {}", r.stats.wirelength_mm);
    assert_eq!(r.input_hash.len(), 16);
    assert_eq!(r.output_hash.len(), 16);
}

// ---------------------------------------------------------------------------------------------
// Item 1: automatic pad escape, unused-via and dangling-stub cleanup.
// ---------------------------------------------------------------------------------------------

/// Net A's pad A1 (F.Cu) sits inside a closed ring of net X copper on F.Cu, so the only way out
/// is a via; the ring is so tight that any via inside it overlaps the pad (via-in-pad).
fn boxed_pad() -> (Board, NetId) {
    let mut k = Kit::new(24.0, 20.0, &["F.Cu", "B.Cu"]);
    let a = k.net("A");
    let x = k.net("X");
    k.smd("U1.1", a, 10.0, 10.0, 1.0, 1.0, F);
    k.ring("ring", x, F, 10.0, 10.0, 1.2, 0.25);
    k.smd("U2.1", a, 19.0, 10.0, 1.0, 1.0, 1); // on B.Cu
    k.smd("X1", x, 3.0, 3.0, 1.0, 1.0, F);
    k.smd("X2", x, 3.0, 17.0, 1.0, 1.0, F);
    (k.finish(), a)
}

#[test]
fn escape_needs_permission_for_via_in_pad() {
    let (b, _) = boxed_pad();
    let mut s = settings_for(&b);
    s.auto_escape = false;
    let r = route(&b, &s);
    assert_eq!(r.incomplete_nets, vec!["A".to_string()], "without escape the boxed pad cannot be left");
    assert!(violations(&b, &s, &r).is_empty());
}

#[test]
fn escape_via_in_pad_frees_a_boxed_pad() {
    let (b, a) = boxed_pad();
    let mut s = settings_for(&b);
    s.escape_via_in_pad = true;
    let r = route(&b, &s);
    assert_clean(&b, &s, &r);
    let vias: Vec<&ViaOut> = net_vias(&r, a).collect();
    assert!(!vias.is_empty(), "the escape needs a via");
    // The escape via is inside the ring (in or at the pad), and only used vias are emitted.
    let pad = &b.pads[0];
    assert!(vias.iter().any(|v| (v.pos.x - pad.pos.x).abs() < 1.0 && (v.pos.y - pad.pos.y).abs() < 1.0), "{vias:?}");
    // Only vias the route uses are emitted: each one carries track (or a pad) on both layers.
    for v in &vias {
        for layer in 0..2 {
            let touches = net_segs(&r, a).any(|s| s.layer == layer && (s.a.dist(v.pos) < 1e-6 || s.b.dist(v.pos) < 1e-6 || crate::geom::point_seg_dist(v.pos, s.a, s.b) < 1e-6))
                || b.pads.iter().any(|p| p.net == a && p.shape_on(layer).is_some_and(|poly| poly.dist(v.pos) < v.diameter / 2.0));
            assert!(touches, "via at {:?} unused on layer {layer}", v.pos);
        }
    }
    assert_eq!(r.stats.escaped_connections, 1);
    assert!(r.stats.escape_vias >= 1);
    assert!(r.log.iter().any(|l| l.starts_with("auto escape: recovered")), "{:?}", r.log);
    // Via-in-pad stays off for every other net.
    assert!(!s.allow_via_in_pad);
}

#[test]
fn escape_that_cannot_help_changes_nothing() {
    let (b, _) = boxed_pad();
    let mut off = settings_for(&b);
    off.auto_escape = false;
    let on = settings_for(&b); // auto escape on, but via-in-pad not allowed: no way out
    let r0 = route(&b, &off);
    let r1 = route(&b, &on);
    assert_eq!(r0.segs, r1.segs, "a failed escape attempt must restore the original routes");
    assert_eq!(r0.vias, r1.vias);
    assert_eq!(r1.incomplete_nets, vec!["A".to_string()]);
    assert!(r1.log.iter().any(|l| l.starts_with("auto escape: no improvement")), "{:?}", r1.log);
    assert!(violations(&b, &on, &r1).is_empty());
}

/// A hand-placed escape (stub + via, like the issue's workaround) next to a pad that the router
/// can reach directly: the via ends up touching one layer only and is removed on request,
/// together with the stub if that dead-ends, without breaking the net.
fn preplaced_escape() -> (Board, NetId) {
    let mut k = Kit::new(20.0, 10.0, &["F.Cu", "B.Cu"]);
    let a = k.net("A");
    k.smd("U1.1", a, 5.0, 5.0, 1.0, 1.0, F);
    k.track("stub", a, F, (5.0, 5.0), (5.0, 7.0), 0.25);
    k.via("esc", a, (5.0, 7.0), 0.6, 0.3);
    k.smd("U2.1", a, 15.0, 5.0, 1.0, 1.0, F);
    (k.finish(), a)
}

#[test]
fn unused_existing_escape_via_is_removed_on_request() {
    let (b, _) = preplaced_escape();
    let mut s = settings_for(&b);
    let keep = route(&b, &s);
    assert!(keep.removed_ids.is_empty(), "existing copper is kept unless asked");
    s.remove_unused_existing = true;
    let r = route(&b, &s);
    assert!(r.removed_ids.contains(&"esc".to_string()), "unused escape via: {:?}\n{}", r.removed_ids, r.log.join("\n"));
    assert_eq!(r.stats.pruned_existing, r.removed_ids.len());
    assert_clean(&b, &s, &r);
    // Whatever was removed, what is left has no dead end of existing copper either.
    let after = crate::router::board_after(&b, &r);
    let again = prune(&after, &s, &r.segs, &r.vias, &[], true, true, &|_| true);
    assert_eq!(again.existing_removed + again.new_removed, 0, "pruning must reach a fixed point");
}

#[test]
fn cleanup_unit_cases() {
    // Pad P1 (F) -> stub -> via -> track on B -> pad P2 (B): everything is used.
    let mut k = Kit::new(20.0, 10.0, &["F.Cu", "B.Cu"]);
    let a = k.net("A");
    k.smd("P1", a, 2.0, 5.0, 1.0, 1.0, 0);
    k.smd("P2", a, 12.0, 5.0, 1.0, 1.0, 1);
    k.track("t1", a, 0, (2.0, 5.0), (6.0, 5.0), 0.25);
    k.via("v1", a, (6.0, 5.0), 0.6, 0.3);
    k.track("t2", a, 1, (6.0, 5.0), (12.0, 5.0), 0.25);
    // A spare via hanging off the B track by a short stub, and a stray track end.
    k.track("t3", a, 1, (9.0, 5.0), (9.0, 7.0), 0.25);
    k.via("v2", a, (9.0, 7.0), 0.6, 0.3);
    k.track("t4", a, 0, (2.0, 5.0), (2.0, 8.0), 0.25);
    let b = k.finish();
    let s = settings_for(&b);
    let p = prune(&b, &s, &[], &[], &[], true, true, &|_| true);
    let mut got = p.removed_ids.clone();
    got.sort();
    // t3 joins the middle of t2 but dead-ends at v2; v2 touches one layer; t4 dead-ends.
    assert_eq!(got, vec!["t3", "t4", "v2"]);
    // Nothing is removed when existing pruning is off.
    assert!(prune(&b, &s, &[], &[], &[], true, false, &|_| true).removed_ids.is_empty());
    // A routed segment that dead-ends is removed; one joining two pads is kept.
    let segs = vec![
        Seg { net: a, layer: 1, a: P2::new(12.0, 5.0), b: P2::new(12.0, 3.0), width: 0.25 },
        Seg { net: a, layer: 1, a: P2::new(14.0, 1.0), b: P2::new(16.0, 1.0), width: 0.25 },
    ];
    let p = prune(&b, &s, &segs, &[], &[], true, false, &|_| true);
    assert_eq!(p.segs.len(), 0, "both dead-end: one touches only P2, one touches nothing");
    // A via on a plane net counts as connected to the plane.
    let mut k = Kit::new(10.0, 10.0, &["F.Cu", "In1.Cu", "B.Cu"]);
    let g = k.net("GND");
    k.smd("G1", g, 3.0, 3.0, 1.0, 1.0, 0);
    k.plane(g, 1);
    let b = k.finish();
    let s = settings_for(&b);
    let segs = vec![Seg { net: g, layer: 0, a: P2::new(3.0, 3.0), b: P2::new(5.0, 3.0), width: 0.25 }];
    let vias = vec![ViaOut { net: g, pos: P2::new(5.0, 3.0), diameter: 0.6, drill: 0.3, from_layer: 0, to_layer: 2 }];
    let planes = vec![(1usize, g, b.zones.iter().map(|z| z.poly.clone()).collect::<Vec<_>>())];
    let p = prune(&b, &s, &segs, &vias, &planes, true, false, &|_| true);
    assert_eq!((p.segs.len(), p.vias.len()), (1, 1), "fanout via to a plane is in use");
    let p = prune(&b, &s, &segs, &vias, &[], true, false, &|_| true);
    assert_eq!((p.segs.len(), p.vias.len()), (0, 0), "without the plane it dead-ends");
}

// ---------------------------------------------------------------------------------------------
// Item 2: plane nets fanned out internally (no hang, no external script).
// ---------------------------------------------------------------------------------------------

/// 4-layer stack like the issue's board: signal / GND plane / +5V plane / signal, with many
/// SMD pads on the plane nets plus a few signal nets.
fn four_layer_planes(cols: usize, rows: usize) -> Board {
    let w = 6.0 + cols as f64 * 3.0;
    let h = 6.0 + rows as f64 * 3.0;
    let mut k = Kit::new(w, h, &["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]);
    let gnd = k.net("GND");
    let p5 = k.net("+5V");
    for r in 0..rows {
        for c in 0..cols {
            let (x, y) = (3.0 + c as f64 * 3.0 + 1.5, 3.0 + r as f64 * 3.0 + 1.5);
            let n = if (r + c) % 3 == 2 { p5 } else { gnd };
            let layer = if (r * cols + c) % 4 == 3 { 3 } else { 0 };
            k.smd(&format!("C{r}_{c}"), n, x, y, 0.6, 0.6, layer);
        }
    }
    for i in 0..3 {
        let n = k.net(&format!("SIG{i}"));
        k.smd(&format!("S{i}.a"), n, 1.6, 3.0 + i as f64 * 3.0, 0.6, 0.6, 0);
        k.smd(&format!("S{i}.b"), n, w - 1.6, h - 3.0 - i as f64 * 3.0, 0.6, 0.6, 0);
    }
    k.plane(gnd, 1);
    k.plane(p5, 2);
    k.finish()
}

#[test]
fn plane_nets_are_detected_and_fanned_out_directly() {
    let b = four_layer_planes(5, 4);
    let s = settings_for(&b);
    assert_eq!(s.layers[1].plane_net.as_deref(), Some("GND"));
    assert_eq!(s.layers[2].plane_net.as_deref(), Some("+5V"));
    let r = route(&b, &s);
    assert_clean(&b, &s, &r);
    let plane_pads = b.pads.iter().filter(|p| matches!(b.net_name(p.net), "GND" | "+5V")).count();
    assert_eq!(r.stats.direct_fanouts, plane_pads, "{}", r.log.join("\n"));
    // Every plane-net via lands on its plane's copper, and each fanout is short.
    for v in &r.vias {
        let name = b.net_name(v.net);
        if name == "GND" || name == "+5V" {
            let layer = if name == "GND" { 1 } else { 2 };
            assert!(b.zones.iter().any(|z| z.net == v.net && z.layers.contains(&layer) && z.poly.contains(v.pos)));
        }
    }
    for name in ["GND", "+5V"] {
        let rep = report(&r, name);
        let pads = rep.pads as f64;
        assert!(rep.length_mm <= pads * (s.fanout_max_length + 0.5) + 1e-6, "{rep:?}");
        assert_eq!(rep.vias, rep.pads, "one via per pad: {rep:?}");
    }
}

#[test]
fn direct_fanout_falls_back_to_the_search() {
    let b = four_layer_planes(3, 3);
    let mut s = settings_for(&b);
    s.fanout_max_length = 0.05; // shorter than a grid step: no direct fanout fits
    let r = route(&b, &s);
    assert_clean(&b, &s, &r);
    assert_eq!(r.stats.direct_fanouts, 0);
    assert!(r.log.iter().any(|l| l.contains("0 pad group(s) fanned out")), "{:?}", r.log);
    // Same board with the direct fanout: identical connectivity, fewer searches.
    let s2 = settings_for(&b);
    let r2 = route(&b, &s2);
    assert_clean(&b, &s2, &r2);
    assert!(r2.stats.searches < r.stats.searches, "direct fanout should save searches: {} vs {}", r2.stats.searches, r.stats.searches);
}

#[test]
fn many_plane_pads_finish_quickly() {
    // The issue's hang: plane nets with hundreds of pads. 12 x 10 = 120 plane pads.
    let b = four_layer_planes(12, 10);
    let s = settings_for(&b);
    let t = std::time::Instant::now();
    let r = route(&b, &s);
    let secs = t.elapsed().as_secs_f64();
    assert_clean(&b, &s, &r);
    assert!(r.stats.direct_fanouts >= 115, "{}", r.log.join("\n"));
    assert!(secs < 120.0, "took {secs:.1}s");
}

// ---------------------------------------------------------------------------------------------
// Item 3: preferred layers per net class (keep return-path-sensitive nets over ground).
// ---------------------------------------------------------------------------------------------

/// Clock between two F.Cu pads 20 mm apart on a signal / GND / +5V / signal stack. F.Cu prefers
/// vertical tracks and B.Cu horizontal, so without a preference the horizontal run is cheaper on
/// B.Cu (next to the +5V plane), which is what the issue observed.
fn clock_board() -> (Board, NetId) {
    let mut k = Kit::new(30.0, 16.0, &["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]);
    let clk_class = k.class("Clock", 0.2, 0.2, 0.6, 0.3);
    let gnd = k.net("GND");
    let p5 = k.net("+5V");
    let clk = k.net_in("CLK", clk_class);
    k.smd("U1.1", clk, 4.0, 8.0, 0.8, 0.8, F);
    k.smd("U2.1", clk, 26.0, 8.0, 0.8, 0.8, F);
    k.smd("G1", gnd, 2.0, 2.0, 0.8, 0.8, F);
    k.smd("P1", p5, 28.0, 14.0, 0.8, 0.8, F);
    k.plane(gnd, 1);
    k.plane(p5, 2);
    (k.finish(), clk)
}

fn clock_settings(b: &Board) -> crate::settings::Settings {
    let mut s = settings_for(b);
    s.layers[0].dir = LayerDir::Vertical;
    s.layers[3].dir = LayerDir::Horizontal;
    s
}

#[test]
fn without_preference_the_clock_runs_on_the_far_layer() {
    let (b, _) = clock_board();
    let s = clock_settings(&b);
    let r = route(&b, &s);
    assert_clean(&b, &s, &r);
    let rep = report(&r, "CLK");
    assert!(rep.layer_mm[3] > 0.5 * rep.length_mm, "baseline should reproduce the issue: {rep:?}");
}

#[test]
fn reference_plane_preference_keeps_the_clock_over_ground() {
    let (b, _) = clock_board();
    let mut s = clock_settings(&b);
    s.layer_prefs = vec![LayerPref { netclass: "Clock".into(), reference_plane: Some("GND".into()), ..LayerPref::default() }];
    assert_eq!(s.preferred_layers(&b, &s.layer_prefs[0]), vec![0], "F.Cu is the signal layer next to the GND plane");
    let r = route(&b, &s);
    assert_clean(&b, &s, &r);
    let rep = report(&r, "CLK");
    assert!(rep.layer_mm[0] >= 0.95 * rep.length_mm, "clock should stay on F.Cu: {rep:?}");
    assert!(r.log.iter().any(|l| l.starts_with("layer preference (1 nets: CLK)")), "{:?}", r.log);
    // Other nets are not affected by a class rule.
    let (f, desc) = s.layer_factors(&b, b.net_by_name("GND").unwrap());
    assert!(desc.is_none() && f.iter().all(|&x| x == 1.0));
}

#[test]
fn named_layer_preference_and_layer_cost() {
    let (b, clk) = clock_board();
    let mut s = clock_settings(&b);
    s.layer_prefs = vec![LayerPref { nets: "CLK".into(), layers: vec!["f.cu".into()], penalty: 6.0, ..LayerPref::default() }];
    let (f, _) = s.layer_factors(&b, clk);
    assert_eq!(f, vec![1.0, 6.0, 6.0, 6.0], "F.Cu preferred, everything else x6");
    let r = route(&b, &s);
    assert!(report(&r, "CLK").layer_mm[0] >= 0.95 * report(&r, "CLK").length_mm);
    // A per-layer cost does the same for every net.
    let mut s2 = clock_settings(&b);
    s2.layers[3].cost = 8.0;
    let r2 = route(&b, &s2);
    assert_clean(&b, &s2, &r2);
    assert!(report(&r2, "CLK").layer_mm[0] >= 0.95 * report(&r2, "CLK").length_mm);
    // A rule naming no routable layer is reported and ignored.
    let mut s3 = clock_settings(&b);
    s3.layer_prefs = vec![LayerPref { nets: "CLK".into(), layers: vec!["In1.Cu".into()], ..LayerPref::default() }];
    let (f, desc) = s3.layer_factors(&b, clk);
    assert!(f.iter().all(|&x| x == 1.0) && desc.unwrap().starts_with("ignored"));
}

// ---------------------------------------------------------------------------------------------
// Item 4: topology control and per-net branch report.
// ---------------------------------------------------------------------------------------------

/// A clock with one driver and 6 loads spread over the board (the issue had 9 loads).
fn clock_tree_board() -> (Board, NetId) {
    let mut k = Kit::new(40.0, 30.0, &["F.Cu", "B.Cu"]);
    let clk = k.net("CLK");
    k.smd("U1.1", clk, 4.0, 15.0, 0.9, 0.9, F);
    for (i, (x, y)) in [(14.0, 5.0), (14.0, 25.0), (24.0, 9.0), (24.0, 21.0), (34.0, 4.5), (34.0, 25.5)].iter().enumerate() {
        k.smd(&format!("L{}.1", i + 1), clk, *x, *y, 0.9, 0.9, F);
    }
    // A few other nets for realism.
    for i in 0..3 {
        let n = k.net(&format!("D{i}"));
        k.smd(&format!("A{i}"), n, 8.0 + i as f64 * 9.0, 12.0, 0.6, 0.6, F);
        k.smd(&format!("B{i}"), n, 8.0 + i as f64 * 9.0, 18.0, 0.6, 0.6, F);
    }
    (k.finish(), clk)
}

/// Degree of each pad of `net` in its copper graph (number of distinct runs leaving the pad).
fn pad_degrees(b: &Board, r: &crate::router::RouteResult, net: NetId) -> Vec<(String, usize)> {
    let segs: Vec<&Seg> = net_segs(r, net).collect();
    b.pads
        .iter()
        .filter(|p| p.net == net)
        .map(|p| {
            let inside = |q: P2, l: usize| p.shape_on(l).is_some_and(|poly| poly.dist(q) < 1e-4);
            let d = segs.iter().filter(|s| inside(s.a, s.layer) != inside(s.b, s.layer)).count();
            (p.name.clone(), d)
        })
        .collect()
}

#[test]
fn daisy_chain_has_no_stubs_and_starts_at_the_root() {
    let (b, clk) = clock_tree_board();
    let mut s = settings_for(&b);
    s.topology = vec![TopologyRule { nets: "CLK".into(), topology: Topology::DaisyChain, root: "U1.1".into(), ..TopologyRule::default() }];
    let r = route(&b, &s);
    assert_clean(&b, &s, &r);
    let rep = report(&r, "CLK");
    assert_eq!(rep.topology, "daisy_chain");
    assert!(rep.longest_stub_mm < 1e-6, "{rep:?}");
    assert_eq!(rep.junctions, 0, "{rep:?}");
    let deg = pad_degrees(&b, &r, clk);
    assert!(deg.iter().all(|(_, d)| *d <= 2), "{deg:?}");
    assert_eq!(deg.iter().find(|(n, _)| n == "U1.1").unwrap().1, 1, "the root is a chain end: {deg:?}");
    assert_eq!(deg.iter().filter(|(_, d)| *d == 1).count(), 2, "exactly two chain ends: {deg:?}");
}

#[test]
fn star_gives_every_load_its_own_branch() {
    let (b, clk) = clock_tree_board();
    let mut s = settings_for(&b);
    s.topology = vec![TopologyRule { nets: "CLK".into(), topology: Topology::Star, root: "U1.1".into(), ..TopologyRule::default() }];
    let r = route(&b, &s);
    assert_clean(&b, &s, &r);
    let deg = pad_degrees(&b, &r, clk);
    // Loads are leaves: no load is a waypoint of another load's branch.
    for (n, d) in &deg {
        if n != "U1.1" {
            assert_eq!(*d, 1, "load {n} is not a leaf: {deg:?}");
        }
    }
    assert_eq!(report(&r, "CLK").topology, "star");
}

#[test]
fn max_stub_reroutes_a_tree_as_a_chain() {
    let (b, _) = clock_tree_board();
    let tree = route(&b, &settings_for(&b));
    let tree_stub = report(&tree, "CLK").longest_stub_mm;
    assert!(tree_stub > 2.0, "the plain tree should have stubs: {:?}", report(&tree, "CLK"));
    let mut s = settings_for(&b);
    s.topology = vec![TopologyRule { nets: "CLK".into(), root: "U1.1".into(), max_stub: 1.0, ..TopologyRule::default() }];
    let r = route(&b, &s);
    assert_clean(&b, &s, &r);
    let rep = report(&r, "CLK");
    assert!(rep.longest_stub_mm <= 1.0 + 1e-6, "{rep:?}\n{}", r.log.join("\n"));
    assert!(r.log.iter().any(|l| l.starts_with("topology: stub longer than max_stub")), "{:?}", r.log);
}

#[test]
fn center_entry_joins_pads_at_their_centre() {
    let (b, clk) = clock_tree_board();
    let mut s = settings_for(&b);
    s.topology = vec![TopologyRule { nets: "CLK".into(), ..TopologyRule::default() }]; // tree, centre entry
    let r = route(&b, &s);
    assert_clean(&b, &s, &r);
    for p in b.pads.iter().filter(|p| p.net == clk) {
        for sg in net_segs(&r, clk).filter(|sg| sg.layer == F) {
            for q in [sg.a, sg.b] {
                if p.shape_on(F).unwrap().contains(q) {
                    assert!(q.dist(p.pos) < 1e-6, "pad {} entered off-centre at {q:?} (centre {:?})", p.name, p.pos);
                }
            }
        }
    }
}

#[test]
fn branch_stats_on_known_shapes() {
    let mut k = Kit::new(20.0, 10.0, &["F.Cu", "B.Cu"]);
    let n = k.net("N");
    k.smd("P1", n, 0.5, 0.5, 0.4, 0.4, F);
    k.smd("P2", n, 10.5, 0.5, 0.4, 0.4, F);
    k.smd("P3", n, 5.5, 5.5, 0.4, 0.4, F);
    let b = k.finish();
    let seg = |l: usize, a: (f64, f64), c: (f64, f64)| Seg { net: n, layer: l, a: P2::new(a.0, a.1), b: P2::new(c.0, c.1), width: 0.2 };
    // T: a trunk P1-P2 and a 5 mm branch to P3 joining mid-trunk.
    let tee = vec![seg(F, (0.5, 0.5), (10.5, 0.5)), seg(F, (5.5, 0.5), (5.5, 5.5))];
    let (longest, stub, junctions) = branch_stats(&b, &tee, &[], &[0, 1, 2]);
    assert!((longest - 5.0).abs() < 1e-9 && (stub - 5.0).abs() < 1e-9 && junctions == 1, "{longest} {stub} {junctions}");
    // Chain P1 -> P3 -> P2 (through a via to B.Cu on the way): no stub, no junction.
    let chain = vec![seg(F, (0.5, 0.5), (0.5, 5.5)), seg(F, (0.5, 5.5), (5.5, 5.5)), seg(F, (5.5, 5.5), (8.0, 5.5)), seg(1, (8.0, 5.5), (10.5, 5.5)), seg(1, (10.5, 5.5), (10.5, 2.0)), seg(F, (10.5, 2.0), (10.5, 0.5))];
    let vias = vec![(P2::new(8.0, 5.5), 0.3, 0, 1), (P2::new(10.5, 2.0), 0.3, 0, 1)];
    let (longest, stub, junctions) = branch_stats(&b, &chain, &vias, &[0, 1, 2]);
    assert!((longest - 10.0).abs() < 1e-9 && stub == 0.0 && junctions == 0, "{longest} {stub} {junctions}");
}

// ---------------------------------------------------------------------------------------------
// Item 5: repeatable runs, seeds and run comparison.
// ---------------------------------------------------------------------------------------------

#[test]
fn identical_input_gives_identical_output() {
    let b = four_layer_planes(4, 3);
    let s = settings_for(&b);
    let runs: Vec<_> = (0..3).map(|_| route(&b, &s)).collect();
    for r in &runs[1..] {
        assert_eq!(r.segs, runs[0].segs);
        assert_eq!(r.vias, runs[0].vias);
        assert_eq!(r.output_hash, runs[0].output_hash);
        assert_eq!(r.input_hash, runs[0].input_hash);
    }
    let d = diff_results(&runs[0], &runs[1]);
    assert!(d.contains("input: identical") && d.contains("output: identical") && d.contains("nets changed: 0"), "{d}");
    // The GPU/CPU choice is not part of the input fingerprint.
    let mut s_auto = s.clone();
    s_auto.backend = crate::settings::BackendChoice::Auto;
    assert_eq!(crate::report::input_hash(&b, &s_auto), runs[0].input_hash);
}

#[test]
fn seeds_are_reproducible_and_recorded() {
    let (b, _) = clock_tree_board();
    let mut s = settings_for(&b);
    s.seed = 7;
    let a = route(&b, &s);
    let a2 = route(&b, &s);
    assert_eq!(a.output_hash, a2.output_hash, "same seed, same result");
    assert_eq!(a.seed, 7);
    assert_clean(&b, &s, &a);
    let z = route(&b, &settings_for(&b));
    assert_ne!(a.input_hash, z.input_hash, "the seed is part of the input");
    let d = diff_results(&z, &a);
    assert!(d.contains("input: DIFFERENT") && d.contains("seed: 0 -> 7"), "{d}");
}

#[test]
fn diff_names_the_nets_that_changed() {
    let b = two_layer_basic();
    let s = settings_for(&b);
    let r1 = route(&b, &s);
    let mut s2 = s.clone();
    s2.skip_nets = vec!["B".into()];
    let r2 = route(&b, &s2);
    let d = diff_results(&r1, &r2);
    assert!(d.contains("input: DIFFERENT"), "{d}");
    assert!(d.contains("  B: only in the first result"), "{d}");
    assert!(d.contains("nets changed: 1 (2 unchanged)"), "{d}");
    let old = crate::router::RouteResult::default();
    assert!(diff_results(&old, &r1).contains("input: unknown"));
}

// ---------------------------------------------------------------------------------------------
// Item 6: net classes from the .kicad_pro.
// ---------------------------------------------------------------------------------------------

const PRO_V8: &str = r#"{
  "board": {"design_settings": {"rules": {"min_clearance": 0.15}}},
  "net_settings": {
    "classes": [
      {"name": "Default", "clearance": 0.2, "track_width": 0.25, "via_diameter": 0.6, "via_drill": 0.3, "wire_width": 6},
      {"name": "Clock", "clearance": 0.25, "track_width": 0.2, "via_diameter": 0.5, "via_drill": 0.25},
      {"name": "Power", "clearance": 0.3, "track_width": 0.6, "via_diameter": 0.8, "via_drill": 0.4}
    ],
    "meta": {"version": 3},
    "netclass_assignments": {"/SYNC": "Clock"},
    "netclass_patterns": [{"netclass": "Clock", "pattern": "*CLK*"}, {"netclass": "Power", "pattern": "+*V"}]
  }
}"#;

const PRO_V9: &str = r#"{
  "net_settings": {
    "classes": [
      {"name": "Default", "clearance": 0.18, "track_width": 0.2, "via_diameter": 0.6, "via_drill": 0.3},
      {"name": "Fast", "track_width": 0.15, "priority": 0}
    ],
    "netclass_assignments": {"DATA0": ["Fast", "Default"]},
    "netclass_patterns": []
  }
}"#;

#[test]
fn project_netclasses_parse() {
    let p = crate::project::parse_netclasses(PRO_V8).unwrap();
    assert_eq!(p.classes.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), vec!["Default", "Clock", "Power"]);
    assert_eq!(p.classes[1].clearance, 0.25);
    assert_eq!(p.patterns, vec![("*CLK*".to_string(), "Clock".to_string()), ("+*V".to_string(), "Power".to_string())]);
    assert_eq!(p.assignments, vec![("/SYNC".to_string(), "Clock".to_string())]);
    // KiCad 9: unset values inherit from Default, assignments are lists.
    let p9 = crate::project::parse_netclasses(PRO_V9).unwrap();
    let fast = &p9.classes[1];
    assert_eq!((fast.track_width, fast.clearance, fast.via_diameter), (0.15, 0.18, 0.6));
    assert_eq!(p9.assignments, vec![("DATA0".to_string(), "Fast".to_string())]);
}

#[test]
fn project_netclass_errors_are_explicit() {
    let e = |t: &str| format!("{:#}", crate::project::parse_netclasses(t).unwrap_err());
    assert!(e("{not json").contains("not valid JSON"));
    assert!(e(r#"{"board": {}}"#).contains("no net_settings.classes"));
    assert!(e(r#"{"net_settings": {"classes": [{"name": "X", "via_diameter": 0.3, "via_drill": 0.4}]}}"#).contains("via drill"));
    assert!(e(r#"{"net_settings": {"classes": [{"name": "X", "clearance": "wide"}]}}"#).contains("clearance is not a number"));
    assert!(e(r#"{"net_settings": {"classes": [{"clearance": 0.2}]}}"#).contains("without a name"));
}

#[test]
fn project_netclasses_become_the_single_source() {
    let mut k = Kit::new(20.0, 10.0, &["F.Cu", "B.Cu"]);
    let clk = k.net("/MCU_CLK");
    let sync = k.net("/SYNC");
    let p5 = k.net("+5V");
    let other = k.net("DATA");
    k.smd("U1.1", clk, 2.0, 2.0, 0.6, 0.6, F);
    let mut b = k.finish();
    let pro = crate::project::parse_netclasses(PRO_V8).unwrap();
    let log = crate::project::apply_netclasses(&mut b, &pro);
    let class_of = |b: &Board, n: NetId| b.netclasses[b.nets[n as usize].netclass].name.clone();
    assert_eq!(class_of(&b, clk), "Clock");
    assert_eq!(class_of(&b, sync), "Clock", "explicit assignment");
    assert_eq!(class_of(&b, p5), "Power", "pattern");
    assert_eq!(class_of(&b, other), "Default");
    assert!(log.iter().any(|l| l.contains("net class Clock: added")), "{log:?}");
    // Stale values in a settings file give way to the project's, with a message.
    let mut s = crate::settings::Settings::from_board(&b);
    s.netclasses[1].clearance = 0.5; // stale "Clock" clearance from an old route_settings.json
    let msgs = s.adopt_board_netclasses(&b);
    assert_eq!(s.netclasses[1].clearance, 0.25);
    assert_eq!(msgs.len(), 1);
    assert!(msgs[0].starts_with("net class Clock: using the project's values"), "{msgs:?}");
}

#[test]
fn project_file_discovery() {
    let dir = std::env::temp_dir().join(format!("tw-pro-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kicad")).unwrap();
    let pcb = dir.join("kicad").join("demo.kicad_pcb");
    let pro = dir.join("kicad").join("demo.kicad_pro");
    std::fs::write(&pro, PRO_V8).unwrap();
    let json = dir.join("board.json");
    let mut b = Board { name: pcb.display().to_string(), ..Board::default() };
    assert_eq!(crate::project::find_project(&json, &b), Some(pro.clone()), "next to the dumped .kicad_pcb");
    b.name = "elsewhere/demo.kicad_pcb".into();
    assert_eq!(crate::project::find_project(&json, &b), None, "nothing next to the JSON");
    let local = dir.join("demo.kicad_pro");
    std::fs::write(&local, PRO_V9).unwrap();
    assert_eq!(crate::project::find_project(&json, &b), Some(local.clone()), "same file name next to the JSON");
    assert!(crate::project::read_netclasses(&dir.join("missing.kicad_pro")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// Settings files written by older versions keep working (needs real serde: CI only).
// ---------------------------------------------------------------------------------------------

#[test]
#[cfg_attr(tw_shim, ignore)]
fn old_settings_and_results_still_load() {
    let old = r#"{"grid_pitch": 0.1, "layers": [{"name": "F.Cu", "routable": true, "dir": "horizontal"}], "skip_nets": ["GND"]}"#;
    let s: crate::settings::Settings = serde_json::from_str(old).unwrap();
    assert_eq!(s.layers[0].cost, 1.0);
    assert!(s.auto_escape && s.direct_fanout && s.layer_prefs.is_empty() && s.topology.is_empty() && s.seed == 0);
    let new = r#"{"topology": [{"nets": "CLK*", "topology": "daisy_chain", "root": "U1.1"}], "layer_prefs": [{"netclass": "Clock", "reference_plane": "GND"}]}"#;
    let s: crate::settings::Settings = serde_json::from_str(new).unwrap();
    assert_eq!(s.topology[0].topology, Topology::DaisyChain);
    assert!(s.topology[0].center_entry);
    assert_eq!(s.layer_prefs[0].penalty, 4.0);
    let res: crate::router::RouteResult = serde_json::from_str(r#"{"segs": [], "vias": [], "stats": {"backend": "", "pitch": 0.1, "grid": [1, 1, 1], "nets_total": 0, "nets_complete": 0, "connections_total": 0, "connections_failed": 0, "vias": 0, "wirelength_mm": 0.0, "iterations": 0, "searches": 0, "batches": 0, "seconds": 0.0}, "incomplete_nets": [], "log": []}"#).unwrap();
    assert!(res.net_reports.is_empty() && res.input_hash.is_empty());
    let round: crate::settings::Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
    assert_eq!(round, s);
}

#[test]
fn settings_check_flags_mistakes() {
    let (b, _) = clock_board();
    let mut s = clock_settings(&b);
    assert!(s.check(&b).is_empty(), "{:?}", s.check(&b));
    s.layer_prefs = vec![LayerPref { netclass: "Clok".into(), layers: vec!["Top".into()], ..LayerPref::default() }];
    s.topology = vec![TopologyRule { nets: "CLK".into(), root: "U9.1".into(), ..TopologyRule::default() }, TopologyRule::default()];
    s.skip_nets = vec!["NOPE*".into()];
    s.layers[3].cost = 0.5;
    let w = s.check(&b).join("\n");
    for needle in ["unknown layer \"Top\"", "\"Clok\" matches no class", "root pad \"U9.1\"", "neither a net nor a net class", "\"NOPE*\"", "cost 0.5 is below 1"] {
        assert!(w.contains(needle), "missing {needle:?} in:\n{w}");
    }
}

/// PR #7 feedback: a pre-placed stub from the pad *edge* to an escape via.
fn edge_stub_escape(second_pad: (f64, f64)) -> (Board, NetId) {
    let mut k = Kit::new(20.0, 10.0, &["F.Cu", "B.Cu"]);
    let a = k.net("A");
    k.smd("U1.1", a, 5.0, 5.0, 1.0, 1.0, F);
    k.track("stub", a, F, (5.5, 5.0), (6.45, 5.0), 0.25);
    k.via("esc", a, (6.45, 5.0), 0.6, 0.3);
    k.smd("U2.1", a, second_pad.0, second_pad.1, 1.0, 1.0, F);
    (k.finish(), a)
}

#[test]
fn escape_via_that_joins_the_route_is_kept() {
    // The route ends on the via: removing it would cut the stub (and pad) off the route.
    let (b, _) = edge_stub_escape((15.0, 5.0));
    let mut s = settings_for(&b);
    s.remove_unused_existing = true;
    let r = route(&b, &s);
    assert!(!r.removed_ids.contains(&"esc".to_string()) || !r.segs.is_empty() && unconnected(&b, &s, &r).is_empty(), "{:?}", r.removed_ids);
    assert_clean(&b, &s, &r);
}

#[test]
fn stub_crossed_by_the_route_is_shortened_not_left_dangling() {
    // A 2 mm stub goes up from the pad's top edge to an escape via. The second pad sits to the
    // left at mid-stub height, so the route lands across the middle of the stub: the via is
    // unused and the stub's top end would hang free. The via goes and the stub is cut back.
    let mut k = Kit::new(14.0, 12.0, &["F.Cu", "B.Cu"]);
    let a = k.net("A");
    k.smd("U1.1", a, 7.0, 5.0, 1.0, 1.0, F);
    k.track("stub", a, F, (7.0, 5.5), (7.0, 7.5), 0.25);
    k.via("esc", a, (7.0, 7.5), 0.6, 0.3);
    k.smd("U2.1", a, 2.0, 6.6, 1.0, 1.0, F);
    let b = k.finish();
    let mut s = settings_for(&b);
    s.remove_unused_existing = true;
    s.layers[1].routable = false; // keep the route on F.Cu, where the stub is
    let r = route(&b, &s);
    let log = r.log.join("\n");
    assert!(r.removed_ids.contains(&"esc".to_string()), "{:?}\n{log}", r.removed_ids);
    assert!(r.removed_ids.contains(&"stub".to_string()), "{:?}\n{log}", r.removed_ids);
    assert!(r.log.iter().any(|l| l.starts_with("shortened 1 existing track")), "{log}");
    // The replacement starts at the pad edge and stops where the route lands, short of the via.
    let repl = net_segs(&r, a).find(|sg| (sg.a.x - 7.0).abs() < 1e-6 && (sg.a.y - 5.5).abs() < 0.01).expect("replacement segment");
    assert!(repl.b.y < 7.5 - 0.2 && repl.b.y > 6.0, "{repl:?}");
    assert_clean(&b, &s, &r);
    let after = crate::router::board_after(&b, &r);
    let again = prune(&after, &s, &r.segs, &r.vias, &[], true, true, &|_| true);
    assert_eq!(again.existing_removed + again.new_removed + again.trimmed, 0, "pruning must reach a fixed point");
}

#[test]
fn cleanup_never_cuts_copper_that_joins_two_items() {
    // A via whose only contacts are two tracks on the same layer that end on it (and do not touch
    // each other) joins them: it stays, though it touches one layer only.
    let mut k = Kit::new(20.0, 10.0, &["F.Cu", "B.Cu"]);
    let a = k.net("A");
    k.smd("P1", a, 2.0, 5.0, 1.0, 1.0, 0);
    k.smd("P2", a, 12.0, 5.0, 1.0, 1.0, 0);
    k.track("t1", a, 0, (2.0, 5.0), (6.8, 5.0), 0.25);
    k.via("v", a, (7.0, 5.0), 0.6, 0.3);
    k.track("t2", a, 0, (7.2, 5.0), (12.0, 5.0), 0.25);
    let b = k.finish();
    let s = settings_for(&b);
    let p = prune(&b, &s, &[], &[], &[], true, true, &|_| true);
    assert!(p.removed_ids.is_empty() && p.trimmed == 0, "{:?}", p.removed_ids);
}

#[test]
fn skipped_nets_without_copper_are_reported() {
    // PR #7 feedback: a stripped board with skip_nets left the skipped nets with no copper while
    // the totals said every routed net was complete.
    let mut k = Kit::new(20.0, 10.0, &["F.Cu", "B.Cu"]);
    let a = k.net("A");
    let g = k.net("GND");
    let p = k.net("+5V");
    k.smd("A1", a, 2.0, 2.0, 1.0, 1.0, F);
    k.smd("A2", a, 18.0, 2.0, 1.0, 1.0, F);
    k.smd("G1", g, 2.0, 8.0, 1.0, 1.0, F);
    k.smd("G2", g, 18.0, 8.0, 1.0, 1.0, F);
    k.smd("P1", p, 2.0, 5.0, 1.0, 1.0, F);
    k.smd("P2", p, 18.0, 5.0, 1.0, 1.0, F);
    k.track("keep5v", p, F, (2.0, 5.0), (18.0, 5.0), 0.25); // +5V still has its copper
    let b = k.finish();
    let mut s = settings_for(&b);
    s.skip_nets = vec!["GND".into(), "+5V".into()];
    let r = route(&b, &s);
    assert_eq!(r.stats.nets_complete, 1);
    assert!(r.incomplete_nets.is_empty(), "skipped nets are not routing failures");
    let after = crate::router::board_after(&b, &r);
    let open = crate::report::disconnected_unrouted_nets(&after, &s, &r.segs, &r.vias);
    assert_eq!(open, vec![("GND".to_string(), 2, true)], "GND has no copper; +5V is joined by its track");
}

#[test]
fn skipped_plane_nets_joined_through_their_zones_are_connected() {
    // PR #7 retest: plane nets skipped, pads fanned out to the planes with pre-placed vias, and
    // the inner layers NOT marked as planes in the settings. The zones join the pads.
    let mut k = Kit::new(20.0, 12.0, &["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]);
    let a = k.net("A");
    let g = k.net("GND");
    k.smd("A1", a, 2.0, 2.0, 1.0, 1.0, F);
    k.smd("A2", a, 18.0, 2.0, 1.0, 1.0, F);
    for (i, x) in [3.0, 10.0, 17.0].iter().enumerate() {
        k.smd(&format!("G{i}"), g, *x, 8.0, 1.0, 1.0, F);
        k.track(&format!("gs{i}"), g, F, (*x, 8.0), (*x, 9.5), 0.25);
        k.via(&format!("gv{i}"), g, (*x, 9.5), 0.6, 0.3);
    }
    k.smd("G3", g, 10.0, 4.0, 1.0, 1.0, F); // no fanout yet: really unconnected
    k.plane(g, 1);
    let b = k.finish();
    let mut s = settings_for(&b);
    s.skip_nets = vec!["GND".into()];
    for l in &mut s.layers {
        l.plane_net = None;
        l.routable = true;
    }
    let r = route(&b, &s);
    let after = crate::router::board_after(&b, &r);
    let open = crate::report::disconnected_unrouted_nets(&after, &s, &r.segs, &r.vias);
    assert_eq!(open, vec![("GND".to_string(), 2, false)], "three pads joined by the plane + one bare pad; GND has copper, so no --strip hint");
    // With the fourth pad fanned out too, nothing is reported.
    let mut b2 = b.clone();
    b2.tracks.push(crate::board::Track { id: "gs3".into(), net: g, layer: F, a: P2::new(10.0, 4.0), b: P2::new(11.5, 4.0), width: 0.25 });
    b2.vias.push(crate::board::Via { id: "gv3".into(), net: g, pos: P2::new(11.5, 4.0), diameter: 0.6, drill: 0.3, from_layer: 0, to_layer: 3 });
    let r2 = route(&b2, &s);
    let after2 = crate::router::board_after(&b2, &r2);
    assert!(crate::report::disconnected_unrouted_nets(&after2, &s, &r2.segs, &r2.vias).is_empty());
}

#[test]
fn thermal_relief_pads_join_their_plane_through_the_spokes() {
    // PR #7 retest: through-hole pads on a skipped plane net, joined to the inner plane by thermal
    // reliefs. KiCad's fill leaves a gap around each pad, so the pad centre is outside the fill and
    // only the spokes reach the pad's edge. Those pads are connected, not separate groups.
    let mut k = Kit::new(20.0, 12.0, &["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]);
    let g = k.net("GND");
    let xs = [5.0, 10.0, 15.0];
    for (i, x) in xs.iter().enumerate() {
        k.pth(&format!("G{i}"), g, *x, 6.0, 1.6, 1.0);
    }
    let mut b = k.finish();
    let bb = b.bbox();
    let sq = |x0: f64, y0: f64, x1: f64, y1: f64| vec![P2::new(x0, y0), P2::new(x1, y0), P2::new(x1, y1), P2::new(x0, y1)];
    // The fill: the whole layer with a relief gap (2 mm square) around every pad.
    let mut fill = crate::geom::Polygon::rect(P2::new(bb.min.x + 0.5, bb.min.y + 0.5), P2::new(bb.max.x - 0.5, bb.max.y - 0.5));
    fill.holes = xs.iter().map(|x| sq(x - 1.0, 5.0, x + 1.0, 7.0)).collect();
    b.zones.push(crate::board::Zone { net: g, layers: vec![1], poly: fill, name: "GND fill".into() });
    // Spokes for G0 and G2 only: from the fill into the pad's edge (pad edge at y = 5.2).
    for x in [xs[0], xs[2]] {
        b.zones.push(crate::board::Zone { net: g, layers: vec![1], poly: crate::geom::Polygon::new(sq(x - 0.2, 4.9, x + 0.2, 5.3)), name: "spoke".into() });
    }
    let mut s = settings_for(&b);
    s.skip_nets = vec!["GND".into()];
    for l in &mut s.layers {
        l.plane_net = None;
        l.routable = true;
    }
    let r = route(&b, &s);
    let after = crate::router::board_after(&b, &r);
    let open = crate::report::disconnected_unrouted_nets(&after, &s, &r.segs, &r.vias);
    // G0 and G2 reach the plane through their spokes; G1 has a gap and no spoke.
    assert_eq!(open, vec![("GND".to_string(), 2, true)]);
}
