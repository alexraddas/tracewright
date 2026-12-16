//! Synthetic boards and checks for end-to-end router tests (test builds only).

use crate::board::{Board, BoardRules, LayerShape, Net, NetClass, NetId, Pad, PadKind, Track, Via, Zone};
use crate::drc::{self, Seg, ViaOut};
use crate::geom::{P2, Polygon};
use crate::router::{RouteResult, board_after, route_board};
use crate::search::cpu::CpuBackend;
use crate::settings::{BackendChoice, Settings};
use std::sync::atomic::AtomicBool;

/// Board builder. Coordinates in mm; the outline is the rectangle (0,0)-(w,h).
pub struct Kit {
    pub b: Board,
}

impl Kit {
    pub fn new(w: f64, h: f64, layers: &[&str]) -> Kit {
        let b = Board {
            name: "synthetic".into(),
            layers: layers.iter().map(|s| s.to_string()).collect(),
            outline: vec![Polygon::rect(P2::new(0.0, 0.0), P2::new(w, h))],
            nets: vec![Net { name: String::new(), code: 0, netclass: 0 }],
            netclasses: vec![NetClass::default()],
            rules: BoardRules {
                min_clearance: 0.15,
                edge_clearance: 0.3,
                hole_clearance: 0.2,
                hole_to_hole: 0.25,
                min_track_width: 0.15,
                min_via_diameter: 0.5,
                min_via_drill: 0.25,
                min_via_annular: 0.1,
            },
            ..Board::default()
        };
        Kit { b }
    }

    pub fn class(&mut self, name: &str, clearance: f64, track_width: f64, via_diameter: f64, via_drill: f64) -> usize {
        self.b.netclasses.push(NetClass { name: name.into(), clearance, track_width, via_diameter, via_drill });
        self.b.netclasses.len() - 1
    }

    pub fn net_in(&mut self, name: &str, class: usize) -> NetId {
        self.b.nets.push(Net { name: name.into(), code: self.b.nets.len() as i32, netclass: class });
        (self.b.nets.len() - 1) as NetId
    }

    pub fn net(&mut self, name: &str) -> NetId {
        self.net_in(name, 0)
    }

    /// Rectangular SMD pad centred at (x, y).
    #[allow(clippy::too_many_arguments)]
    pub fn smd(&mut self, name: &str, net: NetId, x: f64, y: f64, w: f64, h: f64, layer: usize) -> usize {
        let poly = Polygon::rect(P2::new(x - w / 2.0, y - h / 2.0), P2::new(x + w / 2.0, y + h / 2.0));
        self.b.pads.push(Pad { id: format!("pad-{name}"), name: name.into(), net, kind: PadKind::Smd, pos: P2::new(x, y), shapes: vec![LayerShape { layer, poly }], drill: None, clearance: None });
        self.b.pads.len() - 1
    }

    /// Round plated through-hole pad on every layer.
    pub fn pth(&mut self, name: &str, net: NetId, x: f64, y: f64, dia: f64, drill: f64) -> usize {
        let shapes = (0..self.b.layers.len()).map(|layer| LayerShape { layer, poly: Polygon::circle(P2::new(x, y), dia / 2.0, 24) }).collect();
        self.b.pads.push(Pad { id: format!("pad-{name}"), name: name.into(), net, kind: PadKind::Pth, pos: P2::new(x, y), shapes, drill: Some(drill), clearance: None });
        self.b.pads.len() - 1
    }

    /// A zone filling the whole board (inset by 0.5 mm) on one layer: a plane.
    pub fn plane(&mut self, net: NetId, layer: usize) {
        let bb = self.b.bbox();
        self.b.zones.push(Zone { net, layers: vec![layer], poly: Polygon::rect(P2::new(bb.min.x + 0.5, bb.min.y + 0.5), P2::new(bb.max.x - 0.5, bb.max.y - 0.5)), name: format!("plane{layer}") });
    }

    pub fn track(&mut self, id: &str, net: NetId, layer: usize, a: (f64, f64), b: (f64, f64), width: f64) {
        self.b.tracks.push(Track { id: id.into(), net, layer, a: P2::new(a.0, a.1), b: P2::new(b.0, b.1), width });
    }

    pub fn via(&mut self, id: &str, net: NetId, at: (f64, f64), diameter: f64, drill: f64) {
        let nl = self.b.layers.len();
        self.b.vias.push(Via { id: id.into(), net, pos: P2::new(at.0, at.1), diameter, drill, from_layer: 0, to_layer: nl - 1 });
    }

    /// Closed square ring of track of `net` on `layer`, centred at (cx, cy), half side `r`.
    #[allow(clippy::too_many_arguments)]
    pub fn ring(&mut self, id: &str, net: NetId, layer: usize, cx: f64, cy: f64, r: f64, width: f64) {
        let c = [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)];
        for i in 0..4 {
            self.track(&format!("{id}{i}"), net, layer, c[i], c[(i + 1) % 4], width);
        }
    }

    pub fn finish(mut self) -> Board {
        self.b.normalize();
        self.b
    }
}

/// Settings derived from the board, CPU backend, a bounded iteration count.
pub fn settings_for(b: &Board) -> Settings {
    let mut s = Settings::from_board(b);
    s.backend = BackendChoice::Cpu;
    s.max_iterations = 60;
    s
}

pub fn route(b: &Board, s: &Settings) -> RouteResult {
    let mut be = CpuBackend::new();
    route_board(b, s, &mut be, &AtomicBool::new(false), &mut |_| {}).expect("route_board")
}

/// Clearance violations of the result on the board as it will be applied.
pub fn violations(b: &Board, s: &Settings, r: &RouteResult) -> Vec<drc::Violation> {
    let after = board_after(b, r);
    drc::check_clearance(&after, s, &r.segs, &r.vias, 1e-6)
}

/// Selected nets whose pads are not all joined by the final copper, with the number of
/// disconnected pad groups.
pub fn unconnected(b: &Board, s: &Settings, r: &RouteResult) -> Vec<(String, usize)> {
    let after = board_after(b, r);
    let planes: Vec<(usize, NetId)> = s.layers.iter().enumerate().filter_map(|(l, c)| c.plane_net.as_ref().and_then(|n| b.net_by_name(n)).map(|n| (l, n))).collect();
    let mut v: Vec<(String, usize)> = drc::unconnected_per_net(&after, s, &r.segs, &r.vias, &planes)
        .into_iter()
        .filter(|&(n, c)| c > 0 && s.net_selected(b.net_name(n)))
        .map(|(n, c)| (b.net_name(n).to_string(), c))
        .collect();
    v.sort();
    v
}

/// Fully routed, DRC clean, connected, and nothing left dangling.
pub fn assert_clean(b: &Board, s: &Settings, r: &RouteResult) {
    let v = violations(b, s, r);
    assert!(v.is_empty(), "{} clearance violations, first: {:?}\nlog:\n{}", v.len(), v.first(), r.log.join("\n"));
    let u = unconnected(b, s, r);
    assert!(u.is_empty(), "unconnected: {u:?}\nlog:\n{}", r.log.join("\n"));
    assert!(r.incomplete_nets.is_empty(), "incomplete: {:?}\nlog:\n{}", r.incomplete_nets, r.log.join("\n"));
    assert_eq!(r.stats.connections_failed, 0);
    assert_no_dangling(b, s, r);
}

/// Every routed track end touches other copper of its net.
pub fn assert_no_dangling(b: &Board, s: &Settings, r: &RouteResult) {
    let after = board_after(b, r);
    let planes: Vec<(usize, NetId, Vec<Polygon>)> = s
        .layers
        .iter()
        .enumerate()
        .filter_map(|(l, c)| c.plane_net.as_ref().and_then(|n| b.net_by_name(n)).map(|n| (l, n)))
        .map(|(l, n)| (l, n, after.zones.iter().filter(|z| z.net == n && z.layers.contains(&l)).map(|z| z.poly.clone()).collect()))
        .collect();
    let p = crate::cleanup::prune(&after, s, &r.segs, &r.vias, &planes, true, false, &|_| true);
    assert_eq!(p.new_removed, 0, "routed copper that dead-ends: {} items", p.new_removed);
}

pub fn net_segs(r: &RouteResult, net: NetId) -> impl Iterator<Item = &Seg> {
    r.segs.iter().filter(move |s| s.net == net)
}

pub fn net_vias(r: &RouteResult, net: NetId) -> impl Iterator<Item = &ViaOut> {
    r.vias.iter().filter(move |v| v.net == net)
}

pub fn report<'a>(r: &'a RouteResult, net: &str) -> &'a crate::report::NetReport {
    r.net_reports.iter().find(|x| x.net == net).unwrap_or_else(|| panic!("no report for {net}"))
}
