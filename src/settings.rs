//! Router settings: DRC rules plus routing-quality knobs. Serialisable so the plugin can
//! remember them between runs.

use crate::board::{Board, NetClass, PadKind};
use crate::geom::P2;
use serde::{Deserialize, Serialize};

pub const MAX_LAYERS: usize = 8;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LayerDir {
    Horizontal,
    Vertical,
    Any,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LayerCfg {
    pub name: String,
    pub routable: bool,
    pub dir: LayerDir,
    /// When set, this layer is a plane for the named net: no signal routing on it, and the
    /// net's pads are fanned out to it with vias instead of being routed with tracks.
    #[serde(default)]
    pub plane_net: Option<String>,
    /// Cost multiplier for every track on this layer (1 = neutral; e.g. 2 makes the router use
    /// this layer only when it saves a lot). Values below 1 are treated as 1.
    #[serde(default = "one")]
    pub cost: f64,
}

fn one() -> f64 {
    1.0
}

/// Preferred routing layers for a set of nets (e.g. a clock class that should stay over its
/// ground plane). Tracks of matching nets pay `penalty` times the normal cost on other layers.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LayerPref {
    /// Net class name pattern (glob, case-insensitive). Empty = any class.
    pub netclass: String,
    /// Net name pattern (glob). Empty = any net.
    pub nets: String,
    /// Preferred layers by name, e.g. ["F.Cu"].
    pub layers: Vec<String>,
    /// Also prefer the signal layers directly next to a plane of this net, e.g. "GND".
    pub reference_plane: Option<String>,
    /// Cost multiplier for tracks on the other layers (>= 1).
    pub penalty: f64,
}

impl Default for LayerPref {
    fn default() -> Self {
        LayerPref { netclass: String::new(), nets: String::new(), layers: vec![], reference_plane: None, penalty: 4.0 }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Topology {
    /// Steiner tree: each pad joins the nearest point of the copper routed so far.
    #[default]
    Tree,
    /// Every pad gets its own branch from the root pad.
    Star,
    /// One chain through all pads, starting at the root pad (no branches).
    DaisyChain,
}

impl Topology {
    pub fn name(self) -> &'static str {
        match self {
            Topology::Tree => "tree",
            Topology::Star => "star",
            Topology::DaisyChain => "daisy_chain",
        }
    }
}

/// Topology control for multi-pad nets (clocks, resets, buses).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TopologyRule {
    /// Net name pattern (glob, case-insensitive).
    pub nets: String,
    /// Net class name pattern; empty = any class. Both patterns must match when both are set.
    pub netclass: String,
    pub topology: Topology,
    /// Pad name of the driver / chain start / star hub, e.g. "U1.12". Empty = automatic.
    pub root: String,
    /// Longest allowed stub in mm (branch from the trunk to a pad); 0 = no limit. A tree net
    /// that exceeds it is re-routed as a daisy chain from the root.
    pub max_stub: f64,
    /// Enter each pad at its centre node (when that node is legal) so branches never join a
    /// pad off-centre.
    pub center_entry: bool,
}

impl Default for TopologyRule {
    fn default() -> Self {
        TopologyRule { nets: String::new(), netclass: String::new(), topology: Topology::Tree, root: String::new(), max_stub: 0.0, center_entry: true }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CornerStyle {
    Square,
    Miter45,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BackendChoice {
    Auto,
    Gpu,
    Cpu,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Settings {
    /// Routing grid pitch in mm; 0 selects automatically from the design rules.
    pub grid_pitch: f64,
    /// Effective DRC values per net class (pre-filled from the board).
    pub netclasses: Vec<NetClass>,
    pub edge_clearance: f64,
    pub hole_clearance: f64,
    pub hole_to_hole: f64,
    pub layers: Vec<LayerCfg>,
    /// Cost of one via, in grid steps of track.
    pub via_cost: f64,
    /// Cost of one 90° bend, in grid steps.
    pub bend_cost: f64,
    /// Cost multiplier for travelling against a layer's preferred direction.
    pub wrong_way_factor: f64,
    /// Extra distance (mm) beyond the clearance in which tracks pay `comfort_cost`; keeps
    /// tracks centred in channels and away from pads when there is room.
    pub comfort_margin: f64,
    pub comfort_cost: f64,
    /// Negotiated-congestion (PathFinder) schedule.
    pub max_iterations: u32,
    pub pres_fac_init: f64,
    pub pres_fac_mult: f64,
    pub hist_fac: f64,
    /// Glob patterns of nets not to route.
    pub skip_nets: Vec<String>,
    /// If non-empty, only nets matching these patterns are routed.
    pub only_nets: Vec<String>,
    /// Keep existing tracks/vias (as fixed copper) and complete the remaining connections.
    pub keep_existing: bool,
    pub corner_style: CornerStyle,
    /// Leg length (mm) of 45° corner chamfers when `corner_style` is `Miter45`.
    pub miter: f64,
    /// Extend track ends to the pad centre when that is DRC-clean.
    pub snap_to_pad_center: bool,
    pub allow_via_in_pad: bool,
    pub backend: BackendChoice,
    /// Search window margin around each net's bounding box (mm).
    pub window_margin: f64,
    /// Cap on grid nodes per layer (memory/speed guard for auto pitch).
    pub max_nodes_per_layer: usize,
    /// Track width used only next to pads a net class's normal width cannot reach legally
    /// (fine-pitch ICs). 0 = the board's minimum track width.
    pub neck_width: f64,
    /// Board minimum track width (copied from the board rules; used for automatic neck-down).
    pub min_track_width: f64,
    /// Floor for neck-down width (mm): necks are never narrower than this, even when the
    /// board allows thinner tracks. 0 = no floor beyond the board minimum.
    pub min_neck_width: f64,
    /// With `keep_existing`, rip up and re-route nets whose existing tracks are narrower than
    /// `min_neck_width`, instead of keeping their thin necks.
    pub force_reroute: bool,
    /// Route nets with overlapping search windows in the same GPU batch during negotiation
    /// (much higher GPU throughput; the final legalisation pass is always exact).
    pub parallel_nets: bool,
    /// When a pad cannot be reached (boxed in by other pads or routes), retry its net with
    /// escape vias next to the pad, ripping up nearby nets so the escape gets priority. Only
    /// escape vias the final route actually uses are emitted.
    pub auto_escape: bool,
    /// How far (mm, from the pad edge) an escape via may sit.
    pub escape_radius: f64,
    /// Escape vias may also be placed inside the blocked pad itself (via-in-pad).
    pub escape_via_in_pad: bool,
    /// Remove routed copper that dead-ends (track ends touching nothing).
    pub remove_dangling: bool,
    /// Also delete existing vias/tracks of routed nets left dangling or unused after routing
    /// (e.g. hand-placed escape vias the router did not need). Listed in `removed_ids`.
    pub remove_unused_existing: bool,
    /// Fan plane nets out with a short direct stub + via per pad (no maze search); pads where
    /// no direct fanout fits fall back to the search.
    pub direct_fanout: bool,
    /// Longest direct fanout stub (mm, pad centre to via).
    pub fanout_max_length: f64,
    /// Preferred layers per net class / net pattern (first matching rule applies).
    pub layer_prefs: Vec<LayerPref>,
    /// Topology per net pattern (first matching rule applies; default: tree).
    pub topology: Vec<TopologyRule>,
    /// 0 = canonical net order. Any other value perturbs the order among similar nets to
    /// explore alternative solutions; the same seed and input always give the same output.
    pub seed: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            grid_pitch: 0.0,
            netclasses: vec![NetClass::default()],
            edge_clearance: 0.5,
            hole_clearance: 0.25,
            hole_to_hole: 0.25,
            layers: vec![
                LayerCfg { name: "F.Cu".into(), routable: true, dir: LayerDir::Horizontal, plane_net: None, cost: 1.0 },
                LayerCfg { name: "B.Cu".into(), routable: true, dir: LayerDir::Vertical, plane_net: None, cost: 1.0 },
            ],
            via_cost: 25.0,
            bend_cost: 3.0,
            wrong_way_factor: 2.5,
            comfort_margin: 0.1,
            comfort_cost: 0.5,
            max_iterations: 120,
            pres_fac_init: 0.6,
            pres_fac_mult: 1.3,
            hist_fac: 2.0,
            skip_nets: vec![],
            only_nets: vec![],
            keep_existing: true,
            corner_style: CornerStyle::Square,
            miter: 0.3,
            snap_to_pad_center: true,
            allow_via_in_pad: false,
            backend: BackendChoice::Auto,
            window_margin: 3.0,
            max_nodes_per_layer: 4_000_000,
            neck_width: 0.0,
            min_track_width: 0.0,
            min_neck_width: 0.0,
            force_reroute: false,
            parallel_nets: true,
            auto_escape: true,
            escape_radius: 1.0,
            escape_via_in_pad: false,
            remove_dangling: true,
            remove_unused_existing: false,
            direct_fanout: true,
            fanout_max_length: 2.0,
            layer_prefs: vec![],
            topology: vec![],
            seed: 0,
        }
    }
}

impl Settings {
    /// Defaults adapted to a board: its net classes, layer stack, rules and planes.
    pub fn from_board(board: &Board) -> Settings {
        let mut s = Settings { netclasses: board.netclasses.clone(), ..Settings::default() };
        if s.netclasses.is_empty() {
            s.netclasses.push(NetClass::default());
        }
        let r = &board.rules;
        s.min_track_width = r.min_track_width.max(0.0);
        s.edge_clearance = r.edge_clearance.max(0.0);
        s.hole_clearance = r.hole_clearance.max(0.0);
        s.hole_to_hole = r.hole_to_hole.max(0.0);
        for nc in &mut s.netclasses {
            nc.clearance = nc.clearance.max(r.min_clearance);
            nc.track_width = nc.track_width.max(r.min_track_width);
            nc.via_diameter = nc.via_diameter.max(r.min_via_diameter);
            nc.via_drill = nc.via_drill.max(r.min_via_drill);
            nc.via_diameter = nc.via_diameter.max(nc.via_drill + 2.0 * r.min_via_annular);
        }
        let n = board.layers.len();
        s.layers = board
            .layers
            .iter()
            .enumerate()
            .map(|(i, name)| LayerCfg {
                name: name.clone(),
                routable: true,
                dir: if i % 2 == 0 { LayerDir::Horizontal } else { LayerDir::Vertical },
                plane_net: None,
                cost: 1.0,
            })
            .collect();
        // A copper zone covering most of the board on an inner layer is treated as a plane.
        let board_area: f64 = board.outline.iter().map(|o| o.area()).sum::<f64>().max(board.bbox().width() * board.bbox().height());
        for z in &board.zones {
            for &l in &z.layers {
                if l == 0 || l + 1 >= n || z.net == 0 {
                    continue;
                }
                if z.poly.area() >= 0.5 * board_area && s.layers[l].plane_net.is_none() {
                    s.layers[l].plane_net = Some(board.net_name(z.net).to_string());
                    s.layers[l].routable = false;
                }
            }
        }
        s
    }

    /// Ensure settings match the board (layer count, net class list) after loading saved values.
    pub fn reconcile(&mut self, board: &Board) {
        let fresh = Settings::from_board(board);
        if self.layers.len() != board.layers.len() || self.layers.iter().zip(&board.layers).any(|(a, b)| &a.name != b) {
            self.layers = fresh.layers;
        }
        let mut ncs = Vec::new();
        for nc in &board.netclasses {
            ncs.push(self.netclasses.iter().find(|x| x.name == nc.name).cloned().unwrap_or_else(|| {
                fresh.netclasses.iter().find(|x| x.name == nc.name).cloned().unwrap_or_else(|| nc.clone())
            }));
        }
        if ncs.is_empty() {
            ncs.push(NetClass::default());
        }
        self.netclasses = ncs;
    }

    pub fn netclass(&self, idx: usize) -> &NetClass {
        &self.netclasses[idx.min(self.netclasses.len() - 1)]
    }

    /// Pads (index, layer) whose nearest pad of another net on the same layer is closer than
    /// two class-width tracks need side by side; these get neck-down.
    pub fn tight_pads(&self, board: &Board) -> std::collections::HashSet<(usize, usize)> {
        let mut hash: std::collections::HashMap<(i64, i64, usize), Vec<usize>> = std::collections::HashMap::new();
        let key = |p: P2, l: usize| ((p.x).floor() as i64, (p.y).floor() as i64, l);
        for (i, p) in board.pads.iter().enumerate() {
            for s in &p.shapes {
                hash.entry(key(p.pos, s.layer)).or_default().push(i);
            }
        }
        let cls = |net: u32| self.netclass(board.nets.get(net as usize).map(|n| n.netclass).unwrap_or(0));
        let mut out = std::collections::HashSet::new();
        for (i, p) in board.pads.iter().enumerate() {
            if p.net == 0 || p.kind == PadKind::Npth {
                continue;
            }
            let a = cls(p.net);
            for s in &p.shapes {
                let (kx, ky, _) = key(p.pos, s.layer);
                'search: for dy in -1..=1 {
                    for dx in -1..=1 {
                        let Some(v) = hash.get(&(kx + dx, ky + dy, s.layer)) else { continue };
                        for &j in v {
                            let q = &board.pads[j];
                            if j == i || q.net == p.net {
                                continue;
                            }
                            let b = cls(q.net);
                            let need = (a.track_width + b.track_width) / 2.0 + a.clearance.max(b.clearance);
                            if p.pos.dist(q.pos) < need - 1e-9 {
                                out.insert((i, s.layer));
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Neck-down width per net class: the user's value, or automatically the board's minimum
    /// track width (at least 0.1 mm), raised to `min_neck_width` and never wider than the class
    /// width. Necks are only used in small regions around pads that need them, so the narrow
    /// end is the safe choice.
    pub fn neck_widths(&self, _board: &Board) -> Vec<f64> {
        self.netclasses
            .iter()
            .map(|nc| {
                let w = if self.neck_width > 0.0 { self.neck_width } else { self.min_track_width.max(0.1) };
                let w = w.max(self.min_neck_width);
                ((w * 1e6).round() / 1e6).clamp(0.05, nc.track_width)
            })
            .collect()
    }

    /// Neck-down widths per net class, widest first: 0.05 mm steps below the class width down to
    /// the class's neck width (`neck_widths`). Each connection uses the widest one that reaches
    /// all of its pads, so a pad that takes 0.2 mm is not necked to 0.1 mm. Empty when the neck
    /// width is the class width (no neck-down).
    pub fn neck_ladders(&self, board: &Board) -> Vec<Vec<f64>> {
        let floor = self.neck_widths(board);
        self.netclasses
            .iter()
            .enumerate()
            .map(|(ci, nc)| {
                let mut v = Vec::new();
                let mut w = ((nc.track_width - 1e-9) / 0.05).floor() * 0.05;
                while w > floor[ci] + 1e-9 {
                    v.push((w * 1e6).round() / 1e6);
                    w -= 0.05;
                }
                if floor[ci] < nc.track_width - 1e-9 {
                    v.push(floor[ci]);
                }
                v
            })
            .collect()
    }

    /// Nets to rip up and re-route under `force_reroute`: those with an existing track narrower
    /// than `min_neck_width`. Empty unless both options and `keep_existing` are on.
    pub fn forced_nets(&self, board: &Board) -> Vec<crate::board::NetId> {
        if !(self.force_reroute && self.keep_existing && self.min_neck_width > 0.0) {
            return vec![];
        }
        let mut nets: Vec<crate::board::NetId> = board
            .tracks
            .iter()
            .filter(|t| t.net != 0 && t.width < self.min_neck_width - 1e-6 && self.net_selected(board.net_name(t.net)))
            .map(|t| t.net)
            .collect();
        nets.sort_unstable();
        nets.dedup();
        nets
    }

    /// Grid pitch to use for this board.
    pub fn effective_pitch(&self, board: &Board) -> f64 {
        if self.grid_pitch > 0.0 {
            return self.grid_pitch;
        }
        // Track pitch of the tightest class: tracks can then pack at exactly the minimum spacing.
        let used: Vec<&NetClass> = {
            let mut used_idx: Vec<usize> = board.nets.iter().skip(1).map(|n| n.netclass).collect();
            used_idx.sort_unstable();
            used_idx.dedup();
            let v: Vec<&NetClass> = used_idx.iter().filter_map(|&i| self.netclasses.get(i)).collect();
            if v.is_empty() { self.netclasses.iter().collect() } else { v }
        };
        let tp = used.iter().map(|c| c.track_width + c.clearance).fold(f64::INFINITY, f64::min);
        // Small pads need grid nodes inside them.
        let mut min_pad = f64::INFINITY;
        for p in &board.pads {
            if p.kind == PadKind::Npth || p.net == 0 {
                continue;
            }
            for s in &p.shapes {
                let b = s.poly.bbox();
                min_pad = min_pad.min(b.width().min(b.height()));
            }
        }
        let target = 0.15f64.min(if min_pad.is_finite() { (min_pad * 0.7).max(0.05) } else { 0.15 });
        let bb = board.bbox();
        let area = bb.width() * bb.height();
        let fits = |p: f64| area / (p * p) <= self.max_nodes_per_layer as f64;
        // Candidates: fractions of the track pitch (rounded up to whole nm so k steps never fall
        // short of the clearance) and common placement-grid divisors.
        let tp_nm = (tp * 1e6).round();
        let mut cands: Vec<f64> = (1..=8).map(|k| (tp_nm / k as f64).ceil() / 1e6).collect();
        cands.extend([0.025, 0.05, 0.0635, 0.1, 0.125, 0.127, 0.15, 0.2, 0.25]);
        let mut cands: Vec<f64> = cands.into_iter().filter(|&p| p <= target + 1e-9 && fits(p)).collect();
        if cands.is_empty() {
            let mut p = target;
            while !fits(p) {
                p *= 1.25;
            }
            return (p * 1e6).round() / 1e6;
        }
        cands.sort_by(|a, b| a.partial_cmp(b).unwrap());
        cands.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        let pads: Vec<P2> = board.pads.iter().filter(|p| p.kind != PadKind::Npth && p.net != 0).map(|p| p.pos).collect();
        let mut best = (f64::NEG_INFINITY, cands[0]);
        for &p in &cands {
            let aligned = if pads.is_empty() { 0.0 } else { grid_alignment(&pads, p).1 };
            let steps = (tp / p - 1e-9).ceil();
            let pack = tp / (steps * p);
            let score = 0.55 * aligned + 0.45 * pack + 0.04 * (p / target);
            if score > best.0 {
                best = (score, p);
            }
        }
        best.1
    }

    /// Grid origin offset (in [0, pitch)) that puts the most pad centres on grid nodes.
    pub fn grid_offset(&self, board: &Board, pitch: f64) -> P2 {
        let pads: Vec<P2> = board.pads.iter().filter(|p| p.kind != PadKind::Npth && p.net != 0).map(|p| p.pos).collect();
        if pads.is_empty() { P2::default() } else { grid_alignment(&pads, pitch).0 }
    }

    /// Net class name of a net.
    fn class_name<'b>(&'b self, board: &'b Board, net: crate::board::NetId) -> &'b str {
        let ci = board.nets.get(net as usize).map(|n| n.netclass).unwrap_or(0);
        board.netclasses.get(ci).map(|c| c.name.as_str()).unwrap_or_else(|| self.netclass(ci).name.as_str())
    }

    /// Per-layer track cost multipliers for a net (>= 1): the layer's own `cost`, times the
    /// first matching `layer_prefs` rule's penalty on layers it does not prefer. The second value
    /// describes the rule that applied (for the log, same text for every net it applies to).
    pub fn layer_factors(&self, board: &Board, net: crate::board::NetId) -> (Vec<f64>, Option<String>) {
        let nl = board.layers.len();
        let mut f: Vec<f64> = (0..nl).map(|l| self.layers.get(l).map(|c| c.cost).filter(|c| c.is_finite()).unwrap_or(1.0).max(1.0)).collect();
        let name = board.net_name(net);
        let class = self.class_name(board, net);
        let Some(rule) = self.layer_prefs.iter().find(|r| {
            (r.netclass.trim().is_empty() || glob_match(&r.netclass, class)) && (r.nets.trim().is_empty() || glob_match(&r.nets, name))
        }) else {
            return (f, None);
        };
        let pref = self.preferred_layers(board, rule);
        if pref.is_empty() {
            return (f, Some(format!("ignored: no routable layer matches layers {:?} / reference plane {:?}", rule.layers, rule.reference_plane)));
        }
        let pen = if rule.penalty.is_finite() { rule.penalty.max(1.0) } else { 1.0 };
        for (l, x) in f.iter_mut().enumerate() {
            if !pref.contains(&l) {
                *x *= pen;
            }
        }
        let names: Vec<&str> = pref.iter().map(|&l| board.layers[l].as_str()).collect();
        (f, Some(format!("prefer {} (x{pen} cost elsewhere)", names.join(", "))))
    }

    /// Routable layers a `LayerPref` rule prefers: named layers plus signal layers adjacent to a
    /// plane of `reference_plane`'s net.
    pub fn preferred_layers(&self, board: &Board, rule: &LayerPref) -> Vec<usize> {
        let nl = board.layers.len();
        let routable = |l: usize| self.layers.get(l).is_some_and(|c| c.routable && c.plane_net.is_none());
        let mut v: Vec<usize> = (0..nl).filter(|&l| rule.layers.iter().any(|n| n.eq_ignore_ascii_case(&board.layers[l]))).filter(|&l| routable(l)).collect();
        if let Some(rp) = rule.reference_plane.as_deref().filter(|s| !s.trim().is_empty()) {
            for (pl, c) in self.layers.iter().enumerate().take(nl) {
                if c.plane_net.as_deref().is_some_and(|n| glob_match(rp, n)) {
                    for l in [pl.wrapping_sub(1), pl + 1] {
                        if l < nl && routable(l) {
                            v.push(l);
                        }
                    }
                }
            }
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Topology rule for a net (first match), if any.
    pub fn topology_for(&self, board: &Board, net: crate::board::NetId) -> Option<&TopologyRule> {
        let name = board.net_name(net);
        let class = self.class_name(board, net);
        self.topology.iter().find(|r| {
            let by_net = !r.nets.trim().is_empty();
            let by_class = !r.netclass.trim().is_empty();
            (by_net || by_class) && (!by_net || glob_match(&r.nets, name)) && (!by_class || glob_match(&r.netclass, class))
        })
    }

    /// Take net-class rules from the board (which carries the KiCad project's classes) instead
    /// of the values saved in these settings, so the project file is the single source of truth.
    /// Returns one message per class whose saved values differed.
    pub fn adopt_board_netclasses(&mut self, board: &Board) -> Vec<String> {
        let fresh = Settings::from_board(board);
        let mut msgs = Vec::new();
        for nc in &fresh.netclasses {
            if let Some(old) = self.netclasses.iter().find(|x| x.name == nc.name).filter(|old| *old != nc) {
                msgs.push(format!(
                    "net class {}: using the project's values (clearance {} mm, track {} mm, via {}/{} mm) instead of the settings file's ({} / {} / {}/{})",
                    nc.name, nc.clearance, nc.track_width, nc.via_diameter, nc.via_drill, old.clearance, old.track_width, old.via_diameter, old.via_drill
                ));
            }
        }
        self.netclasses = fresh.netclasses;
        msgs
    }

    /// Problems in these settings for this board that would otherwise go unnoticed (unknown
    /// layer or pad names, patterns that match no net).
    pub fn check(&self, board: &Board) -> Vec<String> {
        let mut w = Vec::new();
        let any_net = |pat: &str| board.nets.iter().skip(1).any(|n| glob_match(pat, &n.name));
        let any_class = |pat: &str| board.netclasses.iter().any(|c| glob_match(pat, &c.name));
        for c in &self.layers {
            if let Some(n) = c.plane_net.as_ref().filter(|n| board.net_by_name(n).is_none()) {
                w.push(format!("layer {} is a plane for net {n}, which is not on the board", c.name));
            }
            if !c.cost.is_finite() || c.cost < 1.0 {
                w.push(format!("layer {} cost {} is below 1; using 1", c.name, c.cost));
            }
        }
        for p in self.skip_nets.iter().chain(&self.only_nets) {
            if !any_net(p) {
                w.push(format!("net pattern {p:?} (skip_nets/only_nets) matches no net"));
            }
        }
        for r in &self.layer_prefs {
            for name in &r.layers {
                if !board.layers.iter().any(|l| l.eq_ignore_ascii_case(name)) {
                    w.push(format!("layer_prefs: unknown layer {name:?} (board layers: {})", board.layers.join(", ")));
                }
            }
            if !r.netclass.trim().is_empty() && !any_class(&r.netclass) {
                w.push(format!("layer_prefs: net class pattern {:?} matches no class", r.netclass));
            }
            if !r.nets.trim().is_empty() && !any_net(&r.nets) {
                w.push(format!("layer_prefs: net pattern {:?} matches no net", r.nets));
            }
            if r.layers.is_empty() && r.reference_plane.as_deref().is_none_or(|p| p.trim().is_empty()) {
                w.push("layer_prefs: a rule names neither layers nor a reference plane".to_string());
            }
        }
        for r in &self.topology {
            if r.nets.trim().is_empty() && r.netclass.trim().is_empty() {
                w.push("topology: a rule has neither a net nor a net class pattern; it is ignored".to_string());
            } else if !r.nets.trim().is_empty() && !any_net(&r.nets) {
                w.push(format!("topology: net pattern {:?} matches no net", r.nets));
            }
            if !r.root.trim().is_empty() && !board.pads.iter().any(|p| p.name == r.root.trim()) {
                w.push(format!("topology: root pad {:?} is not on the board (pads are named like \"U1.12\")", r.root));
            }
        }
        w
    }

    pub fn net_selected(&self, name: &str) -> bool {
        if self.skip_nets.iter().any(|p| glob_match(p, name)) {
            return false;
        }
        self.only_nets.is_empty() || self.only_nets.iter().any(|p| glob_match(p, name))
    }
}

/// Best grid offset for a pitch and the fraction of points that land exactly on nodes
/// (coordinates compared in whole nanometres, as KiCad stores them).
pub fn grid_alignment(pts: &[P2], pitch: f64) -> (P2, f64) {
    let p_nm = ((pitch * 1e6).round() as i64).max(1);
    let mut hist: std::collections::HashMap<(i64, i64), usize> = std::collections::HashMap::new();
    for q in pts {
        let rx = ((q.x * 1e6).round() as i64).rem_euclid(p_nm);
        let ry = ((q.y * 1e6).round() as i64).rem_euclid(p_nm);
        *hist.entry((rx, ry)).or_default() += 1;
    }
    let (&(rx, ry), &n) = hist.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))).unwrap();
    (P2::new(rx as f64 / 1e6, ry as f64 / 1e6), n as f64 / pts.len() as f64)
}

/// Case-insensitive glob match supporting `*` and `?`.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.trim().to_lowercase().chars().collect();
    let t: Vec<char> = text.to_lowercase().chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (usize::MAX, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = pi;
            mark = ti;
            pi += 1;
        } else if star != usize::MAX {
            pi = star + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn globbing() {
        assert!(glob_match("GND", "gnd"));
        assert!(glob_match("/USB_*", "/USB_D+"));
        assert!(glob_match("*VCC*", "+3V3_VCC_IO"));
        assert!(!glob_match("VCC", "VCC2"));
        assert!(glob_match("Net-(U?-*)", "Net-(U1-Pad3)"));
    }

    fn board_with_tracks(widths: &[(u32, f64)]) -> Board {
        use crate::board::{Net, Track};
        let mut b = Board::default();
        b.nets = ["", "A", "B"].iter().map(|n| Net { name: n.to_string(), code: 0, netclass: 0 }).collect();
        b.tracks = widths.iter().map(|&(net, w)| Track { id: format!("t{net}{w}"), net, layer: 0, a: P2::new(0.0, 0.0), b: P2::new(1.0, 0.0), width: w }).collect();
        b
    }

    #[test]
    fn neck_ladder_steps_down_to_the_floor() {
        let b = Board::default();
        let mut s = Settings::default();
        assert_eq!(s.neck_ladders(&b)[0], vec![0.2, 0.15, 0.1]);
        s.min_neck_width = 0.2;
        assert_eq!(s.neck_ladders(&b)[0], vec![0.2]);
        s.min_neck_width = 0.25; // the class width: no neck-down at all
        assert!(s.neck_ladders(&b)[0].is_empty());
    }

    #[test]
    fn neck_floor_raises_neck_width() {
        let b = Board::default();
        let mut s = Settings { min_track_width: 0.1, ..Settings::default() };
        assert!((s.neck_widths(&b)[0] - 0.1).abs() < 1e-9);
        s.min_neck_width = 0.15;
        assert!((s.neck_widths(&b)[0] - 0.15).abs() < 1e-9);
        s.min_neck_width = 0.4; // never wider than the class width (0.25)
        assert!((s.neck_widths(&b)[0] - 0.25).abs() < 1e-9);
    }

    #[test]
    fn forced_nets_need_both_options() {
        let b = board_with_tracks(&[(1, 0.12), (2, 0.25)]);
        let mut s = Settings { min_neck_width: 0.15, ..Settings::default() };
        assert!(s.forced_nets(&b).is_empty(), "force_reroute off");
        s.force_reroute = true;
        assert_eq!(s.forced_nets(&b), vec![1]);
        s.keep_existing = false;
        assert!(s.forced_nets(&b).is_empty(), "nothing to keep, nothing to force");
    }
}
