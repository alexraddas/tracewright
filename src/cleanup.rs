//! Removal of copper that does not connect anything: track runs that dead-end and vias that
//! touch copper on at most one layer (e.g. escape vias that ended up unused). An item is only
//! removed when everything it touches stays connected without it, so removing it can never
//! disconnect anything; pruning repeats until nothing changes. Existing tracks whose end hangs
//! free beyond the last point anything touches are shortened instead (replaced by a routed
//! segment), so no track end is left dangling.

use crate::board::NetId;
use crate::drc::{Index, Item, ItemKind, Seg, ViaOut, collect_items};
use crate::geom::Shape;
use crate::settings::Settings;

const TOUCH: f64 = 1e-4;

/// Result of `prune`.
#[derive(Clone, Debug, Default)]
pub struct Pruned {
    pub segs: Vec<Seg>,
    pub vias: Vec<ViaOut>,
    /// KiCad ids of existing tracks/vias removed (to delete when applying).
    pub removed_ids: Vec<String>,
    /// Number of routed segments and vias removed.
    pub new_removed: usize,
    pub existing_removed: usize,
    /// Existing tracks replaced by a shorter routed segment (their dead-end part cut off).
    pub trimmed: usize,
}

/// Prune dangling copper. `new_too` prunes routed segs/vias, `existing_too` prunes existing
/// tracks/vias (with an id) of nets for which `selected` is true. `planes` lists plane layers
/// and their nets: a via of a plane net on its plane's copper counts as connected there, given
/// as (layer, net, plane polygons; empty = whole layer).
#[allow(clippy::too_many_arguments)]
pub fn prune(
    board: &crate::board::Board,
    settings: &Settings,
    segs: &[Seg],
    vias: &[ViaOut],
    planes: &[(usize, NetId, Vec<crate::geom::Polygon>)],
    new_too: bool,
    existing_too: bool,
    selected: &dyn Fn(NetId) -> bool,
) -> Pruned {
    let items: Vec<Item> = collect_items(board, settings, segs, vias, true)
        .into_iter()
        .filter(|it| matches!(it.kind, ItemKind::Pad | ItemKind::Track | ItemKind::Via | ItemKind::NewTrack | ItemKind::NewVia) && it.net != 0)
        .collect();
    // Arcs come in as several segments sharing one KiCad id: never delete part of one.
    let mut id_count: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for t in &board.tracks {
        *id_count.entry(t.id.as_str()).or_default() += 1;
    }
    let single = |id: &str| !id.is_empty() && id_count.get(id).copied().unwrap_or(0) <= 1;
    let removable: Vec<bool> = items
        .iter()
        .map(|it| match it.kind {
            ItemKind::NewTrack | ItemKind::NewVia => new_too,
            ItemKind::Track => existing_too && selected(it.net) && single(&board.tracks[it.src].id),
            ItemKind::Via => existing_too && selected(it.net) && !board.vias[it.src].id.is_empty(),
            _ => false,
        })
        .collect();
    let index = Index::new(items, 2.0);
    let items = &index.items;
    let n = items.len();
    let mut alive = vec![true; n];
    let contacts = |i: usize, alive: &[bool]| -> Vec<usize> {
        let it = &items[i];
        index
            .query(&it.shape.bbox().expand(TOUCH * 2.0))
            .into_iter()
            .map(|j| j as usize)
            .filter(|&j| j != i && alive[j] && items[j].net == it.net && items[j].layers & it.layers != 0 && it.shape.shape_dist(&items[j].shape) <= TOUCH)
            .collect()
    };
    // Everything `i` touches is connected without it: directly touching one another.
    let joined_without = |c: &[usize]| -> bool {
        if c.len() <= 1 {
            return true;
        }
        let mut dsu = crate::drc::Dsu::new(c.len());
        for x in 0..c.len() {
            for y in x + 1..c.len() {
                let (p, q) = (&items[c[x]], &items[c[y]]);
                if p.layers & q.layers != 0 && p.shape.shape_dist(&q.shape) <= TOUCH {
                    dsu.union(x, y);
                }
            }
        }
        (1..c.len()).all(|x| dsu.find(x) == dsu.find(0))
    };
    let dead_end = |i: usize, alive: &[bool]| -> bool {
        let it = &items[i];
        let c = contacts(i, alive);
        if !joined_without(&c) {
            return false; // it is the only link between some of the copper it touches
        }
        match &it.shape {
            Shape::Segment { a, b, r } => {
                let (mut at_a, mut at_b) = (false, false);
                for &j in &c {
                    let o = &items[j].shape;
                    let ta = o.shape_dist(&Shape::Circle { c: *a, r: *r }) <= TOUCH;
                    let tb = o.shape_dist(&Shape::Circle { c: *b, r: *r }) <= TOUCH;
                    if !ta && !tb {
                        return false; // something joins the middle of this track
                    }
                    at_a |= ta;
                    at_b |= tb;
                }
                !(at_a && at_b)
            }
            Shape::Circle { c: centre, .. } => {
                let mut layers = 0u64;
                for &j in &c {
                    layers |= items[j].layers & it.layers;
                }
                for (pl, net, polys) in planes {
                    if *net == it.net && it.layers & (1u64 << pl) != 0 && (polys.is_empty() || polys.iter().any(|p| p.contains(*centre))) {
                        layers |= 1u64 << pl;
                    }
                }
                layers.count_ones() <= 1
            }
            Shape::Polygon { .. } => false,
        }
    };
    let mut work: Vec<usize> = (0..n).filter(|&i| removable[i]).rev().collect();
    let mut queued = removable.clone();
    while let Some(i) = work.pop() {
        queued[i] = false;
        if !alive[i] || !dead_end(i, &alive) {
            continue;
        }
        let c = contacts(i, &alive);
        alive[i] = false;
        for j in c {
            if removable[j] && alive[j] && !queued[j] {
                queued[j] = true;
                work.push(j);
            }
        }
    }
    // Existing tracks that stay but hang free past their last contact: cut back to the copper.
    let mut trims: Vec<(usize, Seg)> = Vec::new();
    for i in 0..n {
        let it = &items[i];
        if !alive[i] || !removable[i] || it.kind != ItemKind::Track {
            continue;
        }
        let Shape::Segment { a, b, r } = it.shape else { continue };
        let len = a.dist(b);
        if len < 1e-6 {
            continue;
        }
        let c = contacts(i, &alive);
        if c.is_empty() {
            continue;
        }
        let steps = ((len / 0.005).ceil() as usize).clamp(8, 4000);
        let at = |k: usize| a + (b - a) * (k as f64 / steps as f64);
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &j in &c {
            for k in 0..=steps {
                if items[j].shape.shape_dist(&Shape::Circle { c: at(k), r }) <= TOUCH {
                    lo = lo.min(k);
                    hi = hi.max(k);
                }
            }
        }
        if lo == usize::MAX || (lo == 0 && hi == steps) || hi <= lo {
            continue;
        }
        let t = &board.tracks[it.src];
        trims.push((i, Seg { net: t.net, layer: t.layer, a: at(lo), b: at(hi), width: t.width }));
    }
    for (i, _) in &trims {
        alive[*i] = false;
    }
    let mut out = Pruned::default();
    out.trimmed = trims.len();
    let mut keep_seg = vec![true; segs.len()];
    let mut keep_via = vec![true; vias.len()];
    for (i, it) in items.iter().enumerate() {
        if alive[i] {
            continue;
        }
        match it.kind {
            ItemKind::NewTrack => keep_seg[it.src] = false,
            ItemKind::NewVia => keep_via[it.src] = false,
            ItemKind::Track => out.removed_ids.push(board.tracks[it.src].id.clone()),
            ItemKind::Via => out.removed_ids.push(board.vias[it.src].id.clone()),
            _ => {}
        }
    }
    out.segs = segs.iter().zip(&keep_seg).filter(|(_, k)| **k).map(|(s, _)| s.clone()).collect();
    out.vias = vias.iter().zip(&keep_via).filter(|(_, k)| **k).map(|(v, _)| v.clone()).collect();
    out.new_removed = (segs.len() - out.segs.len()) + (vias.len() - out.vias.len());
    out.segs.extend(trims.into_iter().map(|(_, s)| s));
    out.removed_ids.sort();
    out.removed_ids.dedup();
    out.existing_removed = out.removed_ids.len() - out.trimmed;
    out
}
