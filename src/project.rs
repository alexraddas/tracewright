//! KiCad project file (`.kicad_pro`) support: net classes, their rules and net assignments, so
//! the project stays the single source of net-class rules for headless routing.

use crate::board::{Board, NetClass};
use crate::settings::glob_match;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// Net classes as defined in a `.kicad_pro`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProjectNetClasses {
    pub classes: Vec<NetClass>,
    /// (pattern, class) in file order; KiCad wildcards (`*`, `?`).
    pub patterns: Vec<(String, String)>,
    /// (net name, class) explicit assignments.
    pub assignments: Vec<(String, String)>,
}

/// Parse the `net_settings` section of a `.kicad_pro` (KiCad 7 to 10). Class values a class
/// leaves unset (KiCad 9+ allows that for non-default classes) come from the Default class.
pub fn parse_netclasses(text: &str) -> Result<ProjectNetClasses> {
    let j: serde_json::Value = serde_json::from_str(text).context("not valid JSON")?;
    let ns = &j["net_settings"];
    let Some(classes) = ns["classes"].as_array() else {
        bail!("no net_settings.classes section (is this a KiCad project file?)");
    };
    let mut def = NetClass::default();
    let read = |c: &serde_json::Value, base: &NetClass| -> Result<NetClass> {
        let name = c["name"].as_str().context("net class without a name")?.to_string();
        let num = |k: &str, d: f64| -> Result<f64> {
            match &c[k] {
                v if v.is_null() => Ok(d),
                v => {
                    let x = v.as_f64().with_context(|| format!("net class {name}: {k} is not a number"))?;
                    if !(x.is_finite() && x >= 0.0) {
                        bail!("net class {name}: {k} = {x} is out of range");
                    }
                    Ok(x)
                }
            }
        };
        Ok(NetClass {
            clearance: num("clearance", base.clearance)?,
            track_width: num("track_width", base.track_width)?,
            via_diameter: num("via_diameter", base.via_diameter)?,
            via_drill: num("via_drill", base.via_drill)?,
            name,
        })
    };
    // Default first, so the other classes can inherit from it.
    if let Some(d) = classes.iter().find(|c| c["name"].as_str() == Some("Default")) {
        def = read(d, &def)?;
    }
    let mut out = ProjectNetClasses { classes: vec![def.clone()], ..Default::default() };
    for c in classes {
        if c["name"].as_str() == Some("Default") {
            continue;
        }
        let nc = read(c, &def)?;
        if nc.via_drill >= nc.via_diameter && nc.via_diameter > 0.0 {
            bail!("net class {}: via drill {} mm is not smaller than the via diameter {} mm", nc.name, nc.via_drill, nc.via_diameter);
        }
        if !out.classes.iter().any(|x| x.name == nc.name) {
            out.classes.push(nc);
        }
    }
    if let Some(ps) = ns["netclass_patterns"].as_array() {
        for p in ps {
            if let (Some(pat), Some(cls)) = (p["pattern"].as_str(), p["netclass"].as_str()) {
                out.patterns.push((pat.to_string(), cls.to_string()));
            }
        }
    }
    if let Some(a) = ns["netclass_assignments"].as_object() {
        for (net, v) in a.iter() {
            // KiCad 8: "net": "Class"; KiCad 9+: "net": ["Class", ...] (first one wins here).
            let cls = v.as_str().map(|s| s.to_string()).or_else(|| v.as_array().and_then(|a| a.first()).and_then(|x| x.as_str()).map(|s| s.to_string()));
            if let Some(cls) = cls {
                out.assignments.push((net.clone(), cls));
            }
        }
        out.assignments.sort();
    }
    Ok(out)
}

pub fn read_netclasses(path: &Path) -> Result<ProjectNetClasses> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    parse_netclasses(&text).with_context(|| format!("parse net classes from {}", path.display()))
}

/// Apply project net classes to a board: class values by name (new classes are added), then net
/// assignments (explicit assignment, else the first matching pattern, else unchanged).
/// Returns log lines describing what changed.
pub fn apply_netclasses(board: &mut Board, pnc: &ProjectNetClasses) -> Vec<String> {
    let mut log = Vec::new();
    if board.netclasses.is_empty() {
        board.netclasses.push(NetClass::default());
    }
    for nc in &pnc.classes {
        match board.netclasses.iter_mut().find(|x| x.name == nc.name) {
            Some(x) => {
                if x != nc {
                    log.push(format!(
                        "net class {}: clearance {} / track {} / via {}/{} mm from the project (board had {} / {} / {}/{})",
                        nc.name, nc.clearance, nc.track_width, nc.via_diameter, nc.via_drill, x.clearance, x.track_width, x.via_diameter, x.via_drill
                    ));
                    *x = nc.clone();
                }
            }
            None => {
                log.push(format!("net class {}: added from the project", nc.name));
                board.netclasses.push(nc.clone());
            }
        }
    }
    let idx = |board: &Board, name: &str| board.netclasses.iter().position(|c| c.name == name);
    let mut moved = 0usize;
    for i in 1..board.nets.len() {
        let name = board.nets[i].name.clone();
        let want = pnc
            .assignments
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, c)| c.as_str())
            .or_else(|| pnc.patterns.iter().find(|(p, _)| glob_match(p, &name)).map(|(_, c)| c.as_str()));
        if let Some(c) = want {
            match idx(board, c) {
                Some(ci) if board.nets[i].netclass != ci => {
                    board.nets[i].netclass = ci;
                    moved += 1;
                }
                Some(_) => {}
                None => log.push(format!("net {name}: the project assigns unknown net class {c}; left unchanged")),
            }
        }
    }
    if moved > 0 {
        log.push(format!("{moved} net(s) assigned to a different net class by the project's assignments/patterns"));
    }
    log
}

/// Find the `.kicad_pro` for a board JSON: next to the `.kicad_pcb` named in the board (as
/// written by tools/kicad_dump.py), else the single `.kicad_pro` next to the board JSON.
pub fn find_project(board_json: &Path, board: &Board) -> Option<PathBuf> {
    let base = board_json.parent().unwrap_or(Path::new("."));
    if !board.name.is_empty() {
        let named = Path::new(&board.name);
        for cand in [named.with_extension("kicad_pro"), base.join(named.file_name().unwrap_or_default()).with_extension("kicad_pro")] {
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let same = board_json.with_extension("kicad_pro");
    if same.is_file() {
        return Some(same);
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(base).ok()?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "kicad_pro")).collect();
    found.sort();
    if found.len() == 1 { found.pop() } else { None }
}
