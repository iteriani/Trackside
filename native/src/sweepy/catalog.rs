//! Embedded Sweepy catalogs (races, Grand Live squares, Parent Farmer schedules/filters/events/skills,
//! trainee names, and terminal skill knapsack optimizer).

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;

use serde_json::Value as J;

const PARENT_RACES_JSON: &str = include_str!("../../../data/sweepy_parent_races.json");
const PARENT_EVENTS_JSON: &str = include_str!("../../../data/sweepy_parent_events.json");
const SKILL_CATALOG_JSON: &str = include_str!("../../../data/sweepy_skill_catalog.json");
const CHARA_NAMES_JSON: &str = include_str!("../../../data/sweepy_chara_names.json");
const RACES_JSON: &str = include_str!("../../../data/sweepy_races.json");
const SQUARES_JSON: &str = include_str!("../../../data/sweepy_squares.json");
const CAREER_GOALS_JSON: &str = include_str!("../../../data/sweepy_career_goals.json");

#[derive(Debug, Clone)]
pub struct CareerGoalEntry {
    pub turn: i64,
    pub kind: i64,    // 1=mandatory race, 2=grade placement count, 3=fans
    pub cond_id: i64, // program_id (kind=1) or grade (kind=2)
    pub req1: i64,    // placement target (kind=1/2) or fan count (kind=3)
    pub req2: i64,    // race count (kind=2)
}

#[derive(Debug, Clone)]
pub struct RaceInfo {
    pub program_id: i64,
    pub name: String,
    pub grade: String,
    pub track: String,
    pub distance: i64,
    pub ground: String,
    pub need_fans: i64,
    pub first_place_fans: i64,
}

#[derive(Debug, Clone)]
pub struct SquareInfo {
    pub title: String,
    pub effect: String,
    pub kind: String,
}

#[derive(Debug, Clone)]
pub struct FilterOption {
    pub bit: u32,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct FilterRow {
    pub key: String,
    pub label: String,
    pub options: Vec<FilterOption>,
}

#[derive(Debug, Clone)]
pub struct SchedulePreset {
    pub slug: String,
    pub label: String,
    pub schedule: BTreeMap<String, i64>,
}

#[derive(Debug, Clone)]
pub struct ScheduleRace {
    pub program_id: i64,
    pub name: String,
    pub grade: i64,       // 100=G1, 200=G2, 300=G3, 400=OP
    pub grade_label: String,
    pub distance: i64,
    pub dist_cat: i64,    // 0=Sprint, 1=Mile, 2=Medium, 3=Long
    pub ground: i64,      // 1=Turf, 2=Dirt
    pub track: String,
    pub need_fans: i64,
    pub fans_1st: i64,
    pub filly_only: bool,
}

#[derive(Debug, Clone)]
pub struct ScheduleTurn {
    pub turn: i64,
    pub year: i64,        // 1=Junior, 2=Classic, 3=Senior
    pub label: String,    // e.g. "Classic Apr Early"
    pub races: Vec<ScheduleRace>,
}

#[derive(Debug, Clone)]
pub struct ParentSkillMeta {
    pub sid: i64,
    pub name: String,
    pub rarity: i32,
}

#[derive(Debug, Clone)]
pub struct ParentChoiceMeta {
    pub summary: String,
    pub skill_ids: Vec<i64>,
}

#[derive(Debug, Clone)]
pub struct ParentEventMeta {
    pub sid: i64,
    pub title: String,
    pub kind: String,
    pub owners: Vec<i64>,
    pub choices: Vec<ParentChoiceMeta>,
    pub down_skills: Vec<i64>,
}

#[derive(Debug, Clone)]
pub struct DeckEventRecord {
    pub key: String,
    pub title: String,
    pub owner_label: String,
    pub choices: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct SkillCatalogEntry {
    pub skill_id: i32,
    pub rarity: i32,
    pub group_id: i32,
    pub tier: i32,
    pub base_cost: i32,
}

pub struct SweepyCatalog {
    pub chara_names: HashMap<i64, String>,
    pub races: HashMap<i64, RaceInfo>,
    pub squares: HashMap<i64, SquareInfo>,
    pub skill_names: HashMap<i64, String>,
    pub skill_entries: HashMap<i32, SkillCatalogEntry>,
    pub skill_groups: HashMap<i32, Vec<SkillCatalogEntry>>,

    pub filter_rows: Vec<FilterRow>,
    pub schedule_presets: Vec<SchedulePreset>,
    pub schedule_turns: Vec<ScheduleTurn>,
    pub valid_turn_programs: HashMap<i64, HashSet<i64>>,

    pub parent_skills: Vec<ParentSkillMeta>,
    pub parent_skill_map: HashMap<i64, ParentSkillMeta>,
    pub parent_supports: HashMap<i64, (String, Vec<i64>)>,
    pub support_specialties: HashMap<i64, usize>,
    pub parent_trainees: HashMap<i64, (String, Vec<i64>)>,
    pub parent_events: HashMap<String, ParentEventMeta>,
    pub parent_overrides: HashMap<String, ParentEventMeta>,
    pub override_sids: HashSet<String>,
    pub universal_trainee_events: HashMap<i64, ParentEventMeta>,
    pub career_goals: HashMap<i64, Vec<CareerGoalEntry>>,
}

fn parse_event_meta(v: &J) -> Option<ParentEventMeta> {
    let obj = v.as_object()?;
    let sid = obj.get("sid").and_then(|x| x.as_i64()).unwrap_or(0);
    let title = obj.get("title").and_then(|x| x.as_str()).unwrap_or("").to_string();
    let kind = obj.get("kind").and_then(|x| x.as_str()).unwrap_or("").to_string();
    let owners = obj
        .get("owners")
        .and_then(|x| x.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
        .unwrap_or_default();
    let mut choices = Vec::new();
    if let Some(arr) = obj.get("ch").and_then(|x| x.as_array()) {
        for c in arr {
            let summary = c.get("s").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
            let mut skill_ids = Vec::new();
            if let Some(sk) = c.get("sk").and_then(|x| x.as_array()) {
                for row in sk {
                    if let Some(id) = row.as_array().and_then(|r| r.first()).and_then(|x| x.as_i64()) {
                        skill_ids.push(id);
                    }
                }
            }
            choices.push(ParentChoiceMeta { summary, skill_ids });
        }
    }
    let mut down_skills = Vec::new();
    if let Some(arr) = obj.get("down").and_then(|x| x.as_array()) {
        for row in arr {
            if let Some(id) = row.as_array().and_then(|r| r.first()).and_then(|x| x.as_i64()) {
                down_skills.push(id);
            }
        }
    }
    Some(ParentEventMeta {
        sid,
        title,
        kind,
        owners,
        choices,
        down_skills,
    })
}

pub fn catalog() -> &'static SweepyCatalog {
    static CAT: OnceLock<SweepyCatalog> = OnceLock::new();
    CAT.get_or_init(|| {
        let mut chara_names = HashMap::new();
        if let Ok(J::Object(map)) = serde_json::from_str::<J>(CHARA_NAMES_JSON) {
            for (k, v) in map {
                if let (Ok(id), Some(name)) = (k.parse::<i64>(), v.as_str()) {
                    chara_names.insert(id, name.to_string());
                }
            }
        }

        let mut races = HashMap::new();
        if let Ok(J::Object(map)) = serde_json::from_str::<J>(RACES_JSON) {
            for (k, v) in map {
                if let (Ok(pid), Some(obj)) = (k.parse::<i64>(), v.as_object()) {
                    races.insert(
                        pid,
                        RaceInfo {
                            program_id: pid,
                            name: obj.get("n").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                            grade: obj.get("g").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                            track: obj.get("tr").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                            distance: obj.get("d").and_then(|x| x.as_i64()).unwrap_or(0),
                            ground: obj.get("gr").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                            need_fans: obj.get("nf").and_then(|x| x.as_i64()).unwrap_or(0),
                            first_place_fans: obj.get("f1").and_then(|x| x.as_i64()).unwrap_or(0),
                        },
                    );
                }
            }
        }

        let mut squares = HashMap::new();
        if let Ok(J::Object(map)) = serde_json::from_str::<J>(SQUARES_JSON) {
            for (k, v) in map {
                if let (Ok(sq_id), Some(obj)) = (k.parse::<i64>(), v.as_object()) {
                    squares.insert(
                        sq_id,
                        SquareInfo {
                            title: obj.get("t").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                            effect: obj.get("e").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                            kind: obj.get("k").and_then(|x| x.as_str()).unwrap_or("lesson").to_string(),
                        },
                    );
                }
            }
        }

        let mut skill_names = HashMap::new();
        let mut skill_entries: HashMap<i32, SkillCatalogEntry> = HashMap::new();
        let mut skill_groups: HashMap<i32, Vec<SkillCatalogEntry>> = HashMap::new();
        if let Ok(J::Object(root)) = serde_json::from_str::<J>(SKILL_CATALOG_JSON) {
            if let Some(J::Object(names)) = root.get("names") {
                for (k, v) in names {
                    if let (Ok(sid), Some(nm)) = (k.parse::<i64>(), v.as_str()) {
                        skill_names.insert(sid, nm.to_string());
                    }
                }
            }
            if let Some(J::Array(rows)) = root.get("skills") {
                for row in rows {
                    let Some(arr) = row.as_array() else { continue };
                    if arr.len() < 6 {
                        continue;
                    }
                    let sid = arr[0].as_i64().unwrap_or(0) as i32;
                    let rarity = arr[1].as_i64().unwrap_or(0) as i32;
                    let group_id = arr[2].as_i64().unwrap_or(0) as i32;
                    let tier = arr[3].as_i64().unwrap_or(0) as i32;
                    let base_cost = arr[5].as_i64().unwrap_or(0) as i32;
                    if sid > 0 && group_id > 0 {
                        let entry = SkillCatalogEntry {
                            skill_id: sid,
                            rarity,
                            group_id,
                            tier,
                            base_cost,
                        };
                        skill_entries.insert(sid, entry);
                        if tier > 0 {
                            skill_groups.entry(group_id).or_default().push(entry);
                        }
                    }
                }
                for tiers in skill_groups.values_mut() {
                    tiers.sort_by_key(|e| (e.tier, e.rarity, e.skill_id));
                }
            }
        }

        let mut filter_rows = Vec::new();
        let mut schedule_presets = Vec::new();
        let mut schedule_turns = Vec::new();
        let mut valid_turn_programs: HashMap<i64, HashSet<i64>> = HashMap::new();
        if let Ok(J::Object(pr)) = serde_json::from_str::<J>(PARENT_RACES_JSON) {
            if let Some(arr) = pr.get("filter_rows").and_then(|x| x.as_array()) {
                for r in arr {
                    let key = r.get("key").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let label = r.get("label").and_then(|x| x.as_str()).unwrap_or(&key).to_string();
                    let mut opts = Vec::new();
                    if let Some(oarr) = r.get("options").and_then(|x| x.as_array()) {
                        for (idx, o) in oarr.iter().enumerate() {
                            let bit = o.get("bit").and_then(|x| x.as_u64()).unwrap_or(idx as u64) as u32;
                            let olbl = o.get("label").and_then(|x| x.as_str()).unwrap_or("").to_string();
                            opts.push(FilterOption { bit, label: olbl });
                        }
                    }
                    filter_rows.push(FilterRow { key, label, options: opts });
                }
            }
            if let Some(arr) = pr.get("schedule_presets").and_then(|x| x.as_array()) {
                for p in arr {
                    let slug = p.get("slug").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let label = p.get("label").and_then(|x| x.as_str()).unwrap_or(&slug).to_string();
                    let mut sched = BTreeMap::new();
                    if let Some(smap) = p.get("schedule").and_then(|x| x.as_object()) {
                        for (tk, pv) in smap {
                            if let Some(pid) = pv.as_i64() {
                                sched.insert(tk.clone(), pid);
                            }
                        }
                    }
                    schedule_presets.push(SchedulePreset { slug, label, schedule: sched });
                }
            }
            if let Some(arr) = pr.get("turns").and_then(|x| x.as_array()) {
                for trow in arr {
                    let t = trow.get("turn").and_then(|x| x.as_i64()).unwrap_or(0);
                    if !(13..=72).contains(&t) {
                        continue;
                    }
                    let year = trow.get("year").and_then(|x| x.as_i64()).unwrap_or(if t <= 24 {
                        1
                    } else if t <= 48 {
                        2
                    } else {
                        3
                    });
                    let label = trow
                        .get("label")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string();
                    let mut pids = HashSet::new();
                    let mut turn_races = Vec::new();
                    if let Some(rlist) = trow.get("races").and_then(|x| x.as_array()) {
                        for r in rlist {
                            if let Some(pid) = r.get("program_id").and_then(|x| x.as_i64()) {
                                let grade = r.get("grade").and_then(|x| x.as_i64()).unwrap_or(400);
                                // Strictly enforce G1 (100), G2 (200), G3 (300) only in the voluntary race schedule catalog.
                                if pid > 0 && matches!(grade, 100 | 200 | 300) {
                                    pids.insert(pid);
                                    let grade_label = r
                                        .get("grade_label")
                                        .and_then(|x| x.as_str())
                                        .unwrap_or(match grade {
                                            100 => "G1",
                                            200 => "G2",
                                            _ => "G3",
                                        })
                                        .to_string();
                                    let name = r
                                        .get("name")
                                        .and_then(|x| x.as_str())
                                        .unwrap_or("")
                                        .to_string();
                                    let distance = r.get("distance").and_then(|x| x.as_i64()).unwrap_or(0);
                                    let dist_cat = r.get("dist_cat").and_then(|x| x.as_i64()).unwrap_or(0);
                                    let ground = r.get("ground").and_then(|x| x.as_i64()).unwrap_or(1);
                                    let track = r.get("track").and_then(|x| x.as_str()).unwrap_or("").to_string();
                                    let need_fans = r.get("need_fans").and_then(|x| x.as_i64()).unwrap_or(0);
                                    let fans_1st = r.get("fans_1st").and_then(|x| x.as_i64()).unwrap_or(0);
                                    let filly_only = r.get("filly_only").and_then(|x| x.as_bool()).unwrap_or(false);
                                    turn_races.push(ScheduleRace {
                                        program_id: pid,
                                        name,
                                        grade,
                                        grade_label,
                                        distance,
                                        dist_cat,
                                        ground,
                                        track,
                                        need_fans,
                                        fans_1st,
                                        filly_only,
                                    });
                                }
                            }
                        }
                    }
                    if !pids.is_empty() {
                        valid_turn_programs.insert(t, pids);
                        turn_races.sort_by(|a, b| {
                            a.grade
                                .cmp(&b.grade)
                                .then_with(|| b.fans_1st.cmp(&a.fans_1st))
                                .then_with(|| a.name.cmp(&b.name))
                        });
                        schedule_turns.push(ScheduleTurn {
                            turn: t,
                            year,
                            label,
                            races: turn_races,
                        });
                    }
                }
                schedule_turns.sort_by_key(|st| st.turn);
            }
        }

        let mut parent_skills = Vec::new();
        let mut parent_skill_map = HashMap::new();
        let mut parent_supports = HashMap::new();
        let mut support_specialties = HashMap::new();
        let mut parent_trainees = HashMap::new();
        let mut parent_events = HashMap::new();
        let mut parent_overrides = HashMap::new();
        let mut override_sids = HashSet::new();
        if let Ok(J::Object(pe)) = serde_json::from_str::<J>(PARENT_EVENTS_JSON) {
            if let Some(J::Object(smap)) = pe.get("skills") {
                for (k, v) in smap {
                    if let Ok(sid) = k.parse::<i64>() {
                        let name = v.get("n").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let rarity = v.get("r").and_then(|x| x.as_i64()).unwrap_or(1) as i32;
                        let meta = ParentSkillMeta { sid, name: name.clone(), rarity };
                        skill_names.entry(sid).or_insert(name);
                        parent_skill_map.insert(sid, meta.clone());
                        parent_skills.push(meta);
                    }
                }
                parent_skills.sort_by(|a, b| b.rarity.cmp(&a.rarity).then(a.name.cmp(&b.name)));
            }
            if let Some(J::Object(sups)) = pe.get("supports") {
                for (k, v) in sups {
                    if let Ok(id) = k.parse::<i64>() {
                        let nm = v.get("n").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let evs = v
                            .get("ev")
                            .and_then(|x| x.as_array())
                            .map(|a| {
                                a.iter()
                                    .filter_map(|x| x.as_str().and_then(|s| s.parse::<i64>().ok()).or_else(|| x.as_i64()))
                                    .collect()
                            })
                            .unwrap_or_default();
                        if let Some(spec) = v.get("t").and_then(|x| x.as_str()).and_then(|t| match t {
                            "SPD" => Some(0usize),
                            "STA" => Some(1),
                            "POW" => Some(2),
                            "GUT" => Some(3),
                            "WIT" => Some(4),
                            _ => None,
                        }) {
                            support_specialties.insert(id, spec);
                        }
                        parent_supports.insert(id, (nm, evs));
                    }
                }
            }
            if let Some(J::Object(trs)) = pe.get("trainees") {
                for (k, v) in trs {
                    if let Ok(id) = k.parse::<i64>() {
                        let nm = v.get("n").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let evs = v
                            .get("ev")
                            .and_then(|x| x.as_array())
                            .map(|a| {
                                a.iter()
                                    .filter_map(|x| x.as_str().and_then(|s| s.parse::<i64>().ok()).or_else(|| x.as_i64()))
                                    .collect()
                            })
                            .unwrap_or_default();
                        parent_trainees.insert(id, (nm, evs));
                    }
                }
            }
            if let Some(J::Object(evs)) = pe.get("events") {
                for (k, v) in evs {
                    if let Some(meta) = parse_event_meta(v) {
                        parent_events.insert(k.clone(), meta);
                    }
                }
            }
            if let Some(J::Object(ovs)) = pe.get("overrides") {
                for (k, v) in ovs {
                    if let Some(meta) = parse_event_meta(v) {
                        if let Some((sid_part, _)) = k.split_once(':') {
                            override_sids.insert(sid_part.to_string());
                        }
                        parent_overrides.insert(k.clone(), meta);
                    }
                }
            }
        }

        let mut career_goals: HashMap<i64, Vec<CareerGoalEntry>> = HashMap::new();
        if let Ok(J::Object(cg_map)) = serde_json::from_str::<J>(CAREER_GOALS_JSON) {
            for (k, v) in cg_map {
                let Ok(cid) = k.parse::<i64>() else { continue };
                let Some(arr) = v.as_array() else { continue };
                let mut list = Vec::new();
                for row in arr {
                    let Some(r) = row.as_array() else { continue };
                    if r.len() < 5 {
                        continue;
                    }
                    let turn = r[0].as_i64().unwrap_or(0);
                    let kind = r[1].as_i64().unwrap_or(0);
                    let cond_id = r[2].as_i64().unwrap_or(0);
                    let req1 = r[3].as_i64().unwrap_or(0);
                    let req2 = r[4].as_i64().unwrap_or(0);
                    if turn > 0 && kind > 0 {
                        list.push(CareerGoalEntry {
                            turn,
                            kind,
                            cond_id,
                            req1,
                            req2,
                        });
                    }
                }
                if !list.is_empty() {
                    career_goals.insert(cid, list);
                }
            }
        }

        let mut universal_trainee_events = HashMap::new();
        // Universal 501xxxNNN trainee events shared identically across all trainees (missing from sweepy_parent_events.json).
        universal_trainee_events.insert(
            720,
            ParentEventMeta {
                sid: 720,
                title: "Just an Acupuncturist, No Worries! ☆".into(),
                kind: "trainee".into(),
                owners: Vec::new(),
                choices: vec![
                    ParentChoiceMeta {
                        summary: "RNG (~30%): All +20 | Fail (~70%): All -15, Mood -2, Night Owl".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "RNG (~50%): Corner Recovery ○ +1, Straightaway Recovery +1 | Fail (~50%): EN -20, Mood -2".into(),
                        skill_ids: vec![200352, 200342],
                    },
                    ParentChoiceMeta {
                        summary: "RNG (~70%): Max EN +12, EN +40, Heal debuffs | Fail (~30%): EN -20, Mood -2, Practice Poor".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "RNG (~85%): Charming ○, EN +20, Mood +1 | Fail (~15%): EN -10, Mood -1, Practice Poor".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "EN +10 (100% safe)".into(),
                        skill_ids: Vec::new(),
                    },
                ],
                down_skills: Vec::new(),
            },
        );
        universal_trainee_events.insert(
            715,
            ParentEventMeta {
                sid: 715,
                title: "Extra Training".into(),
                kind: "trainee".into(),
                owners: Vec::new(),
                choices: vec![
                    ParentChoiceMeta {
                        summary: "EN -5, Stat +5".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "EN +5".into(),
                        skill_ids: Vec::new(),
                    },
                ],
                down_skills: Vec::new(),
            },
        );
        universal_trainee_events.insert(
            102,
            ParentEventMeta {
                sid: 102,
                title: "New Year's Shrine Visit".into(),
                kind: "trainee".into(),
                owners: Vec::new(),
                choices: vec![
                    ParentChoiceMeta {
                        summary: "EN +30".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "All +5".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "SP +35".into(),
                        skill_ids: Vec::new(),
                    },
                ],
                down_skills: Vec::new(),
            },
        );
        universal_trainee_events.insert(
            101,
            ParentEventMeta {
                sid: 101,
                title: "New Year's Resolutions".into(),
                kind: "trainee".into(),
                owners: Vec::new(),
                choices: vec![
                    ParentChoiceMeta {
                        summary: "STA +15".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "EN +20".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "SP +20".into(),
                        skill_ids: Vec::new(),
                    },
                ],
                down_skills: Vec::new(),
            },
        );
        universal_trainee_events.insert(
            104,
            ParentEventMeta {
                sid: 104,
                title: "At Summer Camp (Year 2)".into(),
                kind: "trainee".into(),
                owners: Vec::new(),
                choices: vec![
                    ParentChoiceMeta {
                        summary: "POW +10".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "GUT +10".into(),
                        skill_ids: Vec::new(),
                    },
                ],
                down_skills: Vec::new(),
            },
        );
        universal_trainee_events.insert(
            708,
            ParentEventMeta {
                sid: 708,
                title: "Victory!".into(),
                kind: "trainee".into(),
                owners: Vec::new(),
                choices: vec![
                    ParentChoiceMeta {
                        summary: "EN -15".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "RNG: EN -12".into(),
                        skill_ids: Vec::new(),
                    },
                ],
                down_skills: Vec::new(),
            },
        );
        universal_trainee_events.insert(
            709,
            ParentEventMeta {
                sid: 709,
                title: "Solid Showing".into(),
                kind: "trainee".into(),
                owners: Vec::new(),
                choices: vec![
                    ParentChoiceMeta {
                        summary: "EN -20".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "RNG: EN -15".into(),
                        skill_ids: Vec::new(),
                    },
                ],
                down_skills: Vec::new(),
            },
        );
        universal_trainee_events.insert(
            710,
            ParentEventMeta {
                sid: 710,
                title: "Defeat".into(),
                kind: "trainee".into(),
                owners: Vec::new(),
                choices: vec![
                    ParentChoiceMeta {
                        summary: "EN -25".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "RNG: EN -20".into(),
                        skill_ids: Vec::new(),
                    },
                ],
                down_skills: Vec::new(),
            },
        );
        universal_trainee_events.insert(
            713,
            ParentEventMeta {
                sid: 713,
                title: "Get Well Soon!".into(),
                kind: "trainee".into(),
                owners: Vec::new(),
                choices: vec![
                    ParentChoiceMeta {
                        summary: "Mood -1, Stat -5".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "RNG: Mood -1, Stat -5 | Fail: Mood -1, Stat -10, Practice Poor".into(),
                        skill_ids: Vec::new(),
                    },
                ],
                down_skills: Vec::new(),
            },
        );
        universal_trainee_events.insert(
            714,
            ParentEventMeta {
                sid: 714,
                title: "Don't Overdo It!".into(),
                kind: "trainee".into(),
                owners: Vec::new(),
                choices: vec![
                    ParentChoiceMeta {
                        summary: "EN +10, Mood -2, Stat -10".into(),
                        skill_ids: Vec::new(),
                    },
                    ParentChoiceMeta {
                        summary: "RNG: EN +10, Mood -1 | Fail: Mood -3, Stat -10, Practice Poor".into(),
                        skill_ids: Vec::new(),
                    },
                ],
                down_skills: Vec::new(),
            },
        );

        SweepyCatalog {
            chara_names,
            races,
            squares,
            skill_names,
            skill_entries,
            skill_groups,
            filter_rows,
            schedule_presets,
            schedule_turns,
            valid_turn_programs,
            parent_skills,
            parent_skill_map,
            parent_supports,
            support_specialties,
            parent_trainees,
            parent_events,
            parent_overrides,
            override_sids,
            universal_trainee_events,
            career_goals,
        }
    })
}

impl SweepyCatalog {
    pub fn chara_name(&self, card_id: i64) -> String {
        if let Some(nm) = self.chara_names.get(&card_id) {
            return nm.clone();
        }
        let fallback = crate::names::chara_name(card_id);
        if !fallback.is_empty() {
            return fallback;
        }
        // Alt costume fallback: e.g. 101602 -> 101601 (Narita Brian), 106702 -> 106701 (Satono Diamond)
        if card_id >= 10000 {
            let base_card = (card_id / 100) * 100 + 1;
            if base_card != card_id {
                if let Some(nm) = self.chara_names.get(&base_card) {
                    return nm.clone();
                }
                let fb_base = crate::names::chara_name(base_card);
                if !fb_base.is_empty() {
                    return fb_base;
                }
            }
        }
        format!("Trainee #{card_id}")
    }

    pub fn skill_name(&self, skill_id: i64) -> String {
        if let Some(nm) = self.skill_names.get(&skill_id) {
            return nm.clone();
        }
        format!("Skill #{skill_id}")
    }

    pub fn skill_entry(&self, skill_id: i32) -> Option<&SkillCatalogEntry> {
        self.skill_entries.get(&skill_id)
    }

    pub fn skill_group_tiers(&self, group_id: i32) -> &[SkillCatalogEntry] {
        self.skill_groups
            .get(&group_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Map support card ID to stat facility specialty index (`0=SPD, 1=STA, 2=POW, 3=GUT, 4=WIT`).
    /// Returns `None` for Pal/Group cards (e.g. `30137` Progenitors & Guides) or unknown IDs.
    pub fn support_card_specialty(&self, support_card_id: i64) -> Option<usize> {
        self.support_specialties.get(&support_card_id).copied()
    }

    pub fn race_info(&self, program_id: i64) -> RaceInfo {
        self.races.get(&program_id).cloned().unwrap_or(RaceInfo {
            program_id,
            name: format!("Race #{program_id}"),
            grade: String::new(),
            track: String::new(),
            distance: 0,
            ground: String::new(),
            need_fans: 0,
            first_place_fans: 0,
        })
    }

    pub fn square_info(&self, square_id: i64) -> SquareInfo {
        self.squares.get(&square_id).cloned().unwrap_or(SquareInfo {
            title: format!("Square #{square_id}"),
            effect: String::new(),
            kind: "lesson".into(),
        })
    }

    pub fn story_name(&self, story_id: i64) -> String {
        let canonical = if story_id == 400_005_430 { 400_005_105 } else { story_id };
        let from_ts = crate::event_titles::event_title(canonical);
        if !from_ts.is_empty() {
            return from_ts;
        }
        if let Some(ev) = self.parent_events.get(&canonical.to_string()) {
            if !ev.title.is_empty() {
                return ev.title.clone();
            }
        }
        format!("Event #{story_id}")
    }

    pub fn career_goals_for_card(&self, card_id: i64) -> &[CareerGoalEntry] {
        if card_id <= 0 {
            return &[];
        }
        let chara_id = if card_id >= 10000 { card_id / 100 } else { card_id };
        if let Some(v) = self.career_goals.get(&chara_id) {
            return v.as_slice();
        }
        if let Some(v) = self.career_goals.get(&card_id) {
            return v.as_slice();
        }
        &[]
    }

    pub fn describe_career_goal(&self, g: &CareerGoalEntry) -> String {
        match g.kind {
            1 => {
                let info = self.race_info(g.cond_id);
                let mut meta = Vec::new();
                if !info.grade.is_empty() {
                    meta.push(info.grade);
                }
                if info.distance > 0 {
                    meta.push(format!("{}m", info.distance));
                }
                if !info.ground.is_empty() {
                    meta.push(info.ground);
                }
                let req = match g.req1 {
                    0 => "Run".to_string(),
                    1 => "1st".to_string(),
                    n => format!("Top {n}"),
                };
                if meta.is_empty() {
                    format!("{} ({req})", info.name)
                } else {
                    format!("{} ({}, {req})", info.name, meta.join(" "))
                }
            }
            2 => {
                let grade = match g.cond_id {
                    100 => "G1",
                    200 => "G2+",
                    300 => "G3+",
                    400 => "OP+",
                    _ => "graded",
                };
                let place = if g.req1 <= 1 {
                    "Win".to_string()
                } else {
                    format!("Top {}", g.req1)
                };
                format!("{place} in {} {grade} race(s)", g.req2.max(1))
            }
            3 => format!("Reach {} fans", g.req1),
            _ => format!("Career goal #{}", g.cond_id),
        }
    }

    pub fn lookup_event_for_story(&self, story_id: i64, support_ids: &[i64]) -> Option<&ParentEventMeta> {
        let canonical = if story_id == 400_005_430 { 400_005_105 } else { story_id };
        let sid_s = canonical.to_string();
        for &scid in support_ids {
            let key = format!("{sid_s}:{scid}");
            if let Some(ev) = self.parent_overrides.get(&key) {
                return Some(ev);
            }
        }
        if let Some(ev) = self.parent_events.get(&sid_s) {
            return Some(ev);
        }
        if (501_000_000..502_000_000).contains(&canonical) {
            if let Some(ev) = self.universal_trainee_events.get(&(canonical % 1000)) {
                return Some(ev);
            }
        }
        None
    }

    pub fn lookup_event_by_key(&self, key: &str) -> Option<&ParentEventMeta> {
        if let Some(ev) = self.parent_overrides.get(key) {
            return Some(ev);
        }
        if let Some((sid, owner_s)) = key.split_once(':') {
            let ev = self.parent_events.get(sid)?;
            if let Ok(oid) = owner_s.parse::<i64>() {
                if !ev.owners.is_empty() && !ev.owners.contains(&oid) {
                    return None;
                }
            }
            return Some(ev);
        }
        self.parent_events.get(key)
    }

    pub fn owner_label(&self, key: &str, ev: &ParentEventMeta) -> String {
        if let Some((_, owner_s)) = key.split_once(':') {
            if let Ok(oid) = owner_s.parse::<i64>() {
                if let Some((nm, _)) = self.parent_supports.get(&oid) {
                    return nm.clone();
                }
                if let Some((nm, _)) = self.parent_trainees.get(&oid) {
                    return nm.clone();
                }
            }
        }
        if let Some(&first) = ev.owners.first() {
            if ev.kind == "support" {
                if let Some((nm, _)) = self.parent_supports.get(&first) {
                    return if ev.owners.len() > 1 {
                        format!("{nm} (+{})", ev.owners.len() - 1)
                    } else {
                        nm.clone()
                    };
                }
            } else if ev.kind == "trainee" {
                if let Some((nm, _)) = self.parent_trainees.get(&first) {
                    return if ev.owners.len() > 1 {
                        format!("{nm} (+{})", ev.owners.len() - 1)
                    } else {
                        nm.clone()
                    };
                }
            }
        }
        if ev.kind.is_empty() { "Scenario".into() } else { ev.kind.clone() }
    }

    pub fn collect_deck_events(&self, card_id: i64, support_ids: &[i64]) -> Vec<DeckEventRecord> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();

        let mut push_key = |key: String, owner_label: String| {
            if !seen.insert(key.clone()) {
                return;
            }
            if let Some(ev) = self.lookup_event_by_key(&key) {
                out.push(DeckEventRecord {
                    key,
                    title: ev.title.clone(),
                    owner_label,
                    choices: ev.choices.iter().map(|c| c.summary.clone()).collect(),
                });
            }
        };

        if let Some((tr_name, evs)) = self.parent_trainees.get(&card_id) {
            for &sid in evs {
                push_key(sid.to_string(), tr_name.clone());
            }
        }
        for &scid in support_ids {
            if let Some((sup_name, evs)) = self.parent_supports.get(&scid) {
                for &sid in evs {
                    let ov_key = format!("{sid}:{scid}");
                    if self.parent_overrides.contains_key(&ov_key) {
                        push_key(ov_key, sup_name.clone());
                    } else {
                        push_key(sid.to_string(), sup_name.clone());
                    }
                }
            }
        }
        out
    }

    pub fn deck_skill_ids(&self, card_id: i64, support_ids: &[i64]) -> HashSet<i64> {
        let mut out = HashSet::new();
        for rec in self.collect_deck_events(card_id, support_ids) {
            if let Some(ev) = self.lookup_event_by_key(&rec.key) {
                for c in &ev.choices {
                    for &sid in &c.skill_ids {
                        out.insert(sid);
                    }
                }
                for &sid in &ev.down_skills {
                    out.insert(sid);
                }
            }
        }
        out
    }

    pub fn schedule_turn(&self, turn: i64) -> Option<&ScheduleTurn> {
        self.schedule_turns
            .binary_search_by_key(&turn, |st| st.turn)
            .ok()
            .map(|idx| &self.schedule_turns[idx])
    }

    pub fn schedule_race_on_turn(&self, turn: i64, program_id: i64) -> Option<&ScheduleRace> {
        self.schedule_turn(turn)?
            .races
            .iter()
            .find(|r| r.program_id == program_id && matches!(r.grade, 100 | 200 | 300))
    }

    pub fn turns_for_program(&self, program_id: i64) -> Vec<i64> {
        self.schedule_turns
            .iter()
            .filter(|st| st.races.iter().any(|r| r.program_id == program_id))
            .map(|st| st.turn)
            .collect()
    }

    pub fn turn_label(&self, turn: i64) -> String {
        if let Some(st) = self.schedule_turn(turn) {
            if !st.label.is_empty() {
                return st.label.clone();
            }
        }
        if turn <= 0 {
            return format!("T{turn}");
        }
        if turn >= 73 {
            return format!("Finals T{turn}");
        }
        const MONTHS: [&str; 12] = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ];
        let yr = match (turn - 1) / 24 {
            0 => "Junior",
            1 => "Classic",
            _ => "Senior",
        };
        let in_yr = (turn - 1) % 24;
        let mon = MONTHS[(in_yr / 2) as usize];
        let half = if in_yr % 2 == 0 { "Early" } else { "Late" };
        format!("{yr} {mon} {half}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_races_only_contains_g1_g2_g3_and_presets_are_valid() {
        let cat = catalog();
        assert!(!cat.schedule_turns.is_empty(), "schedule_turns should not be empty");
        assert_eq!(cat.schedule_turns.len(), cat.valid_turn_programs.len());

        // Verify raw JSON also contains ONLY G1/G2/G3 races (no OP/Pre-OP bloat).
        let raw: J = serde_json::from_str(PARENT_RACES_JSON).expect("valid parent races json");
        let raw_turns = raw["turns"].as_array().expect("turns array");
        assert!(!raw_turns.is_empty());
        let mut g1 = 0usize;
        let mut g2 = 0usize;
        let mut g3 = 0usize;
        for trow in raw_turns {
            let races = trow["races"].as_array().expect("races array");
            assert!(!races.is_empty(), "no empty turns should remain");
            for r in races {
                let grade = r["grade"].as_i64().unwrap_or(0);
                assert!(
                    matches!(grade, 100 | 200 | 300),
                    "unexpected non-G1/G2/G3 grade {grade} in sweepy_parent_races.json"
                );
                match grade {
                    100 => g1 += 1,
                    200 => g2 += 1,
                    300 => g3 += 1,
                    _ => unreachable!(),
                }
            }
        }
        assert_eq!(g1, 48);
        assert_eq!(g2, 56);
        assert_eq!(g3, 108);

        // Verify parsed schedule_turns & valid_turn_programs match G1/G2/G3 strictly.
        for st in &cat.schedule_turns {
            assert!((13..=72).contains(&st.turn));
            assert!(!st.races.is_empty());
            let pids = cat.valid_turn_programs.get(&st.turn).expect("turn in map");
            assert_eq!(pids.len(), st.races.len());
            for r in &st.races {
                assert!(matches!(r.grade, 100 | 200 | 300));
                assert!(matches!(r.grade_label.as_str(), "G1" | "G2" | "G3"));
                assert!(pids.contains(&r.program_id));
            }
        }

        // Verify every built-in preset references ONLY verified G1/G2/G3 (turn, program_id) entries.
        assert!(cat.schedule_presets.len() >= 2);
        for preset in &cat.schedule_presets {
            for (tk, &pid) in &preset.schedule {
                let turn: i64 = tk.parse().expect("numeric preset turn");
                assert!(
                    cat.schedule_race_on_turn(turn, pid).is_some(),
                    "preset '{}' references unverified/non-G1-G3 race ({turn}, {pid})",
                    preset.slug
                );
            }
        }
    }

    #[test]
    fn debut_and_career_goals_remain_intact() {
        let cat = catalog();
        // Special Week (100101 -> chara 1001) must still have Junior Make Debut (T12, pid 1069) & mandatory goals.
        let sw_goals = cat.career_goals_for_card(100101);
        assert!(!sw_goals.is_empty(), "Special Week career goals missing");
        let debut = sw_goals
            .iter()
            .find(|g| g.turn == 12 && g.kind == 1)
            .expect("T12 Debut goal");
        let debut_info = cat.race_info(debut.cond_id);
        assert_eq!(debut_info.name, "Junior Make Debut");
        assert_eq!(debut_info.grade, "Debut");

        // Satono Diamond (106701 -> chara 1067) goals remain intact.
        let sd_goals = cat.career_goals_for_card(106701);
        assert!(sd_goals.iter().any(|g| g.turn == 31 && g.cond_id == 163));
        assert_eq!(cat.turn_label(12), "Junior Jun Late");
    }
}
