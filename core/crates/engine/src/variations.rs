//! Deterministic Variation Explorer (`variations.*`) for Splicy Studio.
//!
//! Generates mutated parameter cards around the current [`crate::vj::VjDeck`] state
//! (analog composite / glitch, 3D SDF fractal worlds & morph/fold, A/B crossfader) using
//! a zero-dependency SplitMix64 PRNG so every seed is 100% reproducible across desktop,
//! web, and SexOS (`target_os = "hermit"`).

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, f64_p, u64_p};
use crate::vj::{FRACTAL_WORLDS, VjAnalogGlitchState};
use crate::{Result, Session};

type Run = fn(&mut Session, &Value) -> Result<Value>;
type Enabled = fn(&Session) -> std::result::Result<(), String>;

fn spec(id: &'static str, label: &'static str, menu: &'static [&'static str], params: &'static str, enabled: Enabled, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu, shortcut: None, params, enabled, run, journal: true, named: crate::commands::NamedKeys::NONE }
}

fn query(id: &'static str, label: &'static str, params: &'static str, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu: &[], shortcut: None, params, enabled: always, run, journal: false, named: crate::commands::NamedKeys::NONE }
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        spec(
            "variations.explore",
            "Explore Variations (/explore-variations)",
            &["Skills", "VJ"],
            r#"{"seed":u64?,"count":n=6,"strength":n=0.35}"#,
            always,
            explore_cmd,
        ),
        spec("variations.apply", "Apply Variation Card", &["VJ"], r#"{"index":n}"#, always, apply_cmd),
        spec(
            "variations.branch",
            "Branch From Variation Card",
            &["VJ"],
            r#"{"index":n,"strength":n=0.2,"count":n=6,"seed":u64?}"#,
            always,
            branch_cmd,
        ),
        query("variations.list", "List Variation Cards", "{}", list_cmd),
    ]
}

// ------------------------------------------------------------------------------------- PRNG

/// Deterministic SplitMix64 PRNG (zero external crate dependencies).
#[derive(Clone, Copy, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Uniform bipolar float in `[-1.0, 1.0)`.
    fn next_signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    fn jitter(&mut self, base: f32, span: f32, strength: f32, min: f32, max: f32) -> f32 {
        let delta = self.next_signed() * span * strength;
        (base + delta).clamp(min, max)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 { 0 } else { (self.next_u64() as usize) % upper }
    }
}

// ------------------------------------------------------------------------------------- data model

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VariationCard {
    pub index: usize,
    pub seed: u64,
    pub label: String,
    pub strength: f32,
    pub analog: VjAnalogGlitchState,
    pub fractal_world_a: String,
    pub fractal_world_b: String,
    pub fractal_morph: f32,
    pub fractal_fold: f32,
    pub crossfader: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VariationExplorerState {
    pub last_seed: u64,
    pub cards: Vec<VariationCard>,
}

const DEFAULT_BASE_SEED: u64 = 0x5EED_CAFE_1337_0001;

fn next_default_seed(last_seed: u64) -> u64 {
    if last_seed == 0 {
        DEFAULT_BASE_SEED
    } else {
        SplitMix64::new(last_seed.wrapping_add(1)).next_u64()
    }
}

fn world_display_label(id: &str) -> &str {
    FRACTAL_WORLDS.iter().find(|(w, _)| *w == id).map(|(_, label)| *label).unwrap_or(id)
}

fn generate_card(base: &crate::vj::VjDeck, index: usize, card_seed: u64, strength: f32) -> VariationCard {
    let mut rng = SplitMix64::new(card_seed);
    let mut analog = base.analog_glitch.clone();

    // Interlace & line/sync parameters
    analog.interlace_comb = rng.jitter(analog.interlace_comb, 0.55, strength, 0.0, 1.0);
    analog.interlace_scanline_skip = rng.jitter(analog.interlace_scanline_skip, 0.35, strength, 0.0, 1.0);
    analog.interlace_mix = rng.jitter(analog.interlace_mix, 0.45, strength, 0.0, 1.0);
    analog.hsync_tear = rng.jitter(analog.hsync_tear, 0.55, strength, 0.0, 1.0);
    analog.hsync_shear = rng.jitter(analog.hsync_shear, 0.65, strength, -1.0, 1.0);
    analog.vsync_roll = rng.jitter(analog.vsync_roll, 0.55, strength, -1.0, 1.0);
    analog.frame_collapse = rng.jitter(analog.frame_collapse, 0.40, strength, 0.0, 1.0);
    analog.sync_seed = (rng.next_u64() % 65535) as u32;

    // Analog composite signal parameters
    analog.bandwidth_14mhz = rng.jitter(analog.bandwidth_14mhz, 0.55, strength, 0.05, 1.0);
    analog.dot_crawl = rng.jitter(analog.dot_crawl, 0.55, strength, 0.0, 1.0);
    analog.yc_crosstalk = rng.jitter(analog.yc_crosstalk, 0.55, strength, 0.0, 1.0);
    analog.chroma_bleed = rng.jitter(analog.chroma_bleed, 0.55, strength, 0.0, 1.0);
    analog.burst_phase_deg = rng.jitter(analog.burst_phase_deg, 180.0, strength, -180.0, 180.0);
    analog.hue_drift = rng.jitter(analog.hue_drift, 0.55, strength, 0.0, 1.0);
    analog.rgb_split_px = rng.jitter(analog.rgb_split_px, 12.0, strength, 0.0, 32.0);
    analog.voltage_fold = rng.jitter(analog.voltage_fold, 0.60, strength, 0.0, 1.0);
    analog.fold_resonance = rng.jitter(analog.fold_resonance, 0.55, strength, 0.0, 1.0);
    analog.loose_sync = rng.jitter(analog.loose_sync, 0.55, strength, 0.0, 1.0);
    analog.echo_decay = rng.jitter(analog.echo_decay, 0.45, strength, 0.0, 0.98);
    analog.rescan_feedback = rng.jitter(analog.rescan_feedback, 0.45, strength, 0.0, 0.95);
    analog.rescan_zoom = rng.jitter(analog.rescan_zoom, 0.08, strength, 0.85, 1.15);
    analog.rescan_rotate_deg = rng.jitter(analog.rescan_rotate_deg, 6.0, strength, -15.0, 15.0);
    analog.analog_mix = rng.jitter(analog.analog_mix, 0.45, strength, 0.0, 1.0);
    if strength >= 0.45 && rng.next_f32() < strength * 0.45 {
        analog.analog_standard = if analog.analog_standard.eq_ignore_ascii_case("PAL_443") {
            "NTSC_358".into()
        } else {
            "PAL_443".into()
        };
    }

    // Digital databending parameters
    analog.pixel_sort_low = rng.jitter(analog.pixel_sort_low, 0.40, strength, 0.0, 0.90);
    analog.pixel_sort_high = rng.jitter(analog.pixel_sort_high, 0.40, strength, (analog.pixel_sort_low + 0.05).min(1.0), 1.0);
    analog.pixel_sort_mix = rng.jitter(analog.pixel_sort_mix, 0.45, strength, 0.0, 1.0);
    analog.scramble_amount = rng.jitter(analog.scramble_amount, 0.55, strength, 0.0, 1.0);
    analog.scramble_seed = (rng.next_u64() % 65535) as u32;
    analog.datamosh_amount = rng.jitter(analog.datamosh_amount, 0.55, strength, 0.0, 1.0);
    analog.datamosh_mv_warp = rng.jitter(analog.datamosh_mv_warp, 1.80, strength, 0.0, 4.0);
    analog.datamosh_fb_corrupt = rng.jitter(analog.datamosh_fb_corrupt, 0.50, strength, 0.0, 1.0);
    analog.datamosh_seed = (rng.next_u64() % 65535) as u32;

    // 3D SDF fractal & crossfader parameters
    let mut fractal_world_a = base.fractal.world_a.clone();
    let mut fractal_world_b = base.fractal.world_b.clone();
    if !FRACTAL_WORLDS.is_empty() {
        if strength >= 0.60 && rng.next_f32() < strength * 0.40 {
            let pick = rng.next_usize(FRACTAL_WORLDS.len());
            fractal_world_a = FRACTAL_WORLDS[pick].0.into();
        }
        if strength >= 0.30 && rng.next_f32() < strength * 0.65 {
            let pick = rng.next_usize(FRACTAL_WORLDS.len());
            fractal_world_b = FRACTAL_WORLDS[pick].0.into();
        }
    }

    let fractal_morph = rng.jitter(base.fractal.morph, 0.85, strength, 0.0, 1.0);
    let fractal_fold = rng.jitter(base.fractal.fold_scale, 1.80, strength, 0.5, 4.5);
    let crossfader = rng.jitter(base.crossfader, 0.80, strength, 0.0, 1.0);

    let label = format!(
        "Var {} · {} -> {} ({:.0}%)",
        index + 1,
        world_display_label(&fractal_world_a),
        world_display_label(&fractal_world_b),
        strength * 100.0,
    );

    VariationCard {
        index,
        seed: card_seed,
        label,
        strength,
        analog,
        fractal_world_a,
        fractal_world_b,
        fractal_morph,
        fractal_fold,
        crossfader,
    }
}

fn generate_batch(s: &mut Session, seed: u64, count: usize, strength: f32) -> Vec<VariationCard> {
    let mut master_rng = SplitMix64::new(seed);
    let mut cards = Vec::with_capacity(count);
    for idx in 0..count {
        let card_seed = master_rng.next_u64();
        cards.push(generate_card(&s.vj, idx, card_seed, strength));
    }
    s.variations.last_seed = seed;
    s.variations.cards = cards.clone();
    cards
}

fn apply_card_to_vj(s: &mut Session, card: &VariationCard) {
    s.vj.analog_glitch = card.analog.clone();
    s.vj.fractal.world_a = card.fractal_world_a.clone();
    s.vj.fractal.world_b = card.fractal_world_b.clone();
    s.vj.fractal.morph = card.fractal_morph;
    s.vj.fractal.fold_scale = card.fractal_fold;
    s.vj.crossfader = card.crossfader;
}

// ------------------------------------------------------------------------------------- commands

pub(crate) fn explore_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let seed = u64_p(p, "seed").unwrap_or_else(|| next_default_seed(s.variations.last_seed));
    let count = u64_p(p, "count").unwrap_or(6).clamp(1, 16) as usize;
    let strength = f64_p(p, "strength").unwrap_or(0.35).clamp(0.0, 1.0) as f32;
    let cards = generate_batch(s, seed, count, strength);
    Ok(json!({
        "seed": seed,
        "count": cards.len(),
        "strength": strength,
        "cards": cards,
    }))
}

fn apply_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "variations.apply";
    let index = u64_p(p, "index").ok_or_else(|| bad(CMD, "need `index`"))? as usize;
    let card = s
        .variations
        .cards
        .get(index)
        .cloned()
        .ok_or_else(|| bad(CMD, format!("variation index {index} out of range (have {} cards)", s.variations.cards.len())))?;
    apply_card_to_vj(s, &card);
    Ok(json!({
        "applied": card,
    }))
}

fn branch_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "variations.branch";
    let index = u64_p(p, "index").ok_or_else(|| bad(CMD, "need `index`"))? as usize;
    let parent = s
        .variations
        .cards
        .get(index)
        .cloned()
        .ok_or_else(|| bad(CMD, format!("variation index {index} out of range (have {} cards)", s.variations.cards.len())))?;
    apply_card_to_vj(s, &parent);

    let strength = f64_p(p, "strength").unwrap_or(0.2).clamp(0.0, 1.0) as f32;
    let count = u64_p(p, "count").unwrap_or(6).clamp(1, 16) as usize;
    let child_seed = u64_p(p, "seed").unwrap_or_else(|| SplitMix64::new(parent.seed ^ 0xB4A4_C41D_0000_0001).next_u64());
    let cards = generate_batch(s, child_seed, count, strength);
    Ok(json!({
        "parentIndex": index,
        "parentSeed": parent.seed,
        "seed": child_seed,
        "count": cards.len(),
        "strength": strength,
        "cards": cards,
    }))
}

fn list_cmd(s: &mut Session, _: &Value) -> Result<Value> {
    Ok(json!({
        "lastSeed": s.variations.last_seed,
        "count": s.variations.cards.len(),
        "cards": s.variations.cards,
    }))
}

pub(crate) fn run_slash_command(s: &mut Session, head: &str, rest: &str, args: &mut Value) -> Option<Result<Value>> {
    match head {
        "explore-variations" | "variations" | "explore" => {
            if !rest.is_empty() {
                if let Ok(v) = rest.parse::<f64>() {
                    if v <= 1.0 && args.get("strength").is_none() {
                        args["strength"] = json!(v);
                    } else if v > 1.0 && args.get("count").is_none() {
                        args["count"] = json!(v.round() as u64);
                    }
                }
            }
            Some(explore_cmd(s, args))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explore_is_deterministic_for_same_seed() {
        let mut a = Session::default();
        let mut b = Session::default();

        let ra = a.execute("variations.explore", json!({ "seed": 42, "count": 6, "strength": 0.4 })).expect("explore a");
        let rb = b.execute("variations.explore", json!({ "seed": 42, "count": 6, "strength": 0.4 })).expect("explore b");

        assert_eq!(ra, rb);
        assert_eq!(a.variations.last_seed, 42);
        assert_eq!(a.variations.cards.len(), 6);
        assert_eq!(a.variations.cards, b.variations.cards);
    }

    #[test]
    fn explore_clamps_count_and_applies_and_branches() {
        let mut s = Session::default();
        let res = s.execute("variations.explore", json!({ "seed": 99, "count": 32, "strength": 0.5 })).expect("explore");
        assert_eq!(res["count"], 16);
        assert_eq!(s.variations.cards.len(), 16);

        let chosen = s.variations.cards[3].clone();
        let applied = s.execute("variations.apply", json!({ "index": 3 })).expect("apply");
        assert_eq!(applied["applied"]["seed"], chosen.seed);
        assert!((s.vj.crossfader - chosen.crossfader).abs() < 1e-6);
        assert_eq!(s.vj.fractal.world_a, chosen.fractal_world_a);
        assert_eq!(s.vj.fractal.world_b, chosen.fractal_world_b);
        assert!((s.vj.fractal.morph - chosen.fractal_morph).abs() < 1e-6);
        assert!((s.vj.fractal.fold_scale - chosen.fractal_fold).abs() < 1e-6);
        assert_eq!(s.vj.analog_glitch, chosen.analog);

        let branched = s.execute("variations.branch", json!({ "index": 3, "strength": 0.2, "count": 4 })).expect("branch");
        assert_eq!(branched["parentIndex"], 3);
        assert_eq!(branched["parentSeed"], chosen.seed);
        assert_eq!(branched["count"], 4);
        assert_eq!(s.variations.cards.len(), 4);

        let listed = s.execute("variations.list", json!({})).expect("list");
        assert_eq!(listed["count"], 4);
        assert_eq!(listed["lastSeed"], branched["seed"]);
    }

    #[test]
    fn slash_explore_variations_skill_works() {
        let mut s = Session::default();
        let skills = s.execute("skills.list", json!({})).expect("skills.list");
        let has_skill = skills["skills"]
            .as_array()
            .expect("skills array")
            .iter()
            .any(|it| it["slash"] == "/explore-variations");
        assert!(has_skill);

        let ran = s
            .execute("skills.run", json!({ "command": "/explore-variations", "args": { "seed": 7, "count": 3 } }))
            .expect("run /explore-variations");
        assert_eq!(ran["count"], 3);
        assert_eq!(ran["seed"], 7);
    }
}
