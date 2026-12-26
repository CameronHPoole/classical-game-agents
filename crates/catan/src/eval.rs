//! 13-feature Catan state evaluation porting Catanatron's `value.py`
//! (`DEFAULT_WEIGHTS` / `CONTENDER_WEIGHTS`) and Cameron's SOAR/Thagard
//! phase-aware `CognitivePlayer` (`EARLY` / `MID` / `LATE` / `THREAT`).

use crate::state::{CatanState, Resource, NUM_RESOURCES};
use crate::topology::{roll_probability, INVALID_ID, NUM_HEXES, NUM_VERTICES, TOPO};

/// Production anchor weight (matches `P = 1e8` in `cognitive.py` and `value.py`).
pub const P: f64 = 1e8;

/// Bonus per distinct resource type produced (matches `TRANSLATE_VARIETY = 4` in `value.py`).
pub const TRANSLATE_VARIETY: f64 = 4.0;

pub const WIN_SCORE: f64 = 1e18;

/// Game phase detected via Theory-of-Mind opponent VP modeling + own goal stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CognitivePhase {
    Early,
    Mid,
    Late,
    Threat,
}

/// Classify the active strategic phase for `player` (direct port of `cognitive.py::get_phase`).
#[inline]
pub fn detect_phase(state: &CatanState, player: usize) -> CognitivePhase {
    for opp in 0..state.num_players as usize {
        if opp != player && state.public_vp(opp) >= 8 {
            return CognitivePhase::Threat;
        }
    }
    let my_vp = state.public_vp(player);
    if my_vp < 5 {
        CognitivePhase::Early
    } else if my_vp < 8 {
        CognitivePhase::Mid
    } else {
        CognitivePhase::Late
    }
}

/// 13 linear weights matching Catanatron's `DEFAULT_WEIGHTS` and `cognitive.py` phase profiles.
#[derive(Debug, Clone, Copy)]
pub struct EvalWeights {
    pub public_vps: f64,
    pub production: f64,
    pub enemy_production: f64,
    pub num_tiles: f64,
    pub reachable_production_0: f64,
    pub reachable_production_1: f64,
    pub buildable_nodes: f64,
    pub longest_road: f64,
    pub hand_synergy: f64,
    pub hand_resources: f64,
    pub discard_penalty: f64,
    pub hand_devs: f64,
    pub army_size: f64,
}

/// Catanatron's static `DEFAULT_WEIGHTS` (`value.py`).
pub const DEFAULT_WEIGHTS: EvalWeights = EvalWeights {
    public_vps: 3e14,
    production: 1e8,
    enemy_production: -1e8,
    num_tiles: 1.0,
    reachable_production_0: 0.0,
    reachable_production_1: 1e4,
    buildable_nodes: 1e3,
    longest_road: 10.0,
    hand_synergy: 1e2,
    hand_resources: 1.0,
    discard_penalty: -5.0,
    hand_devs: 10.0,
    army_size: 10.1,
};

/// Catanatron's `CONTENDER_WEIGHTS` (`value.py`).
pub const CONTENDER_WEIGHTS: EvalWeights = EvalWeights {
    public_vps: 300_000_000_000_001.94,
    production: 100_000_002.04,
    enemy_production: -99_999_998.03,
    num_tiles: 2.91,
    reachable_production_0: 2.04,
    reachable_production_1: 10_002.02,
    buildable_nodes: 1_001.86,
    longest_road: 12.13,
    hand_synergy: 102.41,
    hand_resources: 2.44,
    discard_penalty: -3.0,
    hand_devs: 10.72,
    army_size: 12.94,
};

/// `cognitive.py` EARLY goal: establish production engine + expand network.
pub const EARLY_WEIGHTS: EvalWeights = EvalWeights {
    public_vps: 3e14,
    production: P,
    enemy_production: -P * 0.1,
    num_tiles: P * 0.0001,
    reachable_production_0: P * 0.01,
    reachable_production_1: P * 0.001,
    buildable_nodes: P * 0.5,
    longest_road: P * 0.0001,
    hand_synergy: P * 0.001,
    hand_resources: P * 0.00001,
    discard_penalty: -P * 0.00005,
    hand_devs: P * 0.00001,
    army_size: P * 0.00001,
};

/// `cognitive.py` MID goal: convert resources to cities + block opponent.
pub const MID_WEIGHTS: EvalWeights = EvalWeights {
    public_vps: 3e14,
    production: P,
    enemy_production: -P * 1.5,
    num_tiles: P * 0.00001,
    reachable_production_0: 0.0,
    reachable_production_1: P * 0.00001,
    buildable_nodes: P * 0.005,
    longest_road: P * 0.0005,
    hand_synergy: P * 0.5,
    hand_resources: P * 0.0001,
    discard_penalty: -P * 0.0002,
    hand_devs: P * 0.1,
    army_size: P * 0.1,
};

/// `cognitive.py` LATE goal: win the VP race (dev cards, road/army bonuses, stop opponents).
pub const LATE_WEIGHTS: EvalWeights = EvalWeights {
    public_vps: 3e14,
    production: P,
    enemy_production: -P * 5.0,
    num_tiles: 0.0,
    reachable_production_0: 0.0,
    reachable_production_1: 0.0,
    buildable_nodes: 0.0,
    longest_road: P,
    hand_synergy: P * 0.01,
    hand_resources: P * 0.0002,
    discard_penalty: -P * 0.0005,
    hand_devs: P,
    army_size: P,
};

/// `cognitive.py` THREAT goal: opponent >= 8 VP — maximum priority on blocking & knights.
pub const THREAT_WEIGHTS: EvalWeights = EvalWeights {
    public_vps: 3e14,
    production: P * 0.5,
    enemy_production: -P * 10.0,
    num_tiles: 0.0,
    reachable_production_0: 0.0,
    reachable_production_1: 0.0,
    buildable_nodes: 0.0,
    longest_road: P * 1.5,
    hand_synergy: 0.0,
    hand_resources: P * 0.0001,
    discard_penalty: -P * 0.0005,
    hand_devs: P * 0.5,
    army_size: P * 2.0,
};

#[inline]
pub fn phase_weights(phase: CognitivePhase) -> &'static EvalWeights {
    match phase {
        CognitivePhase::Early => &EARLY_WEIGHTS,
        CognitivePhase::Mid => &MID_WEIGHTS,
        CognitivePhase::Late => &LATE_WEIGHTS,
        CognitivePhase::Threat => &THREAT_WEIGHTS,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluatorKind {
    StaticDefault,
    StaticContender,
    CognitivePhaseAware,
}

/// Extracted 13-feature vector (computed with zero heap allocations).
#[derive(Debug, Clone, Copy, Default)]
pub struct EvalFeatures {
    pub public_vps: f64,
    pub production: f64,
    pub enemy_production: f64,
    pub num_tiles: f64,
    pub reachable_production_0: f64,
    pub reachable_production_1: f64,
    pub buildable_nodes: f64,
    pub longest_road: f64,
    pub hand_synergy: f64,
    pub hand_resources: f64,
    pub over_discard_limit: bool,
    pub hand_devs: f64,
    pub army_size: f64,
    /// Auxiliary metrics used by the rules-based close-eval tie-breaker.
    pub resource_variety: u8,
    pub port_count: u8,
}

/// Per-resource expected cards/roll for player `p`, excluding the robber-blocked hex.
#[inline]
pub fn player_production_by_resource(state: &CatanState, p: usize) -> [f64; NUM_RESOURCES] {
    let mut prod = [0.0f64; NUM_RESOURCES];
    let settlements = state.settlements[p];
    let cities = state.cities[p];
    for h in 0..NUM_HEXES {
        if h as u8 == state.robber_hex {
            continue;
        }
        let Some(res) = state.terrain[h].resource() else {
            continue;
        };
        let prob = roll_probability(state.number[h]);
        if prob == 0.0 {
            continue;
        }
        let mut mult = 0u32;
        for &v in &TOPO.hex_vertices[h] {
            let bit = 1u64 << v;
            if (cities & bit) != 0 {
                mult += 2;
            } else if (settlements & bit) != 0 {
                mult += 1;
            }
        }
        if mult > 0 {
            prod[res.index()] += prob * (mult as f64);
        }
    }
    prod
}

/// Catanatron's `value_production`: total production plus `TRANSLATE_VARIETY` per covered resource.
#[inline]
pub fn value_production(prod: &[f64; NUM_RESOURCES], include_variety: bool) -> (f64, u8) {
    let mut sum = 0.0;
    let mut variety = 0u8;
    for &v in prod {
        sum += v;
        if v > 0.0 {
            variety += 1;
        }
    }
    let val = if include_variety {
        sum + (variety as f64) * (TRANSLATE_VARIETY / 36.0)
    } else {
        sum
    };
    (val, variety)
}

#[inline]
fn vertex_production_prob(state: &CatanState, v: usize) -> f64 {
    let mut sum = 0.0;
    for &h_id in TOPO.hexes_of(v) {
        let h = h_id as usize;
        if h_id != state.robber_hex && state.terrain[h].resource().is_some() {
            sum += roll_probability(state.number[h]);
        }
    }
    sum
}

/// Extract all 13 Catanatron/Cognitive features for `player` with zero heap allocations.
pub fn extract_features(state: &CatanState, player: usize) -> EvalFeatures {
    let my_prod_vec = player_production_by_resource(state, player);
    let (production, resource_variety) = value_production(&my_prod_vec, true);

    // Leading opponent production (for 2P this is exact P1; for 4P tracks the strongest threat).
    let mut enemy_production = 0.0f64;
    for opp in 0..state.num_players as usize {
        if opp != player {
            let (ep, _) = value_production(&player_production_by_resource(state, opp), false);
            if ep > enemy_production {
                enemy_production = ep;
            }
        }
    }

    // Distinct hexes owned (`u32` bitmask popcount).
    let mut tile_mask = 0u32;
    let mut owned = state.player_buildings(player);
    let mut port_mask = 0u16;
    while owned != 0 {
        let v = owned.trailing_zeros() as usize;
        owned &= owned - 1;
        for &h in TOPO.hexes_of(v) {
            tile_mask |= 1u32 << h;
        }
        let pid = TOPO.vertex_port[v];
        if pid != INVALID_ID {
            port_mask |= 1u16 << pid;
        }
    }

    // Reachable production at 0 roads (current buildable nodes) and 1 road away.
    let buildable_0 = state.buildable_settlement_mask(player);
    let mut reach_0 = 0.0;
    let mut m0 = buildable_0;
    while m0 != 0 {
        let v = m0.trailing_zeros() as usize;
        m0 &= m0 - 1;
        reach_0 += vertex_production_prob(state, v);
    }

    // Distance-valid open vertices anywhere on the board.
    let occupied = state.all_buildings();
    let mut blocked = occupied;
    let mut rem_occ = occupied;
    while rem_occ != 0 {
        let v = rem_occ.trailing_zeros() as usize;
        rem_occ &= rem_occ - 1;
        blocked |= TOPO.vertex_adj_mask[v];
    }
    let all_open = ((1u64 << NUM_VERTICES) - 1) & !blocked;

    // Vertices reachable in 1 road from player's current buildable road mask.
    let mut reach_1_mask = 0u64;
    let mut r_edges = state.buildable_road_mask(player);
    while r_edges != 0 {
        let e = r_edges.trailing_zeros() as usize;
        r_edges &= r_edges - 1;
        let [u, v] = TOPO.edge_vertices[e];
        reach_1_mask |= (1u64 << u) | (1u64 << v);
    }
    reach_1_mask &= all_open & !buildable_0;
    let mut reach_1 = 0.0;
    let mut m1 = reach_1_mask;
    while m1 != 0 {
        let v = m1.trailing_zeros() as usize;
        m1 &= m1 - 1;
        reach_1 += vertex_production_prob(state, v);
    }

    // Hand synergy (exact formula from `value.py` & `cognitive.py`).
    let h = &state.hands[player];
    let dist_city = (2u8.saturating_sub(h[Resource::Wheat.index()]) as f64
        + 3u8.saturating_sub(h[Resource::Ore.index()]) as f64)
        / 5.0;
    let dist_settle = (1u8.saturating_sub(h[Resource::Wheat.index()]) as f64
        + 1u8.saturating_sub(h[Resource::Sheep.index()]) as f64
        + 1u8.saturating_sub(h[Resource::Brick.index()]) as f64
        + 1u8.saturating_sub(h[Resource::Wood.index()]) as f64)
        / 4.0;
    let hand_synergy = (2.0 - dist_city - dist_settle) / 2.0;

    let hand_total = state.hand_total(player);
    EvalFeatures {
        public_vps: f64::from(state.actual_vp(player)),
        production,
        enemy_production,
        num_tiles: f64::from(tile_mask.count_ones()),
        reachable_production_0: reach_0,
        reachable_production_1: reach_1,
        buildable_nodes: f64::from(buildable_0.count_ones()),
        longest_road: f64::from(state.player_road_len[player]),
        hand_synergy,
        hand_resources: f64::from(hand_total),
        over_discard_limit: hand_total > 7,
        hand_devs: f64::from(state.total_dev_cards(player)),
        army_size: f64::from(state.played_knights[player]),
        resource_variety,
        port_count: port_mask.count_ones() as u8,
    }
}

/// Evaluate `state` from `player`'s perspective using the selected weight profile.
pub fn evaluate(state: &CatanState, player: usize, kind: EvaluatorKind) -> f64 {
    if let Some(w) = state.winner {
        return if w as usize == player {
            WIN_SCORE
        } else {
            -WIN_SCORE
        };
    }

    let weights = match kind {
        EvaluatorKind::StaticDefault => &DEFAULT_WEIGHTS,
        EvaluatorKind::StaticContender => &CONTENDER_WEIGHTS,
        EvaluatorKind::CognitivePhaseAware => phase_weights(detect_phase(state, player)),
    };
    let f = extract_features(state, player);
    let longest_road_factor = if f.buildable_nodes == 0.0 {
        weights.longest_road
    } else {
        0.1
    };
    let discard_pen = if f.over_discard_limit {
        weights.discard_penalty
    } else {
        0.0
    };

    f.public_vps * weights.public_vps
        + f.production * weights.production
        + f.enemy_production * weights.enemy_production
        + f.reachable_production_0 * weights.reachable_production_0
        + f.reachable_production_1 * weights.reachable_production_1
        + f.hand_synergy * weights.hand_synergy
        + f.buildable_nodes * weights.buildable_nodes
        + f.num_tiles * weights.num_tiles
        + f.hand_resources * weights.hand_resources
        + discard_pen
        + f.longest_road * longest_road_factor
        + f.hand_devs * weights.hand_devs
        + f.army_size * weights.army_size
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_detection_matches_cognitive_spec() {
        let mut s = CatanState::new(4, 1);
        assert_eq!(detect_phase(&s, 0), CognitivePhase::Early);

        // Give player 0 5 settlements -> MID phase.
        s.settlements[0] = 0b1_1111;
        assert_eq!(detect_phase(&s, 0), CognitivePhase::Mid);

        // Upgrade 3 to cities -> 2 + 6 = 8 VP -> LATE phase.
        s.settlements[0] = 0b0_0011;
        s.cities[0] = 0b1_1100;
        assert_eq!(detect_phase(&s, 0), CognitivePhase::Late);

        // Opponent reaches 8 VP -> THREAT overrides own phase!
        s.cities[1] = 0b1111 << 10;
        assert_eq!(detect_phase(&s, 0), CognitivePhase::Threat);
    }
}
