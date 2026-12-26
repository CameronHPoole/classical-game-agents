//! Classical Catan search engines:
//! 1. [`ExpectiSearcher`]: Expectiminimax Alpha-Beta with exact `expand_spectrum`,
//!    phase-aware move ordering (TODO #1 from `cognitive.py`), and a rules-based
//!    close-eval tie-breaker (TODO #2 from `cognitive.py`).
//! 2. [`IsmctsSearcher`]: Information-Set MCTS over fair determinized observations.

use std::cmp::Ordering;
use std::time::{Duration, Instant};

use sim::rng::SplitMix64;

use crate::eval::{
    detect_phase, evaluate, extract_features, CognitivePhase, EvaluatorKind, P, WIN_SCORE,
};
use crate::observation::PlayerObservation;
use crate::state::{Action, CatanState, Phase, COST_CITY, COST_SETTLEMENT};
use crate::topology::{NUMBER_PIPS, TOPO};

#[derive(Debug, Clone)]
pub struct ExpectiConfig {
    pub depth: u8,
    pub evaluator: EvaluatorKind,
    pub use_move_ordering: bool,
    pub use_tie_breaker: bool,
    pub use_action_pruning: bool,
    /// Relative band (as fraction of production anchor `P`) for close-eval rule tie-breaking.
    pub tie_band_p: f64,
    pub time_limit: Option<Duration>,
}

impl Default for ExpectiConfig {
    fn default() -> Self {
        Self {
            depth: 2,
            evaluator: EvaluatorKind::CognitivePhaseAware,
            use_move_ordering: true,
            use_tie_breaker: true,
            use_action_pruning: true,
            tie_band_p: 0.05,
            time_limit: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExpectiStats {
    pub nodes: u64,
    pub chance_nodes: u64,
    pub beta_cutoffs: u64,
    pub first_move_cutoffs: u64,
    pub tie_breaks: u64,
    pub elapsed: Duration,
}

impl ExpectiStats {
    pub fn first_move_cutoff_rate(&self) -> f64 {
        if self.beta_cutoffs == 0 {
            0.0
        } else {
            self.first_move_cutoffs as f64 / self.beta_cutoffs as f64
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExpectiResult {
    pub best_action: Action,
    pub score: f64,
    pub stats: ExpectiStats,
}

/// Prune dominated/redundant actions (matching Catanatron's `list_prunned_actions`)
/// so deep Expectiminimax focuses on meaningful tactical choices.
pub fn pruned_actions(state: &CatanState, max_setup_nodes: usize) -> Vec<Action> {
    let legal = state.legal_actions();
    if legal.len() <= 1 {
        return legal;
    }
    match state.phase {
        Phase::SetupSettlement { .. } => {
            // Rank open vertices by adjacent pip sum + distinct terrain diversity, keep top-K.
            let mut scored: Vec<(i32, Action)> = legal
                .into_iter()
                .map(|a| {
                    let Action::PlaceSettlement(v) = a else {
                        return (0, a);
                    };
                    let pips = i32::from(state.vertex_pip_sum(v as usize, false));
                    let mut mask = 0u8;
                    for &h in TOPO.hexes_of(v as usize) {
                        if let Some(r) = state.terrain[h as usize].resource() {
                            mask |= 1u8 << r.index();
                        }
                    }
                    (pips * 10 + (mask.count_ones() as i32) * 8, a)
                })
                .collect();
            scored.sort_by_key(|&(s, _)| std::cmp::Reverse(s));
            scored.truncate(max_setup_nodes);
            scored.into_iter().map(|(_, a)| a).collect()
        }
        Phase::MoveRobber => {
            // Keep robber placements that actually hurt an opponent (if any exist),
            // capping to the most impactful hexes to avoid dead-hex bloat.
            let p = state.acting_player as usize;
            let mut blocking: Vec<(i32, Action)> = Vec::new();
            for &a in &legal {
                let Action::MoveRobber { hex, victim } = a else {
                    continue;
                };
                let h = hex as usize;
                let pips = i32::from(NUMBER_PIPS[state.number[h] as usize]);
                let mut opp_impact = 0i32;
                let mut self_impact = 0i32;
                for &v in &TOPO.hex_vertices[h] {
                    let bit = 1u64 << v;
                    for pl in 0..state.num_players as usize {
                        let mult = if (state.cities[pl] & bit) != 0 {
                            2
                        } else if (state.settlements[pl] & bit) != 0 {
                            1
                        } else {
                            0
                        };
                        if mult > 0 {
                            if pl == p {
                                self_impact += mult * pips;
                            } else {
                                let vp_boost = i32::from(state.public_vp(pl)) * 2;
                                opp_impact += mult * (pips + vp_boost);
                            }
                        }
                    }
                }
                if opp_impact > 0 && self_impact == 0 {
                    let steal_bonus = if victim.is_some() { 50 } else { 0 };
                    blocking.push((opp_impact * 10 + steal_bonus, a));
                }
            }
            if blocking.is_empty() {
                legal
            } else {
                blocking.sort_by_key(|&(s, _)| std::cmp::Reverse(s));
                blocking.truncate(8);
                blocking.into_iter().map(|(_, a)| a).collect()
            }
        }
        _ => legal,
    }
}

/// Phase-aware heuristic priority score for Expectiminimax Alpha-Beta move ordering
/// (`# TODO move ordering` in `cognitive.py`).
pub fn order_action_score(state: &CatanState, action: Action, phase: CognitivePhase) -> i32 {
    let p = state.acting_player as usize;
    match action {
        Action::UpgradeCity(v) => 10_000 + i32::from(state.vertex_pip_sum(v as usize, false)) * 20,
        Action::PlaceSettlement(v) => {
            9_500 + i32::from(state.vertex_pip_sum(v as usize, false)) * 25
        }
        Action::PlayKnight => match phase {
            CognitivePhase::Threat => 9_800,
            CognitivePhase::Late => 8_500,
            _ => 6_000,
        },
        Action::PlayRoadBuilding => 7_500,
        Action::PlayMonopoly(_) => 7_200,
        Action::PlayYearOfPlenty(_, _) => 7_000,
        Action::MoveRobber { hex, victim } => {
            let pips = i32::from(NUMBER_PIPS[state.number[hex as usize] as usize]);
            let v_bonus = victim.map_or(0, |v| i32::from(state.public_vp(v as usize)) * 100 + 200);
            8_000 + pips * 30 + v_bonus
        }
        Action::BuyDevCard => match phase {
            CognitivePhase::Late | CognitivePhase::Threat => 7_800,
            CognitivePhase::Mid => 6_500,
            CognitivePhase::Early => 5_000,
        },
        Action::PlaceRoad(e) => {
            let [u, v] = TOPO.edge_vertices[e as usize];
            let best_pips = state
                .vertex_pip_sum(u as usize, false)
                .max(state.vertex_pip_sum(v as usize, false));
            let base = if phase == CognitivePhase::Early || state.player_road_len[p] >= 4 {
                6_200
            } else {
                4_500
            };
            base + i32::from(best_pips) * 10
        }
        Action::MaritimeTrade { give, rate, get } => {
            // Prefer trades that move the player closer to City or Settlement cost.
            let mut h = state.hands[p];
            h[give.index()] = h[give.index()].saturating_sub(rate);
            h[get.index()] += 1;
            let helps_city = (0..5).all(|r| h[r] >= COST_CITY[r]);
            let helps_settle = (0..5).all(|r| h[r] >= COST_SETTLEMENT[r]);
            if helps_city || helps_settle {
                5_500 - i32::from(rate) * 50
            } else {
                2_000 - i32::from(rate) * 50
            }
        }
        Action::Roll | Action::Discard => 5_000,
        Action::EndTurn => 100,
    }
}

/// Rules-based tie-breaker for close-eval states (`# TODO Put close eval states head to head`
/// in `cognitive.py`). Compares expected post-action features using explicit phase rules.
fn tie_break_score(
    state: &CatanState,
    action: Action,
    root_player: usize,
    phase: CognitivePhase,
) -> f64 {
    let outcomes = state.expand_spectrum(action);
    if outcomes.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut total = 0.0;
    for (next, prob) in outcomes {
        let f = extract_features(&next, root_player);
        let rule_score = match phase {
            // EARLY: maximize resource diversity, pip production, and open expansion spots.
            CognitivePhase::Early => {
                f64::from(f.resource_variety) * 100.0
                    + f.production * 200.0
                    + f.buildable_nodes * 15.0
                    + f.num_tiles * 5.0
            }
            // MID: prioritize city/settlement hand synergy, stay <= 7 cards, unlock ports, curb leader.
            CognitivePhase::Mid => {
                f.hand_synergy * 120.0
                    - if f.over_discard_limit { 80.0 } else { 0.0 }
                    - f.enemy_production * 100.0
                    + f64::from(f.port_count) * 25.0
                    + f.production * 60.0
            }
            // LATE: prioritize VP/army/road race and blocking the leader.
            CognitivePhase::Late => {
                f.public_vps * 1000.0
                    + f.army_size * 40.0
                    + f.longest_road * 35.0
                    + f.hand_devs * 30.0
                    - f.enemy_production * 150.0
            }
            // THREAT: maximum focus on choking the leader's production & controlling knights/road.
            CognitivePhase::Threat => {
                -f.enemy_production * 500.0
                    + f.army_size * 100.0
                    + f.longest_road * 60.0
                    + f.public_vps * 200.0
            }
        };
        total += prob * rule_score;
    }
    total
}

/// Expectiminimax Alpha-Beta searcher for Catan.
pub struct ExpectiSearcher {
    pub config: ExpectiConfig,
    stats: ExpectiStats,
    deadline: Option<Instant>,
    aborted: bool,
}

impl ExpectiSearcher {
    pub fn new(config: ExpectiConfig) -> Self {
        Self {
            config,
            stats: ExpectiStats::default(),
            deadline: None,
            aborted: false,
        }
    }

    pub fn search(&mut self, state: &CatanState, root_player: usize) -> ExpectiResult {
        let t0 = Instant::now();
        self.stats = ExpectiStats::default();
        self.deadline = self.config.time_limit.map(|d| t0 + d);
        self.aborted = false;

        let mut actions = if self.config.use_action_pruning {
            pruned_actions(state, 12)
        } else {
            state.legal_actions()
        };
        if actions.is_empty() {
            return ExpectiResult {
                best_action: Action::EndTurn,
                score: evaluate(state, root_player, self.config.evaluator),
                stats: self.stats.clone(),
            };
        }
        if actions.len() == 1 {
            self.stats.elapsed = t0.elapsed();
            return ExpectiResult {
                best_action: actions[0],
                score: evaluate(state, root_player, self.config.evaluator),
                stats: self.stats.clone(),
            };
        }

        let phase = detect_phase(state, root_player);
        if self.config.use_move_ordering {
            actions.sort_by(|&a, &b| {
                order_action_score(state, b, phase).cmp(&order_action_score(state, a, phase))
            });
        }

        let mut alpha = f64::NEG_INFINITY;
        let beta = f64::INFINITY;
        let mut best_action = actions[0];
        let mut best_score = f64::NEG_INFINITY;
        let mut root_scores: Vec<(Action, f64)> = Vec::with_capacity(actions.len());

        for &action in &actions {
            let expected = self.eval_action(
                state,
                action,
                self.config.depth.max(1) - 1,
                alpha,
                beta,
                root_player,
            );
            if self.aborted {
                break;
            }
            root_scores.push((action, expected));
            if expected > best_score {
                best_score = expected;
                best_action = action;
            }
            if expected > alpha {
                // If tie-breaker is enabled, keep alpha slightly relaxed by the tie band
                // so close-eval candidates aren't pruned before the tie-breaker compares them.
                alpha = if self.config.use_tie_breaker {
                    expected - self.config.tie_band_p * P
                } else {
                    expected
                };
            }
        }

        // Apply rules-based head-to-head tie-breaker among root candidates within `tie_band_p * P`.
        if self.config.use_tie_breaker && best_score.abs() < WIN_SCORE * 0.5 {
            let band = self.config.tie_band_p * P;
            let close: Vec<Action> = root_scores
                .iter()
                .filter(|(_, sc)| (best_score - *sc) <= band)
                .map(|(a, _)| *a)
                .collect();
            if close.len() > 1 {
                self.stats.tie_breaks += 1;
                best_action = *close
                    .iter()
                    .max_by(|&&a, &&b| {
                        let ta = tie_break_score(state, a, root_player, phase);
                        let tb = tie_break_score(state, b, root_player, phase);
                        ta.partial_cmp(&tb).unwrap_or(Ordering::Equal)
                    })
                    .unwrap_or(&best_action);
            }
        }

        self.stats.elapsed = t0.elapsed();
        ExpectiResult {
            best_action,
            score: best_score,
            stats: self.stats.clone(),
        }
    }

    fn eval_action(
        &mut self,
        state: &CatanState,
        action: Action,
        depth: u8,
        alpha: f64,
        beta: f64,
        root_player: usize,
    ) -> f64 {
        let outcomes = state.expand_spectrum(action);
        if outcomes.is_empty() {
            return evaluate(state, root_player, self.config.evaluator);
        }
        if outcomes.len() == 1 {
            return self.alphabeta(&outcomes[0].0, depth, alpha, beta, root_player);
        }
        self.stats.chance_nodes += 1;
        let mut expected = 0.0;
        for (child, prob) in outcomes {
            // Chance nodes evaluate children with full window so expected value is exact.
            let v = self.alphabeta(&child, depth, f64::NEG_INFINITY, f64::INFINITY, root_player);
            if self.aborted {
                return 0.0;
            }
            expected += prob * v;
        }
        expected
    }

    fn alphabeta(
        &mut self,
        state: &CatanState,
        depth: u8,
        mut alpha: f64,
        mut beta: f64,
        root_player: usize,
    ) -> f64 {
        self.stats.nodes += 1;
        if let Some(dl) = self.deadline {
            if (self.stats.nodes & 1023) == 0 && Instant::now() >= dl {
                self.aborted = true;
                return 0.0;
            }
        }
        if depth == 0 || state.winner.is_some() {
            return evaluate(state, root_player, self.config.evaluator);
        }

        let mut actions = if self.config.use_action_pruning {
            pruned_actions(state, 10)
        } else {
            state.legal_actions()
        };
        if actions.is_empty() {
            return evaluate(state, root_player, self.config.evaluator);
        }

        let acting = state.acting_player as usize;
        let maximizing = acting == root_player;
        if self.config.use_move_ordering && actions.len() > 1 {
            let phase = detect_phase(state, acting);
            actions.sort_by(|&a, &b| {
                order_action_score(state, b, phase).cmp(&order_action_score(state, a, phase))
            });
        }

        if maximizing {
            let mut best = f64::NEG_INFINITY;
            for (i, &action) in actions.iter().enumerate() {
                let val = self.eval_action(state, action, depth - 1, alpha, beta, root_player);
                if self.aborted {
                    return 0.0;
                }
                if val > best {
                    best = val;
                }
                if best > alpha {
                    alpha = best;
                }
                if alpha >= beta {
                    self.stats.beta_cutoffs += 1;
                    if i == 0 {
                        self.stats.first_move_cutoffs += 1;
                    }
                    break;
                }
            }
            best
        } else {
            let mut best = f64::INFINITY;
            for (i, &action) in actions.iter().enumerate() {
                let val = self.eval_action(state, action, depth - 1, alpha, beta, root_player);
                if self.aborted {
                    return 0.0;
                }
                if val < best {
                    best = val;
                }
                if best < beta {
                    beta = best;
                }
                if beta <= alpha {
                    self.stats.beta_cutoffs += 1;
                    if i == 0 {
                        self.stats.first_move_cutoffs += 1;
                    }
                    break;
                }
            }
            best
        }
    }
}

/// Configuration for [`IsmctsSearcher`] (Information-Set Monte Carlo Tree Search).
#[derive(Debug, Clone)]
pub struct IsmctsConfig {
    pub simulations: usize,
    pub rollout_plies: usize,
    pub exploration_c: f64,
    pub seed: u64,
}

impl Default for IsmctsConfig {
    fn default() -> Self {
        Self {
            simulations: 200,
            rollout_plies: 36,
            exploration_c: 1.4,
            seed: 2026,
        }
    }
}

/// Information-Set MCTS over fair determinized observations with heuristic-guided rollouts.
pub struct IsmctsSearcher {
    pub config: IsmctsConfig,
    rng: SplitMix64,
    pub total_sims: u64,
}

impl IsmctsSearcher {
    pub fn new(config: IsmctsConfig) -> Self {
        let rng = SplitMix64::new(config.seed);
        Self {
            config,
            rng,
            total_sims: 0,
        }
    }

    pub fn select_action(&mut self, obs: &PlayerObservation) -> Action {
        let viewer = obs.viewer as usize;
        let actions = pruned_actions(&obs.state_public, 12);
        if actions.len() <= 1 {
            return actions.first().copied().unwrap_or(Action::EndTurn);
        }

        let k = actions.len();
        let mut visits = vec![0u32; k];
        let mut value_sum = vec![0.0f64; k];

        for sim_idx in 0..self.config.simulations {
            self.total_sims += 1;
            // UCT selection across root actions.
            let chosen = if sim_idx < k {
                sim_idx
            } else {
                let ln_n = (sim_idx as f64).ln();
                let mut best_i = 0;
                let mut best_ucb = f64::NEG_INFINITY;
                for i in 0..k {
                    let q = value_sum[i] / f64::from(visits[i]);
                    let u = self.config.exploration_c * (ln_n / f64::from(visits[i])).sqrt();
                    if q + u > best_ucb {
                        best_ucb = q + u;
                        best_i = i;
                    }
                }
                best_i
            };

            let mut det = obs.determinize(&mut self.rng);
            if det.apply_in_place(actions[chosen]).is_err() {
                visits[chosen] += 1;
                continue;
            }

            // Fast epsilon-greedy rollout guided by `order_action_score`.
            for _ in 0..self.config.rollout_plies {
                if det.winner.is_some() {
                    break;
                }
                let legal = pruned_actions(&det, 8);
                if legal.is_empty() {
                    break;
                }
                let act = if legal.len() == 1 {
                    legal[0]
                } else if self.rng.next_f64() < 0.25 {
                    legal[self.rng.gen_range(legal.len())]
                } else {
                    let phase = detect_phase(&det, det.acting_player as usize);
                    *legal
                        .iter()
                        .max_by_key(|&&a| order_action_score(&det, a, phase))
                        .unwrap()
                };
                if det.apply_in_place(act).is_err() {
                    break;
                }
            }

            // Map rollout leaf evaluation into `[0, 1]` relative to opponents.
            let reward = if let Some(w) = det.winner {
                if w as usize == viewer {
                    1.0
                } else {
                    0.0
                }
            } else {
                let my_val = evaluate(&det, viewer, EvaluatorKind::StaticDefault);
                let mut best_opp = f64::NEG_INFINITY;
                for opp in 0..det.num_players as usize {
                    if opp != viewer {
                        best_opp = best_opp.max(evaluate(&det, opp, EvaluatorKind::StaticDefault));
                    }
                }
                // Smooth sigmoid over VP-scale difference.
                let diff = (my_val - best_opp) / 3e14;
                1.0 / (1.0 + (-diff).exp())
            };

            visits[chosen] += 1;
            value_sum[chosen] += reward;
        }

        // Pick action with highest visit count (breaking ties by mean value).
        let best_i = (0..k)
            .max_by(|&a, &b| {
                visits[a].cmp(&visits[b]).then_with(|| {
                    let va = value_sum[a] / f64::from(visits[a].max(1));
                    let vb = value_sum[b] / f64::from(visits[b].max(1));
                    va.partial_cmp(&vb).unwrap_or(Ordering::Equal)
                })
            })
            .unwrap_or(0);
        actions[best_i]
    }
}
