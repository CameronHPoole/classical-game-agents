//! `sim::SimGame` adapter for Catan and classical agent implementations:
//! - [`RandomAgent`]
//! - [`ValueAgent`] (1-ply greedy Catanatron `DEFAULT_WEIGHTS`)
//! - [`ExpectiAbAgent`] (Catanatron `AlphaBetaAgent` OR Cameron's `CognitiveAgent`)
//! - [`IsmctsAgent`] (fair imperfect-information MCTS)

use sim::rng::SplitMix64;
use sim::{Agent, GameOutcome, PlayerId, SimGame};

use crate::eval::{evaluate, EvaluatorKind};
use crate::observation::PlayerObservation;
use crate::search::{ExpectiConfig, ExpectiSearcher, IsmctsConfig, IsmctsSearcher};
use crate::state::{Action, CatanState};

/// Catan adapter implementing [`sim::SimGame`] for 2–4 players.
#[derive(Debug, Clone, Copy)]
pub struct CatanGame {
    pub num_players: u8,
    pub default_seed: u64,
}

impl Default for CatanGame {
    fn default() -> Self {
        Self {
            num_players: 4,
            default_seed: 42,
        }
    }
}

impl SimGame for CatanGame {
    type State = CatanState;
    type Action = Action;

    fn num_players(&self) -> usize {
        self.num_players as usize
    }

    fn initial_state(&self) -> Self::State {
        CatanState::new(self.num_players, self.default_seed)
    }

    fn current_player(&self, state: &Self::State) -> PlayerId {
        state.acting_player as usize
    }

    fn legal_actions(&self, state: &Self::State) -> Vec<Self::Action> {
        state.legal_actions()
    }

    fn apply_action(
        &self,
        state: &Self::State,
        action: &Self::Action,
    ) -> Result<Self::State, String> {
        state.apply(*action)
    }

    fn outcome(&self, state: &Self::State) -> Option<GameOutcome> {
        state.winner.map(|w| GameOutcome::Winner(w as usize))
    }
}

/// Uniform-random legal action baseline.
pub struct RandomAgent {
    name: String,
    rng: SplitMix64,
}

impl RandomAgent {
    pub fn new(seed: u64) -> Self {
        Self {
            name: format!("Random(seed={seed})"),
            rng: SplitMix64::new(seed),
        }
    }
}

impl Agent<CatanGame> for RandomAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn select_action(
        &mut self,
        _game: &CatanGame,
        _state: &CatanState,
        legal_actions: &[Action],
        _history: &[Action],
    ) -> Action {
        legal_actions[self.rng.gen_range(legal_actions.len())]
    }
}

/// 1-ply greedy agent evaluating each action's expected post-action value (Catanatron `ValueFunctionPlayer`).
pub struct ValueAgent {
    name: String,
    kind: EvaluatorKind,
}

impl ValueAgent {
    pub fn new(name: impl Into<String>, kind: EvaluatorKind) -> Self {
        Self {
            name: name.into(),
            kind,
        }
    }
}

impl Agent<CatanGame> for ValueAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn select_action(
        &mut self,
        _game: &CatanGame,
        state: &CatanState,
        legal_actions: &[Action],
        _history: &[Action],
    ) -> Action {
        if legal_actions.len() == 1 {
            return legal_actions[0];
        }
        let me = state.acting_player as usize;
        let mut best_act = legal_actions[0];
        let mut best_val = f64::NEG_INFINITY;
        for &act in legal_actions {
            let outcomes = state.expand_spectrum(act);
            if outcomes.is_empty() {
                continue;
            }
            let ev: f64 = outcomes
                .iter()
                .map(|(s, p)| p * evaluate(s, me, self.kind))
                .sum();
            if ev > best_val {
                best_val = ev;
                best_act = act;
            }
        }
        best_act
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExpectiMetrics {
    pub decisions: u64,
    pub total_nodes: u64,
    pub total_beta_cutoffs: u64,
    pub total_first_move_cutoffs: u64,
    pub total_tie_breaks: u64,
}

impl ExpectiMetrics {
    pub fn avg_nodes(&self) -> f64 {
        if self.decisions == 0 {
            0.0
        } else {
            self.total_nodes as f64 / self.decisions as f64
        }
    }

    pub fn first_move_cutoff_rate(&self) -> f64 {
        if self.total_beta_cutoffs == 0 {
            0.0
        } else {
            self.total_first_move_cutoffs as f64 / self.total_beta_cutoffs as f64
        }
    }
}

/// Expectiminimax Alpha-Beta agent (supports both static `AlphaBetaPlayer` and
/// phase-aware `CognitivePlayer` via `ExpectiConfig::evaluator`).
pub struct ExpectiAbAgent {
    name: String,
    searcher: ExpectiSearcher,
    metrics: ExpectiMetrics,
}

impl ExpectiAbAgent {
    pub fn new(name: impl Into<String>, config: ExpectiConfig) -> Self {
        Self {
            name: name.into(),
            searcher: ExpectiSearcher::new(config),
            metrics: ExpectiMetrics::default(),
        }
    }

    pub fn metrics(&self) -> &ExpectiMetrics {
        &self.metrics
    }
}

impl Agent<CatanGame> for ExpectiAbAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn select_action(
        &mut self,
        _game: &CatanGame,
        state: &CatanState,
        legal_actions: &[Action],
        _history: &[Action],
    ) -> Action {
        if legal_actions.len() == 1 {
            return legal_actions[0];
        }
        let me = state.acting_player as usize;
        let res = self.searcher.search(state, me);
        self.metrics.decisions += 1;
        self.metrics.total_nodes += res.stats.nodes;
        self.metrics.total_beta_cutoffs += res.stats.beta_cutoffs;
        self.metrics.total_first_move_cutoffs += res.stats.first_move_cutoffs;
        self.metrics.total_tie_breaks += res.stats.tie_breaks;
        res.best_action
    }
}

/// Fair imperfect-information MCTS agent (operates strictly through [`PlayerObservation`]).
pub struct IsmctsAgent {
    name: String,
    searcher: IsmctsSearcher,
}

impl IsmctsAgent {
    pub fn new(name: impl Into<String>, config: IsmctsConfig) -> Self {
        Self {
            name: name.into(),
            searcher: IsmctsSearcher::new(config),
        }
    }
}

impl Agent<CatanGame> for IsmctsAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn select_action(
        &mut self,
        _game: &CatanGame,
        state: &CatanState,
        legal_actions: &[Action],
        _history: &[Action],
    ) -> Action {
        if legal_actions.len() == 1 {
            return legal_actions[0];
        }
        let obs = PlayerObservation::from_state(state, state.acting_player as usize);
        self.searcher.select_action(&obs)
    }
}
