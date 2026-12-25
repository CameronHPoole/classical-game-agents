//! Generic turn-based simulation arena for classical game-playing agents
//! (supports both 2-player deterministic games like Chess and multi-player
//! stochastic games like Catan).

pub mod elo;

use std::fmt;
use std::time::{Duration, Instant};

pub type PlayerId = usize;

#[derive(Debug, Clone, PartialEq)]
pub enum GameOutcome {
    Winner(PlayerId),
    Draw(String),
    Scores(Vec<f64>),
    Aborted(String),
}

/// Core trait for turn-based games run inside [`Arena`].
pub trait SimGame {
    type State: Clone + fmt::Debug;
    type Action: Clone + PartialEq + fmt::Debug;

    fn num_players(&self) -> usize;
    fn initial_state(&self) -> Self::State;
    fn current_player(&self, state: &Self::State) -> PlayerId;
    fn legal_actions(&self, state: &Self::State) -> Vec<Self::Action>;
    fn apply_action(
        &self,
        state: &Self::State,
        action: &Self::Action,
    ) -> Result<Self::State, String>;
    fn outcome(&self, state: &Self::State) -> Option<GameOutcome>;
    fn format_action(&self, action: &Self::Action) -> String {
        format!("{action:?}")
    }
}

/// Decision-making agent for a [`SimGame`].
pub trait Agent<G: SimGame> {
    fn name(&self) -> &str;
    fn on_game_start(&mut self, _seat: PlayerId, _initial_state: &G::State) {}
    fn select_action(
        &mut self,
        game: &G,
        state: &G::State,
        legal_actions: &[G::Action],
        history: &[G::Action],
    ) -> G::Action;
}

#[derive(Debug, Clone)]
pub struct GameReport<G: SimGame> {
    pub outcome: GameOutcome,
    pub plies: usize,
    pub total_time_by_player: Vec<Duration>,
    pub final_state: G::State,
}

#[derive(Debug, Clone)]
pub struct MatchConfig {
    pub max_plies: usize,
    pub num_games: usize,
    pub swap_seats: bool,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            max_plies: 400,
            num_games: 10,
            swap_seats: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HeadToHeadSummary<G: SimGame> {
    pub agent_a: String,
    pub agent_b: String,
    pub a_wins: usize,
    pub b_wins: usize,
    pub draws: usize,
    pub aborted: usize,
    pub a_wins_as_seat0: usize,
    pub a_wins_as_seat1: usize,
    pub total_plies: usize,
    pub a_total_time: Duration,
    pub b_total_time: Duration,
    pub games: Vec<(usize, GameReport<G>)>,
}

impl<G: SimGame> HeadToHeadSummary<G> {
    pub fn avg_plies(&self) -> f64 {
        if self.games.is_empty() {
            0.0
        } else {
            self.total_plies as f64 / self.games.len() as f64
        }
    }

    pub fn elo_estimate(&self) -> Option<elo::EloEstimate> {
        elo::estimate_elo(self.a_wins, self.draws, self.b_wins)
    }
}

pub struct Arena;

impl Arena {
    pub fn play_game<G: SimGame>(
        game: &G,
        agents: &mut [&mut dyn Agent<G>],
        start_state: Option<G::State>,
        max_plies: usize,
    ) -> GameReport<G> {
        let n = game.num_players();
        assert_eq!(agents.len(), n, "expected {n} agents, got {}", agents.len());

        let mut state = start_state.unwrap_or_else(|| game.initial_state());
        for (seat, agent) in agents.iter_mut().enumerate() {
            agent.on_game_start(seat, &state);
        }

        let mut history = Vec::new();
        let mut total_time_by_player = vec![Duration::ZERO; n];

        let outcome = loop {
            if let Some(out) = game.outcome(&state) {
                break out;
            }
            if history.len() >= max_plies {
                break GameOutcome::Draw(format!("max_plies ({max_plies}) reached"));
            }

            let player = game.current_player(&state);
            let legal = game.legal_actions(&state);
            if legal.is_empty() {
                break GameOutcome::Aborted("no legal actions in non-terminal state".into());
            }

            let t0 = Instant::now();
            let action = agents[player].select_action(game, &state, &legal, &history);
            total_time_by_player[player] += t0.elapsed();

            match game.apply_action(&state, &action) {
                Ok(next) => {
                    history.push(action);
                    state = next;
                }
                Err(err) => {
                    break GameOutcome::Aborted(format!(
                        "agent '{}' played illegal action {}: {err}",
                        agents[player].name(),
                        game.format_action(&action)
                    ));
                }
            }
        };

        GameReport {
            outcome,
            plies: history.len(),
            total_time_by_player,
            final_state: state,
        }
    }

    pub fn play_head_to_head<G: SimGame>(
        game: &G,
        agent_a: &mut dyn Agent<G>,
        agent_b: &mut dyn Agent<G>,
        config: &MatchConfig,
        openings: &[G::State],
    ) -> HeadToHeadSummary<G> {
        assert_eq!(
            game.num_players(),
            2,
            "head-to-head requires a 2-player game"
        );

        let mut s = HeadToHeadSummary {
            agent_a: agent_a.name().to_string(),
            agent_b: agent_b.name().to_string(),
            a_wins: 0,
            b_wins: 0,
            draws: 0,
            aborted: 0,
            a_wins_as_seat0: 0,
            a_wins_as_seat1: 0,
            total_plies: 0,
            a_total_time: Duration::ZERO,
            b_total_time: Duration::ZERO,
            games: Vec::with_capacity(config.num_games),
        };

        for idx in 0..config.num_games {
            let a_seat = usize::from(config.swap_seats && idx % 2 == 1);
            let opening = (!openings.is_empty()).then(|| {
                let oi = if config.swap_seats { idx / 2 } else { idx } % openings.len();
                openings[oi].clone()
            });

            let report = if a_seat == 0 {
                Self::play_game(game, &mut [agent_a, agent_b], opening, config.max_plies)
            } else {
                Self::play_game(game, &mut [agent_b, agent_a], opening, config.max_plies)
            };

            s.total_plies += report.plies;
            s.a_total_time += report.total_time_by_player[a_seat];
            s.b_total_time += report.total_time_by_player[1 - a_seat];

            match &report.outcome {
                GameOutcome::Winner(w) if *w == a_seat => {
                    s.a_wins += 1;
                    if a_seat == 0 {
                        s.a_wins_as_seat0 += 1;
                    } else {
                        s.a_wins_as_seat1 += 1;
                    }
                }
                GameOutcome::Winner(_) => s.b_wins += 1,
                GameOutcome::Draw(_) => s.draws += 1,
                GameOutcome::Aborted(_) | GameOutcome::Scores(_) => s.aborted += 1,
            }
            s.games.push((a_seat, report));
        }
        s
    }
}
