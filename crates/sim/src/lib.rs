//! Generic turn-based simulation environment for classical game-playing agents.
//!
//! Designed to support both 2-player deterministic games (like Chess) and
//! multi-player stochastic / imperfect-information games (like Catan) without
//! forcing game-specific search engines to pay dynamic-dispatch overhead inside
//! their inner search loops.

pub mod elo;

use std::fmt;
use std::time::{Duration, Instant};

/// Zero-indexed player seat identifier (`0..num_players`).
pub type PlayerId = usize;

/// Terminal outcome of a simulated game.
#[derive(Debug, Clone, PartialEq)]
pub enum GameOutcome {
    /// One or more winning players (usually a single player).
    Winner(PlayerId),
    /// Drawn game with reason.
    Draw(String),
    /// Multi-player scores/rankings (higher is better), useful for games like Catan.
    Scores(Vec<f64>),
    /// Terminated early because `max_plies` was reached.
    Aborted(String),
}

/// Core trait for any turn-based game that can run inside [`Arena`].
pub trait SimGame {
    type State: Clone + fmt::Debug;
    type Action: Clone + PartialEq + fmt::Debug;

    /// Total number of seats/players in the game (2 for Chess, 3-4 for Catan).
    fn num_players(&self) -> usize;

    /// Construct the default starting state.
    fn initial_state(&self) -> Self::State;

    /// Player whose turn it is to act in `state`.
    fn current_player(&self, state: &Self::State) -> PlayerId;

    /// Legal actions available to [`Self::current_player`] in `state`.
    fn legal_actions(&self, state: &Self::State) -> Vec<Self::Action>;

    /// Advance `state` by applying `action`. Returns `Err` if illegal.
    fn apply_action(
        &self,
        state: &Self::State,
        action: &Self::Action,
    ) -> Result<Self::State, String>;

    /// Returns `Some(outcome)` if `state` is terminal, `None` otherwise.
    fn outcome(&self, state: &Self::State) -> Option<GameOutcome>;

    /// Optional human-readable representation of an action (e.g. UCI move string).
    fn format_action(&self, action: &Self::Action) -> String {
        format!("{action:?}")
    }
}

/// Decision-making agent for a [`SimGame`].
pub trait Agent<G: SimGame> {
    /// Human-readable agent name.
    fn name(&self) -> &str;

    /// Called before each new game starts (e.g. clear transposition tables / send `ucinewgame`).
    fn on_game_start(&mut self, _seat: PlayerId, _initial_state: &G::State) {}

    /// Choose an action from `legal_actions` given the current `state` and action history.
    fn select_action(
        &mut self,
        game: &G,
        state: &G::State,
        legal_actions: &[G::Action],
        history: &[G::Action],
    ) -> G::Action;
}

/// Record of a single action taken during a simulated game.
#[derive(Debug, Clone)]
pub struct PlyRecord<A> {
    pub ply: usize,
    pub player: PlayerId,
    pub action: A,
    pub think_time: Duration,
}

/// Complete trace and result of a single simulated game.
#[derive(Debug, Clone)]
pub struct GameReport<G: SimGame> {
    pub initial_state: G::State,
    pub final_state: G::State,
    pub outcome: GameOutcome,
    pub plies: Vec<PlyRecord<G::Action>>,
    pub total_time_by_player: Vec<Duration>,
}

/// Configuration for running a single game or a multi-game match.
#[derive(Debug, Clone)]
pub struct MatchConfig {
    /// Maximum number of plies before aborting a game as a draw/limit.
    pub max_plies: usize,
    /// Number of games to play in a 2-player match.
    pub num_games: usize,
    /// Alternate seats every game in 2-player matches (fair color balance).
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

/// Aggregate scoreboard for a 2-player head-to-head match (Player A vs Player B).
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
    pub games: Vec<(usize, GameReport<G>)>, // (seat of agent_a, report)
}

impl<G: SimGame> HeadToHeadSummary<G> {
    pub fn completed_games(&self) -> usize {
        self.a_wins + self.b_wins + self.draws
    }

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

/// Stateless simulation runner for single games and matches.
pub struct Arena;

impl Arena {
    /// Play a single game from `start_state` with `agents` indexed by `PlayerId`.
    pub fn play_game<G: SimGame>(
        game: &G,
        agents: &mut [&mut dyn Agent<G>],
        start_state: Option<G::State>,
        max_plies: usize,
    ) -> GameReport<G> {
        let num_players = game.num_players();
        assert_eq!(
            agents.len(),
            num_players,
            "expected {num_players} agents, got {}",
            agents.len()
        );

        let initial_state = start_state.unwrap_or_else(|| game.initial_state());
        for (seat, agent) in agents.iter_mut().enumerate() {
            agent.on_game_start(seat, &initial_state);
        }

        let mut state = initial_state.clone();
        let mut plies = Vec::new();
        let mut history = Vec::new();
        let mut total_time_by_player = vec![Duration::ZERO; num_players];

        let outcome = loop {
            if let Some(out) = game.outcome(&state) {
                break out;
            }
            if plies.len() >= max_plies {
                break GameOutcome::Draw(format!("max_plies ({max_plies}) reached"));
            }

            let player = game.current_player(&state);
            let legal = game.legal_actions(&state);
            if legal.is_empty() {
                break GameOutcome::Aborted("no legal actions in non-terminal state".into());
            }

            let t0 = Instant::now();
            let action = agents[player].select_action(game, &state, &legal, &history);
            let elapsed = t0.elapsed();
            total_time_by_player[player] += elapsed;

            match game.apply_action(&state, &action) {
                Ok(next) => {
                    plies.push(PlyRecord {
                        ply: plies.len(),
                        player,
                        action: action.clone(),
                        think_time: elapsed,
                    });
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
            initial_state,
            final_state: state,
            outcome,
            plies,
            total_time_by_player,
        }
    }

    /// Play a 2-player head-to-head match, optionally alternating seats and cycling through
    /// opening start states so both agents play both sides of each opening.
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

        let mut summary = HeadToHeadSummary {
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

        for game_idx in 0..config.num_games {
            let a_seat = if config.swap_seats && (game_idx % 2 == 1) {
                1
            } else {
                0
            };
            let opening = if openings.is_empty() {
                None
            } else {
                // When swapping seats, play each opening twice (once per color).
                let idx = if config.swap_seats {
                    (game_idx / 2) % openings.len()
                } else {
                    game_idx % openings.len()
                };
                Some(openings[idx].clone())
            };

            let report = if a_seat == 0 {
                let mut seats: [&mut dyn Agent<G>; 2] = [agent_a, agent_b];
                Self::play_game(game, &mut seats, opening, config.max_plies)
            } else {
                let mut seats: [&mut dyn Agent<G>; 2] = [agent_b, agent_a];
                Self::play_game(game, &mut seats, opening, config.max_plies)
            };

            summary.total_plies += report.plies.len();
            summary.a_total_time += report.total_time_by_player[a_seat];
            summary.b_total_time += report.total_time_by_player[1 - a_seat];

            match &report.outcome {
                GameOutcome::Winner(w) if *w == a_seat => {
                    summary.a_wins += 1;
                    if a_seat == 0 {
                        summary.a_wins_as_seat0 += 1;
                    } else {
                        summary.a_wins_as_seat1 += 1;
                    }
                }
                GameOutcome::Winner(_) => {
                    summary.b_wins += 1;
                }
                GameOutcome::Draw(_) => {
                    summary.draws += 1;
                }
                GameOutcome::Aborted(_) | GameOutcome::Scores(_) => {
                    summary.aborted += 1;
                }
            }

            summary.games.push((a_seat, report));
        }

        summary
    }
}
