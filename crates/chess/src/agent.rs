//! `sim::SimGame` adapter for Chess plus built-in agents:
//! - [`AlphaBetaAgent`] (our bitboard engine)
//! - [`RandomAgent`] (seeded baseline)
//! - [`ExternalUciAgent`] (drives Stockfish or any UCI engine over stdio)

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Duration;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use sim::{Agent, GameOutcome, PlayerId, SimGame};

use crate::board::{Board, STARTPOS_FEN};
use crate::movegen::{generate_legal, Move};
use crate::search::{SearchConfig, Searcher};
use crate::types::Color;

/// Full game state tracked inside [`sim::Arena`] (board + repetition hash history).
#[derive(Debug, Clone)]
pub struct ChessState {
    pub board: Board,
    pub initial_fen: String,
    pub history: Vec<u64>,
}

impl ChessState {
    pub fn startpos() -> Self {
        let board = Board::startpos();
        Self {
            initial_fen: STARTPOS_FEN.to_string(),
            history: vec![board.hash()],
            board,
        }
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let board = Board::from_fen(fen)?;
        Ok(Self {
            initial_fen: board.to_fen(),
            history: vec![board.hash()],
            board,
        })
    }

    /// Count how many times the current position hash has occurred in this game.
    pub fn repetition_count(&self) -> usize {
        let h = self.board.hash();
        self.history.iter().filter(|&&x| x == h).count()
    }
}

/// Chess adapter implementing [`sim::SimGame`]. Seat `0` is White, seat `1` is Black.
#[derive(Debug, Default, Clone, Copy)]
pub struct ChessGame;

impl SimGame for ChessGame {
    type State = ChessState;
    type Action = Move;

    fn num_players(&self) -> usize {
        2
    }

    fn initial_state(&self) -> Self::State {
        ChessState::startpos()
    }

    fn current_player(&self, state: &Self::State) -> PlayerId {
        state.board.side_to_move().index()
    }

    fn legal_actions(&self, state: &Self::State) -> Vec<Self::Action> {
        generate_legal(&state.board).as_slice().to_vec()
    }

    fn apply_action(
        &self,
        state: &Self::State,
        action: &Self::Action,
    ) -> Result<Self::State, String> {
        let legal = generate_legal(&state.board);
        if !legal.as_slice().contains(action) {
            return Err(format!("move {} is not legal", action.to_uci()));
        }
        let next_board = state.board.make_move(*action);
        let mut history = state.history.clone();
        history.push(next_board.hash());
        Ok(ChessState {
            board: next_board,
            initial_fen: state.initial_fen.clone(),
            history,
        })
    }

    fn outcome(&self, state: &Self::State) -> Option<GameOutcome> {
        let legal = generate_legal(&state.board);
        if legal.is_empty() {
            if state.board.in_check() {
                let winner = state.board.side_to_move().flip().index();
                return Some(GameOutcome::Winner(winner));
            } else {
                return Some(GameOutcome::Draw("stalemate".into()));
            }
        }
        if state.board.halfmove_clock() >= 100 {
            return Some(GameOutcome::Draw("50-move rule".into()));
        }
        if state.board.is_insufficient_material() {
            return Some(GameOutcome::Draw("insufficient material".into()));
        }
        if state.repetition_count() >= 3 {
            return Some(GameOutcome::Draw("threefold repetition".into()));
        }
        None
    }

    fn format_action(&self, action: &Self::Action) -> String {
        action.to_uci()
    }
}

/// Cumulative stats gathered by [`AlphaBetaAgent`] across a match.
#[derive(Debug, Clone, Default)]
pub struct AgentMetrics {
    pub moves_played: u64,
    pub total_nodes: u64,
    pub total_beta_cutoffs: u64,
    pub total_first_move_cutoffs: u64,
    pub total_depth_reached: u64,
}

impl AgentMetrics {
    pub fn avg_nodes_per_move(&self) -> f64 {
        if self.moves_played == 0 {
            0.0
        } else {
            self.total_nodes as f64 / self.moves_played as f64
        }
    }

    pub fn avg_depth(&self) -> f64 {
        if self.moves_played == 0 {
            0.0
        } else {
            self.total_depth_reached as f64 / self.moves_played as f64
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

/// Agent backed by our bitboard alpha-beta [`Searcher`].
pub struct AlphaBetaAgent {
    name: String,
    searcher: Searcher,
    metrics: AgentMetrics,
}

impl AlphaBetaAgent {
    pub fn new(name: impl Into<String>, config: SearchConfig) -> Self {
        Self {
            name: name.into(),
            searcher: Searcher::new(config),
            metrics: AgentMetrics::default(),
        }
    }

    pub fn metrics(&self) -> &AgentMetrics {
        &self.metrics
    }
}

impl Agent<ChessGame> for AlphaBetaAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn on_game_start(&mut self, _seat: PlayerId, _initial_state: &ChessState) {
        self.searcher.clear();
    }

    fn select_action(
        &mut self,
        _game: &ChessGame,
        state: &ChessState,
        legal_actions: &[Move],
        _history: &[Move],
    ) -> Move {
        let res = self.searcher.search(&state.board, &state.history, |_, _, _, _| {});
        self.metrics.moves_played += 1;
        self.metrics.total_nodes += res.stats.total_nodes();
        self.metrics.total_beta_cutoffs += res.stats.beta_cutoffs;
        self.metrics.total_first_move_cutoffs += res.stats.first_move_cutoffs;
        self.metrics.total_depth_reached += res.stats.depth_reached as u64;

        if !res.best_move.is_null() {
            res.best_move
        } else {
            legal_actions[0]
        }
    }
}

/// Uniform-random legal move agent (sanity baseline).
pub struct RandomAgent {
    name: String,
    rng: StdRng,
}

impl RandomAgent {
    pub fn new(seed: u64) -> Self {
        Self {
            name: format!("Random(seed={seed})"),
            rng: StdRng::seed_from_u64(seed),
        }
    }
}

impl Agent<ChessGame> for RandomAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn select_action(
        &mut self,
        _game: &ChessGame,
        _state: &ChessState,
        legal_actions: &[Move],
        _history: &[Move],
    ) -> Move {
        let idx = self.rng.gen_range(0..legal_actions.len());
        legal_actions[idx]
    }
}

/// Search limit passed to an external UCI engine (like Stockfish).
#[derive(Debug, Clone)]
pub enum UciGoLimit {
    Depth(u8),
    MoveTime(Duration),
    Nodes(u64),
}

/// External UCI engine process driver (e.g. Stockfish 16).
pub struct ExternalUciAgent {
    name: String,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    limit: UciGoLimit,
}

impl ExternalUciAgent {
    /// Spawn a UCI binary at `program`, perform the `uci`/`isready` handshake,
    /// and apply any `options` as `setoption name <k> value <v>`.
    pub fn spawn(
        name: impl Into<String>,
        program: &str,
        options: &[(&str, String)],
        limit: UciGoLimit,
    ) -> Result<Self, String> {
        let mut child = Command::new(program)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn UCI engine '{program}': {e}"))?;

        let stdin = child.stdin.take().ok_or("failed to open UCI stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("failed to open UCI stdout")?);

        let mut agent = Self {
            name: name.into(),
            child,
            stdin,
            stdout,
            limit,
        };

        agent.send("uci")?;
        agent.wait_for("uciok")?;

        for (k, v) in options {
            agent.send(&format!("setoption name {k} value {v}"))?;
        }
        agent.send("isready")?;
        agent.wait_for("readyok")?;

        Ok(agent)
    }

    fn send(&mut self, cmd: &str) -> Result<(), String> {
        writeln!(self.stdin, "{cmd}").map_err(|e| format!("UCI write '{cmd}': {e}"))?;
        self.stdin.flush().map_err(|e| format!("UCI flush: {e}"))
    }

    fn wait_for(&mut self, token: &str) -> Result<(), String> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("UCI read error: {e}"))?;
            if n == 0 {
                return Err(format!("UCI engine exited before sending '{token}'"));
            }
            if line.trim() == token || line.starts_with(token) {
                return Ok(());
            }
        }
    }

    fn read_bestmove(&mut self) -> Result<String, String> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("UCI read error: {e}"))?;
            if n == 0 {
                return Err("UCI engine exited before sending bestmove".into());
            }
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("bestmove ") {
                if let Some(mv) = rest.split_whitespace().next() {
                    return Ok(mv.to_string());
                }
            }
        }
    }
}

impl Agent<ChessGame> for ExternalUciAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn on_game_start(&mut self, _seat: PlayerId, _initial_state: &ChessState) {
        let _ = self.send("ucinewgame");
        let _ = self.send("isready");
        let _ = self.wait_for("readyok");
    }

    fn select_action(
        &mut self,
        _game: &ChessGame,
        state: &ChessState,
        legal_actions: &[Move],
        history: &[Move],
    ) -> Move {
        let pos_cmd = if history.is_empty() {
            format!("position fen {}", state.initial_fen)
        } else {
            let mv_str: Vec<String> = history.iter().map(|m| m.to_uci()).collect();
            format!("position fen {} moves {}", state.initial_fen, mv_str.join(" "))
        };
        if self.send(&pos_cmd).is_err() {
            return legal_actions[0];
        }
        let go_cmd = match self.limit {
            UciGoLimit::Depth(d) => format!("go depth {d}"),
            UciGoLimit::MoveTime(dur) => format!("go movetime {}", dur.as_millis().max(1)),
            UciGoLimit::Nodes(n) => format!("go nodes {}", n.max(1)),
        };
        if self.send(&go_cmd).is_err() {
            return legal_actions[0];
        }
        match self.read_bestmove() {
            Ok(uci) => state
                .board
                .parse_uci_move(&uci)
                .unwrap_or(legal_actions[0]),
            Err(_) => legal_actions[0],
        }
    }
}

impl Drop for ExternalUciAgent {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

/// Curated set of balanced opening positions (after 2-3 book moves) so deterministic
/// engine matches test diverse pawn structures and openings instead of replaying one game.
pub fn standard_openings() -> Vec<ChessState> {
    let lines: &[&[&str]] = &[
        &["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],         // Ruy Lopez
        &["e2e4", "c7c5", "g1f3", "d7d6"],                 // Sicilian
        &["d2d4", "d7d5", "c2c4", "e7e6"],                 // Queen's Gambit Declined
        &["e2e4", "e7e6", "d2d4", "d7d5"],                 // French Defense
        &["e2e4", "c7c6", "d2d4", "d7d5"],                 // Caro-Kann
        &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"], // Italian Game
        &["d2d4", "g8f6", "c2c4", "g7g6"],                 // King's Indian
        &["c2c4", "e7e5", "b1c3", "g8f6"],                 // English Opening
    ];

    lines
        .iter()
        .map(|moves| {
            let mut b = Board::startpos();
            for &uci in *moves {
                let mv = b.parse_uci_move(uci).expect("opening move is valid");
                b = b.make_move(mv);
            }
            ChessState::from_fen(&b.to_fen()).expect("opening fen is valid")
        })
        .collect()
}

pub fn seat_color(seat: PlayerId) -> Color {
    if seat == 0 {
        Color::White
    } else {
        Color::Black
    }
}
