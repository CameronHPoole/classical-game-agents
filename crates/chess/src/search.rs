//! Alpha-beta (Negamax) search with iterative deepening, quiescence search,
//! transposition table, and move ordering (TT/PV, MVV-LVA, Killer, History).

use std::time::{Duration, Instant};

use crate::board::Board;
use crate::eval::{evaluate, PIECE_VALUE};
use crate::movegen::{generate_legal, generate_legal_tactical, Move, MoveList};
use crate::types::Piece;

pub const MAX_PLY: usize = 64;
pub const INF: i32 = 32_000;
pub const MATE_SCORE: i32 = 30_000;
pub const MATE_THRESHOLD: i32 = MATE_SCORE - 128;

/// Search configuration allowing features like move ordering, TT, and qsearch
/// to be toggled for ablation benchmarks.
#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub max_depth: u8,
    pub time_limit: Option<Duration>,
    pub tt_size_mb: usize,
    pub use_move_ordering: bool,
    pub use_quiescence: bool,
    pub use_tt: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            max_depth: 6,
            time_limit: None,
            tt_size_mb: 16,
            use_move_ordering: true,
            use_quiescence: true,
            use_tt: true,
        }
    }
}

/// Telemetry collected during a search.
#[derive(Debug, Clone, Default)]
pub struct SearchStats {
    pub nodes: u64,
    pub qnodes: u64,
    pub tt_hits: u64,
    pub tt_cutoffs: u64,
    pub beta_cutoffs: u64,
    pub first_move_cutoffs: u64,
    pub depth_reached: u8,
    pub elapsed: Duration,
}

impl SearchStats {
    pub fn total_nodes(&self) -> u64 {
        self.nodes + self.qnodes
    }

    pub fn nps(&self) -> u64 {
        let secs = self.elapsed.as_secs_f64();
        if secs <= 0.0 {
            0
        } else {
            (self.total_nodes() as f64 / secs) as u64
        }
    }

    pub fn first_move_cutoff_rate(&self) -> f64 {
        if self.beta_cutoffs == 0 {
            0.0
        } else {
            self.first_move_cutoffs as f64 / self.beta_cutoffs as f64
        }
    }
}

/// Output of a completed search.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub best_move: Move,
    pub score: i32,
    pub pv: Vec<Move>,
    pub stats: SearchStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Bound {
    None = 0,
    Exact = 1,
    Lower = 2,
    Upper = 3,
}

#[derive(Clone, Copy)]
struct TtEntry {
    key: u64,
    best_move: Move,
    score: i16,
    depth: u8,
    bound: Bound,
}

impl Default for TtEntry {
    fn default() -> Self {
        Self {
            key: 0,
            best_move: Move::NULL,
            score: 0,
            depth: 0,
            bound: Bound::None,
        }
    }
}

/// Stateful alpha-beta searcher retaining its transposition table, killer moves,
/// and history heuristic table across moves in a game.
pub struct Searcher {
    tt: Vec<TtEntry>,
    tt_mask: usize,
    killers: [[Move; 2]; MAX_PLY],
    history: [[[i32; 64]; 64]; 2],
    pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    config: SearchConfig,
    stats: SearchStats,
    start_time: Instant,
    deadline: Option<Instant>,
    aborted: bool,
}

impl Searcher {
    pub fn new(config: SearchConfig) -> Self {
        let (tt, tt_mask) = Self::alloc_tt(config.tt_size_mb);
        Self {
            tt,
            tt_mask,
            killers: [[Move::NULL; 2]; MAX_PLY],
            history: [[[0; 64]; 64]; 2],
            pv_table: [[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            config,
            stats: SearchStats::default(),
            start_time: Instant::now(),
            deadline: None,
            aborted: false,
        }
    }

    fn alloc_tt(size_mb: usize) -> (Vec<TtEntry>, usize) {
        let entry_size = std::mem::size_of::<TtEntry>().max(1);
        let bytes = size_mb.max(1) * 1024 * 1024;
        let raw_count = (bytes / entry_size).max(1024);
        let count = raw_count.next_power_of_two() >> 1;
        let count = count.max(1024);
        (vec![TtEntry::default(); count], count - 1)
    }

    pub fn resize_tt(&mut self, size_mb: usize) {
        self.config.tt_size_mb = size_mb;
        let (tt, mask) = Self::alloc_tt(size_mb);
        self.tt = tt;
        self.tt_mask = mask;
    }

    pub fn clear(&mut self) {
        for e in &mut self.tt {
            *e = TtEntry::default();
        }
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.history = [[[0; 64]; 64]; 2];
    }

    pub fn config(&self) -> &SearchConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut SearchConfig {
        &mut self.config
    }

    /// Run iterative deepening alpha-beta search from `board` given prior `history_hashes`.
    /// Optional `on_info` callback fires after each completed depth (used by UCI).
    pub fn search<F>(
        &mut self,
        board: &Board,
        history_hashes: &[u64],
        mut on_info: F,
    ) -> SearchResult
    where
        F: FnMut(u8, i32, &[Move], &SearchStats),
    {
        self.start_time = Instant::now();
        self.deadline = self.config.time_limit.map(|d| self.start_time + d);
        self.aborted = false;
        self.stats = SearchStats::default();
        self.killers = [[Move::NULL; 2]; MAX_PLY];

        // Age history scores between searches so old heuristics decay cleanly.
        for side_table in &mut self.history {
            for from_table in side_table {
                for score in from_table {
                    *score /= 2;
                }
            }
        }

        let legal_root = generate_legal(board);
        if legal_root.is_empty() {
            return SearchResult {
                best_move: Move::NULL,
                score: if board.in_check() { -MATE_SCORE } else { 0 },
                pv: Vec::new(),
                stats: self.stats.clone(),
            };
        }

        // Default fallback to first legal move in case of an ultra-tight deadline.
        let mut best_move = legal_root.as_slice()[0];
        let mut best_score = 0;
        let mut best_pv = vec![best_move];

        let mut path_hashes = Vec::with_capacity(history_hashes.len() + MAX_PLY);
        path_hashes.extend_from_slice(history_hashes);
        if path_hashes.last().copied() != Some(board.hash()) {
            path_hashes.push(board.hash());
        }

        let max_depth = self.config.max_depth.max(1).min((MAX_PLY - 1) as u8);
        for depth in 1..=max_depth {
            self.pv_len[0] = 0;
            let score = self.negamax(board, depth, 0, -INF, INF, &mut path_hashes);

            if self.aborted && depth > 1 {
                break;
            }

            self.stats.depth_reached = depth;
            self.stats.elapsed = self.start_time.elapsed();

            let len = self.pv_len[0];
            if len > 0 && !self.pv_table[0][0].is_null() {
                best_move = self.pv_table[0][0];
                best_score = score;
                best_pv = self.pv_table[0][..len].to_vec();
            }

            on_info(depth, best_score, &best_pv, &self.stats);

            // Stop early if forced mate is already found.
            if best_score.abs() >= MATE_THRESHOLD {
                break;
            }

            if let Some(dl) = self.deadline {
                if Instant::now() >= dl {
                    break;
                }
            }
        }

        self.stats.elapsed = self.start_time.elapsed();
        SearchResult {
            best_move,
            score: best_score,
            pv: best_pv,
            stats: self.stats.clone(),
        }
    }

    #[inline]
    fn check_time(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if let Some(dl) = self.deadline {
            if (self.stats.nodes + self.stats.qnodes) & 2047 == 0 && Instant::now() >= dl {
                self.aborted = true;
                return true;
            }
        }
        false
    }

    #[inline]
    fn score_to_tt(score: i32, ply: usize) -> i16 {
        let s = if score > MATE_THRESHOLD {
            score + ply as i32
        } else if score < -MATE_THRESHOLD {
            score - ply as i32
        } else {
            score
        };
        s as i16
    }

    #[inline]
    fn score_from_tt(score: i16, ply: usize) -> i32 {
        let s = score as i32;
        if s > MATE_THRESHOLD {
            s - ply as i32
        } else if s < -MATE_THRESHOLD {
            s + ply as i32
        } else {
            s
        }
    }

    fn is_draw_in_search(&self, board: &Board, path_hashes: &[u64]) -> bool {
        if board.halfmove_clock() >= 100 || board.is_insufficient_material() {
            return true;
        }
        let h = board.hash();
        // Check if current position hash appeared earlier in the game/search path.
        // We scan backwards stepping by 2 plies (same side to move), bounded by halfmove_clock.
        let len = path_hashes.len();
        if len < 3 {
            return false;
        }
        let limit = (board.halfmove_clock() as usize).min(len - 1);
        let mut back = 2usize;
        while back <= limit {
            if path_hashes[len - 1 - back] == h {
                return true;
            }
            back += 2;
        }
        false
    }

    fn negamax(
        &mut self,
        board: &Board,
        depth: u8,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        path_hashes: &mut Vec<u64>,
    ) -> i32 {
        if ply < MAX_PLY {
            self.pv_len[ply] = 0;
        }

        if ply > 0 && self.check_time() {
            return 0;
        }

        if ply > 0 && self.is_draw_in_search(board, path_hashes) {
            return 0;
        }

        if ply >= MAX_PLY - 1 {
            return evaluate(board);
        }

        if depth == 0 {
            if self.config.use_quiescence {
                return self.quiescence(board, ply, alpha, beta);
            } else {
                self.stats.nodes += 1;
                return evaluate(board);
            }
        }

        self.stats.nodes += 1;

        let alpha_orig = alpha;
        let is_pv = beta - alpha > 1;
        let mut tt_move = Move::NULL;

        if self.config.use_tt {
            let idx = (board.hash() as usize) & self.tt_mask;
            let entry = self.tt[idx];
            if entry.bound != Bound::None && entry.key == board.hash() {
                self.stats.tt_hits += 1;
                tt_move = entry.best_move;
                if entry.depth >= depth && !is_pv && ply > 0 {
                    let tt_score = Self::score_from_tt(entry.score, ply);
                    match entry.bound {
                        Bound::Exact => {
                            self.stats.tt_cutoffs += 1;
                            return tt_score;
                        }
                        Bound::Lower if tt_score >= beta => {
                            self.stats.tt_cutoffs += 1;
                            return tt_score;
                        }
                        Bound::Upper if tt_score <= alpha => {
                            self.stats.tt_cutoffs += 1;
                            return tt_score;
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut moves = generate_legal(board);
        if moves.is_empty() {
            return if board.in_check() {
                -MATE_SCORE + ply as i32
            } else {
                0
            };
        }

        let mut scores = [0i32; 256];
        if self.config.use_move_ordering {
            self.score_moves(board, &moves, tt_move, ply, &mut scores);
        }

        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let count = moves.len();

        for i in 0..count {
            if self.config.use_move_ordering {
                Self::pick_best(&mut moves, &mut scores, i);
            }
            let mv = moves.as_slice()[i];
            let next = board.make_move(mv);
            path_hashes.push(next.hash());

            let score = -self.negamax(&next, depth - 1, ply + 1, -beta, -alpha, path_hashes);

            path_hashes.pop();

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;

                if score > alpha {
                    alpha = score;

                    // Update triangular PV table
                    self.pv_table[ply][0] = mv;
                    let child_len = if ply + 1 < MAX_PLY {
                        self.pv_len[ply + 1]
                    } else {
                        0
                    };
                    let copy_len = child_len.min(MAX_PLY - 1 - ply);
                    for k in 0..copy_len {
                        self.pv_table[ply][k + 1] = self.pv_table[ply + 1][k];
                    }
                    self.pv_len[ply] = copy_len + 1;

                    if alpha >= beta {
                        self.stats.beta_cutoffs += 1;
                        if i == 0 {
                            self.stats.first_move_cutoffs += 1;
                        }
                        if self.config.use_move_ordering && !mv.is_capture() && !mv.is_promotion() {
                            self.record_quiet_cutoff(board, mv, depth, ply);
                        }
                        break;
                    }
                }
            }
        }

        if self.config.use_tt && !self.aborted {
            let bound = if best_score <= alpha_orig {
                Bound::Upper
            } else if best_score >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            let idx = (board.hash() as usize) & self.tt_mask;
            self.tt[idx] = TtEntry {
                key: board.hash(),
                best_move,
                score: Self::score_to_tt(best_score, ply),
                depth,
                bound,
            };
        }

        best_score
    }

    fn quiescence(&mut self, board: &Board, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        self.stats.qnodes += 1;
        if self.check_time() {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return evaluate(board);
        }

        let in_check = board.in_check();
        if !in_check {
            let stand_pat = evaluate(board);
            if stand_pat >= beta {
                return beta;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let mut moves = if in_check {
            generate_legal(board)
        } else {
            generate_legal_tactical(board)
        };

        if in_check && moves.is_empty() {
            return -MATE_SCORE + ply as i32;
        }

        let mut scores = [0i32; 256];
        if self.config.use_move_ordering {
            self.score_tactical_moves(board, &moves, &mut scores);
        }

        let count = moves.len();
        for i in 0..count {
            if self.config.use_move_ordering {
                Self::pick_best(&mut moves, &mut scores, i);
            }
            let mv = moves.as_slice()[i];
            let next = board.make_move(mv);
            let score = -self.quiescence(&next, ply + 1, -beta, -alpha);
            if self.aborted {
                return 0;
            }
            if score >= beta {
                return beta;
            }
            if score > alpha {
                alpha = score;
            }
        }

        alpha
    }

    fn score_moves(
        &self,
        board: &Board,
        moves: &MoveList,
        tt_move: Move,
        ply: usize,
        scores: &mut [i32; 256],
    ) {
        let side = board.side_to_move().index();
        let k0 = if ply < MAX_PLY {
            self.killers[ply][0]
        } else {
            Move::NULL
        };
        let k1 = if ply < MAX_PLY {
            self.killers[ply][1]
        } else {
            Move::NULL
        };

        for (i, &mv) in moves.as_slice().iter().enumerate() {
            if mv == tt_move {
                scores[i] = 1_000_000;
            } else if mv.is_capture() || mv.is_promotion() {
                scores[i] = 100_000 + Self::mvv_lva(board, mv);
            } else if mv == k0 {
                scores[i] = 90_000;
            } else if mv == k1 {
                scores[i] = 80_000;
            } else {
                scores[i] = self.history[side][mv.from().index()][mv.to().index()];
            }
        }
    }

    fn score_tactical_moves(&self, board: &Board, moves: &MoveList, scores: &mut [i32; 256]) {
        for (i, &mv) in moves.as_slice().iter().enumerate() {
            scores[i] = Self::mvv_lva(board, mv);
        }
    }

    #[inline]
    fn mvv_lva(board: &Board, mv: Move) -> i32 {
        let mut score = 0i32;
        if mv.is_capture() {
            let victim = if mv.is_en_passant() {
                Piece::Pawn
            } else {
                board
                    .piece_on(mv.to())
                    .map(|(_, p)| p)
                    .unwrap_or(Piece::Pawn)
            };
            let attacker = board
                .piece_on(mv.from())
                .map(|(_, p)| p)
                .unwrap_or(Piece::Pawn);
            score += PIECE_VALUE[victim.index()] * 16 - PIECE_VALUE[attacker.index()];
        }
        if let Some(promo) = mv.promotion_piece() {
            score += PIECE_VALUE[promo.index()] * 8;
        }
        score
    }

    #[inline]
    fn pick_best(moves: &mut MoveList, scores: &mut [i32; 256], start: usize) {
        let len = moves.len();
        let mut best_idx = start;
        let mut best_score = scores[start];
        for (j, &s) in scores.iter().enumerate().take(len).skip(start + 1) {
            if s > best_score {
                best_score = s;
                best_idx = j;
            }
        }
        if best_idx != start {
            moves.as_mut_slice().swap(start, best_idx);
            scores.swap(start, best_idx);
        }
    }

    #[inline]
    fn record_quiet_cutoff(&mut self, board: &Board, mv: Move, depth: u8, ply: usize) {
        if ply < MAX_PLY && self.killers[ply][0] != mv {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = mv;
        }
        let side = board.side_to_move().index();
        let bonus = (depth as i32) * (depth as i32);
        let slot = &mut self.history[side][mv.from().index()][mv.to().index()];
        *slot = (*slot + bonus).min(70_000);
    }
}
