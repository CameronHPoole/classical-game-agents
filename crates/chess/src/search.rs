//! Iterative-deepening Negamax Alpha-Beta search with:
//! - Lazy pseudo-legal move legality (avoids legality checks after beta cutoffs)
//! - Move ordering (TT/PV move, MVV-LVA captures, 2 killer moves, history heuristic)
//! - Depth-preferred 16-byte Transposition Table
//! - Principal Variation Search (PVS), Null-Move Pruning (NMP), Late Move Reductions (LMR)
//! - Quiescence search with stand-pat and delta pruning

use std::time::{Duration, Instant};

use crate::board::Board;
use crate::eval::{evaluate, PIECE_VALUE};
use crate::movegen::{generate_legal, generate_pseudo_legal, Move, MoveList};
use crate::types::Piece;

pub const MAX_PLY: usize = 64;
pub const INF: i32 = 32_000;
pub const MATE_SCORE: i32 = 30_000;
pub const MATE_THRESHOLD: i32 = MATE_SCORE - 128;

#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub max_depth: u8,
    pub time_limit: Option<Duration>,
    pub tt_size_mb: usize,
    pub use_move_ordering: bool,
    pub use_quiescence: bool,
    pub use_tt: bool,
    pub use_pruning: bool,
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
            use_pruning: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SearchStats {
    pub nodes: u64,
    pub qnodes: u64,
    pub beta_cutoffs: u64,
    pub first_move_cutoffs: u64,
    pub depth_reached: u8,
    pub elapsed: Duration,
}

impl SearchStats {
    #[inline]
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
}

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
#[repr(C)]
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
        let bytes = size_mb.max(1) * 1024 * 1024;
        let count = ((bytes / std::mem::size_of::<TtEntry>())
            .max(1024)
            .next_power_of_two()
            >> 1)
            .max(1024);
        (vec![TtEntry::default(); count], count - 1)
    }

    pub fn resize_tt(&mut self, size_mb: usize) {
        self.config.tt_size_mb = size_mb;
        let (tt, mask) = Self::alloc_tt(size_mb);
        self.tt = tt;
        self.tt_mask = mask;
    }

    pub fn clear(&mut self) {
        self.tt.fill(TtEntry::default());
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.history = [[[0; 64]; 64]; 2];
    }

    pub fn config_mut(&mut self) -> &mut SearchConfig {
        &mut self.config
    }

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

        for side in &mut self.history {
            for from in side {
                for score in from {
                    *score >>= 1;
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

        let mut best_move = legal_root.as_slice()[0];
        let mut best_score = 0;
        let mut best_pv = vec![best_move];

        let mut path = Vec::with_capacity(history_hashes.len() + MAX_PLY);
        path.extend_from_slice(history_hashes);
        if path.last().copied() != Some(board.hash()) {
            path.push(board.hash());
        }

        let max_depth = self.config.max_depth.clamp(1, (MAX_PLY - 1) as u8);
        for depth in 1..=max_depth {
            self.pv_len[0] = 0;
            let score = self.negamax(board, depth, 0, -INF, INF, true, &mut path);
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
            if best_score.abs() >= MATE_THRESHOLD
                || self.deadline.is_some_and(|dl| Instant::now() >= dl)
            {
                break;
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
        let s = i32::from(score);
        if s > MATE_THRESHOLD {
            s - ply as i32
        } else if s < -MATE_THRESHOLD {
            s + ply as i32
        } else {
            s
        }
    }

    #[inline]
    fn is_draw_in_search(&self, board: &Board, path: &[u64]) -> bool {
        if board.halfmove_clock() >= 100 || board.is_insufficient_material() {
            return true;
        }
        let len = path.len();
        if len < 3 {
            return false;
        }
        let h = board.hash();
        let limit = (board.halfmove_clock() as usize).min(len - 1);
        let mut back = 2;
        while back <= limit {
            if path[len - 1 - back] == h {
                return true;
            }
            back += 2;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        board: &Board,
        depth: u8,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        allow_null: bool,
        path: &mut Vec<u64>,
    ) -> i32 {
        if ply < MAX_PLY {
            self.pv_len[ply] = 0;
        }
        if ply > 0 && self.check_time() {
            return 0;
        }
        if ply > 0 && self.is_draw_in_search(board, path) {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return evaluate(board);
        }
        if depth == 0 {
            if self.config.use_quiescence {
                return self.quiescence(board, ply, alpha, beta);
            }
            self.stats.nodes += 1;
            return evaluate(board);
        }

        self.stats.nodes += 1;
        let alpha_orig = alpha;
        let is_pv = beta - alpha > 1;
        let mut tt_move = Move::NULL;

        if self.config.use_tt {
            let entry = self.tt[(board.hash() as usize) & self.tt_mask];
            if entry.bound != Bound::None && entry.key == board.hash() {
                tt_move = entry.best_move;
                if entry.depth >= depth && !is_pv && ply > 0 {
                    let s = Self::score_from_tt(entry.score, ply);
                    match entry.bound {
                        Bound::Exact => return s,
                        Bound::Lower if s >= beta => return s,
                        Bound::Upper if s <= alpha => return s,
                        _ => {}
                    }
                }
            }
        }

        let us = board.side_to_move();
        let in_check = board.in_check();

        // Null-Move Pruning (non-PV, not in check, non-pawn material present to avoid zugzwang)
        if self.config.use_pruning
            && !is_pv
            && allow_null
            && depth >= 3
            && !in_check
            && board.has_non_pawn_material(us)
        {
            let r = if depth >= 6 { 3 } else { 2 };
            let null_board = board.make_null_move();
            path.push(null_board.hash());
            let score = -self.negamax(
                &null_board,
                depth - 1 - r,
                ply + 1,
                -beta,
                -beta + 1,
                false,
                path,
            );
            path.pop();
            if self.aborted {
                return 0;
            }
            if score >= beta && score < MATE_THRESHOLD {
                return beta;
            }
        }

        // Lazy pseudo-legal generation: avoids checking legality of moves skipped after beta cutoffs.
        let mut moves = generate_pseudo_legal(board, false);
        let mut scores = [0i32; 256];
        if self.config.use_move_ordering {
            self.score_moves(board, &moves, tt_move, ply, &mut scores);
        }

        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut legal_tried = 0usize;
        let count = moves.len();

        for i in 0..count {
            if self.config.use_move_ordering {
                Self::pick_best(&mut moves, &mut scores, i);
            }
            let mv = moves.as_slice()[i];
            let next = board.make_move(mv);
            if next.is_king_attacked(us) {
                continue;
            }
            legal_tried += 1;

            path.push(next.hash());
            let score = if !self.config.use_pruning || legal_tried == 1 {
                -self.negamax(&next, depth - 1, ply + 1, -beta, -alpha, true, path)
            } else {
                // Late Move Reductions (quiet, non-check late moves) + Principal Variation Search
                let is_quiet = !mv.is_capture() && !mv.is_promotion();
                let reduce =
                    depth >= 3 && legal_tried > 3 && !in_check && is_quiet && !next.in_check();
                let mut s = if reduce {
                    -self.negamax(&next, depth - 2, ply + 1, -alpha - 1, -alpha, true, path)
                } else {
                    -self.negamax(&next, depth - 1, ply + 1, -alpha - 1, -alpha, true, path)
                };
                if !self.aborted && s > alpha && (reduce || s < beta) {
                    s = -self.negamax(&next, depth - 1, ply + 1, -beta, -alpha, true, path);
                }
                s
            };
            path.pop();

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;

                if score > alpha {
                    alpha = score;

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
                        if legal_tried == 1 {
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

        if legal_tried == 0 {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                0
            };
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
            let cur = self.tt[idx];
            if cur.key != board.hash() || depth >= cur.depth || bound == Bound::Exact {
                self.tt[idx] = TtEntry {
                    key: board.hash(),
                    best_move,
                    score: Self::score_to_tt(best_score, ply),
                    depth,
                    bound,
                };
            }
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

        let us = board.side_to_move();
        let in_check = board.in_check();
        let stand_pat = if !in_check {
            let sp = evaluate(board);
            if sp >= beta {
                return beta;
            }
            if sp > alpha {
                alpha = sp;
            }
            sp
        } else {
            -INF
        };

        let mut moves = generate_pseudo_legal(board, !in_check);
        let mut scores = [0i32; 256];
        if self.config.use_move_ordering {
            for (i, &mv) in moves.as_slice().iter().enumerate() {
                scores[i] = Self::mvv_lva(board, mv);
            }
        }

        let mut legal_tried = 0usize;
        let count = moves.len();
        for i in 0..count {
            if self.config.use_move_ordering {
                Self::pick_best(&mut moves, &mut scores, i);
            }
            let mv = moves.as_slice()[i];

            // Delta pruning: skip captures that cannot plausibly raise alpha.
            if self.config.use_pruning && !in_check && !mv.is_promotion() {
                let victim = if mv.is_en_passant() {
                    Piece::Pawn
                } else {
                    board.piece_on(mv.to()).map_or(Piece::Pawn, |(_, p)| p)
                };
                if stand_pat + PIECE_VALUE[victim.index()] + 200 < alpha {
                    continue;
                }
            }

            let next = board.make_move(mv);
            if next.is_king_attacked(us) {
                continue;
            }
            legal_tried += 1;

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

        if in_check && legal_tried == 0 {
            return -MATE_SCORE + ply as i32;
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
        let (k0, k1) = if ply < MAX_PLY {
            (self.killers[ply][0], self.killers[ply][1])
        } else {
            (Move::NULL, Move::NULL)
        };
        for (i, &mv) in moves.as_slice().iter().enumerate() {
            scores[i] = if mv == tt_move {
                1_000_000
            } else if mv.is_capture() || mv.is_promotion() {
                100_000 + Self::mvv_lva(board, mv)
            } else if mv == k0 {
                90_000
            } else if mv == k1 {
                80_000
            } else {
                self.history[side][mv.from().index()][mv.to().index()]
            };
        }
    }

    #[inline]
    fn mvv_lva(board: &Board, mv: Move) -> i32 {
        let mut score = 0;
        if mv.is_capture() {
            let victim = if mv.is_en_passant() {
                Piece::Pawn
            } else {
                board.piece_on(mv.to()).map_or(Piece::Pawn, |(_, p)| p)
            };
            let attacker = board.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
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
        let slot = &mut self.history[side][mv.from().index()][mv.to().index()];
        *slot = (*slot + i32::from(depth) * i32::from(depth)).min(70_000);
    }
}
