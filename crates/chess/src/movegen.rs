//! Compact 16-bit move encoding, stack-allocated move list, and legal move generation.

use std::fmt;

use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks,
    Bitboard,
};
use crate::board::Board;
use crate::types::{CastleRights, Color, Piece, Square};

/// Move flags stored in the top 4 bits of [`Move`].
pub const FLAG_QUIET: u16 = 0;
pub const FLAG_DOUBLE_PAWN: u16 = 1;
pub const FLAG_KING_CASTLE: u16 = 2;
pub const FLAG_QUEEN_CASTLE: u16 = 3;
pub const FLAG_CAPTURE: u16 = 4;
pub const FLAG_EN_PASSANT: u16 = 5;
pub const FLAG_PROMO_N: u16 = 8;
pub const FLAG_PROMO_B: u16 = 9;
pub const FLAG_PROMO_R: u16 = 10;
pub const FLAG_PROMO_Q: u16 = 11;
pub const FLAG_PROMO_CAP_N: u16 = 12;
pub const FLAG_PROMO_CAP_B: u16 = 13;
pub const FLAG_PROMO_CAP_R: u16 = 14;
pub const FLAG_PROMO_CAP_Q: u16 = 15;

/// Compact 16-bit chess move: bits 0..6 `from`, bits 6..12 `to`, bits 12..16 `flags`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Move(u16);

impl Move {
    pub const NULL: Move = Move(0);

    #[inline]
    pub const fn new(from: Square, to: Square, flags: u16) -> Move {
        Move((from.raw() as u16) | ((to.raw() as u16) << 6) | (flags << 12))
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn from(self) -> Square {
        Square::new((self.0 & 0x3F) as u8)
    }

    #[inline]
    pub const fn to(self) -> Square {
        Square::new(((self.0 >> 6) & 0x3F) as u8)
    }

    #[inline]
    pub const fn flags(self) -> u16 {
        self.0 >> 12
    }

    #[inline]
    pub const fn is_capture(self) -> bool {
        (self.flags() & 4) != 0
    }

    #[inline]
    pub const fn is_promotion(self) -> bool {
        (self.flags() & 8) != 0
    }

    #[inline]
    pub const fn is_en_passant(self) -> bool {
        self.flags() == FLAG_EN_PASSANT
    }

    #[inline]
    pub const fn is_double_pawn_push(self) -> bool {
        self.flags() == FLAG_DOUBLE_PAWN
    }

    #[inline]
    pub const fn is_castle(self) -> bool {
        let f = self.flags();
        f == FLAG_KING_CASTLE || f == FLAG_QUEEN_CASTLE
    }

    #[inline]
    pub const fn promotion_piece(self) -> Option<Piece> {
        if !self.is_promotion() {
            return None;
        }
        Some(match self.flags() & 3 {
            0 => Piece::Knight,
            1 => Piece::Bishop,
            2 => Piece::Rook,
            _ => Piece::Queen,
        })
    }

    /// Format move in Universal Chess Interface (UCI) notation (e.g. `e2e4`, `e7e8q`).
    pub fn to_uci(self) -> String {
        if self.is_null() {
            return "0000".to_string();
        }
        let mut s = format!("{}{}", self.from().to_algebraic(), self.to().to_algebraic());
        if let Some(promo) = self.promotion_piece() {
            s.push(promo.to_uci_promo_char());
        }
        s
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_uci())
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_uci())
    }
}

/// Fixed-capacity stack-allocated move list (zero heap allocations during search).
#[derive(Clone, Copy)]
pub struct MoveList {
    moves: [Move; 256],
    len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline]
    pub const fn new() -> MoveList {
        MoveList {
            moves: [Move::NULL; 256],
            len: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < 256);
        self.moves[self.len] = mv;
        self.len += 1;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Move> {
        self.as_slice().iter()
    }
}

#[inline]
fn push_promotions(list: &mut MoveList, from: Square, to: Square, capture: bool) {
    if capture {
        list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
        list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
        list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
        list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
    } else {
        list.push(Move::new(from, to, FLAG_PROMO_Q));
        list.push(Move::new(from, to, FLAG_PROMO_R));
        list.push(Move::new(from, to, FLAG_PROMO_B));
        list.push(Move::new(from, to, FLAG_PROMO_N));
    }
}

/// Generate all pseudo-legal moves (or only captures + queen promotions when `tactical_only` is true).
pub fn generate_pseudo_legal(board: &Board, tactical_only: bool) -> MoveList {
    let mut list = MoveList::new();
    let us = board.side_to_move();
    let them = us.flip();
    let friendly = board.occupancy(us);
    let enemy = board.occupancy(them);
    let occ = friendly | enemy;
    let empty = !occ;

    // 1. Pawns
    let pawns = board.piece_bb(us, Piece::Pawn);
    match us {
        Color::White => {
            if !tactical_only {
                let single = (pawns << 8) & empty;
                let quiet_pushes = single & !Bitboard::RANK_8;
                for to in quiet_pushes {
                    let from = Square::new(to.raw() - 8);
                    list.push(Move::new(from, to, FLAG_QUIET));
                }
                let double = ((single & Bitboard::RANK_3) << 8) & empty;
                for to in double {
                    let from = Square::new(to.raw() - 16);
                    list.push(Move::new(from, to, FLAG_DOUBLE_PAWN));
                }
            }
            // Quiet promotions (always included in tactical search too so queen promos aren't missed)
            let promo_pushes = (pawns << 8) & empty & Bitboard::RANK_8;
            for to in promo_pushes {
                let from = Square::new(to.raw() - 8);
                if tactical_only {
                    list.push(Move::new(from, to, FLAG_PROMO_Q));
                } else {
                    push_promotions(&mut list, from, to, false);
                }
            }
            // Captures NW (+7) and NE (+9)
            let cap_nw = ((pawns & Bitboard::NOT_FILE_A) << 7) & enemy;
            for to in cap_nw {
                let from = Square::new(to.raw() - 7);
                if to.rank() == 7 {
                    push_promotions(&mut list, from, to, true);
                } else {
                    list.push(Move::new(from, to, FLAG_CAPTURE));
                }
            }
            let cap_ne = ((pawns & Bitboard::NOT_FILE_H) << 9) & enemy;
            for to in cap_ne {
                let from = Square::new(to.raw() - 9);
                if to.rank() == 7 {
                    push_promotions(&mut list, from, to, true);
                } else {
                    list.push(Move::new(from, to, FLAG_CAPTURE));
                }
            }
        }
        Color::Black => {
            if !tactical_only {
                let single = (pawns >> 8) & empty;
                let quiet_pushes = single & !Bitboard::RANK_1;
                for to in quiet_pushes {
                    let from = Square::new(to.raw() + 8);
                    list.push(Move::new(from, to, FLAG_QUIET));
                }
                let double = ((single & Bitboard::RANK_6) >> 8) & empty;
                for to in double {
                    let from = Square::new(to.raw() + 16);
                    list.push(Move::new(from, to, FLAG_DOUBLE_PAWN));
                }
            }
            let promo_pushes = (pawns >> 8) & empty & Bitboard::RANK_1;
            for to in promo_pushes {
                let from = Square::new(to.raw() + 8);
                if tactical_only {
                    list.push(Move::new(from, to, FLAG_PROMO_Q));
                } else {
                    push_promotions(&mut list, from, to, false);
                }
            }
            // Captures SW (-9) and SE (-7)
            let cap_sw = ((pawns & Bitboard::NOT_FILE_A) >> 9) & enemy;
            for to in cap_sw {
                let from = Square::new(to.raw() + 9);
                if to.rank() == 0 {
                    push_promotions(&mut list, from, to, true);
                } else {
                    list.push(Move::new(from, to, FLAG_CAPTURE));
                }
            }
            let cap_se = ((pawns & Bitboard::NOT_FILE_H) >> 7) & enemy;
            for to in cap_se {
                let from = Square::new(to.raw() + 7);
                if to.rank() == 0 {
                    push_promotions(&mut list, from, to, true);
                } else {
                    list.push(Move::new(from, to, FLAG_CAPTURE));
                }
            }
        }
    }

    // En passant captures
    if let Some(ep_sq) = board.ep_square() {
        // Squares from which our pawns attack ep_sq == squares attacked by an enemy pawn on ep_sq
        let attackers = pawn_attacks(them, ep_sq) & pawns;
        for from in attackers {
            list.push(Move::new(from, ep_sq, FLAG_EN_PASSANT));
        }
    }

    let target_mask = if tactical_only { enemy } else { !friendly };

    // 2. Knights
    for from in board.piece_bb(us, Piece::Knight) {
        let mut moves = knight_attacks(from) & target_mask;
        while let Some(to) = moves.pop_lsb() {
            let flag = if enemy.contains(to) {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 3. Bishops
    for from in board.piece_bb(us, Piece::Bishop) {
        let mut moves = bishop_attacks(from, occ) & target_mask;
        while let Some(to) = moves.pop_lsb() {
            let flag = if enemy.contains(to) {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 4. Rooks
    for from in board.piece_bb(us, Piece::Rook) {
        let mut moves = rook_attacks(from, occ) & target_mask;
        while let Some(to) = moves.pop_lsb() {
            let flag = if enemy.contains(to) {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 5. Queens
    for from in board.piece_bb(us, Piece::Queen) {
        let mut moves = queen_attacks(from, occ) & target_mask;
        while let Some(to) = moves.pop_lsb() {
            let flag = if enemy.contains(to) {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 6. King + Castling
    if let Some(king_sq) = board.king_square(us) {
        let mut moves = king_attacks(king_sq) & target_mask;
        while let Some(to) = moves.pop_lsb() {
            let flag = if enemy.contains(to) {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(king_sq, to, flag));
        }

        if !tactical_only {
            let rights = board.castle_rights();
            match us {
                Color::White => {
                    if rights.has(CastleRights::WK)
                        && !occ.contains(Square::F1)
                        && !occ.contains(Square::G1)
                        && !board.is_square_attacked(Square::E1, Color::Black)
                        && !board.is_square_attacked(Square::F1, Color::Black)
                        && !board.is_square_attacked(Square::G1, Color::Black)
                    {
                        list.push(Move::new(Square::E1, Square::G1, FLAG_KING_CASTLE));
                    }
                    if rights.has(CastleRights::WQ)
                        && !occ.contains(Square::D1)
                        && !occ.contains(Square::C1)
                        && !occ.contains(Square::B1)
                        && !board.is_square_attacked(Square::E1, Color::Black)
                        && !board.is_square_attacked(Square::D1, Color::Black)
                        && !board.is_square_attacked(Square::C1, Color::Black)
                    {
                        list.push(Move::new(Square::E1, Square::C1, FLAG_QUEEN_CASTLE));
                    }
                }
                Color::Black => {
                    if rights.has(CastleRights::BK)
                        && !occ.contains(Square::F8)
                        && !occ.contains(Square::G8)
                        && !board.is_square_attacked(Square::E8, Color::White)
                        && !board.is_square_attacked(Square::F8, Color::White)
                        && !board.is_square_attacked(Square::G8, Color::White)
                    {
                        list.push(Move::new(Square::E8, Square::G8, FLAG_KING_CASTLE));
                    }
                    if rights.has(CastleRights::BQ)
                        && !occ.contains(Square::D8)
                        && !occ.contains(Square::C8)
                        && !occ.contains(Square::B8)
                        && !board.is_square_attacked(Square::E8, Color::White)
                        && !board.is_square_attacked(Square::D8, Color::White)
                        && !board.is_square_attacked(Square::C8, Color::White)
                    {
                        list.push(Move::new(Square::E8, Square::C8, FLAG_QUEEN_CASTLE));
                    }
                }
            }
        }
    }

    list
}

/// Generate strictly legal moves for the side to move.
pub fn generate_legal(board: &Board) -> MoveList {
    let pseudo = generate_pseudo_legal(board, false);
    let mut legal = MoveList::new();
    let us = board.side_to_move();
    for &mv in pseudo.as_slice() {
        let next = board.make_move(mv);
        if !next.is_king_attacked(us) {
            legal.push(mv);
        }
    }
    legal
}

/// Generate strictly legal tactical moves (captures and queen promotions).
pub fn generate_legal_tactical(board: &Board) -> MoveList {
    let pseudo = generate_pseudo_legal(board, true);
    let mut legal = MoveList::new();
    let us = board.side_to_move();
    for &mv in pseudo.as_slice() {
        let next = board.make_move(mv);
        if !next.is_king_attacked(us) {
            legal.push(mv);
        }
    }
    legal
}

/// Recursive `perft` node counter for verifying move generation correctness and speed.
pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let pseudo = generate_pseudo_legal(board, false);
    let us = board.side_to_move();
    if depth == 1 {
        let mut count = 0u64;
        for &mv in pseudo.as_slice() {
            let next = board.make_move(mv);
            if !next.is_king_attacked(us) {
                count += 1;
            }
        }
        return count;
    }

    let mut nodes = 0u64;
    for &mv in pseudo.as_slice() {
        let next = board.make_move(mv);
        if !next.is_king_attacked(us) {
            nodes += perft(&next, depth - 1);
        }
    }
    nodes
}
