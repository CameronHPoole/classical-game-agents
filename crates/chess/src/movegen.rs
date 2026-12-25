//! Compact 16-bit move encoding, stack-allocated move list, and move generation.

use std::fmt;

use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks,
    Bitboard,
};
use crate::board::Board;
use crate::types::{CastleRights, Color, Piece, Square};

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

/// Compact 16-bit move: bits 0..6 `from`, 6..12 `to`, 12..16 `flags`.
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

    pub fn to_uci(self) -> String {
        if self.is_null() {
            return "0000".to_string();
        }
        let mut s = String::with_capacity(5);
        s.push((b'a' + self.from().file()) as char);
        s.push((b'1' + self.from().rank()) as char);
        s.push((b'a' + self.to().file()) as char);
        s.push((b'1' + self.to().rank()) as char);
        if let Some(promo) = self.promotion_piece() {
            s.push(promo.to_uci_promo_char());
        }
        s
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_uci())
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_uci())
    }
}

/// Stack-allocated move list (zero heap allocations during search/perft).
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
}

#[inline]
fn push_promos(list: &mut MoveList, from: Square, to: Square, capture: bool) {
    let base = if capture {
        FLAG_PROMO_CAP_N
    } else {
        FLAG_PROMO_N
    };
    list.push(Move::new(from, to, base + 3)); // Q
    list.push(Move::new(from, to, base + 2)); // R
    list.push(Move::new(from, to, base + 1)); // B
    list.push(Move::new(from, to, base)); // N
}

#[inline]
fn push_targets(list: &mut MoveList, from: Square, mut targets: Bitboard, enemy: Bitboard) {
    while let Some(to) = targets.pop_lsb() {
        let flag = if enemy.contains(to) {
            FLAG_CAPTURE
        } else {
            FLAG_QUIET
        };
        list.push(Move::new(from, to, flag));
    }
}

/// Generate pseudo-legal moves (or captures + queen promotions when `tactical_only`).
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
    if us == Color::White {
        let single = (pawns << 8) & empty;
        if !tactical_only {
            for to in single & !Bitboard::RANK_8 {
                list.push(Move::new(Square::new(to.raw() - 8), to, FLAG_QUIET));
            }
            for to in ((single & Bitboard::RANK_3) << 8) & empty {
                list.push(Move::new(Square::new(to.raw() - 16), to, FLAG_DOUBLE_PAWN));
            }
        }
        for to in single & Bitboard::RANK_8 {
            let from = Square::new(to.raw() - 8);
            if tactical_only {
                list.push(Move::new(from, to, FLAG_PROMO_Q));
            } else {
                push_promos(&mut list, from, to, false);
            }
        }
        for (caps, delta) in [
            (((pawns & Bitboard::NOT_FILE_A) << 7) & enemy, 7u8),
            (((pawns & Bitboard::NOT_FILE_H) << 9) & enemy, 9u8),
        ] {
            for to in caps {
                let from = Square::new(to.raw() - delta);
                if to.rank() == 7 {
                    push_promos(&mut list, from, to, true);
                } else {
                    list.push(Move::new(from, to, FLAG_CAPTURE));
                }
            }
        }
    } else {
        let single = (pawns >> 8) & empty;
        if !tactical_only {
            for to in single & !Bitboard::RANK_1 {
                list.push(Move::new(Square::new(to.raw() + 8), to, FLAG_QUIET));
            }
            for to in ((single & Bitboard::RANK_6) >> 8) & empty {
                list.push(Move::new(Square::new(to.raw() + 16), to, FLAG_DOUBLE_PAWN));
            }
        }
        for to in single & Bitboard::RANK_1 {
            let from = Square::new(to.raw() + 8);
            if tactical_only {
                list.push(Move::new(from, to, FLAG_PROMO_Q));
            } else {
                push_promos(&mut list, from, to, false);
            }
        }
        for (caps, delta) in [
            (((pawns & Bitboard::NOT_FILE_A) >> 9) & enemy, 9u8),
            (((pawns & Bitboard::NOT_FILE_H) >> 7) & enemy, 7u8),
        ] {
            for to in caps {
                let from = Square::new(to.raw() + delta);
                if to.rank() == 0 {
                    push_promos(&mut list, from, to, true);
                } else {
                    list.push(Move::new(from, to, FLAG_CAPTURE));
                }
            }
        }
    }

    if let Some(ep_sq) = board.ep_square() {
        for from in pawn_attacks(them, ep_sq) & pawns {
            list.push(Move::new(from, ep_sq, FLAG_EN_PASSANT));
        }
    }

    let mask = if tactical_only { enemy } else { !friendly };

    // 2. Knights, Bishops, Rooks, Queens
    for from in board.piece_bb(us, Piece::Knight) {
        push_targets(&mut list, from, knight_attacks(from) & mask, enemy);
    }
    for from in board.piece_bb(us, Piece::Bishop) {
        push_targets(&mut list, from, bishop_attacks(from, occ) & mask, enemy);
    }
    for from in board.piece_bb(us, Piece::Rook) {
        push_targets(&mut list, from, rook_attacks(from, occ) & mask, enemy);
    }
    for from in board.piece_bb(us, Piece::Queen) {
        push_targets(&mut list, from, queen_attacks(from, occ) & mask, enemy);
    }

    // 3. King + Castling
    if let Some(ksq) = board.king_square(us) {
        push_targets(&mut list, ksq, king_attacks(ksq) & mask, enemy);
        if !tactical_only {
            let r = board.castle_rights();
            let (wk, wq, e, f, g, d, c, b) = if us == Color::White {
                (
                    CastleRights::WK,
                    CastleRights::WQ,
                    Square::E1,
                    Square::F1,
                    Square::G1,
                    Square::D1,
                    Square::C1,
                    Square::B1,
                )
            } else {
                (
                    CastleRights::BK,
                    CastleRights::BQ,
                    Square::E8,
                    Square::F8,
                    Square::G8,
                    Square::D8,
                    Square::C8,
                    Square::B8,
                )
            };
            if r.has(wk)
                && !occ.contains(f)
                && !occ.contains(g)
                && !board.is_square_attacked(e, them)
                && !board.is_square_attacked(f, them)
                && !board.is_square_attacked(g, them)
            {
                list.push(Move::new(e, g, FLAG_KING_CASTLE));
            }
            if r.has(wq)
                && !occ.contains(d)
                && !occ.contains(c)
                && !occ.contains(b)
                && !board.is_square_attacked(e, them)
                && !board.is_square_attacked(d, them)
                && !board.is_square_attacked(c, them)
            {
                list.push(Move::new(e, c, FLAG_QUEEN_CASTLE));
            }
        }
    }

    list
}

/// Generate strictly legal moves for the side to move.
pub fn generate_legal(board: &Board) -> MoveList {
    let mut legal = MoveList::new();
    let us = board.side_to_move();
    for &mv in generate_pseudo_legal(board, false).as_slice() {
        if !board.make_move(mv).is_king_attacked(us) {
            legal.push(mv);
        }
    }
    legal
}

/// Recursive `perft` node counter verifying move generation accuracy and throughput.
pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let pseudo = generate_pseudo_legal(board, false);
    let us = board.side_to_move();
    let mut nodes = 0u64;
    if depth == 1 {
        for &mv in pseudo.as_slice() {
            if !board.make_move(mv).is_king_attacked(us) {
                nodes += 1;
            }
        }
    } else {
        for &mv in pseudo.as_slice() {
            let next = board.make_move(mv);
            if !next.is_king_attacked(us) {
                nodes += perft(&next, depth - 1);
            }
        }
    }
    nodes
}
