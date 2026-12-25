//! Bitboard-backed chess position with Zobrist hashing, FEN I/O, and draw rules.

use std::fmt;

use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks, Bitboard,
};
use crate::movegen::{
    generate_legal, Move, FLAG_DOUBLE_PAWN, FLAG_EN_PASSANT, FLAG_KING_CASTLE, FLAG_QUEEN_CASTLE,
};
use crate::types::{CastleRights, Color, Piece, Square};

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// --- Deterministic compile-time Zobrist keys (SplitMix64 PRNG) ---

struct ZobristKeys {
    piece: [[[u64; 64]; 6]; 2],
    side: u64,
    castle: [u64; 16],
    ep_file: [u64; 8],
}

const fn splitmix64(mut x: u64) -> (u64, u64) {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x, z ^ (z >> 31))
}

const fn init_zobrist() -> ZobristKeys {
    let mut state = 0xC0FF_EE42_CAFE_BABEu64;
    let mut piece = [[[0u64; 64]; 6]; 2];
    let mut c = 0;
    while c < 2 {
        let mut p = 0;
        while p < 6 {
            let mut sq = 0;
            while sq < 64 {
                let (ns, val) = splitmix64(state);
                state = ns;
                piece[c][p][sq] = val;
                sq += 1;
            }
            p += 1;
        }
        c += 1;
    }
    let (ns, side) = splitmix64(state);
    state = ns;

    let mut castle = [0u64; 16];
    let mut i = 0;
    while i < 16 {
        let (ns, val) = splitmix64(state);
        state = ns;
        castle[i] = val;
        i += 1;
    }

    let mut ep_file = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        let (ns, val) = splitmix64(state);
        state = ns;
        ep_file[f] = val;
        f += 1;
    }

    ZobristKeys {
        piece,
        side,
        castle,
        ep_file,
    }
}

static ZOBRIST: ZobristKeys = init_zobrist();

const fn init_castle_mask() -> [u8; 64] {
    let mut m = [0b1111u8; 64];
    m[Square::A1.index()] &= !CastleRights::WQ;
    m[Square::E1.index()] &= !(CastleRights::WK | CastleRights::WQ);
    m[Square::H1.index()] &= !CastleRights::WK;
    m[Square::A8.index()] &= !CastleRights::BQ;
    m[Square::E8.index()] &= !(CastleRights::BK | CastleRights::BQ);
    m[Square::H8.index()] &= !CastleRights::BK;
    m
}

static CASTLE_MASK: [u8; 64] = init_castle_mask();

/// Complete chess board state (Copy-friendly for fast copy-make during search).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Board {
    pieces: [[Bitboard; 6]; 2],
    occ: [Bitboard; 2],
    mailbox: [Option<(Color, Piece)>; 64],
    side: Color,
    castle_rights: CastleRights,
    ep_square: Option<Square>,
    halfmove_clock: u16,
    fullmove_number: u16,
    hash: u64,
}

impl Default for Board {
    fn default() -> Self {
        Self::startpos()
    }
}

impl Board {
    pub fn empty() -> Board {
        Board {
            pieces: [[Bitboard::EMPTY; 6]; 2],
            occ: [Bitboard::EMPTY; 2],
            mailbox: [None; 64],
            side: Color::White,
            castle_rights: CastleRights::NONE,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            hash: ZOBRIST.castle[0],
        }
    }

    pub fn startpos() -> Board {
        Board::from_fen(STARTPOS_FEN).expect("STARTPOS_FEN is valid")
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("FEN has fewer than 4 fields: '{fen}'"));
        }

        let mut board = Board::empty();
        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("FEN board must have 8 ranks, got {}", ranks.len()));
        }

        for (rank_idx, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - rank_idx as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(digit) = ch.to_digit(10) {
                    file += digit as u8;
                } else if let Some((color, piece)) = Piece::from_fen_char(ch) {
                    if file >= 8 {
                        return Err(format!("FEN rank '{rank_str}' overflows 8 files"));
                    }
                    let sq = Square::from_coords(file, rank);
                    board.put_piece(color, piece, sq);
                    file += 1;
                } else {
                    return Err(format!("invalid FEN piece char '{ch}'"));
                }
            }
            if file != 8 {
                return Err(format!(
                    "FEN rank '{rank_str}' has {file} files, expected 8"
                ));
            }
        }

        board.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("invalid FEN side '{other}'")),
        };

        board.castle_rights = CastleRights::from_fen(parts[2])?;

        board.ep_square = if parts[3] == "-" {
            None
        } else {
            Some(
                Square::from_algebraic(parts[3])
                    .ok_or_else(|| format!("invalid FEN en-passant square '{}'", parts[3]))?,
            )
        };

        board.halfmove_clock = if parts.len() > 4 {
            parts[4]
                .parse::<u16>()
                .map_err(|_| format!("invalid halfmove clock '{}'", parts[4]))?
        } else {
            0
        };

        board.fullmove_number = if parts.len() > 5 {
            parts[5]
                .parse::<u16>()
                .map_err(|_| format!("invalid fullmove number '{}'", parts[5]))?
        } else {
            1
        };

        board.hash = board.compute_hash();
        Ok(board)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(64);
        for rank in (0..8u8).rev() {
            let mut empty_run = 0u8;
            for file in 0..8u8 {
                let sq = Square::from_coords(file, rank);
                if let Some((color, piece)) = self.mailbox[sq.index()] {
                    if empty_run > 0 {
                        s.push((b'0' + empty_run) as char);
                        empty_run = 0;
                    }
                    s.push(piece.to_fen_char(color));
                } else {
                    empty_run += 1;
                }
            }
            if empty_run > 0 {
                s.push((b'0' + empty_run) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }

        let side_ch = match self.side {
            Color::White => 'w',
            Color::Black => 'b',
        };
        let ep = match self.ep_square {
            Some(sq) => sq.to_algebraic(),
            None => "-".to_string(),
        };
        format!(
            "{s} {side_ch} {} {ep} {} {}",
            self.castle_rights.to_fen_string(),
            self.halfmove_clock,
            self.fullmove_number
        )
    }

    #[inline]
    pub fn piece_bb(&self, color: Color, piece: Piece) -> Bitboard {
        self.pieces[color.index()][piece.index()]
    }

    #[inline]
    pub fn occupancy(&self, color: Color) -> Bitboard {
        self.occ[color.index()]
    }

    #[inline]
    pub fn all_occupancy(&self) -> Bitboard {
        self.occ[0] | self.occ[1]
    }

    #[inline]
    pub fn piece_on(&self, sq: Square) -> Option<(Color, Piece)> {
        self.mailbox[sq.index()]
    }

    #[inline]
    pub fn king_square(&self, color: Color) -> Option<Square> {
        self.pieces[color.index()][Piece::King.index()].lsb()
    }

    #[inline]
    pub fn side_to_move(&self) -> Color {
        self.side
    }

    #[inline]
    pub fn castle_rights(&self) -> CastleRights {
        self.castle_rights
    }

    #[inline]
    pub fn ep_square(&self) -> Option<Square> {
        self.ep_square
    }

    #[inline]
    pub fn halfmove_clock(&self) -> u16 {
        self.halfmove_clock
    }

    #[inline]
    pub fn fullmove_number(&self) -> u16 {
        self.fullmove_number
    }

    #[inline]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn put_piece(&mut self, color: Color, piece: Piece, sq: Square) {
        self.pieces[color.index()][piece.index()].set(sq);
        self.occ[color.index()].set(sq);
        self.mailbox[sq.index()] = Some((color, piece));
        self.hash ^= ZOBRIST.piece[color.index()][piece.index()][sq.index()];
    }

    #[inline]
    fn remove_piece(&mut self, color: Color, piece: Piece, sq: Square) {
        self.pieces[color.index()][piece.index()].clear(sq);
        self.occ[color.index()].clear(sq);
        self.mailbox[sq.index()] = None;
        self.hash ^= ZOBRIST.piece[color.index()][piece.index()][sq.index()];
    }

    /// Recompute the full Zobrist hash from scratch (used after FEN load & in tests).
    pub fn compute_hash(&self) -> u64 {
        let mut h = 0u64;
        for c in Color::ALL {
            for p in Piece::ALL {
                for sq in self.pieces[c.index()][p.index()] {
                    h ^= ZOBRIST.piece[c.index()][p.index()][sq.index()];
                }
            }
        }
        if self.side == Color::Black {
            h ^= ZOBRIST.side;
        }
        h ^= ZOBRIST.castle[self.castle_rights.index()];
        if let Some(ep) = self.ep_square {
            h ^= ZOBRIST.ep_file[ep.file() as usize];
        }
        h
    }

    /// Returns true if `sq` is attacked by any piece of `by_color`.
    #[inline]
    pub fn is_square_attacked(&self, sq: Square, by_color: Color) -> bool {
        let c = by_color.index();
        // Pawn attacks: look from target `sq` as if it were the opposite color's pawn
        if !(pawn_attacks(by_color.flip(), sq) & self.pieces[c][Piece::Pawn.index()]).is_empty() {
            return true;
        }
        if !(knight_attacks(sq) & self.pieces[c][Piece::Knight.index()]).is_empty() {
            return true;
        }
        if !(king_attacks(sq) & self.pieces[c][Piece::King.index()]).is_empty() {
            return true;
        }
        let occ = self.all_occupancy();
        let diag = self.pieces[c][Piece::Bishop.index()] | self.pieces[c][Piece::Queen.index()];
        if !(bishop_attacks(sq, occ) & diag).is_empty() {
            return true;
        }
        let ortho = self.pieces[c][Piece::Rook.index()] | self.pieces[c][Piece::Queen.index()];
        !(rook_attacks(sq, occ) & ortho).is_empty()
    }

    #[inline]
    pub fn is_king_attacked(&self, color: Color) -> bool {
        match self.king_square(color) {
            Some(ksq) => self.is_square_attacked(ksq, color.flip()),
            None => true,
        }
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.is_king_attacked(self.side)
    }

    /// Apply a move (copy-make) and return the resulting position.
    pub fn make_move(&self, mv: Move) -> Board {
        let mut next = *self;
        let us = self.side;
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();

        // Clear old ep hash
        if let Some(ep) = next.ep_square.take() {
            next.hash ^= ZOBRIST.ep_file[ep.file() as usize];
        }

        let (_, moving_piece) =
            next.mailbox[from.index()].expect("make_move called with no piece on from-square");

        // Remove captured piece
        let is_capture = mv.is_capture();
        if flags == FLAG_EN_PASSANT {
            let cap_sq = match us {
                Color::White => Square::new(to.raw() - 8),
                Color::Black => Square::new(to.raw() + 8),
            };
            next.remove_piece(them, Piece::Pawn, cap_sq);
        } else if is_capture {
            if let Some((cap_color, cap_piece)) = next.mailbox[to.index()] {
                debug_assert_eq!(cap_color, them);
                next.remove_piece(cap_color, cap_piece, to);
            }
        }

        // Move our piece (handling promotion)
        next.remove_piece(us, moving_piece, from);
        let placed_piece = mv.promotion_piece().unwrap_or(moving_piece);
        next.put_piece(us, placed_piece, to);

        // Handle rook movement during castling
        if flags == FLAG_KING_CASTLE {
            match us {
                Color::White => {
                    next.remove_piece(Color::White, Piece::Rook, Square::H1);
                    next.put_piece(Color::White, Piece::Rook, Square::F1);
                }
                Color::Black => {
                    next.remove_piece(Color::Black, Piece::Rook, Square::H8);
                    next.put_piece(Color::Black, Piece::Rook, Square::F8);
                }
            }
        } else if flags == FLAG_QUEEN_CASTLE {
            match us {
                Color::White => {
                    next.remove_piece(Color::White, Piece::Rook, Square::A1);
                    next.put_piece(Color::White, Piece::Rook, Square::D1);
                }
                Color::Black => {
                    next.remove_piece(Color::Black, Piece::Rook, Square::A8);
                    next.put_piece(Color::Black, Piece::Rook, Square::D8);
                }
            }
        } else if flags == FLAG_DOUBLE_PAWN {
            let ep = match us {
                Color::White => Square::new(from.raw() + 8),
                Color::Black => Square::new(from.raw() - 8),
            };
            next.ep_square = Some(ep);
            next.hash ^= ZOBRIST.ep_file[ep.file() as usize];
        }

        // Update castling rights
        let old_rights = next.castle_rights;
        let new_rights = old_rights.mask(CASTLE_MASK[from.index()] & CASTLE_MASK[to.index()]);
        if new_rights != old_rights {
            next.hash ^= ZOBRIST.castle[old_rights.index()];
            next.hash ^= ZOBRIST.castle[new_rights.index()];
            next.castle_rights = new_rights;
        }

        // Clocks
        if moving_piece == Piece::Pawn || is_capture {
            next.halfmove_clock = 0;
        } else {
            next.halfmove_clock += 1;
        }
        if us == Color::Black {
            next.fullmove_number += 1;
        }

        // Flip side to move
        next.side = them;
        next.hash ^= ZOBRIST.side;

        next
    }

    /// Parse a UCI move string (e.g. `e2e4`, `e7e8q`) against the current legal moves.
    pub fn parse_uci_move(&self, uci: &str) -> Result<Move, String> {
        let uci = uci.trim();
        let legal = generate_legal(self);
        for &mv in legal.as_slice() {
            if mv.to_uci() == uci {
                return Ok(mv);
            }
        }
        Err(format!(
            "illegal or unrecognized UCI move '{uci}' in position {}",
            self.to_fen()
        ))
    }

    /// Returns true for standard FIDE insufficient mating material (K vs K, K+N vs K, K+B vs K,
    /// K+B vs K+B on same-colored squares).
    pub fn is_insufficient_material(&self) -> bool {
        // Any pawn, rook, or queen can deliver mate
        for c in Color::ALL {
            if !self.piece_bb(c, Piece::Pawn).is_empty()
                || !self.piece_bb(c, Piece::Rook).is_empty()
                || !self.piece_bb(c, Piece::Queen).is_empty()
            {
                return false;
            }
        }

        let w_knights = self.piece_bb(Color::White, Piece::Knight).count();
        let b_knights = self.piece_bb(Color::Black, Piece::Knight).count();
        let w_bishops = self.piece_bb(Color::White, Piece::Bishop);
        let b_bishops = self.piece_bb(Color::Black, Piece::Bishop);
        let total_minors = w_knights + b_knights + w_bishops.count() + b_bishops.count();

        if total_minors <= 1 {
            return true;
        }

        // K+B vs K+B with bishops on same square color
        if total_minors == 2 && w_bishops.count() == 1 && b_bishops.count() == 1 {
            let wb = w_bishops.lsb().unwrap();
            let bb = b_bishops.lsb().unwrap();
            let w_color = (wb.file() + wb.rank()) & 1;
            let b_color = (bb.file() + bb.rank()) & 1;
            return w_color == b_color;
        }

        false
    }

    /// Pretty-print ASCII board diagram.
    pub fn to_ascii(&self) -> String {
        let mut out = String::new();
        for rank in (0..8u8).rev() {
            out.push_str(&format!("{} | ", rank + 1));
            for file in 0..8u8 {
                let sq = Square::from_coords(file, rank);
                let ch = match self.mailbox[sq.index()] {
                    Some((c, p)) => p.to_fen_char(c),
                    None => '.',
                };
                out.push(ch);
                out.push(' ');
            }
            out.push('\n');
        }
        out.push_str("  +-----------------\n    a b c d e f g h\n");
        out
    }
}

impl fmt::Debug for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Board({})", self.to_fen())
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_ascii())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fen_roundtrip() {
        let fens = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            assert_eq!(b.to_fen(), fen);
        }
    }

    #[test]
    fn incremental_zobrist_matches_full_hash() {
        let mut b = Board::startpos();
        let line = [
            "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1",
        ];
        for uci in line {
            let mv = b.parse_uci_move(uci).unwrap();
            b = b.make_move(mv);
            assert_eq!(b.hash(), b.compute_hash(), "hash mismatch after {uci}");
        }
    }
}
