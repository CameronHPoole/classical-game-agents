//! Compact bitboard-backed chess position with incremental Zobrist hashing,
//! incremental PeSTO evaluation, FEN I/O, null-move support, and draw rules.

use std::fmt;

use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks, Bitboard,
};
use crate::eval::piece_eval_delta;
use crate::movegen::{
    generate_legal, Move, FLAG_DOUBLE_PAWN, FLAG_EN_PASSANT, FLAG_KING_CASTLE, FLAG_QUEEN_CASTLE,
};
use crate::types::{CastleRights, Color, Piece, Square};

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const EMPTY_SQ: u8 = 0xFF;
const NO_EP: u8 = 64;

/// Fast deterministic SplitMix64 step (shared by Zobrist init and RandomAgent).
#[inline]
pub const fn splitmix64(mut x: u64) -> (u64, u64) {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x, z ^ (z >> 31))
}

struct ZobristKeys {
    piece: [[[u64; 64]; 6]; 2],
    side: u64,
    castle: [u64; 16],
    ep_file: [u64; 8],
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
                let (ns, v) = splitmix64(state);
                state = ns;
                piece[c][p][sq] = v;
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
        let (ns, v) = splitmix64(state);
        state = ns;
        castle[i] = v;
        i += 1;
    }
    let mut ep_file = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        let (ns, v) = splitmix64(state);
        state = ns;
        ep_file[f] = v;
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

/// Compact chess board state with 1-byte mailbox and incremental PeSTO scores.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Board {
    pieces: [[Bitboard; 6]; 2],
    occ: [Bitboard; 2],
    mailbox: [u8; 64],
    hash: u64,
    mg: [i16; 2],
    eg: [i16; 2],
    phase: i8,
    side: Color,
    castle_rights: CastleRights,
    ep_square: u8,
    halfmove_clock: u8,
    fullmove_number: u16,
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
            mailbox: [EMPTY_SQ; 64],
            hash: ZOBRIST.castle[0],
            mg: [0; 2],
            eg: [0; 2],
            phase: 0,
            side: Color::White,
            castle_rights: CastleRights::NONE,
            ep_square: NO_EP,
            halfmove_clock: 0,
            fullmove_number: 1,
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
        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("FEN board must have 8 ranks, got {}", ranks.len()));
        }

        let mut board = Board::empty();
        for (rank_idx, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - rank_idx as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(d) = ch.to_digit(10) {
                    file += d as u8;
                } else if let Some((color, piece)) = Piece::from_fen_char(ch) {
                    if file >= 8 {
                        return Err(format!("FEN rank '{rank_str}' overflows 8 files"));
                    }
                    board.put_piece(color, piece, Square::from_coords(file, rank));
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
            NO_EP
        } else {
            Square::from_algebraic(parts[3])
                .ok_or_else(|| format!("invalid FEN en-passant square '{}'", parts[3]))?
                .raw()
        };
        board.halfmove_clock = if parts.len() > 4 {
            parts[4]
                .parse::<u16>()
                .map_err(|_| format!("invalid halfmove clock '{}'", parts[4]))?
                .min(255) as u8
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
                if let Some((color, piece)) = self.piece_on(Square::from_coords(file, rank)) {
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
        let side_ch = if self.side == Color::White { 'w' } else { 'b' };
        let ep = self
            .ep_square()
            .map_or_else(|| "-".to_string(), Square::to_algebraic);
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
        let v = self.mailbox[sq.index()];
        if v == EMPTY_SQ {
            None
        } else if v < 6 {
            Some((Color::White, Piece::from_u8(v)))
        } else {
            Some((Color::Black, Piece::from_u8(v - 6)))
        }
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
        (self.ep_square < 64).then(|| Square::new(self.ep_square))
    }

    #[inline]
    pub fn halfmove_clock(&self) -> u16 {
        u16::from(self.halfmove_clock)
    }

    #[inline]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    pub fn mg_score(&self, color: Color) -> i16 {
        self.mg[color.index()]
    }

    #[inline]
    pub fn eg_score(&self, color: Color) -> i16 {
        self.eg[color.index()]
    }

    #[inline]
    pub fn game_phase(&self) -> i8 {
        self.phase
    }

    #[inline]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let c = color.index();
        let pawns_and_king =
            self.pieces[c][Piece::Pawn.index()] | self.pieces[c][Piece::King.index()];
        !(self.occ[c] & !pawns_and_king).is_empty()
    }

    #[inline]
    fn put_piece(&mut self, color: Color, piece: Piece, sq: Square) {
        let (c, p, s) = (color.index(), piece.index(), sq.index());
        self.pieces[c][p].set(sq);
        self.occ[c].set(sq);
        self.mailbox[s] = (c * 6 + p) as u8;
        self.hash ^= ZOBRIST.piece[c][p][s];
        let (mg, eg, ph) = piece_eval_delta(color, piece, sq);
        self.mg[c] += mg;
        self.eg[c] += eg;
        self.phase += ph;
    }

    #[inline]
    fn remove_piece(&mut self, color: Color, piece: Piece, sq: Square) {
        let (c, p, s) = (color.index(), piece.index(), sq.index());
        self.pieces[c][p].clear(sq);
        self.occ[c].clear(sq);
        self.mailbox[s] = EMPTY_SQ;
        self.hash ^= ZOBRIST.piece[c][p][s];
        let (mg, eg, ph) = piece_eval_delta(color, piece, sq);
        self.mg[c] -= mg;
        self.eg[c] -= eg;
        self.phase -= ph;
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = ZOBRIST.castle[self.castle_rights.index()];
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
        if let Some(ep) = self.ep_square() {
            h ^= ZOBRIST.ep_file[ep.file() as usize];
        }
        h
    }

    #[inline]
    pub fn is_square_attacked(&self, sq: Square, by_color: Color) -> bool {
        let c = by_color.index();
        if !(pawn_attacks(by_color.flip(), sq) & self.pieces[c][Piece::Pawn.index()]).is_empty()
            || !(knight_attacks(sq) & self.pieces[c][Piece::Knight.index()]).is_empty()
            || !(king_attacks(sq) & self.pieces[c][Piece::King.index()]).is_empty()
        {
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
        self.king_square(color)
            .is_none_or(|ksq| self.is_square_attacked(ksq, color.flip()))
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.is_king_attacked(self.side)
    }

    /// Pass the turn (used for Null-Move Pruning).
    #[inline]
    pub fn make_null_move(&self) -> Board {
        let mut next = *self;
        if let Some(ep) = next.ep_square() {
            next.hash ^= ZOBRIST.ep_file[ep.file() as usize];
            next.ep_square = NO_EP;
        }
        next.side = self.side.flip();
        next.hash ^= ZOBRIST.side;
        next.halfmove_clock = next.halfmove_clock.saturating_add(1);
        next
    }

    #[inline]
    pub fn make_move(&self, mv: Move) -> Board {
        let mut next = *self;
        let us = self.side;
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();

        if let Some(ep) = next.ep_square() {
            next.hash ^= ZOBRIST.ep_file[ep.file() as usize];
            next.ep_square = NO_EP;
        }

        let (_, moving_piece) = next
            .piece_on(from)
            .expect("make_move called with empty from-square");

        let is_capture = mv.is_capture();
        if flags == FLAG_EN_PASSANT {
            let cap_sq = if us == Color::White {
                Square::new(to.raw() - 8)
            } else {
                Square::new(to.raw() + 8)
            };
            next.remove_piece(them, Piece::Pawn, cap_sq);
        } else if is_capture {
            if let Some((cap_color, cap_piece)) = next.piece_on(to) {
                next.remove_piece(cap_color, cap_piece, to);
            }
        }

        next.remove_piece(us, moving_piece, from);
        next.put_piece(us, mv.promotion_piece().unwrap_or(moving_piece), to);

        if flags == FLAG_KING_CASTLE {
            let (r_from, r_to) = if us == Color::White {
                (Square::H1, Square::F1)
            } else {
                (Square::H8, Square::F8)
            };
            next.remove_piece(us, Piece::Rook, r_from);
            next.put_piece(us, Piece::Rook, r_to);
        } else if flags == FLAG_QUEEN_CASTLE {
            let (r_from, r_to) = if us == Color::White {
                (Square::A1, Square::D1)
            } else {
                (Square::A8, Square::D8)
            };
            next.remove_piece(us, Piece::Rook, r_from);
            next.put_piece(us, Piece::Rook, r_to);
        } else if flags == FLAG_DOUBLE_PAWN {
            let ep = if us == Color::White {
                Square::new(from.raw() + 8)
            } else {
                Square::new(from.raw() - 8)
            };
            next.ep_square = ep.raw();
            next.hash ^= ZOBRIST.ep_file[ep.file() as usize];
        }

        let old_rights = next.castle_rights;
        let new_rights = old_rights.mask(CASTLE_MASK[from.index()] & CASTLE_MASK[to.index()]);
        if new_rights != old_rights {
            next.hash ^= ZOBRIST.castle[old_rights.index()] ^ ZOBRIST.castle[new_rights.index()];
            next.castle_rights = new_rights;
        }

        next.halfmove_clock = if moving_piece == Piece::Pawn || is_capture {
            0
        } else {
            next.halfmove_clock.saturating_add(1)
        };
        if us == Color::Black {
            next.fullmove_number += 1;
        }
        next.side = them;
        next.hash ^= ZOBRIST.side;
        next
    }

    pub fn parse_uci_move(&self, uci: &str) -> Result<Move, String> {
        let uci = uci.trim();
        for &mv in generate_legal(self).as_slice() {
            if mv.to_uci() == uci {
                return Ok(mv);
            }
        }
        Err(format!("illegal UCI move '{uci}' in {}", self.to_fen()))
    }

    pub fn is_insufficient_material(&self) -> bool {
        for c in Color::ALL {
            if !(self.piece_bb(c, Piece::Pawn)
                | self.piece_bb(c, Piece::Rook)
                | self.piece_bb(c, Piece::Queen))
            .is_empty()
            {
                return false;
            }
        }
        let wb = self.piece_bb(Color::White, Piece::Bishop);
        let bb = self.piece_bb(Color::Black, Piece::Bishop);
        let minors = self.piece_bb(Color::White, Piece::Knight).count()
            + self.piece_bb(Color::Black, Piece::Knight).count()
            + wb.count()
            + bb.count();
        if minors <= 1 {
            return true;
        }
        if minors == 2 && wb.count() == 1 && bb.count() == 1 {
            let (ws, bs) = (wb.lsb().unwrap(), bb.lsb().unwrap());
            return ((ws.file() + ws.rank()) & 1) == ((bs.file() + bs.rank()) & 1);
        }
        false
    }
}

impl fmt::Debug for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Board({})", self.to_fen())
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in (0..8u8).rev() {
            write!(f, "{} | ", rank + 1)?;
            for file in 0..8u8 {
                let ch = self
                    .piece_on(Square::from_coords(file, rank))
                    .map_or('.', |(c, p)| p.to_fen_char(c));
                write!(f, "{ch} ")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "  +-----------------\n    a b c d e f g h")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fen_roundtrip_and_incremental_zobrist_and_eval() {
        let fens = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            assert_eq!(Board::from_fen(fen).unwrap().to_fen(), fen);
        }

        let mut b = Board::startpos();
        for uci in [
            "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1",
        ] {
            b = b.make_move(b.parse_uci_move(uci).unwrap());
            assert_eq!(b.hash(), b.compute_hash());
            let reloaded = Board::from_fen(&b.to_fen()).unwrap();
            assert_eq!(b.mg_score(Color::White), reloaded.mg_score(Color::White));
            assert_eq!(b.eg_score(Color::Black), reloaded.eg_score(Color::Black));
            assert_eq!(b.game_phase(), reloaded.game_phase());
        }
    }
}
