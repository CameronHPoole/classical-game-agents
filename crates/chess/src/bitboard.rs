//! 64-bit bitboard representation and compile-time precomputed attack tables.

use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl, Shr};

use crate::types::{Color, Square};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Bitboard(pub u64);

impl Bitboard {
    pub const EMPTY: Bitboard = Bitboard(0);
    pub const FILE_A: Bitboard = Bitboard(0x0101_0101_0101_0101);
    pub const FILE_B: Bitboard = Bitboard(0x0202_0202_0202_0202);
    pub const FILE_G: Bitboard = Bitboard(0x4040_4040_4040_4040);
    pub const FILE_H: Bitboard = Bitboard(0x8080_8080_8080_8080);

    pub const NOT_FILE_A: Bitboard = Bitboard(!Self::FILE_A.0);
    pub const NOT_FILE_H: Bitboard = Bitboard(!Self::FILE_H.0);
    pub const NOT_FILE_AB: Bitboard = Bitboard(!(Self::FILE_A.0 | Self::FILE_B.0));
    pub const NOT_FILE_GH: Bitboard = Bitboard(!(Self::FILE_G.0 | Self::FILE_H.0));

    pub const RANK_1: Bitboard = Bitboard(0x0000_0000_0000_00FF);
    pub const RANK_3: Bitboard = Bitboard(0x0000_0000_00FF_0000);
    pub const RANK_6: Bitboard = Bitboard(0x0000_FF00_0000_0000);
    pub const RANK_8: Bitboard = Bitboard(0xFF00_0000_0000_0000);

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    #[inline]
    pub const fn contains(self, sq: Square) -> bool {
        (self.0 & (1u64 << sq.raw())) != 0
    }

    #[inline]
    pub fn set(&mut self, sq: Square) {
        self.0 |= 1u64 << sq.raw();
    }

    #[inline]
    pub fn clear(&mut self, sq: Square) {
        self.0 &= !(1u64 << sq.raw());
    }

    #[inline]
    pub const fn lsb(self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            Some(Square::new(self.0.trailing_zeros() as u8))
        }
    }

    #[inline]
    pub const fn msb(self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            Some(Square::new(63 - self.0.leading_zeros() as u8))
        }
    }

    #[inline]
    pub fn pop_lsb(&mut self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            let idx = self.0.trailing_zeros() as u8;
            self.0 &= self.0 - 1;
            Some(Square::new(idx))
        }
    }
}

impl Iterator for Bitboard {
    type Item = Square;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.pop_lsb()
    }
}

macro_rules! impl_bitop {
    ($trait:ident, $fn:ident, $op:tt, $assign_trait:ident, $assign_fn:ident, $assign_op:tt) => {
        impl $trait for Bitboard {
            type Output = Bitboard;
            #[inline]
            fn $fn(self, rhs: Bitboard) -> Bitboard {
                Bitboard(self.0 $op rhs.0)
            }
        }
        impl $assign_trait for Bitboard {
            #[inline]
            fn $assign_fn(&mut self, rhs: Bitboard) {
                self.0 $assign_op rhs.0;
            }
        }
    };
}

impl_bitop!(BitOr, bitor, |, BitOrAssign, bitor_assign, |=);
impl_bitop!(BitAnd, bitand, &, BitAndAssign, bitand_assign, &=);
impl_bitop!(BitXor, bitxor, ^, BitXorAssign, bitxor_assign, ^=);

impl Not for Bitboard {
    type Output = Bitboard;
    #[inline]
    fn not(self) -> Bitboard {
        Bitboard(!self.0)
    }
}
impl Shl<u32> for Bitboard {
    type Output = Bitboard;
    #[inline]
    fn shl(self, rhs: u32) -> Bitboard {
        Bitboard(self.0 << rhs)
    }
}
impl Shr<u32> for Bitboard {
    type Output = Bitboard;
    #[inline]
    fn shr(self, rhs: u32) -> Bitboard {
        Bitboard(self.0 >> rhs)
    }
}

// --- Compile-time attack tables ---

const DIR_N: usize = 0;
const DIR_S: usize = 1;
const DIR_E: usize = 2;
const DIR_W: usize = 3;
const DIR_NE: usize = 4;
const DIR_NW: usize = 5;
const DIR_SE: usize = 6;
const DIR_SW: usize = 7;

const fn compute_knight_attacks() -> [Bitboard; 64] {
    let mut t = [Bitboard::EMPTY; 64];
    let (na, nh, nab, ngh) = (
        Bitboard::NOT_FILE_A.0,
        Bitboard::NOT_FILE_H.0,
        Bitboard::NOT_FILE_AB.0,
        Bitboard::NOT_FILE_GH.0,
    );
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        t[sq] = Bitboard(
            ((b << 17) & na)
                | ((b << 15) & nh)
                | ((b << 10) & nab)
                | ((b << 6) & ngh)
                | ((b >> 17) & nh)
                | ((b >> 15) & na)
                | ((b >> 10) & ngh)
                | ((b >> 6) & nab),
        );
        sq += 1;
    }
    t
}

const fn compute_king_attacks() -> [Bitboard; 64] {
    let mut t = [Bitboard::EMPTY; 64];
    let (na, nh) = (Bitboard::NOT_FILE_A.0, Bitboard::NOT_FILE_H.0);
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        t[sq] = Bitboard(
            (b << 8)
                | (b >> 8)
                | ((b << 1) & na)
                | ((b >> 1) & nh)
                | ((b << 9) & na)
                | ((b << 7) & nh)
                | ((b >> 7) & na)
                | ((b >> 9) & nh),
        );
        sq += 1;
    }
    t
}

const fn compute_pawn_attacks() -> [[Bitboard; 64]; 2] {
    let mut t = [[Bitboard::EMPTY; 64]; 2];
    let (na, nh) = (Bitboard::NOT_FILE_A.0, Bitboard::NOT_FILE_H.0);
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        t[0][sq] = Bitboard(((b << 7) & nh) | ((b << 9) & na));
        t[1][sq] = Bitboard(((b >> 9) & nh) | ((b >> 7) & na));
        sq += 1;
    }
    t
}

const fn compute_rays() -> [[Bitboard; 64]; 8] {
    let mut rays = [[Bitboard::EMPTY; 64]; 8];
    let deltas: [(i8, i8); 8] = [
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ];
    let mut dir = 0;
    while dir < 8 {
        let (df, dr) = deltas[dir];
        let mut sq = 0;
        while sq < 64 {
            let mut f = (sq & 7) as i8 + df;
            let mut r = (sq >> 3) as i8 + dr;
            let mut mask = 0u64;
            while f >= 0 && f < 8 && r >= 0 && r < 8 {
                mask |= 1u64 << ((r as usize) * 8 + (f as usize));
                f += df;
                r += dr;
            }
            rays[dir][sq] = Bitboard(mask);
            sq += 1;
        }
        dir += 1;
    }
    rays
}

static KNIGHT_ATTACKS: [Bitboard; 64] = compute_knight_attacks();
static KING_ATTACKS: [Bitboard; 64] = compute_king_attacks();
static PAWN_ATTACKS: [[Bitboard; 64]; 2] = compute_pawn_attacks();
static RAYS: [[Bitboard; 64]; 8] = compute_rays();

#[inline]
pub fn knight_attacks(sq: Square) -> Bitboard {
    KNIGHT_ATTACKS[sq.index()]
}

#[inline]
pub fn king_attacks(sq: Square) -> Bitboard {
    KING_ATTACKS[sq.index()]
}

#[inline]
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    PAWN_ATTACKS[color.index()][sq.index()]
}

#[inline]
fn pos_ray(dir: usize, sq: Square, occ: Bitboard) -> Bitboard {
    let ray = RAYS[dir][sq.index()];
    match (ray & occ).lsb() {
        Some(b) => ray ^ RAYS[dir][b.index()],
        None => ray,
    }
}

#[inline]
fn neg_ray(dir: usize, sq: Square, occ: Bitboard) -> Bitboard {
    let ray = RAYS[dir][sq.index()];
    match (ray & occ).msb() {
        Some(b) => ray ^ RAYS[dir][b.index()],
        None => ray,
    }
}

#[inline]
pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    pos_ray(DIR_N, sq, occ)
        | neg_ray(DIR_S, sq, occ)
        | pos_ray(DIR_E, sq, occ)
        | neg_ray(DIR_W, sq, occ)
}

#[inline]
pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    pos_ray(DIR_NE, sq, occ)
        | pos_ray(DIR_NW, sq, occ)
        | neg_ray(DIR_SE, sq, occ)
        | neg_ray(DIR_SW, sq, occ)
}

#[inline]
pub fn queen_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attack_tables_and_blockers() {
        assert_eq!(knight_attacks(Square::A1).count(), 2);
        let d4 = Square::from_algebraic("d4").unwrap();
        assert_eq!(knight_attacks(d4).count(), 8);

        let mut occ = Bitboard::EMPTY;
        occ.set(Square::from_algebraic("d6").unwrap());
        occ.set(Square::from_algebraic("b4").unwrap());
        let rook = rook_attacks(d4, occ);
        assert!(rook.contains(Square::from_algebraic("d6").unwrap()));
        assert!(!rook.contains(Square::from_algebraic("d7").unwrap()));
        assert!(rook.contains(Square::from_algebraic("b4").unwrap()));
        assert!(!rook.contains(Square::from_algebraic("a4").unwrap()));

        let mut b_occ = Bitboard::EMPTY;
        b_occ.set(Square::from_algebraic("f6").unwrap());
        let bishop = bishop_attacks(d4, b_occ);
        assert!(bishop.contains(Square::from_algebraic("f6").unwrap()));
        assert!(!bishop.contains(Square::from_algebraic("g7").unwrap()));
    }
}
