//! 64-bit bitboard representation and precomputed attack tables.

use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl, Shr};

use crate::types::{Color, Square};

/// A 64-bit bitset representing a subset of chessboard squares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Bitboard(pub u64);

impl Bitboard {
    pub const EMPTY: Bitboard = Bitboard(0);
    pub const ALL: Bitboard = Bitboard(u64::MAX);

    pub const FILE_A: Bitboard = Bitboard(0x0101_0101_0101_0101);
    pub const FILE_B: Bitboard = Bitboard(0x0202_0202_0202_0202);
    pub const FILE_G: Bitboard = Bitboard(0x4040_4040_4040_4040);
    pub const FILE_H: Bitboard = Bitboard(0x8080_8080_8080_8080);

    pub const NOT_FILE_A: Bitboard = Bitboard(!Self::FILE_A.0);
    pub const NOT_FILE_H: Bitboard = Bitboard(!Self::FILE_H.0);
    pub const NOT_FILE_AB: Bitboard = Bitboard(!(Self::FILE_A.0 | Self::FILE_B.0));
    pub const NOT_FILE_GH: Bitboard = Bitboard(!(Self::FILE_G.0 | Self::FILE_H.0));

    pub const RANK_1: Bitboard = Bitboard(0x0000_0000_0000_00FF);
    pub const RANK_2: Bitboard = Bitboard(0x0000_0000_0000_FF00);
    pub const RANK_3: Bitboard = Bitboard(0x0000_0000_00FF_0000);
    pub const RANK_4: Bitboard = Bitboard(0x0000_0000_FF00_0000);
    pub const RANK_5: Bitboard = Bitboard(0x0000_00FF_0000_0000);
    pub const RANK_6: Bitboard = Bitboard(0x0000_FF00_0000_0000);
    pub const RANK_7: Bitboard = Bitboard(0x00FF_0000_0000_0000);
    pub const RANK_8: Bitboard = Bitboard(0xFF00_0000_0000_0000);

    #[inline]
    pub const fn from_square(sq: Square) -> Bitboard {
        Bitboard(1u64 << sq.raw())
    }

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

    /// Least significant set square.
    #[inline]
    pub const fn lsb(self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            Some(Square::new(self.0.trailing_zeros() as u8))
        }
    }

    /// Most significant set square.
    #[inline]
    pub const fn msb(self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            Some(Square::new(63 - self.0.leading_zeros() as u8))
        }
    }

    /// Pop and return the least significant set square.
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

impl BitOr for Bitboard {
    type Output = Bitboard;
    #[inline]
    fn bitor(self, rhs: Bitboard) -> Bitboard {
        Bitboard(self.0 | rhs.0)
    }
}
impl BitOrAssign for Bitboard {
    #[inline]
    fn bitor_assign(&mut self, rhs: Bitboard) {
        self.0 |= rhs.0;
    }
}
impl BitAnd for Bitboard {
    type Output = Bitboard;
    #[inline]
    fn bitand(self, rhs: Bitboard) -> Bitboard {
        Bitboard(self.0 & rhs.0)
    }
}
impl BitAndAssign for Bitboard {
    #[inline]
    fn bitand_assign(&mut self, rhs: Bitboard) {
        self.0 &= rhs.0;
    }
}
impl BitXor for Bitboard {
    type Output = Bitboard;
    #[inline]
    fn bitxor(self, rhs: Bitboard) -> Bitboard {
        Bitboard(self.0 ^ rhs.0)
    }
}
impl BitXorAssign for Bitboard {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Bitboard) {
        self.0 ^= rhs.0;
    }
}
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

// --- Precomputed attack tables ---

const DIR_N: usize = 0;
const DIR_S: usize = 1;
const DIR_E: usize = 2;
const DIR_W: usize = 3;
const DIR_NE: usize = 4;
const DIR_NW: usize = 5;
const DIR_SE: usize = 6;
const DIR_SW: usize = 7;

const fn compute_knight_attacks() -> [Bitboard; 64] {
    let mut table = [Bitboard::EMPTY; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let b = 1u64 << sq;
        let not_a = Bitboard::NOT_FILE_A.0;
        let not_h = Bitboard::NOT_FILE_H.0;
        let not_ab = Bitboard::NOT_FILE_AB.0;
        let not_gh = Bitboard::NOT_FILE_GH.0;

        let mut atk = 0u64;
        atk |= (b << 17) & not_a;
        atk |= (b << 15) & not_h;
        atk |= (b << 10) & not_ab;
        atk |= (b << 6) & not_gh;
        atk |= (b >> 17) & not_h;
        atk |= (b >> 15) & not_a;
        atk |= (b >> 10) & not_gh;
        atk |= (b >> 6) & not_ab;

        table[sq] = Bitboard(atk);
        sq += 1;
    }
    table
}

const fn compute_king_attacks() -> [Bitboard; 64] {
    let mut table = [Bitboard::EMPTY; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let b = 1u64 << sq;
        let not_a = Bitboard::NOT_FILE_A.0;
        let not_h = Bitboard::NOT_FILE_H.0;

        let mut atk = 0u64;
        atk |= b << 8;
        atk |= b >> 8;
        atk |= (b << 1) & not_a;
        atk |= (b >> 1) & not_h;
        atk |= (b << 9) & not_a;
        atk |= (b << 7) & not_h;
        atk |= (b >> 7) & not_a;
        atk |= (b >> 9) & not_h;

        table[sq] = Bitboard(atk);
        sq += 1;
    }
    table
}

const fn compute_pawn_attacks() -> [[Bitboard; 64]; 2] {
    let mut table = [[Bitboard::EMPTY; 64]; 2];
    let not_a = Bitboard::NOT_FILE_A.0;
    let not_h = Bitboard::NOT_FILE_H.0;
    let mut sq = 0usize;
    while sq < 64 {
        let b = 1u64 << sq;
        // White pawns attack NW (+7) and NE (+9)
        table[0][sq] = Bitboard(((b << 7) & not_h) | ((b << 9) & not_a));
        // Black pawns attack SW (-9) and SE (-7)
        table[1][sq] = Bitboard(((b >> 9) & not_h) | ((b >> 7) & not_a));
        sq += 1;
    }
    table
}

const fn compute_rays() -> [[Bitboard; 64]; 8] {
    let mut rays = [[Bitboard::EMPTY; 64]; 8];
    let deltas: [(i8, i8); 8] = [
        (0, 1),   // N
        (0, -1),  // S
        (1, 0),   // E
        (-1, 0),  // W
        (1, 1),   // NE
        (-1, 1),  // NW
        (1, -1),  // SE
        (-1, -1), // SW
    ];

    let mut dir = 0usize;
    while dir < 8 {
        let (df, dr) = deltas[dir];
        let mut sq = 0usize;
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

/// Squares attacked by a pawn of `color` standing on `sq`.
#[inline]
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    PAWN_ATTACKS[color.index()][sq.index()]
}

#[inline]
fn positive_ray_attacks(dir: usize, sq: Square, occ: Bitboard) -> Bitboard {
    let ray = RAYS[dir][sq.index()];
    let blockers = ray & occ;
    if let Some(first) = blockers.lsb() {
        ray ^ RAYS[dir][first.index()]
    } else {
        ray
    }
}

#[inline]
fn negative_ray_attacks(dir: usize, sq: Square, occ: Bitboard) -> Bitboard {
    let ray = RAYS[dir][sq.index()];
    let blockers = ray & occ;
    if let Some(first) = blockers.msb() {
        ray ^ RAYS[dir][first.index()]
    } else {
        ray
    }
}

#[inline]
pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    positive_ray_attacks(DIR_N, sq, occ)
        | negative_ray_attacks(DIR_S, sq, occ)
        | positive_ray_attacks(DIR_E, sq, occ)
        | negative_ray_attacks(DIR_W, sq, occ)
}

#[inline]
pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    positive_ray_attacks(DIR_NE, sq, occ)
        | positive_ray_attacks(DIR_NW, sq, occ)
        | negative_ray_attacks(DIR_SE, sq, occ)
        | negative_ray_attacks(DIR_SW, sq, occ)
}

#[inline]
pub fn queen_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knight_attacks_center_and_corner() {
        assert_eq!(knight_attacks(Square::A1).count(), 2);
        assert_eq!(
            knight_attacks(Square::from_algebraic("d4").unwrap()).count(),
            8
        );
    }

    #[test]
    fn rook_and_bishop_blockers() {
        let d4 = Square::from_algebraic("d4").unwrap();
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
