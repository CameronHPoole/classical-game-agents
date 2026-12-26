//! Compile-time precomputed standard 19-hex, 54-vertex, 72-edge, 9-port Catan
//! board topology using exact integer lattice coordinates and bitmasks.

pub const NUM_HEXES: usize = 19;
pub const NUM_VERTICES: usize = 54;
pub const NUM_EDGES: usize = 72;
pub const NUM_PORTS: usize = 9;
pub const INVALID_ID: u8 = 0xFF;

/// Official Catan counter-clockwise spiral of axial `(q, r)` hex coordinates.
/// Assigning [`SPIRAL_NUMBERS`] along this order (skipping the desert) guarantees
/// no two red numbers (`6` and `8`) are ever adjacent.
pub const HEX_AXIAL: [(i8, i8); NUM_HEXES] = [
    // Outer ring (12 hexes, counter-clockwise)
    (-2, 2),
    (-1, 2),
    (0, 2),
    (1, 1),
    (2, 0),
    (2, -1),
    (2, -2),
    (1, -2),
    (0, -2),
    (-1, -1),
    (-2, 0),
    (-2, 1),
    // Inner ring (6 hexes, counter-clockwise)
    (-1, 1),
    (0, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    // Center
    (0, 0),
];

/// Official Catan alphabetical token sequence (`A..R`) placed along [`HEX_AXIAL`].
pub const SPIRAL_NUMBERS: [u8; 18] = [5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11];

/// Dice pip count (`0..=5`) for dice sums `0..=12`.
pub const NUMBER_PIPS: [u8; 13] = [0, 0, 1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1];

/// Exact probability of rolling dice sum `2..=12`.
#[inline]
pub const fn roll_probability(roll: u8) -> f64 {
    match roll {
        2 | 12 => 1.0 / 36.0,
        3 | 11 => 2.0 / 36.0,
        4 | 10 => 3.0 / 36.0,
        5 | 9 => 4.0 / 36.0,
        6 | 8 => 5.0 / 36.0,
        7 => 6.0 / 36.0,
        _ => 0.0,
    }
}

pub struct Topology {
    pub hex_vertices: [[u8; 6]; NUM_HEXES],
    pub vertex_hexes: [[u8; 3]; NUM_VERTICES],
    pub vertex_hex_len: [u8; NUM_VERTICES],
    pub vertex_adj: [[u8; 3]; NUM_VERTICES],
    pub vertex_adj_len: [u8; NUM_VERTICES],
    pub vertex_adj_mask: [u64; NUM_VERTICES],
    pub vertex_edges: [[u8; 3]; NUM_VERTICES],
    pub vertex_edge_len: [u8; NUM_VERTICES],
    pub vertex_edge_mask: [u128; NUM_VERTICES],
    pub edge_vertices: [[u8; 2]; NUM_EDGES],
    pub port_vertices: [[u8; 2]; NUM_PORTS],
    pub vertex_port: [u8; NUM_VERTICES],
}

const fn build_topology() -> Topology {
    // Pointy-top hex corner offsets in integer lattice units:
    // center(q, r) = (2*q + r, 3*r)
    const CORNERS: [(i8, i8); 6] = [(0, -2), (1, -1), (1, 1), (0, 2), (-1, 1), (-1, -1)];

    let mut v_coords = [(0i8, 0i8); NUM_VERTICES];
    let mut v_count = 0usize;
    let mut hex_vertices = [[0u8; 6]; NUM_HEXES];

    // 1. Deduplicate all 54 vertices from the 19 hexes.
    let mut h = 0;
    while h < NUM_HEXES {
        let (q, r) = HEX_AXIAL[h];
        let cx = 2 * q + r;
        let cy = 3 * r;
        let mut c = 0;
        while c < 6 {
            let pt = (cx + CORNERS[c].0, cy + CORNERS[c].1);
            let mut found = INVALID_ID;
            let mut k = 0;
            while k < v_count {
                if v_coords[k].0 == pt.0 && v_coords[k].1 == pt.1 {
                    found = k as u8;
                    break;
                }
                k += 1;
            }
            if found == INVALID_ID {
                found = v_count as u8;
                v_coords[v_count] = pt;
                v_count += 1;
            }
            hex_vertices[h][c] = found;
            c += 1;
        }
        h += 1;
    }

    // 2. Build vertex -> hexes table.
    let mut vertex_hexes = [[INVALID_ID; 3]; NUM_VERTICES];
    let mut vertex_hex_len = [0u8; NUM_VERTICES];
    let mut h = 0;
    while h < NUM_HEXES {
        let mut c = 0;
        while c < 6 {
            let v = hex_vertices[h][c] as usize;
            let len = vertex_hex_len[v] as usize;
            vertex_hexes[v][len] = h as u8;
            vertex_hex_len[v] += 1;
            c += 1;
        }
        h += 1;
    }

    // 3. Deduplicate all 72 edges and count incident hexes per edge (1 == coastal).
    let mut edge_vertices = [[0u8; 2]; NUM_EDGES];
    let mut edge_hex_count = [0u8; NUM_EDGES];
    let mut e_count = 0usize;

    let mut h = 0;
    while h < NUM_HEXES {
        let mut c = 0;
        while c < 6 {
            let a = hex_vertices[h][c];
            let b = hex_vertices[h][(c + 1) % 6];
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let mut found = INVALID_ID;
            let mut k = 0;
            while k < e_count {
                if edge_vertices[k][0] == lo && edge_vertices[k][1] == hi {
                    found = k as u8;
                    break;
                }
                k += 1;
            }
            if found == INVALID_ID {
                found = e_count as u8;
                edge_vertices[e_count] = [lo, hi];
                e_count += 1;
            }
            edge_hex_count[found as usize] += 1;
            c += 1;
        }
        h += 1;
    }

    // 4. Build vertex adjacency and vertex -> edges tables + bitmasks.
    let mut vertex_adj = [[INVALID_ID; 3]; NUM_VERTICES];
    let mut vertex_adj_len = [0u8; NUM_VERTICES];
    let mut vertex_adj_mask = [0u64; NUM_VERTICES];
    let mut vertex_edges = [[INVALID_ID; 3]; NUM_VERTICES];
    let mut vertex_edge_len = [0u8; NUM_VERTICES];
    let mut vertex_edge_mask = [0u128; NUM_VERTICES];

    let mut e = 0;
    while e < NUM_EDGES {
        let a = edge_vertices[e][0] as usize;
        let b = edge_vertices[e][1] as usize;

        let la = vertex_adj_len[a] as usize;
        vertex_adj[a][la] = b as u8;
        vertex_adj_len[a] += 1;
        vertex_adj_mask[a] |= 1u64 << b;

        let lb = vertex_adj_len[b] as usize;
        vertex_adj[b][lb] = a as u8;
        vertex_adj_len[b] += 1;
        vertex_adj_mask[b] |= 1u64 << a;

        let ea = vertex_edge_len[a] as usize;
        vertex_edges[a][ea] = e as u8;
        vertex_edge_len[a] += 1;
        vertex_edge_mask[a] |= 1u128 << e;

        let eb = vertex_edge_len[b] as usize;
        vertex_edges[b][eb] = e as u8;
        vertex_edge_len[b] += 1;
        vertex_edge_mask[b] |= 1u128 << e;

        e += 1;
    }

    // 5. Walk the 30-edge coastal perimeter cycle in order to place the 9 standard ports
    //    at evenly spaced non-overlapping coastal edges [0, 3, 6, 10, 13, 16, 20, 23, 26].
    let mut coast_edges = [0u8; 30];
    let mut coast_used = [false; NUM_EDGES];
    let mut first_coast = 0usize;
    while first_coast < NUM_EDGES && edge_hex_count[first_coast] != 1 {
        first_coast += 1;
    }
    coast_edges[0] = first_coast as u8;
    coast_used[first_coast] = true;
    let mut cur_v = edge_vertices[first_coast][1];
    let mut step = 1;
    while step < 30 {
        let mut next_e = INVALID_ID;
        let mut i = 0;
        while i < vertex_edge_len[cur_v as usize] as usize {
            let cand = vertex_edges[cur_v as usize][i] as usize;
            if edge_hex_count[cand] == 1 && !coast_used[cand] {
                next_e = cand as u8;
                break;
            }
            i += 1;
        }
        coast_edges[step] = next_e;
        coast_used[next_e as usize] = true;
        let [u, v] = edge_vertices[next_e as usize];
        cur_v = if u == cur_v { v } else { u };
        step += 1;
    }

    const PORT_SLOTS: [usize; NUM_PORTS] = [0, 3, 6, 10, 13, 16, 20, 23, 26];
    let mut port_vertices = [[0u8; 2]; NUM_PORTS];
    let mut vertex_port = [INVALID_ID; NUM_VERTICES];
    let mut p = 0;
    while p < NUM_PORTS {
        let e_id = coast_edges[PORT_SLOTS[p]] as usize;
        let [u, v] = edge_vertices[e_id];
        port_vertices[p] = [u, v];
        vertex_port[u as usize] = p as u8;
        vertex_port[v as usize] = p as u8;
        p += 1;
    }

    Topology {
        hex_vertices,
        vertex_hexes,
        vertex_hex_len,
        vertex_adj,
        vertex_adj_len,
        vertex_adj_mask,
        vertex_edges,
        vertex_edge_len,
        vertex_edge_mask,
        edge_vertices,
        port_vertices,
        vertex_port,
    }
}

impl Topology {
    #[inline]
    pub fn hexes_of(&self, v: usize) -> &[u8] {
        &self.vertex_hexes[v][..self.vertex_hex_len[v] as usize]
    }

    #[inline]
    pub fn edges_of(&self, v: usize) -> &[u8] {
        &self.vertex_edges[v][..self.vertex_edge_len[v] as usize]
    }

    #[inline]
    pub fn adj_of(&self, v: usize) -> &[u8] {
        &self.vertex_adj[v][..self.vertex_adj_len[v] as usize]
    }
}

pub static TOPO: Topology = build_topology();

/// Returns true if two hexes share at least one vertex (are adjacent on the board).
pub fn hexes_adjacent(h1: usize, h2: usize) -> bool {
    if h1 == h2 {
        return false;
    }
    let (q1, r1) = HEX_AXIAL[h1];
    let (q2, r2) = HEX_AXIAL[h2];
    let dq = (q1 - q2).abs();
    let dr = (r1 - r2).abs();
    let ds = ((q1 + r1) - (q2 + r2)).abs();
    dq.max(dr).max(ds) == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_catan_graph_invariants() {
        // Euler's formula for 19-hex planar island: V - E + F_hexes = 1.
        assert_eq!(
            NUM_VERTICES as isize - NUM_EDGES as isize + NUM_HEXES as isize,
            1
        );

        // Degree counts: 18 outer corner vertices (deg 2) + 36 vertices (deg 3).
        let deg2 = TOPO.vertex_adj_len.iter().filter(|&&d| d == 2).count();
        let deg3 = TOPO.vertex_adj_len.iter().filter(|&&d| d == 3).count();
        assert_eq!((deg2, deg3), (18, 36));

        // Symmetric adjacency and edge endpoint consistency.
        for v in 0..NUM_VERTICES {
            assert_eq!(
                TOPO.vertex_adj_mask[v].count_ones() as u8,
                TOPO.vertex_adj_len[v]
            );
            for &u in TOPO.adj_of(v) {
                assert_ne!(TOPO.vertex_adj_mask[u as usize] & (1u64 << v), 0);
            }
        }

        // 9 disjoint ports covering 18 distinct coastal vertices.
        let mut seen = 0u64;
        for (p, &[u, v]) in TOPO.port_vertices.iter().enumerate() {
            assert_eq!(seen & (1u64 << u), 0, "ports must not share vertices");
            assert_eq!(seen & (1u64 << v), 0, "ports must not share vertices");
            seen |= (1u64 << u) | (1u64 << v);
            assert_eq!(TOPO.vertex_port[u as usize], p as u8);
            assert_eq!(TOPO.vertex_port[v as usize], p as u8);
        }
        assert_eq!(seen.count_ones(), 18);
    }

    #[test]
    fn spiral_numbers_never_place_adjacent_red_pips() {
        for desert_hex in 0..NUM_HEXES {
            let mut nums = [0u8; NUM_HEXES];
            let mut ni = 0;
            for (h, slot) in nums.iter_mut().enumerate() {
                if h != desert_hex {
                    *slot = SPIRAL_NUMBERS[ni];
                    ni += 1;
                }
            }
            for h1 in 0..NUM_HEXES {
                if nums[h1] == 6 || nums[h1] == 8 {
                    for h2 in (h1 + 1)..NUM_HEXES {
                        if nums[h2] == 6 || nums[h2] == 8 {
                            assert!(
                                !hexes_adjacent(h1, h2),
                                "red pips {} and {} adjacent at hexes {h1},{h2} (desert={desert_hex})",
                                nums[h1],
                                nums[h2]
                            );
                        }
                    }
                }
            }
        }
    }
}
