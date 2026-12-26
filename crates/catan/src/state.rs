//! Compact `Copy` Catan game state, complete base-game rules, Longest Road DFS,
//! and exact stochastic chance-node expansion (`expand_spectrum`).

use std::fmt;

use sim::rng::SplitMix64;

use crate::topology::{
    roll_probability, NUMBER_PIPS, NUM_EDGES, NUM_HEXES, NUM_PORTS, NUM_VERTICES, SPIRAL_NUMBERS,
    TOPO,
};

pub const NUM_RESOURCES: usize = 5;
pub const NUM_DEV_TYPES: usize = 5;
pub const MAX_PLAYERS: usize = 4;
pub const VP_TO_WIN: u8 = 10;
pub const MAX_SETTLEMENTS: u32 = 5;
pub const MAX_CITIES: u32 = 4;
pub const MAX_ROADS: u32 = 15;
pub const BANK_SUPPLY: u8 = 19;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Resource {
    Wood = 0,
    Brick = 1,
    Sheep = 2,
    Wheat = 3,
    Ore = 4,
}

impl Resource {
    pub const ALL: [Resource; NUM_RESOURCES] = [
        Resource::Wood,
        Resource::Brick,
        Resource::Sheep,
        Resource::Wheat,
        Resource::Ore,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn from_u8(v: u8) -> Resource {
        match v {
            0 => Resource::Wood,
            1 => Resource::Brick,
            2 => Resource::Sheep,
            3 => Resource::Wheat,
            _ => Resource::Ore,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Terrain {
    Forest = 0,    // Wood
    Hills = 1,     // Brick
    Pasture = 2,   // Sheep
    Fields = 3,    // Wheat
    Mountains = 4, // Ore
    Desert = 5,
}

impl Terrain {
    #[inline]
    pub const fn resource(self) -> Option<Resource> {
        match self {
            Terrain::Forest => Some(Resource::Wood),
            Terrain::Hills => Some(Resource::Brick),
            Terrain::Pasture => Some(Resource::Sheep),
            Terrain::Fields => Some(Resource::Wheat),
            Terrain::Mountains => Some(Resource::Ore),
            Terrain::Desert => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PortKind {
    Generic3To1,
    Resource2To1(Resource),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DevCard {
    Knight = 0,
    VictoryPoint = 1,
    RoadBuilding = 2,
    YearOfPlenty = 3,
    Monopoly = 4,
}

impl DevCard {
    pub const ALL: [DevCard; NUM_DEV_TYPES] = [
        DevCard::Knight,
        DevCard::VictoryPoint,
        DevCard::RoadBuilding,
        DevCard::YearOfPlenty,
        DevCard::Monopoly,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Explicit turn/sub-phase state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Initial snake-draft settlement placement (`round = 0` forward, `round = 1` reverse).
    SetupSettlement { round: u8 },
    /// Initial road connected to `last_vertex`.
    SetupRoad { round: u8, last_vertex: u8 },
    /// Start of turn: roll dice or play a Knight card before rolling.
    PreRoll,
    /// After a 7 is rolled, players in `pending_mask` with >7 cards must discard half.
    Discard { pending_mask: u8 },
    /// Active player must move the robber to another hex (and optionally steal).
    MoveRobber,
    /// Main action phase: build, maritime trade, buy/play dev cards, or end turn.
    Main,
    /// Placing up to `remaining` free roads from Road Building dev card.
    RoadBuilding { remaining: u8 },
}

/// Compact legal action enum (zero heap allocations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Action {
    PlaceSettlement(u8),
    PlaceRoad(u8),
    UpgradeCity(u8),
    Roll,
    /// Deterministic/policy discard of `floor(hand/2)` cards (matches Catanatron `#362`).
    Discard,
    MoveRobber {
        hex: u8,
        victim: Option<u8>,
    },
    MaritimeTrade {
        give: Resource,
        rate: u8,
        get: Resource,
    },
    BuyDevCard,
    PlayKnight,
    PlayRoadBuilding,
    PlayYearOfPlenty(Resource, Resource),
    PlayMonopoly(Resource),
    EndTurn,
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

pub const COST_ROAD: [u8; 5] = [1, 1, 0, 0, 0];
pub const COST_SETTLEMENT: [u8; 5] = [1, 1, 1, 1, 0];
pub const COST_CITY: [u8; 5] = [0, 0, 0, 2, 3];
pub const COST_DEV_CARD: [u8; 5] = [0, 0, 1, 1, 1];

/// Complete, `Copy`-friendly Catan state for 2–4 players.
#[derive(Debug, Clone, Copy)]
pub struct CatanState {
    pub num_players: u8,
    pub friendly_robber: bool,
    pub terrain: [Terrain; NUM_HEXES],
    pub number: [u8; NUM_HEXES],
    pub robber_hex: u8,
    pub port_kinds: [PortKind; NUM_PORTS],

    pub settlements: [u64; MAX_PLAYERS],
    pub cities: [u64; MAX_PLAYERS],
    pub roads: [u128; MAX_PLAYERS],

    pub hands: [[u8; NUM_RESOURCES]; MAX_PLAYERS],
    pub bank: [u8; NUM_RESOURCES],

    pub dev_deck: [DevCard; 25],
    pub dev_deck_len: u8,
    pub dev_cards: [[u8; NUM_DEV_TYPES]; MAX_PLAYERS],
    pub dev_bought_this_turn: [u8; NUM_DEV_TYPES],
    pub played_knights: [u8; MAX_PLAYERS],
    pub played_dev_this_turn: bool,
    pub rolled_this_turn: bool,

    pub longest_road_owner: Option<u8>,
    pub longest_road_len: u8,
    pub player_road_len: [u8; MAX_PLAYERS],

    pub largest_army_owner: Option<u8>,
    pub largest_army_size: u8,

    pub current_player: u8,
    pub acting_player: u8,
    pub phase: Phase,
    pub turn_number: u16,
    pub winner: Option<u8>,
    pub rng: SplitMix64,
}

impl CatanState {
    /// Create a new seeded Catan game with `num_players` in `2..=4`.
    /// Uses randomized standard terrain/ports and the official spiral number sequence
    /// so adjacent red pips (`6`/`8`) never occur.
    pub fn new(num_players: u8, seed: u64) -> Self {
        assert!((2..=4).contains(&num_players), "num_players must be 2..=4");
        let mut rng = SplitMix64::new(seed);

        let mut terrain = [
            Terrain::Forest,
            Terrain::Forest,
            Terrain::Forest,
            Terrain::Forest,
            Terrain::Pasture,
            Terrain::Pasture,
            Terrain::Pasture,
            Terrain::Pasture,
            Terrain::Fields,
            Terrain::Fields,
            Terrain::Fields,
            Terrain::Fields,
            Terrain::Hills,
            Terrain::Hills,
            Terrain::Hills,
            Terrain::Mountains,
            Terrain::Mountains,
            Terrain::Mountains,
            Terrain::Desert,
        ];
        rng.shuffle(&mut terrain);

        let mut number = [0u8; NUM_HEXES];
        let mut robber_hex = 0u8;
        let mut ni = 0usize;
        for h in 0..NUM_HEXES {
            if terrain[h] == Terrain::Desert {
                robber_hex = h as u8;
                number[h] = 0;
            } else {
                number[h] = SPIRAL_NUMBERS[ni];
                ni += 1;
            }
        }

        let mut port_kinds = [
            PortKind::Generic3To1,
            PortKind::Generic3To1,
            PortKind::Generic3To1,
            PortKind::Generic3To1,
            PortKind::Resource2To1(Resource::Wood),
            PortKind::Resource2To1(Resource::Brick),
            PortKind::Resource2To1(Resource::Sheep),
            PortKind::Resource2To1(Resource::Wheat),
            PortKind::Resource2To1(Resource::Ore),
        ];
        rng.shuffle(&mut port_kinds);

        let mut dev_deck = [DevCard::Knight; 25];
        for slot in &mut dev_deck[14..19] {
            *slot = DevCard::VictoryPoint;
        }
        dev_deck[19] = DevCard::RoadBuilding;
        dev_deck[20] = DevCard::RoadBuilding;
        dev_deck[21] = DevCard::YearOfPlenty;
        dev_deck[22] = DevCard::YearOfPlenty;
        dev_deck[23] = DevCard::Monopoly;
        dev_deck[24] = DevCard::Monopoly;
        rng.shuffle(&mut dev_deck);

        Self {
            num_players,
            friendly_robber: false,
            terrain,
            number,
            robber_hex,
            port_kinds,
            settlements: [0; MAX_PLAYERS],
            cities: [0; MAX_PLAYERS],
            roads: [0; MAX_PLAYERS],
            hands: [[0; NUM_RESOURCES]; MAX_PLAYERS],
            bank: [BANK_SUPPLY; NUM_RESOURCES],
            dev_deck,
            dev_deck_len: 25,
            dev_cards: [[0; NUM_DEV_TYPES]; MAX_PLAYERS],
            dev_bought_this_turn: [0; NUM_DEV_TYPES],
            played_knights: [0; MAX_PLAYERS],
            played_dev_this_turn: false,
            rolled_this_turn: false,
            longest_road_owner: None,
            longest_road_len: 0,
            player_road_len: [0; MAX_PLAYERS],
            largest_army_owner: None,
            largest_army_size: 0,
            current_player: 0,
            acting_player: 0,
            phase: Phase::SetupSettlement { round: 0 },
            turn_number: 0,
            winner: None,
            rng,
        }
    }

    #[inline]
    pub fn all_buildings(&self) -> u64 {
        let mut mask = 0u64;
        for p in 0..self.num_players as usize {
            mask |= self.settlements[p] | self.cities[p];
        }
        mask
    }

    #[inline]
    pub fn all_roads(&self) -> u128 {
        self.roads[..self.num_players as usize]
            .iter()
            .fold(0u128, |acc, &r| acc | r)
    }

    #[inline]
    pub fn player_buildings(&self, p: usize) -> u64 {
        self.settlements[p] | self.cities[p]
    }

    #[inline]
    pub fn opponent_buildings(&self, p: usize) -> u64 {
        self.all_buildings() & !self.player_buildings(p)
    }

    #[inline]
    pub fn hand_total(&self, p: usize) -> u8 {
        self.hands[p].iter().sum()
    }

    #[inline]
    pub fn total_dev_cards(&self, p: usize) -> u8 {
        self.dev_cards[p].iter().sum()
    }

    #[inline]
    pub fn has_resources(&self, p: usize, cost: &[u8; 5]) -> bool {
        (0..NUM_RESOURCES).all(|r| self.hands[p][r] >= cost[r])
    }

    /// Public Victory Points visible to all players (excludes unrevealed VP dev cards).
    #[inline]
    pub fn public_vp(&self, p: usize) -> u8 {
        let mut vp =
            self.settlements[p].count_ones() as u8 + (self.cities[p].count_ones() as u8) * 2;
        if self.longest_road_owner == Some(p as u8) {
            vp += 2;
        }
        if self.largest_army_owner == Some(p as u8) {
            vp += 2;
        }
        vp
    }

    /// Actual Victory Points including hidden Victory Point dev cards.
    #[inline]
    pub fn actual_vp(&self, p: usize) -> u8 {
        self.public_vp(p) + self.dev_cards[p][DevCard::VictoryPoint.index()]
    }

    /// Best maritime trade rate (`2`, `3`, or `4`) available to player `p` for giving `res`.
    #[inline]
    pub fn trade_rate(&self, p: usize, res: Resource) -> u8 {
        let b = self.player_buildings(p);
        let mut rate = 4u8;
        for port_idx in 0..NUM_PORTS {
            let [u, v] = TOPO.port_vertices[port_idx];
            if (b & ((1u64 << u) | (1u64 << v))) != 0 {
                match self.port_kinds[port_idx] {
                    PortKind::Resource2To1(r) if r == res => return 2,
                    PortKind::Generic3To1 => rate = rate.min(3),
                    _ => {}
                }
            }
        }
        rate
    }

    /// Bitmask of vertices where player `p` may legally build a settlement during `Main`.
    pub fn buildable_settlement_mask(&self, p: usize) -> u64 {
        let occupied = self.all_buildings();
        let mut blocked = occupied;
        let mut rem = occupied;
        while rem != 0 {
            let v = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            blocked |= TOPO.vertex_adj_mask[v];
        }
        let open = ((1u64 << NUM_VERTICES) - 1) & !blocked;
        if matches!(self.phase, Phase::SetupSettlement { .. }) {
            return open;
        }
        // In Main phase, must touch at least one of player's own roads.
        let my_roads = self.roads[p];
        let mut connected = 0u64;
        for (v, &edge_mask) in TOPO.vertex_edge_mask.iter().enumerate() {
            if (open & (1u64 << v)) != 0 && (edge_mask & my_roads) != 0 {
                connected |= 1u64 << v;
            }
        }
        connected
    }

    /// Bitmask of edges where player `p` may legally build a road during `Main` / `RoadBuilding`.
    pub fn buildable_road_mask(&self, p: usize) -> u128 {
        if self.roads[p].count_ones() >= MAX_ROADS {
            return 0;
        }
        let free_edges = ((1u128 << NUM_EDGES) - 1) & !self.all_roads();
        let my_buildings = self.player_buildings(p);
        let opp_buildings = self.opponent_buildings(p);
        let my_roads = self.roads[p];

        let mut reachable_verts = my_buildings;
        for (v, &edge_mask) in TOPO.vertex_edge_mask.iter().enumerate() {
            if (opp_buildings & (1u64 << v)) == 0 && (edge_mask & my_roads) != 0 {
                reachable_verts |= 1u64 << v;
            }
        }

        let mut mask = 0u128;
        let mut rem = reachable_verts;
        while rem != 0 {
            let v = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            mask |= TOPO.vertex_edge_mask[v];
        }
        mask & free_edges
    }

    /// Generate all legal actions for `self.acting_player`.
    pub fn legal_actions(&self) -> Vec<Action> {
        if self.winner.is_some() {
            return Vec::new();
        }
        let p = self.acting_player as usize;
        let mut actions = Vec::with_capacity(32);

        match self.phase {
            Phase::SetupSettlement { .. } => {
                let mut m = self.buildable_settlement_mask(p);
                while m != 0 {
                    let v = m.trailing_zeros() as u8;
                    m &= m - 1;
                    actions.push(Action::PlaceSettlement(v));
                }
            }
            Phase::SetupRoad { last_vertex, .. } => {
                let free = !self.all_roads();
                for &e in TOPO.edges_of(last_vertex as usize) {
                    if (free & (1u128 << e)) != 0 {
                        actions.push(Action::PlaceRoad(e));
                    }
                }
            }
            Phase::PreRoll => {
                actions.push(Action::Roll);
                if self.can_play_dev(p, DevCard::Knight) {
                    actions.push(Action::PlayKnight);
                }
            }
            Phase::Discard { .. } => {
                actions.push(Action::Discard);
            }
            Phase::MoveRobber => {
                self.push_robber_actions(p, &mut actions);
            }
            Phase::RoadBuilding { .. } => {
                let mut m = self.buildable_road_mask(p);
                while m != 0 {
                    let e = m.trailing_zeros() as u8;
                    m &= m - 1;
                    actions.push(Action::PlaceRoad(e));
                }
                if actions.is_empty() {
                    actions.push(Action::EndTurn);
                }
            }
            Phase::Main => {
                // Build settlement
                if self.settlements[p].count_ones() < MAX_SETTLEMENTS
                    && self.has_resources(p, &COST_SETTLEMENT)
                {
                    let mut m = self.buildable_settlement_mask(p);
                    while m != 0 {
                        let v = m.trailing_zeros() as u8;
                        m &= m - 1;
                        actions.push(Action::PlaceSettlement(v));
                    }
                }
                // Upgrade city
                if self.cities[p].count_ones() < MAX_CITIES && self.has_resources(p, &COST_CITY) {
                    let mut m = self.settlements[p];
                    while m != 0 {
                        let v = m.trailing_zeros() as u8;
                        m &= m - 1;
                        actions.push(Action::UpgradeCity(v));
                    }
                }
                // Build road
                if self.roads[p].count_ones() < MAX_ROADS && self.has_resources(p, &COST_ROAD) {
                    let mut m = self.buildable_road_mask(p);
                    while m != 0 {
                        let e = m.trailing_zeros() as u8;
                        m &= m - 1;
                        actions.push(Action::PlaceRoad(e));
                    }
                }
                // Buy dev card
                if self.dev_deck_len > 0 && self.has_resources(p, &COST_DEV_CARD) {
                    actions.push(Action::BuyDevCard);
                }
                // Play dev cards (at most 1 per turn, not bought this turn)
                if !self.played_dev_this_turn {
                    if self.can_play_dev(p, DevCard::Knight) {
                        actions.push(Action::PlayKnight);
                    }
                    if self.can_play_dev(p, DevCard::RoadBuilding)
                        && self.buildable_road_mask(p) != 0
                    {
                        actions.push(Action::PlayRoadBuilding);
                    }
                    if self.can_play_dev(p, DevCard::YearOfPlenty) {
                        for r1 in 0..NUM_RESOURCES {
                            if self.bank[r1] == 0 {
                                continue;
                            }
                            for (r2, &avail) in self.bank.iter().enumerate().skip(r1) {
                                let need = if r1 == r2 { 2 } else { 1 };
                                if avail >= need {
                                    actions.push(Action::PlayYearOfPlenty(
                                        Resource::from_u8(r1 as u8),
                                        Resource::from_u8(r2 as u8),
                                    ));
                                }
                            }
                        }
                    }
                    if self.can_play_dev(p, DevCard::Monopoly) {
                        for r in Resource::ALL {
                            actions.push(Action::PlayMonopoly(r));
                        }
                    }
                }
                // Maritime trades (4:1, 3:1, 2:1)
                for give in Resource::ALL {
                    let rate = self.trade_rate(p, give);
                    if self.hands[p][give.index()] >= rate {
                        for get in Resource::ALL {
                            if get != give && self.bank[get.index()] > 0 {
                                actions.push(Action::MaritimeTrade { give, rate, get });
                            }
                        }
                    }
                }
                actions.push(Action::EndTurn);
            }
        }
        actions
    }

    #[inline]
    pub fn can_play_dev(&self, p: usize, card: DevCard) -> bool {
        if self.played_dev_this_turn || card == DevCard::VictoryPoint {
            return false;
        }
        let held = self.dev_cards[p][card.index()];
        let bought = if p == self.current_player as usize {
            self.dev_bought_this_turn[card.index()]
        } else {
            0
        };
        held > bought
    }

    fn push_robber_actions(&self, p: usize, actions: &mut Vec<Action>) {
        let mut fallback = Vec::new();
        for (h, verts) in TOPO.hex_vertices.iter().enumerate() {
            if h as u8 == self.robber_hex {
                continue;
            }
            let mut hex_mask = 0u64;
            for &v in verts {
                hex_mask |= 1u64 << v;
            }
            let mut victims = 0u8;
            let mut hits_protected = false;
            for opp in 0..self.num_players as usize {
                if opp == p {
                    continue;
                }
                if (self.player_buildings(opp) & hex_mask) != 0 {
                    if self.friendly_robber && self.public_vp(opp) < 3 {
                        hits_protected = true;
                    }
                    if self.hand_total(opp) > 0 {
                        victims |= 1u8 << opp;
                    }
                }
            }
            let target_vec: &mut Vec<Action> = if hits_protected {
                &mut fallback
            } else {
                &mut *actions
            };
            if victims == 0 {
                target_vec.push(Action::MoveRobber {
                    hex: h as u8,
                    victim: None,
                });
            } else {
                for opp in 0..self.num_players {
                    if (victims & (1u8 << opp)) != 0 {
                        target_vec.push(Action::MoveRobber {
                            hex: h as u8,
                            victim: Some(opp),
                        });
                    }
                }
            }
        }
        if actions.is_empty() {
            actions.extend(fallback);
        }
    }

    /// Apply a legal action (sampling RNG for stochastic events in live play).
    pub fn apply(&self, action: Action) -> Result<CatanState, String> {
        let mut next = *self;
        next.apply_in_place(action)?;
        Ok(next)
    }

    pub fn apply_in_place(&mut self, action: Action) -> Result<(), String> {
        if self.winner.is_some() {
            return Err("game already finished".into());
        }
        let p = self.acting_player as usize;

        match (self.phase, action) {
            (Phase::SetupSettlement { round }, Action::PlaceSettlement(v)) => {
                if (self.buildable_settlement_mask(p) & (1u64 << v)) == 0 {
                    return Err(format!("vertex {v} is not buildable"));
                }
                self.settlements[p] |= 1u64 << v;
                if round == 1 {
                    // Grant 1 resource for each non-desert hex adjacent to 2nd settlement.
                    for &h in TOPO.hexes_of(v as usize) {
                        if let Some(res) = self.terrain[h as usize].resource() {
                            self.give_from_bank(p, res, 1);
                        }
                    }
                }
                self.phase = Phase::SetupRoad {
                    round,
                    last_vertex: v,
                };
            }
            (Phase::SetupRoad { round, last_vertex }, Action::PlaceRoad(e)) => {
                let [u, v] = TOPO.edge_vertices[e as usize];
                if (u != last_vertex && v != last_vertex) || (self.all_roads() & (1u128 << e)) != 0
                {
                    return Err(format!("edge {e} invalid for setup road"));
                }
                self.roads[p] |= 1u128 << e;
                self.recompute_longest_road();
                self.advance_setup(round);
            }
            (Phase::PreRoll, Action::Roll) => {
                let d1 = (self.rng.gen_range(6) + 1) as u8;
                let d2 = (self.rng.gen_range(6) + 1) as u8;
                self.resolve_roll(d1 + d2);
            }
            (Phase::PreRoll, Action::PlayKnight) | (Phase::Main, Action::PlayKnight) => {
                if !self.can_play_dev(p, DevCard::Knight) {
                    return Err("cannot play Knight right now".into());
                }
                self.dev_cards[p][DevCard::Knight.index()] -= 1;
                self.played_knights[p] += 1;
                self.played_dev_this_turn = true;
                self.update_largest_army(p);
                self.phase = Phase::MoveRobber;
                self.check_win(p);
            }
            (Phase::Discard { mut pending_mask }, Action::Discard) => {
                let to_discard = self.hand_total(p) / 2;
                let cards = self.choose_policy_discard(p, to_discard);
                self.discard_explicit(p, cards)?;
                pending_mask &= !(1u8 << p);
                self.advance_discard(pending_mask);
            }
            (Phase::MoveRobber, Action::MoveRobber { hex, victim }) => {
                if hex as usize >= NUM_HEXES || hex == self.robber_hex {
                    return Err(format!("invalid robber hex {hex}"));
                }
                self.robber_hex = hex;
                if let Some(v_id) = victim {
                    let v = v_id as usize;
                    let total = self.hand_total(v);
                    if total > 0 {
                        let pick = self.rng.gen_range(total as usize) as u8;
                        let stolen = Self::nth_card(&self.hands[v], pick);
                        self.hands[v][stolen.index()] -= 1;
                        self.hands[p][stolen.index()] += 1;
                    }
                }
                self.phase = if self.rolled_this_turn {
                    Phase::Main
                } else {
                    Phase::PreRoll
                };
            }
            (Phase::Main, Action::PlaceSettlement(v)) => {
                if self.settlements[p].count_ones() >= MAX_SETTLEMENTS
                    || !self.has_resources(p, &COST_SETTLEMENT)
                    || (self.buildable_settlement_mask(p) & (1u64 << v)) == 0
                {
                    return Err(format!("cannot build settlement at {v}"));
                }
                self.pay_to_bank(p, &COST_SETTLEMENT);
                self.settlements[p] |= 1u64 << v;
                // A new settlement can split an opponent's longest road!
                self.recompute_longest_road();
                self.check_win(p);
            }
            (Phase::Main, Action::UpgradeCity(v)) => {
                if self.cities[p].count_ones() >= MAX_CITIES
                    || !self.has_resources(p, &COST_CITY)
                    || (self.settlements[p] & (1u64 << v)) == 0
                {
                    return Err(format!("cannot upgrade city at {v}"));
                }
                self.pay_to_bank(p, &COST_CITY);
                self.settlements[p] &= !(1u64 << v);
                self.cities[p] |= 1u64 << v;
                self.check_win(p);
            }
            (Phase::Main, Action::PlaceRoad(e)) => {
                if !self.has_resources(p, &COST_ROAD)
                    || (self.buildable_road_mask(p) & (1u128 << e)) == 0
                {
                    return Err(format!("cannot build road at {e}"));
                }
                self.pay_to_bank(p, &COST_ROAD);
                self.roads[p] |= 1u128 << e;
                self.recompute_longest_road();
                self.check_win(p);
            }
            (Phase::RoadBuilding { remaining }, Action::PlaceRoad(e)) => {
                if (self.buildable_road_mask(p) & (1u128 << e)) == 0 {
                    return Err(format!("cannot place free road at {e}"));
                }
                self.roads[p] |= 1u128 << e;
                self.recompute_longest_road();
                self.check_win(p);
                if remaining <= 1 || self.buildable_road_mask(p) == 0 {
                    self.phase = Phase::Main;
                } else {
                    self.phase = Phase::RoadBuilding {
                        remaining: remaining - 1,
                    };
                }
            }
            (Phase::RoadBuilding { .. }, Action::EndTurn) => {
                self.phase = Phase::Main;
            }
            (Phase::Main, Action::MaritimeTrade { give, rate, get }) => {
                let actual_rate = self.trade_rate(p, give);
                if rate != actual_rate
                    || give == get
                    || self.hands[p][give.index()] < rate
                    || self.bank[get.index()] == 0
                {
                    return Err("invalid maritime trade".into());
                }
                self.hands[p][give.index()] -= rate;
                self.bank[give.index()] += rate;
                self.bank[get.index()] -= 1;
                self.hands[p][get.index()] += 1;
            }
            (Phase::Main, Action::BuyDevCard) => {
                if self.dev_deck_len == 0 || !self.has_resources(p, &COST_DEV_CARD) {
                    return Err("cannot buy dev card".into());
                }
                self.pay_to_bank(p, &COST_DEV_CARD);
                self.dev_deck_len -= 1;
                let card = self.dev_deck[self.dev_deck_len as usize];
                self.dev_cards[p][card.index()] += 1;
                self.dev_bought_this_turn[card.index()] += 1;
                self.check_win(p);
            }
            (Phase::Main, Action::PlayRoadBuilding) => {
                if !self.can_play_dev(p, DevCard::RoadBuilding) {
                    return Err("cannot play Road Building".into());
                }
                self.dev_cards[p][DevCard::RoadBuilding.index()] -= 1;
                self.played_dev_this_turn = true;
                if self.buildable_road_mask(p) != 0 {
                    self.phase = Phase::RoadBuilding { remaining: 2 };
                }
            }
            (Phase::Main, Action::PlayYearOfPlenty(r1, r2)) => {
                if !self.can_play_dev(p, DevCard::YearOfPlenty) {
                    return Err("cannot play Year of Plenty".into());
                }
                self.dev_cards[p][DevCard::YearOfPlenty.index()] -= 1;
                self.played_dev_this_turn = true;
                self.give_from_bank(p, r1, 1);
                self.give_from_bank(p, r2, 1);
            }
            (Phase::Main, Action::PlayMonopoly(res)) => {
                if !self.can_play_dev(p, DevCard::Monopoly) {
                    return Err("cannot play Monopoly".into());
                }
                self.dev_cards[p][DevCard::Monopoly.index()] -= 1;
                self.played_dev_this_turn = true;
                for opp in 0..self.num_players as usize {
                    if opp != p {
                        let taken = self.hands[opp][res.index()];
                        self.hands[opp][res.index()] = 0;
                        self.hands[p][res.index()] += taken;
                    }
                }
            }
            (Phase::Main, Action::EndTurn) => {
                self.current_player = (self.current_player + 1) % self.num_players;
                self.acting_player = self.current_player;
                self.dev_bought_this_turn = [0; NUM_DEV_TYPES];
                self.played_dev_this_turn = false;
                self.rolled_this_turn = false;
                self.phase = Phase::PreRoll;
                self.turn_number += 1;
            }
            _ => {
                return Err(format!(
                    "illegal action {action:?} in phase {:?}",
                    self.phase
                ))
            }
        }
        Ok(())
    }

    /// Resolve a specific dice sum `2..=12` (used by both live `Roll` and `expand_spectrum`).
    pub fn resolve_roll(&mut self, roll: u8) {
        self.rolled_this_turn = true;
        if roll == 7 {
            let mut pending = 0u8;
            for p in 0..self.num_players as usize {
                if self.hand_total(p) > 7 {
                    pending |= 1u8 << p;
                }
            }
            self.advance_discard(pending);
        } else {
            // Compute total demand per resource across all players so bank shortage rule
            // (if bank lacks enough for all players, nobody receives that resource) is exact.
            let mut payouts = [[0u8; NUM_RESOURCES]; MAX_PLAYERS];
            let mut totals = [0u8; NUM_RESOURCES];
            for h in 0..NUM_HEXES {
                if h as u8 == self.robber_hex || self.number[h] != roll {
                    continue;
                }
                let Some(res) = self.terrain[h].resource() else {
                    continue;
                };
                let r = res.index();
                for &v in &TOPO.hex_vertices[h] {
                    let bit = 1u64 << v;
                    for p in 0..self.num_players as usize {
                        let amt = if (self.cities[p] & bit) != 0 {
                            2
                        } else if (self.settlements[p] & bit) != 0 {
                            1
                        } else {
                            0
                        };
                        payouts[p][r] += amt;
                        totals[r] += amt;
                    }
                }
            }
            for r in 0..NUM_RESOURCES {
                if totals[r] > 0 && self.bank[r] >= totals[r] {
                    self.bank[r] -= totals[r];
                    for p in 0..self.num_players as usize {
                        self.hands[p][r] += payouts[p][r];
                    }
                }
            }
            self.phase = Phase::Main;
            self.acting_player = self.current_player;
        }
    }

    /// Exact stochastic outcome spectrum `[(next_state, probability)]` matching
    /// Catanatron's `execute_spectrum` for Expectiminimax Alpha-Beta search.
    pub fn expand_spectrum(&self, action: Action) -> Vec<(CatanState, f64)> {
        match action {
            Action::Roll => {
                let mut out = Vec::with_capacity(11);
                for roll in 2..=12u8 {
                    let mut s = *self;
                    s.resolve_roll(roll);
                    out.push((s, roll_probability(roll)));
                }
                out
            }
            Action::BuyDevCard => {
                let p = self.acting_player as usize;
                // Face-down pool visible to `p`: remaining deck + opponents' unplayed dev cards.
                let mut pool = [0u32; NUM_DEV_TYPES];
                for &card in &self.dev_deck[..self.dev_deck_len as usize] {
                    pool[card.index()] += 1;
                }
                for (opp, cards) in self.dev_cards[..self.num_players as usize]
                    .iter()
                    .enumerate()
                {
                    if opp != p {
                        for (slot, &cnt) in pool.iter_mut().zip(cards.iter()) {
                            *slot += u32::from(cnt);
                        }
                    }
                }
                let total: u32 = pool.iter().sum();
                if total == 0 {
                    return Vec::new();
                }
                let mut out = Vec::with_capacity(5);
                for card in DevCard::ALL {
                    let c = pool[card.index()];
                    if c == 0 {
                        continue;
                    }
                    let mut s = *self;
                    s.pay_to_bank(p, &COST_DEV_CARD);
                    if s.dev_deck_len > 0 {
                        s.dev_deck_len -= 1;
                    }
                    s.dev_cards[p][card.index()] += 1;
                    s.dev_bought_this_turn[card.index()] += 1;
                    s.check_win(p);
                    out.push((s, c as f64 / total as f64));
                }
                out
            }
            Action::MoveRobber {
                hex,
                victim: Some(v_id),
            } => {
                let p = self.acting_player as usize;
                let v = v_id as usize;
                let total = self.hand_total(v);
                if total == 0 {
                    let mut s = *self;
                    s.robber_hex = hex;
                    s.phase = if s.rolled_this_turn {
                        Phase::Main
                    } else {
                        Phase::PreRoll
                    };
                    return vec![(s, 1.0)];
                }
                let mut out = Vec::with_capacity(5);
                for res in Resource::ALL {
                    let cnt = self.hands[v][res.index()];
                    if cnt == 0 {
                        continue;
                    }
                    let mut s = *self;
                    s.robber_hex = hex;
                    s.hands[v][res.index()] -= 1;
                    s.hands[p][res.index()] += 1;
                    s.phase = if s.rolled_this_turn {
                        Phase::Main
                    } else {
                        Phase::PreRoll
                    };
                    out.push((s, cnt as f64 / total as f64));
                }
                out
            }
            _ => match self.apply(action) {
                Ok(s) => vec![(s, 1.0)],
                Err(_) => Vec::new(),
            },
        }
    }

    /// Explicitly discard `cards` for player `p` (used by policy discard and tests).
    pub fn discard_explicit(&mut self, p: usize, cards: [u8; NUM_RESOURCES]) -> Result<(), String> {
        for r in 0..NUM_RESOURCES {
            if self.hands[p][r] < cards[r] {
                return Err("discard exceeds hand".into());
            }
        }
        for r in 0..NUM_RESOURCES {
            self.hands[p][r] -= cards[r];
            self.bank[r] += cards[r];
        }
        Ok(())
    }

    /// Deterministic discard policy keeping build-critical cards (city/settlement synergy).
    fn choose_policy_discard(&self, p: usize, mut to_discard: u8) -> [u8; NUM_RESOURCES] {
        let mut rem = self.hands[p];
        let mut disc = [0u8; NUM_RESOURCES];
        // Drop excess duplicates (>2) first, then lowest-priority resources (Sheep, Wood, Brick, Wheat, Ore).
        let drop_order = [
            Resource::Sheep.index(),
            Resource::Wood.index(),
            Resource::Brick.index(),
            Resource::Wheat.index(),
            Resource::Ore.index(),
        ];
        while to_discard > 0 {
            let mut picked = None;
            for &r in &drop_order {
                if rem[r] > 2 {
                    picked = Some(r);
                    break;
                }
            }
            let r = picked.unwrap_or_else(|| {
                *drop_order
                    .iter()
                    .find(|&&r| rem[r] > 0)
                    .expect("hand has cards to discard")
            });
            rem[r] -= 1;
            disc[r] += 1;
            to_discard -= 1;
        }
        disc
    }

    fn advance_discard(&mut self, pending_mask: u8) {
        if pending_mask == 0 {
            self.phase = Phase::MoveRobber;
            self.acting_player = self.current_player;
        } else {
            self.phase = Phase::Discard { pending_mask };
            // Next player in turn order starting at current_player who needs to discard.
            for offset in 0..self.num_players {
                let cand = (self.current_player + offset) % self.num_players;
                if (pending_mask & (1u8 << cand)) != 0 {
                    self.acting_player = cand;
                    return;
                }
            }
        }
    }

    fn advance_setup(&mut self, round: u8) {
        let n = self.num_players;
        if round == 0 {
            if self.current_player + 1 < n {
                self.current_player += 1;
                self.acting_player = self.current_player;
                self.phase = Phase::SetupSettlement { round: 0 };
            } else {
                // Reverse snake: last player places 2nd settlement immediately.
                self.phase = Phase::SetupSettlement { round: 1 };
            }
        } else if self.current_player > 0 {
            self.current_player -= 1;
            self.acting_player = self.current_player;
            self.phase = Phase::SetupSettlement { round: 1 };
        } else {
            // Setup complete; player 0 starts turn 1.
            self.current_player = 0;
            self.acting_player = 0;
            self.phase = Phase::PreRoll;
            self.turn_number = 1;
        }
    }

    #[inline]
    fn pay_to_bank(&mut self, p: usize, cost: &[u8; 5]) {
        for r in 0..NUM_RESOURCES {
            self.hands[p][r] -= cost[r];
            self.bank[r] += cost[r];
        }
    }

    #[inline]
    fn give_from_bank(&mut self, p: usize, res: Resource, amt: u8) {
        let r = res.index();
        let actual = amt.min(self.bank[r]);
        self.bank[r] -= actual;
        self.hands[p][r] += actual;
    }

    #[inline]
    fn nth_card(hand: &[u8; NUM_RESOURCES], mut n: u8) -> Resource {
        for r in Resource::ALL {
            let c = hand[r.index()];
            if n < c {
                return r;
            }
            n -= c;
        }
        Resource::Wood
    }

    #[inline]
    fn check_win(&mut self, p: usize) {
        if self.actual_vp(p) >= VP_TO_WIN {
            self.winner = Some(p as u8);
        }
    }

    fn update_largest_army(&mut self, p: usize) {
        let k = self.played_knights[p];
        if k >= 3 && k > self.largest_army_size {
            self.largest_army_owner = Some(p as u8);
            self.largest_army_size = k;
        }
    }

    /// Recompute every player's Longest Road length and update the Longest Road card
    /// (including handling ties and mid-game road splits by an opponent's settlement!).
    pub fn recompute_longest_road(&mut self) {
        let mut best_len = 0u8;
        for p in 0..self.num_players as usize {
            let len = compute_longest_road(self.roads[p], self.opponent_buildings(p));
            self.player_road_len[p] = len;
            best_len = best_len.max(len);
        }

        if best_len < 5 {
            self.longest_road_owner = None;
            self.longest_road_len = 0;
            return;
        }

        // If current owner still holds >= 5 and is tied for or strictly best, they keep it.
        if let Some(cur) = self.longest_road_owner {
            let cur_len = self.player_road_len[cur as usize];
            if cur_len >= 5 && cur_len == best_len {
                self.longest_road_len = cur_len;
                return;
            }
        }

        // Otherwise, award to unique player with `best_len`; if tied after a split, nobody holds it.
        let mut winners = 0u8;
        let mut sole = 0u8;
        for (p, &len) in self.player_road_len[..self.num_players as usize]
            .iter()
            .enumerate()
        {
            if len == best_len {
                winners += 1;
                sole = p as u8;
            }
        }
        if winners == 1 {
            self.longest_road_owner = Some(sole);
            self.longest_road_len = best_len;
        } else {
            self.longest_road_owner = None;
            self.longest_road_len = 0;
        }
    }

    /// Pip count of a vertex (sum of adjacent non-robbed hex pips).
    #[inline]
    pub fn vertex_pip_sum(&self, v: usize, include_robber: bool) -> u8 {
        let mut sum = 0;
        for &h in TOPO.hexes_of(v) {
            if include_robber || h != self.robber_hex {
                sum += NUMBER_PIPS[self.number[h as usize] as usize];
            }
        }
        sum
    }
}

/// Exact longest simple edge-path in `my_roads` that never traverses *through*
/// a vertex in `opp_buildings` (may start or end at an opponent building).
pub fn compute_longest_road(my_roads: u128, opp_buildings: u64) -> u8 {
    if my_roads == 0 {
        return 0;
    }

    fn dfs(v: usize, used: u128, my_roads: u128, opp_buildings: u64) -> u8 {
        let mut best = 0u8;
        for &e_id in TOPO.edges_of(v) {
            let e = e_id as usize;
            let bit = 1u128 << e;
            if (my_roads & bit) == 0 || (used & bit) != 0 {
                continue;
            }
            let [a, b] = TOPO.edge_vertices[e];
            let next_v = if a as usize == v {
                b as usize
            } else {
                a as usize
            };
            // Can land on an opponent building (length +1), but cannot continue through it.
            let sub = if (opp_buildings & (1u64 << next_v)) != 0 {
                1
            } else {
                1 + dfs(next_v, used | bit, my_roads, opp_buildings)
            };
            if sub > best {
                best = sub;
            }
        }
        best
    }

    // Collect every vertex touched by `my_roads`.
    let mut best = 0u8;
    for (v, &edge_mask) in TOPO.vertex_edge_mask.iter().enumerate() {
        if (edge_mask & my_roads) != 0 {
            let len = dfs(v, 0, my_roads, opp_buildings);
            if len > best {
                best = len;
            }
        }
    }
    best
}

/// Find the edge connecting vertices `u` and `v`, if any.
pub fn edge_between(u: u8, v: u8) -> Option<u8> {
    let (lo, hi) = if u < v { (u, v) } else { (v, u) };
    TOPO.edge_vertices
        .iter()
        .position(|&ends| ends == [lo, hi])
        .map(|e| e as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_road_loop_branch_and_opponent_split() {
        // Build a 6-edge hex loop around hex 18 (center hex).
        let hv = TOPO.hex_vertices[18];
        let mut roads = 0u128;
        for i in 0..6 {
            let e = edge_between(hv[i], hv[(i + 1) % 6]).unwrap();
            roads |= 1u128 << e;
        }
        assert_eq!(compute_longest_road(roads, 0), 6);

        // Add 1 spur edge off hv[0] (total 7 edges, longest simple path = 7).
        let spur = TOPO
            .edges_of(hv[0] as usize)
            .iter()
            .copied()
            .find(|&e| (roads & (1u128 << e)) == 0)
            .unwrap();
        roads |= 1u128 << spur;
        assert_eq!(compute_longest_road(roads, 0), 7);

        // Placing an opponent settlement at hv[0] blocks passing through hv[0]:
        // the 6-loop becomes an open 6-path from hv[0] back to hv[0], and the spur is isolated (1).
        let opp_at_v0 = 1u64 << hv[0];
        assert_eq!(compute_longest_road(roads, opp_at_v0), 6);

        // Placing opponent settlements at BOTH hv[0] and hv[3] splits the 6-loop into two 3-paths.
        let opp_split = (1u64 << hv[0]) | (1u64 << hv[3]);
        assert_eq!(compute_longest_road(roads, opp_split), 3);
    }

    #[test]
    fn expand_spectrum_probabilities_sum_to_one() {
        let mut s = CatanState::new(4, 99);
        s.phase = Phase::PreRoll;
        let roll_spec = s.expand_spectrum(Action::Roll);
        assert_eq!(roll_spec.len(), 11);
        let sum: f64 = roll_spec.iter().map(|(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-9);

        s.phase = Phase::Main;
        s.hands[0] = [0, 0, 1, 1, 1];
        let dev_spec = s.expand_spectrum(Action::BuyDevCard);
        let dev_sum: f64 = dev_spec.iter().map(|(_, p)| p).sum();
        assert!((dev_sum - 1.0).abs() < 1e-9);
    }
}
