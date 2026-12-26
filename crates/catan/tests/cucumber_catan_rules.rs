//! Cucumber BDD test harness executing `tests/features/catan_rules.feature`.

use catan::state::{
    edge_between, Action, CatanState, DevCard, Phase, PortKind, Resource, COST_DEV_CARD,
};
use catan::topology::{NUM_HEXES, NUM_PORTS, TOPO};
use cucumber::{given, then, when, World};

#[derive(Debug, Default, World)]
pub struct CatanWorld {
    state: Option<CatanState>,
    tracked_hex: usize,
    tracked_vertex: u8,
}

impl CatanWorld {
    fn s(&self) -> &CatanState {
        self.state.as_ref().expect("CatanState initialized")
    }
    fn s_mut(&mut self) -> &mut CatanState {
        self.state.as_mut().expect("CatanState initialized")
    }
}

#[given(expr = "a new {int}-player Catan game with seed {int}")]
fn given_new_game(world: &mut CatanWorld, players: u8, seed: u64) {
    world.state = Some(CatanState::new(players, seed));
}

#[given(expr = "a {int}-player game in PreRoll phase")]
fn given_preroll_game(world: &mut CatanWorld, players: u8) {
    let mut s = CatanState::new(players, 42);
    s.phase = Phase::PreRoll;
    s.turn_number = 1;
    s.rolled_this_turn = false;
    world.state = Some(s);
}

#[given(expr = "a {int}-player game in Main phase")]
fn given_main_game(world: &mut CatanWorld, players: u8) {
    let mut s = CatanState::new(players, 42);
    s.phase = Phase::Main;
    s.turn_number = 1;
    s.rolled_this_turn = true;
    world.state = Some(s);
}

#[given(expr = "player 0 has {int} cards and player 1 has {int} cards")]
fn given_hand_sizes(world: &mut CatanWorld, n0: u8, n1: u8) {
    let s = world.s_mut();
    s.hands[0] = [n0, 0, 0, 0, 0];
    s.hands[1] = [0, n1, 0, 0, 0];
    s.bank[0] = 19 - n0;
    s.bank[1] = 19 - n1;
}

#[given(expr = "a 4-player game in Main phase with player 1 settled on a numbered resource hex")]
fn given_settled_numbered_hex(world: &mut CatanWorld) {
    let mut s = CatanState::new(4, 42);
    s.phase = Phase::Main;
    s.turn_number = 1;
    s.rolled_this_turn = true;
    let h = (0..NUM_HEXES)
        .find(|&h| h as u8 != s.robber_hex && s.terrain[h].resource().is_some() && s.number[h] != 7)
        .unwrap();
    let v = TOPO.hex_vertices[h][0];
    s.settlements[1] |= 1u64 << v;
    world.tracked_hex = h;
    world.tracked_vertex = v;
    world.state = Some(s);
}

#[given(expr = "player 0 has resources for a development card and the top deck card is {word}")]
fn given_dev_buy_setup(world: &mut CatanWorld, card_name: String) {
    let card = match card_name.as_str() {
        "Knight" => DevCard::Knight,
        "VictoryPoint" => DevCard::VictoryPoint,
        other => panic!("unexpected dev card {other}"),
    };
    let s = world.s_mut();
    s.hands[0] = COST_DEV_CARD;
    let top = (s.dev_deck_len - 1) as usize;
    s.dev_deck[top] = card;
}

#[given(expr = "player 0 holds a playable Knight card")]
fn given_playable_knight(world: &mut CatanWorld) {
    world.s_mut().dev_cards[0][DevCard::Knight.index()] = 1;
}

#[given(expr = "player 0 has 8 public Victory Points and 1 Victory Point dev card")]
fn given_9_vp(world: &mut CatanWorld) {
    let s = world.s_mut();
    // 4 cities = 8 public VP
    s.cities[0] = (1u64 << 0) | (1u64 << 2) | (1u64 << 4) | (1u64 << 6);
    s.dev_cards[0][DevCard::VictoryPoint.index()] = 1;
}

#[when(expr = "all players place their first setup settlement and road")]
fn when_all_round0_setup(world: &mut CatanWorld) {
    for _ in 0..4 {
        let s = *world.s();
        let settle = s.legal_actions()[0];
        let s = s.apply(settle).unwrap();
        let road = s.legal_actions()[0];
        world.state = Some(s.apply(road).unwrap());
    }
}

#[when(expr = "player 3 places their second setup settlement on a non-desert vertex and a road")]
fn when_p3_second_setup(world: &mut CatanWorld) {
    let s = *world.s();
    let act = s
        .legal_actions()
        .into_iter()
        .find(|&a| {
            let Action::PlaceSettlement(v) = a else {
                return false;
            };
            (0..TOPO.vertex_hex_len[v as usize] as usize).any(|i| {
                let h = TOPO.vertex_hexes[v as usize][i] as usize;
                s.terrain[h].resource().is_some()
            })
        })
        .unwrap();
    let s = s.apply(act).unwrap();
    let road = s.legal_actions()[0];
    world.state = Some(s.apply(road).unwrap());
}

#[when(expr = "player 0 places a setup settlement on vertex {int}")]
fn when_p0_setup_v(world: &mut CatanWorld, v: u8) {
    let next = world.s().apply(Action::PlaceSettlement(v)).unwrap();
    world.state = Some(next);
}

#[when(expr = "dice roll {int} occurs")]
fn when_roll(world: &mut CatanWorld, roll: u8) {
    world.s_mut().resolve_roll(roll);
}

#[when(expr = "player 0 discards")]
fn when_p0_discards(world: &mut CatanWorld) {
    let next = world.s().apply(Action::Discard).unwrap();
    world.state = Some(next);
}

#[when(expr = "the robber is moved onto that hex targeting player 1 who holds {int} cards")]
fn when_robber_moved_steal(world: &mut CatanWorld, cards: u8) {
    let h = world.tracked_hex as u8;
    let s = world.s_mut();
    s.hands[1] = [cards, 0, 0, 0, 0];
    s.bank[0] = 19 - cards;
    s.phase = Phase::MoveRobber;
    let next = s
        .apply(Action::MoveRobber {
            hex: h,
            victim: Some(1),
        })
        .unwrap();
    world.state = Some(next);
}

#[when(expr = "player 0 owns a continuous 6-road chain around the center hex")]
fn when_p0_6_road_chain(world: &mut CatanWorld) {
    let s = world.s_mut();
    let hv = TOPO.hex_vertices[18];
    for i in 0..6 {
        let e = edge_between(hv[i], hv[(i + 1) % 6]).unwrap();
        s.roads[0] |= 1u128 << e;
    }
    s.recompute_longest_road();
}

#[when(expr = "player 1 places settlements splitting player 0's loop into two 3-road segments")]
fn when_p1_splits_road(world: &mut CatanWorld) {
    let s = world.s_mut();
    let hv = TOPO.hex_vertices[18];
    s.settlements[1] |= (1u64 << hv[0]) | (1u64 << hv[3]);
    s.recompute_longest_road();
}

#[when(expr = "player 0 buys a development card")]
fn when_p0_buys_dev(world: &mut CatanWorld) {
    let next = world.s().apply(Action::BuyDevCard).unwrap();
    world.state = Some(next);
}

#[when(expr = "player 0 plays Knight and moves the robber")]
fn when_p0_plays_knight(world: &mut CatanWorld) {
    let s = world.s().apply(Action::PlayKnight).unwrap();
    let move_act = s.legal_actions()[0];
    world.state = Some(s.apply(move_act).unwrap());
}

#[when(expr = "player 0 has played 3 knights")]
fn when_p0_3_knights(world: &mut CatanWorld) {
    let s = world.s_mut();
    s.played_knights[0] = 2;
    s.dev_cards[0][DevCard::Knight.index()] = 1;
    let next = s.apply(Action::PlayKnight).unwrap();
    world.state = Some(next);
}

#[when(expr = "player 1 plays a 4th knight")]
fn when_p1_4th_knight(world: &mut CatanWorld) {
    let s = world.s_mut();
    s.phase = Phase::Main;
    s.current_player = 1;
    s.acting_player = 1;
    s.played_dev_this_turn = false;
    s.played_knights[1] = 3;
    s.dev_cards[1][DevCard::Knight.index()] = 1;
    let next = s.apply(Action::PlayKnight).unwrap();
    world.state = Some(next);
}

#[when(expr = "player 0 owns a settlement on a 2-to-1 Wood port")]
fn when_p0_wood_port(world: &mut CatanWorld) {
    let s = world.s_mut();
    let pid = (0..NUM_PORTS)
        .find(|&p| s.port_kinds[p] == PortKind::Resource2To1(Resource::Wood))
        .unwrap();
    let v = TOPO.port_vertices[pid][0];
    s.settlements[0] |= 1u64 << v;
}

#[then(expr = "the acting player is {int}")]
fn then_acting_player(world: &mut CatanWorld, p: u8) {
    assert_eq!(world.s().acting_player, p);
}

#[then(expr = "the phase is {string}")]
fn then_phase(world: &mut CatanWorld, expected: String) {
    let ok = match expected.as_str() {
        "SetupSettlement(1)" => matches!(world.s().phase, Phase::SetupSettlement { round: 1 }),
        "Discard" => matches!(world.s().phase, Phase::Discard { .. }),
        "MoveRobber" => world.s().phase == Phase::MoveRobber,
        "PreRoll" => world.s().phase == Phase::PreRoll,
        "Main" => world.s().phase == Phase::Main,
        other => panic!("unexpected phase string {other}"),
    };
    assert!(ok, "expected phase {expected}, got {:?}", world.s().phase);
}

#[then(expr = "player {int} has at least {int} resource card")]
fn then_at_least_cards(world: &mut CatanWorld, p: usize, min: u8) {
    assert!(world.s().hand_total(p) >= min);
}

#[then(expr = "all vertices adjacent to vertex {int} are not buildable")]
fn then_adj_not_buildable(world: &mut CatanWorld, v: usize) {
    let mut s = *world.s();
    s.phase = Phase::SetupSettlement { round: 0 };
    let mask = s.buildable_settlement_mask(0);
    assert_eq!(mask & TOPO.vertex_adj_mask[v], 0);
}

#[then(expr = "player {int} has {int} cards")]
fn then_exact_cards(world: &mut CatanWorld, p: usize, expected: u8) {
    assert_eq!(world.s().hand_total(p), expected);
}

#[then(expr = "rolling that hex's number yields 0 cards to player 1 from that hex")]
fn then_robber_blocks_roll(world: &mut CatanWorld) {
    let h = world.tracked_hex;
    let num = world.s().number[h];
    let before = world.s().hand_total(1);
    let mut s = *world.s();
    // Ensure no other hex adjacent to tracked_vertex shares `num` (verify tracked hex itself is blocked).
    for &other_h in TOPO.hexes_of(world.tracked_vertex as usize) {
        let other_h = other_h as usize;
        if other_h != h && s.number[other_h] == num {
            s.number[other_h] = 0;
        }
    }
    s.resolve_roll(num);
    assert_eq!(s.hand_total(1), before);
}

#[then(expr = "player {int} holds Longest Road with length {int}")]
fn then_holds_lr(world: &mut CatanWorld, p: u8, len: u8) {
    assert_eq!(world.s().longest_road_owner, Some(p));
    assert_eq!(world.s().longest_road_len, len);
}

#[then(expr = "nobody holds Longest Road")]
fn then_nobody_lr(world: &mut CatanWorld) {
    assert_eq!(world.s().longest_road_owner, None);
}

#[then(expr = "player 0 cannot play Knight this turn")]
fn then_cannot_play_knight(world: &mut CatanWorld) {
    assert!(!world.s().can_play_dev(0, DevCard::Knight));
}

#[then(expr = "player 0 has played {int} knight")]
fn then_played_knights(world: &mut CatanWorld, k: u8) {
    assert_eq!(world.s().played_knights[0], k);
}

#[then(expr = "player {int} holds Largest Army")]
fn then_holds_la(world: &mut CatanWorld, p: u8) {
    assert_eq!(world.s().largest_army_owner, Some(p));
}

#[then(expr = "player 0's maritime trade rate for {word} is {int}")]
fn then_trade_rate(world: &mut CatanWorld, res_name: String, expected: u8) {
    let res = match res_name.as_str() {
        "Wood" => Resource::Wood,
        "Brick" => Resource::Brick,
        "Sheep" => Resource::Sheep,
        "Wheat" => Resource::Wheat,
        "Ore" => Resource::Ore,
        other => panic!("unknown resource {other}"),
    };
    assert_eq!(world.s().trade_rate(0, res), expected);
}

#[then(expr = "player {int} is the winner")]
fn then_winner(world: &mut CatanWorld, p: u8) {
    assert_eq!(world.s().winner, Some(p));
}

fn main() {
    let features_path = format!("{}/tests/features", env!("CARGO_MANIFEST_DIR"));
    futures_executor::block_on(CatanWorld::run(features_path));
}
