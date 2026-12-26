//! Integration tests for Catan Expectiminimax AB move-ordering invariance,
//! Cognitive close-eval tie-breaker, ISMCTS determinization, and Arena tournaments.

use catan::agent::{CatanGame, ExpectiAbAgent, IsmctsAgent, RandomAgent, ValueAgent};
use catan::eval::EvaluatorKind;
use catan::search::{ExpectiConfig, ExpectiSearcher, IsmctsConfig};
use catan::state::{CatanState, Phase};
use sim::{Agent, Arena};

#[test]
fn expecti_ab_move_ordering_preserves_exact_score_and_cuts_nodes() {
    let mut state = CatanState::new(2, 17);
    // Advance past setup into Main phase with rich choices (build settlement, road, city, dev, trade).
    let mut r = RandomAgent::new(9);
    let game = CatanGame {
        num_players: 2,
        default_seed: 17,
    };
    while state.phase != Phase::PreRoll {
        let legal = state.legal_actions();
        let act = r.select_action(&game, &state, &legal, &[]);
        state = state.apply(act).unwrap();
    }
    state.phase = Phase::Main;
    state.rolled_this_turn = true;
    state.hands[0] = [2, 2, 2, 2, 3];
    state.hands[1] = [1, 1, 1, 1, 0];

    let unordered_cfg = ExpectiConfig {
        depth: 2,
        evaluator: EvaluatorKind::StaticDefault,
        use_move_ordering: false,
        use_tie_breaker: false,
        use_action_pruning: true,
        ..ExpectiConfig::default()
    };
    let ordered_cfg = ExpectiConfig {
        use_move_ordering: true,
        ..unordered_cfg.clone()
    };

    let mut s_plain = ExpectiSearcher::new(unordered_cfg);
    let mut s_ord = ExpectiSearcher::new(ordered_cfg);
    let r_plain = s_plain.search(&state, 0);
    let r_ord = s_ord.search(&state, 0);

    assert!(
        (r_plain.score - r_ord.score).abs() < 1e-3,
        "move ordering must preserve exact Expectiminimax score ({} vs {})",
        r_plain.score,
        r_ord.score
    );
    assert!(
        r_ord.stats.nodes <= r_plain.stats.nodes,
        "move ordering should not visit more nodes ({} vs {})",
        r_ord.stats.nodes,
        r_plain.stats.nodes
    );
}

#[test]
fn four_player_seat_rotated_tournament_completes_without_aborts() {
    let game = CatanGame {
        num_players: 4,
        default_seed: 101,
    };
    let mut a0 = ValueAgent::new("ValueFn", EvaluatorKind::StaticDefault);
    let mut a1 = RandomAgent::new(1);
    let mut a2 = RandomAgent::new(2);
    let mut a3 = RandomAgent::new(3);
    let mut refs: [&mut dyn Agent<CatanGame>; 4] = [&mut a0, &mut a1, &mut a2, &mut a3];

    let summary = Arena::play_multiplayer_tournament(&game, &mut refs, 4, 800, true, |b| {
        CatanState::new(4, 101 + b as u64 * 17)
    });
    assert_eq!(summary.aborted, 0);
    assert!(
        summary.wins[0] >= 2,
        "ValueAgent should win most games against 3x RandomAgent (got {}/4)",
        summary.wins[0]
    );
}

#[test]
fn cognitive_and_ismcts_play_legal_2p_game() {
    let game = CatanGame {
        num_players: 2,
        default_seed: 55,
    };
    let mut cog = ExpectiAbAgent::new(
        "Cognitive-d2",
        ExpectiConfig {
            depth: 2,
            evaluator: EvaluatorKind::CognitivePhaseAware,
            ..ExpectiConfig::default()
        },
    );
    let mut mcts = IsmctsAgent::new(
        "ISMCTS-30",
        IsmctsConfig {
            simulations: 30,
            rollout_plies: 16,
            seed: 55,
            ..IsmctsConfig::default()
        },
    );
    let mut refs: [&mut dyn Agent<CatanGame>; 2] = [&mut cog, &mut mcts];
    let summary = Arena::play_multiplayer_tournament(&game, &mut refs, 2, 600, true, |b| {
        CatanState::new(2, 55 + b as u64)
    });
    assert_eq!(summary.aborted, 0);
    assert!(cog.metrics().decisions > 0);
}
