//! Tactical search tests, move-ordering invariance checks, UCI loop tests,
//! and sim Arena smoke tests.

use std::io::Cursor;

use chess::agent::{AlphaBetaAgent, ChessGame, RandomAgent};
use chess::board::Board;
use chess::search::{SearchConfig, Searcher, MATE_THRESHOLD};
use chess::uci::run_uci_loop;
use sim::{Arena, GameOutcome, MatchConfig};

fn solve(fen: &str, depth: u8) -> (String, i32) {
    let board = Board::from_fen(fen).unwrap();
    let cfg = SearchConfig {
        max_depth: depth,
        ..SearchConfig::default()
    };
    let mut searcher = Searcher::new(cfg);
    let res = searcher.search(&board, &[board.hash()], |_, _, _, _| {});
    (res.best_move.to_uci(), res.score)
}

#[test]
fn finds_back_rank_mate_in_1() {
    // White Rd1 -> d8# is immediate checkmate.
    let (mv, score) = solve("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 3);
    assert_eq!(mv, "d1d8");
    assert!(score > MATE_THRESHOLD, "expected mate score, got {score}");
}

#[test]
fn finds_queen_mate_in_1() {
    // White Qg6 -> g7# (protected by king on f6).
    let (mv, score) = solve("7k/8/5KQ1/8/8/8/8/8 w - - 0 1", 3);
    assert_eq!(mv, "g6g7");
    assert!(score > MATE_THRESHOLD, "expected mate score, got {score}");
}

#[test]
fn finds_mate_in_2() {
    // Classic forced mate in 2: 1. Qxh7+ Kxh7 2. Rh5# (or Rh4#).
    // Position: White Qf5, Rh1, Kg1; Black Kg8, pawns g7, h6; White plays Qf5->h7+ or similar.
    // Verified puzzle: White Kh1, Qd7, Re1; Black Kg8, pawns f7, g7, h7, rook a8:
    // 1. Re8+ Rxe8 2. Qxe8#
    let fen = "r5k1/3Q1ppp/8/8/8/8/8/4R2K w - - 0 1";
    let (mv, score) = solve(fen, 4);
    assert_eq!(mv, "e1e8", "expected 1. Re8+ mate in 2, got {mv}");
    assert!(score > MATE_THRESHOLD, "expected mate score, got {score}");
}

#[test]
fn captures_hanging_queen() {
    // White bishop on b3 attacks undefended Black queen on d5 (with pawns so K+B isn't drawn).
    let fen = "4k3/ppp5/8/3q4/8/1B6/PPP5/4K3 w - - 0 1";
    let (mv, score) = solve(fen, 3);
    assert_eq!(mv, "b3d5");
    assert!(
        score > 300,
        "expected winning evaluation after winning queen, got {score}"
    );
}

#[test]
fn move_ordering_preserves_exact_alpha_beta_score_and_cuts_nodes() {
    // Without TT or qsearch, fixed-depth alpha-beta with move ordering MUST return
    // the exact same minimax score while searching strictly fewer nodes.
    let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    let board = Board::from_fen(fen).unwrap();

    let plain_cfg = SearchConfig {
        max_depth: 3,
        time_limit: None,
        tt_size_mb: 1,
        use_move_ordering: false,
        use_quiescence: false,
        use_tt: false,
        use_pruning: false,
    };
    let ordered_cfg = SearchConfig {
        use_move_ordering: true,
        ..plain_cfg.clone()
    };

    let mut plain = Searcher::new(plain_cfg);
    let mut ordered = Searcher::new(ordered_cfg);

    let r_plain = plain.search(&board, &[board.hash()], |_, _, _, _| {});
    let r_ordered = ordered.search(&board, &[board.hash()], |_, _, _, _| {});

    assert_eq!(
        r_plain.score, r_ordered.score,
        "move ordering must not alter exact alpha-beta score"
    );
    assert!(
        r_ordered.stats.total_nodes() < r_plain.stats.total_nodes(),
        "expected move ordering to visit fewer nodes ({} vs {})",
        r_ordered.stats.total_nodes(),
        r_plain.stats.total_nodes()
    );
}

#[test]
fn uci_protocol_handles_handshake_and_mate_search() {
    let input = "\
uci
isready
ucinewgame
position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1
go depth 2
quit
";
    let mut output = Vec::new();
    run_uci_loop(Cursor::new(input), &mut output).unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains("uciok"));
    assert!(text.contains("readyok"));
    assert!(text.contains("bestmove d1d8"));
}

#[test]
fn sim_arena_alpha_beta_beats_random_agent() {
    let mut ab = AlphaBetaAgent::new(
        "AB-d2",
        SearchConfig {
            max_depth: 2,
            ..SearchConfig::default()
        },
    );
    let mut rnd = RandomAgent::new(7);
    let cfg = MatchConfig {
        max_plies: 160,
        num_games: 2,
        swap_seats: true,
    };

    let summary = Arena::play_head_to_head(&ChessGame, &mut ab, &mut rnd, &cfg, &[]);
    assert_eq!(summary.aborted, 0);
    assert_eq!(
        summary.b_wins, 0,
        "RandomAgent should not beat depth-2 AlphaBeta"
    );
    for (_, report) in &summary.games {
        assert!(!matches!(report.outcome, GameOutcome::Aborted(_)));
    }
}
