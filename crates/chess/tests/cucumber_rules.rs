//! Cucumber BDD test harness executing `tests/features/chess_rules.feature`.

use chess::agent::{ChessGame, ChessState};
use chess::types::{Color, Piece, Square};
use cucumber::{given, then, when, World};
use sim::{GameOutcome, SimGame};

#[derive(Debug, Default, World)]
pub struct ChessWorld {
    state: Option<ChessState>,
}

impl ChessWorld {
    fn state(&self) -> &ChessState {
        self.state.as_ref().expect("position must be initialized")
    }
}

fn parse_color(s: &str) -> Color {
    match s.to_ascii_lowercase().as_str() {
        "white" => Color::White,
        "black" => Color::Black,
        other => panic!("unknown color '{other}'"),
    }
}

fn parse_piece(s: &str) -> Piece {
    match s.to_ascii_lowercase().as_str() {
        "pawn" => Piece::Pawn,
        "knight" => Piece::Knight,
        "bishop" => Piece::Bishop,
        "rook" => Piece::Rook,
        "queen" => Piece::Queen,
        "king" => Piece::King,
        other => panic!("unknown piece '{other}'"),
    }
}

#[given(expr = "the starting position")]
fn given_startpos(world: &mut ChessWorld) {
    world.state = Some(ChessState::startpos());
}

#[given(expr = "the position {string}")]
fn given_position(world: &mut ChessWorld, fen: String) {
    world.state = Some(ChessState::from_fen(&fen).expect("valid FEN"));
}

#[when(expr = "the move {string} is played")]
fn when_move_played(world: &mut ChessWorld, uci: String) {
    let state = world.state().clone();
    let mv = state
        .board
        .parse_uci_move(&uci)
        .expect("move should be legal");
    let next = ChessGame
        .apply_action(&state, &mv)
        .expect("apply_action should succeed");
    world.state = Some(next);
}

#[when(expr = "the moves {string} are played")]
fn when_moves_played(world: &mut ChessWorld, line: String) {
    let mut state = world.state().clone();
    for uci in line.split_whitespace() {
        let mv = state
            .board
            .parse_uci_move(uci)
            .expect("move should be legal");
        state = ChessGame
            .apply_action(&state, &mv)
            .expect("apply_action should succeed");
    }
    world.state = Some(state);
}

#[then(expr = "square {string} contains a {word} {string}")]
fn then_square_contains(world: &mut ChessWorld, sq: String, color: String, piece: String) {
    let square = Square::from_algebraic(&sq).expect("valid square");
    let expected = Some((parse_color(&color), parse_piece(&piece)));
    assert_eq!(world.state().board.piece_on(square), expected);
}

#[then(expr = "square {string} is empty")]
fn then_square_empty(world: &mut ChessWorld, sq: String) {
    let square = Square::from_algebraic(&sq).expect("valid square");
    assert_eq!(world.state().board.piece_on(square), None);
}

#[then(expr = "castling rights are {string}")]
fn then_castling_rights(world: &mut ChessWorld, expected: String) {
    assert_eq!(
        world.state().board.castle_rights().to_fen_string(),
        expected
    );
}

#[then(expr = "the move {string} is legal")]
fn then_move_legal(world: &mut ChessWorld, uci: String) {
    assert!(
        world.state().board.parse_uci_move(&uci).is_ok(),
        "expected {uci} to be legal"
    );
}

#[then(expr = "the move {string} is illegal")]
fn then_move_illegal(world: &mut ChessWorld, uci: String) {
    assert!(
        world.state().board.parse_uci_move(&uci).is_err(),
        "expected {uci} to be illegal"
    );
}

#[then(expr = "the game outcome is draw {string}")]
fn then_outcome_draw(world: &mut ChessWorld, reason: String) {
    let out = ChessGame.outcome(world.state());
    assert_eq!(out, Some(GameOutcome::Draw(reason)));
}

#[then(expr = "the game outcome is a win for {string}")]
fn then_outcome_win(world: &mut ChessWorld, color: String) {
    let seat = parse_color(&color).index();
    let out = ChessGame.outcome(world.state());
    assert_eq!(out, Some(GameOutcome::Winner(seat)));
}

fn main() {
    let features_path = format!("{}/tests/features", env!("CARGO_MANIFEST_DIR"));
    futures::executor::block_on(ChessWorld::run(features_path));
}
