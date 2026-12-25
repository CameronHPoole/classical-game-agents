# classical-game-agents

Pure Rust workspace for classical game-playing agents (starting with bitboard Chess, designed to add Catan next) with a shared simulation arena, unit/tactical/Cucumber BDD test suites, and Stockfish benchmarking.

## Workspace Layout

- `crates/sim`: Generic turn-based simulation environment (`SimGame`, `Agent`, `Arena`, head-to-head match runner, Elo estimation).
- `crates/chess`:
  - 64-bit bitboard representation, precomputed attack tables, Zobrist hashing, FEN I/O, and legal move generator (`perft`-verified).
  - Tapered PeSTO middlegame/endgame evaluation.
  - Iterative-deepening Negamax Alpha-Beta search with Quiescence Search, Transposition Table, and Move Ordering (TT/PV move, MVV-LVA captures, Killer moves, History heuristic).
  - `chess-uci`: Universal Chess Interface (UCI) engine binary.
  - `chess-arena`: CLI for `perft`, move-ordering ablation benchmarks, and head-to-head matches against Stockfish (or baseline agents).

## Quick Start

```bash
# Run all unit tests, perft suite, tactical tests, and Cucumber BDD specs
cargo test --workspace

# Run move-ordering ablation benchmark (release mode recommended)
cargo run --release --bin chess-arena -- bench --depth 5

# Run a 6-game match against Stockfish (Skill Level 0, alternating colors)
cargo run --release --bin chess-arena -- match --opponent stockfish --sf-skill 0 --games 6 --depth 5

# Run a match against Stockfish with UCI_Elo strength cap
cargo run --release --bin chess-arena -- match --opponent stockfish --sf-elo 1320 --games 6 --movetime-ms 100

# Run Criterion microbenchmarks
cargo bench -p chess
```
