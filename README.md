# classical-game-agents

Pure-Rust, zero-runtime-dependency workspace for classical game-playing agents (**Chess** and **Settlers of Catan**) with a shared simulation arena, unit/tactical/Cucumber BDD test suites, Criterion microbenchmarks, and CI strength gates.

## Workspace Layout

- `crates/sim`: Generic turn-based simulation environment (`SimGame`, `Agent`, `Arena`, seat-rotated multi-player tournaments, Elo confidence intervals, deterministic `SplitMix64` RNG).
- `crates/chess`:
  - 64-bit bitboard representation, precomputed attack tables, Zobrist hashing, FEN I/O, and `perft`-verified legal move generator.
  - O(1) incremental tapered PeSTO evaluation.
  - Iterative-deepening Negamax Alpha-Beta with lazy pseudo-legal movegen, PVS, Null-Move Pruning, LMR, delta-pruned quiescence search, 16-byte depth-preferred TT, and move ordering (TT/PV, MVV-LVA, killers, history).
  - `chess-uci` (UCI protocol server) and `chess-arena` (perft, ablation benchmarks, Stockfish match runner).
- `crates/catan`:
  - Compile-time 19-hex / 54-vertex / 72-edge / 9-port spiral board topology (no adjacent red `6`/`8` pips), compact `Copy` bitset `CatanState`, exact Longest Road DFS (handling loops and opponent road splits), exact `expand_spectrum` chance nodes, and fair `PlayerObservation` determinization.
  - 13-feature Catanatron evaluation (`DEFAULT_WEIGHTS`, `CONTENDER_WEIGHTS`) + SOAR/Thagard **phase-aware `CognitiveAgent`** (`EARLY` / `MID` / `LATE` / `THREAT` Theory-of-Mind goal stack) with phase-aware move ordering and rules-based close-eval tie-breaking.
  - Agents: `RandomAgent`, `ValueAgent`, `AlphaBetaAgent`, `CognitiveAgent`, and `IsmctsAgent` (fair imperfect-information MCTS).
  - `catan-arena`: rollout & Expectiminimax AB ablation benchmarks and seat-rotated 2P–4P matches.

## Quick Start

```bash
# Run all unit tests, perft suites, tactical/agent tests, and Cucumber BDD specs (Chess + Catan)
cargo test --workspace

# Chess: move-ordering ablation & Stockfish 1500 Elo match
cargo run --release --bin chess-arena -- bench --depth 5
cargo run --release --bin chess-arena -- match --opponent stockfish --sf-elo 1500 --games 6 --depth 6

# Catan: rollout/ExpectiAB ablation & seat-rotated matches
cargo run --release --bin catan-arena -- bench --depth 3
cargo run --release --bin catan-arena -- match --agent cognitive --opponents ab --players 2 --games 20 --depth 2
cargo run --release --bin catan-arena -- match --agent cognitive --opponents random --players 4 --games 16 --depth 2
cargo run --release --bin catan-arena -- match --agent ismcts --opponents random --players 4 --games 8 --sims 80

# Run Criterion microbenchmarks
cargo bench --workspace
```
