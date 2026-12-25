//! CLI simulation arena and benchmark runner for `chess`.

use std::time::{Duration, Instant};

use chess::agent::{
    standard_openings, AlphaBetaAgent, ChessGame, ExternalUciAgent, RandomAgent, UciGoLimit,
};
use chess::board::{Board, STARTPOS_FEN};
use chess::movegen::perft;
use chess::search::{SearchConfig, Searcher};
use clap::{Parser, Subcommand, ValueEnum};
use sim::{Agent, Arena, MatchConfig};

#[derive(Parser)]
#[command(
    name = "chess-arena",
    about = "Bitboard chess simulation arena, ablation benchmarks, and Stockfish match runner"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum OpponentKind {
    Stockfish,
    Random,
    Unordered,
    #[value(name = "self")]
    SelfPlay,
}

#[derive(Subcommand)]
enum Commands {
    /// Run perft node count & throughput test on a FEN position.
    Perft {
        #[arg(long, default_value = STARTPOS_FEN)]
        fen: String,
        #[arg(long, default_value_t = 5)]
        depth: u32,
    },

    /// Benchmark alpha-beta search with vs. without move ordering, TT, and quiescence.
    Bench {
        #[arg(long, default_value_t = 5)]
        depth: u8,
    },

    /// Run a head-to-head match via the simulation arena (e.g. against Stockfish).
    Match {
        /// Opponent engine to play against.
        #[arg(long, value_enum, default_value_t = OpponentKind::Stockfish)]
        opponent: OpponentKind,

        /// Number of games to play (alternating White/Black each game).
        #[arg(long, default_value_t = 6)]
        games: usize,

        /// Our engine search depth (ignored if --movetime-ms is set without a cap).
        #[arg(long, default_value_t = 5)]
        depth: u8,

        /// Optional per-move time limit (ms) for our engine.
        #[arg(long)]
        movetime_ms: Option<u64>,

        /// Path to Stockfish (or any external UCI binary).
        #[arg(long, default_value = "/usr/games/stockfish")]
        sf_path: String,

        /// Stockfish Skill Level (0..20). Used when --sf-elo is not set.
        #[arg(long, default_value_t = 0)]
        sf_skill: u8,

        /// Optional Stockfish UCI_Elo (1320..3190); sets UCI_LimitStrength=true.
        #[arg(long)]
        sf_elo: Option<u16>,

        /// Stockfish fixed search depth (overrides --sf-movetime-ms if set).
        #[arg(long)]
        sf_depth: Option<u8>,

        /// Stockfish per-move time in ms (default 50ms when --sf-depth is unset).
        #[arg(long, default_value_t = 50)]
        sf_movetime_ms: u64,

        /// Disable opening book and play every game from startpos.
        #[arg(long, default_value_t = false)]
        no_openings: bool,

        /// Maximum plies per game before adjudicating a draw.
        #[arg(long, default_value_t = 250)]
        max_plies: usize,

        /// Optional minimum score rate (0.0..=1.0) required for Agent A; exits non-zero if below.
        #[arg(long)]
        min_score: Option<f64>,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Perft { fen, depth } => run_perft(&fen, depth),
        Commands::Bench { depth } => run_bench(depth),
        Commands::Match {
            opponent,
            games,
            depth,
            movetime_ms,
            sf_path,
            sf_skill,
            sf_elo,
            sf_depth,
            sf_movetime_ms,
            no_openings,
            max_plies,
            min_score,
        } => run_match(
            opponent,
            games,
            depth,
            movetime_ms,
            &sf_path,
            sf_skill,
            sf_elo,
            sf_depth,
            sf_movetime_ms,
            no_openings,
            max_plies,
            min_score,
        ),
    }
}

fn run_perft(fen: &str, depth: u32) {
    let board = Board::from_fen(fen).expect("invalid FEN");
    let t0 = Instant::now();
    let nodes = perft(&board, depth);
    let elapsed = t0.elapsed();
    let nps = (nodes as f64 / elapsed.as_secs_f64().max(1e-9)) as u64;
    println!("FEN:   {fen}");
    println!("Depth: {depth}");
    println!("Nodes: {nodes}");
    println!("Time:  {:.2?} ({nps} nps)", elapsed);
}

fn run_bench(depth: u8) {
    let positions = [
        ("Startpos", STARTPOS_FEN),
        (
            "Kiwipete",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ),
        (
            "Tactical",
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
        ),
        ("Endgame", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
    ];

    let configs: Vec<(&str, SearchConfig)> = vec![
        (
            "AB (no ordering, no TT, no QS)",
            SearchConfig {
                max_depth: depth,
                time_limit: None,
                tt_size_mb: 1,
                use_move_ordering: false,
                use_quiescence: false,
                use_tt: false,
            },
        ),
        (
            "AB + Move Ordering (no TT, no QS)",
            SearchConfig {
                max_depth: depth,
                time_limit: None,
                tt_size_mb: 1,
                use_move_ordering: true,
                use_quiescence: false,
                use_tt: false,
            },
        ),
        (
            "AB + Move Ordering + TT (no QS)",
            SearchConfig {
                max_depth: depth,
                time_limit: None,
                tt_size_mb: 16,
                use_move_ordering: true,
                use_quiescence: false,
                use_tt: true,
            },
        ),
        (
            "Full Engine (AB + Ordering + TT + QS)",
            SearchConfig {
                max_depth: depth,
                time_limit: None,
                tt_size_mb: 16,
                use_move_ordering: true,
                use_quiescence: true,
                use_tt: true,
            },
        ),
    ];

    println!("=== Alpha-Beta & Move Ordering Ablation Benchmark (depth {depth}) ===\n");
    println!(
        "{:<38} {:>12} {:>10} {:>10} {:>11} {:>9}",
        "Configuration", "Total Nodes", "Time (ms)", "NPS", "1st-Cutoff", "vs Plain"
    );
    println!("{}", "-".repeat(96));

    let mut baseline_nodes = 0u64;

    for (label, cfg) in configs {
        let mut total_nodes = 0u64;
        let mut total_cutoffs = 0u64;
        let mut total_first = 0u64;
        let t0 = Instant::now();

        for (_, fen) in &positions {
            let board = Board::from_fen(fen).unwrap();
            let mut searcher = Searcher::new(cfg.clone());
            let res = searcher.search(&board, &[board.hash()], |_, _, _, _| {});
            total_nodes += res.stats.total_nodes();
            total_cutoffs += res.stats.beta_cutoffs;
            total_first += res.stats.first_move_cutoffs;
        }

        let elapsed = t0.elapsed();
        let nps = (total_nodes as f64 / elapsed.as_secs_f64().max(1e-9)) as u64;
        let cutoff_pct = if total_cutoffs == 0 {
            0.0
        } else {
            100.0 * total_first as f64 / total_cutoffs as f64
        };

        if baseline_nodes == 0 {
            baseline_nodes = total_nodes.max(1);
        }
        let ratio = baseline_nodes as f64 / total_nodes.max(1) as f64;

        println!(
            "{:<38} {:>12} {:>10.1} {:>10} {:>10.1}% {:>8.2}x",
            label,
            total_nodes,
            elapsed.as_secs_f64() * 1000.0,
            nps,
            cutoff_pct,
            ratio
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_match(
    opponent: OpponentKind,
    games: usize,
    depth: u8,
    movetime_ms: Option<u64>,
    sf_path: &str,
    sf_skill: u8,
    sf_elo: Option<u16>,
    sf_depth: Option<u8>,
    sf_movetime_ms: u64,
    no_openings: bool,
    max_plies: usize,
    min_score: Option<f64>,
) {
    let our_cfg = SearchConfig {
        max_depth: if movetime_ms.is_some() {
            depth.max(6)
        } else {
            depth
        },
        time_limit: movetime_ms.map(Duration::from_millis),
        tt_size_mb: 16,
        use_move_ordering: true,
        use_quiescence: true,
        use_tt: true,
    };

    let our_name = match movetime_ms {
        Some(ms) => format!("ClassicalChess(d<={depth},{ms}ms)"),
        None => format!("ClassicalChess(d={depth})"),
    };
    let mut our_agent = AlphaBetaAgent::new(our_name, our_cfg.clone());

    let mut opp_agent: Box<dyn Agent<ChessGame>> = match opponent {
        OpponentKind::Stockfish => {
            let mut opts: Vec<(&str, String)> =
                vec![("Threads", "1".to_string()), ("Hash", "16".to_string())];
            let label = if let Some(elo) = sf_elo {
                opts.push(("UCI_LimitStrength", "true".to_string()));
                opts.push(("UCI_Elo", elo.to_string()));
                format!("Stockfish(Elo={elo})")
            } else {
                opts.push(("Skill Level", sf_skill.to_string()));
                format!("Stockfish(Skill={sf_skill})")
            };
            let limit = match sf_depth {
                Some(d) => UciGoLimit::Depth(d),
                None => UciGoLimit::MoveTime(Duration::from_millis(sf_movetime_ms)),
            };
            Box::new(
                ExternalUciAgent::spawn(label, sf_path, &opts, limit)
                    .expect("failed to launch Stockfish"),
            )
        }
        OpponentKind::Random => Box::new(RandomAgent::new(42)),
        OpponentKind::Unordered => {
            let mut cfg = our_cfg.clone();
            cfg.use_move_ordering = false;
            cfg.use_tt = false;
            cfg.use_quiescence = false;
            cfg.max_depth = depth.min(4);
            Box::new(AlphaBetaAgent::new(
                format!("PlainAB(d={})", cfg.max_depth),
                cfg,
            ))
        }
        OpponentKind::SelfPlay => {
            let mut cfg = our_cfg.clone();
            cfg.max_depth = depth.saturating_sub(1).max(1);
            Box::new(AlphaBetaAgent::new(
                format!("ClassicalChess(d={})", cfg.max_depth),
                cfg,
            ))
        }
    };

    let openings = if no_openings {
        Vec::new()
    } else {
        standard_openings()
    };

    let match_cfg = MatchConfig {
        max_plies,
        num_games: games,
        swap_seats: true,
    };

    println!(
        "Running {} games: {} vs {} ...",
        games,
        our_agent.name(),
        opp_agent.name()
    );

    let game = ChessGame;
    let summary = Arena::play_head_to_head(
        &game,
        &mut our_agent,
        opp_agent.as_mut(),
        &match_cfg,
        &openings,
    );

    println!("\n=== Match Summary ===");
    println!("Agent A: {}", summary.agent_a);
    println!("Agent B: {}", summary.agent_b);
    println!(
        "Result:  +{} -{} ={} (aborted: {})",
        summary.a_wins, summary.b_wins, summary.draws, summary.aborted
    );
    println!(
        "A Wins:  {} as White, {} as Black",
        summary.a_wins_as_seat0, summary.a_wins_as_seat1
    );
    if let Some(elo) = summary.elo_estimate() {
        println!(
            "Score:   {:.1}% | Est. Elo diff: {:+.1} (95% CI [{:+.1}, {:+.1}])",
            elo.score_rate * 100.0,
            elo.elo_diff,
            elo.lower_95,
            elo.upper_95
        );
    }
    println!(
        "Avg len: {:.1} plies | Time A: {:.2?}, Time B: {:.2?}",
        summary.avg_plies(),
        summary.a_total_time,
        summary.b_total_time
    );

    let m = our_agent.metrics();
    println!(
        "Engine:  {:.0} avg nodes/move | avg depth {:.2} | 1st-move beta cutoff {:.1}%",
        m.avg_nodes_per_move(),
        m.avg_depth(),
        m.first_move_cutoff_rate() * 100.0
    );

    println!("\nPer-game log:");
    for (idx, (a_seat, report)) in summary.games.iter().enumerate() {
        let color = if *a_seat == 0 { "White" } else { "Black" };
        println!(
            "  Game {:>2} (A={:<5}): {:>3} plies -> {:?}",
            idx + 1,
            color,
            report.plies.len(),
            report.outcome
        );
    }

    if summary.aborted > 0 {
        eprintln!(
            "FAIL: {} game(s) aborted due to illegal move or engine error",
            summary.aborted
        );
        std::process::exit(1);
    }

    if let Some(threshold) = min_score {
        let actual = summary.elo_estimate().map(|e| e.score_rate).unwrap_or(0.0);
        if actual + 1e-9 < threshold {
            eprintln!(
                "FAIL: score rate {:.1}% is below required --min-score {:.1}%",
                actual * 100.0,
                threshold * 100.0
            );
            std::process::exit(1);
        }
    }
}
