//! Zero-dependency CLI for `perft`, alpha-beta ablation benchmarks, and Stockfish matches.

use std::env;
use std::process;
use std::time::{Duration, Instant};

use chess::agent::{
    standard_openings, AlphaBetaAgent, ChessGame, ExternalUciAgent, RandomAgent, UciGoLimit,
};
use chess::board::{Board, STARTPOS_FEN};
use chess::movegen::perft;
use chess::search::{SearchConfig, Searcher};
use sim::{Agent, Arena, MatchConfig};

fn usage() -> ! {
    eprintln!(
        "Usage: chess-arena <perft|bench|match> [options]\n\
         \n\
         perft: --fen <FEN> --depth <N>\n\
         bench: --depth <N>\n\
         match: --opponent <stockfish|random|unordered|self> --games <N> --depth <N>\n\
                [--movetime-ms <MS>] [--sf-path <PATH>] [--sf-skill <0..20>]\n\
                [--sf-elo <1320..3190>] [--sf-depth <N>] [--sf-movetime-ms <MS>]\n\
                [--no-openings] [--max-plies <N>] [--min-score <0.0..1.0>]"
    );
    process::exit(2);
}

fn next_val<T: std::str::FromStr>(args: &[String], i: &mut usize, flag: &str) -> T {
    *i += 1;
    args.get(*i)
        .and_then(|s| s.parse::<T>().ok())
        .unwrap_or_else(|| {
            eprintln!("invalid or missing value for {flag}");
            process::exit(2);
        })
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("perft") => {
            let (mut fen, mut depth) = (STARTPOS_FEN.to_string(), 5u32);
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--fen" => fen = next_val(&args, &mut i, "--fen"),
                    "--depth" => depth = next_val(&args, &mut i, "--depth"),
                    _ => usage(),
                }
                i += 1;
            }
            let board = Board::from_fen(&fen).expect("invalid FEN");
            let t0 = Instant::now();
            let nodes = perft(&board, depth);
            let elapsed = t0.elapsed();
            let nps = (nodes as f64 / elapsed.as_secs_f64().max(1e-9)) as u64;
            println!(
                "FEN:   {fen}\nDepth: {depth}\nNodes: {nodes}\nTime:  {elapsed:.2?} ({nps} nps)"
            );
        }
        Some("bench") => {
            let mut depth = 5u8;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--depth" => depth = next_val(&args, &mut i, "--depth"),
                    _ => usage(),
                }
                i += 1;
            }
            run_bench(depth);
        }
        Some("match") => run_match(&args[1..]),
        _ => usage(),
    }
}

fn run_bench(depth: u8) {
    let positions = [
        STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ];
    let configs = [
        (
            "Plain AB (no ordering/TT/pruning/QS)",
            SearchConfig {
                max_depth: depth,
                tt_size_mb: 1,
                use_move_ordering: false,
                use_quiescence: false,
                use_tt: false,
                use_pruning: false,
                time_limit: None,
            },
        ),
        (
            "AB + Move Ordering",
            SearchConfig {
                max_depth: depth,
                tt_size_mb: 1,
                use_move_ordering: true,
                use_quiescence: false,
                use_tt: false,
                use_pruning: false,
                time_limit: None,
            },
        ),
        (
            "AB + Ordering + TT",
            SearchConfig {
                max_depth: depth,
                tt_size_mb: 16,
                use_move_ordering: true,
                use_quiescence: false,
                use_tt: true,
                use_pruning: false,
                time_limit: None,
            },
        ),
        (
            "AB + Ordering + TT + PVS/NMP/LMR",
            SearchConfig {
                max_depth: depth,
                tt_size_mb: 16,
                use_move_ordering: true,
                use_quiescence: false,
                use_tt: true,
                use_pruning: true,
                time_limit: None,
            },
        ),
        (
            "Full Engine (+ Delta Quiescence)",
            SearchConfig {
                max_depth: depth,
                tt_size_mb: 16,
                use_move_ordering: true,
                use_quiescence: true,
                use_tt: true,
                use_pruning: true,
                time_limit: None,
            },
        ),
    ];

    println!("=== Alpha-Beta & Move Ordering Ablation Benchmark (depth {depth}) ===\n");
    println!(
        "{:<38} {:>11} {:>10} {:>10} {:>11} {:>9}",
        "Configuration", "Total Nodes", "Time (ms)", "NPS", "1st-Cutoff", "vs Plain"
    );
    println!("{}", "-".repeat(95));

    let mut baseline = 0u64;
    for (label, cfg) in configs {
        let (mut nodes, mut cutoffs, mut first) = (0u64, 0u64, 0u64);
        let t0 = Instant::now();
        for fen in positions {
            let b = Board::from_fen(fen).unwrap();
            let mut s = Searcher::new(cfg.clone());
            let r = s.search(&b, &[b.hash()], |_, _, _, _| {});
            nodes += r.stats.total_nodes();
            cutoffs += r.stats.beta_cutoffs;
            first += r.stats.first_move_cutoffs;
        }
        let elapsed = t0.elapsed();
        let nps = (nodes as f64 / elapsed.as_secs_f64().max(1e-9)) as u64;
        let pct = if cutoffs == 0 {
            0.0
        } else {
            100.0 * first as f64 / cutoffs as f64
        };
        if baseline == 0 {
            baseline = nodes.max(1);
        }
        println!(
            "{:<38} {:>11} {:>10.1} {:>10} {:>10.1}% {:>8.2}x",
            label,
            nodes,
            elapsed.as_secs_f64() * 1000.0,
            nps,
            pct,
            baseline as f64 / nodes.max(1) as f64
        );
    }
}

fn run_match(args: &[String]) {
    let mut opponent = "stockfish".to_string();
    let mut games = 6usize;
    let mut depth = 5u8;
    let mut movetime_ms: Option<u64> = None;
    let mut sf_path = "/usr/games/stockfish".to_string();
    let mut sf_skill = 0u8;
    let mut sf_elo: Option<u16> = None;
    let mut sf_depth: Option<u8> = None;
    let mut sf_movetime_ms = 50u64;
    let mut no_openings = false;
    let mut max_plies = 250usize;
    let mut min_score: Option<f64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--opponent" => opponent = next_val(args, &mut i, "--opponent"),
            "--games" => games = next_val(args, &mut i, "--games"),
            "--depth" => depth = next_val(args, &mut i, "--depth"),
            "--movetime-ms" => movetime_ms = Some(next_val(args, &mut i, "--movetime-ms")),
            "--sf-path" => sf_path = next_val(args, &mut i, "--sf-path"),
            "--sf-skill" => sf_skill = next_val(args, &mut i, "--sf-skill"),
            "--sf-elo" => sf_elo = Some(next_val(args, &mut i, "--sf-elo")),
            "--sf-depth" => sf_depth = Some(next_val(args, &mut i, "--sf-depth")),
            "--sf-movetime-ms" => sf_movetime_ms = next_val(args, &mut i, "--sf-movetime-ms"),
            "--no-openings" => no_openings = true,
            "--max-plies" => max_plies = next_val(args, &mut i, "--max-plies"),
            "--min-score" => min_score = Some(next_val(args, &mut i, "--min-score")),
            _ => usage(),
        }
        i += 1;
    }

    let our_cfg = SearchConfig {
        max_depth: if movetime_ms.is_some() {
            depth.max(8)
        } else {
            depth
        },
        time_limit: movetime_ms.map(Duration::from_millis),
        ..SearchConfig::default()
    };
    let our_name = match movetime_ms {
        Some(ms) => format!("ClassicalChess(d<={depth},{ms}ms)"),
        None => format!("ClassicalChess(d={depth})"),
    };
    let mut our_agent = AlphaBetaAgent::new(our_name, our_cfg.clone());

    let mut opp_agent: Box<dyn Agent<ChessGame>> = match opponent.as_str() {
        "stockfish" => {
            let mut opts = vec![("Threads", "1".to_string()), ("Hash", "16".to_string())];
            let label = if let Some(elo) = sf_elo {
                opts.push(("UCI_LimitStrength", "true".into()));
                opts.push(("UCI_Elo", elo.to_string()));
                format!("Stockfish(Elo={elo})")
            } else {
                opts.push(("Skill Level", sf_skill.to_string()));
                format!("Stockfish(Skill={sf_skill})")
            };
            let limit = sf_depth.map_or(
                UciGoLimit::MoveTime(Duration::from_millis(sf_movetime_ms)),
                UciGoLimit::Depth,
            );
            Box::new(
                ExternalUciAgent::spawn(label, &sf_path, &opts, limit)
                    .expect("failed to launch Stockfish"),
            )
        }
        "random" => Box::new(RandomAgent::new(42)),
        "unordered" => Box::new(AlphaBetaAgent::new(
            format!("PlainAB(d={})", depth.min(4)),
            SearchConfig {
                max_depth: depth.min(4),
                use_move_ordering: false,
                use_tt: false,
                use_quiescence: false,
                use_pruning: false,
                ..our_cfg.clone()
            },
        )),
        "self" => Box::new(AlphaBetaAgent::new(
            format!("ClassicalChess(d={})", depth.saturating_sub(1).max(1)),
            SearchConfig {
                max_depth: depth.saturating_sub(1).max(1),
                ..our_cfg.clone()
            },
        )),
        _ => usage(),
    };

    let openings = if no_openings {
        Vec::new()
    } else {
        standard_openings()
    };
    let cfg = MatchConfig {
        max_plies,
        num_games: games,
        swap_seats: true,
    };
    println!(
        "Running {games} games: {} vs {} ...",
        our_agent.name(),
        opp_agent.name()
    );

    let summary = Arena::play_head_to_head(
        &ChessGame,
        &mut our_agent,
        opp_agent.as_mut(),
        &cfg,
        &openings,
    );
    println!("\n=== Match Summary ===");
    println!("Agent A: {}\nAgent B: {}", summary.agent_a, summary.agent_b);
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
            report.plies,
            report.outcome
        );
    }

    if summary.aborted > 0 {
        eprintln!("FAIL: {} game(s) aborted", summary.aborted);
        process::exit(1);
    }
    if let Some(threshold) = min_score {
        let actual = summary.elo_estimate().map_or(0.0, |e| e.score_rate);
        if actual + 1e-9 < threshold {
            eprintln!(
                "FAIL: score {:.1}% < --min-score {:.1}%",
                actual * 100.0,
                threshold * 100.0
            );
            process::exit(1);
        }
    }
}
