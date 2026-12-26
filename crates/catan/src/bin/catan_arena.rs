//! Zero-dependency CLI for Catan rollout/search ablations and seat-rotated
//! multi-player matches (`CognitiveAgent`, `AlphaBetaAgent`, `ValueAgent`, `IsmctsAgent`, `RandomAgent`).

use std::env;
use std::process;
use std::time::Instant;

use catan::agent::{CatanGame, ExpectiAbAgent, IsmctsAgent, RandomAgent, ValueAgent};
use catan::eval::EvaluatorKind;
use catan::search::{ExpectiConfig, ExpectiSearcher, IsmctsConfig};
use catan::state::{CatanState, Phase};
use sim::rng::SplitMix64;
use sim::{Agent, Arena};

fn usage() -> ! {
    eprintln!(
        "Usage: catan-arena <bench|match> [options]\n\
         \n\
         bench: [--depth <N>] [--rollout-games <N>]\n\
         match: --agent <cognitive|ab|value|ismcts|random>\n\
                --opponents <cognitive|ab|value|ismcts|random>\n\
                [--players <2..4>] [--games <N>] [--depth <N>] [--opp-depth <N>]\n\
                [--sims <N>] [--no-ordering] [--no-tiebreak] [--no-pruning]\n\
                [--max-plies <N>] [--min-winrate <0.0..1.0>] [--seed <N>]"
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
        Some("bench") => {
            let (mut depth, mut rollout_games) = (3u8, 100usize);
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--depth" => depth = next_val(&args, &mut i, "--depth"),
                    "--rollout-games" => rollout_games = next_val(&args, &mut i, "--rollout-games"),
                    _ => usage(),
                }
                i += 1;
            }
            run_bench(depth, rollout_games);
        }
        Some("match") => run_match(&args[1..]),
        _ => usage(),
    }
}

fn sample_bench_positions() -> Vec<CatanState> {
    let mut positions = vec![CatanState::new(2, 11), CatanState::new(2, 29)];
    for seed in [47u64, 73] {
        let mut s = CatanState::new(2, seed);
        let mut rng = SplitMix64::new(seed ^ 0xA5A5);
        for _ in 0..80 {
            if s.winner.is_some() {
                break;
            }
            let legal = s.legal_actions();
            if legal.is_empty() {
                break;
            }
            if s.phase == Phase::Main && legal.len() >= 4 && s.turn_number >= 10 {
                positions.push(s);
                break;
            }
            let act = legal[rng.gen_range(legal.len())];
            let _ = s.apply_in_place(act);
        }
        if positions.len() < 4 && s.winner.is_none() {
            s.phase = Phase::Main;
            s.rolled_this_turn = true;
            s.hands[s.acting_player as usize] = [2, 2, 2, 2, 3];
            positions.push(s);
        }
    }
    positions
}

fn run_bench(depth: u8, rollout_games: usize) {
    // 1. Full random 4-player game rollout throughput.
    let t0 = Instant::now();
    let mut total_plies = 0usize;
    let mut finished = 0usize;
    for g in 0..rollout_games {
        let mut s = CatanState::new(4, 1000 + g as u64);
        let mut rng = SplitMix64::new(5000 + g as u64);
        for _ in 0..1200 {
            if s.winner.is_some() {
                finished += 1;
                break;
            }
            let legal = s.legal_actions();
            if legal.is_empty() {
                break;
            }
            let act = legal[rng.gen_range(legal.len())];
            let _ = s.apply_in_place(act);
            total_plies += 1;
        }
    }
    let dt = t0.elapsed();
    let gps = rollout_games as f64 / dt.as_secs_f64().max(1e-9);
    let pps = total_plies as f64 / dt.as_secs_f64().max(1e-9);
    println!("=== Catan Rollout Throughput ({rollout_games} 4P games, {finished} decisive) ===");
    println!("Total: {total_plies} plies in {dt:.2?} ({gps:.1} games/sec, {pps:.0} plies/sec)\n");

    // 2. Expectiminimax Alpha-Beta move-ordering ablation across setup & midgame positions.
    let positions = sample_bench_positions();
    let configs = [
        (
            "ExpectiAB Raw (no ordering/pruning)",
            ExpectiConfig {
                depth,
                evaluator: EvaluatorKind::StaticDefault,
                use_move_ordering: false,
                use_tie_breaker: false,
                use_action_pruning: false,
                ..ExpectiConfig::default()
            },
        ),
        (
            "ExpectiAB + Move Ordering",
            ExpectiConfig {
                depth,
                evaluator: EvaluatorKind::StaticDefault,
                use_move_ordering: true,
                use_tie_breaker: false,
                use_action_pruning: false,
                ..ExpectiConfig::default()
            },
        ),
        (
            "ExpectiAB + Ordering + Action Pruning",
            ExpectiConfig {
                depth,
                evaluator: EvaluatorKind::StaticDefault,
                use_move_ordering: true,
                use_tie_breaker: false,
                use_action_pruning: true,
                ..ExpectiConfig::default()
            },
        ),
        (
            "CognitiveAB + Ordering + Tie-Break",
            ExpectiConfig {
                depth,
                evaluator: EvaluatorKind::CognitivePhaseAware,
                use_move_ordering: true,
                use_tie_breaker: true,
                use_action_pruning: true,
                ..ExpectiConfig::default()
            },
        ),
    ];

    println!(
        "=== Catan Expectiminimax Alpha-Beta Ablation (depth {depth}, {} positions) ===\n",
        positions.len()
    );
    println!(
        "{:<36} {:>10} {:>10} {:>10} {:>11} {:>9}",
        "Configuration", "Nodes", "Time (ms)", "NPS", "1st-Cutoff", "vs Plain"
    );
    println!("{}", "-".repeat(92));

    let mut baseline = 0u64;
    for (label, cfg) in configs {
        let (mut nodes, mut cutoffs, mut first) = (0u64, 0u64, 0u64);
        let st = Instant::now();
        for pos in &positions {
            let mut searcher = ExpectiSearcher::new(cfg.clone());
            let r = searcher.search(pos, pos.acting_player as usize);
            nodes += r.stats.nodes;
            cutoffs += r.stats.beta_cutoffs;
            first += r.stats.first_move_cutoffs;
        }
        let elapsed = st.elapsed();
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
            "{:<36} {:>10} {:>10.1} {:>10} {:>10.1}% {:>8.2}x",
            label,
            nodes,
            elapsed.as_secs_f64() * 1000.0,
            nps,
            pct,
            baseline as f64 / nodes.max(1) as f64
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn make_agent(
    kind: &str,
    label_suffix: &str,
    depth: u8,
    sims: usize,
    ordering: bool,
    tiebreak: bool,
    pruning: bool,
    seed: u64,
) -> Box<dyn Agent<CatanGame>> {
    match kind {
        "cognitive" => Box::new(ExpectiAbAgent::new(
            format!("Cognitive(d={depth}){label_suffix}"),
            ExpectiConfig {
                depth,
                evaluator: EvaluatorKind::CognitivePhaseAware,
                use_move_ordering: ordering,
                use_tie_breaker: tiebreak,
                use_action_pruning: pruning,
                ..ExpectiConfig::default()
            },
        )),
        "ab" => Box::new(ExpectiAbAgent::new(
            format!("AlphaBeta(d={depth}){label_suffix}"),
            ExpectiConfig {
                depth,
                evaluator: EvaluatorKind::StaticDefault,
                use_move_ordering: ordering,
                use_tie_breaker: false,
                use_action_pruning: pruning,
                ..ExpectiConfig::default()
            },
        )),
        "value" => Box::new(ValueAgent::new(
            format!("ValueFn{label_suffix}"),
            EvaluatorKind::StaticDefault,
        )),
        "ismcts" => Box::new(IsmctsAgent::new(
            format!("ISMCTS(sims={sims}){label_suffix}"),
            IsmctsConfig {
                simulations: sims,
                seed,
                ..IsmctsConfig::default()
            },
        )),
        "random" => Box::new(RandomAgent::new(seed)),
        other => {
            eprintln!("unknown agent kind '{other}'");
            usage();
        }
    }
}

fn run_match(args: &[String]) {
    let mut agent_kind = "cognitive".to_string();
    let mut opp_kind = "value".to_string();
    let mut players = 2u8;
    let mut games = 12usize;
    let mut depth = 2u8;
    let mut opp_depth = 2u8;
    let mut sims = 120usize;
    let mut ordering = true;
    let mut tiebreak = true;
    let mut pruning = true;
    let mut max_plies = 800usize;
    let mut min_winrate: Option<f64> = None;
    let mut base_seed = 100u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--agent" => agent_kind = next_val(args, &mut i, "--agent"),
            "--opponents" => opp_kind = next_val(args, &mut i, "--opponents"),
            "--players" => players = next_val(args, &mut i, "--players"),
            "--games" => games = next_val(args, &mut i, "--games"),
            "--depth" => depth = next_val(args, &mut i, "--depth"),
            "--opp-depth" => opp_depth = next_val(args, &mut i, "--opp-depth"),
            "--sims" => sims = next_val(args, &mut i, "--sims"),
            "--no-ordering" => ordering = false,
            "--no-tiebreak" => tiebreak = false,
            "--no-pruning" => pruning = false,
            "--max-plies" => max_plies = next_val(args, &mut i, "--max-plies"),
            "--min-winrate" => min_winrate = Some(next_val(args, &mut i, "--min-winrate")),
            "--seed" => base_seed = next_val(args, &mut i, "--seed"),
            _ => usage(),
        }
        i += 1;
    }

    if !(2..=4).contains(&players) {
        eprintln!("--players must be 2, 3, or 4");
        process::exit(2);
    }

    let mut owned: Vec<Box<dyn Agent<CatanGame>>> = Vec::with_capacity(players as usize);
    owned.push(make_agent(
        &agent_kind,
        "",
        depth,
        sims,
        ordering,
        tiebreak,
        pruning,
        base_seed,
    ));
    for idx in 1..players as usize {
        owned.push(make_agent(
            &opp_kind,
            &format!("#{idx}"),
            opp_depth,
            sims,
            true,
            false,
            true,
            base_seed + idx as u64 * 97,
        ));
    }

    let game = CatanGame {
        num_players: players,
        default_seed: base_seed,
    };

    println!(
        "Running {games} seat-rotated {players}P Catan games: {} vs {}x {} ...",
        owned[0].name(),
        players - 1,
        opp_kind
    );

    let summary = {
        let mut refs: Vec<&mut dyn Agent<CatanGame>> =
            owned.iter_mut().map(|b| b.as_mut()).collect();
        Arena::play_multiplayer_tournament(&game, &mut refs, games, max_plies, true, |board_idx| {
            CatanState::new(players, base_seed + board_idx as u64 * 7919)
        })
    };

    println!("\n=== Catan Tournament Summary ({players}P, {games} games, seat-rotated) ===");
    for idx in 0..players as usize {
        println!(
            "  {:<26} Wins: {:>3}/{:<3} ({:>5.1}%) | Seat wins: {:?} | Time: {:.2?}",
            summary.agent_names[idx],
            summary.wins[idx],
            games,
            summary.win_rate(idx) * 100.0,
            summary.seat_wins[idx],
            summary.total_time[idx]
        );
    }
    println!(
        "Draws/Max-ply: {} | Aborted: {} | Avg plies: {:.1}",
        summary.draws,
        summary.aborted,
        summary.avg_plies()
    );

    if summary.aborted > 0 {
        eprintln!("FAIL: {} game(s) aborted", summary.aborted);
        process::exit(1);
    }
    if let Some(threshold) = min_winrate {
        let actual = summary.win_rate(0);
        if actual + 1e-9 < threshold {
            eprintln!(
                "FAIL: {} win rate {:.1}% < --min-winrate {:.1}%",
                summary.agent_names[0],
                actual * 100.0,
                threshold * 100.0
            );
            process::exit(1);
        }
    }
}
