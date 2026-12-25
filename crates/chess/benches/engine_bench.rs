//! Criterion microbenchmarks for move generation, evaluation, and alpha-beta search.

use chess::board::{Board, STARTPOS_FEN};
use chess::eval::evaluate;
use chess::movegen::{generate_legal, perft};
use chess::search::{SearchConfig, Searcher};
use criterion::{black_box, criterion_group, criterion_main, Criterion};

const KIWIPETE_FEN: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

fn bench_movegen_and_eval(c: &mut Criterion) {
    let start = Board::from_fen(STARTPOS_FEN).unwrap();
    let kiwipete = Board::from_fen(KIWIPETE_FEN).unwrap();

    c.bench_function("generate_legal/kiwipete", |b| {
        b.iter(|| generate_legal(black_box(&kiwipete)))
    });

    c.bench_function("evaluate/kiwipete", |b| {
        b.iter(|| evaluate(black_box(&kiwipete)))
    });

    c.bench_function("perft/startpos_d3", |b| {
        b.iter(|| perft(black_box(&start), 3))
    });
}

fn bench_alpha_beta_ordering(c: &mut Criterion) {
    let kiwipete = Board::from_fen(KIWIPETE_FEN).unwrap();

    let mut group = c.benchmark_group("alpha_beta_kiwipete_d4");
    group.sample_size(15);

    group.bench_function("plain_ab", |b| {
        let cfg = SearchConfig {
            max_depth: 4,
            time_limit: None,
            tt_size_mb: 1,
            use_move_ordering: false,
            use_quiescence: false,
            use_tt: false,
            use_pruning: false,
        };
        b.iter(|| {
            let mut s = Searcher::new(cfg.clone());
            s.search(black_box(&kiwipete), &[kiwipete.hash()], |_, _, _, _| {})
        })
    });

    group.bench_function("ordered_ab_tt_pvs", |b| {
        let cfg = SearchConfig {
            max_depth: 4,
            time_limit: None,
            tt_size_mb: 16,
            use_move_ordering: true,
            use_quiescence: false,
            use_tt: true,
            use_pruning: true,
        };
        b.iter(|| {
            let mut s = Searcher::new(cfg.clone());
            s.search(black_box(&kiwipete), &[kiwipete.hash()], |_, _, _, _| {})
        })
    });

    group.finish();
}

criterion_group!(benches, bench_movegen_and_eval, bench_alpha_beta_ordering);
criterion_main!(benches);
