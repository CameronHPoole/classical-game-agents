//! Criterion microbenchmarks for Catan legal move generation, Longest Road DFS,
//! 13-feature Cognitive evaluation, and Expectiminimax Alpha-Beta search.

use catan::eval::{evaluate, EvaluatorKind};
use catan::search::{ExpectiConfig, ExpectiSearcher};
use catan::state::{compute_longest_road, edge_between, CatanState, Phase};
use catan::topology::TOPO;
use criterion::{black_box, criterion_group, criterion_main, Criterion};
use sim::rng::SplitMix64;

fn midgame_state() -> CatanState {
    let mut s = CatanState::new(2, 42);
    let mut rng = SplitMix64::new(99);
    while s.phase != Phase::PreRoll {
        let legal = s.legal_actions();
        let act = legal[rng.gen_range(legal.len())];
        let _ = s.apply_in_place(act);
    }
    s.phase = Phase::Main;
    s.rolled_this_turn = true;
    s.hands[0] = [2, 2, 2, 2, 3];
    s
}

fn bench_catan_core(c: &mut Criterion) {
    let state = midgame_state();

    c.bench_function("catan/legal_actions_main", |b| {
        b.iter(|| black_box(&state).legal_actions())
    });

    c.bench_function("catan/evaluate_cognitive", |b| {
        b.iter(|| evaluate(black_box(&state), 0, EvaluatorKind::CognitivePhaseAware))
    });

    let hv = TOPO.hex_vertices[18];
    let mut roads = 0u128;
    for i in 0..6 {
        roads |= 1u128 << edge_between(hv[i], hv[(i + 1) % 6]).unwrap();
    }
    c.bench_function("catan/longest_road_6loop", |b| {
        b.iter(|| compute_longest_road(black_box(roads), 0))
    });

    let mut group = c.benchmark_group("catan/expecti_ab_d2");
    group.sample_size(15);
    group.bench_function("unordered", |b| {
        let cfg = ExpectiConfig {
            depth: 2,
            evaluator: EvaluatorKind::StaticDefault,
            use_move_ordering: false,
            use_tie_breaker: false,
            ..ExpectiConfig::default()
        };
        b.iter(|| {
            let mut s = ExpectiSearcher::new(cfg.clone());
            s.search(black_box(&state), 0)
        })
    });
    group.bench_function("cognitive_ordered", |b| {
        let cfg = ExpectiConfig {
            depth: 2,
            evaluator: EvaluatorKind::CognitivePhaseAware,
            use_move_ordering: true,
            use_tie_breaker: true,
            ..ExpectiConfig::default()
        };
        b.iter(|| {
            let mut s = ExpectiSearcher::new(cfg.clone());
            s.search(black_box(&state), 0)
        })
    });
    group.finish();
}

criterion_group!(benches, bench_catan_core);
criterion_main!(benches);
