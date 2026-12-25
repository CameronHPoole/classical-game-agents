//! Elo difference estimation from head-to-head W/D/L results.

#[derive(Debug, Clone, Copy)]
pub struct EloEstimate {
    pub score_rate: f64,
    pub elo_diff: f64,
    pub lower_95: f64,
    pub upper_95: f64,
}

pub fn score_to_elo(score: f64) -> f64 {
    if score <= 0.0 {
        -800.0
    } else if score >= 1.0 {
        800.0
    } else {
        -400.0 * (1.0 / score - 1.0).log10()
    }
}

pub fn estimate_elo(wins: usize, draws: usize, losses: usize) -> Option<EloEstimate> {
    let n = (wins + draws + losses) as f64;
    if n == 0.0 {
        return None;
    }
    let (w, d, l) = (wins as f64 / n, draws as f64 / n, losses as f64 / n);
    let mu = w + 0.5 * d;
    let var = w * (1.0 - mu).powi(2) + d * (0.5 - mu).powi(2) + l * mu.powi(2);
    let margin = 1.959963984540054 * (var / n).sqrt();
    Some(EloEstimate {
        score_rate: mu,
        elo_diff: score_to_elo(mu),
        lower_95: score_to_elo((mu - margin).clamp(0.0, 1.0)),
        upper_95: score_to_elo((mu + margin).clamp(0.0, 1.0)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_and_winning_scores() {
        let eq = estimate_elo(10, 10, 10).unwrap();
        assert!((eq.score_rate - 0.5).abs() < 1e-9 && eq.elo_diff.abs() < 1e-9);
        let win = estimate_elo(15, 5, 0).unwrap();
        assert!(
            win.elo_diff > 200.0 && win.lower_95 <= win.elo_diff && win.elo_diff <= win.upper_95
        );
    }
}
