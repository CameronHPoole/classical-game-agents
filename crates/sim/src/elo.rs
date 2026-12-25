//! Elo difference estimation from head-to-head match results.

/// Summary of estimated Elo difference and 95% confidence bounds.
#[derive(Debug, Clone, Copy)]
pub struct EloEstimate {
    pub score_rate: f64,
    pub elo_diff: f64,
    pub lower_95: f64,
    pub upper_95: f64,
}

/// Convert a win/draw/loss score rate in `(0, 1)` to an Elo difference.
/// Extreme scores (0.0 or 1.0) are clamped to `±800.0`.
pub fn score_to_elo(score: f64) -> f64 {
    if score <= 0.0 {
        return -800.0;
    }
    if score >= 1.0 {
        return 800.0;
    }
    -400.0 * (1.0 / score - 1.0).log10()
}

/// Estimate Elo difference (player A minus player B) from W/D/L counts
/// using a normal approximation of trinomial match score variance.
pub fn estimate_elo(wins: usize, draws: usize, losses: usize) -> Option<EloEstimate> {
    let n = (wins + draws + losses) as f64;
    if n == 0.0 {
        return None;
    }
    let w = wins as f64 / n;
    let d = draws as f64 / n;
    let l = losses as f64 / n;
    let mu = w + 0.5 * d;

    // Sample variance of per-game score X in {0, 0.5, 1}.
    let var = w * (1.0 - mu).powi(2) + d * (0.5 - mu).powi(2) + l * (0.0 - mu).powi(2);
    let std_err = (var / n).sqrt();
    let z = 1.959963984540054; // 95% two-sided normal quantile

    let low_score = (mu - z * std_err).clamp(0.0, 1.0);
    let high_score = (mu + z * std_err).clamp(0.0, 1.0);

    Some(EloEstimate {
        score_rate: mu,
        elo_diff: score_to_elo(mu),
        lower_95: score_to_elo(low_score),
        upper_95: score_to_elo(high_score),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_score_is_zero_elo() {
        let est = estimate_elo(10, 10, 10).unwrap();
        assert!((est.score_rate - 0.5).abs() < 1e-9);
        assert!(est.elo_diff.abs() < 1e-9);
    }

    #[test]
    fn winning_score_is_positive_elo() {
        let est = estimate_elo(15, 5, 0).unwrap();
        assert!(est.elo_diff > 200.0);
        assert!(est.lower_95 <= est.elo_diff);
        assert!(est.elo_diff <= est.upper_95);
    }
}
