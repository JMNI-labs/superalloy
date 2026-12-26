//! Funded acceptance-learning UCB probes.
//!
//! Uses bounded optimistic prefix-survival estimates:
//! `raw_ucb(d) = min(1.0, mean + sqrt(ln(20.0) / (2.0 * aged_weight)))`,
//! clamped monotonically non-increasing across depth `d` with the empirical mean floor so
//! rarely-reached deep depths cannot inflate wide draft survival.

use crate::scheduler::speculation::{survival_score, AcceptanceProfile, MAX_DRAFT_DEPTH};

/// `ln(20.0)` constant from `scheduling-runtime-design.md`.
pub const UCB_LN_20: f64 = 2.995_732_273_553_991;

/// Bounded optimistic prefix-survival estimate for a single draft depth.
#[inline]
pub fn optimistic_survival(mean: f64, aged_weight: f64) -> f64 {
    let w = aged_weight.max(1e-6);
    let bonus = (UCB_LN_20 / (2.0 * w)).sqrt();
    (mean + bonus).clamp(0.0, 1.0)
}

/// Compute monotonically non-increasing optimistic survival probabilities across depths `0..drafts`,
/// bounded above by shallower depths' optimistic survival and floored at each depth's monotonic mean.
pub fn monotonic_optimistic_survivals(profile: &AcceptanceProfile, drafts: usize) -> Vec<f64> {
    let n = drafts.min(MAX_DRAFT_DEPTH);
    let mut out = Vec::with_capacity(n);
    let mut prev_mean = 1.0f64;
    let mut prev_opt = 1.0f64;
    for d in 0..n {
        let eff_mean = profile.mean(d).clamp(0.0, 1.0).min(prev_mean);
        prev_mean = eff_mean;
        let raw_ucb = optimistic_survival(eff_mean, profile.weight(d));
        let bounded = raw_ucb.min(prev_opt).max(eff_mean);
        prev_opt = bounded;
        out.push(bounded);
    }
    out
}

/// Optimistic expected emitted tokens at verification width `W` for a request profile.
pub fn optimistic_expected_output(
    profile: &AcceptanceProfile,
    width: usize,
    alpha: f64,
    max_emit: usize,
) -> f64 {
    incremental_optimistic_expected_output(profile, 1, width, alpha, max_emit)
}

/// Optimistic expected emitted tokens at `target_width` when comparing against an ordinary
/// winner already executing at `base_width`:
/// - Depths `0..(base_width - 1)` are already observed on every ordinary step and use their
///   empirical `monotonic_mean` (preventing apples-to-oranges UCB inflation when comparing
///   e.g. `spec_b8_d3` against `spec_b8_d2`).
/// - Newly explored depths `(base_width - 1)..(target_width - 1)` receive bounded monotonic UCB
///   clamped above by the shallowest empirical boundary.
/// - When `base_width <= 1` (width-1 wakeup probe), this is identical to full UCB across all depths.
pub fn incremental_optimistic_expected_output(
    profile: &AcceptanceProfile,
    base_width: usize,
    target_width: usize,
    alpha: f64,
    max_emit: usize,
) -> f64 {
    if target_width == 0 || max_emit == 0 {
        return 0.0;
    }
    let mut expected = 1.0;
    let total_drafts = (target_width - 1).min(MAX_DRAFT_DEPTH);
    let empirical_drafts = base_width.saturating_sub(1).min(total_drafts);
    let mut prev_mean = 1.0f64;
    let mut prev_opt = 1.0f64;
    for d in 0..total_drafts {
        let eff_mean = profile.mean(d).clamp(0.0, 1.0).min(prev_mean);
        prev_mean = eff_mean;
        if d < empirical_drafts {
            prev_opt = eff_mean;
            expected += survival_score(eff_mean, alpha);
        } else {
            let raw_ucb = optimistic_survival(eff_mean, profile.weight(d));
            let bounded = raw_ucb.min(prev_opt).max(eff_mean);
            prev_opt = bounded;
            expected += survival_score(bounded, alpha);
        }
    }
    expected.min(max_emit as f64)
}

/// Candidate metadata for ranking funded acceptance-learning probes.
#[derive(Debug, Clone, Copy)]
pub struct AcceptanceProbeScore {
    /// Optimistic useful-work `ValueRate` (used as primary ranker for width-1 wakeup probes, `#1241`).
    pub optimistic_value_rate: f64,
    /// True when waking up from an ordinary width-1 (non-speculative) winner.
    pub is_wakeup_probe: bool,
    /// Optimistic score improvement over the ordinary winner per physical execution time.
    pub improvement_per_ms: f64,
    /// Lowest accumulated weight among added probe depths (least-informed tie-breaker).
    pub min_added_weight: f64,
    /// Physical execution duration in milliseconds.
    pub duration_ms: f64,
    /// Physical packed target geometry `P` (smaller geometry tie-breaker).
    pub packed_tokens: u64,
}

impl AcceptanceProbeScore {
    /// Strict probe ranking comparison:
    /// - Width-1 wakeup probes rank primarily by higher `optimistic_value_rate`,
    /// - Incremental depth probes rank primarily by higher `improvement_per_ms`,
    /// followed by lower `min_added_weight`, shorter `duration_ms`, smaller `packed_tokens`.
    pub fn is_better_than(&self, other: &Self) -> bool {
        if self.is_wakeup_probe && other.is_wakeup_probe {
            if (self.optimistic_value_rate - other.optimistic_value_rate).abs() > 1e-12 {
                return self.optimistic_value_rate > other.optimistic_value_rate;
            }
        } else if (self.improvement_per_ms - other.improvement_per_ms).abs() > 1e-12 {
            return self.improvement_per_ms > other.improvement_per_ms;
        }
        if (self.min_added_weight - other.min_added_weight).abs() > 1e-12 {
            return self.min_added_weight < other.min_added_weight;
        }
        if (self.duration_ms - other.duration_ms).abs() > 1e-12 {
            return self.duration_ms < other.duration_ms;
        }
        self.packed_tokens < other.packed_tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::speculation::PopulationPrior;

    #[test]
    fn monotonic_optimistic_survival_prevents_deep_inflation() {
        let mut pop = PopulationPrior::new();
        let mut prof = AcceptanceProfile::from_population(&pop);
        // Repeatedly reject depth 0 so depth 0 has high weight & low mean, while depths 1..7 remain untouched (weight=2).
        for _ in 0..30 {
            prof.observe_binary(1, 0, false, &mut pop);
        }
        let ucb = monotonic_optimistic_survivals(&prof, 7);
        assert_eq!(ucb.len(), 7);
        for d in 1..ucb.len() {
            assert!(
                ucb[d] <= ucb[d - 1] + 1e-12,
                "optimistic survival must be monotonically non-increasing: depth {d} ({}) > depth {} ({})",
                ucb[d],
                d - 1,
                ucb[d - 1]
            );
            assert!(
                ucb[d] >= prof.monotonic_mean(d) - 1e-12,
                "optimistic survival must respect mean floor"
            );
        }
        // Without monotonic bounding, depth 5 would be near 1.0; with bounding, it is <= ucb[0] (~0.26).
        assert!(ucb[5] < 0.35, "deep UCB must not inflate: got {}", ucb[5]);
    }

    #[test]
    fn wakeup_probes_rank_by_optimistic_value_rate_over_min_capacity() {
        let small_cap = AcceptanceProbeScore {
            optimistic_value_rate: 12.0,
            is_wakeup_probe: true,
            improvement_per_ms: 0.5,
            min_added_weight: 2.0,
            duration_ms: 10.0,
            packed_tokens: 2,
        };
        let wide_cap = AcceptanceProbeScore {
            optimistic_value_rate: 25.0,
            is_wakeup_probe: true,
            improvement_per_ms: 0.4,
            min_added_weight: 2.0,
            duration_ms: 18.0,
            packed_tokens: 8,
        };
        assert!(wide_cap.is_better_than(&small_cap));
        assert!(!small_cap.is_better_than(&wide_cap));
    }
}
