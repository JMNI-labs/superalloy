//! Funded exploration ledgers.
//!
//! - Timing-refresh ledger: ordinary completions earn `0.002 / 0.998` of credited duration,
//!   capped at `5 ms`. Full credit (`>= 5 ms`) permits one stale alternative to displace the
//!   ordinary measured winner. Idle clears positive credit and preserves debt.
//! - Acceptance-learning ledger: ordinary completions earn `0.03 / 0.97` of raw execution time,
//!   capped at `10 ms`. Completed probes pay their net excess GPU cost over counterfactual
//!   ordinary decode, floored at `ACCEPTANCE_PROBE_MIN_CHARGE_NS` (`1 ms`, capped by `spec_ns`)
//!   so even profitable probes remain gently rate-limited while re-arming in ~3-4 decode steps.
//!   Idle resets both positive credit and negative debt so Request A never penalizes Request B.
//!   Timing refresh takes precedence; only one probe episode can be active.

/// Credit cap in nanoseconds for timing refresh (`5 ms`).
pub const EXPLORATION_CREDIT_CAP_NS: f64 = 5_000_000.0;
/// Credit cap in nanoseconds for acceptance learning (`10 ms`).
pub const ACCEPTANCE_LEARNING_CREDIT_CAP_NS: f64 = 10_000_000.0;
/// Minimum charge in nanoseconds for a completed acceptance probe (`1 ms`, capped by `spec_ns`).
/// Prevents profitable probes from staying pinned at `cap_ns` while still re-arming in ~3-4 steps.
pub const ACCEPTANCE_PROBE_MIN_CHARGE_NS: u64 = 1_000_000;
/// Timing-refresh earning ratio: `0.002 / 0.998`.
pub const TIMING_REFRESH_RATIO: f64 = 0.002 / 0.998;
/// Acceptance-learning earning ratio: `0.03 / 0.97` (~3% budget).
pub const ACCEPTANCE_LEARNING_RATIO: f64 = 0.03 / 0.97;

/// Single exploration credit ledger enforcing `P <= ratio * O + D`.
#[derive(Debug, Clone)]
pub struct ExplorationLedger {
    ratio: f64,
    cap_ns: f64,
    credit_ns: f64,
    episode_active: bool,
    preserve_debt_on_idle: bool,
}

impl ExplorationLedger {
    pub fn new(ratio: f64, cap_ns: f64) -> Self {
        Self {
            ratio,
            cap_ns,
            credit_ns: 0.0,
            episode_active: false,
            preserve_debt_on_idle: true,
        }
    }

    pub fn with_preserve_debt_on_idle(mut self, preserve: bool) -> Self {
        self.preserve_debt_on_idle = preserve;
        self
    }

    #[inline]
    pub fn credit_ns(&self) -> f64 {
        self.credit_ns
    }

    #[inline]
    pub fn is_episode_active(&self) -> bool {
        self.episode_active
    }

    /// True when no probe episode is active and full credit (`>= cap_ns`) is available.
    #[inline]
    pub fn has_full_credit(&self) -> bool {
        !self.episode_active && self.credit_ns >= self.cap_ns
    }

    /// Earn credit from an ordinary execution interval (`credited_ns`).
    pub fn earn(&mut self, credited_ns: u64) {
        if credited_ns == 0 {
            return;
        }
        let delta = (credited_ns as f64) * self.ratio;
        self.credit_ns = (self.credit_ns + delta).min(self.cap_ns);
    }

    /// Begin a funded probe episode.
    pub fn start_episode(&mut self) {
        self.episode_active = true;
    }

    /// Pay for a completed probe episode (may incur debt below 0.0) and close the episode.
    pub fn finish_episode(&mut self, actual_duration_ns: u64) {
        self.credit_ns -= actual_duration_ns as f64;
        self.episode_active = false;
    }

    /// Idle discards positive credit, preserving debt only when `preserve_debt_on_idle` is set.
    pub fn on_idle(&mut self) {
        if self.preserve_debt_on_idle {
            if self.credit_ns > 0.0 {
                self.credit_ns = 0.0;
            }
        } else {
            self.credit_ns = 0.0;
        }
        self.episode_active = false;
    }
}

/// Pair of independent ledgers: timing refresh (takes precedence) + acceptance learning.
#[derive(Debug, Clone)]
pub struct RefreshLedgers {
    pub timing: ExplorationLedger,
    pub acceptance: ExplorationLedger,
}

impl Default for RefreshLedgers {
    fn default() -> Self {
        Self::new()
    }
}

impl RefreshLedgers {
    pub fn new() -> Self {
        Self {
            timing: ExplorationLedger::new(TIMING_REFRESH_RATIO, EXPLORATION_CREDIT_CAP_NS),
            acceptance: ExplorationLedger::new(
                ACCEPTANCE_LEARNING_RATIO,
                ACCEPTANCE_LEARNING_CREDIT_CAP_NS,
            )
            .with_preserve_debt_on_idle(false),
        }
    }

    pub fn any_episode_active(&self) -> bool {
        self.timing.is_episode_active() || self.acceptance.is_episode_active()
    }

    pub fn can_refresh_timing(&self) -> bool {
        !self.any_episode_active() && self.timing.has_full_credit()
    }

    pub fn can_probe_acceptance(&self) -> bool {
        // Timing refresh takes precedence at the policy call site when a stale candidate exists;
        // do not block acceptance probes merely because timing credit is full when nothing is stale.
        !self.any_episode_active() && self.acceptance.has_full_credit()
    }

    /// Credit ordinary execution duration to both ledgers.
    pub fn record_ordinary(&mut self, credited_timing_ns: u64, raw_duration_ns: u64) {
        self.timing.earn(credited_timing_ns);
        self.acceptance.earn(raw_duration_ns);
    }

    pub fn on_idle(&mut self) {
        self.timing.on_idle();
        self.acceptance.on_idle();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acceptance_probe_not_starved_when_timing_credit_is_full() {
        let mut ledgers = RefreshLedgers::new();
        // 3 seconds of steady ordinary decode fills both timing (2.5s) and acceptance (0.5s) caps.
        ledgers.record_ordinary(3_000_000_000, 3_000_000_000);
        assert!(ledgers.can_refresh_timing());
        assert!(
            ledgers.can_probe_acceptance(),
            "acceptance probing must stay eligible when timing credit is full"
        );
        // While a timing episode is active, acceptance probing must wait.
        ledgers.timing.start_episode();
        assert!(!ledgers.can_probe_acceptance());
        ledgers.timing.finish_episode(1_000_000);
        assert!(ledgers.can_probe_acceptance());
    }

    #[test]
    fn acceptance_on_idle_clears_negative_debt_while_timing_preserves_debt() {
        let mut ledgers = RefreshLedgers::new();
        ledgers.record_ordinary(3_000_000_000, 3_000_000_000);
        assert!(ledgers.can_refresh_timing());
        assert!(ledgers.can_probe_acceptance());

        ledgers.timing.start_episode();
        ledgers.timing.finish_episode(12_000_000); // -7 ms debt on timing
        ledgers.acceptance.start_episode();
        ledgers.acceptance.finish_episode(18_000_000); // -8 ms debt on acceptance
        assert!(ledgers.timing.credit_ns() < 0.0);
        assert!(ledgers.acceptance.credit_ns() < 0.0);

        ledgers.on_idle();
        assert!(
            ledgers.timing.credit_ns() < 0.0,
            "hardware timing ledger preserves debt across idle"
        );
        assert_eq!(
            ledgers.acceptance.credit_ns(),
            0.0,
            "acceptance ledger must reset negative debt on idle so Request A never penalizes Request B"
        );
    }

    #[test]
    fn acceptance_ratio_3pct_recovers_fast_after_net_excess_debit() {
        assert!((ACCEPTANCE_LEARNING_RATIO - (0.03 / 0.97)).abs() < 1e-12);
        assert!((ACCEPTANCE_LEARNING_CREDIT_CAP_NS - 10_000_000.0).abs() < 1e-6);

        let mut ledgers = RefreshLedgers::new();
        // Fill acceptance ledger to 10 ms cap (~324 ms ordinary execution).
        ledgers.record_ordinary(400_000_000, 400_000_000);
        assert!(ledgers.can_probe_acceptance());

        // Profitable probe charges the 1 ms floor -> gently rate-limited (below cap),
        // then re-arms in 4 ordinary 8.5 ms decode steps (~34 ms, zero lockout!).
        ledgers.acceptance.start_episode();
        ledgers.acceptance.finish_episode(ACCEPTANCE_PROBE_MIN_CHARGE_NS);
        assert!(!ledgers.can_probe_acceptance());
        assert!(
            (ledgers.acceptance.credit_ns()
                - (ACCEPTANCE_LEARNING_CREDIT_CAP_NS - ACCEPTANCE_PROBE_MIN_CHARGE_NS as f64))
                .abs()
                < 1e-6
        );
        let mut floor_steps = 0usize;
        while !ledgers.can_probe_acceptance() {
            ledgers.record_ordinary(8_500_000, 8_500_000);
            floor_steps += 1;
            assert!(floor_steps < 10, "profitable probe floor must re-arm quickly");
        }
        assert_eq!(floor_steps, 4);

        // Unprofitable probe charges only net excess over counterfactual decode:
        // spec_b1 (15.4 ms) - decode_b1 (8.5 ms) = 6.9 ms -> credit = +3.1 ms (never negative!).
        ledgers.acceptance.start_episode();
        ledgers.acceptance.finish_episode(6_900_000);
        assert!(ledgers.acceptance.credit_ns() > 0.0);
        assert!(!ledgers.can_probe_acceptance());

        // Count ordinary 8.5 ms decode steps until acceptance credit refills (~26 steps / ~223 ms
        // vs old 179 steps / 1.53 s!).
        let mut steps = 0usize;
        while !ledgers.can_probe_acceptance() {
            ledgers.record_ordinary(8_500_000, 8_500_000);
            steps += 1;
            assert!(steps < 50, "recovery must not lock out for >50 steps");
        }
        assert!(
            (15..=27).contains(&steps),
            "expected ~15-27 steps (~150-230 ms) recovery at 3% budget, got {steps} steps"
        );
    }
}
