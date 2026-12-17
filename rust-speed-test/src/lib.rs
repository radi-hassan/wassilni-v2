use std::cell::RefCell;

const MAX_SAMPLES: usize = 128;

struct ProbeState {
    pings: Vec<f64>,
    lost: u32,
}

impl ProbeState {
    const fn new() -> Self {
        Self {
            pings: Vec::new(),
            lost: 0,
        }
    }

    fn reset(&mut self) {
        self.pings.clear();
        self.lost = 0;
    }

    fn push_ping(&mut self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 && self.pings.len() < MAX_SAMPLES {
            self.pings.push(ms);
        }
    }

    fn record_loss(&mut self) {
        self.lost = self.lost.saturating_add(1);
    }

    fn median_ms(&self) -> f64 {
        if self.pings.is_empty() {
            return 0.0;
        }
        let mut sorted = self.pings.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 0 {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        } else {
            sorted[mid]
        }
    }

    fn min_ms(&self) -> f64 {
        self.pings
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .clamp(0.0, 60_000.0)
    }

    /// Mean absolute difference between consecutive ping probes (RFC-style jitter estimate).
    fn jitter_ms(&self) -> f64 {
        if self.pings.len() < 2 {
            return 0.0;
        }
        let mut sum = 0.0;
        for w in self.pings.windows(2) {
            sum += (w[1] - w[0]).abs();
        }
        sum / ((self.pings.len() - 1) as f64)
    }

    fn loss_pct(&self) -> f64 {
        let total = (self.pings.len() as u32).saturating_add(self.lost);
        if total == 0 {
            return 0.0;
        }
        (self.lost as f64 / total as f64) * 100.0
    }

    /// Connection stability score from 0.0 to 100.0 combining jitter, probe loss, and latency variance.
    fn stability_score(&self) -> f64 {
        if self.pings.is_empty() {
            return 0.0;
        }
        let jitter = self.jitter_ms();
        let loss = self.loss_pct();
        let median = self.median_ms();

        let mean = self.pings.iter().sum::<f64>() / (self.pings.len() as f64);
        let variance = self
            .pings
            .iter()
            .map(|x| {
                let d = x - mean;
                d * d
            })
            .sum::<f64>()
            / (self.pings.len() as f64);
        let std_dev = variance.sqrt();

        // Penalize jitter, standard deviation, packet loss, and very high latency.
        let jitter_penalty = (jitter * 1.1).min(40.0);
        let spread_penalty = (std_dev * 0.6).min(20.0);
        let loss_penalty = (loss * 1.5).min(50.0);
        let latency_penalty = if median > 120.0 {
            ((median - 120.0) * 0.08).min(15.0)
        } else {
            0.0
        };

        (100.0 - jitter_penalty - spread_penalty - loss_penalty - latency_penalty).clamp(0.0, 100.0)
    }
}

thread_local! {
    static STATE: RefCell<ProbeState> = const { RefCell::new(ProbeState::new()) };
}

/// Convert transferred bytes and elapsed milliseconds into Megabits per second (Mbps).
#[no_mangle]
pub extern "C" fn calc_mbps(bytes: f64, duration_ms: f64) -> f64 {
    if !bytes.is_finite() || !duration_ms.is_finite() || bytes <= 0.0 || duration_ms <= 0.0 {
        return 0.0;
    }
    let seconds = duration_ms / 1000.0;
    (bytes * 8.0) / (seconds * 1_000_000.0)
}

#[no_mangle]
pub extern "C" fn ping_reset() {
    STATE.with(|s| s.borrow_mut().reset());
}

#[no_mangle]
pub extern "C" fn ping_push(ms: f64) {
    STATE.with(|s| s.borrow_mut().push_ping(ms));
}

#[no_mangle]
pub extern "C" fn ping_record_loss() {
    STATE.with(|s| s.borrow_mut().record_loss());
}

#[no_mangle]
pub extern "C" fn ping_median_ms() -> f64 {
    STATE.with(|s| s.borrow().median_ms())
}

#[no_mangle]
pub extern "C" fn ping_min_ms() -> f64 {
    STATE.with(|s| {
        let st = s.borrow();
        if st.pings.is_empty() {
            0.0
        } else {
            st.min_ms()
        }
    })
}

#[no_mangle]
pub extern "C" fn ping_jitter_ms() -> f64 {
    STATE.with(|s| s.borrow().jitter_ms())
}

#[no_mangle]
pub extern "C" fn ping_loss_pct() -> f64 {
    STATE.with(|s| s.borrow().loss_pct())
}

#[no_mangle]
pub extern "C" fn stability_score() -> f64 {
    STATE.with(|s| s.borrow().stability_score())
}

/// Returns overall quality tier: 3 = Excellent, 2 = Good, 1 = Fair, 0 = Poor.
#[no_mangle]
pub extern "C" fn quality_tier(
    download_mbps: f64,
    upload_mbps: f64,
    ping_ms: f64,
    stability: f64,
) -> i32 {
    if download_mbps >= 50.0 && upload_mbps >= 10.0 && ping_ms <= 60.0 && stability >= 85.0 {
        3
    } else if download_mbps >= 20.0 && upload_mbps >= 5.0 && ping_ms <= 120.0 && stability >= 70.0 {
        2
    } else if download_mbps >= 5.0 && stability >= 50.0 {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calc_mbps() {
        // 10 MB in 2000 ms => 40 Mbps
        let mbps = calc_mbps(10_000_000.0, 2000.0);
        assert!((mbps - 40.0).abs() < 1e-6);
        assert_eq!(calc_mbps(0.0, 1000.0), 0.0);
        assert_eq!(calc_mbps(1000.0, 0.0), 0.0);
    }

    #[test]
    fn test_ping_and_stability_excellent() {
        ping_reset();
        for ms in [20.0, 22.0, 21.0, 23.0, 20.0, 22.0] {
            ping_push(ms);
        }
        assert!((ping_median_ms() - 21.5).abs() < 1e-6);
        assert!((ping_min_ms() - 20.0).abs() < 1e-6);
        assert!((ping_jitter_ms() - 2.0).abs() < 1e-6);
        assert_eq!(ping_loss_pct(), 0.0);
        assert!(stability_score() >= 95.0);
        assert_eq!(quality_tier(80.0, 25.0, ping_median_ms(), stability_score()), 3);
    }

    #[test]
    fn test_ping_loss_reduces_stability() {
        ping_reset();
        ping_push(40.0);
        ping_push(120.0);
        ping_push(45.0);
        ping_record_loss();
        ping_record_loss();
        assert!((ping_loss_pct() - 40.0).abs() < 1e-6);
        assert!(stability_score() < 50.0);
        assert_eq!(quality_tier(10.0, 2.0, 45.0, stability_score()), 0);
    }
}
