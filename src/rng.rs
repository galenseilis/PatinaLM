use std::f32::consts::PI;

/// Deterministic XorShift64 PRNG with Box-Muller normal sampling.
///
/// Used for reproducible weight initialization, categorical sampling during
/// generation, and noise in examples. State is only 8 bytes and no external
/// dependencies are required.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a generator seeded with `seed`. Zero is mapped to a fixed
    /// non-zero constant so the XorShift state can never be stuck at zero.
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// Advances the generator and returns the next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Returns a uniform value in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32)
    }

    /// Draws a sample from a normal distribution with standard deviation `std`.
    pub fn normal(&mut self, std: f32) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let z0 = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        z0 * std
    }

    /// Samples an index from a categorical distribution given by `probs`.
    pub fn sample_categorical(&mut self, probs: &[f32]) -> usize {
        let r = self.next_f32();
        let mut cdf = 0.0;
        for (i, &p) in probs.iter().enumerate() {
            cdf += p;
            if r <= cdf {
                return i;
            }
        }
        probs.len() - 1
    }
}
