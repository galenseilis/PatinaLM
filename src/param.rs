use crate::{Config, Optimizer, Rng};

/// A 2-D row-major parameter matrix with gradients and AdamW moments.
#[derive(Clone, Debug)]
pub(crate) struct Param {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
    pub grad: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl Param {
    pub fn new(rows: usize, cols: usize, std: f32, rng: &mut Rng) -> Self {
        let len = rows * cols;
        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            data.push(if std == 0.0 { 0.0 } else { rng.normal(std) });
        }
        Self {
            rows,
            cols,
            data,
            grad: vec![0.0; len],
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        let len = rows * cols;
        Self {
            rows,
            cols,
            data: vec![1.0; len],
            grad: vec![0.0; len],
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    pub fn scale_grad(&mut self, scale: f32) {
        for g in &mut self.grad {
            *g *= scale;
        }
    }

    /// Applies one AdamW update. `step` is 1-based; `decay` controls whether
    /// weight decay is applied (false for layer-norm gains).
    pub fn step_adamw(&mut self, opt: &Optimizer, step: usize, decay: bool) {
        let b1_corr = 1.0 - opt.beta1.powi(step as i32);
        let b2_corr = 1.0 - opt.beta2.powi(step as i32);
        let wd = if decay { opt.weight_decay } else { 0.0 };
        for i in 0..self.data.len() {
            let g = self.grad[i];
            self.m[i] = opt.beta1 * self.m[i] + (1.0 - opt.beta1) * g;
            self.v[i] = opt.beta2 * self.v[i] + (1.0 - opt.beta2) * g * g;
            let m_hat = self.m[i] / b1_corr;
            let v_hat = self.v[i] / b2_corr;
            self.data[i] -=
                opt.learning_rate * (m_hat / (v_hat.sqrt() + opt.eps) + wd * self.data[i]);
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BlockParams {
    pub ln1_g: Param,
    pub wq: Param,
    pub wk: Param,
    pub wv: Param,
    pub wo: Param,
    pub ln2_g: Param,
    pub w1: Param,
    pub w2: Param,
}

impl BlockParams {
    pub fn params(&self) -> [&Param; 8] {
        [
            &self.ln1_g,
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wo,
            &self.ln2_g,
            &self.w1,
            &self.w2,
        ]
    }

    pub fn params_mut(&mut self) -> [&mut Param; 8] {
        [
            &mut self.ln1_g,
            &mut self.wq,
            &mut self.wk,
            &mut self.wv,
            &mut self.wo,
            &mut self.ln2_g,
            &mut self.w1,
            &mut self.w2,
        ]
    }
}

/// Complete host-side parameter storage for a [`PromptResponseLM`](crate::PromptResponseLM).
///
/// Shared by the CPU backend and used as the initialization / transfer format
/// for the GPU backend, so both start from identical weights for a given seed.
#[derive(Clone, Debug)]
pub(crate) struct ModelParams {
    pub wte: Param,
    pub wpe: Param,
    pub blocks: Vec<BlockParams>,
    pub ln_f_g: Param,
    pub lm_head: Param,
}

impl ModelParams {
    pub fn new(cfg: &Config, rng: &mut Rng) -> Self {
        let d = cfg.d_model;
        let wte = Param::new(cfg.vocab_size, d, 0.02, rng);
        let wpe = Param::new(cfg.max_seq_len, d, 0.02, rng);
        let resid_std = 0.02 / ((2 * cfg.n_layers) as f32).sqrt();

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            blocks.push(BlockParams {
                ln1_g: Param::ones(1, d),
                wq: Param::new(d, d, 0.02, rng),
                wk: Param::new(d, d, 0.02, rng),
                wv: Param::new(d, d, 0.02, rng),
                wo: Param::new(d, d, resid_std, rng),
                ln2_g: Param::ones(1, d),
                w1: Param::new(d, cfg.d_ff, 0.02, rng),
                w2: Param::new(cfg.d_ff, d, resid_std, rng),
            });
        }

        Self {
            wte,
            wpe,
            blocks,
            ln_f_g: Param::ones(1, d),
            lm_head: Param::new(d, cfg.vocab_size, 0.02, rng),
        }
    }

    /// Visits every parameter together with whether AdamW weight decay applies.
    pub fn for_each_mut(&mut self, mut f: impl FnMut(&mut Param, bool)) {
        f(&mut self.wte, true);
        f(&mut self.wpe, true);
        for b in &mut self.blocks {
            let [ln1_g, wq, wk, wv, wo, ln2_g, w1, w2] = b.params_mut();
            f(ln1_g, false);
            f(wq, true);
            f(wk, true);
            f(wv, true);
            f(wo, true);
            f(ln2_g, false);
            f(w1, true);
            f(w2, true);
        }
        f(&mut self.ln_f_g, false);
        f(&mut self.lm_head, true);
    }

    pub fn parameter_count(&self) -> usize {
        self.wte.data.len()
            + self.wpe.data.len()
            + self
                .blocks
                .iter()
                .flat_map(BlockParams::params)
                .map(|p| p.data.len())
                .sum::<usize>()
            + self.ln_f_g.data.len()
            + self.lm_head.data.len()
    }

    pub fn zero_grad(&mut self) {
        self.for_each_mut(|p, _| p.zero_grad());
    }

    pub fn scale_grad(&mut self, scale: f32) {
        self.for_each_mut(|p, _| p.scale_grad(scale));
    }

    pub fn step_adamw(&mut self, opt: &Optimizer, step: usize) {
        self.for_each_mut(|p, decay| p.step_adamw(opt, step, decay));
    }
}
