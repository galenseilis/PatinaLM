use crate::common::{masked_cross_entropy, validate_sample, validate_tokens};
use crate::math::{
    gelu, gelu_grad, matmul_bwd, matmul_fwd, rmsnorm_bwd, rmsnorm_fwd, softmax_slice,
};
use crate::param::ModelParams;
use crate::{Config, Result, TrainingSample};

struct BlockCache {
    x_in: Vec<f32>,
    x_norm1: Vec<f32>,
    inv_rms1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_probs: Vec<f32>, // [n_heads * T * T]
    attn_out: Vec<f32>,   // [T * d_model]
    x_mid: Vec<f32>,
    x_norm2: Vec<f32>,
    inv_rms2: Vec<f32>,
    ff_pre: Vec<f32>,
    ff_act: Vec<f32>,
}

struct ForwardState {
    logits: Vec<f32>,
    x_pre_lnf: Vec<f32>,
    x_final: Vec<f32>,
    inv_rms_f: Vec<f32>,
    blocks: Vec<BlockCache>,
}

/// Host CPU implementation of the causal transformer forward/backward passes.
pub(crate) struct CpuModel {
    pub cfg: Config,
    pub params: ModelParams,
}

impl CpuModel {
    pub fn new(cfg: Config, params: ModelParams) -> Self {
        Self { cfg, params }
    }

    pub fn forward(&self, tokens: &[usize]) -> Result<Vec<f32>> {
        Ok(self.forward_state(tokens)?.logits)
    }

    #[cfg(test)]
    pub fn loss(&self, sample: &TrainingSample) -> Result<f32> {
        validate_sample(&self.cfg, sample)?;
        let seq_len = sample.tokens.len() - 1;
        let logits = self.forward(&sample.tokens[..seq_len])?;
        Ok(masked_cross_entropy(
            &logits,
            &sample.tokens,
            sample.response_start,
            None,
        ))
    }

    /// Computes response-only cross-entropy and accumulates gradients into all
    /// parameters. Gradients are not scaled by batch size here.
    pub fn loss_and_backward(&mut self, sample: &TrainingSample) -> Result<f32> {
        validate_sample(&self.cfg, sample)?;
        let tokens = &sample.tokens;
        let seq_len = tokens.len() - 1;
        let inp = &tokens[..seq_len];
        let v_size = self.cfg.vocab_size;
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let scale = 1.0 / (hd as f32).sqrt();

        let state = self.forward_state(inp)?;

        let mut d_logits = vec![0.0; seq_len * v_size];
        let loss = masked_cross_entropy(
            &state.logits,
            tokens,
            sample.response_start,
            Some(&mut d_logits),
        );

        let mut dx_final = vec![0.0; seq_len * d];
        matmul_bwd(
            &state.x_final,
            &mut self.params.lm_head,
            &d_logits,
            &mut dx_final,
            seq_len,
        );

        let mut dx = vec![0.0; seq_len * d];
        rmsnorm_bwd(
            &state.x_pre_lnf,
            &mut self.params.ln_f_g,
            &state.inv_rms_f,
            &dx_final,
            &mut dx,
            seq_len,
            d,
        );

        for layer_idx in (0..self.cfg.n_layers).rev() {
            let block = &mut self.params.blocks[layer_idx];
            let cache = &state.blocks[layer_idx];

            // Residual split: x = x_mid + ff_out
            let dx_mid_from_res = dx.clone();
            let mut d_ff_act = vec![0.0; seq_len * self.cfg.d_ff];
            matmul_bwd(&cache.ff_act, &mut block.w2, &dx, &mut d_ff_act, seq_len);

            let mut d_ff_pre = vec![0.0; seq_len * self.cfg.d_ff];
            for idx in 0..d_ff_pre.len() {
                d_ff_pre[idx] = d_ff_act[idx] * gelu_grad(cache.ff_pre[idx]);
            }

            let mut d_x_norm2 = vec![0.0; seq_len * d];
            matmul_bwd(
                &cache.x_norm2,
                &mut block.w1,
                &d_ff_pre,
                &mut d_x_norm2,
                seq_len,
            );

            let mut dx_mid = dx_mid_from_res;
            rmsnorm_bwd(
                &cache.x_mid,
                &mut block.ln2_g,
                &cache.inv_rms2,
                &d_x_norm2,
                &mut dx_mid,
                seq_len,
                d,
            );

            // Residual split: x_mid = x_in + proj
            let dx_in_from_res = dx_mid.clone();
            let mut d_attn_out = vec![0.0; seq_len * d];
            matmul_bwd(
                &cache.attn_out,
                &mut block.wo,
                &dx_mid,
                &mut d_attn_out,
                seq_len,
            );

            let mut dq = vec![0.0; seq_len * d];
            let mut dk = vec![0.0; seq_len * d];
            let mut dv = vec![0.0; seq_len * d];

            for h in 0..nh {
                let h_off = h * hd;
                for i in 0..seq_len {
                    let mut d_probs = vec![0.0; i + 1];
                    for (j, dp) in d_probs.iter_mut().enumerate() {
                        let p = cache.attn_probs[(h * seq_len + i) * seq_len + j];
                        let mut acc = 0.0;
                        for c in 0..hd {
                            let dao = d_attn_out[i * d + h_off + c];
                            dv[j * d + h_off + c] += p * dao;
                            acc += dao * cache.v[j * d + h_off + c];
                        }
                        *dp = acc;
                    }

                    // Softmax backward for row i
                    let mut sum_p_dp = 0.0;
                    for (j, &dp) in d_probs.iter().enumerate() {
                        let p = cache.attn_probs[(h * seq_len + i) * seq_len + j];
                        sum_p_dp += p * dp;
                    }

                    for (j, &dp) in d_probs.iter().enumerate() {
                        let p = cache.attn_probs[(h * seq_len + i) * seq_len + j];
                        let d_score = p * (dp - sum_p_dp) * scale;
                        for c in 0..hd {
                            dq[i * d + h_off + c] += d_score * cache.k[j * d + h_off + c];
                            dk[j * d + h_off + c] += d_score * cache.q[i * d + h_off + c];
                        }
                    }
                }
            }

            let mut d_x_norm1 = vec![0.0; seq_len * d];
            matmul_bwd(&cache.x_norm1, &mut block.wq, &dq, &mut d_x_norm1, seq_len);
            matmul_bwd(&cache.x_norm1, &mut block.wk, &dk, &mut d_x_norm1, seq_len);
            matmul_bwd(&cache.x_norm1, &mut block.wv, &dv, &mut d_x_norm1, seq_len);

            let mut dx_in = dx_in_from_res;
            rmsnorm_bwd(
                &cache.x_in,
                &mut block.ln1_g,
                &cache.inv_rms1,
                &d_x_norm1,
                &mut dx_in,
                seq_len,
                d,
            );
            dx = dx_in;
        }

        // Embedding gradients
        for (pos, &tok) in inp.iter().enumerate() {
            for c in 0..d {
                let g = dx[pos * d + c];
                self.params.wte.grad[tok * d + c] += g;
                self.params.wpe.grad[pos * d + c] += g;
            }
        }

        Ok(loss)
    }

    fn forward_state(&self, tokens: &[usize]) -> Result<ForwardState> {
        validate_tokens(&self.cfg, tokens)?;
        let t = tokens.len();
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut x = vec![0.0; t * d];
        for (pos, &tok) in tokens.iter().enumerate() {
            for c in 0..d {
                x[pos * d + c] =
                    self.params.wte.data[tok * d + c] + self.params.wpe.data[pos * d + c];
            }
        }

        let mut caches = Vec::with_capacity(self.cfg.n_layers);
        for block in &self.params.blocks {
            let x_in = x.clone();
            let (x_norm1, inv_rms1) = rmsnorm_fwd(&x_in, &block.ln1_g, t, d);
            let q = matmul_fwd(&x_norm1, &block.wq, t);
            let k = matmul_fwd(&x_norm1, &block.wk, t);
            let v = matmul_fwd(&x_norm1, &block.wv, t);

            let mut attn_probs = vec![0.0; nh * t * t];
            let mut attn_out = vec![0.0; t * d];

            for h in 0..nh {
                let h_off = h * hd;
                for i in 0..t {
                    let mut scores = vec![0.0; i + 1];
                    for j in 0..=i {
                        let mut dot = 0.0;
                        for c in 0..hd {
                            dot += q[i * d + h_off + c] * k[j * d + h_off + c];
                        }
                        scores[j] = dot * scale;
                    }
                    let probs = softmax_slice(&scores, 1.0);
                    for j in 0..=i {
                        let p = probs[j];
                        attn_probs[(h * t + i) * t + j] = p;
                        for c in 0..hd {
                            attn_out[i * d + h_off + c] += p * v[j * d + h_off + c];
                        }
                    }
                }
            }

            let proj = matmul_fwd(&attn_out, &block.wo, t);
            let mut x_mid = vec![0.0; t * d];
            for i in 0..(t * d) {
                x_mid[i] = x_in[i] + proj[i];
            }

            let (x_norm2, inv_rms2) = rmsnorm_fwd(&x_mid, &block.ln2_g, t, d);
            let ff_pre = matmul_fwd(&x_norm2, &block.w1, t);
            let ff_act: Vec<f32> = ff_pre.iter().map(|&val| gelu(val)).collect();
            let ff_out = matmul_fwd(&ff_act, &block.w2, t);

            for i in 0..(t * d) {
                x[i] = x_mid[i] + ff_out[i];
            }

            caches.push(BlockCache {
                x_in,
                x_norm1,
                inv_rms1,
                q,
                k,
                v,
                attn_probs,
                attn_out,
                x_mid,
                x_norm2,
                inv_rms2,
                ff_pre,
                ff_act,
            });
        }

        let (x_final, inv_rms_f) = rmsnorm_fwd(&x, &self.params.ln_f_g, t, d);
        let logits = matmul_fwd(&x_final, &self.params.lm_head, t);
        Ok(ForwardState {
            logits,
            x_pre_lnf: x,
            x_final,
            inv_rms_f,
            blocks: caches,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::param::Param;
    use crate::Rng;

    fn tiny_model(seed: u64) -> CpuModel {
        let cfg = Config {
            vocab_size: 8,
            max_seq_len: 8,
            d_model: 8,
            n_heads: 2,
            n_layers: 2,
            d_ff: 16,
        };
        CpuModel::new(cfg, ModelParams::new(&cfg, &mut Rng::new(seed)))
    }

    fn check_grad<F>(
        model: &mut CpuModel,
        sample: &TrainingSample,
        orig: f32,
        analytic: f32,
        mut set: F,
        label: &str,
    ) where
        F: FnMut(&mut CpuModel, f32),
    {
        let eps = 1e-3;
        set(model, orig + eps);
        let plus = model.loss(sample).unwrap();
        set(model, orig - eps);
        let minus = model.loss(sample).unwrap();
        set(model, orig);
        let numeric = (plus - minus) / (2.0 * eps);
        let tol = 5e-3 + 1e-2 * analytic.abs();
        assert!(
            (numeric - analytic).abs() <= tol,
            "{label}: numeric={numeric}, analytic={analytic}, tol={tol}"
        );
    }

    #[test]
    fn analytic_gradients_match_finite_differences() {
        let sample = TrainingSample::new(vec![0, 3, 4, 1, 5, 6, 2], 4);
        let mut model = tiny_model(7);
        let loss = model.loss_and_backward(&sample).unwrap();
        assert!((loss - model.loss(&sample).unwrap()).abs() < 1e-5);

        let d = model.cfg.d_model;

        let idx = 3 * d + 2;
        let orig = model.params.wte.data[idx];
        let analytic = model.params.wte.grad[idx];
        check_grad(
            &mut model,
            &sample,
            orig,
            analytic,
            |m, v| {
                m.params.wte.data[idx] = v;
            },
            "wte",
        );

        let idx = 2 * d + 5;
        let orig = model.params.wpe.data[idx];
        let analytic = model.params.wpe.grad[idx];
        check_grad(
            &mut model,
            &sample,
            orig,
            analytic,
            |m, v| {
                m.params.wpe.data[idx] = v;
            },
            "wpe",
        );

        for (layer, field) in [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 4)] {
            let (orig, analytic, name) = {
                let b = &model.params.blocks[layer];
                match field {
                    0 => (b.ln1_g.data[3], b.ln1_g.grad[3], "ln1_g"),
                    1 => (b.wq.data[5 * d + 3], b.wq.grad[5 * d + 3], "wq"),
                    2 => (b.wk.data[5 * d + 3], b.wk.grad[5 * d + 3], "wk"),
                    3 => (b.wv.data[5 * d + 3], b.wv.grad[5 * d + 3], "wv"),
                    4 => (
                        b.w1.data[3 * model.cfg.d_ff + 4],
                        b.w1.grad[3 * model.cfg.d_ff + 4],
                        "w1",
                    ),
                    5 => (b.w2.data[4 * d + 2], b.w2.grad[4 * d + 2], "w2"),
                    _ => unreachable!(),
                }
            };
            let label = format!("block[{layer}].{name}");
            check_grad(
                &mut model,
                &sample,
                orig,
                analytic,
                |m, v| {
                    let b = &mut m.params.blocks[layer];
                    match field {
                        0 => b.ln1_g.data[3] = v,
                        1 => b.wq.data[5 * d + 3] = v,
                        2 => b.wk.data[5 * d + 3] = v,
                        3 => b.wv.data[5 * d + 3] = v,
                        4 => b.w1.data[3 * m.cfg.d_ff + 4] = v,
                        5 => b.w2.data[4 * d + 2] = v,
                        _ => unreachable!(),
                    }
                },
                &label,
            );
        }

        let idx = 4;
        let orig = model.params.ln_f_g.data[idx];
        let analytic = model.params.ln_f_g.grad[idx];
        check_grad(
            &mut model,
            &sample,
            orig,
            analytic,
            |m, v| {
                m.params.ln_f_g.data[idx] = v;
            },
            "ln_f_g",
        );

        let idx = 5 * model.cfg.vocab_size + 3;
        let orig = model.params.lm_head.data[idx];
        let analytic = model.params.lm_head.grad[idx];
        check_grad(
            &mut model,
            &sample,
            orig,
            analytic,
            |m, v| {
                m.params.lm_head.data[idx] = v;
            },
            "lm_head",
        );
    }

    #[test]
    fn attention_is_causal() {
        let model = tiny_model(11);
        let short = model.forward(&[0, 3, 4, 1]).unwrap();
        let long = model.forward(&[0, 3, 4, 1, 5, 6, 2]).unwrap();
        let v = model.cfg.vocab_size;
        for row in 0..4 {
            for c in 0..v {
                assert!(
                    (short[row * v + c] - long[row * v + c]).abs() < 1e-4,
                    "row {row} col {c} changed when future tokens were appended"
                );
            }
        }
    }

    #[test]
    fn masked_cross_entropy_ignores_prompt_positions() {
        let logits = vec![0.0; 3 * 4];
        let tokens = vec![0, 1, 2, 3];
        let loss = crate::common::masked_cross_entropy(&logits, &tokens, 3, None);
        assert!((loss - 4.0_f32.ln()).abs() < 1e-5);
    }

    #[test]
    fn param_decay_flags_match_original() {
        let cfg = Config {
            vocab_size: 8,
            max_seq_len: 8,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            d_ff: 16,
        };
        let mut params = ModelParams::new(&cfg, &mut Rng::new(3));
        let mut flags = Vec::new();
        params.for_each_mut(|_: &mut Param, decay| flags.push(decay));
        // wte, wpe, [ln1_g, wq, wk, wv, wo, ln2_g, w1, w2], ln_f_g, lm_head
        assert_eq!(
            flags,
            vec![true, true, false, true, true, true, true, false, true, true, false, true]
        );
    }
}
