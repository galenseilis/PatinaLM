mod context;
mod kernels;

use std::sync::Arc;

use wgpu::CommandEncoder;

use self::context::GpuContext;
use crate::common::{active_positions, validate_sample, validate_tokens};
use crate::param::{BlockParams, ModelParams, Param};
use crate::{ActiveDevice, Config, Optimizer, Result, TrainingSample};

pub(crate) use self::context::enumerate_adapters;

fn div_ceil(a: u32, b: u32) -> u32 {
    a.div_ceil(b).max(1)
}

fn fbits(v: f32) -> u32 {
    v.to_bits()
}

#[derive(Debug)]
pub(crate) struct GpuParam {
    pub len: usize,
    pub data: wgpu::Buffer,
    pub grad: wgpu::Buffer,
    pub m: wgpu::Buffer,
    pub v: wgpu::Buffer,
    pub decay: bool,
}

impl GpuParam {
    fn from_host(ctx: &GpuContext, host: &Param, decay: bool) -> Self {
        Self {
            len: host.data.len(),
            data: ctx.buffer_from_slice(&host.data),
            grad: ctx.buffer_from_slice(&host.grad),
            m: ctx.buffer_from_slice(&host.m),
            v: ctx.buffer_from_slice(&host.v),
            decay,
        }
    }
}

#[derive(Debug)]
pub(crate) struct GpuBlock {
    pub ln1_g: GpuParam,
    pub wq: GpuParam,
    pub wk: GpuParam,
    pub wv: GpuParam,
    pub wo: GpuParam,
    pub ln2_g: GpuParam,
    pub w1: GpuParam,
    pub w2: GpuParam,
}

impl GpuBlock {
    fn from_host(ctx: &GpuContext, host: &BlockParams) -> Self {
        Self {
            ln1_g: GpuParam::from_host(ctx, &host.ln1_g, false),
            wq: GpuParam::from_host(ctx, &host.wq, true),
            wk: GpuParam::from_host(ctx, &host.wk, true),
            wv: GpuParam::from_host(ctx, &host.wv, true),
            wo: GpuParam::from_host(ctx, &host.wo, true),
            ln2_g: GpuParam::from_host(ctx, &host.ln2_g, false),
            w1: GpuParam::from_host(ctx, &host.w1, true),
            w2: GpuParam::from_host(ctx, &host.w2, true),
        }
    }

    pub fn params(&self) -> [&GpuParam; 8] {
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
}

#[derive(Debug)]
pub(crate) struct GpuParams {
    pub wte: GpuParam,
    pub wpe: GpuParam,
    pub blocks: Vec<GpuBlock>,
    pub ln_f_g: GpuParam,
    pub lm_head: GpuParam,
}

impl GpuParams {
    fn from_host(ctx: &GpuContext, host: &ModelParams) -> Self {
        Self {
            wte: GpuParam::from_host(ctx, &host.wte, true),
            wpe: GpuParam::from_host(ctx, &host.wpe, true),
            blocks: host
                .blocks
                .iter()
                .map(|b| GpuBlock::from_host(ctx, b))
                .collect(),
            ln_f_g: GpuParam::from_host(ctx, &host.ln_f_g, false),
            lm_head: GpuParam::from_host(ctx, &host.lm_head, true),
        }
    }

    pub fn all(&self) -> impl Iterator<Item = &GpuParam> {
        std::iter::once(&self.wte)
            .chain(std::iter::once(&self.wpe))
            .chain(self.blocks.iter().flat_map(GpuBlock::params))
            .chain(std::iter::once(&self.ln_f_g))
            .chain(std::iter::once(&self.lm_head))
    }

    /// Downloads all parameters (data, grad, AdamW moments) in one submission.
    fn to_host(&self, cfg: &Config, ctx: &GpuContext) -> Result<ModelParams> {
        let ln = (1, cfg.d_model);
        let dd = (cfg.d_model, cfg.d_model);
        let mut layout: Vec<(&GpuParam, (usize, usize))> = vec![
            (&self.wte, (cfg.vocab_size, cfg.d_model)),
            (&self.wpe, (cfg.max_seq_len, cfg.d_model)),
        ];
        for b in &self.blocks {
            layout.extend([
                (&b.ln1_g, ln),
                (&b.wq, dd),
                (&b.wk, dd),
                (&b.wv, dd),
                (&b.wo, dd),
                (&b.ln2_g, ln),
                (&b.w1, (cfg.d_model, cfg.d_ff)),
                (&b.w2, (cfg.d_ff, cfg.d_model)),
            ]);
        }
        layout.push((&self.ln_f_g, ln));
        layout.push((&self.lm_head, (cfg.d_model, cfg.vocab_size)));

        let requests: Vec<(&wgpu::Buffer, usize)> = layout
            .iter()
            .flat_map(|(p, _)| {
                [
                    (&p.data, p.len),
                    (&p.grad, p.len),
                    (&p.m, p.len),
                    (&p.v, p.len),
                ]
            })
            .collect();
        let encoder = ctx.device.create_command_encoder(&Default::default());
        let values = ctx.submit_and_read(encoder, &requests)?;
        let mut chunks = values.into_iter();
        let mut loaded: Vec<Param> = layout
            .into_iter()
            .map(|(_, (rows, cols))| Param {
                rows,
                cols,
                data: chunks.next().unwrap(),
                grad: chunks.next().unwrap(),
                m: chunks.next().unwrap(),
                v: chunks.next().unwrap(),
            })
            .collect();

        let mut it = loaded.drain(..);
        let wte = it.next().unwrap();
        let wpe = it.next().unwrap();
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            blocks.push(BlockParams {
                ln1_g: it.next().unwrap(),
                wq: it.next().unwrap(),
                wk: it.next().unwrap(),
                wv: it.next().unwrap(),
                wo: it.next().unwrap(),
                ln2_g: it.next().unwrap(),
                w1: it.next().unwrap(),
                w2: it.next().unwrap(),
            });
        }
        Ok(ModelParams {
            wte,
            wpe,
            blocks,
            ln_f_g: it.next().unwrap(),
            lm_head: it.next().unwrap(),
        })
    }
}

struct GpuBlockCache {
    x_in: wgpu::Buffer,
    x_norm1: wgpu::Buffer,
    inv_rms1: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn_probs: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    x_mid: wgpu::Buffer,
    x_norm2: wgpu::Buffer,
    inv_rms2: wgpu::Buffer,
    ff_pre: wgpu::Buffer,
    ff_act: wgpu::Buffer,
}

struct GpuForwardState {
    x: wgpu::Buffer,
    x_final: wgpu::Buffer,
    inv_rms_f: wgpu::Buffer,
    logits: wgpu::Buffer,
    blocks: Vec<GpuBlockCache>,
}

/// GPU implementation of the causal transformer using WGSL compute shaders.
pub(crate) struct GpuModel {
    pub cfg: Config,
    ctx: Arc<GpuContext>,
    pub params: GpuParams,
    pub info: ActiveDevice,
}

#[allow(clippy::too_many_arguments)]
impl GpuModel {
    pub fn new(cfg: Config, host: &ModelParams, info: ActiveDevice) -> Result<Self> {
        let ctx = GpuContext::new(&info)?;
        let params = GpuParams::from_host(&ctx, host);
        Ok(Self {
            cfg,
            ctx,
            params,
            info,
        })
    }

    pub fn export_params(&self) -> Result<ModelParams> {
        self.params.to_host(&self.cfg, &self.ctx)
    }

    pub fn zero_grad(&self) {
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        for p in self.params.all() {
            encoder.clear_buffer(&p.grad, 0, None);
        }
        self.ctx.submit(encoder);
    }

    pub fn scale_gradients(&self, scale: f32) {
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        for p in self.params.all() {
            self.ctx.dispatch(
                &mut encoder,
                "scale_buffer",
                [p.len as u32, fbits(scale), 0, 0, 0, 0, 0, 0],
                &[&p.grad],
                (div_ceil(p.len as u32, 64), 1, 1),
            );
        }
        self.ctx.submit(encoder);
    }

    pub fn step_adamw(&self, opt: &Optimizer, step: usize) {
        let b1_corr = 1.0 - opt.beta1.powi(step as i32);
        let b2_corr = 1.0 - opt.beta2.powi(step as i32);
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        for p in self.params.all() {
            let wd = if p.decay { opt.weight_decay } else { 0.0 };
            self.ctx.dispatch(
                &mut encoder,
                "adamw_step",
                [
                    p.len as u32,
                    fbits(opt.learning_rate),
                    fbits(opt.eps),
                    fbits(wd),
                    fbits(b1_corr),
                    fbits(b2_corr),
                    fbits(opt.beta1),
                    fbits(opt.beta2),
                ],
                &[&p.data, &p.grad, &p.m, &p.v],
                (div_ceil(p.len as u32, 64), 1, 1),
            );
        }
        self.ctx.submit(encoder);
    }

    pub fn forward(&self, tokens: &[usize]) -> Result<Vec<f32>> {
        validate_tokens(&self.cfg, tokens)?;
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        let tok_buf = self.tokens_buffer(tokens);
        let state = self.encode_forward(&mut encoder, &tok_buf, tokens.len());
        let logits_len = tokens.len() * self.cfg.vocab_size;
        Ok(self
            .ctx
            .submit_and_read(encoder, &[(&state.logits, logits_len)])?
            .pop()
            .unwrap())
    }

    pub fn loss_and_backward(&mut self, sample: &TrainingSample) -> Result<f32> {
        validate_sample(&self.cfg, sample)?;
        let seq_len = sample.tokens.len() - 1;
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let v_size = self.cfg.vocab_size;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        // `loss_softmax` reads tokens[i + 1] up to i = seq_len - 1, so the full
        // sample (including the final target token) must be uploaded.
        let tok_buf = self.tokens_buffer(&sample.tokens);
        let state = self.encode_forward(&mut encoder, &tok_buf, seq_len);

        let inv_count = 1.0 / (active_positions(seq_len, sample.response_start).max(1) as f32);
        let d_logits = self.ctx.zero_buffer((seq_len * v_size * 4) as u64);
        let loss_sum = self.ctx.zero_buffer(4);
        self.ctx.dispatch(
            &mut encoder,
            "loss_softmax",
            [
                seq_len as u32,
                v_size as u32,
                sample.response_start as u32,
                fbits(inv_count),
                0,
                0,
                0,
                0,
            ],
            &[&state.logits, &tok_buf, &d_logits, &loss_sum],
            (seq_len as u32, 1, 1),
        );

        let dx_final = self.ctx.zero_buffer((seq_len * d * 4) as u64);
        self.matmul_bwd_dx(
            &mut encoder,
            seq_len,
            d,
            v_size,
            &d_logits,
            0,
            0,
            &self.params.lm_head.data,
            &dx_final,
        );
        self.matmul_bwd_dw(
            &mut encoder,
            seq_len,
            d,
            v_size,
            &state.x_final,
            &d_logits,
            0,
            0,
            &self.params.lm_head.grad,
        );

        let mut dx = self.ctx.zero_buffer((seq_len * d * 4) as u64);
        self.ctx.dispatch(
            &mut encoder,
            "rmsnorm_bwd_dx",
            [seq_len as u32, d as u32, 0, 0, 0, 0, 0, 0],
            &[
                &state.x,
                &self.params.ln_f_g.data,
                &state.inv_rms_f,
                &dx_final,
                &dx,
            ],
            (seq_len as u32, 1, 1),
        );
        self.ctx.dispatch(
            &mut encoder,
            "rmsnorm_bwd_dgamma",
            [seq_len as u32, d as u32, 0, 0, 0, 0, 0, 0],
            &[
                &state.x,
                &state.inv_rms_f,
                &dx_final,
                &self.params.ln_f_g.grad,
            ],
            (div_ceil(d as u32, 64), 1, 1),
        );

        let dprobs = self.ctx.zero_buffer((nh * seq_len * seq_len * 4) as u64);
        for li in (0..self.cfg.n_layers).rev() {
            let block = &self.params.blocks[li];
            let cache = &state.blocks[li];
            let d_ff_act = self.ctx.zero_buffer((seq_len * self.cfg.d_ff * 4) as u64);
            let d_ff_pre = self.ctx.zero_buffer((seq_len * self.cfg.d_ff * 4) as u64);
            let d_x_norm2 = self.ctx.zero_buffer((seq_len * d * 4) as u64);
            let dx_mid = self.ctx.zero_buffer((seq_len * d * 4) as u64);
            let d_attn_out = self.ctx.zero_buffer((seq_len * d * 4) as u64);
            // Sub-buffer bindings must start on 256-byte boundaries (64 f32s).
            let stride = (seq_len * d).div_ceil(64) * 64;
            let dqkdv = self.ctx.zero_buffer((3 * stride * 4) as u64);
            let td_bytes = (seq_len * d * 4) as u64;
            let stride_bytes = (stride * 4) as u64;
            let d_x_norm1 = self.ctx.zero_buffer((seq_len * d * 4) as u64);
            let dx_in = self.ctx.zero_buffer((seq_len * d * 4) as u64);

            // Residual: x = x_mid + ff_out
            encoder.copy_buffer_to_buffer(&dx, 0, &dx_mid, 0, (seq_len * d * 4) as u64);
            self.matmul_bwd_dx(
                &mut encoder,
                seq_len,
                self.cfg.d_ff,
                d,
                &dx,
                0,
                0,
                &block.w2.data,
                &d_ff_act,
            );
            self.matmul_bwd_dw(
                &mut encoder,
                seq_len,
                self.cfg.d_ff,
                d,
                &cache.ff_act,
                &dx,
                0,
                0,
                &block.w2.grad,
            );
            self.ctx.dispatch(
                &mut encoder,
                "gelu_bwd",
                [(seq_len * self.cfg.d_ff) as u32, 0, 0, 0, 0, 0, 0, 0],
                &[&d_ff_act, &cache.ff_pre, &d_ff_pre],
                (div_ceil((seq_len * self.cfg.d_ff) as u32, 64), 1, 1),
            );
            self.matmul_bwd_dx(
                &mut encoder,
                seq_len,
                d,
                self.cfg.d_ff,
                &d_ff_pre,
                0,
                0,
                &block.w1.data,
                &d_x_norm2,
            );
            self.matmul_bwd_dw(
                &mut encoder,
                seq_len,
                d,
                self.cfg.d_ff,
                &cache.x_norm2,
                &d_ff_pre,
                0,
                0,
                &block.w1.grad,
            );
            self.rmsnorm_bwd_dx(
                &mut encoder,
                seq_len,
                d,
                &cache.x_mid,
                &block.ln2_g.data,
                &cache.inv_rms2,
                &d_x_norm2,
                &dx_mid,
            );
            self.rmsnorm_bwd_dgamma(
                &mut encoder,
                seq_len,
                d,
                &cache.x_mid,
                &cache.inv_rms2,
                &d_x_norm2,
                &block.ln2_g.grad,
            );

            // Residual: x_mid = x_in + proj
            encoder.copy_buffer_to_buffer(&dx_mid, 0, &dx_in, 0, (seq_len * d * 4) as u64);
            self.matmul_bwd_dx(
                &mut encoder,
                seq_len,
                d,
                d,
                &dx_mid,
                0,
                0,
                &block.wo.data,
                &d_attn_out,
            );
            self.matmul_bwd_dw(
                &mut encoder,
                seq_len,
                d,
                d,
                &cache.attn_out,
                &dx_mid,
                0,
                0,
                &block.wo.grad,
            );
            self.ctx.dispatch_slices(
                &mut encoder,
                "attn_bwd",
                [
                    seq_len as u32,
                    d as u32,
                    nh as u32,
                    hd as u32,
                    fbits(scale),
                    stride as u32,
                    0,
                    0,
                ],
                &[
                    (&d_attn_out, 0, 0),
                    (&cache.attn_probs, 0, 0),
                    (&cache.q, 0, 0),
                    (&cache.k, 0, 0),
                    (&cache.v, 0, 0),
                    (&dprobs, 0, 0),
                    (&dqkdv, 0, 0),
                ],
                (div_ceil((nh * seq_len) as u32, 64), 1, 1),
            );
            self.matmul_bwd_dx(
                &mut encoder,
                seq_len,
                d,
                d,
                &dqkdv,
                0,
                td_bytes,
                &block.wq.data,
                &d_x_norm1,
            );
            self.matmul_bwd_dx(
                &mut encoder,
                seq_len,
                d,
                d,
                &dqkdv,
                stride_bytes,
                td_bytes,
                &block.wk.data,
                &d_x_norm1,
            );
            self.matmul_bwd_dx(
                &mut encoder,
                seq_len,
                d,
                d,
                &dqkdv,
                2 * stride_bytes,
                td_bytes,
                &block.wv.data,
                &d_x_norm1,
            );
            self.matmul_bwd_dw(
                &mut encoder,
                seq_len,
                d,
                d,
                &cache.x_norm1,
                &dqkdv,
                0,
                td_bytes,
                &block.wq.grad,
            );
            self.matmul_bwd_dw(
                &mut encoder,
                seq_len,
                d,
                d,
                &cache.x_norm1,
                &dqkdv,
                stride_bytes,
                td_bytes,
                &block.wk.grad,
            );
            self.matmul_bwd_dw(
                &mut encoder,
                seq_len,
                d,
                d,
                &cache.x_norm1,
                &dqkdv,
                2 * stride_bytes,
                td_bytes,
                &block.wv.grad,
            );
            self.rmsnorm_bwd_dx(
                &mut encoder,
                seq_len,
                d,
                &cache.x_in,
                &block.ln1_g.data,
                &cache.inv_rms1,
                &d_x_norm1,
                &dx_in,
            );
            self.rmsnorm_bwd_dgamma(
                &mut encoder,
                seq_len,
                d,
                &cache.x_in,
                &cache.inv_rms1,
                &d_x_norm1,
                &block.ln1_g.grad,
            );

            dx = dx_in;
        }

        self.ctx.dispatch(
            &mut encoder,
            "embed_bwd",
            [seq_len as u32, d as u32, 0, 0, 0, 0, 0, 0],
            &[&tok_buf, &dx, &self.params.wte.grad, &self.params.wpe.grad],
            (div_ceil((seq_len * d) as u32, 64), 1, 1),
        );

        let loss = self
            .ctx
            .submit_and_read(encoder, &[(&loss_sum, 1)])?
            .pop()
            .unwrap()[0];
        Ok(loss * inv_count)
    }

    fn tokens_buffer(&self, tokens: &[usize]) -> wgpu::Buffer {
        let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        self.ctx.buffer_from_slice(&ids)
    }

    fn encode_forward(
        &self,
        encoder: &mut CommandEncoder,
        tok_buf: &wgpu::Buffer,
        t: usize,
    ) -> GpuForwardState {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let nh = cfg.n_heads;
        let hd = d / nh;
        let v_size = cfg.vocab_size;
        let scale = 1.0 / (hd as f32).sqrt();
        let td = t * d;
        let td_bytes = (td * 4) as u64;

        let x = self.ctx.zero_buffer((td * 4) as u64);
        self.ctx.dispatch(
            encoder,
            "embed_fwd",
            [t as u32, d as u32, 0, 0, 0, 0, 0, 0],
            &[tok_buf, &self.params.wte.data, &self.params.wpe.data, &x],
            (div_ceil(td as u32, 64), 1, 1),
        );

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for block in &self.params.blocks {
            let x_in = self.ctx.zero_buffer((td * 4) as u64);
            encoder.copy_buffer_to_buffer(&x, 0, &x_in, 0, td_bytes);
            let x_norm1 = self.ctx.zero_buffer((td * 4) as u64);
            let inv_rms1 = self.ctx.zero_buffer((t * 4) as u64);
            self.rmsnorm_fwd(encoder, t, d, &x_in, &block.ln1_g.data, &x_norm1, &inv_rms1);

            let q = self.ctx.zero_buffer((td * 4) as u64);
            let k = self.ctx.zero_buffer((td * 4) as u64);
            let v = self.ctx.zero_buffer((td * 4) as u64);
            self.matmul_fwd(encoder, t, d, d, &x_norm1, &block.wq.data, &q);
            self.matmul_fwd(encoder, t, d, d, &x_norm1, &block.wk.data, &k);
            self.matmul_fwd(encoder, t, d, d, &x_norm1, &block.wv.data, &v);

            let attn_probs = self.ctx.zero_buffer((nh * t * t * 4) as u64);
            let attn_out = self.ctx.zero_buffer((td * 4) as u64);
            self.ctx.dispatch(
                encoder,
                "causal_attn_fwd",
                [
                    t as u32,
                    d as u32,
                    nh as u32,
                    hd as u32,
                    fbits(scale),
                    0,
                    0,
                    0,
                ],
                &[&q, &k, &v, &attn_probs, &attn_out],
                (div_ceil((nh * t) as u32, 64), 1, 1),
            );

            let proj = self.ctx.zero_buffer((td * 4) as u64);
            self.matmul_fwd(encoder, t, d, d, &attn_out, &block.wo.data, &proj);
            let x_mid = self.ctx.zero_buffer((td * 4) as u64);
            self.ctx.dispatch(
                encoder,
                "vec_add",
                [td as u32, 0, 0, 0, 0, 0, 0, 0],
                &[&x_in, &proj, &x_mid],
                (div_ceil(td as u32, 64), 1, 1),
            );

            let x_norm2 = self.ctx.zero_buffer((td * 4) as u64);
            let inv_rms2 = self.ctx.zero_buffer((t * 4) as u64);
            self.rmsnorm_fwd(
                encoder,
                t,
                d,
                &x_mid,
                &block.ln2_g.data,
                &x_norm2,
                &inv_rms2,
            );

            let tff = t * cfg.d_ff;
            let ff_pre = self.ctx.zero_buffer((tff * 4) as u64);
            let ff_act = self.ctx.zero_buffer((tff * 4) as u64);
            let ff_out = self.ctx.zero_buffer((td * 4) as u64);
            self.matmul_fwd(encoder, t, d, cfg.d_ff, &x_norm2, &block.w1.data, &ff_pre);
            self.ctx.dispatch(
                encoder,
                "gelu_fwd",
                [tff as u32, 0, 0, 0, 0, 0, 0, 0],
                &[&ff_pre, &ff_act],
                (div_ceil(tff as u32, 64), 1, 1),
            );
            self.matmul_fwd(encoder, t, cfg.d_ff, d, &ff_act, &block.w2.data, &ff_out);
            self.ctx.dispatch(
                encoder,
                "vec_add",
                [td as u32, 0, 0, 0, 0, 0, 0, 0],
                &[&x_mid, &ff_out, &x],
                (div_ceil(td as u32, 64), 1, 1),
            );

            blocks.push(GpuBlockCache {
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

        let x_final = self.ctx.zero_buffer((td * 4) as u64);
        let inv_rms_f = self.ctx.zero_buffer((t * 4) as u64);
        self.rmsnorm_fwd(
            encoder,
            t,
            d,
            &x,
            &self.params.ln_f_g.data,
            &x_final,
            &inv_rms_f,
        );

        let logits = self.ctx.zero_buffer((t * v_size * 4) as u64);
        self.matmul_fwd(
            encoder,
            t,
            d,
            v_size,
            &x_final,
            &self.params.lm_head.data,
            &logits,
        );

        GpuForwardState {
            x,
            x_final,
            inv_rms_f,
            logits,
            blocks,
        }
    }

    fn rmsnorm_fwd(
        &self,
        encoder: &mut CommandEncoder,
        t: usize,
        d: usize,
        x: &wgpu::Buffer,
        gamma: &wgpu::Buffer,
        out: &wgpu::Buffer,
        inv_rms: &wgpu::Buffer,
    ) {
        self.ctx.dispatch(
            encoder,
            "rmsnorm_fwd",
            [t as u32, d as u32, 0, 0, 0, 0, 0, 0],
            &[x, gamma, out, inv_rms],
            (t as u32, 1, 1),
        );
    }

    fn matmul_fwd(
        &self,
        encoder: &mut CommandEncoder,
        t: usize,
        k: usize,
        n: usize,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        y: &wgpu::Buffer,
    ) {
        self.ctx.dispatch(
            encoder,
            "matmul_fwd",
            [t as u32, k as u32, n as u32, 0, 0, 0, 0, 0],
            &[x, w, y],
            (div_ceil((t * n) as u32, 64), 1, 1),
        );
    }

    fn matmul_bwd_dx(
        &self,
        encoder: &mut CommandEncoder,
        t: usize,
        k: usize,
        n: usize,
        dy: &wgpu::Buffer,
        dy_offset: u64,
        dy_size: u64,
        w: &wgpu::Buffer,
        dx: &wgpu::Buffer,
    ) {
        self.ctx.dispatch_slices(
            encoder,
            "matmul_bwd_dx",
            [t as u32, k as u32, n as u32, 0, 0, 0, 0, 0],
            &[(dy, dy_offset, dy_size), (w, 0, 0), (dx, 0, 0)],
            (div_ceil((t * k) as u32, 64), 1, 1),
        );
    }

    fn matmul_bwd_dw(
        &self,
        encoder: &mut CommandEncoder,
        t: usize,
        k: usize,
        n: usize,
        x: &wgpu::Buffer,
        dy: &wgpu::Buffer,
        dy_offset: u64,
        dy_size: u64,
        dw: &wgpu::Buffer,
    ) {
        self.ctx.dispatch_slices(
            encoder,
            "matmul_bwd_dw",
            [t as u32, k as u32, n as u32, 0, 0, 0, 0, 0],
            &[(x, 0, 0), (dy, dy_offset, dy_size), (dw, 0, 0)],
            (div_ceil((k * n) as u32, 64), 1, 1),
        );
    }

    fn rmsnorm_bwd_dx(
        &self,
        encoder: &mut CommandEncoder,
        t: usize,
        d: usize,
        x: &wgpu::Buffer,
        gamma: &wgpu::Buffer,
        inv_rms: &wgpu::Buffer,
        dy: &wgpu::Buffer,
        dx: &wgpu::Buffer,
    ) {
        self.ctx.dispatch(
            encoder,
            "rmsnorm_bwd_dx",
            [t as u32, d as u32, 0, 0, 0, 0, 0, 0],
            &[x, gamma, inv_rms, dy, dx],
            (t as u32, 1, 1),
        );
    }

    fn rmsnorm_bwd_dgamma(
        &self,
        encoder: &mut CommandEncoder,
        t: usize,
        d: usize,
        x: &wgpu::Buffer,
        inv_rms: &wgpu::Buffer,
        dy: &wgpu::Buffer,
        dgamma: &wgpu::Buffer,
    ) {
        self.ctx.dispatch(
            encoder,
            "rmsnorm_bwd_dgamma",
            [t as u32, d as u32, 0, 0, 0, 0, 0, 0],
            &[x, inv_rms, dy, dgamma],
            (div_ceil(d as u32, 64), 1, 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuModel;
    use crate::{Device, Rng};

    fn cfg() -> Config {
        Config {
            vocab_size: 8,
            max_seq_len: 8,
            d_model: 8,
            n_heads: 2,
            n_layers: 2,
            d_ff: 16,
        }
    }

    #[test]
    fn gradients_match_cpu() {
        let cfg = cfg();
        let sample = TrainingSample::new(vec![0, 3, 4, 1, 5, 6, 2], 4);
        let mut cpu = CpuModel::new(cfg, ModelParams::new(&cfg, &mut Rng::new(7)));
        let active = Device::Auto.resolve().unwrap();
        assert!(active.is_gpu(), "expected GPU, got {}", active.describe());
        let mut gpu = GpuModel::new(cfg, &cpu.params, active).unwrap();

        let cpu_loss = cpu.loss_and_backward(&sample).unwrap();
        let gpu_loss = gpu.loss_and_backward(&sample).unwrap();
        assert!(
            (cpu_loss - gpu_loss).abs() < 1e-4,
            "{cpu_loss} vs {gpu_loss}"
        );

        let gp = gpu.export_params().unwrap();
        let cp = &cpu.params;
        let pairs = [
            ("wte.data", &cp.wte.data, &gp.wte.data),
            ("wte.grad", &cp.wte.grad, &gp.wte.grad),
            ("wpe.data", &cp.wpe.data, &gp.wpe.data),
            ("wpe.grad", &cp.wpe.grad, &gp.wpe.grad),
            ("ln_f_g.data", &cp.ln_f_g.data, &gp.ln_f_g.data),
            ("ln_f_g.grad", &cp.ln_f_g.grad, &gp.ln_f_g.grad),
            ("lm_head.data", &cp.lm_head.data, &gp.lm_head.data),
            ("lm_head.grad", &cp.lm_head.grad, &gp.lm_head.grad),
        ];
        let mut worst = 0.0_f32;
        for (name, a, b) in pairs {
            let max = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            eprintln!("{name}: max diff {max:.3e}");
            worst = worst.max(max);
        }
        for (li, (cb, gb)) in cp.blocks.iter().zip(&gp.blocks).enumerate() {
            for (name, a, b) in [
                ("ln1_g.grad", &cb.ln1_g.grad, &gb.ln1_g.grad),
                ("wq.grad", &cb.wq.grad, &gb.wq.grad),
                ("wk.grad", &cb.wk.grad, &gb.wk.grad),
                ("wv.grad", &cb.wv.grad, &gb.wv.grad),
                ("wo.grad", &cb.wo.grad, &gb.wo.grad),
                ("ln2_g.grad", &cb.ln2_g.grad, &gb.ln2_g.grad),
                ("w1.grad", &cb.w1.grad, &gb.w1.grad),
                ("w2.grad", &cb.w2.grad, &gb.w2.grad),
            ] {
                let max = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                eprintln!("block[{li}].{name}: max diff {max:.3e}");
                worst = worst.max(max);
            }
        }
        assert!(worst < 1e-4, "worst gradient diff {worst}");
    }
}
