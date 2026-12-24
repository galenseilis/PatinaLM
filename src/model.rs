use crate::common::{masked_cross_entropy, sample_next, validate_sample, validate_tokens};
use crate::cpu::CpuModel;
#[cfg(feature = "gpu")]
use crate::gpu::GpuModel;
use crate::param::ModelParams;
use crate::{
    ActiveDevice, Config, Device, Error, Optimizer, Result, Rng, Tokenizer, TrainingSample,
};

enum Backend {
    Cpu(CpuModel),
    #[cfg(feature = "gpu")]
    Gpu(GpuModel),
}

/// A causal (GPT-style) transformer trained on prompt-response pairs.
///
/// Architecture: learned token + position embeddings, pre-norm RMSNorm,
/// multi-head causal self-attention, GELU feed-forward blocks, final RMSNorm,
/// and an output projection. Forward and backward passes are implemented in
/// plain Rust for the CPU and in WGSL compute shaders for the GPU.
///
/// By default [`Device::Auto`] selects the best available GPU (AMD prioritized,
/// then NVIDIA) and falls back to the CPU when no GPU is usable. Use
/// [`new_with_device`](Self::new_with_device) or [`to_device`](Self::to_device)
/// to choose explicitly.
///
/// # Example
/// ```
/// use patina_lm::{Dataset, Device, Optimizer, PromptResponseLM, Rng};
///
/// let pairs = [("say hi", "hi"), ("say bye", "bye")];
/// let dataset = Dataset::from_pairs(&pairs).unwrap();
/// let cfg = dataset.config(16, 2, 1, 32, 8).unwrap();
/// let mut rng = Rng::new(42);
/// // `Device::cpu()` forces CPU; the default prefers GPU with CPU fallback.
/// let mut model = PromptResponseLM::new_with_device(cfg, &mut rng, Device::cpu()).unwrap();
///
/// for step in 1..=20 {
///     let loss = model.train_batch(dataset.samples(), &Optimizer::default(), step).unwrap();
///     assert!(loss.is_finite());
/// }
/// let reply = model.generate(dataset.tokenizer(), "say hi", 8, 0.1, &mut rng).unwrap();
/// println!("{reply}");
/// ```
pub struct PromptResponseLM {
    backend: Backend,
    requested: Device,
    active: ActiveDevice,
}

impl PromptResponseLM {
    /// Initializes the model on [`Device::Auto`] (GPU preferred, CPU fallback).
    pub fn new(cfg: Config, rng: &mut Rng) -> Result<Self> {
        Self::new_with_device(cfg, rng, Device::Auto)
    }

    /// Initializes the model on a specific [`Device`], honoring CPU fallback
    /// when requested. Weights are initialized deterministically from `rng` on
    /// the host and uploaded to the GPU, so CPU and GPU start identically.
    pub fn new_with_device(cfg: Config, rng: &mut Rng, device: Device) -> Result<Self> {
        cfg.validate()?;
        let params = ModelParams::new(&cfg, rng);
        Self::from_params(cfg, params, device)
    }

    fn from_params(cfg: Config, params: ModelParams, device: Device) -> Result<Self> {
        let active = device.resolve()?;
        let backend = match active {
            ActiveDevice::Cpu => Backend::Cpu(CpuModel::new(cfg, params)),
            #[cfg(feature = "gpu")]
            active @ ActiveDevice::Gpu { .. } => {
                match GpuModel::new(cfg, &params, active.clone()) {
                    Ok(model) => Backend::Gpu(model),
                    Err(err) if device.allows_cpu_fallback() => {
                        eprintln!("patina-lm: GPU init failed ({err}); falling back to CPU");
                        Backend::Cpu(CpuModel::new(cfg, params))
                    }
                    Err(err) => return Err(err),
                }
            }
            #[cfg(not(feature = "gpu"))]
            ActiveDevice::Gpu { .. } => {
                return Err(Error::GpuUnavailable(
                    "compiled without the `gpu` feature".into(),
                ))
            }
        };
        let active = match &backend {
            Backend::Cpu(_) => ActiveDevice::Cpu,
            #[cfg(feature = "gpu")]
            Backend::Gpu(m) => m.info.clone(),
        };
        Ok(Self {
            backend,
            requested: device,
            active,
        })
    }

    pub fn config(&self) -> &Config {
        match &self.backend {
            Backend::Cpu(m) => &m.cfg,
            #[cfg(feature = "gpu")]
            Backend::Gpu(m) => &m.cfg,
        }
    }

    /// The device selection passed when creating or last changing this model.
    pub fn requested_device(&self) -> Device {
        self.requested
    }

    /// The compute device actually in use.
    pub fn active_device(&self) -> &ActiveDevice {
        &self.active
    }

    /// Moves the model (including trained weights and optimizer state) to
    /// another device, preserving parameters across the transfer.
    pub fn to_device(&mut self, device: Device) -> Result<()> {
        let active = device.resolve()?;
        if active == self.active {
            self.requested = device;
            return Ok(());
        }
        let params = match &self.backend {
            Backend::Cpu(m) => m.params.clone(),
            #[cfg(feature = "gpu")]
            Backend::Gpu(m) => m.export_params()?,
        };
        *self = Self::from_params(*self.config(), params, device)?;
        Ok(())
    }

    /// Total number of trainable scalar parameters.
    pub fn parameter_count(&self) -> usize {
        match &self.backend {
            Backend::Cpu(m) => m.params.parameter_count(),
            #[cfg(feature = "gpu")]
            Backend::Gpu(m) => m.params.all().map(|p| p.len).sum(),
        }
    }

    /// Clears accumulated gradients on every parameter.
    pub fn zero_grad(&mut self) {
        match &mut self.backend {
            Backend::Cpu(m) => m.params.zero_grad(),
            #[cfg(feature = "gpu")]
            Backend::Gpu(m) => m.zero_grad(),
        }
    }

    /// Multiplies all accumulated gradients by `scale` (e.g. `1.0 / batch_size`).
    pub fn scale_gradients(&mut self, scale: f32) {
        match &mut self.backend {
            Backend::Cpu(m) => m.params.scale_grad(scale),
            #[cfg(feature = "gpu")]
            Backend::Gpu(m) => m.scale_gradients(scale),
        }
    }

    /// Applies an AdamW update using the accumulated gradients.
    ///
    /// `step` is the 1-based optimization step used for bias correction.
    pub fn step_adamw(&mut self, opt: &Optimizer, step: usize) {
        match &mut self.backend {
            Backend::Cpu(m) => m.params.step_adamw(opt, step),
            #[cfg(feature = "gpu")]
            Backend::Gpu(m) => m.step_adamw(opt, step),
        }
    }

    /// Runs the causal forward pass and returns logits of shape `[T, vocab_size]`.
    pub fn forward(&self, tokens: &[usize]) -> Result<Vec<f32>> {
        validate_tokens(self.config(), tokens)?;
        match &self.backend {
            Backend::Cpu(m) => m.forward(tokens),
            #[cfg(feature = "gpu")]
            Backend::Gpu(m) => m.forward(tokens),
        }
    }

    /// Average cross-entropy loss on response tokens, without updating gradients.
    pub fn loss(&self, sample: &TrainingSample) -> Result<f32> {
        validate_sample(self.config(), sample)?;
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
    /// parameters. Call [`zero_grad`](Self::zero_grad) first when starting a
    /// new batch; gradients are not scaled by batch size here.
    pub fn loss_and_backward(&mut self, sample: &TrainingSample) -> Result<f32> {
        validate_sample(self.config(), sample)?;
        match &mut self.backend {
            Backend::Cpu(m) => m.loss_and_backward(sample),
            #[cfg(feature = "gpu")]
            Backend::Gpu(m) => m.loss_and_backward(sample),
        }
    }

    /// Runs one full mini-batch: zero gradients, accumulate response losses,
    /// average gradients, apply AdamW, and return the average loss.
    pub fn train_batch(
        &mut self,
        samples: &[TrainingSample],
        opt: &Optimizer,
        step: usize,
    ) -> Result<f32> {
        if samples.is_empty() {
            return Err(Error::EmptyBatch);
        }
        self.zero_grad();
        let mut total_loss = 0.0;
        for sample in samples {
            total_loss += self.loss_and_backward(sample)?;
        }
        let batch_scale = 1.0 / (samples.len() as f32);
        self.scale_gradients(batch_scale);
        self.step_adamw(opt, step);
        Ok(total_loss * batch_scale)
    }

    /// Generates response token ids from a prompt encoding, stopping at
    /// `eos_id`, `max_new_tokens`, or the context limit.
    ///
    /// A temperature of `0.0` selects greedy argmax decoding; positive values
    /// scale the logits before categorical sampling.
    pub fn generate_tokens(
        &self,
        prompt_ids: &[usize],
        eos_id: usize,
        max_new_tokens: usize,
        temperature: f32,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(Error::InvalidTemperature(temperature));
        }
        validate_tokens(self.config(), prompt_ids)?;

        let prompt_len = prompt_ids.len();
        let v_size = self.config().vocab_size;
        let mut ids = prompt_ids.to_vec();

        for _ in 0..max_new_tokens {
            if ids.len() >= self.config().max_seq_len {
                break;
            }
            let logits = self.forward(&ids)?;
            let last_offset = (ids.len() - 1) * v_size;
            let next_id = sample_next(
                &logits[last_offset..last_offset + v_size],
                temperature,
                eos_id,
                rng,
            );
            if next_id == eos_id {
                break;
            }
            ids.push(next_id);
        }

        Ok(ids[prompt_len..].to_vec())
    }

    /// Encodes `prompt` with `tokenizer`, generates a response, and decodes it.
    pub fn generate(
        &self,
        tokenizer: &Tokenizer,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        rng: &mut Rng,
    ) -> Result<String> {
        let ids = tokenizer.encode_prompt(prompt);
        let generated =
            self.generate_tokens(&ids, tokenizer.eos_id(), max_new_tokens, temperature, rng)?;
        Ok(tokenizer.decode(&generated))
    }
}
