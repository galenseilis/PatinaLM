//! A small causal transformer crate for prompt-response modeling.
//!
//! `patina-lm` provides a character-level tokenizer, a dataset encoder, a
//! GPT-style transformer with hand-written forward and backward passes, and
//! an AdamW optimizer. Training and generation run on a GPU by default (AMD
//! prioritized, NVIDIA and other Vulkan GPUs supported) with automatic CPU
//! fallback, or on an explicitly selected device.
//!
//! # Quick start
//! ```
//! use patina_lm::{Dataset, Optimizer, PromptResponseLM, Rng};
//!
//! let pairs = [("greet", "hello"), ("farewell", "bye")];
//! let dataset = Dataset::from_pairs(&pairs)?;
//! let cfg = dataset.config(16, 2, 1, 32, 8)?;
//! let mut rng = Rng::new(42);
//! let mut model = PromptResponseLM::new(cfg, &mut rng)?;
//! println!("device: {}", model.active_device().describe());
//!
//! for step in 1..=5 {
//!     let loss = model.train_batch(dataset.samples(), &Optimizer::default(), step)?;
//!     println!("step {step}: loss {loss:.4}");
//! }
//! let reply = model.generate(dataset.tokenizer(), "greet", 12, 0.1, &mut rng)?;
//! # Ok::<(), patina_lm::Error>(())
//! ```
//!
//! See `examples/prompt_response.rs` for the full shell-command demo and
//! `patina_lm::Device` for explicit device selection.

mod common;
mod config;
mod cpu;
mod dataset;
mod device;
mod error;
#[cfg(feature = "gpu")]
mod gpu;
mod math;
mod model;
mod optimizer;
mod param;
mod rng;
mod tokenizer;

pub use config::Config;
pub use dataset::{Dataset, TrainingSample};
pub use device::{available_devices, ActiveDevice, Device, GpuVendor};
pub use error::{Error, Result};
pub use model::PromptResponseLM;
pub use optimizer::Optimizer;
pub use rng::Rng;
pub use tokenizer::Tokenizer;
