use crate::{Error, Result};

/// Architecture and context-window hyperparameters for [`PromptResponseLM`](crate::PromptResponseLM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// Number of tokens in the vocabulary (must match the tokenizer).
    pub vocab_size: usize,
    /// Maximum sequence length the positional embeddings support.
    pub max_seq_len: usize,
    /// Embedding / residual stream width (`d_model` must be a multiple of `n_heads`).
    pub d_model: usize,
    /// Number of attention heads.
    pub n_heads: usize,
    /// Number of causal transformer blocks.
    pub n_layers: usize,
    /// Hidden width of the feed-forward network.
    pub d_ff: usize,
}

impl Config {
    /// Checks all fields for consistency.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size < 3 {
            return Err(Error::InvalidConfig(
                "vocab_size must be at least 3 (BOS/SEP/EOS)",
            ));
        }
        if self.max_seq_len == 0 {
            return Err(Error::InvalidConfig("max_seq_len must be positive"));
        }
        if self.d_model == 0 {
            return Err(Error::InvalidConfig("d_model must be positive"));
        }
        if self.n_heads == 0 || !self.d_model.is_multiple_of(self.n_heads) {
            return Err(Error::InvalidConfig(
                "d_model must be a positive multiple of n_heads",
            ));
        }
        if self.n_layers == 0 {
            return Err(Error::InvalidConfig("n_layers must be positive"));
        }
        if self.d_ff == 0 {
            return Err(Error::InvalidConfig("d_ff must be positive"));
        }
        Ok(())
    }
}
