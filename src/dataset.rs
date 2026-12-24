use crate::{Error, Result, Tokenizer};

/// An encoded prompt-response training example.
///
/// `tokens` is `[<BOS>, prompt chars..., <SEP>, response chars..., <EOS>]`.
/// The model predicts the next token at every position, but the training loss
/// only includes targets at indices `>= response_start`, i.e. the response
/// characters and the final `<EOS>` token. Prompt and `<SEP>` tokens are
/// treated as context only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingSample {
    pub tokens: Vec<usize>,
    pub response_start: usize,
}

impl TrainingSample {
    /// Creates a sample from encoded token ids and the index of the first
    /// response token whose prediction contributes to the loss.
    pub fn new(tokens: Vec<usize>, response_start: usize) -> Self {
        Self {
            tokens,
            response_start,
        }
    }

    /// Number of tokens in the sequence, including control tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// A corpus of prompt-response pairs encoded with its own character tokenizer.
#[derive(Debug, Clone)]
pub struct Dataset {
    tokenizer: Tokenizer,
    samples: Vec<TrainingSample>,
}

impl Dataset {
    /// Builds a character vocabulary from all prompt and response characters in
    /// `pairs` and encodes every pair into a [`TrainingSample`].
    pub fn from_pairs<P: AsRef<str>, R: AsRef<str>>(pairs: &[(P, R)]) -> Result<Self> {
        let tokenizer = Tokenizer::from_corpus(pairs)?;
        let samples = pairs
            .iter()
            .map(|(p, r)| tokenizer.encode_pair(p.as_ref(), r.as_ref()))
            .collect();
        Ok(Self { tokenizer, samples })
    }

    /// Creates a dataset from already-encoded samples and a tokenizer.
    pub fn new(tokenizer: Tokenizer, samples: Vec<TrainingSample>) -> Self {
        Self { tokenizer, samples }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn samples(&self) -> &[TrainingSample] {
        &self.samples
    }

    /// Length of the longest encoded sample. Useful for choosing
    /// `Config::max_seq_len` (add room for generated tokens).
    pub fn max_len(&self) -> usize {
        self.samples
            .iter()
            .map(TrainingSample::len)
            .max()
            .unwrap_or(0)
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Returns the vocab size required to represent this dataset.
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    /// Builds a model `Config` sized for this dataset, with `extra_context`
    /// additional token positions for generation and the given architecture
    /// hyperparameters.
    pub fn config(
        &self,
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        d_ff: usize,
        extra_context: usize,
    ) -> Result<crate::Config> {
        let cfg = crate::Config {
            vocab_size: self.vocab_size(),
            max_seq_len: self.max_len() + extra_context,
            d_model,
            n_heads,
            n_layers,
            d_ff,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Checks that every sample fits within `max_seq_len` and has valid token ids.
    pub fn validate(&self, max_seq_len: usize, vocab_size: usize) -> Result<()> {
        for sample in &self.samples {
            if sample.len() > max_seq_len {
                return Err(Error::SequenceTooLong {
                    got: sample.len(),
                    max: max_seq_len,
                });
            }
            if sample.response_start > sample.len() {
                return Err(Error::InvalidResponseStart {
                    response_start: sample.response_start,
                    len: sample.len(),
                });
            }
            for &id in &sample.tokens {
                if id >= vocab_size {
                    return Err(Error::TokenOutOfRange { id, vocab_size });
                }
            }
        }
        Ok(())
    }
}
