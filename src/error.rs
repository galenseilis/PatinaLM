use std::fmt;

/// Result type used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors produced by configuration, encoding, training, and generation.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A [`Config`](crate::Config) field is invalid or inconsistent.
    InvalidConfig(&'static str),
    /// A tokenizer or dataset was built from an empty corpus.
    EmptyCorpus,
    /// No samples were given to [`train_batch`](crate::PromptResponseLM::train_batch).
    EmptyBatch,
    /// A token sequence is empty.
    EmptySequence,
    /// A token sequence exceeds `Config::max_seq_len`.
    SequenceTooLong { got: usize, max: usize },
    /// A token id is out of range for the model's vocabulary.
    TokenOutOfRange { id: usize, vocab_size: usize },
    /// The response start index is outside the token sequence.
    InvalidResponseStart { response_start: usize, len: usize },
    /// A generation temperature was negative or non-finite.
    InvalidTemperature(f32),
    /// No suitable GPU was available for an explicitly requested GPU device.
    GpuUnavailable(String),
    /// A GPU driver / runtime error occurred.
    Gpu(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidConfig(msg) => write!(f, "invalid model configuration: {msg}"),
            Error::EmptyCorpus => write!(f, "cannot build a tokenizer from an empty corpus"),
            Error::EmptyBatch => write!(f, "cannot train on an empty batch"),
            Error::EmptySequence => write!(f, "token sequence must not be empty"),
            Error::SequenceTooLong { got, max } => {
                write!(f, "sequence length {got} exceeds context window {max}")
            }
            Error::TokenOutOfRange { id, vocab_size } => {
                write!(
                    f,
                    "token id {id} is outside vocabulary of size {vocab_size}"
                )
            }
            Error::InvalidResponseStart {
                response_start,
                len,
            } => write!(
                f,
                "response start {response_start} is outside token sequence of length {len}"
            ),
            Error::InvalidTemperature(temp) => {
                write!(f, "temperature must be finite and non-negative, got {temp}")
            }
            Error::GpuUnavailable(msg) => write!(f, "GPU unavailable: {msg}"),
            Error::Gpu(msg) => write!(f, "GPU error: {msg}"),
        }
    }
}

impl std::error::Error for Error {}
