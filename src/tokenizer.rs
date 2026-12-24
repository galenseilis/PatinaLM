use std::collections::{BTreeSet, HashMap};

use crate::{Error, Result, TrainingSample};

/// Simple character-level tokenizer with three control tokens:
/// `<BOS>` (0), `<SEP>` (1), `<EOS>` (2).
///
/// All characters appearing in the corpus are sorted into a stable vocabulary
/// after the control tokens. Characters not present in the vocabulary are
/// skipped when encoding new text, so prompts may contain unseen characters.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    stoi: HashMap<String, usize>,
    itos: Vec<String>,
    bos_id: usize,
    sep_id: usize,
    eos_id: usize,
}

impl Tokenizer {
    pub const BOS: &'static str = "<BOS>";
    pub const SEP: &'static str = "<SEP>";
    pub const EOS: &'static str = "<EOS>";

    /// Builds a tokenizer whose vocabulary covers every character in `pairs`.
    pub fn from_corpus<P: AsRef<str>, R: AsRef<str>>(pairs: &[(P, R)]) -> Result<Self> {
        if pairs.is_empty() {
            return Err(Error::EmptyCorpus);
        }
        let mut itos = vec![
            Self::BOS.to_string(),
            Self::SEP.to_string(),
            Self::EOS.to_string(),
        ];
        let mut chars = BTreeSet::new();
        for (p, r) in pairs {
            for ch in p.as_ref().chars().chain(r.as_ref().chars()) {
                chars.insert(ch.to_string());
            }
        }
        itos.extend(chars);

        let mut stoi = HashMap::new();
        for (i, tok) in itos.iter().enumerate() {
            stoi.insert(tok.clone(), i);
        }

        Ok(Self {
            bos_id: 0,
            sep_id: 1,
            eos_id: 2,
            stoi,
            itos,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.itos.len()
    }

    pub fn bos_id(&self) -> usize {
        self.bos_id
    }

    pub fn sep_id(&self) -> usize {
        self.sep_id
    }

    pub fn eos_id(&self) -> usize {
        self.eos_id
    }

    /// Looks up the id of a single token string (including control tokens).
    pub fn id(&self, token: &str) -> Option<usize> {
        self.stoi.get(token).copied()
    }

    /// Looks up the string for a token id.
    pub fn token(&self, id: usize) -> Option<&str> {
        self.itos.get(id).map(String::as_str)
    }

    /// Encodes a plain text as character token ids, skipping unknown characters.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .filter_map(|ch| self.stoi.get(&ch.to_string()).copied())
            .collect()
    }

    /// Encodes a prompt-response pair as `[BOS, prompt..., SEP, response..., EOS]`.
    pub fn encode_pair(&self, prompt: &str, response: &str) -> TrainingSample {
        let mut ids = vec![self.bos_id];
        ids.extend(self.encode(prompt));
        ids.push(self.sep_id);
        let response_start = ids.len();
        ids.extend(self.encode(response));
        ids.push(self.eos_id);
        TrainingSample::new(ids, response_start)
    }

    /// Encodes a prompt for inference as `[BOS, prompt..., SEP]`.
    pub fn encode_prompt(&self, prompt: &str) -> Vec<usize> {
        let mut ids = vec![self.bos_id];
        ids.extend(self.encode(prompt));
        ids.push(self.sep_id);
        ids
    }

    /// Decodes token ids into a string, omitting control tokens.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut out = String::new();
        for &id in ids {
            if id == self.bos_id || id == self.sep_id || id == self.eos_id {
                continue;
            }
            if let Some(tok) = self.itos.get(id) {
                out.push_str(tok);
            }
        }
        out
    }
}
