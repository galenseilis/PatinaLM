/// Hyperparameters for the AdamW optimizer.
///
/// The default values are `lr = 3e-3`, `weight_decay = 1e-3`,
/// `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, matching the original demo.
/// Layer-norm gains are never weight-decayed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Optimizer {
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

impl Default for Optimizer {
    fn default() -> Self {
        Self {
            learning_rate: 3e-3,
            weight_decay: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }
}
