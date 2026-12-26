# PatinaLM

A small causal transformer crate written in Rust, with hand-written forward and
backward passes and AdamW optimization. It grew out of a single-file
prompt-response demo; the reusable implementation now lives in `src/` and the
original demonstration is in `examples/prompt_response.rs`.

Training and generation use the GPU by default via `wgpu` Vulkan compute shaders
(WGSL): AMD is prioritized (RADV), NVIDIA (NVK / proprietary Vulkan) and other
Vulkan GPUs also work, and CPU execution is available as an automatic or explicit
fallback. The CPU backend is pure Rust with zero dependencies.

## Features

- `Tokenizer`: character-level vocabulary with `<BOS>`, `<SEP>`, `<EOS>` control
  tokens built from a prompt-response corpus.
- `Dataset` / `TrainingSample`: encodes pairs into token sequences with
  response-only loss masking and config helpers.
- `PromptResponseLM`: GPT-style transformer (RMSNorm, causal multi-head
  attention, GELU feed-forward blocks) with `forward`, `loss`,
  `loss_and_backward`, `train_batch`, and `generate`.
- `Optimizer`: AdamW hyperparameters; `Rng`: deterministic XorShift64 generator
  for reproducible initialization and sampling.
- `Error` / `Result`: validated configs, sequences, and temperatures.
- `Device` / `ActiveDevice` / `available_devices`: GPU selection (AMD first,
  then NVIDIA), explicit vendor selection, CPU fallback, and live device
  migration via `PromptResponseLM::to_device`.

## Running the example

```sh
cargo run --release --example prompt_response            # GPU by default (CPU fallback)
cargo run --release --example prompt_response cpu        # force CPU
cargo run --release --example prompt_response amd        # require an AMD GPU
cargo run --release --example prompt_response nvidia:cpu # prefer NVIDIA, fall back to CPU
```

This trains on the shell-command corpus from the original script for 260 epochs
and prints the loss curve plus two generated responses.

## Library usage

```rust
use patina_lm::{Dataset, Optimizer, PromptResponseLM, Rng};

let pairs = [("greet", "hello"), ("farewell", "bye")];
let dataset = Dataset::from_pairs(&pairs)?;
let cfg = dataset.config(16, 2, 1, 32, 8)?;

let mut rng = Rng::new(42);
let mut model = PromptResponseLM::new(cfg, &mut rng)?;

for step in 1..=50 {
    let loss = model.train_batch(dataset.samples(), &Optimizer::default(), step)?;
    println!("step {step}: loss {loss:.4}");
}

let reply = model.generate(dataset.tokenizer(), "greet", 12, 0.1, &mut rng)?;
println!("{reply}");
# Ok::<(), patina_lm::Error>(())
```

### Device selection

```rust
use patina_lm::{Device, PromptResponseLM};

// Default: best available GPU (AMD prioritized), falling back to CPU.
let model = PromptResponseLM::new(cfg, &mut rng)?;

// Explicit device choices, via `new_with_device`:
let cpu = PromptResponseLM::new_with_device(cfg, &mut rng, Device::Cpu)?;
let amd = PromptResponseLM::new_with_device(cfg, &mut rng, Device::amd())?;
let nvidia_or_cpu =
    PromptResponseLM::new_with_device(cfg, &mut rng, Device::nvidia().fallback_to_cpu())?;

// Move a trained model (weights + AdamW moments) between devices:
model.to_device(Device::Cpu)?;
println!("{}", model.active_device().describe());
```

GPU and CPU share identical weight initialization for a given seed, and only
token ids, scalar losses, and one logits row per generated token cross the
CPU↔GPU boundary, so sampling remains deterministic. Disable the GPU backend at
compile time with `--no-default-features` (or drop the default `gpu` feature).

`Config` and `Optimizer` fields are public for architecture tuning. Generation
accepts `temperature > 0` for sampling or `0.0` for greedy argmax decoding.
Training is full-batch gradient descent by default: pass a slice of samples to
`train_batch`, or accumulate gradients manually with `loss_and_backward`,
`scale_gradients`, `zero_grad`, and `step_adamw`.

## License

Apache-2.0 (see `./LICENSE`).
