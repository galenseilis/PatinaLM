//! Trains a tiny causal transformer on a prompt-response corpus of shell tasks
//! and samples replies to unseen prompts.
//!
//! Run with: `cargo run --release --example prompt_response`
//!
//! Optionally pass a device selector: `auto` (default), `cpu`, `gpu`, `amd`,
//! `nvidia`, `gpu:cpu`, or `amd:cpu` (the suffix enables CPU fallback).

use patina_lm::{available_devices, Dataset, Device, Optimizer, PromptResponseLM, Rng};

fn main() -> patina_lm::Result<()> {
    let pairs: Vec<(&str, &str)> = vec![
        ("List the files in the current working directory.", "ls"),
        ("List the files in the current working directory.", "ls ."),
        ("List the files in the home directory.", "ls ~"),
        (
            "Show a tree diagram of files and directories where the root of the tree is the current directory.",
            "tree",
        ),
        (
            "Show a tree diagram of files and directories where the root of the tree is the home directory.",
            "tree ~",
        ),
        ("Print the help information for ls command.", "ls --help"),
        ("Open the man page for ls.", "man ls"),
        (
            "Use cat with a here doc to write a Python script which prints 'Hello, world'.",
            "cat << 'EOF' > \"hello.py\"
#!/usr/bin/env python3

def main() -> None:
    print(\"Hello, World!\")

if __name__ == \"__main__\":
    main()
EOF",
        ),
    ];

    let device = match std::env::args().nth(1).as_deref() {
        None | Some("auto") => Device::Auto,
        Some("cpu") => Device::Cpu,
        Some("gpu") => Device::gpu(),
        Some("gpu:cpu") => Device::gpu().fallback_to_cpu(),
        Some("amd") => Device::amd(),
        Some("amd:cpu") => Device::amd().fallback_to_cpu(),
        Some("nvidia") => Device::nvidia(),
        Some("nvidia:cpu") => Device::nvidia().fallback_to_cpu(),
        Some(other) => {
            eprintln!(
                "unknown device '{other}'; expected auto, cpu, gpu, amd, nvidia, or <gpu|amd|nvidia>:cpu"
            );
            std::process::exit(2);
        }
    };

    let dataset = Dataset::from_pairs(&pairs)?;
    let cfg = dataset.config(48, 4, 2, 128, 16)?;
    let mut rng = Rng::new(42);
    let mut model = PromptResponseLM::new_with_device(cfg, &mut rng, device)?;

    let epochs = 260;
    let opt = Optimizer {
        learning_rate: 3e-3,
        weight_decay: 1e-3,
        ..Optimizer::default()
    };

    println!(
        "Vocab size: {} | Context window: {} | Training pairs: {} | Device: {}",
        model.config().vocab_size,
        model.config().max_seq_len,
        dataset.len(),
        model.active_device().describe()
    );
    eprintln!(
        "Available devices: {}",
        available_devices()
            .iter()
            .map(|d| d.describe())
            .collect::<Vec<_>>()
            .join(", ")
    );

    for epoch in 1..=epochs {
        let loss = model.train_batch(dataset.samples(), &opt, epoch)?;
        println!("Epoch {:>3}/{} | Response Loss: {:.4}", epoch, epochs, loss);
    }

    println!("\n--- Prompt-Response Inference ---");
    let test_prompts = [
        "Show the contents of the current directory",
        "Write a \"Hello World\" Python script.",
    ];

    for prompt in test_prompts {
        let reply = model.generate(dataset.tokenizer(), prompt, 32, 0.1, &mut rng)?;
        println!("Prompt:   {}\nResponse: {}\n", prompt, reply);
    }

    Ok(())
}
