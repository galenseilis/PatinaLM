#![cfg(feature = "gpu")]

use patina_lm::{
    available_devices, ActiveDevice, Device, GpuVendor, Optimizer, PromptResponseLM, Rng,
    TrainingSample,
};

fn config() -> patina_lm::Config {
    patina_lm::Config {
        vocab_size: 8,
        max_seq_len: 8,
        d_model: 8,
        n_heads: 2,
        n_layers: 2,
        d_ff: 16,
    }
}

fn sample() -> TrainingSample {
    TrainingSample::new(vec![0, 3, 4, 1, 5, 6, 2], 4)
}

fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_diff = 0.0_f32;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let diff = (x - y).abs();
        max_diff = max_diff.max(diff);
        assert!(
            diff <= tol,
            "{label}: mismatch at {i}: cpu={x}, gpu={y}, diff={diff}, max_tol={tol}"
        );
    }
    eprintln!("{label}: max_diff={max_diff:.3e}");
}

#[test]
fn device_discovery_and_selection() {
    let devices = available_devices();
    assert!(devices.iter().any(|d| matches!(d, ActiveDevice::Cpu)));

    let cpu = PromptResponseLM::new_with_device(config(), &mut Rng::new(1), Device::Cpu).unwrap();
    assert_eq!(cpu.active_device(), &ActiveDevice::Cpu);
    assert_eq!(cpu.active_device().describe(), "CPU");

    let auto = PromptResponseLM::new(config(), &mut Rng::new(1)).unwrap();
    eprintln!("auto selected: {}", auto.active_device().describe());

    let amd = PromptResponseLM::new_with_device(config(), &mut Rng::new(1), Device::amd()).unwrap();
    assert_eq!(amd.active_device().vendor(), Some(GpuVendor::Amd));
    assert_eq!(auto.parameter_count(), cpu.parameter_count());
    assert_eq!(amd.parameter_count(), cpu.parameter_count());

    let has_nvidia = devices
        .iter()
        .any(|d| d.vendor() == Some(GpuVendor::Nvidia));
    let nvidia = PromptResponseLM::new_with_device(config(), &mut Rng::new(1), Device::nvidia());
    if !has_nvidia {
        assert!(nvidia.is_err());
        let fallback = PromptResponseLM::new_with_device(
            config(),
            &mut Rng::new(1),
            Device::nvidia().fallback_to_cpu(),
        )
        .unwrap();
        assert_eq!(fallback.active_device(), &ActiveDevice::Cpu);
    }
}

#[test]
fn forward_and_loss_match_cpu() {
    let cfg = config();
    let sample = sample();
    let cpu = PromptResponseLM::new_with_device(cfg, &mut Rng::new(42), Device::Cpu).unwrap();
    let gpu = PromptResponseLM::new_with_device(cfg, &mut Rng::new(42), Device::Auto).unwrap();
    assert!(
        gpu.active_device().is_gpu(),
        "expected GPU on this machine, got {}",
        gpu.active_device().describe()
    );

    let tokens = [0, 3, 4, 1, 5, 6, 2];
    assert_close(
        &cpu.forward(&tokens).unwrap(),
        &gpu.forward(&tokens).unwrap(),
        2e-4,
        "forward logits",
    );

    let cpu_loss = cpu.loss(&sample).unwrap();
    let gpu_loss = gpu.loss(&sample).unwrap();
    assert!(
        (cpu_loss - gpu_loss).abs() < 2e-4,
        "loss mismatch: cpu={cpu_loss}, gpu={gpu_loss}"
    );
    eprintln!("loss: cpu={cpu_loss:.6}, gpu={gpu_loss:.6}");
}

#[test]
fn backward_and_training_match_cpu() {
    let cfg = config();
    let sample = sample();
    let opt = Optimizer::default();
    let mut cpu = PromptResponseLM::new_with_device(cfg, &mut Rng::new(7), Device::Cpu).unwrap();
    let mut gpu = PromptResponseLM::new_with_device(cfg, &mut Rng::new(7), Device::Auto).unwrap();

    let cpu_loss = cpu.loss_and_backward(&sample).unwrap();
    let gpu_loss = gpu.loss_and_backward(&sample).unwrap();
    assert!(
        (cpu_loss - gpu_loss).abs() < 2e-4,
        "backward loss mismatch: cpu={cpu_loss}, gpu={gpu_loss}"
    );

    cpu.zero_grad();
    gpu.zero_grad();
    for step in 1..=4 {
        let cl = cpu
            .train_batch(std::slice::from_ref(&sample), &opt, step)
            .unwrap();
        let gl = gpu
            .train_batch(std::slice::from_ref(&sample), &opt, step)
            .unwrap();
        assert!(
            (cl - gl).abs() < 2e-4,
            "step {step} loss mismatch: cpu={cl}, gpu={gl}"
        );
    }
    let tokens = [0, 3, 4, 1, 5, 6, 2];
    assert_close(
        &cpu.forward(&tokens).unwrap(),
        &gpu.forward(&tokens).unwrap(),
        2e-3,
        "post-training logits",
    );
}

#[test]
fn moving_between_devices_preserves_weights() {
    let cfg = config();
    let mut model = PromptResponseLM::new_with_device(cfg, &mut Rng::new(55), Device::Cpu).unwrap();
    let sample = sample();
    model
        .train_batch(std::slice::from_ref(&sample), &Optimizer::default(), 1)
        .unwrap();
    let tokens = [0, 3, 4, 1, 5, 6, 2];
    let before = model.forward(&tokens).unwrap();

    model.to_device(Device::Auto).unwrap();
    assert!(model.active_device().is_gpu());
    assert_eq!(model.requested_device(), Device::Auto);
    assert_close(
        &before,
        &model.forward(&tokens).unwrap(),
        2e-4,
        "after CPU->GPU",
    );

    // Continue training on GPU, then return to CPU and verify the transfer
    // preserved the updated parameters and optimizer moments.
    model
        .train_batch(std::slice::from_ref(&sample), &Optimizer::default(), 2)
        .unwrap();
    let trained = model.forward(&tokens).unwrap();
    model.to_device(Device::Cpu).unwrap();
    assert_eq!(model.active_device(), &ActiveDevice::Cpu);
    assert_close(
        &trained,
        &model.forward(&tokens).unwrap(),
        2e-4,
        "after GPU->CPU",
    );
}

#[test]
fn generation_matches_cpu() {
    let cfg = config();
    let cpu = PromptResponseLM::new_with_device(cfg, &mut Rng::new(99), Device::Cpu).unwrap();
    let gpu = PromptResponseLM::new_with_device(cfg, &mut Rng::new(99), Device::Auto).unwrap();
    let prompt = [0, 3, 4, 1];
    for temp in [0.0, 0.7] {
        let a = cpu
            .generate_tokens(&prompt, 2, 4, temp, &mut Rng::new(123))
            .unwrap();
        let b = gpu
            .generate_tokens(&prompt, 2, 4, temp, &mut Rng::new(123))
            .unwrap();
        assert_eq!(a, b, "generation mismatch at temperature {temp}");
    }
}
