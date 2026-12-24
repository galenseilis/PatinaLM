use patina_lm::{
    Config, Dataset, Error, Optimizer, PromptResponseLM, Rng, Tokenizer, TrainingSample,
};

fn small_setup(seed: u64) -> (Dataset, PromptResponseLM) {
    let pairs = [
        ("hello", "hi"),
        ("bye", "goodbye"),
        ("color", "blue"),
        ("number", "seven"),
    ];
    let dataset = Dataset::from_pairs(&pairs).unwrap();
    let cfg = dataset.config(16, 2, 1, 32, 8).unwrap();
    let model = PromptResponseLM::new(cfg, &mut Rng::new(seed)).unwrap();
    (dataset, model)
}

#[test]
fn tokenizer_round_trips_and_orders_vocab() {
    let tok = Tokenizer::from_corpus(&[("ab", "c"), ("bc", "a")]).unwrap();
    assert_eq!(tok.vocab_size(), 6); // 3 control tokens + 'a', 'b', 'c'
    assert_eq!(tok.id(Tokenizer::BOS), Some(tok.bos_id()));
    assert_eq!(tok.id(Tokenizer::SEP), Some(tok.sep_id()));
    assert_eq!(tok.id(Tokenizer::EOS), Some(tok.eos_id()));
    assert_eq!(tok.token(tok.bos_id()), Some("<BOS>"));
    assert_eq!(tok.token(tok.sep_id()), Some("<SEP>"));
    assert_eq!(tok.token(tok.eos_id()), Some("<EOS>"));
    assert_eq!(tok.encode("abc"), vec![3, 4, 5]);

    let sample = tok.encode_pair("ab", "ca");
    assert_eq!(sample.tokens, vec![0, 3, 4, 1, 5, 3, 2]);
    assert_eq!(sample.response_start, 4);
    assert_eq!(tok.decode(&sample.tokens), "abca");
    assert_eq!(tok.encode_prompt("ab"), vec![0, 3, 4, 1]);
    assert_eq!(tok.decode(&tok.encode_prompt("ab")), "ab");
    assert_eq!(tok.encode("XYZ"), Vec::<usize>::new());
}

#[test]
fn config_validation_rejects_inconsistent_shapes() {
    let base = Config {
        vocab_size: 8,
        max_seq_len: 16,
        d_model: 8,
        n_heads: 2,
        n_layers: 1,
        d_ff: 16,
    };
    assert!(base.validate().is_ok());
    assert!(Config {
        vocab_size: 2,
        ..base
    }
    .validate()
    .is_err());
    assert!(Config {
        max_seq_len: 0,
        ..base
    }
    .validate()
    .is_err());
    assert!(Config { d_model: 7, ..base }.validate().is_err());
    assert!(Config { n_heads: 0, ..base }.validate().is_err());
    assert!(Config {
        n_layers: 0,
        ..base
    }
    .validate()
    .is_err());
    assert!(Config { d_ff: 0, ..base }.validate().is_err());
}

#[test]
fn training_reduces_loss_and_generation_is_reproducible() {
    let (dataset, mut model) = small_setup(42);
    let opt = Optimizer::default();
    let initial = model.train_batch(dataset.samples(), &opt, 1).unwrap();

    for step in 2..=80 {
        model.train_batch(dataset.samples(), &opt, step).unwrap();
    }
    let final_loss = model.loss(&dataset.samples()[0]).unwrap();
    assert!(
        final_loss < initial / 2.0,
        "expected loss to decrease substantially: {initial} -> {final_loss}"
    );

    let mut rng1 = Rng::new(99);
    let mut rng2 = Rng::new(99);
    let a = model
        .generate(dataset.tokenizer(), "hello", 10, 0.1, &mut rng1)
        .unwrap();
    let b = model
        .generate(dataset.tokenizer(), "hello", 10, 0.1, &mut rng2)
        .unwrap();
    assert_eq!(a, b);

    // Greedy decoding must not consume randomness or error.
    let greedy = model
        .generate(dataset.tokenizer(), "bye", 10, 0.0, &mut rng1)
        .unwrap();
    assert!(!greedy.is_empty());
}

#[test]
fn errors_are_reported_instead_of_panicking() {
    assert!(matches!(
        Tokenizer::from_corpus::<&str, &str>(&[]),
        Err(Error::EmptyCorpus)
    ));
    assert!(matches!(
        Dataset::from_pairs::<&str, &str>(&[]),
        Err(Error::EmptyCorpus)
    ));

    let (dataset, mut model) = small_setup(1);
    assert_eq!(
        model.train_batch(&[], &Optimizer::default(), 1),
        Err(Error::EmptyBatch)
    );

    let bad_sample = TrainingSample::new(vec![0, 3, 1, 2], 4);
    assert!(matches!(
        model.loss(&bad_sample),
        Err(Error::InvalidResponseStart { .. })
    ));

    let too_long = TrainingSample::new(vec![0; model.config().max_seq_len + 2], 1);
    assert!(matches!(
        model.loss(&too_long),
        Err(Error::SequenceTooLong { .. })
    ));
    assert!(matches!(
        model.forward(&vec![0; model.config().max_seq_len + 1]),
        Err(Error::SequenceTooLong { .. })
    ));

    let bad_token = vec![model.config().vocab_size];
    assert!(matches!(
        model.forward(&bad_token),
        Err(Error::TokenOutOfRange { .. })
    ));
    assert_eq!(model.forward(&[]), Err(Error::EmptySequence));

    assert!(matches!(
        model.generate(dataset.tokenizer(), "hello", 5, -1.0, &mut Rng::new(0)),
        Err(Error::InvalidTemperature(_))
    ));
}
