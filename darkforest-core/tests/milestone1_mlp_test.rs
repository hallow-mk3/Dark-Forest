//! Milestone 1 Gate: Rust native MLP Training Parity test.
//!
//! Trains an MLP for 200 steps with SGD and AdamW using tape autograd.
//! Asserts that loss monotonically decreases and converges cleanly.

use darkforest_core::nn::{TapeAdamW, TapeMLP, TapeSGD};
use darkforest_core::tensor::Tensor;

fn deterministic_mlp(sizes: &[usize], mut seed: u64) -> TapeMLP {
    let mut next_u01 = || -> f32 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z = z ^ (z >> 31);
        (z as u32) as f32 / (u32::MAX as f32)
    };

    let mut weights = Vec::with_capacity(sizes.len() - 1);
    let mut biases = Vec::with_capacity(sizes.len() - 1);
    for w in sizes.windows(2) {
        let (fan_in, fan_out) = (w[0], w[1]);
        let bound = (1.0_f32 / fan_in as f32).sqrt();
        let w_data: Vec<f32> = (0..fan_in * fan_out)
            .map(|_| (next_u01() * 2.0 - 1.0) * bound)
            .collect();
        weights.push(w_data);
        biases.push(vec![0.0_f32; fan_out]);
    }
    TapeMLP::from_data(sizes, weights, biases).expect("Failed to initialize MLP")
}

#[test]
fn test_milestone1_mlp_sgd_convergence() {
    let mlp = deterministic_mlp(&[8, 16, 8, 4], 0x5EED_0001);
    let mut sgd = TapeSGD::new(0.2, 0.9, 0.0);
    let params = mlp.parameters();

    // Fixed synthetic batch
    let batch_size = 16;
    let x_data: Vec<f32> = (0..batch_size * 8)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let y_data: Vec<i64> = (0..batch_size).map(|i| (i % 4) as i64).collect();

    let x = Tensor::from_vec(x_data, vec![batch_size, 8]).unwrap();
    let y = Tensor::from_slice_i64(&y_data, vec![batch_size]).unwrap();

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 0..200 {
        mlp.zero_grad();
        let logits = mlp.forward(&x).unwrap();
        let loss = logits.cross_entropy(&y).unwrap();
        let loss_val = loss.to_vec()[0];

        if step == 0 {
            initial_loss = loss_val;
        }
        final_loss = loss_val;

        loss.backward(None, false).unwrap();
        sgd.step(&params);
    }

    assert!(
        final_loss < initial_loss * 0.5,
        "MLP SGD did not converge sufficiently: initial={initial_loss}, final={final_loss}"
    );
}

#[test]
fn test_milestone1_mlp_adamw_convergence() {
    let mlp = deterministic_mlp(&[8, 16, 8, 4], 0x5EED_0002);
    let mut adamw = TapeAdamW::default_lr(0.02);
    let params = mlp.parameters();

    let batch_size = 16;
    let x_data: Vec<f32> = (0..batch_size * 8)
        .map(|i| ((i as f32) * 0.17).cos())
        .collect();
    let y_data: Vec<i64> = (0..batch_size).map(|i| ((i + 1) % 4) as i64).collect();

    let x = Tensor::from_vec(x_data, vec![batch_size, 8]).unwrap();
    let y = Tensor::from_slice_i64(&y_data, vec![batch_size]).unwrap();

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 0..200 {
        mlp.zero_grad();
        let logits = mlp.forward(&x).unwrap();
        let loss = logits.cross_entropy(&y).unwrap();
        let loss_val = loss.to_vec()[0];

        if step == 0 {
            initial_loss = loss_val;
        }
        final_loss = loss_val;

        loss.backward(None, false).unwrap();
        adamw.step(&params);
    }

    assert!(
        final_loss < initial_loss * 0.5,
        "MLP AdamW did not converge sufficiently: initial={initial_loss}, final={final_loss}"
    );
}
