use std::f32::consts::PI;

use crate::param::Param;

/// Computes `Y[T, out] = X[T, in] @ W[in, out]`.
pub(crate) fn matmul_fwd(x: &[f32], w: &Param, t: usize) -> Vec<f32> {
    let k = w.rows;
    let n = w.cols;
    let mut y = vec![0.0; t * n];
    for row in 0..t {
        let x_row = &x[row * k..(row + 1) * k];
        let y_row = &mut y[row * n..(row + 1) * n];
        for (p, &xv) in x_row.iter().enumerate() {
            let w_row = &w.data[p * n..(p + 1) * n];
            for col in 0..n {
                y_row[col] += xv * w_row[col];
            }
        }
    }
    y
}

/// Accumulates `dX[T, in]` and `dW[in, out]` from `dY[T, out]`.
pub(crate) fn matmul_bwd(x: &[f32], w: &mut Param, dy: &[f32], dx: &mut [f32], t: usize) {
    let k = w.rows;
    let n = w.cols;
    for row in 0..t {
        let x_row = &x[row * k..(row + 1) * k];
        let dy_row = &dy[row * n..(row + 1) * n];
        let dx_row = &mut dx[row * k..(row + 1) * k];
        for p in 0..k {
            let xv = x_row[p];
            let w_row = &w.data[p * n..(p + 1) * n];
            let dw_row = &mut w.grad[p * n..(p + 1) * n];
            let mut acc = 0.0;
            for col in 0..n {
                let g = dy_row[col];
                acc += g * w_row[col];
                dw_row[col] += xv * g;
            }
            dx_row[p] += acc;
        }
    }
}

pub(crate) fn rmsnorm_fwd(x: &[f32], gamma: &Param, t: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    let eps = 1e-5;
    let mut out = vec![0.0; t * d];
    let mut inv_rms = vec![0.0; t];
    for row in 0..t {
        let xr = &x[row * d..(row + 1) * d];
        let or = &mut out[row * d..(row + 1) * d];
        let mean_sq = xr.iter().map(|v| v * v).sum::<f32>() / (d as f32);
        let ir = 1.0 / (mean_sq + eps).sqrt();
        inv_rms[row] = ir;
        for c in 0..d {
            or[c] = xr[c] * ir * gamma.data[c];
        }
    }
    (out, inv_rms)
}

pub(crate) fn rmsnorm_bwd(
    x: &[f32],
    gamma: &mut Param,
    inv_rms: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    t: usize,
    d: usize,
) {
    for row in 0..t {
        let xr = &x[row * d..(row + 1) * d];
        let dyr = &dy[row * d..(row + 1) * d];
        let dxr = &mut dx[row * d..(row + 1) * d];
        let ir = inv_rms[row];

        let mut dot = 0.0;
        for c in 0..d {
            gamma.grad[c] += dyr[c] * xr[c] * ir;
            dot += dyr[c] * gamma.data[c] * xr[c];
        }
        let scale = dot * ir * ir * ir / (d as f32);
        for c in 0..d {
            dxr[c] += dyr[c] * gamma.data[c] * ir - xr[c] * scale;
        }
    }
}

#[inline]
pub(crate) fn gelu(x: f32) -> f32 {
    let c = (2.0 / PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
pub(crate) fn gelu_grad(x: f32) -> f32 {
    let c = (2.0 / PI).sqrt();
    let inner = c * (x + 0.044715 * x * x * x);
    let th = inner.tanh();
    let sech2 = 1.0 - th * th;
    let d_inner = c * (1.0 + 3.0 * 0.044715 * x * x);
    0.5 * (1.0 + th) + 0.5 * x * sech2 * d_inner
}

/// Softmax with temperature, numerically stabilized by subtracting the max.
pub(crate) fn softmax_slice(logits: &[f32], temp: f32) -> Vec<f32> {
    let t = temp.max(1e-4);
    let max_v = logits
        .iter()
        .map(|&v| v / t)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&v| ((v / t) - max_v).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum;
    }
    probs
}
