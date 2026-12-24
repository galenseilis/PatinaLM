//! WGSL compute kernels for the GPU backend.
//!
//! Each kernel takes a 32-byte uniform array `[u32; 8]` at binding 0 followed by
//! storage buffers at bindings `1..`. Float uniform values are passed as their
//! `f32::to_bits()` representation and decoded with `pf()`.
//!
//! The kernels mirror `src/math.rs` and `src/cpu.rs` operation for operation so
//! the CPU and GPU implementations agree numerically.

pub(crate) struct KernelSpec {
    pub name: &'static str,
    pub bindings: &'static [(u32, bool)], // (binding, read_only)
    pub source: &'static str,
    /// Extra WGSL declarations appended after `source` (e.g. atomic helpers
    /// bound to a specific module-scope storage buffer).
    pub prelude: &'static str,
}

macro_rules! common {
    () => {
        r#"
struct P {
  a: u32, b: u32, c: u32, d: u32,
  e: u32, f: u32, g: u32, h: u32,
};
@group(0) @binding(0) var<uniform> p: P;

fn pf(v: u32) -> f32 { return bitcast<f32>(v); }

fn gelu_f(v: f32) -> f32 {
  return 0.5 * v * (1.0 + tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
}

fn gelu_grad_f(v: f32) -> f32 {
  let c = 0.7978845608028654;
  let inner = c * (v + 0.044715 * v * v * v);
  let th = tanh(inner);
  let sech2 = 1.0 - th * th;
  let d_inner = c * (1.0 + 3.0 * 0.044715 * v * v);
  return 0.5 * (1.0 + th) + 0.5 * v * sech2 * d_inner;
}
"#
    };
}

/// Generates a WGSL function performing an f32 atomic add via f32-bits CAS on
/// the module-scope `atomic<u32>` array named `$buf`. WGSL forbids passing
/// storage pointers into functions, so each buffer gets its own helper.
macro_rules! atomic_adder {
    ($fname:ident, $buf:ident) => {
        concat!(
            "fn ",
            stringify!($fname),
            "(idx: u32, value: f32) -> f32 {\n",
            "  let addr = &",
            stringify!($buf),
            "[idx];\n",
            "  var old = atomicLoad(addr);\n",
            "  loop {\n",
            "    let new_bits = bitcast<u32>(bitcast<f32>(old) + value);\n",
            "    let res = atomicCompareExchangeWeak(addr, old, new_bits);\n",
            "    if res.exchanged { return bitcast<f32>(old); }\n",
            "    old = res.old_value;\n",
            "  }\n",
            "  return 0.0;\n",
            "}\n"
        )
    };
}

const LOSS_ATOMIC: &str = atomic_adder!(atomic_add_loss, loss_sum);
const ATTN_ATOMIC: &str = concat!(
    // Packed gradient buffer [dq | dk | dv], each of length T * d.
    "fn atomic_add_dv(idx: u32, value: f32) -> f32 {\n",
    "  let stride = p.f;\n",
    "  let addr = &dqkdv[2u * stride + idx];\n",
    "  var old = atomicLoad(addr);\n",
    "  loop {\n",
    "    let new_bits = bitcast<u32>(bitcast<f32>(old) + value);\n",
    "    let res = atomicCompareExchangeWeak(addr, old, new_bits);\n",
    "    if res.exchanged { return bitcast<f32>(old); }\n",
    "    old = res.old_value;\n",
    "  }\n",
    "  return 0.0;\n",
    "}\n",
    "fn atomic_add_dk(idx: u32, value: f32) -> f32 {\n",
    "  let stride = p.f;\n",
    "  let addr = &dqkdv[stride + idx];\n",
    "  var old = atomicLoad(addr);\n",
    "  loop {\n",
    "    let new_bits = bitcast<u32>(bitcast<f32>(old) + value);\n",
    "    let res = atomicCompareExchangeWeak(addr, old, new_bits);\n",
    "    if res.exchanged { return bitcast<f32>(old); }\n",
    "    old = res.old_value;\n",
    "  }\n",
    "  return 0.0;\n",
    "}\n",
    "fn atomic_add_dq(idx: u32, value: f32) -> f32 {\n",
    "  let addr = &dqkdv[idx];\n",
    "  var old = atomicLoad(addr);\n",
    "  loop {\n",
    "    let new_bits = bitcast<u32>(bitcast<f32>(old) + value);\n",
    "    let res = atomicCompareExchangeWeak(addr, old, new_bits);\n",
    "    if res.exchanged { return bitcast<f32>(old); }\n",
    "    old = res.old_value;\n",
    "  }\n",
    "  return 0.0;\n",
    "}\n",
);
const EMBED_ATOMIC: &str = atomic_adder!(atomic_add_wte, dwte);

macro_rules! kernel {
    ($name:literal, [$($binding:literal => $ro:literal),* $(,)?], $body:literal) => {
        kernel!($name, [$($binding => $ro),*], "", $body)
    };
    ($name:literal, [$($binding:literal => $ro:literal),* $(,)?], $prelude:expr, $body:literal) => {
        KernelSpec {
            name: $name,
            bindings: &[$(($binding, $ro)),*],
            source: concat!(common!(), $body),
            prelude: $prelude,
        }
    };
}

pub(crate) const KERNELS: &[KernelSpec] = &[
    // x[T, d] = wte[tok, d] + wpe[pos, d]
    kernel!("embed_fwd", [1 => true, 2 => true, 3 => true, 4 => false], r#"
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read> wte: array<f32>;
@group(0) @binding(3) var<storage, read> wpe: array<f32>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let t = p.a; let d = p.b;
  if idx >= t * d { return; }
  let pos = idx / d;
  let c = idx % d;
  x[idx] = wte[tokens[pos] * d + c] + wpe[pos * d + c];
}
"#),
    // RMSNorm forward: one workgroup per row; p.a = T, p.b = d
    kernel!("rmsnorm_fwd", [1 => true, 2 => true, 3 => false, 4 => false], r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read_write> inv_rms: array<f32>;
var<workgroup> scratch: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let row = wid.x;
  let t = p.a; let d = p.b;
  if row >= t { return; }
  let base = row * d;
  var ss = 0.0;
  for (var c = lid.x; c < d; c += 64u) { let v = x[base + c]; ss += v * v; }
  scratch[lid.x] = ss;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if lid.x < stride { scratch[lid.x] += scratch[lid.x + stride]; }
    workgroupBarrier();
  }
  let ir = 1.0 / sqrt(scratch[0] / f32(d) + 1e-5);
  if lid.x == 0u { inv_rms[row] = ir; }
  for (var c = lid.x; c < d; c += 64u) { out[base + c] = x[base + c] * ir * gamma[c]; }
}
"#),
    // Y[T, n] = X[T, k] @ W[k, n]; p.a = T, p.b = k, p.c = n
    kernel!("matmul_fwd", [1 => true, 2 => true, 3 => false], r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let t = p.a; let k = p.b; let n = p.c;
  if idx >= t * n { return; }
  let row = idx / n;
  let col = idx % n;
  var acc = 0.0;
  for (var q = 0u; q < k; q++) { acc += x[row * k + q] * w[q * n + col]; }
  y[idx] = acc;
}
"#),
    // out[i] = a[i] + b[i]; p.a = len
    kernel!("vec_add", [1 => true, 2 => true, 3 => false], r#"
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if gid.x >= p.a { return; }
  out[gid.x] = a[gid.x] + b[gid.x];
}
"#),
    // Causal attention forward; one thread per (head, query row)
    // p.a = T, p.b = d, p.c = nh, p.d = hd, p.e = scale bits
    kernel!("causal_attn_fwd", [1 => true, 2 => true, 3 => true, 4 => false, 5 => false], r#"
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> attn_probs: array<f32>;
@group(0) @binding(5) var<storage, read_write> attn_out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let hi = gid.x;
  let t = p.a; let d = p.b; let nh = p.c; let hd = p.d;
  let scale = pf(p.e);
  if hi >= nh * t { return; }
  let h = hi / t; let i = hi % t;
  let h_off = h * hd;
  let base = (h * t + i) * t;
  var max_v = -3.402823e38;
  for (var j = 0u; j <= i; j++) {
    var dot = 0.0;
    for (var c = 0u; c < hd; c++) { dot += q[i * d + h_off + c] * k[j * d + h_off + c]; }
    let s = dot * scale;
    attn_probs[base + j] = s;
    max_v = max(max_v, s);
  }
  var sum = 0.0;
  for (var j = 0u; j <= i; j++) {
    let e = exp(attn_probs[base + j] - max_v);
    attn_probs[base + j] = e;
    sum += e;
  }
  let inv = 1.0 / sum;
  for (var j = 0u; j <= i; j++) {
    let pr = attn_probs[base + j] * inv;
    attn_probs[base + j] = pr;
    for (var c = 0u; c < hd; c++) { attn_out[i * d + h_off + c] += pr * v[j * d + h_off + c]; }
  }
}
"#),
    // y[i] = gelu(x[i]); p.a = len
    kernel!("gelu_fwd", [1 => true, 2 => false], r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if gid.x >= p.a { return; }
  y[gid.x] = gelu_f(x[gid.x]);
}
"#),
    // Masked softmax cross-entropy + d_logits; one workgroup per position
    // p.a = seq_len, p.b = vocab_size, p.c = response_start, p.d = inv_count bits
    kernel!("loss_softmax", [1 => true, 2 => true, 3 => false, 4 => false], LOSS_ATOMIC, r#"
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> tokens: array<u32>;
@group(0) @binding(3) var<storage, read_write> d_logits: array<f32>;
@group(0) @binding(4) var<storage, read_write> loss_sum: array<atomic<u32>>;
var<workgroup> scratch: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let i = wid.x;
  let seq_len = p.a; let v = p.b; let resp = p.c; let inv_count = pf(p.d);
  if i >= seq_len { return; }
  let row = i * v;
  let tgt = tokens[i + 1u];
  if (i + 1u) < resp {
    for (var c = lid.x; c < v; c += 64u) { d_logits[row + c] = 0.0; }
    return;
  }
  var local_max = -3.402823e38;
  for (var c = lid.x; c < v; c += 64u) { local_max = max(local_max, logits[row + c]); }
  scratch[lid.x] = local_max;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if lid.x < stride { scratch[lid.x] = max(scratch[lid.x], scratch[lid.x + stride]); }
    workgroupBarrier();
  }
  let max_v = scratch[0];
  workgroupBarrier();
  var local_sum = 0.0;
  for (var c = lid.x; c < v; c += 64u) {
    let e = exp(logits[row + c] - max_v);
    d_logits[row + c] = e;
    local_sum += e;
  }
  scratch[lid.x] = local_sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if lid.x < stride { scratch[lid.x] += scratch[lid.x + stride]; }
    workgroupBarrier();
  }
  let inv_sum = 1.0 / scratch[0];
  var prob_target = 0.0;
  for (var c = lid.x; c < v; c += 64u) {
    let pr = d_logits[row + c] * inv_sum;
    d_logits[row + c] = (pr - select(0.0, 1.0, c == tgt)) * inv_count;
    if c == tgt { prob_target = pr; }
  }
  if prob_target > 0.0 {
    _ = atomic_add_loss(0u, -log(max(prob_target, 1e-12)));
  }
}
"#),
    // dX[T, k] += dY[T, n] @ W[k, n]^T; p.a = T, p.b = k, p.c = n
    kernel!("matmul_bwd_dx", [1 => true, 2 => true, 3 => false], r#"
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let t = p.a; let k = p.b; let n = p.c;
  if idx >= t * k { return; }
  let row = idx / k; let q = idx % k;
  var acc = 0.0;
  for (var c = 0u; c < n; c++) { acc += dy[row * n + c] * w[q * n + c]; }
  dx[idx] += acc;
}
"#),
    // dW[k, n] += X[T, k]^T @ dY[T, n]; p.a = T, p.b = k, p.c = n
    kernel!("matmul_bwd_dw", [1 => true, 2 => true, 3 => false], r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> dw: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let t = p.a; let k = p.b; let n = p.c;
  if idx >= k * n { return; }
  let q = idx / n; let c = idx % n;
  var acc = 0.0;
  for (var row = 0u; row < t; row++) { acc += x[row * k + q] * dy[row * n + c]; }
  dw[idx] += acc;
}
"#),
    // RMSNorm backward dX, one workgroup per row; p.a = T, p.b = d
    kernel!("rmsnorm_bwd_dx", [1 => true, 2 => true, 3 => true, 4 => true, 5 => false], r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read> inv_rms: array<f32>;
@group(0) @binding(4) var<storage, read> dy: array<f32>;
@group(0) @binding(5) var<storage, read_write> dx: array<f32>;
var<workgroup> scratch: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let row = wid.x;
  let t = p.a; let d = p.b;
  if row >= t { return; }
  let base = row * d;
  let ir = inv_rms[row];
  var local_dot = 0.0;
  for (var c = lid.x; c < d; c += 64u) {
    local_dot += dy[base + c] * gamma[c] * x[base + c];
  }
  scratch[lid.x] = local_dot;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if lid.x < stride { scratch[lid.x] += scratch[lid.x + stride]; }
    workgroupBarrier();
  }
  let scale = scratch[0] * ir * ir * ir / f32(d);
  for (var c = lid.x; c < d; c += 64u) {
    dx[base + c] += dy[base + c] * gamma[c] * ir - x[base + c] * scale;
  }
}
"#),
    // RMSNorm backward dGamma; p.a = T, p.b = d
    kernel!("rmsnorm_bwd_dgamma", [1 => true, 2 => true, 3 => true, 4 => false], r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> inv_rms: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read_write> dgamma: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let t = p.a; let d = p.b;
  if c >= d { return; }
  var acc = 0.0;
  for (var row = 0u; row < t; row++) {
    acc += dy[row * d + c] * x[row * d + c] * inv_rms[row];
  }
  dgamma[c] += acc;
}
"#),
    // dx[i] += dy[i] * gelu_grad(x[i]); p.a = len
    kernel!("gelu_bwd", [1 => true, 2 => true, 3 => false], r#"
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if gid.x >= p.a { return; }
  dx[gid.x] += dy[gid.x] * gelu_grad_f(x[gid.x]);
}
"#),
    // Causal attention backward; one thread per (head, query row)
    // p.a = T, p.b = d, p.c = nh, p.d = hd, p.e = scale bits
    kernel!("attn_bwd", [1 => true, 2 => true, 3 => true, 4 => true, 5 => true, 6 => false, 7 => false], ATTN_ATOMIC, r#"
@group(0) @binding(1) var<storage, read> d_attn_out: array<f32>;
@group(0) @binding(2) var<storage, read> attn_probs: array<f32>;
@group(0) @binding(3) var<storage, read> q: array<f32>;
@group(0) @binding(4) var<storage, read> k: array<f32>;
@group(0) @binding(5) var<storage, read> v: array<f32>;
@group(0) @binding(6) var<storage, read_write> dprobs: array<f32>;
@group(0) @binding(7) var<storage, read_write> dqkdv: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let hi = gid.x;
  let t = p.a; let d = p.b; let nh = p.c; let hd = p.d;
  let scale = pf(p.e);
  if hi >= nh * t { return; }
  let h = hi / t; let i = hi % t;
  let h_off = h * hd;
  let base = (h * t + i) * t;
  var sum_p_dp = 0.0;
  for (var j = 0u; j <= i; j++) {
    let pr = attn_probs[base + j];
    var dp = 0.0;
    for (var c = 0u; c < hd; c++) {
      let dao = d_attn_out[i * d + h_off + c];
      _ = atomic_add_dv(j * d + h_off + c, pr * dao);
      dp += dao * v[j * d + h_off + c];
    }
    dprobs[base + j] = dp;
    sum_p_dp += pr * dp;
  }
  for (var j = 0u; j <= i; j++) {
    let pr = attn_probs[base + j];
    let d_score = pr * (dprobs[base + j] - sum_p_dp) * scale;
    for (var c = 0u; c < hd; c++) {
      _ = atomic_add_dq(i * d + h_off + c, d_score * k[j * d + h_off + c]);
      _ = atomic_add_dk(j * d + h_off + c, d_score * q[i * d + h_off + c]);
    }
  }
}
"#),
    // Embedding backward; p.a = seq_len, p.b = d
    kernel!("embed_bwd", [1 => true, 2 => true, 3 => false, 4 => false], EMBED_ATOMIC, r#"
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read> dx: array<f32>;
@group(0) @binding(3) var<storage, read_write> dwte: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> dwpe: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let t = p.a; let d = p.b;
  if idx >= t * d { return; }
  let pos = idx / d;
  let g = dx[idx];
  _ = atomic_add_wte(tokens[pos] * d + idx % d, g);
  dwpe[idx] += g;
}
"#),
    // In-place gradient scaling; p.a = len, p.b = scale bits
    kernel!("scale_buffer", [1 => false], r#"
@group(0) @binding(1) var<storage, read_write> buf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if gid.x >= p.a { return; }
  buf[gid.x] *= pf(p.b);
}
"#),
    // AdamW parameter update
    // p.a = len, p.b = lr, p.c = eps, p.d = wd, p.e = 1-b1^step, p.f = 1-b2^step, p.g = b1, p.h = b2
    kernel!("adamw_step", [1 => false, 2 => true, 3 => false, 4 => false], r#"
@group(0) @binding(1) var<storage, read_write> data: array<f32>;
@group(0) @binding(2) var<storage, read> grad: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if idx >= p.a { return; }
  let lr = pf(p.b); let eps = pf(p.c); let wd = pf(p.d);
  let b1_corr = pf(p.e); let b2_corr = pf(p.f);
  let b1 = pf(p.g); let b2 = pf(p.h);
  let g = grad[idx];
  let m_new = b1 * m[idx] + (1.0 - b1) * g;
  let v_new = b2 * v[idx] + (1.0 - b2) * g * g;
  m[idx] = m_new;
  v[idx] = v_new;
  let m_hat = m_new / b1_corr;
  let v_hat = v_new / b2_corr;
  data[idx] -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * data[idx]);
}
"#),
];

pub(crate) fn kernel_index(name: &str) -> usize {
    KERNELS
        .iter()
        .position(|k| k.name == name)
        .unwrap_or_else(|| panic!("unknown GPU kernel: {name}"))
}
