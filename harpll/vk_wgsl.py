# -*- coding: utf-8 -*-
"""WGSL 计算着色器集:tiny transformer 的前向 + 反向 + AdamW。

约定(与 vulkan-tiny-transformer/tiny_transformer.py 一致):
- 行主序,A[M,K] @ B[K,N] → C[M,N],一维数组按 row*cols+col 索引
- 形状参数统一 sz: array<u32>(前 4 个为 szbuf 约定;部分 kernel 用更长数组)
- f32 全程;偏置广播用取模(避免 storage 越界读 0 的静默坑)

新增(相对前向版):
- matmul_nt / matmul_t:反向传播需要的两个转置变体
- gelu_bwd / ln_fwd2(带统计) / ln_bwd_dx / ln_colsums / colsum
- attention 全家桶:attn_fwd(显式写 P 矩阵) + dv/dp/dq/dk 四个反向 kernel
- adamw:逐元素 AdamW(超参走 f32 buffer)
"""
EPS = 1e-5

WGSL = {}

WGSL["matmul"] = """
// C[M,N] = A[M,K] * B[K,N] —— tiled:workgroup 共享内存分块,全局内存流量 ~÷16
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;   // [M, K, N, 0]
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let m = sz[0u]; let k = sz[1u]; let n = sz[2u];
    let row = gid.y; let col = gid.x;
    let lr = lid.y; let lc = lid.x;
    let row0 = row - lr; let col0 = col - lc;
    var acc: f32 = 0.0;
    let kts = (k + 15u) / 16u;
    for (var kt: u32 = 0u; kt < kts; kt = kt + 1u) {
        let k0 = kt * 16u;
        let ar = row0 + lr; let ac = k0 + lc;
        ta[lr * 16u + lc] = select(0.0, a[ar * k + ac], ar < m && ac < k);
        let br = k0 + lr; let bc = col0 + lc;
        tb[lr * 16u + lc] = select(0.0, b[br * n + bc], br < k && bc < n);
        workgroupBarrier();
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            acc = acc + ta[lr * 16u + j] * tb[j * 16u + lc];
        }
        workgroupBarrier();
    }
    if (row < m && col < n) { c[row * n + col] = acc; }
}
"""

WGSL["matmul_nt"] = """
// C[M,N] = A[M,K] @ Bᵀ,其中 B 存储为 [N,K](即 C[m,n] = Σ_k A[m*K+k]*B[n*K+k])
// 用途:反向传播 dX = dY @ Wᵀ(W 的正向存储本来就是 [N_out, K_in]) —— tiled
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;   // [M, K, N, 0]
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let m = sz[0u]; let k = sz[1u]; let n = sz[2u];
    let row = gid.y; let col = gid.x;
    let lr = lid.y; let lc = lid.x;
    let row0 = row - lr; let col0 = col - lc;
    var acc: f32 = 0.0;
    let kts = (k + 15u) / 16u;
    for (var kt: u32 = 0u; kt < kts; kt = kt + 1u) {
        let k0 = kt * 16u;
        let ar = row0 + lr; let ac = k0 + lc;
        ta[lr * 16u + lc] = select(0.0, a[ar * k + ac], ar < m && ac < k);
        // B 存储为 [N,K]:tb[lc 行(n 局部) * 16 + lr 列(k 局部)] —— 按累加视角转置装入
        let br = col0 + lc; let bc = k0 + lr;
        tb[lc * 16u + lr] = select(0.0, b[br * k + bc], br < n && bc < k);
        workgroupBarrier();
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            acc = acc + ta[lr * 16u + j] * tb[lc * 16u + j];
        }
        workgroupBarrier();
    }
    if (row < m && col < n) { c[row * n + col] = acc; }
}
"""

WGSL["matmul_t"] = """
// C[M,N] = Aᵀ[M,K] @ B[K,N],其中 A 存储为 [K,M](即 C[m,n] = Σ_k A[k*M+m]*B[k*N+n])
// 用途:反向传播 dW = Xᵀ @ dY(X 的正向存储是 [K=rows, M=in_dim]) —— tiled
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;   // [M, K, N, 0]
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let m = sz[0u]; let k = sz[1u]; let n = sz[2u];
    let row = gid.y; let col = gid.x;
    let lr = lid.y; let lc = lid.x;
    let row0 = row - lr; let col0 = col - lc;
    var acc: f32 = 0.0;
    let kts = (k + 15u) / 16u;
    for (var kt: u32 = 0u; kt < kts; kt = kt + 1u) {
        let k0 = kt * 16u;
        // A 存储 [K,M]:ta[行=lr(m 局部), 列=lc(k 局部)] = A[k0+lc, row0+lr]
        let ac = k0 + lc; let ar = row0 + lr;
        ta[lr * 16u + lc] = select(0.0, a[ac * m + ar], ar < m && ac < k);
        let br = k0 + lr; let bc = col0 + lc;
        tb[lr * 16u + lc] = select(0.0, b[br * n + bc], br < k && bc < n);
        workgroupBarrier();
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            acc = acc + ta[lr * 16u + j] * tb[j * 16u + lc];
        }
        workgroupBarrier();
    }
    if (row < m && col < n) { c[row * n + col] = acc; }
}
"""

WGSL["add"] = """
// C = A + B:sz = [总元素数 n, 每行元素数 cols, 0, 0];cols=n 逐元素,短则取模广播
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sz[0u]) { return; }
    c[gid.x] = a[gid.x] + b[gid.x % sz[1u]];
}
"""

WGSL["gelu"] = """
fn gelu_f(x: f32) -> f32 {
    let c: f32 = 0.7978845608028654;
    return 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)));
}
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> c: array<f32>;
@group(0) @binding(2) var<storage, read> sz: array<u32>;   // [n, 0, 0, 0]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sz[0u]) { return; }
    c[gid.x] = gelu_f(a[gid.x]);
}
"""

WGSL["gelu_bwd"] = """
// dX = dY * gelu'(x);x 为前向保存的 pre-activation
fn gelu_bwd_f(x: f32) -> f32 {
    let c: f32 = 0.7978845608028654;
    let a: f32 = 0.044715;
    let u: f32 = c * (x + a * x * x * x);
    let t: f32 = tanh(u);
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * a * x * x);
}
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;   // [n, 0, 0, 0]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sz[0u]) { return; }
    dx[gid.x] = dy[gid.x] * gelu_bwd_f(x[gid.x]);
}
"""

WGSL["ln_fwd2"] = """
// LayerNorm 前向,额外保存每行 mean/invstd 供反向使用
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read_write> stats: array<f32>;  // [mean, invstd] × rows
@group(0) @binding(5) var<storage, read> sz: array<u32>;           // [rows, cols, 0, 0]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= sz[0u]) { return; }
    let cols = sz[1u];
    let base = row * cols;
    var mean: f32 = 0.0;
    for (var j: u32 = 0u; j < cols; j = j + 1u) { mean = mean + x[base + j]; }
    mean = mean / f32(cols);
    var vari: f32 = 0.0;
    for (var j: u32 = 0u; j < cols; j = j + 1u) {
        let d = x[base + j] - mean;
        vari = vari + d * d;
    }
    vari = vari / f32(cols);
    let inv = 1.0 / sqrt(vari + ${EPS});
    for (var j: u32 = 0u; j < cols; j = j + 1u) {
        y[base + j] = (x[base + j] - mean) * inv * g[j] + beta[j];
    }
    stats[row * 2u] = mean;
    stats[row * 2u + 1u] = inv;
}
""".replace("${EPS}", repr(EPS))

WGSL["ln_bwd_dx"] = """
// LayerNorm 反向(dX 部分):dx = inv*(dxhat - mean(dxhat) - xhat*mean(dxhat*xhat))
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read> stats: array<f32>;      // [mean, invstd] × rows
@group(0) @binding(4) var<storage, read_write> dx: array<f32>;
@group(0) @binding(5) var<storage, read> sz: array<u32>;         // [rows, cols, 0, 0]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= sz[0u]) { return; }
    let cols = sz[1u];
    let base = row * cols;
    let mean = stats[row * 2u];
    let inv = stats[row * 2u + 1u];
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    for (var j: u32 = 0u; j < cols; j = j + 1u) {
        let dxhat = dy[base + j] * g[j];
        let xhat = (x[base + j] - mean) * inv;
        s1 = s1 + dxhat;
        s2 = s2 + dxhat * xhat;
    }
    s1 = s1 / f32(cols);
    s2 = s2 / f32(cols);
    for (var j: u32 = 0u; j < cols; j = j + 1u) {
        let dxhat = dy[base + j] * g[j];
        let xhat = (x[base + j] - mean) * inv;
        dx[base + j] = inv * (dxhat - s1 - xhat * s2);
    }
}
"""

WGSL["ln_colsums"] = """
// LayerNorm 反向(dgamma/dbeta 部分):dg[c] = Σ_r dy[r,c]*xhat[r,c]; db[c] = Σ_r dy[r,c]
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> stats: array<f32>;      // [mean, invstd] × rows
@group(0) @binding(3) var<storage, read_write> dg: array<f32>;
@group(0) @binding(4) var<storage, read_write> db: array<f32>;
@group(0) @binding(5) var<storage, read> sz: array<u32>;         // [rows, cols, 0, 0]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= sz[1u]) { return; }
    let rows = sz[0u];
    let cols = sz[1u];
    var sg: f32 = 0.0;
    var sb: f32 = 0.0;
    for (var r: u32 = 0u; r < rows; r = r + 1u) {
        let mean = stats[r * 2u];
        let inv = stats[r * 2u + 1u];
        let xhat = (x[r * cols + col] - mean) * inv;
        sg = sg + dy[r * cols + col] * xhat;
        sb = sb + dy[r * cols + col];
    }
    dg[col] = sg;
    db[col] = sb;
}
"""

WGSL["colsum"] = """
// dBias[N] = Σ_m dY[m, N](所有线性层 bias 的梯度)
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read_write> db: array<f32>;
@group(0) @binding(2) var<storage, read> sz: array<u32>;   // [rows, cols, 0, 0]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= sz[1u]) { return; }
    var s: f32 = 0.0;
    for (var r: u32 = 0u; r < sz[0u]; r = r + 1u) {
        s = s + dy[r * sz[1u] + col];
    }
    db[col] = s;
}
"""

WGSL["attn_fwd"] = """
// 因果自注意力(批量版),额外把归一化权重 P 写入显存供反向使用。
// qkv: [B*T, 3d];P: [B*heads*T*T];sz = [T, d, heads, hd, B]
const MAXP: u32 = 2000000u;
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read_write> pmat: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;   // [T, d, heads, hd, B]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let h = gid.y;
    let b = gid.z;
    if (p >= sz[0u] || h >= sz[2u] || b >= sz[4u]) { return; }
    let T = sz[0u]; let d = sz[1u]; let hd = sz[3u];
    let row = 3u * d;
    let base = b * T;                       // 该序列在合并行数组中的行偏移
    let pidx = ((b * sz[2u] + h) * T + p) * T;
    let qoff = (base + p) * row + h * hd;
    var maxs: f32 = -3.4e38;
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        var s: f32 = 0.0;
        let koff = (base + t) * row + d + h * hd;
        for (var j: u32 = 0u; j < hd; j = j + 1u) {
            s = s + qkv[qoff + j] * qkv[koff + j];
        }
        s = s / sqrt(f32(hd));
        pmat[pidx + t] = s;
        maxs = max(maxs, s);
    }
    var denom: f32 = 0.0;
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        let e = exp(pmat[pidx + t] - maxs);
        pmat[pidx + t] = e;
        denom = denom + e;
    }
    let obase = (base + p) * d + h * hd;
    for (var j: u32 = 0u; j < hd; j = j + 1u) { out[obase + j] = 0.0; }
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        let w = pmat[pidx + t] / denom;
        pmat[pidx + t] = w;
        let voff = (base + t) * row + 2u * d + h * hd;
        for (var j: u32 = 0u; j < hd; j = j + 1u) {
            out[obase + j] = out[obase + j] + w * qkv[voff + j];
        }
    }
}
"""

WGSL["attn_dp"] = """
// dP[p,t] = <dOut[p], V[t]> (t ≤ p);rowsum[p] = Σ_t dP*P(softmax 反向的行和)
@group(0) @binding(0) var<storage, read> pmat: array<f32>;
@group(0) @binding(1) var<storage, read> dout: array<f32>;
@group(0) @binding(2) var<storage, read> qkv: array<f32>;
@group(0) @binding(3) var<storage, read_write> dp: array<f32>;
@group(0) @binding(4) var<storage, read_write> rowsum: array<f32>;
@group(0) @binding(5) var<storage, read> sz: array<u32>;   // [T, d, heads, hd, B]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let h = gid.y;
    let b = gid.z;
    if (p >= sz[0u] || h >= sz[2u] || b >= sz[4u]) { return; }
    let T = sz[0u]; let d = sz[1u]; let hd = sz[3u];
    let row = 3u * d;
    let base = b * T;
    let pidx = ((b * sz[2u] + h) * T + p) * T;
    var rs: f32 = 0.0;
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        var dpv: f32 = 0.0;
        let voff = (base + t) * row + 2u * d + h * hd;
        for (var j: u32 = 0u; j < hd; j = j + 1u) {
            dpv = dpv + dout[(base + p) * d + h * hd + j] * qkv[voff + j];
        }
        dp[pidx + t] = dpv;
        rs = rs + dpv * pmat[pidx + t];
    }
    rowsum[(b * sz[2u] + h) * T + p] = rs;
}
"""

WGSL["attn_dv"] = """
// dV[t] = Σ_{p ≥ t} P[p,t] * dOut[p],写入 dqkv 的 V 段
@group(0) @binding(0) var<storage, read> pmat: array<f32>;
@group(0) @binding(1) var<storage, read> dout: array<f32>;
@group(0) @binding(2) var<storage, read_write> dqkv: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;   // [T, d, heads, hd, B]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    let h = gid.y;
    let b = gid.z;
    if (t >= sz[0u] || h >= sz[2u] || b >= sz[4u]) { return; }
    let T = sz[0u]; let d = sz[1u]; let hd = sz[3u];
    let row = 3u * d;
    let base = b * T;
    // P 布局 [h][p][t]:固定 t 遍历 p 时,步长为 T(每跨一个 query 行)
    let pidx0 = (b * sz[2u] + h) * T * T + t;
    let voff = (base + t) * row + 2u * d + h * hd;
    for (var j: u32 = 0u; j < hd; j = j + 1u) {
        dqkv[voff + j] = 0.0;
    }
    for (var p: u32 = t; p < T; p = p + 1u) {
        let w = pmat[pidx0 + p * T];
        for (var j: u32 = 0u; j < hd; j = j + 1u) {
            dqkv[voff + j] = dqkv[voff + j] + w * dout[(base + p) * d + h * hd + j];
        }
    }
}
"""

# ---- v2:并行度改造版(数值与 v1 逐位一致:累加顺序不变,j 循环升为 grid.y) ----
# v1 的 thread=(t,h,b) 只有 ~8K threads,每 thread 串行 T×hd;
# v2 的 thread=(t,j,bh) 达 T×d×B×heads ≈ 2M,延迟可被并发掩盖。
# grid: (cdiv(T,64), hd, B*heads)

WGSL["attn_dv2"] = """
// dV[t,j] = Σ_{p ≥ t} P[p,t] * dOut[p,j] —— 每 thread 一个 (t, j, bh)
@group(0) @binding(0) var<storage, read> pmat: array<f32>;
@group(0) @binding(1) var<storage, read> dout: array<f32>;
@group(0) @binding(2) var<storage, read_write> dqkv: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let T = sz[0u]; let d = sz[1u]; let heads = sz[2u]; let hd = sz[3u]; let B = sz[4u];
    let t = gid.x;
    let j = gid.y;          // head 内通道 [0, hd)
    let bh = gid.z;
    let b = bh / heads;
    let h = bh % heads;
    if (t >= T || j >= hd || bh >= B * heads) { return; }
    let row = 3u * d;
    let base = b * T;
    let pidx0 = (b * heads + h) * T * T + t;
    let voff = (base + t) * row + 2u * d + h * hd + j;
    var acc: f32 = 0.0;
    for (var p: u32 = t; p < T; p = p + 1u) {
        acc = acc + pmat[pidx0 + p * T] * dout[(base + p) * d + h * hd + j];
    }
    dqkv[voff] = acc;
}
"""

WGSL["attn_dq2"] = """
// dQ[p,j] = Σ_{t ≤ p} dS[p,t] * K[t,j] / √hd,dS = P*(dP - rowsum)
@group(0) @binding(0) var<storage, read> pmat: array<f32>;
@group(0) @binding(1) var<storage, read> dp: array<f32>;
@group(0) @binding(2) var<storage, read> rowsum: array<f32>;
@group(0) @binding(3) var<storage, read> qkv: array<f32>;
@group(0) @binding(4) var<storage, read_write> dqkv: array<f32>;
@group(0) @binding(5) var<storage, read> sz: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let T = sz[0u]; let d = sz[1u]; let heads = sz[2u]; let hd = sz[3u]; let B = sz[4u];
    let p = gid.x;
    let j = gid.y;
    let bh = gid.z;
    let b = bh / heads;
    let h = bh % heads;
    if (p >= T || j >= hd || bh >= B * heads) { return; }
    let row = 3u * d;
    let base = b * T;
    let pidx = ((b * heads + h) * T + p) * T;
    let rs = rowsum[(b * heads + h) * T + p];
    let qoff = (base + p) * row + h * hd + j;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        let ds = pmat[pidx + t] * (dp[pidx + t] - rs);
        acc = acc + ds * qkv[(base + t) * row + d + h * hd + j];
    }
    dqkv[qoff] = acc / sqrt(f32(hd));
}
"""

WGSL["attn_dk2"] = """
// dK[t,j] = Σ_{p ≥ t} dS[p,t] * Q[p,j] / √hd;P/dP 布局 [h][p][t],固定 t 遍历 p
@group(0) @binding(0) var<storage, read> pmat: array<f32>;
@group(0) @binding(1) var<storage, read> dp: array<f32>;
@group(0) @binding(2) var<storage, read> rowsum: array<f32>;
@group(0) @binding(3) var<storage, read> qkv: array<f32>;
@group(0) @binding(4) var<storage, read_write> dqkv: array<f32>;
@group(0) @binding(5) var<storage, read> sz: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let T = sz[0u]; let d = sz[1u]; let heads = sz[2u]; let hd = sz[3u]; let B = sz[4u];
    let t = gid.x;
    let j = gid.y;
    let bh = gid.z;
    let b = bh / heads;
    let h = bh % heads;
    if (t >= T || j >= hd || bh >= B * heads) { return; }
    let row = 3u * d;
    let base = b * T;
    let pidx0 = (b * heads + h) * T * T + t;
    let koff = (base + t) * row + d + h * hd + j;
    var acc: f32 = 0.0;
    for (var p: u32 = t; p < T; p = p + 1u) {
        let ds = pmat[pidx0 + p * T] * (dp[pidx0 + p * T] -
                 rowsum[(b * heads + h) * T + p]);
        acc = acc + ds * qkv[(base + p) * row + h * hd + j];
    }
    dqkv[koff] = acc / sqrt(f32(hd));
}
"""

WGSL["attn_dq"] = """
// dQ[p] = Σ_{t ≤ p} dS[p,t] * K[t],dS = P*(dP - rowsum);写 dqkv 的 Q 段
@group(0) @binding(0) var<storage, read> pmat: array<f32>;
@group(0) @binding(1) var<storage, read> dp: array<f32>;
@group(0) @binding(2) var<storage, read> rowsum: array<f32>;
@group(0) @binding(3) var<storage, read> qkv: array<f32>;
@group(0) @binding(4) var<storage, read_write> dqkv: array<f32>;
@group(0) @binding(5) var<storage, read> sz: array<u32>;   // [T, d, heads, hd, B]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let h = gid.y;
    let b = gid.z;
    if (p >= sz[0u] || h >= sz[2u] || b >= sz[4u]) { return; }
    let T = sz[0u]; let d = sz[1u]; let hd = sz[3u];
    let row = 3u * d;
    let base = b * T;
    let pidx = ((b * sz[2u] + h) * T + p) * T;
    let rs = rowsum[(b * sz[2u] + h) * T + p];
    let qoff = (base + p) * row + h * hd;
    for (var j: u32 = 0u; j < hd; j = j + 1u) {
        dqkv[qoff + j] = 0.0;
    }
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        let ds = pmat[pidx + t] * (dp[pidx + t] - rs);
        let koff = (base + t) * row + d + h * hd;
        for (var j: u32 = 0u; j < hd; j = j + 1u) {
            dqkv[qoff + j] = dqkv[qoff + j] + ds * qkv[koff + j];
        }
    }
    // score = q·k/√hd → dQ = dS·k/√hd
    for (var j: u32 = 0u; j < hd; j = j + 1u) {
        dqkv[qoff + j] = dqkv[qoff + j] / sqrt(f32(hd));
    }
}
"""

WGSL["attn_dk"] = """
// dK[t] = Σ_{p ≥ t} dS[p,t] * Q[p];写 dqkv 的 K 段
@group(0) @binding(0) var<storage, read> pmat: array<f32>;
@group(0) @binding(1) var<storage, read> dp: array<f32>;
@group(0) @binding(2) var<storage, read> rowsum: array<f32>;
@group(0) @binding(3) var<storage, read> qkv: array<f32>;
@group(0) @binding(4) var<storage, read_write> dqkv: array<f32>;
@group(0) @binding(5) var<storage, read> sz: array<u32>;   // [T, d, heads, hd, B]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    let h = gid.y;
    let b = gid.z;
    if (t >= sz[0u] || h >= sz[2u] || b >= sz[4u]) { return; }
    let T = sz[0u]; let d = sz[1u]; let hd = sz[3u];
    let row = 3u * d;
    let base = b * T;
    // P/dP 布局 [h][p][t]:固定 t 遍历 p,步长为 T
    let pidx0 = (b * sz[2u] + h) * T * T + t;
    let koff = (base + t) * row + d + h * hd;
    for (var j: u32 = 0u; j < hd; j = j + 1u) {
        dqkv[koff + j] = 0.0;
    }
    for (var p: u32 = t; p < T; p = p + 1u) {
        let ds = pmat[pidx0 + p * T] * (dp[pidx0 + p * T] -
                 rowsum[(b * sz[2u] + h) * T + p]);
        for (var j: u32 = 0u; j < hd; j = j + 1u) {
            dqkv[koff + j] = dqkv[koff + j] + ds * qkv[(base + p) * row + h * hd + j];
        }
    }
    // score = q·k/√hd → dK = dS·q/√hd
    for (var j: u32 = 0u; j < hd; j = j + 1u) {
        dqkv[koff + j] = dqkv[koff + j] / sqrt(f32(hd));
    }
}
"""

WGSL["add_rows"] = """
// C[r0[i]*cols + j] += seed[i*j...]:把 seed[B*cols] 按行号表 rowpos[B] 加进 C 的指定行
@group(0) @binding(0) var<storage, read> seed: array<f32>;    // [B*cols]
@group(0) @binding(1) var<storage, read> rowpos: array<u32>;  // [B]
@group(0) @binding(2) var<storage, read_write> c: array<f32>; // [B*rows? → rows_per_seq*B × cols]
@group(0) @binding(3) var<storage, read> sz: array<u32>;      // [B, rows_per_seq, cols, 0]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sz[0u] * sz[2u]) { return; }
    let b = gid.x / sz[2u];
    let j = gid.x % sz[2u];
    let base = b * sz[1u] * sz[2u] + rowpos[b] * sz[2u];
    c[base + j] = c[base + j] + seed[gid.x];
}
"""

WGSL["adamw"] = """
// 逐元素 AdamW:hp = [beta1, beta2, bc1, bc2, lr, wd, eps](f32);sz = [n, 0, 0, 0]
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<storage, read> hp: array<f32>;
@group(0) @binding(5) var<storage, read> sz: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sz[0u]) { return; }
    let gi = g[gid.x];
    var mi = hp[0] * m[gid.x] + (1.0 - hp[0]) * gi;
    var vi = hp[1] * v[gid.x] + (1.0 - hp[1]) * gi * gi;
    m[gid.x] = mi;
    v[gid.x] = vi;
    let mh = mi / hp[2];
    let vh = vi / hp[3];
    var upd = hp[4] * (mh / (sqrt(vh) + hp[6]) + hp[5] * w[gid.x]);
    // 更新幅度逐元素 clamp:梯度量级骤变时 mh/sqrt(vh) 比值可爆,
    // 该 clamp 是训练不发散的保险(Adafactor 同款思路)
    upd = clamp(upd, -0.01, 0.01);
    w[gid.x] = w[gid.x] - upd;
}
"""


# ---- 全 GPU 梯度管线新增(2026-11-15, 目标:每步 read 29→2-3 次/WDDM fence 往返主导) ----

WGSL["emb_lookup"] = """
// x0[row*d + j] = emb[ids[row]*d + j] + pe[(row % T)*d + j]
// id/位置编码查表 GPU 化(emb 权重只在 GPU 更新后 host 副本 stale,查表必须走 GPU)
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> emb: array<f32>;
@group(0) @binding(2) var<storage, read> pe: array<f32>;
@group(0) @binding(3) var<storage, read_write> x0: array<f32>;
@group(0) @binding(4) var<storage, read> sz: array<u32>;   // [rows, d, T, 0]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let rows = sz[0u]; let d = sz[1u]; let T = sz[2u];
    if (idx >= rows * d) { return; }
    let r = idx / d;
    let j = idx % d;
    let tok = ids[r];
    let pv = (r % T) * d + j;
    x0[idx] = emb[tok * d + j] + pe[pv];
}
"""

WGSL["onehot"] = """
// oh[row*V + v] = 1.0 if ids[row]==v else 0.0  (dEmb = onehotᵀ @ dx0 的稀疏左侧)
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read_write> oh: array<f32>;
@group(0) @binding(2) var<storage, read> sz: array<u32>;   // [rows, V, 0, 0]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let rows = sz[0u]; let V = sz[1u];
    if (idx >= rows * V) { return; }
    oh[idx] = select(0.0, 1.0, ids[idx / V] == idx % V);
}
"""

WGSL["sqsum"] = """
// partial[t] = Σ_{i in chunk t} x[i]^2 (chunk 内顺序累加,与 host 原序一致,chunk 间 host 按序加)
// 用途:梯度全局范数的 GPU 归约,把 clip 的 26 次 read 压成 1 次
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> partial: array<f32>;
@group(0) @binding(2) var<storage, read> sz: array<u32>;   // [n, chunk, off, 0]
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    let n = sz[0u]; let chunk = sz[1u]; let off = sz[2u];
    let base = t * chunk;
    if (base >= n) { return; }
    var acc: f32 = 0.0;
    let end = min(base + chunk, n);
    for (var i: u32 = base; i < end; i = i + 1u) {
        acc = acc + x[i] * x[i];
    }
    partial[off + t] = acc;
}
"""

WGSL["attn_dp_bmm"] = """
// dp[bh,p,t] = Σ_j dOut[b,p,h*hd+j] * V[b,t,2d+h*hd+j]  —— batched [T,hd]@[hd,T]ᵀ
// 替代 attn_dp 的 thread=(p,h,b) 串行版;tile 16×16,bh 升 grid.z;累加序(j)不变
@group(0) @binding(0) var<storage, read> dout: array<f32>;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> dp: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;   // [T, d, heads, hd, B]
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let T = sz[0u]; let d = sz[1u]; let heads = sz[2u]; let hd = sz[3u]; let B = sz[4u];
    let bh = gid.z;
    let b = bh / heads;
    let h = bh % heads;
    let row = gid.y; let col = gid.x;           // row=p, col=t
    let lr = lid.y; let lc = lid.x;
    let row0 = row - lr; let col0 = col - lc;
    var acc: f32 = 0.0;
    let kts = (hd + 15u) / 16u;
    for (var kt: u32 = 0u; kt < kts; kt = kt + 1u) {
        let k0 = kt * 16u;
        // A tile: ta[lr,lc] = dOut[b, row0+lr, h*hd + k0+lc]
        let ar = row0 + lr; let ac = k0 + lc;
        ta[lr * 16u + lc] = select(0.0,
            dout[(b * T + ar) * d + h * hd + ac], ar < T && ac < hd);
        // B tile: tb[lr,lc] = V[b, col0+lr, 2d + h*hd + k0+lc]
        let br = col0 + lr; let bc = k0 + lc;
        tb[lr * 16u + lc] = select(0.0,
            qkv[(b * T + br) * 3u * d + 2u * d + h * hd + bc], br < T && bc < hd);
        workgroupBarrier();
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            acc = acc + ta[lr * 16u + j] * tb[lc * 16u + j];
        }
        workgroupBarrier();
    }
    if (row < T && col < T) {
        dp[((b * heads + h) * T + row) * T + col] = acc;
    }
}
"""

WGSL["attn_dp_rowsum"] = """
// rowsum[bh,p] = Σ_{t ≤ p} dp[bh,p,t] * P[bh,p,t]  —— attn_dp_bmm 只产 dp,rowsum 在此补
@group(0) @binding(0) var<storage, read> pmat: array<f32>;
@group(0) @binding(1) var<storage, read> dp: array<f32>;
@group(0) @binding(2) var<storage, read_write> rowsum: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;   // [T, d, heads, hd, B]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let h = gid.y;
    let b = gid.z;
    if (p >= sz[0u] || h >= sz[2u] || b >= sz[4u]) { return; }
    let T = sz[0u];
    let pidx = ((b * sz[2u] + h) * T + p) * T;
    var rs: f32 = 0.0;
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        rs = rs + dp[pidx + t] * pmat[pidx + t];
    }
    rowsum[(b * sz[2u] + h) * T + p] = rs;
}
"""


# ---- attn_fwd 三拆(2026-11-15, 外部审查后实施) ----
# v1 的 thread=(p,h,b) 每 thread 读全 K/V(T×hd×2)≈126KB → DRAM 流量 ~1GB/层 → 50ms/层。
# 三拆后每 kernel 并行度 0.5-2M threads,工作集 qkv+pmat(~12MB) 全在 L2。
# 三个 kernel 的单元素累加/比较顺序与 v1 完全一致 → 逐位一致。
# grid 约定: (cdiv(T,64), T_or_hd, B*heads) —— gid.x 覆盖 t/p,gid.y 逐点,gid.z=bh

WGSL["attn_scores"] = """
// scores[p,t] = (Σ_j q[p,j]*k[t,j]) / sqrt(hd)  仅 t<=p;每 thread 一个 (p,t,bh)
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> pmat: array<f32>;
@group(0) @binding(2) var<storage, read> sz: array<u32>;   // [T, d, heads, hd, B]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let T = sz[0u]; let d = sz[1u]; let heads = sz[2u]; let hd = sz[3u]; let B = sz[4u];
    let p = gid.x;
    let t = gid.y;
    let bh = gid.z;
    let b = bh / heads;
    let h = bh % heads;
    if (p >= T || t > p || bh >= B * heads) { return; }
    let row = 3u * d;
    let base = b * T;
    let qoff = (base + p) * row + h * hd;
    let koff = (base + t) * row + d + h * hd;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < hd; j = j + 1u) {
        s = s + qkv[qoff + j] * qkv[koff + j];
    }
    pmat[((b * heads + h) * T + p) * T + t] = s / sqrt(f32(hd));
}
"""

WGSL["attn_softmax"] = """
// 行内 softmax(t 升序 max/exp/denom,原地归一化写回)——与 v1 三遍循环逐位同序
@group(0) @binding(0) var<storage, read_write> pmat: array<f32>;
@group(0) @binding(1) var<storage, read> sz: array<u32>;   // [T, d, heads, hd, B]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let T = sz[0u]; let heads = sz[2u]; let B = sz[4u];
    let p = gid.x;
    let h = gid.y;
    let b = gid.z;
    if (p >= T || h >= heads || b >= B) { return; }
    let pidx = ((b * heads + h) * T + p) * T;
    var maxs: f32 = -3.4e38;
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        maxs = max(maxs, pmat[pidx + t]);
    }
    var denom: f32 = 0.0;
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        let e = exp(pmat[pidx + t] - maxs);
        pmat[pidx + t] = e;
        denom = denom + e;
    }
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        pmat[pidx + t] = pmat[pidx + t] / denom;
    }
}
"""

WGSL["attn_out"] = """
// out[p,j] = Σ_{t<=p} P[p,t] * V[t,j] —— 每 thread 一个 (p,j,bh);t 升序累加,与 v1 同序
@group(0) @binding(0) var<storage, read> pmat: array<f32>;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> sz: array<u32>;   // [T, d, heads, hd, B]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let T = sz[0u]; let d = sz[1u]; let heads = sz[2u]; let hd = sz[3u]; let B = sz[4u];
    let p = gid.x;
    let j = gid.y;          // head 内通道 [0, hd)
    let bh = gid.z;
    let b = bh / heads;
    let h = bh % heads;
    if (p >= T || j >= hd || bh >= B * heads) { return; }
    let row = 3u * d;
    let base = b * T;
    let pidx = ((b * heads + h) * T + p) * T;
    let obase = (base + p) * d + h * hd + j;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t <= p; t = t + 1u) {
        acc = acc + pmat[pidx + t] * qkv[(base + t) * row + 2u * d + h * hd + j];
    }
    out[obase] = acc;
}
"""
