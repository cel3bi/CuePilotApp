// Convolution kernels for the board recogniser. NHWC floats, WebAssembly SIMD.
// Build: node build.mjs --kernel   (uses `zig cc`)
#include <wasm_simd128.h>
#define EXPORT(n) __attribute__((export_name(#n)))
typedef v128_t V;
#define LD wasm_v128_load
#define ST wasm_v128_store
#define MA(a, x, y) wasm_f32x4_add(a, wasm_f32x4_mul(x, y))

// 3x3, any stride; k: [9][ci][co]
EXPORT(conv3) void conv3(const float *x, int h, int w, int ci, int co, int s, const float *k, const float *b, float *y) {
  int H = (h + s - 1) / s, W = (w + s - 1) / s;
  V z = wasm_f32x4_splat(0);
  for (int j = 0; j < H; j++)
    for (int i = 0; i < W; i++, y += co)
      for (int o = 0; o < co; o += 4) {
        V a = LD(b + o);
        for (int q = 0; q < 9; q++) {
          int yy = j * s + q / 3 - 1, xx = i * s + q % 3 - 1;
          if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
          const float *p = x + (yy * w + xx) * ci, *kk = k + q * ci * co + o;
          for (int c = 0; c < ci; c++) a = MA(a, wasm_f32x4_splat(p[c]), LD(kk + c * co));
        }
        ST(y + o, wasm_f32x4_max(a, z));
      }
}

// depthwise 3x3; k: [9][c]
EXPORT(dw3) void dw3(const float *x, int h, int w, int c, int s, int d, const float *k, const float *b, float *y) {
  int H = (h + s - 1) / s, W = (w + s - 1) / s;
  V z = wasm_f32x4_splat(0);
  for (int j = 0; j < H; j++) {
    int cy = j * s;
    for (int i = 0; i < W; i++, y += c) {
      int cx = i * s;
      const float *p = x + (cy * w + cx) * c;
      if (cy >= d && cy < h - d && cx >= d && cx < w - d) {
        int u = d * w * c, l = d * c;
        for (int o = 0; o < c; o += 4) {
          const float *q = p + o, *kk = k + o;
          V a = LD(b + o);
          a = MA(a, LD(q - u - l), LD(kk)); a = MA(a, LD(q - u), LD(kk + c)); a = MA(a, LD(q - u + l), LD(kk + 2 * c));
          a = MA(a, LD(q - l), LD(kk + 3 * c)); a = MA(a, LD(q), LD(kk + 4 * c)); a = MA(a, LD(q + l), LD(kk + 5 * c));
          a = MA(a, LD(q + u - l), LD(kk + 6 * c)); a = MA(a, LD(q + u), LD(kk + 7 * c)); a = MA(a, LD(q + u + l), LD(kk + 8 * c));
          ST(y + o, wasm_f32x4_max(a, z));
        }
      } else
        for (int o = 0; o < c; o += 4) {
          V a = LD(b + o);
          for (int t = 0; t < 9; t++) {
            int yy = cy + (t / 3 - 1) * d, xx = cx + (t % 3 - 1) * d;
            if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
            a = MA(a, LD(x + (yy * w + xx) * c + o), LD(k + t * c + o));
          }
          ST(y + o, wasm_f32x4_max(a, z));
        }
    }
  }
}

// 1x1 over n pixels; k: [ci][co], co a multiple of 4 (pad); r: added before the ReLU, or 0
EXPORT(pw) void pw(const float *x, int n, int ci, int co, const float *k, const float *b, const float *r, int relu, float *y) {
  V z = wasm_f32x4_splat(relu ? 0.f : -3.4e38f);
  int i = 0;
  for (; i + 2 <= n; i += 2) {
    const float *p = x + i * ci, *p2 = p + ci;
    int o = 0;
    for (; o + 16 <= co; o += 16) {
      V a0 = LD(b + o), a1 = LD(b + o + 4), a2 = LD(b + o + 8), a3 = LD(b + o + 12), b0 = a0, b1 = a1, b2 = a2, b3 = a3;
      const float *kk = k + o;
      for (int c = 0; c < ci; c++, kk += co) {
        V u = wasm_v128_load32_splat(p + c), v = wasm_v128_load32_splat(p2 + c), k0 = LD(kk), k1 = LD(kk + 4), k2 = LD(kk + 8), k3 = LD(kk + 12);
        a0 = MA(a0, u, k0); a1 = MA(a1, u, k1); a2 = MA(a2, u, k2); a3 = MA(a3, u, k3);
        b0 = MA(b0, v, k0); b1 = MA(b1, v, k1); b2 = MA(b2, v, k2); b3 = MA(b3, v, k3);
      }
      float *q = y + i * co + o, *q2 = q + co;
      if (r) {
        const float *s = r + i * co + o, *s2 = s + co;
        a0 = wasm_f32x4_add(a0, LD(s)); a1 = wasm_f32x4_add(a1, LD(s + 4)); a2 = wasm_f32x4_add(a2, LD(s + 8)); a3 = wasm_f32x4_add(a3, LD(s + 12));
        b0 = wasm_f32x4_add(b0, LD(s2)); b1 = wasm_f32x4_add(b1, LD(s2 + 4)); b2 = wasm_f32x4_add(b2, LD(s2 + 8)); b3 = wasm_f32x4_add(b3, LD(s2 + 12));
      }
      ST(q, wasm_f32x4_max(a0, z)); ST(q + 4, wasm_f32x4_max(a1, z)); ST(q + 8, wasm_f32x4_max(a2, z)); ST(q + 12, wasm_f32x4_max(a3, z));
      ST(q2, wasm_f32x4_max(b0, z)); ST(q2 + 4, wasm_f32x4_max(b1, z)); ST(q2 + 8, wasm_f32x4_max(b2, z)); ST(q2 + 12, wasm_f32x4_max(b3, z));
    }
    for (; o < co; o += 4)
      for (int e = 0; e < 2; e++) {
        V a = LD(b + o);
        for (int c = 0; c < ci; c++) a = MA(a, wasm_v128_load32_splat(p + e * ci + c), LD(k + c * co + o));
        if (r) a = wasm_f32x4_add(a, LD(r + (i + e) * co + o));
        ST(y + (i + e) * co + o, wasm_f32x4_max(a, z));
      }
  }
  for (; i < n; i++)
    for (int o = 0; o < co; o += 4) {
      V a = LD(b + o);
      for (int c = 0; c < ci; c++) a = MA(a, wasm_v128_load32_splat(x + i * ci + c), LD(k + c * co + o));
      if (r) a = wasm_f32x4_add(a, LD(r + i * co + o));
      ST(y + i * co + o, wasm_f32x4_max(a, z));
    }
}

// nearest 2x upsample plus a skip
EXPORT(up2) void up2(const float *x, int h, int w, int c, const float *r, float *y) {
  for (int j = 0; j < h * 2; j++)
    for (int i = 0; i < w * 2; i++) {
      const float *p = x + ((j >> 1) * w + (i >> 1)) * c, *s = r + (j * w * 2 + i) * c;
      float *q = y + (j * w * 2 + i) * c;
      for (int o = 0; o < c; o += 4) ST(q + o, wasm_f32x4_add(LD(p + o), LD(s + o)));
    }
}
