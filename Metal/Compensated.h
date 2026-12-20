// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <metal_stdlib>
using namespace metal;

// Two floats store a leading value and its rounding residual. Requires
// -fmetal-math-mode=safe so the compiler preserves the error terms.
template<typename T> struct Wide {
    T hi, lo;
};
using Scalar = Wide<float>;
using Vector = Wide<float3>;

template<typename T> inline Wide<T> exactSum(T a, T b) {
    T s = a + b;
    T t = s - a;
    return {s, (a - (s - t)) + (b - t)};
}

// Renormalize a leading value with a small correction (FastTwoSum).
template<typename T> inline Wide<T> corrected(T leading, T correction) {
    T s = leading + correction;
    return {s, correction - (s - leading)};
}

template<typename T> inline Wide<T> operator+(Wide<T> a, Wide<T> b) {
    Wide<T> s = exactSum(a.hi, b.hi);
    return exactSum(s.hi, s.lo + (a.lo + b.lo));
}

template<typename T> inline Wide<T> operator-(Wide<T> a, Wide<T> b) {
    return a + Wide<T>{-b.hi, -b.lo};
}

template<typename T> inline Wide<T> operator*(Wide<T> a, Wide<T> b) {
    T p = a.hi * b.hi;
    return corrected(p, fma(a.hi, b.hi, -p) + (a.lo * b.hi + a.hi * b.lo));
}

inline Vector operator*(Vector a, Scalar b) {
    return a * Vector{float3(b.hi), float3(b.lo)};
}

inline Scalar operator/(Scalar a, Scalar b) {
    float q = a.hi / b.hi;
    return corrected(q, (fma(-q, b.hi, a.hi) + (a.lo - q * b.lo)) / b.hi);
}

inline Scalar root(Scalar x) {
    float r = sqrt(x.hi);
    return r == 0 ? Scalar{0, 0} : corrected(r, (fma(-r, r, x.hi) + x.lo) / (2 * r));
}

inline Scalar innerProduct(Vector a, Vector b) {
    Vector p = a * b;
    Scalar xy = exactSum(p.hi.x, p.hi.y);
    Scalar xyz = exactSum(xy.hi, p.hi.z);
    return exactSum(xyz.hi, xy.lo + xyz.lo + (p.lo.x + p.lo.y + p.lo.z));
}

template<typename T> inline Wide<T> reduceSIMD(Wide<T> value) {
    for (ushort mask = 16; mask > 0; mask >>= 1) {
        Wide<T> other = {simd_shuffle_xor(value.hi, mask), simd_shuffle_xor(value.lo, mask)};
        value = value + other;
    }
    return value;
}
