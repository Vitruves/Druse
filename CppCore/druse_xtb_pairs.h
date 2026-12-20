// SPDX-License-Identifier: Apache-2.0
#pragma once

// Scalar pair functions shared by the double-precision reference and Metal.
// Distances in Bohr, energies in Hartree. The CPU visits each unordered pair
// once. Metal reduces a row per SIMD group, so no atomic updates are needed.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cmath>
#endif

namespace xtb {
#ifdef __METAL_VERSION__
using metal::exp;
using metal::fabs;
using metal::log;
using metal::sqrt;
using metal::tanh;
#else
using std::exp;
using std::fabs;
using std::log;
using std::sqrt;
using std::tanh;
#endif

template<typename T> struct RadialPair {
    T value;
    T derivative; // d(value)/dr
};

// HCT descreening integral (Hawkins, Cramer, Truhlar 1996). Differentiating
// r * integral cancels the moving-limit terms at L = |r-s| and U = r+s.
// a is the offset radius of i, s the scaled offset radius of j.
template<typename T>
inline RadialPair<T> descreen(T r, T a, T s) {
    if (r < T(1e-8f) || a >= r + s) return {T(0), T(0)};
    const T lower = fabs(r - s);
    const T il = T(1) / (a > lower ? a : lower);
    const T iu = T(1) / (r + s);
    const T diff = (iu - il) * (iu + il);
    T h = il - iu;
    if (a < s - r) h += T(2) * (T(1)/a - il);
    const T invR = T(1) / r;
    const T integral = h + T(0.25f) * (r - s*s*invR) * diff
                         + T(0.5f) * invR * log(iu / il);
    return {integral, (h + T(0.5f)*r*diff - integral) * invR};
}

// OBC-II (Onufriev, Bashford, Case 2004). Derivative with respect to the
// sum of the descreening integrals, before the psi transformation.
template<typename T>
inline RadialPair<T> born(T rho, T offset, T sum) {
    const T a = rho - offset;
    const T psi = T(0.5f) * a * sum;
    const T t = tanh(psi * (T(1) + psi * (T(485)/T(100) * psi - T(4)/T(5))));
    const T b = T(1) / (T(1)/a - t/rho);
    const T dt = T(1) + psi * (T(1455)/T(100) * psi - T(8)/T(5));
    return {b, b*b/rho * (T(1)-t*t) * dt * T(0.5f) * a};
}

template<typename T> struct BornPair {
    T energy;
    T radial;     // (dE/dr) / r
    T dProduct;   // dE/d(B_i * B_j)
};

// Still kernel for one unordered pair. Self terms have half weight.
template<typename T>
inline BornPair<T> still(T r2, T product, T prefactor) {
    const T x = T(0.25f)*r2/product;
    const T e = exp(-x);
    const T f2 = r2 + product*e;
    const T energy = -prefactor / sqrt(f2);
    const T scale = -energy / f2;
    return {energy, scale*(T(1) - T(0.25f)*e), T(0.5f)*scale*e*(T(1) + x)};
}

template<typename T>
inline RadialPair<T> coordination(T r, T radii) {
    if (r < T(1e-6f)) return {T(0), T(0)};
    const T s = (T(4)/T(3)) * radii / r;
    const T e = exp(T(16) * (T(1) - s));
    const T count = T(1) / (T(1) + e);
    return {count, -T(16) * s / r * e * count * count};
}

template<typename T> struct PairPotential {
    T energy;
    T radial;     // (dE/dr) / r
};

// Single-reference D4 with rational BJ damping, s6=1, s8=2.7,
// a1=0.52, a2=5 Bohr. Both coefficients carry the same CN weight.
template<typename T>
inline PairPotential<T> dispersion(T r2, T c6, T dipoleProduct) {
    const T ratio = T(3)*sqrt(dipoleProduct);
    const T r0 = (T(52)/T(100))*sqrt(ratio) + T(5);
    const T r02 = r0*r0, r06 = r02*r02*r02;
    const T r6 = r2*r2*r2;
    const T f6 = T(1) / (r6 + r06);
    const T f8 = T(1) / (r6*r2 + r06*r02);
    const T e6 = -c6*f6;
    const T e8 = -(T(27)/T(10))*c6*ratio*f8;
    return {e6 + e8, -T(6)*e6*f6*r2*r2 - T(8)*e8*f8*r6};
}

// GFN2 repulsion uses k=1 for light-light pairs (H/He), 1.5 otherwise.
template<typename T>
inline PairPotential<T> repulsion(T r2, T zProduct, T aProduct, bool light) {
    const T r = sqrt(r2);
    const T k = light ? T(1) : T(1.5f);
    const T power = light ? r : r*sqrt(r);
    const T arg = sqrt(aProduct)*power;
    const T energy = zProduct/r*exp(-arg);
    return {energy, -energy*(T(1) + k*arg)/r2};
}

} // namespace xtb
