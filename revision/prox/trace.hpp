// Passive observation by default. One explicitly selected branch changes
// the sign of the signed lower-bound contribution for diagnostic purposes.
#pragma once

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace audit {
using Array = std::vector<double>;
inline bool signed_support = false;
inline std::int64_t count = 0;
inline std::int64_t outer = -1, inner = -1;
inline double step = 0, c = 0;
inline Array sy, sz, sat, sct, lower, upper, delta;

template <class V>
void copy(Array& a, const V& v) {
  a.resize(v.size());
  for (std::size_t i = 0; i != a.size(); ++i) a[i] = v[i];
}

inline void number(double x) {
  if (std::isfinite(x)) std::cout << x;
  else if (std::isnan(x)) std::cout << "\"nan\"";
  else std::cout << (x > 0 ? "\"inf\"" : "\"-inf\"");
}

template <class V>
void array(const char* key, const V& v) {
  std::cout << ",\"" << key << "\":[";
  for (std::int64_t i = 0; i < static_cast<std::int64_t>(v.size()); ++i) {
    if (i) std::cout << ',';
    number(v[i]);
  }
  std::cout << ']';
}

inline void iteration(std::int64_t outer_id, std::int64_t inner_id, double alpha) {
  ++count;
  outer = outer_id;
  inner = inner_id;
  step = alpha;
}

template <class Y, class Z, class A, class C, class L, class U, class D>
void incoming(const Y& y, const Z& z, const A& at, const C& ct,
              const L& l, const U& u, const D& ruiz_delta, double ruiz_c) {
  if (y.size() != 0) throw std::runtime_error("Only condensed inputs without equalities");
  copy(sy, y);
  copy(sz, z);
  copy(sat, at);
  copy(sct, ct);
  copy(lower, l);
  copy(upper, u);
  copy(delta, ruiz_delta);
  c = ruiz_c;
}

inline void begin(bool nonzero, bool hit) {
  std::cout << "{\"kind\":\"test\",\"index\":" << count << ",\"outer\":" << outer
            << ",\"inner_zero_based\":" << inner << ",\"alpha\":";
  number(step);
  std::cout << ",\"nonzero\":" << nonzero << ",\"decision\":" << hit;
  if (count == 1 || hit) {
    std::cout << ",\"c\":";
    number(c);
    array("delta", delta);
    array("dy_scaled", sy);
    array("dz_scaled", sz);
    array("ATdy_scaled", sat);
    array("CTdz_scaled", sct);
    array("lower_scaled", lower);
    array("upper_scaled", upper);
  }
}

inline void zero() {
  begin(false, false);
  std::cout << "}\n";
}

template <class Y, class Z, class A, class C>
void evaluated(double lb1, double lb2, double ub, bool hit,
               const Y& y, const Z& z, const A& at, const C& ct) {
  begin(true, hit);
  std::cout << ",\"lower_bound_1\":";
  number(lb1);
  std::cout << ",\"lower_bound_2\":";
  number(lb2);
  std::cout << ",\"upper_bound\":";
  number(ub);
  if (count == 1 || hit) {
    array("dy", y);
    array("dz", z);
    array("ATdy", at);
    array("CTdz", ct);
  }
  std::cout << "}\n";
}
}  // namespace audit
