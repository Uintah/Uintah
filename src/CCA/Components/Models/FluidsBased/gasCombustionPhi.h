/*
 * The MIT License
 *
 * Copyright (c) 1997-2026 The University of Utah
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#ifndef Uintah_Component_Models_FluidsBased_gasCombustionPhi_h
#define Uintah_Component_Models_FluidsBased_gasCombustionPhi_h

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

//---------------------------------------------------------------
// phi-functions of a dense matrix for the exprb32 integrator:
//   phi_k(Z) = sum_{j>=0} Z^j / (j+k)!     (phi_0 = e^Z)
//
// Summing that series directly fails for stiff chemistry: with ||hJ|| ~ 1e3
// the terms grow to ~e^1000 before decaying (overflow / total cancellation).
// Instead, the scaling and modified squaring method (Skaflestad & Wright,
// Appl. Numer. Math. 59, 2009):
//   1. scale   Z_s = Z / 2^s  with ||Z_s||_1 <= 1
//   2. Taylor  e, phi1, phi2, phi3 at Z_s from one shared set of powers;
//              degree m chosen from ||Z_s||_1 so the truncation error is
//              below double-precision roundoff (m <= 18, fewer when non-stiff)
//   3. undo the scaling s times with the exact doubling identities
//        phi_k(2Z) = 2^-k [ e^Z phi_k(Z) + sum_{j=1..k} phi_j(Z)/(k-j)! ]
//      (4 matrix products per doubling)
// Cost (m - 1 + 4s) N x N matrix products, no linear solves, no LAPACK.
//
// Matrices are flat row-major N x N.
//
// Written by James Karr November 2026
//--------------------------------------------------------------

namespace Uintah {

// Scratch reused across calls (sized on first use)
struct PhiWorkspace {
  std::vector<double> Zb;     // balanced copy D^-1 Z D
  std::vector<double> d;      // balancing diagonal (powers of 2)
  std::vector<double> E;      // e^Z
  std::vector<double> phi2;
  std::vector<double> P;      // current power Z_s^j
  std::vector<double> tmp;
};

// Parlett-Reinsch balancing (radix 2, as LAPACK dgebal without permutation):
// B = D^-1 Z D with D = diag(d), d_i powers of 2, so B is exact (no rounding)
// and phi_k(Z) = D phi_k(B) D^-1.  The chemistry Jacobian mixes units (T row
// in K/s per unit Y, species rows in 1/s), which inflates ||Z|| by orders of
// magnitude; balancing removes that, cutting the squaring count and with it
// the roundoff amplification.
inline void phiBalance(std::vector<double>& B, std::vector<double>& d, int N)
{
  d.assign(N, 1.0);
  bool converged = false;
  int  sweeps    = 0;
  while (!converged && sweeps < 100) {
    converged = true;
    sweeps++;
    for (int i = 0; i < N; i++) {
      double c = 0.0;   // off-diagonal column i
      double r = 0.0;   // off-diagonal row i
      for (int j = 0; j < N; j++) {
        if (j == i) {
          continue;
        }
        c += std::abs(B[j * N + i]);
        r += std::abs(B[i * N + j]);
      }
      if (c == 0.0 || r == 0.0) {
        continue;
      }
      const double total = c + r;
      double f = 1.0;
      double g = 0.5 * r;
      while (c < g) {
        f *= 2.0;
        c *= 4.0;
      }
      g = 2.0 * r;
      while (c >= g) {
        f *= 0.5;
        c *= 0.25;
      }
      if ((c + r) / f < 0.95 * total) {
        converged = false;
        d[i] *= f;
        for (int j = 0; j < N; j++) {
          B[i * N + j] /= f;    // row i
          B[j * N + i] *= f;    // column i
        }
      }
    }
  }
}

// C = A * B, all N x N row-major; C must not alias A or B
inline void phiMatMul(const double* A, const double* B, double* C, int N)
{
  for (int n = 0; n < N * N; n++) {
    C[n] = 0.0;
  }
  for (int i = 0; i < N; i++) {
    for (int k = 0; k < N; k++) {
      const double aik = A[i * N + k];
      if (aik == 0.0) {
        continue;   // chemistry Jacobians have structural zeros
      }
      for (int j = 0; j < N; j++) {
        C[i * N + j] += aik * B[k * N + j];
      }
    }
  }
}

// phi1(Z) and phi3(Z) for a dense N x N matrix Z (row-major)
inline void evaluatePhi13(const std::vector<double>& Z, int N,
                          std::vector<double>& phi1,
                          std::vector<double>& phi3,
                          PhiWorkspace& ws)
{
  const int NN = N * N;
  phi1.resize(NN);
  phi3.resize(NN);
  ws.E.resize(NN);
  ws.phi2.resize(NN);
  ws.P.resize(NN);
  ws.tmp.resize(NN);
  std::vector<double>& E    = ws.E;
  std::vector<double>& phi2 = ws.phi2;
  std::vector<double>& P    = ws.P;
  std::vector<double>& tmp  = ws.tmp;

  // 0. Balance: work with B = D^-1 Z D, undo at the end
  ws.Zb = Z;
  std::vector<double>& B = ws.Zb;
  bool finite = true;
  for (int n = 0; n < NN; n++) {
    if (!std::isfinite(B[n])) {
      finite = false;
    }
  }
  if (finite) {
    phiBalance(B, ws.d, N);
  }

  // 1-norm (max column sum)
  double norm = 0.0;
  for (int j = 0; j < N; j++) {
    double colSum = 0.0;
    for (int i = 0; i < N; i++) {
      colSum += std::abs(B[i * N + j]);
    }
    norm = std::max(norm, colSum);
  }

  // Non-finite Jacobian: return NaN so the caller's error test rejects the step
  if (!std::isfinite(norm)) {
    std::fill(phi1.begin(), phi1.end(), std::numeric_limits<double>::quiet_NaN());
    std::fill(phi3.begin(), phi3.end(), std::numeric_limits<double>::quiet_NaN());
    return;
  }

  // 1. Scaling: ||Z / 2^s||_1 <= 1
  int s = 0;
  if (norm > 1.0) {
    s = static_cast<int>(std::ceil(std::log2(norm)));
  }
  const double scale = std::ldexp(1.0, -s);
  const double a     = norm * scale;

  // Taylor degree m: smallest with tail bound a^(m+1)/(m+1)! * e^a <= u
  const double u    = 0.5 * std::numeric_limits<double>::epsilon();
  const double ea   = std::exp(a);
  int    m    = 0;
  double tail = a;              // a^(m+1)/(m+1)! for m = 0
  while (tail * ea > u && m < 30) {
    m++;
    tail *= a / (m + 1);
  }

  // 2. Taylor series at Z_s: start from the j = 0 (identity) terms
  for (int n = 0; n < NN; n++) {
    E[n] = phi1[n] = phi2[n] = phi3[n] = 0.0;
  }
  for (int i = 0; i < N; i++) {
    E[i * N + i]    = 1.0;
    phi1[i * N + i] = 1.0;
    phi2[i * N + i] = 0.5;
    phi3[i * N + i] = 1.0 / 6.0;
  }

  double invFact = 1.0;         // 1/j!
  for (int j = 1; j <= m; j++) {
    if (j == 1) {
      for (int n = 0; n < NN; n++) {
        P[n] = scale * B[n];
      }
    } else {
      // P <- P * B_s
      phiMatMul(P.data(), B.data(), tmp.data(), N);
      for (int n = 0; n < NN; n++) {
        P[n] = scale * tmp[n];
      }
    }
    invFact /= j;
    const double c0 = invFact;                  // 1/j!
    const double c1 = c0 / (j + 1);             // 1/(j+1)!
    const double c2 = c1 / (j + 2);             // 1/(j+2)!
    const double c3 = c2 / (j + 3);             // 1/(j+3)!
    for (int n = 0; n < NN; n++) {
      E[n]    += c0 * P[n];
      phi1[n] += c1 * P[n];
      phi2[n] += c2 * P[n];
      phi3[n] += c3 * P[n];
    }
  }

  // 3. Modified squaring, s times.  Update phi3, phi2, phi1, E in that order
  //    so each uses the previous level's lower-order functions.
  for (int k = 0; k < s; k++) {
    phiMatMul(E.data(), phi3.data(), tmp.data(), N);
    for (int n = 0; n < NN; n++) {
      phi3[n] = 0.125 * (tmp[n] + 0.5 * phi1[n] + phi2[n] + phi3[n]);
    }
    phiMatMul(E.data(), phi2.data(), tmp.data(), N);
    for (int n = 0; n < NN; n++) {
      phi2[n] = 0.25 * (tmp[n] + phi1[n] + phi2[n]);
    }
    phiMatMul(E.data(), phi1.data(), tmp.data(), N);
    for (int n = 0; n < NN; n++) {
      phi1[n] = 0.5 * (tmp[n] + phi1[n]);
    }
    phiMatMul(E.data(), E.data(), tmp.data(), N);
    E.swap(tmp);
  }

  // 4. Undo balancing: phi_k(Z) = D phi_k(B) D^-1 (exact, powers of 2)
  const std::vector<double>& d = ws.d;
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      const double f = d[i] / d[j];
      phi1[i * N + j] *= f;
      phi3[i * N + j] *= f;
    }
  }
}

} // namespace Uintah

#endif
