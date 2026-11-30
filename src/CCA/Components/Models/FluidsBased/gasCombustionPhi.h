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
// The integrator only needs phi1(Z) f and phi3(Z) D_n, so it uses the
// vector form phiPrepare + phiAction (bottom of this file): the same
// scaling and squaring, but only e^Z is squared as a matrix, cost
// (m - 1 + s - 1) products.  evaluatePhi13 is kept as the test reference.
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

  // phiPrepare / phiAction state
  std::vector<double> B;      // balanced, scaled B_s = D^-1 Z D / 2^s
  std::vector<double> Elev;   // e^(B_s 2^l), l = 0..s-1, each N x N
  std::vector<double> X, Y;   // phi_c(.) v columns, c = 1..k (column-major N x k)
  std::vector<double> w;      // D^-1 v
  int  N{0};
  int  s{0};
  int  m{0};
  bool valid{false};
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

//---------------------------------------------------------------
// phi_k(Z) v without forming phi_k(Z)  (used by the integrator;
// evaluatePhi13 above is kept as the test reference)
//
// Exact block identity (Saad 1992; Al-Mohy & Higham 2011): for
//   Zt = [[Z, v e1^T], [0, S]],   S = k x k shift (ones on the superdiagonal),
// column c of the top-right block of e^Zt is phi_c(Z) v.  Scaling and
// squaring e^(Zt/2^s) is block upper triangular,
//   [[E, X], [0, T]]^2 = [[E^2, E X + X T], [0, T^2]],
// which in terms of the columns is the Skaflestad-Wright identity applied to v:
//   phi_c(2W) v = 2^-c [ e^W phi_c(W) v + sum_{j=1..c} phi_j(W) v / (c-j)! ].
// Only E = e^(Z/2^l) needs N x N products; the columns need k
// matrix-vector products per level.
//
// phiPrepare(Z) balances and scales Z, and stores E at every level
// (m - 1 + s - 1 products, none when s = 0).  Then any number of
// phiAction(k, v) calls for that Z cost O((m + s) k N^2) each: the integrator
// uses one prepare per trial step for both phi1 f and phi3 D_n.
//--------------------------------------------------------------
inline bool phiPrepare(const std::vector<double>& Z, int N, PhiWorkspace& ws)
{
  const int NN = N * N;
  ws.N     = N;
  ws.valid = false;
  ws.B     = Z;
  std::vector<double>& B = ws.B;

  for (int n = 0; n < NN; n++) {
    if (!std::isfinite(B[n])) {
      return false;
    }
  }
  phiBalance(B, ws.d, N);

  // 1-norm (max column sum)
  double norm = 0.0;
  for (int j = 0; j < N; j++) {
    double colSum = 0.0;
    for (int i = 0; i < N; i++) {
      colSum += std::abs(B[i * N + j]);
    }
    norm = std::max(norm, colSum);
  }
  if (!std::isfinite(norm)) {
    return false;
  }

  // Scaling ||B_s||_1 <= 1 and Taylor degree, as in evaluatePhi13
  int s = 0;
  if (norm > 1.0) {
    s = static_cast<int>(std::ceil(std::log2(norm)));
  }
  const double scale = std::ldexp(1.0, -s);
  const double a     = norm * scale;
  const double u     = 0.5 * std::numeric_limits<double>::epsilon();
  const double ea    = std::exp(a);
  int    m    = 0;
  double tail = a;
  while (tail * ea > u && m < 30) {
    m++;
    tail *= a / (m + 1);
  }
  ws.s = s;
  ws.m = m;

  for (int n = 0; n < NN; n++) {
    B[n] *= scale;
  }

  // e^(B_s) and its squares, needed only when there is squaring to undo
  if (s > 0) {
    ws.Elev.resize(static_cast<size_t>(s) * NN);
    ws.P.resize(NN);
    ws.tmp.resize(NN);
    double* E = ws.Elev.data();
    std::vector<double>& P   = ws.P;
    std::vector<double>& tmp = ws.tmp;

    for (int n = 0; n < NN; n++) {
      E[n] = 0.0;
    }
    for (int i = 0; i < N; i++) {
      E[i * N + i] = 1.0;
    }
    double invFact = 1.0;
    for (int j = 1; j <= m; j++) {
      if (j == 1) {
        P = B;
      } else {
        phiMatMul(P.data(), B.data(), tmp.data(), N);
        P.swap(tmp);
      }
      invFact /= j;
      for (int n = 0; n < NN; n++) {
        E[n] += invFact * P[n];
      }
    }
    for (int l = 1; l < s; l++) {
      phiMatMul(E + (l - 1) * NN, E + (l - 1) * NN, E + l * NN, N);
    }
  }

  ws.valid = true;
  return true;
}

// out = phi_k(Z) v for the Z of the last phiPrepare (1 <= k <= 3 in practice).
// NaN if that Z was not finite, so the caller's error test rejects the step.
inline void phiAction(PhiWorkspace& ws, int k,
                      const std::vector<double>& v,
                      std::vector<double>& out)
{
  const int N  = ws.N;
  const int NN = N * N;
  out.resize(N);
  if (!ws.valid) {
    std::fill(out.begin(), out.end(), std::numeric_limits<double>::quiet_NaN());
    return;
  }
  const int s = ws.s;
  const int m = ws.m;
  const std::vector<double>& B = ws.B;
  const std::vector<double>& d = ws.d;
  std::vector<double>& X = ws.X;
  std::vector<double>& Y = ws.Y;
  std::vector<double>& w = ws.w;
  X.resize(static_cast<size_t>(k) * N);
  Y.resize(static_cast<size_t>(k) * N);
  w.resize(N);

  // Balanced vector: phi_k(Z) v = D phi_k(B) D^-1 v
  for (int i = 0; i < N; i++) {
    w[i] = v[i] / d[i];
  }

  // 1. X_c = phi_c(B_s) w = sum_{i=0..m} B_s^i w / (i+c)!, by Horner.
  //    Same degree m as e^(B_s): c!/(i+c)! <= 1/i!, so the relative tail is
  //    bounded by the exponential's.
  double coef[32];
  for (int c = 1; c <= k; c++) {
    double f = 1.0;
    for (int j = 2; j <= c; j++) {
      f /= j;                         // 1/c!
    }
    coef[0] = f;
    for (int i = 1; i <= m; i++) {
      coef[i] = coef[i - 1] / (i + c);  // 1/(i+c)!
    }

    double* x = &X[(c - 1) * N];
    double* y = &Y[(c - 1) * N];
    for (int r = 0; r < N; r++) {
      x[r] = coef[m] * w[r];
    }
    for (int i = m - 1; i >= 0; i--) {
      for (int r = 0; r < N; r++) {
        double sum = 0.0;
        for (int q = 0; q < N; q++) {
          sum += B[r * N + q] * x[q];
        }
        y[r] = sum + coef[i] * w[r];
      }
      for (int r = 0; r < N; r++) {
        x[r] = y[r];
      }
    }
  }

  // 2. Undo the scaling one level at a time:
  //    X_c <- 2^-c [ E_l X_c + sum_{j=1..c} X_j / (c-j)! ]
  for (int l = 0; l < s; l++) {
    const double* E = ws.Elev.data() + static_cast<size_t>(l) * NN;
    for (int c = 1; c <= k; c++) {
      const double* x = &X[(c - 1) * N];
      double*       y = &Y[(c - 1) * N];
      for (int r = 0; r < N; r++) {
        double sum = 0.0;
        for (int q = 0; q < N; q++) {
          sum += E[r * N + q] * x[q];
        }
        y[r] = sum;
      }
      double invFact = 1.0;               // 1/(c-j)!, j = c down to 1
      for (int j = c; j >= 1; j--) {
        const double* xj = &X[(j - 1) * N];
        for (int r = 0; r < N; r++) {
          y[r] += invFact * xj[r];
        }
        invFact /= (c - j + 1);
      }
      const double half = std::ldexp(1.0, -c);
      for (int r = 0; r < N; r++) {
        y[r] *= half;
      }
    }
    X.swap(Y);
  }

  // 3. Undo balancing
  for (int i = 0; i < N; i++) {
    out[i] = d[i] * X[(k - 1) * N + i];
  }
}

} // namespace Uintah

#endif
