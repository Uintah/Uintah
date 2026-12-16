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

//______________________________________________________________________
//  mechCheck: developer tool, run by Mechanisms/generateMechanisms.sh (not
//  compiled by make), compiled once per mechanism with
//      -include <name>.h -DUINTAH_MECH=<ident>
//  Verifies the generated rhs / rhsJac against ReactionMech:
//    (a) rhs        vs a reference RHS built from ReactionMech's public API
//    (b) rhsJac's J vs central finite differences of that reference RHS
//    (c) rhsJac's f vs rhs's f
//  at a few (T, rho) states with every species present.  Prints a table;
//  exit 0 on pass, 1 on failure.
//
//  Written by James Karr December 2026
//______________________________________________________________________

#include <CCA/Components/Models/FluidsBased/gasCombustionMechanism.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#ifndef UINTAH_MECH
#error "compile with -DUINTAH_MECH=<ident> -include <ident>.h"
#endif

using namespace Uintah;
typedef Mechanisms::UINTAH_MECH Mech;

namespace {

const int NS = Mech::NSTATE;
const int NA = Mech::NALL;

// Reference RHS, same formulas as gasCombustion::chemStep but for every species
struct Reference {
  const ReactionMech& mech;
  ReactionMech::Workspace ws;
  std::vector<double> C, cp, q, S;

  explicit Reference(const ReactionMech& m) : mech(m) {}

  void rhs(double T, const double* Y, double rho, double* f)
  {
    const std::vector<double>& Mw = mech.Mw();
    const std::vector<double>& Ri = mech.Ri();
    C.assign(NA, 0.0);
    for (int k = 0; k < NA; k++) {
      C[k] = 1e-3 * rho * Y[k] / Mw[k];
    }
    mech.globalRates(T, C, ws, q);
    double qdot = mech.heatRelease(q, T, ws);
    mech.massSource(q, ws, S);                // fills ws.sdot for ALL species
    mech.cpSpecificHeat(T, cp);
    double cv = 0.0;
    for (int k = 0; k < NA; k++) {
      cv += Y[k] * Ri[k] * (cp[k] - 1.0);
    }
    f[0] = qdot / (rho * cv);
    for (int k = 0; k < NA; k++) {
      f[1 + k] = 1e3 * Mw[k] * ws.sdot[k] / rho;
    }
  }
};

} // unnamed namespace

int main()
{
  try {
    ReactionMech mech;
    mech.parseXML(Mech::xml(), Mech::speciesName(NA - 1), Mech::name());
    if (mech.nAll() != NA) {
      std::cout << "FAIL: species count mismatch (xml " << mech.nAll() << ", header " << NA << ")\n";
      return 1;
    }
    for (int k = 0; k < NA; k++) {
      if (mech.name(k) != Mech::speciesName(k)) {
        std::cout << "FAIL: species name mismatch at " << k << "\n";
        return 1;
      }
    }

    Reference ref(mech);
    const double TmidMin = mech.TmidMin();
    const double TmidMax = mech.TmidMax();
    std::vector<double> Ts = {0.8 * TmidMin, 1.2 * TmidMax, 2.0 * TmidMin};
    if (TmidMin < TmidMax) {
      // Extra state between the extreme switches so species sit on both
      // branches.  Keep the finite-difference step (1e-6 T) from straddling
      // any species' switch: move up 1% until clear of every Tmid.
      double Tbetween = 0.5 * (TmidMin + TmidMax);
      bool nearSwitch = true;
      while (nearSwitch) {
        nearSwitch = false;
        for (int k = 0; k < NA; k++) {
          if (std::abs(Tbetween - mech.Tmid(k)) < 1e-3 * Tbetween) {
            nearSwitch = true;
          }
        }
        if (nearSwitch) {
          Tbetween *= 1.01;
        }
      }
      Ts.push_back(Tbetween);
    }
    const double rhos[2] = {0.2, 1.0};

    std::vector<double> Y(NA), fRef(NS), fGen(NS), fJ(NS), J(NS * NS), Jfd(NS * NS);
    std::vector<double> fp(NS), fm(NS), Yp(NA);

    double sum = 0.0;
    for (int k = 0; k < NA; k++) { sum += k + 1.0; }
    for (int k = 0; k < NA; k++) { Y[k] = (k + 1.0) / sum; }

    bool ok = true;
    std::printf("mechanism %s  (nAll=%d, %d reactions)\n", Mech::name(), NA, mech.nReactions());
    std::printf("temperatures:");
    for (double T : Ts) {
      std::printf(" %.6g", T);
    }
    std::printf(" K\n");
    std::printf("%8s %6s  %12s %12s %12s\n", "T", "rho", "max f err", "max J err", "max f-J err");

    for (double T : Ts) {
      for (double rho : rhos) {
        ref.rhs(T, Y.data(), rho, fRef.data());
        Mech::rhs(T, Y.data(), rho, fGen.data());
        Mech::rhsJac(T, Y.data(), rho, fJ.data(), J.data());

        // (a) f tolerance
        double scaleSp = 0.0;
        for (int i = 1; i < NS; i++) { scaleSp = std::max(scaleSp, std::abs(fRef[i])); }
        double worstF = 0.0, worstFJ = 0.0;
        for (int i = 0; i < NS; i++) {
          double scale = (i == 0) ? std::abs(fRef[0]) : scaleSp;
          double ref_i = std::max(std::abs(fRef[i]), 1e-3 * scale) + 1e-300;
          double e = std::abs(fGen[i] - fRef[i]) / ref_i;
          worstF = std::max(worstF, e);
          if (e > 1e-9) { ok = false; }
          // (c)
          double eJ = std::abs(fJ[i] - fGen[i]) / ref_i;
          worstFJ = std::max(worstFJ, eJ);
          if (eJ > 1e-12) { ok = false; }
        }

        // (b) central finite differences of the reference RHS
        for (int j = 0; j < NS; j++) {
          double h, base;
          Yp = Y;
          double Tp = T;
          if (j == 0) {
            h = 1e-6 * T;
          } else {
            h = 1e-7;
          }
          base = (j == 0) ? T : Y[j - 1];
          double Tm = T;
          std::vector<double> Ym = Y;
          if (j == 0) { Tp = base + h; Tm = base - h; }
          else        { Yp[j - 1] = base + h; Ym[j - 1] = base - h; }
          ref.rhs(Tp, Yp.data(), rho, fp.data());
          ref.rhs(Tm, Ym.data(), rho, fm.data());
          for (int i = 0; i < NS; i++) {
            Jfd[i * NS + j] = (fp[i] - fm[i]) / (2.0 * h);
          }
        }
        double worstJ = 0.0;
        for (int i = 0; i < NS; i++) {
          double rowMax = 0.0;
          for (int j = 0; j < NS; j++) { rowMax = std::max(rowMax, std::abs(J[i * NS + j])); }
          if (rowMax == 0.0) {
            rowMax = 1.0;   // all-zero row: compare absolutely
          }
          double e = 0.0;
          for (int j = 0; j < NS; j++) {
            e = std::max(e, std::abs(Jfd[i * NS + j] - J[i * NS + j]) / rowMax);
          }
          worstJ = std::max(worstJ, e);
          if (e > 1e-5) { ok = false; }
        }
        std::printf("%8.1f %6.2f  %12.3e %12.3e %12.3e\n", T, rho, worstF, worstJ, worstFJ);
      }
    }

    std::cout << (ok ? "PASS" : "FAIL") << ": " << Mech::name() << "\n";
    return ok ? 0 : 1;
  }
  catch (const std::exception& e) {
    std::cout << "FAIL: mechCheck exception: " << e.what() << "\n";
    return 1;
  }
}
