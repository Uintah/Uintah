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
//  mechGen: developer tool, run by Mechanisms/generateMechanisms.sh (not
//  compiled by make).  Turns a mechanism XML file (written
//  by yaml2xml.py) into a C++ header holding an unrolled, sparse,
//  analytical right-hand side and Jacobian for the constant-volume
//  reactor ODE
//      u = [T, Y_0 ... Y_{nAll-1}]   (all species independent)
//  plus the registration TU that hooks the mechanism into the
//  MechanismFactory.
//
//  Usage:
//    mechGen <mech.xml> <outDir>
//        writes <outDir>/<ident>.h and <outDir>/<ident>_register.cc
//    mechGen --registry <out.cc> name1 name2 ...
//        writes the MechanismList.cc table for the given mechanisms
//
//  The generated code is closure-independent; the closure species given
//  to ReactionMech while parsing is irrelevant.  Outputs are written to
//  a temporary file then renamed, and only when the content changed.
//  The generated files are committed to the source tree.
//
//  Written by James Karr December 2026
//______________________________________________________________________

#include <CCA/Components/Models/FluidsBased/gasCombustionMechanism.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace Uintah {

class MechanismCodeGen {

public:

  MechanismCodeGen(const ReactionMech& mech, const std::string& baseName,
                   const std::string& ident, const std::string& xmlText)
    : d_m(mech), d_base(baseName), d_id(ident), d_xml(xmlText) {}

  std::string header()
  {
    std::ostringstream o;
    emitHeader(o);
    return o.str();
  }

private:

  const ReactionMech& d_m;
  std::string d_base;
  std::string d_id;
  std::string d_xml;

  //------------------------------------------------------------------
  // formatting helpers
  //------------------------------------------------------------------
  static std::string num(double v)
  {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    std::string s(buf);
    if (s.find_first_of(".en") == std::string::npos) {   // plain integer text
      s += ".0";
    }
    return s;
  }

  static std::string idx(int k) { return "[" + std::to_string(k) + "]"; }

  // species-indexed net-coefficient sum  sum_R arr[k] - sum_P arr[k]
  static std::string netSum(const char* arr, const std::map<int,int>& coef)
  {
    std::string s;
    for (const auto& kv : coef) {
      if (kv.second == 0) {
        continue;
      }
      int c = kv.second;
      std::string term = std::string(arr) + idx(kv.first);
      if (std::abs(c) != 1) {
        term = num(std::abs(c)) + "*" + term;
      }
      if (s.empty()) {
        s = (c < 0 ? "-" : "") + term;
      } else {
        s += (c < 0 ? " - " : " + ") + term;
      }
    }
    return s.empty() ? "0.0" : s;
  }

  // product of C[k]^count over a species -> count map, skipping skipK
  // once (derivative with respect to C[skipK]); returns "1.0" if empty
  static std::string conc(const std::map<int,int>& cnt, int skipK = -1)
  {
    std::string s;
    auto add = [&](const std::string& f) {
      s += (s.empty() ? "" : "*") + f;
    };
    for (const auto& kv : cnt) {
      int c = kv.second;
      if (kv.first == skipK) {
        c -= 1;
        if (c > 0) {
          add(num(kv.second));   // d/dC (C^n) = n C^(n-1)
        }
      }
      for (int i = 0; i < c; i++) {
        add("C" + idx(kv.first));
      }
    }
    return s.empty() ? "1.0" : s;
  }

  static std::string table(std::ostream& o, const char* name,
                           const std::vector<double>& v)
  {
    o << "    static constexpr double " << name << "[NALL] = {";
    for (size_t i = 0; i < v.size(); i++) {
      o << (i ? ", " : "") << num(v[i]);
    }
    o << "};\n";
    return name;
  }

  // A exp(n logT - EaR / T) with trivial pieces dropped
  static std::string arrh(double A, double n, double EaR)
  {
    std::string e;
    if (n != 0.0) {
      e += num(n) + "*logT";
    }
    if (EaR != 0.0) {
      e += (EaR > 0.0 ? (e.empty() ? "-" : " - ") : (e.empty() ? "" : " + "))
         + num(std::abs(EaR)) + "*invT";
    }
    if (e.empty()) {
      return num(A);
    }
    return num(A) + "*std::exp(" + e + ")";
  }

  // n/T + EaR/T^2
  static std::string dlnArrh(double n, double EaR)
  {
    std::string e;
    if (n != 0.0) {
      e += num(n) + "*invT";
    }
    if (EaR != 0.0) {
      e += (e.empty() ? "" : " + ") + num(EaR) + "*invT2";
    }
    return e.empty() ? "0.0" : e;
  }

  //------------------------------------------------------------------
  // header
  //------------------------------------------------------------------
  void emitHeader(std::ostream& o)
  {
    const int nAll = d_m.d_nAll;

    o << "// Generated by mechGen from xml/" << d_base << ".xml -- DO NOT EDIT.  "
         "Regenerate with Mechanisms/generateMechanisms.sh\n";
    o << "#ifndef UINTAH_MECHANISM_" << d_id << "_H\n";
    o << "#define UINTAH_MECHANISM_" << d_id << "_H\n";
    o << "#include <algorithm>\n#include <cmath>\n\n";
    o << "namespace Uintah { namespace Mechanisms {\n\n";
    o << "struct " << d_id << " {\n";
    o << "  static constexpr int NALL   = " << nAll << ";      // species, mechanism order\n";
    o << "  static constexpr int NSTATE = NALL + 1;    // u = [T, Y_0 .. Y_{NALL-1}]\n";
    o << "  static constexpr const char* name() { return \"" << d_base << "\"; }\n";
    o << "  static const char* xml()\n  {\n";
    emitXml(o);
    o << "  }\n";
    o << "  static const char* speciesName(int k)\n  {\n";
    o << "    static const char* const names[NALL] = {";
    for (int k = 0; k < nAll; k++) {
      o << (k ? ", " : "") << "\"" << d_m.d_names[k] << "\"";
    }
    o << "};\n    return (k >= 0 && k < NALL) ? names[k] : \"\";\n  }\n\n";

    o << "  // f[NSTATE]: f[0] = dT/dt [K/s]; f[1+k] = dY_k/dt [1/s] for every species k\n";
    o << "  static inline void rhs(double T, const double* Y, double rho, double* f)\n";
    o << "  {\n    eval<false>(T, Y, rho, f, nullptr);\n  }\n\n";
    o << "  // as rhs, plus J[NSTATE*NSTATE] row-major, J[i*NSTATE + j] = d f_i / d u_j\n";
    o << "  // with every Y_k an independent variable (no closure folding)\n";
    o << "  static inline void rhsJac(double T, const double* Y, double rho, double* f, double* J)\n";
    o << "  {\n    eval<true>(T, Y, rho, f, J);\n  }\n\n";

    o << "private:\n";
    o << "  // exp(-x) for x >= 0, guarded for huge x (same as ReactionMech)\n";
    o << "  static inline double safeExpNeg(double x) { return (x > 745.0) ? 0.0 : std::exp(-x); }\n\n";

    // Constants and NASA7 tables are function-local statics of eval(), not
    // static data members: in C++14 an odr-used static constexpr member needs
    // an out-of-line definition, which a header cannot provide without
    // breaking the one-definition rule.  Local statics of an inline function
    // are a single object across translation units in every standard.
    o << "  template<bool JAC>\n";
    o << "  static inline void eval(double T, const double* Y, double rho, double* f, double* J)\n";
    o << "  {\n";
    o << "    static constexpr double RU    = " << num(ReactionMech::Ru) << ";\n";
    if (uniformTmid()) {
      o << "    static constexpr double TMID  = " << num(d_m.d_Tmid[0]) << ";\n";
    }
    o << "    static constexpr double CONC0 = " << num(1e-6 * ReactionMech::Patm / ReactionMech::Ru)
      << ";   // 1e-6 Patm / Ru\n";
    o << "    static constexpr double LN10  = 2.302585092994046;\n";
    o << "    (void)LN10;\n";

    if (!uniformTmid()) {
      table(o, "TMIDK", d_m.d_Tmid);   // per-species NASA7 switch temperature
    }
    table(o, "MW", d_m.d_Mw);
    table(o, "RI", d_m.d_Ri);
    table(o, "CP0LO", d_m.d_cp0_LowT);  table(o, "CP1LO", d_m.d_cp1_LowT);
    table(o, "CP2LO", d_m.d_cp2_LowT);  table(o, "CP3LO", d_m.d_cp3_LowT);
    table(o, "CP4LO", d_m.d_cp4_LowT);
    table(o, "CP0HI", d_m.d_cp0_HighT); table(o, "CP1HI", d_m.d_cp1_HighT);
    table(o, "CP2HI", d_m.d_cp2_HighT); table(o, "CP3HI", d_m.d_cp3_HighT);
    table(o, "CP4HI", d_m.d_cp4_HighT);
    table(o, "H0LO", d_m.d_h0_LowT);  table(o, "H1LO", d_m.d_h1_LowT);
    table(o, "H2LO", d_m.d_h2_LowT);  table(o, "H3LO", d_m.d_h3_LowT);
    table(o, "H4LO", d_m.d_h4_LowT);  table(o, "H5LO", d_m.d_h5_LowT);
    table(o, "H0HI", d_m.d_h0_HighT); table(o, "H1HI", d_m.d_h1_HighT);
    table(o, "H2HI", d_m.d_h2_HighT); table(o, "H3HI", d_m.d_h3_HighT);
    table(o, "H4HI", d_m.d_h4_HighT); table(o, "H5HI", d_m.d_h5_HighT);
    table(o, "G0LO", d_m.d_g0_LowT);  table(o, "G1LO", d_m.d_g1_LowT);
    table(o, "G2LO", d_m.d_g2_LowT);  table(o, "G3LO", d_m.d_g3_LowT);
    table(o, "G4LO", d_m.d_g4_LowT);  table(o, "G5LO", d_m.d_g5_LowT);
    table(o, "G6LO", d_m.d_g6_LowT);
    table(o, "G0HI", d_m.d_g0_HighT); table(o, "G1HI", d_m.d_g1_HighT);
    table(o, "G2HI", d_m.d_g2_HighT); table(o, "G3HI", d_m.d_g3_HighT);
    table(o, "G4HI", d_m.d_g4_HighT); table(o, "G5HI", d_m.d_g5_HighT);
    table(o, "G6HI", d_m.d_g6_HighT);
    o << "\n";
    emitBody(o);
    o << "  }\n";
    o << "};\n\n}}\n#endif\n";
  }

  // The embedded XML as a raw string literal (chunks <= 60000 chars)
  void emitXml(std::ostream& o)
  {
    std::string delim = "MECHXML";
    while (d_xml.find(")" + delim + "\"") != std::string::npos) {
      delim += "X";
    }
    const size_t chunk = 60000;
    o << "    static const char* const text =\n";
    if (d_xml.empty()) {
      o << "      \"\"\n";
    }
    for (size_t p = 0; p < d_xml.size(); p += chunk) {
      o << "      R\"" << delim << "(" << d_xml.substr(p, chunk) << ")" << delim << "\"\n";
    }
    o << "      ;\n    return text;\n";
  }

  // True when every species switches NASA7 polynomials at the same temperature
  bool uniformTmid() const
  {
    for (int k = 1; k < d_m.d_nAll; k++) {
      if (std::abs(d_m.d_Tmid[k] - d_m.d_Tmid[0]) != 0.0) {
        return false;
      }
    }
    return true;
  }

  // Thermo statements for one species k, one NASA7 branch (sfx = "HI" or "LO")
  void emitThermo(std::ostream& o, const char* sfx, const std::string& ind)
  {
    const std::string cont = ind + "      ";
    o << ind << "g[k]  = G0" << sfx << "[k]*(1.0 - logT) - G1" << sfx << "[k]*T - G2" << sfx
      << "[k]*T2 - G3" << sfx << "[k]*T3\n"
      << cont << "- G4" << sfx << "[k]*T4 + G5" << sfx << "[k]*invT - G6" << sfx << "[k];\n";
    o << ind << "u[k]  = RU*(H0" << sfx << "[k]*T + H1" << sfx << "[k]*T2 + H2" << sfx
      << "[k]*T3 + H3" << sfx << "[k]*T4\n"
      << cont << "+ H4" << sfx << "[k]*T5 + H5" << sfx << "[k] - T);\n";
    o << ind << "cp[k] = CP0" << sfx << "[k] + CP1" << sfx << "[k]*T + CP2" << sfx
      << "[k]*T2 + CP3" << sfx << "[k]*T3 + CP4" << sfx << "[k]*T4;\n";
    o << ind << "if (JAC) {   // JAC is a template constant: dead branch removed\n";
    o << ind << "  dg[k]  = -G0" << sfx << "[k]*invT - G1" << sfx << "[k] - 2.0*G2" << sfx
      << "[k]*T - 3.0*G3" << sfx << "[k]*T2\n"
      << ind << "         - 4.0*G4" << sfx << "[k]*T3 - G5" << sfx << "[k]*invT2;\n";
    o << ind << "  dcp[k] = CP1" << sfx << "[k] + 2.0*CP2" << sfx << "[k]*T + 3.0*CP3" << sfx
      << "[k]*T2 + 4.0*CP4" << sfx << "[k]*T3;\n";
    o << ind << "  dudT[k] = RU*(cp[k] - 1.0);\n";
    o << ind << "}\n";
  }

  //------------------------------------------------------------------
  // eval() body
  //------------------------------------------------------------------
  void emitBody(std::ostream& o)
  {
    const int nAll = d_m.d_nAll;
    const int ns   = nAll + 1;

    const bool uniform = uniformTmid();
    if (uniform) {
      o << "    const bool hi = (T > TMID);   // same NASA7 branch rule as ReactionMech\n";
    }
    o << "    const double logT = std::log(T), invT = 1.0/T, invT2 = invT*invT;\n";
    o << "    const double T2 = T*T, T3 = T2*T, T4 = T3*T, T5 = T4*T;\n";
    o << "    const double rtc = CONC0*invT;   // 1e-6 Patm/(Ru T)\n";
    o << "    const double cFac = 1e-3*rho;\n\n";
    o << "    double C[NALL], g[NALL], u[NALL], cp[NALL];\n";
    o << "    double dg[NALL], dudT[NALL], dcp[NALL];   // filled only when JAC\n";
    o << "    (void)rtc; (void)C; (void)g; (void)u; (void)dg; (void)dudT;   // unused by some mechanisms\n";
    o << "    for (int k = 0; k < NALL; k++) {\n";
    o << "      C[k] = cFac*Y[k]/MW[k];   // mol/cm^3\n";
    o << "    }\n";
    if (uniform) {
      for (int pass = 0; pass < 2; pass++) {
        const char* sfx = pass ? "LO" : "HI";
        o << (pass ? "    } else {\n" : "    if (hi) {\n");
        o << "      for (int k = 0; k < NALL; k++) {\n";
        emitThermo(o, sfx, "        ");
        o << "      }\n";
      }
      o << "    }\n\n";
    } else {
      // Species switch polynomials at their own temperatures: one loop, branch per species
      o << "    for (int k = 0; k < NALL; k++) {\n";
      o << "      if (T > TMIDK[k]) {   // same NASA7 branch rule as ReactionMech\n";
      emitThermo(o, "HI", "        ");
      o << "      } else {\n";
      emitThermo(o, "LO", "        ");
      o << "      }\n";
      o << "    }\n\n";
    }

    o << "    double sdot[NALL];\n";
    o << "    std::fill(sdot, sdot + NALL, 0.0);\n";
    o << "    double qd = 0.0;   // sum q dU [W/cm^3]\n";
    o << "    if (JAC) {   // JAC is a template constant: dead branch removed\n";
    o << "      std::fill(J, J + NSTATE*NSTATE, 0.0);   // accumulates raw d(sdot)/dC, d(qd)/d(.) first\n";
    o << "    }\n\n";

    for (int r = 0; r < d_m.d_nReactions; r++) {
      emitReaction(o, r, ns);
    }

    // assembly
    o << "    double cv = 0.0;\n";
    o << "    for (int k = 0; k < NALL; k++) {\n";
    o << "      cv += Y[k]*RI[k]*(cp[k] - 1.0);\n";
    o << "    }\n";
    o << "    const double invRhoCv = 1.0/(rho*cv);\n";
    o << "    const double f0 = 1e6*qd*invRhoCv;\n";
    o << "    f[0] = f0;\n";
    o << "    const double rhoInv = 1.0/rho;\n";
    o << "    for (int k = 0; k < NALL; k++) {\n";
    o << "      f[1 + k] = 1e3*MW[k]*sdot[k]*rhoInv;\n";
    o << "    }\n";
    o << "    if (JAC) {   // JAC is a template constant: dead branch removed\n";
    o << "      double dcvdT = 0.0;\n";
    o << "      for (int k = 0; k < NALL; k++) {\n";
    o << "        dcvdT += Y[k]*RI[k]*dcp[k];\n";
    o << "      }\n";
    o << "      const double invCv = 1.0/cv;\n";
    o << "      J[0] = 1e6*J[0]*invRhoCv - f0*dcvdT*invCv;\n";
    o << "      for (int m = 0; m < NALL; m++) {\n";
    o << "        J[1 + m] = 1e3*J[1 + m]*invCv/MW[m] - f0*RI[m]*(cp[m] - 1.0)*invCv;\n";
    o << "      }\n";
    o << "      for (int k = 0; k < NALL; k++) {\n";
    o << "        double* row = J + (1 + k)*NSTATE;\n";
    o << "        row[0] *= 1e3*MW[k]*rhoInv;\n";
    o << "        for (int m = 0; m < NALL; m++) {\n";
    o << "          row[1 + m] *= MW[k]/MW[m];\n";
    o << "        }\n";
    o << "      }\n";
    o << "    }\n";
  }

  void emitReaction(std::ostream& o, int r, int ns)
  {
    typedef ReactionMech RM;
    const RM::RxnType type = d_m.d_rxnType[r];
    const bool third = (type == RM::THIRD_BODY);
    const bool fall  = (type == RM::FALLOFF_TROE || type == RM::FALLOFF_LINDEMANN);
    const bool lind  = (type == RM::FALLOFF_LINDEMANN);
    const bool rev   = d_m.d_reversible[r] != 0;
    const double Ru  = RM::Ru;

    std::map<int,int> cR, cP, net;
    for (int k : d_m.d_reactants[r]) { cR[k]++; net[k]--; }
    for (int k : d_m.d_products[r])  { cP[k]++; net[k]++; }
    std::map<int,int> gNet;   // sum_R - sum_P  ->  +1 reactant, -1 product
    for (const auto& kv : net) { gNet[kv.first] = -kv.second; }
    const int dn = static_cast<int>(d_m.d_products[r].size())
                 - static_cast<int>(d_m.d_reactants[r].size());

    // dependency set and efficiencies
    std::map<int,double> eff;
    if (third || fall) {
      for (int k = 0; k < d_m.d_nAll; k++) {
        if (d_m.d_eff[r][k] != 0.0) {
          eff[k] = d_m.d_eff[r][k];
        }
      }
    }
    std::set<int> dep;
    for (const auto& kv : cR) { dep.insert(kv.first); }
    for (const auto& kv : cP) { dep.insert(kv.first); }
    for (const auto& kv : eff) { dep.insert(kv.first); }

    const double A = d_m.d_A[r], n = d_m.d_n[r], EaR = d_m.d_Ea[r]/Ru;

    o << "    { // reaction " << (r + 1) << (fall ? (lind ? " (falloff, Lindemann)" : " (falloff)") : third ? " (third body)" : " (elementary)")
      << (rev ? "" : " (irreversible)") << "\n";

    // third-body concentration
    std::string mSum;
    for (const auto& kv : eff) {
      mSum += (mSum.empty() ? "" : " + ")
            + (kv.second == 1.0 ? "" : num(kv.second) + "*") + "C" + idx(kv.first);
    }

    if (mSum.empty()) {
      mSum = "0.0";
    }
    if (third) {
      o << "      const double M = " << mSum << ";\n";
    }

    std::string dlnkf;   // name of the d ln kf / dT expression (JAC only)
    std::string gr;      // d ln kfEff / dM (falloff)

    if (!fall) {
      o << "      const double kf = " << arrh(A, n, EaR) << ";\n";
      dlnkf = "(" + dlnArrh(n, EaR) + ")";
    } else {
      const double A0 = d_m.d_A0[r], n0 = d_m.d_n0[r], Ea0R = d_m.d_Ea0[r]/Ru;
      // Troe parameters (zeros, unused, for Lindemann)
      const double a = d_m.d_troe_a[r], T3 = d_m.d_troe_T3[r], T1 = d_m.d_troe_T1[r];
      const double T2 = d_m.d_troe_T2[r];
      const bool useT2 = d_m.d_troe_useT2[r] != 0;
      o << "      const double kinf = " << arrh(A, n, EaR) << ";\n";
      o << "      const double k0 = " << arrh(A0, n0, Ea0R) << ";\n";
      o << "      const double Mc = " << mSum << ";\n";
      o << "      const double PrRaw = k0*Mc/kinf;\n";
      o << "      const double Pr = (PrRaw < 1e-300) ? 1e-300 : PrRaw;\n";
      if (lind) {
        o << "      const double kf = kinf*Pr/(1.0 + Pr);\n";
      } else {
        o << "      const double e3 = safeExpNeg(T*" << num(1.0/T3) << ");\n";
        o << "      const double e1 = safeExpNeg(T*" << num(1.0/T1) << ");\n";
        std::string fc = num(1.0 - a) + "*e3 + " + num(a) + "*e1";
        if (useT2) {
          o << "      const double e2 = safeExpNeg(" << num(T2) << "*invT);\n";
          fc += " + e2";
        }
        o << "      const double Fc = " << fc << ";\n";
        o << "      const double Lp = std::log10(Pr);\n";
        o << "      const double Lc = std::log10(Fc);\n";
        o << "      const double xx = Lp + (-0.4 - 0.67*Lc);\n";
        o << "      const double Dn = (0.75 - 1.27*Lc) - 0.14*xx;\n";
        o << "      const double S = xx/Dn;\n";
        o << "      const double opS = 1.0 + S*S;\n";
        o << "      const double kf = kinf*Pr/(1.0 + Pr)*std::exp(LN10*(Lc/opS));\n";
      }
      o << "      double dlnkfT = 0.0, grM = 0.0;\n";
      o << "      if (JAC) {   // JAC is a template constant: dead branch removed\n";
      o << "        const double dPrOn = (PrRaw < 1e-300) ? 0.0 : 1.0;\n";
      std::string dlnPr = "0.0";
      {
        std::string e;
        if (n0 - n != 0.0) { e += num(n0 - n) + "*invT"; }
        if (Ea0R - EaR != 0.0) { e += (e.empty() ? "" : " + ") + num(Ea0R - EaR) + "*invT2"; }
        if (!e.empty()) { dlnPr = "(" + e + ")"; }
      }
      o << "        const double dlnPrT = dPrOn*" << dlnPr << ";\n";
      if (lind) {
        // kf = kinf*Pr/(1 + Pr)  =>  dln kf = dln kinf + dlnPr/(1 + Pr)
        o << "        dlnkfT = " << dlnArrh(n, EaR) << " + dlnPrT/(1.0 + Pr);\n";
        o << "        const double dlnPrM = dPrOn*(k0/kinf)/Pr;\n";
        o << "        grM = dlnPrM/(1.0 + Pr);\n";
      } else {
        std::string dfc;
        dfc = "-" + num((1.0 - a)/T3) + "*e3 - " + num(a/T1) + "*e1";
        if (useT2) {
          dfc += " + " + num(T2) + "*invT2*e2";
        }
        o << "        const double dFcT = " << dfc << ";\n";
        o << "        const double dLcT = dFcT/(Fc*LN10);\n";
        o << "        const double dxT = dlnPrT/LN10 - 0.67*dLcT;\n";
        o << "        const double dDT = -1.27*dLcT - 0.14*dxT;\n";
        o << "        const double dST = (dxT*Dn - xx*dDT)/(Dn*Dn);\n";
        o << "        const double dl10FT = dLcT/opS - Lc*2.0*S*dST/(opS*opS);\n";
        o << "        dlnkfT = " << dlnArrh(n, EaR) << " + dlnPrT/(1.0 + Pr) + LN10*dl10FT;\n";
        o << "        const double dlnPrM = dPrOn*(k0/kinf)/Pr;\n";
        o << "        const double dxM = dlnPrM/LN10;\n";
        o << "        const double dSM = dxM*(Dn + 0.14*xx)/(Dn*Dn);\n";
        o << "        grM = dlnPrM/(1.0 + Pr) + LN10*(-Lc*2.0*S*dSM/(opS*opS));\n";
      }
      o << "      }\n";
      dlnkf = "dlnkfT";
      gr = "grM";
    }

    // equilibrium constant
    std::string kcPow = "";
    if (dn > 0) {
      kcPow = "*" + std::string(dn == 1 ? "rtc" : "rtc*rtc");
      for (int i = 3; i <= dn; i++) { kcPow += "*rtc"; }
    } else if (dn < 0) {
      kcPow = "/(rtc";
      for (int i = 2; i <= -dn; i++) { kcPow += "*rtc"; }
      kcPow += ")";
    }
    if (rev) {
      o << "      const double sumG = " << netSum("g", gNet) << ";\n";
      o << "      const double Kc = std::exp(sumG)" << kcPow << ";\n";
      o << "      const double kr = kf/Kc;\n";
    }
    o << "      const double fwd = kf*" << conc(cR) << ";\n";
    if (rev) {
      o << "      const double rev = kr*" << conc(cP) << ";\n";
    }
    const std::string netQ = rev ? "(fwd - rev)" : "fwd";   // net rate without the M factor
    if (third) {
      o << "      const double q = M*" << netQ << ";\n";
    } else {
      o << "      const double q = " << (rev ? "fwd - rev" : "fwd") << ";\n";
    }
    o << "      const double dU = " << netSum("u", gNet) << ";\n";

    // species / heat accumulation (rates)
    for (const auto& kv : net) {
      if (kv.second == 0) { continue; }
      o << "      sdot" << idx(kv.first) << (kv.second > 0 ? " += " : " -= ")
        << (std::abs(kv.second) == 1 ? "" : num(std::abs(kv.second)) + "*") << "q;\n";
    }
    o << "      qd += q*dU;\n";

    // derivatives
    o << "      if (JAC) {   // JAC is a template constant: dead branch removed\n";
    if (rev) {
      o << "        const double dlnKc = " << netSum("dg", gNet)
        << (dn != 0 ? " - " + num(dn) + "*invT" : std::string()) << ";\n";
    }
    o << "        const double dUdT = " << netSum("dudT", gNet) << ";\n";
    if (rev) {
      o << "        const double dqdT = " << (third ? "M*" : "")
        << "((fwd - rev)*" << dlnkf << " + rev*dlnKc);\n";
    } else {
      o << "        const double dqdT = " << (third ? "M*" : "")
        << "(fwd*" << dlnkf << ");\n";
    }
    if (third) {
      o << "        const double dqM = " << (rev ? "fwd - rev" : "fwd") << ";\n";
    } else if (fall) {
      o << "        const double dqM = " << netQ << "*" << gr << ";\n";
    }
    std::vector<int> active;   // species with a nonzero d q / d C (all of dep if reversible)
    for (int m : dep) {
      std::string e;
      auto itE = eff.find(m);
      if (itE != eff.end()) {
        e = (itE->second == 1.0 ? "" : num(itE->second) + "*") + "dqM";
      }
      std::string kin;
      if (cR.count(m)) {
        std::string d = conc(cR, m);
        kin += "kf" + (d == "1.0" ? std::string() : "*" + d);
      }
      if (rev && cP.count(m)) {
        std::string d = conc(cP, m);
        kin += std::string(kin.empty() ? "-" : " - ") + "kr" + (d == "1.0" ? std::string() : "*" + d);
      }
      if (!kin.empty()) {
        if (third) {
          kin = "M*(" + kin + ")";
        } else if (kin.find(' ') != std::string::npos) {
          kin = "(" + kin + ")";
        }
        e += (e.empty() ? "" : " + ") + kin;
      }
      if (e.empty()) {
        continue;   // irreversible: a product-only species does not drive the rate
      }
      active.push_back(m);
      o << "        const double dq" << m << " = " << e << ";\n";
    }
    for (const auto& kv : net) {
      if (kv.second == 0) { continue; }
      const int k = kv.first;
      const std::string nu = (std::abs(kv.second) == 1 ? "" : num(std::abs(kv.second)) + "*");
      const char* op = (kv.second > 0) ? " += " : " -= ";
      o << "        J[" << (1 + k)*ns << "]" << op << nu << "dqdT;\n";
      for (int m : active) {
        o << "        J[" << (1 + k)*ns + 1 + m << "]" << op << nu << "dq" << m << ";\n";
      }
    }
    o << "        J[0] += dqdT*dU + q*dUdT;\n";
    for (int m : active) {
      o << "        J[" << (1 + m) << "] += dU*dq" << m << ";\n";
    }
    o << "      }\n";
    o << "    }\n";
  }
};

} // namespace Uintah

//______________________________________________________________________
//  driver
//______________________________________________________________________
namespace {

std::string sanitize(const std::string& base)
{
  std::string s;
  for (char c : base) {
    s += (std::isalnum(static_cast<unsigned char>(c)) || c == '_') ? c : '_';
  }
  if (s.empty() || std::isdigit(static_cast<unsigned char>(s[0]))) {
    s = "m_" + s;
  }
  return s;
}

std::string baseName(const std::string& path)
{
  std::string::size_type slash = path.find_last_of('/');
  std::string b = (slash == std::string::npos) ? path : path.substr(slash + 1);
  std::string::size_type dot = b.rfind(".xml");
  if (dot != std::string::npos && dot + 4 == b.size()) {
    b = b.substr(0, dot);
  }
  return b;
}

bool readFile(const std::string& path, std::string& out)
{
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in) {
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return true;
}

// Write only if the content changed; write to a temp file then rename
void writeIfChanged(const std::string& path, const std::string& content)
{
  std::string old;
  if (readFile(path, old) && old == content) {
    return;
  }
  const std::string tmp = path + ".tmp." + std::to_string(getpid());
  {
    std::ofstream out(tmp, std::ios::out | std::ios::binary | std::ios::trunc);
    out << content;
    out.close();
    if (!out) {
      throw std::runtime_error("mechGen: cannot write " + tmp);
    }
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    throw std::runtime_error("mechGen: cannot rename " + tmp + " -> " + path);
  }
}

std::string registerText(const std::string& base, const std::string& ident)
{
  std::ostringstream o;
  o << "// Generated by mechGen from xml/" << base << ".xml -- DO NOT EDIT.  "
       "Regenerate with Mechanisms/generateMechanisms.sh\n";
  o << "#include <CCA/Components/Models/FluidsBased/MechanismFactory.h>\n";
  o << "#include <CCA/Components/Models/FluidsBased/gasCombustionExpRB32.h>\n";
  o << "#include <CCA/Components/Models/FluidsBased/Mechanisms/" << ident << ".h>\n";
  o << "namespace Uintah {\n";
  o << "const MechanismEntry& mechanismEntry_" << ident << "()\n{\n";
  o << "  static const MechanismEntry entry{ Mechanisms::" << ident << "::name(),\n";
  o << "                                     Mechanisms::" << ident << "::xml(),\n";
  o << "                                     Mechanisms::" << ident << "::NALL,\n";
  o << "                                     &gasCombustion::makeExpRB32<Mechanisms::" << ident << ">};\n";
  o << "  return entry;\n}\n}\n";
  return o.str();
}

std::string registryText(const std::vector<std::string>& names)
{
  std::ostringstream o;
  o << "// Generated by mechGen from xml/*.xml -- DO NOT EDIT.  "
       "Regenerate with Mechanisms/generateMechanisms.sh\n";
  o << "#include <CCA/Components/Models/FluidsBased/MechanismFactory.h>\n";
  o << "namespace Uintah {\n";
  for (const auto& n : names) {
    o << "const MechanismEntry& mechanismEntry_" << sanitize(n) << "();\n";
  }
  o << "const std::vector<const MechanismEntry*>& MechanismFactory::table()\n{\n";
  o << "  static const std::vector<const MechanismEntry*> t{";
  for (size_t i = 0; i < names.size(); i++) {
    o << (i ? ", " : " ") << "&mechanismEntry_" << sanitize(names[i]) << "()";
  }
  o << (names.empty() ? "" : " ") << "};\n  return t;\n}\n}\n";
  return o.str();
}

} // unnamed namespace

int main(int argc, char** argv)
{
  try {
    if (argc >= 3 && std::string(argv[1]) == "--registry") {
      std::vector<std::string> names;
      for (int i = 3; i < argc; i++) {
        names.push_back(argv[i]);
      }
      writeIfChanged(argv[2], registryText(names));
      return 0;
    }

    if (argc != 3) {
      std::cerr << "usage: mechGen <mech.xml> <outDir>\n"
                << "       mechGen --registry <out.cc> name1 name2 ...\n";
      return 2;
    }

    const std::string xmlPath = argv[1];
    const std::string outDir  = argv[2];
    const std::string base    = baseName(xmlPath);
    const std::string ident   = sanitize(base);

    std::string xmlText;
    if (!readFile(xmlPath, xmlText)) {
      throw std::runtime_error("mechGen: cannot read " + xmlPath);
    }

    // The generated code does not depend on the closure species
    Uintah::ReactionMech mech;
    {
      // find the last species name by a first parse attempt is not needed:
      // ReactionMech wants a valid closure, so scan <speciesArray>
      std::string::size_type a = xmlText.find("<speciesArray>");
      std::string::size_type b = xmlText.find("</speciesArray>");
      if (a == std::string::npos || b == std::string::npos) {
        throw std::runtime_error("mechGen: no <speciesArray> in " + xmlPath);
      }
      std::istringstream in(xmlText.substr(a + 14, b - a - 14));
      std::string tok, last;
      while (in >> tok) {
        last = tok;
      }
      mech.parse(xmlPath, last);
    }

    Uintah::MechanismCodeGen gen(mech, base, ident, xmlText);
    writeIfChanged(outDir + "/" + ident + ".h", gen.header());
    writeIfChanged(outDir + "/" + ident + "_register.cc", registerText(base, ident));
    return 0;
  }
  catch (const std::exception& e) {
    std::cerr << "mechGen: " << e.what() << std::endl;
    return 1;
  }
}
