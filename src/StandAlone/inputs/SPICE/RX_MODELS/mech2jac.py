#!/usr/bin/env python3
"""Generate and compile an analytical constant-volume chemistry Jacobian for
the gasCombustion model's exprb32 integrator.

Usage:
    python mech2jac.py mech.xml  [--closure N2] [-o OUTPUT_DIR] [--no-compile] [--no-check]
    python mech2jac.py mech.yaml [...]     (converted in memory with yaml2xml.py)

Writes <mech>_<closure>_jac.cc and compiles it to <mech>_<closure>_jac.so,
which gasCombustion loads at runtime with dlopen. No Uintah recompile is needed
to switch mechanisms, and Uintah gains no new library dependency.

The Jacobian is the exact derivative of the RHS that gasCombustion::chemStep
evaluates (this script mirrors gasCombustionMechanism.cc term for term):
    state  u = [T, Y_tracked]   (tracked = every species except the closure,
                                 in mechanism order; Y_closure = 1 - sum)
    rho fixed (constant volume),  C_k = 1e-3 rho Y_k / Mw_k  [mol/cm^3]
    dT/dt  = qdot / (rho cv),     qdot = 1e6 sum_r q_r (sum_R u_k - sum_P u_k)
    dY_j/dt = 1e3 Mw_j sdot_j / rho
sympy differentiates each reaction's rate of progress q_r(T, C, M, G) exactly;
the generated code assembles the full Jacobian with the chain rule, including
dY_closure/dY_j = -1 and the T and Y dependence of cv.

Exported C symbols (all extern "C"):
    int         uintahJac_nAll()          number of species
    int         uintahJac_closure()       all-species index of closure species
    const char* uintahJac_speciesName(k)  mechanism-order species name
    const char* uintahJac_mechanism()     mechanism name
    void        uintahJac_eval(double T, const double* Y, double rho,
                               double* f, double* J)
        Y : all-species mass fractions (length nAll, closure included)
        f : RHS [dT/dt, dY_tracked/dt]                (length N = nAll)
        J : df/du, row-major N x N, row/col 0 = T     (length N*N)

Written by James Karr November 2026
"""

import argparse
import ctypes
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import sympy as sp

# Constants and tables copied from gasCombustionMechanism.{h,cc}; they must
# match exactly so that J is the derivative of what chemStep computes
RU   = 8.314462618    # J/mol-K
PATM = 101325.0       # Pa
ATOMIC_WEIGHTS = {
    "H": 1.008, "C": 12.011, "O": 15.999, "N": 14.007, "Ar": 39.948,
    "He": 4.0026, "S": 32.06, "Cl": 35.45, "Br": 79.904, "F": 18.998,
}
EA_TO_J_PER_MOL = {
    "cal/mol": 4.184, "kcal/mol": 4184.0, "J/mol": 1.0, "kJ/mol": 1.0e3, "K": RU,
}


def lit(x):
    """Round-trip exact C literal for a Python float."""
    return repr(float(x))


def split_token(tok):
    """'H2:2.5' -> ('H2', 2.5), splitting on the LAST colon like splitColonToken."""
    pos = tok.rfind(":")
    if pos <= 0 or pos == len(tok) - 1:
        raise ValueError("cannot parse 'name:value' token {!r}".format(tok))
    return tok[:pos], float(tok[pos + 1:])


def numbers(text):
    return [float(v) for v in text.replace(",", " ").replace("[", " ").replace("]", " ").split()]


# ----------------------------------------------------------------------------
# Mechanism parsing (mirrors the ReactionMech parser stages)
# ----------------------------------------------------------------------------
def load_mechanism(path, closure):
    path = Path(path)
    if path.suffix in (".yaml", ".yml"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import yaml2xml
        root = yaml2xml.convert(path, path.stem)
    else:
        root = ET.parse(path).getroot()
    mech = root if root.tag == "mechanism" else root.find("mechanism")
    if mech is None:
        raise ValueError("no <mechanism> block in " + str(path))

    units = mech.find("units")
    defaultEaUnits = ""
    if units is not None:
        if units.get("length", "cm") != "cm" or units.get("quantity", "mol") != "mol":
            raise ValueError("unsupported unit system; expected cm / mol")
        defaultEaUnits = units.get("activation-energy", "")

    phase = mech.find("phase")   # first phase, as ReactionMech uses
    names = phase.findtext("speciesArray").split()
    if closure not in names:
        raise ValueError("closure species {!r} not in mechanism".format(closure))

    spBlocks = {s.get("name"): s for s in mech.find("speciesData").findall("species")}

    species = []
    Tmid = None
    for name in names:
        s = spBlocks[name]
        Mw = 0.0
        for tok in s.findtext("atomArray").split():
            el, n = split_token(tok)
            if el not in ATOMIC_WEIGHTS:
                raise ValueError("species {}: unknown element {}".format(name, el))
            Mw += n * ATOMIC_WEIGHTS[el]

        ranges = []
        for nasa in s.find("thermo").findall("NASA7"):
            a = numbers(nasa.findtext("floatArray"))
            if len(a) != 7:
                raise ValueError("species {}: NASA7 needs 7 coefficients".format(name))
            ranges.append((float(nasa.get("Tmin")), float(nasa.get("Tmax")), a))
        ranges.sort(key=lambda r: r[0])
        aLow  = ranges[0][2]
        aHigh = ranges[1][2] if len(ranges) > 1 else aLow
        TmaxLow = ranges[0][1]
        if Tmid is None:
            Tmid = TmaxLow
        elif abs(Tmid - TmaxLow) > 1e-6:
            raise ValueError("species {}: NASA7 switch temperature differs".format(name))
        species.append({"name": name, "Mw": Mw, "low": aLow, "high": aHigh})

    reactions = []
    rdata = mech.find("reactionData")
    for rx in (rdata.findall("reaction") if rdata is not None else []):
        rid = rx.get("id", "?")
        if rx.get("reversible", "yes") != "yes":
            raise ValueError("reaction {}: irreversible reactions unsupported".format(rid))
        rtype = rx.get("type")
        rate = rx.find("rateCoeff")
        if rtype == "falloff":
            ftype = rate.find("falloff").get("type") if rate.find("falloff") is not None else ""
            if ftype != "Troe":
                raise ValueError("reaction {}: only Troe falloff supported (found {!r})"
                                 .format(rid, ftype))
        elif rtype not in ("elementary", "three-body"):
            raise ValueError("reaction {}: unsupported type {!r}".format(rid, rtype))

        def side(tag):
            out = []
            for tok in rx.findtext(tag).split():
                nm, n = split_token(tok)
                if abs(n - round(n)) > 1e-9 or round(n) < 1:
                    raise ValueError("reaction {}: non-integer stoichiometry".format(rid))
                out += [names.index(nm)] * int(round(n))
            return out

        def arrhenius(which):
            for arr in rate.findall("Arrhenius"):
                if arr.get("name", "") == which:
                    e = arr.find("E")
                    eu = e.get("units", defaultEaUnits)
                    return (float(arr.findtext("A")), float(arr.findtext("b")),
                            float(e.text) * EA_TO_J_PER_MOL[eu])
            raise ValueError("reaction {}: missing Arrhenius {!r}".format(rid, which))

        r = {"id": rid, "type": rtype, "R": side("reactants"), "P": side("products")}
        if rtype == "falloff":
            r["kinf"] = arrhenius("kInf")
            r["k0"]   = arrhenius("k0")
            r["troe"] = numbers(rate.findtext("falloff"))   # a T3 T1 [T2]
        else:
            r["kf"] = arrhenius("")
        if rtype != "elementary":
            effNode = rx.find("efficiencies")
            eff = [1.0] * len(names)
            if effNode is not None:
                eff = [float(effNode.get("default", 1.0))] * len(names)
                for tok in (effNode.text or "").split():
                    nm, v = split_token(tok)
                    eff[names.index(nm)] = v
            r["eff"] = eff
        reactions.append(r)

    return {"name": mech.get("name", path.stem), "species": species,
            "reactions": reactions, "closure": names.index(closure), "Tmid": Tmid}


# ----------------------------------------------------------------------------
# Per-reaction rate of progress and its exact partial derivatives (sympy)
# ----------------------------------------------------------------------------
T, M, G = sp.symbols("T M G", positive=True)


def reaction_code(r, nAll):
    """C++ block for one reaction: q_r, its derivatives, and accumulation."""
    uniq = sorted(set(r["R"]) | set(r["P"]))
    C = {k: sp.Symbol("C[{}]".format(k), positive=True) for k in uniq}

    def arr(A, b, Ea):
        return sp.Float(A, 17) * sp.exp(sp.Float(b, 17) * sp.log(T) - sp.Float(Ea, 17) / (RU * T))

    hasM = r["type"] != "elementary"
    if r["type"] == "falloff":
        kinf = arr(*r["kinf"])
        k0   = arr(*r["k0"])
        Pr   = k0 * M / kinf
        a, T3, T1 = r["troe"][0], r["troe"][1], r["troe"][2]
        Fc = (1 - a) * sp.exp(-T / sp.Float(T3, 17)) + a * sp.exp(-T / sp.Float(T1, 17))
        if len(r["troe"]) > 3:
            Fc += sp.exp(-sp.Float(r["troe"][3], 17) / T)
        log10Fc = sp.log(Fc, 10)
        log10Pr = sp.log(Pr, 10)
        cT = -0.4 - 0.67 * log10Fc
        nT = 0.75 - 1.27 * log10Fc
        sq = (log10Pr + cT) / (nT - 0.14 * (log10Pr + cT))
        F  = 10 ** (log10Fc / (1 + sq * sq))
        kf = kinf * Pr * F / (1 + Pr)
        Mfac = 1
    else:
        kf = arr(*r["kf"])
        Mfac = M if hasM else 1

    dn = len(r["P"]) - len(r["R"])
    Kc = sp.exp(G) * (sp.Float(1e-6 * PATM, 17) / (RU * T)) ** dn
    fwd = kf
    for k in r["R"]:
        fwd *= C[k]
    rev = kf / Kc
    for k in r["P"]:
        rev *= C[k]
    q = Mfac * (fwd - rev)

    exprs = [q, sp.diff(q, T), sp.diff(q, G)]
    if hasM:
        exprs.append(sp.diff(q, M))
    exprs += [sp.diff(q, C[k]) for k in uniq]
    temps, red = sp.cse(exprs, symbols=sp.numbered_symbols("x"))

    def cc(e):
        return sp.ccode(e, standard="c99")

    def sumExpr(arrName):
        terms = ["+ {}[{}]".format(arrName, k) for k in r["R"]] + \
                ["- {}[{}]".format(arrName, k) for k in r["P"]]
        return " ".join(terms) if terms else "0.0"

    net = {}
    for k in r["R"]:
        net[k] = net.get(k, 0) - 1
    for k in r["P"]:
        net[k] = net.get(k, 0) + 1

    L = []
    L.append("  {{ // reaction {} ({})".format(r["id"], r["type"]))
    L.append("    const double G    = {};".format(sumExpr("g")))
    L.append("    const double dGdT = {};".format(sumExpr("dgdT")))
    L.append("    const double dU   = {};".format(sumExpr("u")))
    L.append("    const double dUdT = {};".format(sumExpr("dudT")))
    if hasM:
        L.append("    static const double eff[{}] = {{{}}};".format(
            nAll, ", ".join(lit(e) for e in r["eff"])))
        L.append("    double M = 0.0;")
        L.append("    for (int m = 0; m < {}; m++) {{ M += eff[m] * C[m]; }}".format(nAll))
    for sym, e in temps:
        L.append("    const double {} = {};".format(sym, cc(e)))
    L.append("    const double q    = {};".format(cc(red[0])))
    L.append("    const double dqdT = {} + ({}) * dGdT;".format(cc(red[1]), cc(red[2])))
    L.append("    double dqdC[{}] = {{0.0}};".format(nAll))
    off = 3
    if hasM:
        L.append("    const double dqdM = {};".format(cc(red[3])))
        L.append("    for (int m = 0; m < {}; m++) {{ dqdC[m] = eff[m] * dqdM; }}".format(nAll))
        off = 4
    for i, k in enumerate(uniq):
        L.append("    dqdC[{}] += {};".format(k, cc(red[off + i])))
    L.append("    qdot    += q * dU;")
    L.append("    dqdotdT += dqdT * dU + q * dUdT;")
    L.append("    for (int m = 0; m < {}; m++) {{ dqdotdC[m] += dU * dqdC[m]; }}".format(nAll))
    for k, nu in sorted(net.items()):
        if nu == 0:
            continue
        L.append("    sdot[{0}] += {1} * q;  dsdotdT[{0}] += {1} * dqdT;".format(k, lit(nu)))
        L.append("    for (int m = 0; m < {0}; m++) {{ dsdotdC[{1} * {0} + m] += {2} * dqdC[m]; }}"
                 .format(nAll, k, lit(nu)))
    L.append("  }")
    return "\n".join(L)


# ----------------------------------------------------------------------------
# Whole-file code generation
# ----------------------------------------------------------------------------
def c_array(name, values):
    return "static const double {}[NALL] = {{{}}};".format(name, ", ".join(lit(v) for v in values))


def generate(mech):
    sps = mech["species"]
    nAll = len(sps)
    closure = mech["closure"]

    def coeffs(rng, f):
        return [f(s[rng]) for s in sps]

    # Pre-divided NASA7 conventions exactly as createNasaPolynomials
    tables = []
    for rng, tag in (("low", "Low"), ("high", "High")):
        for i in range(5):
            tables.append(c_array("cp{}{}".format(i, tag), coeffs(rng, lambda a, i=i: a[i])))
        hdiv = [1.0, 2.0, 3.0, 4.0, 5.0]
        for i in range(5):
            tables.append(c_array("h{}{}".format(i, tag), coeffs(rng, lambda a, i=i: a[i] / hdiv[i])))
        tables.append(c_array("h5{}".format(tag), coeffs(rng, lambda a: a[5])))
        gdiv = [1.0, 2.0, 6.0, 12.0, 20.0]
        for i in range(5):
            tables.append(c_array("g{}{}".format(i, tag), coeffs(rng, lambda a, i=i: a[i] / gdiv[i])))
        tables.append(c_array("g5{}".format(tag), coeffs(rng, lambda a: a[5])))
        tables.append(c_array("g6{}".format(tag), coeffs(rng, lambda a: a[6])))

    Mw = [s["Mw"] for s in sps]
    Ri = [1.0e3 * RU / m for m in Mw]

    blocks = [reaction_code(r, nAll) for r in mech["reactions"]]

    names = ", ".join('"{}"'.format(s["name"]) for s in sps)
    out = HEADER.format(mech=mech["name"], closureName=sps[closure]["name"])
    out += "namespace {\n\n"
    out += "constexpr int NALL    = {};\n".format(nAll)
    out += "constexpr int CLOSURE = {};\n".format(closure)
    out += "constexpr double RU   = {};\n".format(lit(RU))
    out += "constexpr double TMID = {};\n\n".format(lit(mech["Tmid"]))
    out += 'static const char* NAMES[NALL] = {{{}}};\n'.format(names)
    out += c_array("MW", Mw) + "\n" + c_array("RI", Ri) + "\n"
    out += "\n".join(tables) + "\n\n} // namespace\n\n"
    out += BODY_TOP.format(mech=mech["name"])
    out += "\n".join(blocks) + "\n"
    out += BODY_BOTTOM
    return out


HEADER = """// Generated by mech2jac.py -- DO NOT EDIT.
// Mechanism: {mech}   closure species: {closureName}
// Analytical constant-volume Jacobian of gasCombustion::chemStep's RHS,
// state u = [T, Y_tracked], rho fixed.  See mech2jac.py for the interface.

#include <cmath>

"""

BODY_TOP = """extern "C" {{

int uintahJac_nAll()    {{ return NALL; }}
int uintahJac_closure() {{ return CLOSURE; }}
const char* uintahJac_speciesName(int k) {{ return (k >= 0 && k < NALL) ? NAMES[k] : ""; }}
const char* uintahJac_mechanism() {{ return "{mech}"; }}

void uintahJac_eval(double T, const double* Y, double rho, double* f, double* J)
{{
  const bool hi = (T > TMID);   // same NASA7 branch rule as ReactionMech
  const double logT = std::log(T);
  const double T2 = T * T, T3 = T2 * T, T4 = T3 * T, T5 = T4 * T;

  double C[NALL], g[NALL], dgdT[NALL], u[NALL], dudT[NALL], cp[NALL], dcpdT[NALL];
  for (int k = 0; k < NALL; k++) {{
    C[k] = 1e-3 * rho * Y[k] / MW[k];   // mol/cm^3
    if (hi) {{
      g[k]     = g0High[k] * (1.0 - logT) - g1High[k] * T - g2High[k] * T2 - g3High[k] * T3
               - g4High[k] * T4 + g5High[k] / T - g6High[k];
      dgdT[k]  = -g0High[k] / T - g1High[k] - 2.0 * g2High[k] * T - 3.0 * g3High[k] * T2
               - 4.0 * g4High[k] * T3 - g5High[k] / T2;
      u[k]     = RU * (h0High[k] * T + h1High[k] * T2 + h2High[k] * T3 + h3High[k] * T4
               + h4High[k] * T5 + h5High[k] - T);
      cp[k]    = cp0High[k] + cp1High[k] * T + cp2High[k] * T2 + cp3High[k] * T3 + cp4High[k] * T4;
      dcpdT[k] = cp1High[k] + 2.0 * cp2High[k] * T + 3.0 * cp3High[k] * T2 + 4.0 * cp4High[k] * T3;
    }} else {{
      g[k]     = g0Low[k] * (1.0 - logT) - g1Low[k] * T - g2Low[k] * T2 - g3Low[k] * T3
               - g4Low[k] * T4 + g5Low[k] / T - g6Low[k];
      dgdT[k]  = -g0Low[k] / T - g1Low[k] - 2.0 * g2Low[k] * T - 3.0 * g3Low[k] * T2
               - 4.0 * g4Low[k] * T3 - g5Low[k] / T2;
      u[k]     = RU * (h0Low[k] * T + h1Low[k] * T2 + h2Low[k] * T3 + h3Low[k] * T4
               + h4Low[k] * T5 + h5Low[k] - T);
      cp[k]    = cp0Low[k] + cp1Low[k] * T + cp2Low[k] * T2 + cp3Low[k] * T3 + cp4Low[k] * T4;
      dcpdT[k] = cp1Low[k] + 2.0 * cp2Low[k] * T + 3.0 * cp3Low[k] * T2 + 4.0 * cp4Low[k] * T3;
    }}
    dudT[k] = RU * (cp[k] - 1.0);       // d/dT of the NASA7 u polynomial
  }}

  double sdot[NALL] = {{0.0}}, dsdotdT[NALL] = {{0.0}}, dsdotdC[NALL * NALL] = {{0.0}};
  double qdot = 0.0, dqdotdT = 0.0, dqdotdC[NALL] = {{0.0}};

"""

BODY_BOTTOM = """
  // Mixture cv [J/kg-K] = sum_k Y_k R_k (cp_k/R - 1), as chemStep
  double cv = 0.0, dcvdT = 0.0;
  for (int k = 0; k < NALL; k++) {
    cv    += Y[k] * RI[k] * (cp[k] - 1.0);
    dcvdT += Y[k] * RI[k] * dcpdT[k];
  }

  const double qdotSI = 1e6 * qdot;               // W/m^3
  const double fT     = qdotSI / (rho * cv);
  const int    N      = NALL;                     // 1 (T) + NALL-1 tracked

  // Row 0: temperature
  f[0]    = fT;
  J[0]    = 1e6 * dqdotdT / (rho * cv) - fT * dcvdT / cv;
  // dC_m/dY_j = 1e-3 rho (delta_ma / Mw_a - delta_mc / Mw_c)  (closure by difference)
  int col = 1;
  for (int a = 0; a < NALL; a++) {
    if (a == CLOSURE) {
      continue;
    }
    const double dqdotdY = 1e-3 * rho * (dqdotdC[a] / MW[a] - dqdotdC[CLOSURE] / MW[CLOSURE]);
    const double dcvdY   = RI[a] * (cp[a] - 1.0) - RI[CLOSURE] * (cp[CLOSURE] - 1.0);
    J[col] = 1e6 * dqdotdY / (rho * cv) - fT * dcvdY / cv;
    col++;
  }

  // Rows 1..N-1: tracked species, dY_b/dt = 1e3 Mw_b sdot_b / rho
  int row = 1;
  for (int b = 0; b < NALL; b++) {
    if (b == CLOSURE) {
      continue;
    }
    f[row]         = 1e3 * MW[b] * sdot[b] / rho;
    J[row * N + 0] = 1e3 * MW[b] * dsdotdT[b] / rho;
    col = 1;
    for (int a = 0; a < NALL; a++) {
      if (a == CLOSURE) {
        continue;
      }
      J[row * N + col] = MW[b] * (dsdotdC[b * NALL + a] / MW[a]
                                - dsdotdC[b * NALL + CLOSURE] / MW[CLOSURE]);
      col++;
    }
    row++;
  }
}

} // extern "C"
"""


# ----------------------------------------------------------------------------
# Compile and self-check
# ----------------------------------------------------------------------------
def compile_so(cc_path, so_path, cxx, opt):
    cmd = [cxx, opt, "-fPIC", "-shared", "-o", str(so_path), str(cc_path)]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def self_check(so_path, mech):
    """Central finite differences of the generated f against the generated J.

    Validates the chain-rule assembly and sympy derivatives; comparing f
    against Uintah's chemStep is a separate check done inside Uintah."""
    lib = ctypes.CDLL(str(Path(so_path).resolve()))
    n = lib.uintahJac_nAll()
    c = lib.uintahJac_closure()
    dp = ctypes.POINTER(ctypes.c_double)
    lib.uintahJac_eval.argtypes = [ctypes.c_double, dp, ctypes.c_double, dp, dp]

    def evaluate(T, Y, rho):
        Ya = (ctypes.c_double * n)(*Y)
        f = (ctypes.c_double * n)()
        J = (ctypes.c_double * (n * n))()
        lib.uintahJac_eval(T, Ya, rho, f, J)
        return list(f), list(J)

    tracked = [k for k in range(n) if k != c]
    worst = 0.0
    Tmid = mech["Tmid"]
    for T0 in (0.8 * Tmid, 1.8 * Tmid):        # one state per NASA7 branch
        Y0 = [1.0 / n] * n
        rho = 0.5
        f0, J0 = evaluate(T0, Y0, rho)
        for col in range(n):
            if col == 0:
                h = 1e-6 * T0
                fp, _ = evaluate(T0 + h, Y0, rho)
                fm, _ = evaluate(T0 - h, Y0, rho)
            else:
                a = tracked[col - 1]
                h = 1e-7
                Yp = list(Y0); Yp[a] += h; Yp[c] -= h
                Ym = list(Y0); Ym[a] -= h; Ym[c] += h
                fp, _ = evaluate(T0, Yp, rho)
                fm, _ = evaluate(T0, Ym, rho)
            for row in range(n):
                fd = (fp[row] - fm[row]) / (2.0 * h)
                an = J0[row * n + col]
                rowScale = max(abs(J0[row * n + k]) for k in range(n)) + 1e-300
                worst = max(worst, abs(fd - an) / rowScale)
    print("self-check: max |J_fd - J| / max|row| = {:.2e}  ({})".format(
        worst, "OK" if worst < 1e-5 else "MISMATCH"))
    return worst < 1e-5


def main():
    parser = argparse.ArgumentParser(
        description="Generate a compiled constant-volume chemistry Jacobian for gasCombustion.")
    parser.add_argument("mechanism", help="mechanism .xml (as read by Uintah) or Cantera .yaml")
    parser.add_argument("--closure", default="N2",
                        help="closure species, must match the ups closure species (default N2)")
    parser.add_argument("-o", "--output-dir", help="output directory (default: next to input)")
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"), help="C++ compiler")
    parser.add_argument("--opt", default="-O2", help="optimization flag (default -O2)")
    parser.add_argument("--no-compile", action="store_true", help="write the .cc only")
    parser.add_argument("--no-check", action="store_true", help="skip the finite-difference check")
    args = parser.parse_args()

    in_path = Path(args.mechanism)
    mech = load_mechanism(in_path, args.closure)
    out_dir = Path(args.output_dir) if args.output_dir else in_path.parent
    stem = "{}_{}_jac".format(in_path.stem, args.closure)
    cc_path = out_dir / (stem + ".cc")
    so_path = out_dir / (stem + ".so")

    print("{}: {} species, {} reactions, closure {}".format(
        mech["name"], len(mech["species"]), len(mech["reactions"]), args.closure))
    cc_path.write_text(generate(mech))
    print("wrote {}".format(cc_path))

    if args.no_compile:
        return
    compile_so(cc_path, so_path, args.cxx, args.opt)
    print("wrote {}".format(so_path))
    if not args.no_check and not self_check(so_path, mech):
        sys.exit(1)


if __name__ == "__main__":
    main()
