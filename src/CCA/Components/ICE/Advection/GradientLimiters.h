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

#ifndef UINTAH_GRADIENT_LIMITERS_H
#define UINTAH_GRADIENT_LIMITERS_H

#include <CCA/Components/ICE/Advection/Advector.h>
#include <Core/Geometry/Vector.h>

#include <algorithm>
#include <cmath>
#include <string>

/*______________________________________________________________________
  Gradient limiters for SecondOrderAdvector, selected with
  <advection type="SecondOrder" limiter="..."/>

  References (equation numbers below refer to these)
    [VK]    W. B. VanderHeyden and B. A. Kashiwa, "Compatible Fluxes for
            van Leer Advection", J. Comp. Phys. 146, 1-28 (1998)

    [Toro]  E. F. Toro, "Riemann Solvers and Numerical Methods for Fluid
            Dynamics", 3rd edition, Springer

  DukowiczKodis (default) limits the whole gradient with the 8 cell
  vertices, [VK] Eqs. 3.2.10 and 3.3.5, see SecondOrderBase::limitedGradient.

  The others work one direction at a time.  A "slope" is the change of q
  across one cell.  With a and b the differences to the low and high
  neighbor (same sign, otherwise the slope is zero):

     name        slope                          equation
     MC          min(2a, (a+b)/2, 2b)           [VK]   2.1.6
     MINBEE      min(a, b)                      [Toro] 13.165, 13.229 (beta=1)
     SUPERBEE    max( min(2a, b), min(a, 2b) )  [Toro] 13.162, 13.229 (beta=2)
     VANLEER     2ab / (a+b)                    [Toro] 13.163, 13.227
     VANALBADA   ab(a+b) / (a*a + b*b)          [Toro] 13.164, 13.227

  The Toro names are those of the flux limiters of Sect. 13.7, used here as
  slopes.  They are NOT the slope limiters of Sect. 13.8.3 (Eqs. 13.218-
  13.221), which share the names.

  Every slope is then capped so that the face values are compatible:
  |slope| <= 2a*wLow and 2b*wHigh, where w is the mass at the face over the
  mass at the cell center.  This is [VK] Eq. 2.3.4 for MC; for the others it
  is an extension that is in neither reference.  The cap bounds the face
  values, not the cell corners, so in 2D/3D corner values may overshoot.
______________________________________________________________________*/
namespace Uintah {

  enum class GradientLimiter { DukowiczKodis, MC, MINBEE, VANLEER, VANALBADA, SUPERBEE };

  // false if the name is unknown
  inline bool gradientLimiterFromString( const std::string& name,
                                      GradientLimiter& limiter )
  {
    const std::string names[] = { "DukowiczKodis", "MC", "MINBEE", "VANLEER", "VANALBADA", "SUPERBEE" };

    bool found = false;
    for (int i = 0; i < 6; i++) {
      if (name == names[i]) {
        limiter = static_cast<GradientLimiter>(i);
        found   = true;
      }
    }
    return found;
  }

namespace limiter {

  // mass at a face / mass at the cell center, for the low and high face of
  // each direction, the (rho -+ slope/2)/rho of [VK] Eq. 2.3.4a.  All 1 when
  // the fluxes are not compatible.
  struct FaceWeights {
    double low[3]  = { 1.0, 1.0, 1.0 };
    double high[3] = { 1.0, 1.0, 1.0 };
  };

//______________________________________________________________________
//  The face weights follow from the mass/mass_vertex ratios that
//  mass_massVertex_ratio() computes.  Vertex 0 is (-,-,-); vertices
//  4, 2 and 1 differ from it in x, y and z only.
//
//  Cell vertices, the index into vertex<T>::d_vrtx.  (-,-,-) is the low
//  side of the cell in x, y and z.
//
//         2 +----------------+ 6             y
//          /|               /|               |
//         / |              / |               |
//      3 +----------------+ 7|               +---- x
//        |  |             |  |              /
//        |0 +-------------|--+ 4           z
//        | /              | /
//        |/               |/
//      1 +----------------+ 5
//
//      index = 4*(x is +) + 2*(y is +) + 1*(z is +)
//
//      0 (-,-,-)   1 (-,-,+)   2 (-,+,-)   3 (-,+,+)
//      4 (+,-,-)   5 (+,-,+)   6 (+,+,-)   7 (+,+,+)
inline FaceWeights faceWeights( const vertex<double>& massRatio )
{
  const int neighborVertex[3] = { 4, 2, 1 };

  FaceWeights w;
  for (int dir = 0; dir < 3; dir++) {
    double massSlope = 0.5 * ( 1.0/massRatio.d_vrtx[neighborVertex[dir]]
                             - 1.0/massRatio.d_vrtx[0] );
    w.low[dir]  = 1.0 - massSlope;
    w.high[dir] = 1.0 + massSlope;
  }
  return w;
}

//______________________________________________________________________
//  Limiter function psi(r) for 0 < r <= 1, written as in [Toro] p. 473.
//  psi(r) = 0 for r <= 0 is handled in limitedSlope().
//
//  The slope is psi(r) * hi, where lo and hi are the smaller and larger of
//  a and b and r = lo/hi.  All of these psi satisfy psi(r)/r = psi(1/r), so
//  it does not matter which neighbor is upwind, and only the r <= 1 branches
//  are needed.  r cannot overflow, so tiny differences cannot give inf/inf.
inline double psi( const GradientLimiter limiter,
                   const double r )
{
  double value = 0.0;

  switch (limiter) {
    case GradientLimiter::MINBEE:      // [Toro] 13.165
      value = r;
      break;
    case GradientLimiter::SUPERBEE:    // [Toro] 13.162
      if (r <= 0.5) {
        value = 2.0*r;
      } else {
        value = 1.0;
      }
      break;
    case GradientLimiter::VANLEER:     // [Toro] 13.163
      value = 2.0*r / (1.0 + r);
      break;
    case GradientLimiter::VANALBADA:   // [Toro] 13.164
      value = r*(1.0 + r) / (1.0 + r*r);
      break;
    case GradientLimiter::MC:          // [VK] 2.1.6
      value = std::min( 2.0*r, 0.5*(1.0 + r) );
      break;
    case GradientLimiter::DukowiczKodis:          // not a one direction limiter
      break;
  }
  return value;
}

//______________________________________________________________________
//  Slope with the compatible cap, [VK] Eq. 2.3.4
inline double limitedSlope( const GradientLimiter limiter,
                            const double qLow,
                            const double q,
                            const double qHigh,
                            const double wLow,
                            const double wHigh )
{
  double dLow  = q     - qLow;
  double dHigh = qHigh - q;
  double slope = 0.0;                          // local extremum

  if (dLow * dHigh > 0.0) {
    double a = std::abs(dLow);
    double b = std::abs(dHigh);

    double lo   = std::min(a, b);
    double hi   = std::max(a, b);
    
    double size = psi( limiter, lo/hi ) * hi;
    
    size  = std::min( size, 2.0*a*wLow );
    size  = std::min( size, 2.0*b*wHigh );
    slope = std::copysign( size, dHigh );
  }
  return slope;
}

//______________________________________________________________________
//  each component of a vector is limited on its own
inline Vector limitedSlope( const GradientLimiter limiter,
                            const Vector& qLow,
                            const Vector& q,
                            const Vector& qHigh,
                            const double wLow,
                            const double wHigh )
{
  Vector slope;
  for (int i = 0; i < 3; i++) {
    slope[i] = limitedSlope( limiter, qLow[i], q[i], qHigh[i], wLow, wHigh );
  }
  return slope;
}

}  // end namespace limiter
}  // end namespace Uintah

#endif
