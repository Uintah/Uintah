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

#ifndef UINTAH_SPICE_EXCHANGE_INTERFACESCALAREXCH_H
#define UINTAH_SPICE_EXCHANGE_INTERFACESCALAREXCH_H

#include <CCA/Components/Models/MultiMatlExchange/Scalar.h>

#include <algorithm>

namespace Uintah {

  class ExchangeCoefficients;

namespace ExchangeModels{

/*______________________________________________________________________
 InterfaceScalarExch (FSPICE): ICE's scalar exchange, applied to the mass each
 material really has in the cell.

 The multi-material exchange is a force (heat) per unit volume,
     f = K theta_m theta_n (u_n - u_m),       h = H theta_m theta_n (T_n - T_m)
 (Guilkey et al. 2004, Eqs. 2-3).  ScalarExch turns it into a change per unit
 mass of m with the factor theta_n K v_m, i.e. it assumes m's mass in the cell
 is theta_m V/v_m.  In FSPICE the solid's volume fraction follows its particles
 (FSPICE::interpolateNCToCC_0) while its Lagrangian cell mass stays the MPMICE
 node average (the CC->NC round trip of the exchange needs that mass: the node
 average of the mass and the node average of the cell rates are adjoint, so
 the solid's momentum and energy are conserved).  The two differ next to a
 surface: the node average puts some of the solid's mass in the gas cell in
 front of it, where theta_s = 0.  With v_m there that mass was locked to the
 gas (theta_g K v_s) while the gas did not feel it (theta_s = 0): energy and
 momentum were created, and the wall heated through its surface nodes.

 Here the per-mass factor uses the material's exchange specific volume
     v_m,ex = theta_m V / M_m        (M_m = mass_L, the mass the task updates)
 so that M_m dU_m = dt K theta_m theta_n V dU exactly, equal and opposite.  For
 ICE materials theta = rho v, so v_ex = sp_vol: the stock value is kept and
 gas-only results are unchanged.

 No mixture lock across a sharp surface.  The exchange coefficients K, H
 model materials that interpenetrate in a cell (Kashiwa's mixture): at 1e15
 they lock the gas to the solid's velocity and temperature.  With the solid's
 volume fraction from its particles, a cell the surface cuts holds the gas on
 one side of the surface, not mixed with the solid, and the lock forced that
 gas to move with the solid: it could neither flow around an advancing
 surface nor leave ahead of it faster than the surface arrived, and was left
 inside the solid (moving wedge: 10% gas by volume in every cell the base
 swept).  So gas-solid K and H are scaled by lockWeight: 1 in a cell where the
 only gas is trace gas (the placeholder inside the solid, which rides with
 it), 0 where real gas shares the cell with the solid.  There the solid acts
 on the gas through the surface only: the kinematic face condition below,
 SPICE::interfaceShear / interfaceConduction, and the gas's own pressure as
 the solid takes or frees volume (FSPICE::computeEquilibrationPressure).
 Exchange among the ICE materials is unchanged.

 Face exchange: at a face between a cell holding the solid with only trace
 gas and a cell with real gas the face is the solid's surface, and the gas's
 normal velocity there is the solid's (no-penetration).  The stock face lock
 reaches that only approximately (face theta = 1/2 on each side, so the gas's
 own pressure-driven face velocity leaks through with weight ~
 theta_g v_s/v_g): next to a pure solid cell that leak is a volume flux the
 pressure equation divides by the solid's compressibility, an explicit
 solid-acoustic loop that grows as (dt c_s/dx)^2 per step when the time step
 follows the gas.  So after the stock exchange every material takes the
 solid's face velocity there (its own, pre-exchange face velocity: the lock
 would otherwise pull it toward the gas), weighted by
 |lockWeight_L - lockWeight_R|.  A face next to a cut cell is not the surface
 (the surface is inside the cell) and keeps the unlocked velocities.
______________________________________________________________________*/
  class InterfaceScalarExch : public ScalarExch {
  public:
    //  trace gas: the gas volume fraction at or below which the gas in a cell
    //  with solid is the solid's placeholder (as LODI2.cc, gasCombustion and
    //  FSPICE::computeEquilibrationPressure); 10x that is real gas
    static constexpr double traceVolFrac = 1.0e-3;
    static constexpr double solidTiny    = 1.0e-9;    // MPM vol_frac below this: no solid

    //  weight of the gas-solid mixture lock in a cell: 1 inside the solid, i.e.
    //  where it holds only trace gas (linear in the gas fraction between 10
    //  traceVolFrac and traceVolFrac), or where FSPICE's equilibration treats
    //  the cell as MPMICE's mixture (gas room below phiMin/2, phiMin =
    //  1 - coveredSolid: linear in the solid fraction from 1 - phiMin/2 to
    //  1 - phiMin/4, the reverse of FSPICE::computeEquilibrationPressure's
    //  cut-cell weight); 0 in a cut cell with real gas and where there is no
    //  solid.  A cell the surface covers sends its gas away before its room
    //  drops below phiMin (SPICE::computeCentralFluxes), so the mixture form
    //  holds real gas only where the surface outran its predicted room (C6
    //  wedge base at the domain's corner: unlocked, that gas took the solid's
    //  pressure work and reached 1e8 K).  (The ramp used to start at room
    //  1.5 phiMin: the lock on gas still held in the cut-cell form threw away
    //  the kinetic energy of its slip, -0.5% of the inflow energy per ms in the
    //  riding piston.)
    double lockWeight( const double gasFrac, const double solidFrac ) const
    {
      if( !( solidFrac > solidTiny ) ){
        return 0.0;
      }
      const double phiMin  = 1.0 - d_coveredSolid;
      const double wTrace  = ( 10.0*traceVolFrac - gasFrac )/( 9.0*traceVolFrac );
      const double wMixed  = ( solidFrac - ( 1.0 - 0.5*phiMin ) )/( 0.25*phiMin );
      return std::min( 1.0, std::max( 0.0, std::max( wTrace, wMixed ) ) );
    }

    //  SPICE's d_ktCoveredSolid (fixed at 0.9; not an input)
    void setCoveredSolid( const double s ){ d_coveredSolid = s; }

    InterfaceScalarExch( const ProblemSpecP     & prob_spec,
                         const MaterialManagerP & materialManager,
                         const bool               with_mpm );

    virtual ~InterfaceScalarExch();

    virtual void problemSetup( const ProblemSpecP & prob_spec );

    //  ScalarExch's face exchange, then the kinematic condition at a sharp
    //  surface face (see below)
    virtual void addExch_VelFC( const ProcessorGroup * pg,
                                const PatchSubset    * patches,
                                const MaterialSubset * matls,
                                DataWarehouse        * old_dw,
                                DataWarehouse        * new_dw,
                                customBC_globalVars  * BC_globalVars,
                                const bool             recursion );

    virtual void addExch_Vel_Temp_CC( const ProcessorGroup * pg,
                                      const PatchSubset    * patches,
                                      const MaterialSubset * matls,
                                      DataWarehouse        * old_dw,
                                      DataWarehouse        * new_dw,
                                      customBC_globalVars  * BC_globalVars );
  private:
    ExchangeCoefficients * d_ifExchCoeff{nullptr};   // ScalarExch's own copy is private
    double d_coveredSolid{0.9};                       // SPICE's d_ktCoveredSolid (setCoveredSolid)
  };
}
}
#endif
