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
InterfaceScalarExch (FSPICE): ScalarExch with three changes near a solid surface.

- The per-mass exchange factor uses v_ex = theta_m V/M_m for the MPM materials,
  so momentum and energy are conserved where the solid's volume fraction and its
  Lagrangian mass differ.
- The gas-solid exchange only acts in cells that hold trace gas (lockWeight).
  Cells with real gas are coupled through the surface.
- On the solid's surface faces every material takes the solid's face velocity.

See "Interface exchange" in SPICE/CLAUDE.md.
______________________________________________________________________*/
  class InterfaceScalarExch : public ScalarExch {
  public:
    //  trace gas: gas volume fraction at or below this is only a placeholder in a solid cell
    static constexpr double traceVolFrac = 1.0e-3;
    static constexpr double solidTiny    = 1.0e-9;    // MPM vol_frac below this: no solid

    //  weight of the gas-solid exchange in a cell.
    //  1: inside the solid,  0: cut cell with real gas, or no solid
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

    //  set to SPICE's d_ktCoveredSolid
    void setCoveredSolid( const double s ){ d_coveredSolid = s; }

    InterfaceScalarExch( const ProblemSpecP     & prob_spec,
                         const MaterialManagerP & materialManager,
                         const bool               with_mpm );

    virtual ~InterfaceScalarExch();

    virtual void problemSetup( const ProblemSpecP & prob_spec );

    //  ScalarExch's face exchange, then the kinematic condition at the surface faces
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
    ExchangeCoefficients * d_ifExchCoeff{nullptr};   // ScalarExch's copy is private
    double d_coveredSolid{0.9};
  };
}
}
#endif
