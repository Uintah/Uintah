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


#ifndef UINTAH_SPICE_H
#define UINTAH_SPICE_H

// Advector.h must be included before ApplicationCommon.h (see ICE.h).
#include <algorithm>
#include <cstdlib>
#include <CCA/Components/ICE/Advection/Advector.h>
#include <CCA/Components/Application/ApplicationCommon.h>

#include <CCA/Components/SPICE/Core/CentralUpwind.h>

#include <Core/Geometry/IntVector.h>
#include <Core/Grid/GridP.h>
#include <Core/Grid/LevelP.h>
#include <Core/Grid/MaterialManagerP.h>
#include <Core/Grid/Ghost.h>
#include <Core/Grid/Variables/CellIterator.h>
#include <Core/Grid/Variables/CCVariable.h>
#include <Core/Grid/Variables/SFCXVariable.h>
#include <Core/Grid/Variables/SFCYVariable.h>
#include <Core/Grid/Variables/SFCZVariable.h>
#include <Core/ProblemSpec/ProblemSpecP.h>

#include <functional>
#include <string>
#include <vector>

namespace Uintah {

  class Advector;
  class ICE;
  class ICELabel;
  class SPICELabel;
  class VarLabel;

/*______________________________________________________________________
SPICE: Semi-implicit Pressure Iterated Compressible EOS

Built on ICE the way MPMICE is: it owns an ICE object (d_ice), lets ICE parse the
input, and schedules ICE's tasks except for the ones it owns:

- PITCH outer loop (Picard ITeration of the fluid CHain)
- Kurganov-Tadmor (KT, "CentralUpwind") face fluxes, face velocity, face
  pressure and advection
- consistent pressure work

Tasks copied from ICE and modified.  Port ICE fixes to both:
accumulateEnergySourceSinks, accumulateMomentumSourceSinks,
computeLagrangianSpecificVolume, advectAndAdvanceInTime, viscousShearStress,
computeVel_FC, computePressFC, computeDelPressAndUpdatePressCC

The gas-solid interface models used by FSPICE also live here.  They do nothing
without MPM materials.

Input: <CFD><SPICE>, see StandAlone/inputs/UPS_SPEC/spice_spec.xml

Limitations: single level (no AMR), exactly one ICE material.  No impICE.
PITCH does not support a turbulence model.

See SPICE/CLAUDE.md and Docs/PIMPLE_KT_method.pdf.
______________________________________________________________________*/

  class SPICE : public ApplicationCommon {

  public:
    SPICE( const ProcessorGroup  * myworld,
           const MaterialManagerP  materialManager,
           const bool              doAMR = false );

    virtual ~SPICE();

    virtual double recomputeDelT( const double delT );

    virtual void problemSetup( const ProblemSpecP & params,
                               const ProblemSpecP & restart_prob_spec,
                               GridP              & grid );

    virtual void outputProblemSpec( ProblemSpecP & ps );

    virtual void scheduleInitialize( const LevelP & level,
                                     SchedulerP   & sched );

    virtual void scheduleRestartInitialize( const LevelP & level,
                                            SchedulerP   & sched );

    virtual void scheduleComputeStableTimeStep( const LevelP & level,
                                                SchedulerP   & sched );

    virtual void scheduleTimeAdvance( const LevelP & level,
                                      SchedulerP   & sched );

    virtual void scheduleFinalizeTimestep( const LevelP & level,
                                           SchedulerP   & sched );

    virtual void scheduleAnalysis( const LevelP & level,
                                   SchedulerP   & sched );

    //__________________________________
    //  One pass of the fluid dynamics, from the thermo/transport properties through
    //  advection.  inOuterLoop: build the PITCH sub-graph
    void scheduleFluidChain( SchedulerP   & sched,
                             const LevelP & level,
                             const bool     inOuterLoop );

    //__________________________________
    //  Schedule functions for the tasks SPICE owns
    void scheduleComputeVel_FC( SchedulerP          &,
                                const PatchSet      *,
                                const MaterialSubset*,
                                const MaterialSubset*,
                                const MaterialSubset*,
                                const MaterialSet   * );

    void scheduleComputeCentralWeights( SchedulerP        &,
                                        const PatchSet    *,
                                        const MaterialSet * );

    void scheduleComputeCentralFluxes( SchedulerP        &,
                                       const PatchSet    *,
                                       const MaterialSet * );

    void scheduleComputeDelPressAndUpdatePressCC( SchedulerP          &,
                                                  const PatchSet      *,
                                                  const MaterialSubset*,
                                                  const MaterialSubset*,
                                                  const MaterialSubset*,
                                                  const MaterialSet   * );

    void scheduleComputePressFC( SchedulerP          &,
                                 const PatchSet      *,
                                 const MaterialSubset*,
                                 const MaterialSet   * );

    //  copy of ICE's, plus the viscous dissipation
    void scheduleViscousShearStress( SchedulerP        &,
                                     const PatchSet    *,
                                     const MaterialSet * ice_matls );

    void scheduleAccumulateMomentumSourceSinks( SchedulerP          &,
                                                const PatchSet      *,
                                                const MaterialSubset*,
                                                const MaterialSubset*,
                                                const MaterialSubset*,
                                                const MaterialSet   * );

    void scheduleComputeLagrangianSpecificVolume( SchedulerP          &,
                                                  const PatchSet      *,
                                                  const MaterialSubset*,
                                                  const MaterialSubset*,
                                                  const MaterialSubset*,
                                                  const MaterialSet   * );

    void scheduleAccumulateEnergySourceSinks( SchedulerP          &,
                                              const PatchSet      *,
                                              const MaterialSubset*,
                                              const MaterialSubset*,
                                              const MaterialSubset*,
                                              const MaterialSet   * );

    void scheduleAdvectAndAdvanceInTime( SchedulerP          &,
                                         const PatchSet      *,
                                         const MaterialSubset*,
                                         const MaterialSet   * );

    //  FSPICE: redistribute the advected state in cut cells
    void scheduleRedistributeCutCells( SchedulerP          &,
                                       const PatchSet      *,
                                       const MaterialSubset* ice_mss,
                                       const MaterialSubset* mpm_mss,
                                       const MaterialSet   * ice_matls );
    bool cutRedistributeOn() const { return d_cutRedistribute; }

    //  FSPICE: inflow on domain faces the solid cuts
    void scheduleCutInflowBC( SchedulerP        &,
                              const PatchSet    *,
                              const MaterialSet * ice_matls );

    //  FSPICE: the wall seen by each gas cell near a cut cell (Core/CutWallFit.h)
    bool cutWallFitOn() const;
    void scheduleCutWallPlanes( SchedulerP          &,
                                const PatchSet      *,
                                const MaterialSubset* ice_mss,
                                const MaterialSubset* mpm_mss,
                                const MaterialSet   * all_matls );
    void cutWallPlanes( const ProcessorGroup *,
                        const PatchSubset    * patches,
                        const MaterialSubset *,
                        DataWarehouse        *,
                        DataWarehouse        * new_dw );
    void scheduleCutWallGas( SchedulerP       &,
                             const PatchSet   *,
                             const MaterialSet* ice_matls );
    void cutWallGas( const ProcessorGroup *,
                     const PatchSubset    * patches,
                     const MaterialSubset *,
                     DataWarehouse        * old_dw,
                     DataWarehouse        * new_dw );

    //__________________________________
    //  PITCH outer loop (sub-scheduler)
    void schedulePitchCopyModelSources( SchedulerP        & sched,
                                         const LevelP      & level,
                                         const MaterialSet * matls );

    void scheduleCapturePitchAdv0( SchedulerP        & sched,
                                    const LevelP      & level,
                                    const MaterialSet * matls );

    void schedulePitchBlend( SchedulerP        & sched,
                              const LevelP      & level,
                              const MaterialSet * ice_matls );

    void schedulePitchResidual( SchedulerP        & sched,
                                 const LevelP      & level,
                                 const MaterialSet * ice_matls );

    void schedulePitchOuterLoop( SchedulerP   & sched,
                                  const LevelP & level );

    //__________________________________
    //  Used by FSPICE.  Must be called before problemSetup.
    void setHostedByFSPICE() {
      d_hostedByFSPICE = true;
    };

    void setPitchHooks( const std::function<void(SchedulerP&, const LevelP&)> & chain,
                         const std::function<void(Task*)>                       & requiresHook )
    {
      d_pitchChainHook    = chain;
      d_pitchRequiresHook = requiresHook;
    };

  protected:

    //__________________________________
    //  Task callbacks
    void computeCentralWeights( const ProcessorGroup *,
                                const PatchSubset    *,
                                const MaterialSubset *,
                                DataWarehouse        *,
                                DataWarehouse        * );

    //  FSPICE: gas room of each cell at the end of the step
    void predictCutRoom( const ProcessorGroup *,
                         const PatchSubset    * patches,
                         const MaterialSubset *,
                         DataWarehouse        * old_dw,
                         DataWarehouse        * new_dw );

    void computeCentralFluxes( const ProcessorGroup *,
                               const PatchSubset    *,
                               const MaterialSubset *,
                               DataWarehouse        *,
                               DataWarehouse        * );

    void computeVel_FC( const ProcessorGroup *,
                        const PatchSubset    *,
                        const MaterialSubset *,
                        DataWarehouse        *,
                        DataWarehouse        * );

    void computeDelPressAndUpdatePressCC( const ProcessorGroup *,
                                          const PatchSubset    * patches,
                                          const MaterialSubset * matls,
                                          DataWarehouse        *,
                                          DataWarehouse        * );

    void computePressFC( const ProcessorGroup *,
                         const PatchSubset    * patches,
                         const MaterialSubset * matls,
                         DataWarehouse        *,
                         DataWarehouse        * );

    void viscousShearStress( const ProcessorGroup *,
                             const PatchSubset    * patches,
                             const MaterialSubset * matls,
                             DataWarehouse        *,
                             DataWarehouse        * );

    void accumulateMomentumSourceSinks( const ProcessorGroup *,
                                        const PatchSubset    * patches,
                                        const MaterialSubset * matls,
                                        DataWarehouse        *,
                                        DataWarehouse        * );

    void computeLagrangianSpecificVolume( const ProcessorGroup *,
                                          const PatchSubset    * patches,
                                          const MaterialSubset * matls,
                                          DataWarehouse        *,
                                          DataWarehouse        * );

    //  heat conducted across the gas/solid surface [J per step]
    void interfaceConduction( const Patch                       * patch,
                              DataWarehouse                     * old_dw,
                              DataWarehouse                     * new_dw,
                              const double                        delT,
                              CCVariable<double>                & gasSrc,
                              std::vector< CCVariable<double> > & solidSrc );

    //  shear between the gas and each MPM material [momentum per step] and the heat it dissipates
    void interfaceShear( const Patch                       * patch,
                         DataWarehouse                     * old_dw,
                         DataWarehouse                     * new_dw,
                         const double                        delT,
                         CCVariable<Vector>                & gasMom,
                         std::vector< CCVariable<Vector> > & solidMom,
                         CCVariable<double>                * gasHeat );

    void accumulateEnergySourceSinks( const ProcessorGroup *,
                                      const PatchSubset    * patches,
                                      const MaterialSubset * matls,
                                      DataWarehouse        *,
                                      DataWarehouse        * );

    void advectAndAdvanceInTime( const ProcessorGroup *,
                                 const PatchSubset    * patches,
                                 const MaterialSubset * matls,
                                 DataWarehouse        *,
                                 DataWarehouse        * );

    void cutInflowBC( const ProcessorGroup *,
                      const PatchSubset    * patches,
                      const MaterialSubset * matls,
                      DataWarehouse        *,
                      DataWarehouse        * );

    void redistributeCutCells( const ProcessorGroup *,
                               const PatchSubset    * patches,
                               const MaterialSubset * matls,
                               DataWarehouse        *,
                               DataWarehouse        * );

    void pitchCopyModelSources( const ProcessorGroup *,
                                 const PatchSubset    * patches,
                                 const MaterialSubset * matls,
                                 DataWarehouse        * old_dw,
                                 DataWarehouse        * new_dw );

    void capturePitchAdv0( const ProcessorGroup *,
                            const PatchSubset    * patches,
                            const MaterialSubset * matls,
                            DataWarehouse        * old_dw,
                            DataWarehouse        * new_dw );

    void pitchBlend( const ProcessorGroup *,
                      const PatchSubset    * patches,
                      const MaterialSubset * matls,
                      DataWarehouse        * old_dw,
                      DataWarehouse        * new_dw );

    void pitchResidual( const ProcessorGroup *,
                         const PatchSubset    * patches,
                         const MaterialSubset * matls,
                         DataWarehouse        * old_dw,
                         DataWarehouse        * new_dw );

    //  MPM materials: reset the gas in solid cells to time n before each outer iteration
    void pitchRestartSolidCells( const PatchSubset    * patches,
                                  const MaterialSubset * ice_mss,
                                  DataWarehouse        * pOldDW,
                                  DataWarehouse        * pNewDW,
                                  DataWarehouse        * subOldDW );

    void pitchOuterLoop( const ProcessorGroup * pg,
                          const PatchSubset    * patches,
                          const MaterialSubset * matls,
                          DataWarehouse        * ParentOldDW,
                          DataWarehouse        * ParentNewDW,
                          LevelP                 level );

    //__________________________________
    //  KT inputs of computeVelFace / computePressFace
    template<class AT>
    struct KTFaceVelInfo {
      const AT * alphaOwn{nullptr};
      IntVector  lo;
      IntVector  hi;
      IntVector  periodic;
      const AT * open{nullptr};   // ktOpen_FC, MPM materials only
      //  FSPICE: gas velocity at face R from the wall fit, false: no cut surface near
      const std::function<bool(const IntVector &, double &)> * wallFit{nullptr};
    };

    template<class AT>
    struct KTFacePressInfo {
      const AT * alphaOwn{nullptr};
      IntVector  lo;
      IntVector  hi;
      IntVector  periodic;
      const AT * open{nullptr};   // ktOpen_FC, MPM materials only
      //  FSPICE: gas pressure at the open part of face R and its weight, false: use the stock value
      const std::function<bool(const IntVector &, double &, double &)> * cutFace{nullptr};
    };

    template<class T, class AT> void computeVelFace( int dir, CellIterator it,
                                                     IntVector adj_offset,
                                                     double dx,
                                                     double delT,
                                                     double gravity,
                                                     constCCVariable<double>& rho_CC,
                                                     constCCVariable<double>& sp_vol_CC,
                                                     constCCVariable<Vector>& vel_CC,
                                                     constCCVariable<double>& press_CC,
                                                     T& vel_FC,
                                                     T& gradP_FC,
                                                     bool include_acc,
                                                     const KTFaceVelInfo<AT>* kt = nullptr );

    template<class T, class AT> void computePressFace( CellIterator it,
                                                       int dir,
                                                       IntVector adj_offset,
                                                       constCCVariable<double>& sum_rho,
                                                       constCCVariable<double>& press_CC,
                                                       T& press_FC,
                                                       const KTFacePressInfo<AT>* kt = nullptr );

    //__________________________________
    //  Adds CentralUpwindAdvector to ICE's AdvectionFactory
    Advector* createAdvector( ProblemSpecP & cfd_ps,
                              bool         & useCompatibleFluxes,
                              int          & orderOfAdvection );

    //  "*_adv0" labels, in the (model, transported variable) order of d_ice->d_models
    const VarLabel* pitchTvarAdv0Label( int & idx ) const
    {
      return d_pitchTvarAdv0Labels.at(idx++);
    }

    //__________________________________
    ICE        * d_ice{nullptr};    // the ICE component SPICE builds on
    ICELabel   * lb{nullptr};       // ICE's labels, owned by d_ice
    SPICELabel * Slb{nullptr};      // labels only SPICE computes

    Ghost::GhostType  m_gn  = Ghost::None;
    Ghost::GhostType  m_gac = Ghost::AroundCells;
    //  ghost layers of redistributeCutCells
    const int         m_nRedistGhost = 9;
    //  FSPICE: part of a cut cell's sources that is shared with its neighbours.
    //  1 below 5% room, 0 above 10%, linear between
    static double sharedPart( const double room ){
      return std::min( 1.0, std::max( 0.0, ( 0.1 - room )/0.05 ) );
    }
    const int         m_nCutGhost = 4;   // ghost layers of computeCentralFluxes' cut-cell inputs

    //__________________________________
    //  CentralUpwind (Kurganov-Tadmor) options
    bool        d_useCentralUpwind{false};              // <advection type="CentralUpwind">
    std::string d_ktLimiterName{"vanAlbada"};
    std::string d_ktFluxScheme{"Kurganov"};              // Kurganov | Tadmor
    std::string d_ktKappaFunction{"MachToAcCourant"};    // MachToAcCourant | one
    bool        d_ktFaceVel{true};
    bool        d_ktFacePress{true};
    bool        d_ktPressureFlux{true};

    //  KT next to MPM solids
    double d_ktSolidCellFrac{1.0e-3};   // <solidCellFrac>: a cell counts as solid above this MPM vol_frac
    bool   d_ktInterfaceDA{false};      // <interfaceTransport> donorAcceptor: no-penetration gas transport at gas/solid faces
    double d_ktCoveredSolid{0.99};       // a cell counts as covered at or above this solid fraction

    //  advects the MPM materials' vol_frac in the pressure equation
    Advector * d_mpmAdvector{nullptr};

    centralUpwind::Limiter    d_ktLimiter{centralUpwind::Limiter::vanAlbada};
    centralUpwind::FluxScheme d_ktScheme{centralUpwind::FluxScheme::Kurganov};
    centralUpwind::KappaMode  d_ktKappaMode{centralUpwind::KappaMode::MachToAcCourant};

    // the ICE material's DW index
    MaterialSubset * d_ktICE_matl{nullptr};

    //__________________________________
    //  PITCH outer-loop options
    int    d_pitchOuter{1};       // nOuterCorrectors; 1 = PITCH off
    int    d_pitchNCorr{1};       // nCorrectors: reserved, not used
    double d_pitchTheta{0.5};     // Crank-Nicolson weight
    double d_pitchTol{0.0};       // 0 = fixed iteration count

    SchedulerP d_pitchSched;
    bool       d_recompilePitchSched{true};

    // one "<tvar>_adv0" label per transported variable
    std::vector<const VarLabel*> d_pitchTvarAdv0Labels;

    //  FSPICE: redistribution in cut cells, one "<tvar>_cutDelta" label per transported variable
    bool d_cutRedistribute{false};
    std::vector<const VarLabel*> d_cutDeltaTvarLabels;

    //__________________________________
    //  FSPICE hooks
    bool d_hostedByFSPICE{false};
    std::function<void(SchedulerP&, const LevelP&)> d_pitchChainHook;
    std::function<void(Task*)>                       d_pitchRequiresHook;

    friend class FSPICE;
  };

} // End namespace Uintah

#endif
