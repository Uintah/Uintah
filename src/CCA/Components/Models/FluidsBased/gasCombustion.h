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

#ifndef Uintah_Component_Models_FluidsBased_gasCombustion_h
#define Uintah_Component_Models_FluidsBased_gasCombustion_h

#include <CCA/Components/Models/FluidsBased/FluidsBasedModel.h>
#include <CCA/Components/Models/FluidsBased/gasCombustionMechanism.h>
#include <CCA/Components/Models/FluidsBased/gasCombustionInitialization.h>
#include <CCA/Components/Models/FluidsBased/gasCombustionPhi.h>
#include <CCA/Ports/DataWarehouse.h>
#include <Core/Grid/Variables/CCVariable.h>
#include <Core/Grid/Variables/VarLabel.h>
#include <Core/ProblemSpec/ProblemSpecP.h>
#include <Core/GeometryPiece/GeometryPiece.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

//---------------------------------------------------------------
// Model simulates gas phase combustion given a reaction mechanism file.
// Mechanism file requires the species and their thermodynamic properties
// along with reactions.  Reactions can be omitted for state dependent
// modelling of gas mixture transport properties.
//
// All mechanism data and pure thermo/kinetics/transport evaluations
// live in ReactionMech (gasCombustionMechanism.h); this class owns the
// Uintah coupling: task scheduling, DataWarehouse traffic, the
// chemistry ODE sub-integrator, and species diffusion fluxes.
//
// Example ups block:
//   <Model type="gasCombustion">
//     <gasCombustion>
//       <material>           reactant       </material>
//       <mechanismFile>      burke2012.mech </mechanismFile>
//       <closureSpecies>     N2             </closureSpecies>
//       <Y_init>             [0.028, 0.226, 0, 0, 0, 0, 0, 0] </Y_init>
//       ...
//     </gasCombustion>
//   </Model>
// Y_init (and geom_object <Y>) are tracked-species ordered: mechanism
// species order with the closure species removed.
//
// Written by James Karr July 2026
//--------------------------------------------------------------

namespace Uintah {

class ICELabel;

/**
 * Single-material ICE combustion model with multiple passive scalars
 * representing species mass fractions; species set, kinetics, and
 * transport fits come from a mechanism file parsed at problemSetup.
 */
class gasCombustion : public FluidsBasedModel {

public:
  gasCombustion(const ProcessorGroup* myworld,
                const MaterialManagerP& materialManager,
                const ProblemSpecP& params);

  virtual ~gasCombustion();

  virtual void problemSetup(GridP& grid, const bool isRestart);

  virtual void scheduleInitialize(SchedulerP& sched,
                                  const LevelP& level);

  virtual void initialize(const ProcessorGroup*,
                          const PatchSubset* patches,
                          const MaterialSubset* matls,
                          DataWarehouse* old_dw,
                          DataWarehouse* new_dw);

  virtual void scheduleComputeModelSources(SchedulerP& sched,
                                           const LevelP& level);

  virtual void computeModelSources(const ProcessorGroup*,
                                   const PatchSubset* patches,
                                   const MaterialSubset* matls,
                                   DataWarehouse* old_dw,
                                   DataWarehouse* new_dw);

  virtual void outputProblemSpec(ProblemSpecP& ps);
  virtual void scheduleRestartInitialize(SchedulerP&, const LevelP&);
  virtual void scheduleTestConservation(SchedulerP&, const PatchSet*);
  virtual void scheduleModifyThermoTransportProperties(SchedulerP&, const LevelP&, const MaterialSet*);
  virtual void modifyThermoTransportProperties(const ProcessorGroup*, const PatchSubset*,
                                               const MaterialSubset*, DataWarehouse*, DataWarehouse*);

  virtual void scheduleComputeStableTimeStep(SchedulerP&, const LevelP&);
  virtual void computeStableTimeStep(const ProcessorGroup*, const PatchSubset* patches,
                                     const MaterialSubset* matls,
                                     DataWarehouse* old_dw, DataWarehouse* new_dw);
  virtual void computeSpecificHeat(CCVariable<double>&, const Patch*, DataWarehouse*, const int) {}
  virtual void scheduleErrorEstimate(const LevelP&, SchedulerP&) {}

  // Caloric EOS ownership: ICE's internal energy carrier for this material
  // is the true sensible energy e_s(T,Y) rather than cv*T.  ICE and the
  // exchange model delegate every T <-> energy conversion to these hooks.
  virtual bool ownsCaloricEOS(const int indx) const
  { return d_matl_set && d_matl_set->getSubset(0)->contains(indx); }

  virtual void computeSensibleEnergy(CCVariable<double>   & es,
                                     const Array3<double> & temp,
                                     CellIterator           iter,
                                     const Patch          * patch,
                                     DataWarehouse        * comp_dw,
                                     const YForm            yform,
                                     const int              indx);

  virtual void computeTempFromSensibleEnergy(CCVariable<double>   & temp,
                                             const Array3<double> & es,
                                             CellIterator           iter,
                                             const Patch          * patch,
                                             DataWarehouse        * comp_dw,
                                             const YForm            yform,
                                             const int              indx);

private:
  gasCombustion(const gasCombustion&) = delete;
  gasCombustion& operator=(const gasCombustion&) = delete;

  // Mixture-averaged D_k for one cell, stored in diffCoef[k][c] in user units.
  // T_SI [K] and rho_SI [kg/m^3]; Yall holds all-species mass fractions.
  void computeCellDiffCoefs(const IntVector& c, double T_SI, double rho_SI,
                            const std::vector<double>& Yall,
                            ReactionMech::Workspace& w,
                            std::vector<double>& Dk,
                            std::vector<CCVariable<double>>& diffCoef) const;

  //------------------------------------------------------------------
  // Mechanism: species set, thermo, kinetics, transport (parsed once
  // in problemSetup; read-only afterwards)
  //------------------------------------------------------------------
  ReactionMech d_mech;
  std::string  d_mechFile;
  std::string  d_closureName{"N2"};

  int d_nTracked{0};   // = d_mech.nTracked(), cached after parse
  int d_nAll{0};       // = d_mech.nAll()
  int d_closure{-1};   // = d_mech.closureIndex()

  // Per-cell temperature bulletproofing, derived from the mechanism's own
  // declared NASA7 range (see problemSetup): [d_Twarn_lo, d_Twarn_hi] is
  // where every species' polynomial is a fit rather than an extrapolation
  // (warn outside it); [d_Thard_lo, d_Thard_hi] is a wider sanity band
  // that catches solver blow-up (throw outside it).
  double d_Twarn_lo{0.0};
  double d_Twarn_hi{0.0};
  double d_Thard_lo{0.0};
  double d_Thard_hi{0.0};

  // Background (whole-domain) initial mass fractions, tracked order
  std::vector<double> d_Yinit_bg;

  // ODE integrator controls (from ups, not the mechanism file).
  // rtol/atol_Y/atol_T act on the SI integration state (T in Kelvin),
  // independent of the ups <units> selection.
  double d_rtol;
  double d_atol_Y;
  double d_atol_T;
  double d_safety;
  double d_max_shrink;
  double d_max_grow;

  //------------------------------------------------------------------
  // Unit system (ups <units> block).  The mechanism and every internal
  // evaluation are SI; the DataWarehouse carries the user's units.
  // Inputs are multiplied by these factors (user -> SI) at the point of
  // read, outputs divided (SI -> user) at the point of write.
  //------------------------------------------------------------------
  std::string d_lenUnit {"m"};
  std::string d_massUnit{"kg"};
  std::string d_timeUnit{"s"};
  std::string d_tempUnit{"K"};

  // Base factors, user -> SI
  double d_lenConv {1.0};
  double d_massConv{1.0};
  double d_timeConv{1.0};
  double d_tempConv{1.0};

  // Derived factors, user -> SI (computed once in problemSetup)
  double d_rhoConv    {1.0};   // density            [kg/m^3]
  double d_velConv    {1.0};   // velocity           [m/s]
  double d_specEngConv{1.0};   // specific energy    [J/kg]
  double d_engConv    {1.0};   // energy             [J]
  double d_cvConv     {1.0};   // specific heat      [J/kg-K]
  double d_pressConv  {1.0};   // pressure           [Pa]
  double d_viscConv   {1.0};   // dynamic viscosity  [Pa-s]
  double d_condConv   {1.0};   // thermal cond.      [W/m-K]
  double d_diffConv   {1.0};   // diffusion coeff.   [m^2/s]
  double d_hrrConv    {1.0};   // heat release rate  [W/m^3]

  //------------------------------------------------------------------
  // Geometry-based initialization
  //------------------------------------------------------------------
  struct Region {
    GeometryPieceP piece;
    std::vector<double> Yinit;   // size nTracked

    Region(GeometryPieceP p, const std::vector<double>& Y)
      : piece(p), Yinit(Y) {}
  };

  //------------------------------------------------------------------
  // Chemistry ODE sub-integration (constant volume).  ChemStepResult
  // doubles as reusable workspace: create two outside the cell loop,
  // pass them to chemStep every call -- no per-cell allocation.
  //------------------------------------------------------------------
  struct ChemStepResult {
    double rhsEnergy{0.0};           // dT/dt [K/s]
    double engSrc{0.0};              // qdot * cellVol [W]
    std::vector<double> rhsMass;     // dY/dt, tracked order [1/s]

    // scratch reused across calls
    std::vector<double> cp, conc, q, S;
    ReactionMech::Workspace w;
  };

  void chemStep(double T, const std::vector<double>& Y,
                double rho_kg, double cellVol, ChemStepResult& res);

  struct subcycleResult {
    double T{0.0};
    double engSrc{0.0};
    std::vector<double> Y;
    std::vector<double> massSrc;
    double dtChemMin{0.0};
    int    iworstAtMin{-1};

    // scratch reused across calls
    ChemStepResult result1, result2;
    std::vector<double> Yorig, Ypred, Yheun;

    // expRB32 scratch.  Matrices are flat row-major N x N, N = nTracked + 1,
    // row/col 0 = T, row/col i >= 1 = tracked species i-1
    std::vector<double> fvec, du, Dn, phiV;   // length N, packed [T, tracked]
    std::vector<double> fJac;                 // RHS returned by the Jacobian library
    std::vector<double> J, stepJ;
    PhiWorkspace        phiWs;                // scratch for phiPrepare / phiAction
  };

  class chemistryIntegrator {
  public:
    virtual ~chemistryIntegrator() = default;

    virtual void subcycleChemistry(gasCombustion& model,
                                   const double Tstart,
                                   const std::vector<double>& Ystart,
                                   const double rho_kg,
                                   const double cellVol,
                                   const double dtSI,
                                   const IntVector& c,
                                   subcycleResult& res) const = 0;
  };

  class heunIntegrator final : public chemistryIntegrator {
  public:
    void subcycleChemistry(gasCombustion& model,
                           const double Tstart,
                           const std::vector<double>& Ystart,
                           const double rho_kg,
                           const double cellVol,
                           const double dtSI,
                           const IntVector& c,
                           subcycleResult& res) const override;
  };

  class expRB32Integrator final : public chemistryIntegrator {
  public:
    // Loads the mech2jac.py Jacobian library and checks that it was
    // generated for this mechanism and closure species
    expRB32Integrator(const std::string& libPath, const ReactionMech& mech);
    ~expRB32Integrator() override;

    expRB32Integrator(const expRB32Integrator&) = delete;
    expRB32Integrator& operator=(const expRB32Integrator&) = delete;

    void subcycleChemistry(gasCombustion& model,
                           const double Tstart,
                           const std::vector<double>& Ystart,
                           const double rho_kg,
                           const double cellVol,
                           const double dtSI,
                           const IntVector& c,
                           subcycleResult& res) const override;

  private:
    // True if any species (closure included) is below -d_negYTol
    bool hasNegativeY(const gasCombustion& model,
                      const std::vector<double>& Y) const;

    // Analytical Jacobian (and the library's own RHS) at (T, Y, rho)
    void evaluateJacobian(double T, const std::vector<double>& Y, double rho,
                          std::vector<double>& fJac, std::vector<double>& J) const;

    // One-time check that the library's RHS matches chemStep (result)
    void checkLibraryRHS(const gasCombustion& model, const ChemStepResult& result,
                         const std::vector<double>& fJac, const IntVector& c) const;

    // uintahJac_eval(T, Y_all, rho, f, J) from the generated library
    using JacEvalFn = void (*)(double, const double*, double, double*, double*);

    std::string d_libPath;
    void*       d_lib{nullptr};
    JacEvalFn   d_jacEval{nullptr};
    mutable std::atomic<bool> d_rhsChecked{false};
  };

  std::unique_ptr<chemistryIntegrator> d_integrator;
  std::string d_chemistryMethod{"heun"};
  std::string d_jacobianLib;     // mech2jac.py library, required for expRB32

  void subcycleChemistry(const double Tstart,
                         const std::vector<double>& Ystart,
                         const double rho_kg,
                         const double cellVol,
                         const double dtSI,
                         const IntVector& c,
                         subcycleResult& res);

  // Fetch the tracked mass fractions from the DW form requested by the
  // caloric EOS hooks (see FluidsBasedModel::YForm)
  void gatherMassFractions(std::vector<constCCVariable<double> >& Y,
                           constCCVariable<double>& massL,
                           const Patch* patch,
                           DataWarehouse* comp_dw,
                           const YForm yform,
                           const int indx) const;

  //------------------------------------------------------------------
  // Data members
  //------------------------------------------------------------------
  Ghost::GhostType d_gn = Ghost::None;

  ICELabel*    Ilb{nullptr};
  Material*    d_matl{nullptr};
  MaterialSet* d_matl_set{nullptr};
  ProblemSpecP d_params;

  // VarLabels for passive scalars and their sources, tracked order
  std::vector<VarLabel*> d_Y_labels;      // scalar-YH2, scalar-YO2, ...
  std::vector<VarLabel*> d_Y_src_labels;  // scalar_YH2_src, ...

  VarLabel* d_dtChem_label{nullptr};        // minimum chemistry substep taken per cell
  VarLabel* d_dtChemLimiter_label{nullptr}; // limiter at that substep: all-species index, nAll = T, -1 = no substepping
  VarLabel* d_HRR_label{nullptr};           // heat release rate [W/m³ in user units]
  std::vector<VarLabel*> d_diffCoef_labels; // D_k [m^2/s in user units], all-species indexed

  // Geometry regions for initialization
  std::vector<Region*> d_regions;

  // File-based initial gas state (gasCombustionInitialization.h); nullptr if none
  std::unique_ptr<gasCombustionInit> d_init;

  bool d_doChemistry{true};
  bool d_doDiffusion{true};
  bool d_debug{false};
  IntVector d_debugCell=IntVector(-9);   // cell for debugging output

  //__________________________________
  // Reject-and-retry on negative mass fractions.  computeStableTimeStep
  // checks the end-of-step Y; any Y < -d_negYTol requests a recompute
  // (Uintah redoes the step with ICE::recomputeDelT = 0.75*delT).  The
  // rejected delT is remembered so the following steps are capped at
  // 0.75*delT_rejected * d_dtCapGrowth^(steps since rejection) instead
  // of jumping straight back to the size that failed.
  double d_negYTol{1e-15};        // also the hard-fail threshold in computeModelSources
  double d_dtCapGrowth{1.05};     // cap growth per accepted step after a rejection
  double d_rejectDelT{-1.0};      // delT of the last rejected step (< 0: none yet)
  int    d_rejectTimeStep{-1};    // timestep index of that rejection
  std::mutex d_rejectMutex;       // tasks on different patches may run concurrently
};

} // namespace Uintah

#endif
