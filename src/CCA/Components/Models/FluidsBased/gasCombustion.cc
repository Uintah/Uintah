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


#include <CCA/Components/Models/FluidsBased/gasCombustion.h>

#include <CCA/Ports/ApplicationInterface.h>
#include <CCA/Ports/Scheduler.h>
#include <CCA/Components/ICE/Core/Diffusion.h>
#include <CCA/Components/ICE/Core/ICELabel.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>

#include <Core/Exceptions/InvalidValue.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/Parallel/Parallel.h>
#include <Core/GeometryPiece/GeometryPieceFactory.h>
#include <Core/Grid/DbgOutput.h>
#include <Core/Grid/Level.h>
#include <Core/Grid/Material.h>
#include <Core/Grid/Patch.h>
#include <Core/Grid/Variables/VarTypes.h>
#include <Core/ProblemSpec/ProblemSpec.h>
#include <Core/Util/DOUT.hpp>
#include <Core/Util/StringUtil.h>

#include <algorithm>
#include <cmath>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

//---------------------------------------------------------------
// Generalized gas-phase combustion model.  The species set, kinetics,
// thermo, and transport fits are read from a mechanism file at
// problemSetup (see ReactionMech in gasCombustionMechanism.h); this
// file owns the Uintah coupling only.
//
// Written by James Karr July 2026

using namespace Uintah;

Dout dout_models_gasComb("gasCombustion_tasks", "Models::gasCombustion", "Prints task scheduling & execution", false);

//------------------------------------------------------------------
// Unit tables: ups unit string -> multiplicative factor to SI.
// Temperature is restricted to absolute scales (K, R): Celsius and
// Fahrenheit need an additive offset, which breaks Uintah's
// consistent-units premise (and ICE's P = rho*R*T on the raw field).
//------------------------------------------------------------------
namespace {

const std::map<std::string, double> lenUnits {
  {"m", 1.0}, {"cm", 1e-2}, {"mm", 1e-3}, {"ft", 0.3048}, {"in", 0.0254}
};
const std::map<std::string, double> massUnits {
  // lbm and ft are exact by definition; slug = lbf*s^2/ft = lbm*g0/ft
  {"kg", 1.0}, {"g", 1e-3}, {"lbm", 0.45359237}, {"slug", 0.45359237 * 9.80665 / 0.3048}
};
const std::map<std::string, double> timeUnits {
  {"s", 1.0}, {"ms", 1e-3}, {"us", 1e-6}
};
const std::map<std::string, double> tempUnits {
  {"K", 1.0}, {"R", 5.0/9.0}
};

// Parse one child of <units>: read the unit string (defaulting to SI),
// validate it against the table, and return its user->SI factor.
double parseUnit(ProblemSpecP& units_ps,
                 const std::string& dimension,
                 const std::map<std::string, double>& table,
                 const std::string& siDefault,
                 std::string& unitOut)
{
  unitOut = siDefault;
  if (units_ps) {
    units_ps->getWithDefault(dimension, unitOut, siDefault);
  }

  auto it = table.find(unitOut);
  if (it == table.end()) {
    std::ostringstream warn;
    warn << "gasCombustion <units>: " << dimension << " unit '" << unitOut
         << "' is not supported. Choose from:";
    for (const auto& entry : table) {
      warn << " " << entry.first;
    }
    throw ProblemSetupException(warn.str(), __FILE__, __LINE__);
  }
  return it->second;
}

// Multi-material runs: cells where the gas is only a trace (vol_frac below
// this, e.g. inside an MPM solid) skip the diffusion coefficients, which are
// output and timestep-limit only; the diffusion flux recomputes them at each
// face.  Same threshold as LODI2.cc.
constexpr double traceVolFrac = 1.0e-3;

} // anonymous namespace

// Constructor / Destructor
//------------------------------------------------------------------
gasCombustion::gasCombustion(const ProcessorGroup   * myworld,
                             const MaterialManagerP & materialManager,
                             const ProblemSpecP     & params)
  : FluidsBasedModel(myworld, materialManager),
    d_params(params)
{
  Ilb = scinew ICELabel();
  m_modelComputesThermoTransportProps = true;
}

gasCombustion::~gasCombustion()
{
  if (d_matl_set && d_matl_set->removeReference()) {
    delete d_matl_set;
  }

  for (auto* lbl : d_Y_labels) {
    VarLabel::destroy(lbl);
  }
  for (auto* lbl : d_Y_src_labels) {
    VarLabel::destroy(lbl);
  }
  for (auto* lbl : d_diffCoef_labels) {
    VarLabel::destroy(lbl);
  }

  VarLabel::destroy(d_dtChem_label);
  VarLabel::destroy(d_dtChemLimiter_label);
  VarLabel::destroy(d_HRR_label);

  for (auto* r : d_regions) {
    delete r;
  }

  delete Ilb;
}

//------------------------------------------------------------------
// Output UPS
//------------------------------------------------------------------
void gasCombustion::outputProblemSpec(ProblemSpecP& ps)
{
  DOUTR( dout_models_gasComb, " gasCombustion::outputProblemSpec ");

  ProblemSpecP model_ps = ps->appendChild("Model");
  model_ps->setAttribute("type", "gasCombustion");

  d_matl->outputProblemSpec(model_ps);

  ProblemSpecP gc_ps = model_ps->appendChild("gasCombustion");

  // problemSetup looks the material up by this name; without it a restart
  // with more than one material fails ("Cannot find material section")
  gc_ps->appendElement("material",       d_matl->getName());
  gc_ps->appendElement("mechanismFile",  d_mechFile);
  gc_ps->appendElement("closureSpecies", d_closureName);
  gc_ps->appendElement("Y_init",         d_Yinit_bg);

  gc_ps->appendElement("doChemistry",     d_doChemistry);
  gc_ps->appendElement("doDiffusion",     d_doDiffusion);
  gc_ps->appendElement("chemistryMethod", d_chemistryMethod);
  if (d_chemistryMethod == "expRB32") {
    gc_ps->appendElement("jacobianLibrary", d_jacobianLib);
  }
  gc_ps->appendElement("debug",           d_debug);

  gc_ps->appendElement("rtol",   d_rtol);
  gc_ps->appendElement("atol_Y", d_atol_Y);
  gc_ps->appendElement("atol_T", d_atol_T);
  gc_ps->appendElement("safety", d_safety);
  gc_ps->appendElement("max_grow", d_max_grow);
  gc_ps->appendElement("max_shrink", d_max_shrink);
  gc_ps->appendElement("negativeY_tol", d_negYTol);
  gc_ps->appendElement("dtCap_growth",  d_dtCapGrowth);

  ProblemSpecP units_ps = gc_ps->appendChild("units");
  units_ps->appendElement("length",      d_lenUnit);
  units_ps->appendElement("mass",        d_massUnit);
  units_ps->appendElement("time",        d_timeUnit);
  units_ps->appendElement("temperature", d_tempUnit);
}

void gasCombustion::scheduleRestartInitialize(SchedulerP&, const LevelP&) {}
void gasCombustion::scheduleTestConservation(SchedulerP&, const PatchSet*) {}

//------------------------------------------------------------------
// problemSetup
//------------------------------------------------------------------
void gasCombustion::problemSetup(GridP&, const bool)
{
  DOUTR( dout_models_gasComb, " gasCombustion::problemSetup " );

  ProblemSpecP gc_ps = d_params->findBlock("gasCombustion");
  if (!gc_ps) {
    throw ProblemSetupException("Missing <gasCombustion> block", __FILE__, __LINE__);
  }

  d_matl = m_materialManager->parseAndLookupMaterial(gc_ps, "material");

  std::vector<int> m(1);
  m[0] = d_matl->getDWIndex();
  d_matl_set = scinew MaterialSet();
  d_matl_set->addAll(m);
  d_matl_set->addReference();

  //----------------------------------------------------------------
  // Parse the reaction mechanism.  Everything species/reaction shaped
  // comes from this file; the ups only supplies solver controls and
  // initial conditions.
  //----------------------------------------------------------------
  gc_ps->require("mechanismFile", d_mechFile);

  if (!gc_ps->get("closureSpecies", d_closureName)) {
    throw ProblemSetupException(
        "gasCombustion: <closureSpecies> not specified. Pick one species from your "
        "mechanism to be set by mass-fraction closure (Y = 1 - sum of the others) "
        "instead of being transported directly -- normally your inert/bath species "
        "(e.g. N2, Ar); if the mixture has none, pick a dominant product or reactant "
        "instead.", __FILE__, __LINE__);
  }

  try {
    d_mech.parse(d_mechFile, d_closureName);
  }
  catch (const std::exception& e) {
    throw ProblemSetupException(std::string("gasCombustion: mechanism parse failed:\n")
                                + e.what(), __FILE__, __LINE__);
  }

  d_nTracked = d_mech.nTracked();
  d_nAll     = d_mech.nAll();
  d_closure  = d_mech.closureIndex();

  // Temperature bulletproofing bounds, derived from the mechanism's own
  // declared NASA7 range: warn outside the range every species' polynomial
  // actually fits; throw outside a wider sanity margin +- 40%
  d_Twarn_lo = 0.99 * d_mech.Tlow();
  d_Twarn_hi = d_mech.Thigh();
  d_Thard_lo = 0.6 * d_Twarn_lo;
  d_Thard_hi = 1.4 * d_Twarn_hi;

  //__________________________________
  // Solver controls / flags
  gc_ps->getWithDefault("doChemistry",     d_doChemistry, true);
  gc_ps->getWithDefault("doDiffusion",     d_doDiffusion, true);
  gc_ps->getWithDefault("chemistryMethod", d_chemistryMethod, std::string("heun"));
  gc_ps->getWithDefault("debug",           d_debug,       false);
  gc_ps->getWithDefault("rtol",            d_rtol,   1e-12);
  gc_ps->getWithDefault("atol_Y",          d_atol_Y, 1e-12);
  gc_ps->getWithDefault("atol_T",          d_atol_T, 1e-12);
  gc_ps->getWithDefault("safety",          d_safety, 0.9);
  gc_ps->getWithDefault("max_grow",        d_max_grow, 2.0);
  gc_ps->getWithDefault("max_shrink",      d_max_shrink, 0.1);
  gc_ps->getWithDefault("negativeY_tol",   d_negYTol,     1e-15);
  gc_ps->getWithDefault("dtCap_growth",    d_dtCapGrowth, 1.2);
  if (d_negYTol < 0.0 || d_dtCapGrowth < 1.0) {
    throw ProblemSetupException("gasCombustion: negativeY_tol must be >= 0 and dtCap_growth >= 1",
                                __FILE__, __LINE__);
  }
  if (d_chemistryMethod == "heun") {
    d_integrator.reset(new heunIntegrator());
  } else if (d_chemistryMethod == "expRB32") {
    // Analytical Jacobian generated per mechanism by
    // StandAlone/inputs/SPICE/RX_MODELS/mech2jac.py; path resolved like mechanismFile
    gc_ps->require("jacobianLibrary", d_jacobianLib);
    d_integrator.reset(new expRB32Integrator(d_jacobianLib, d_mech));
  } else {
    throw ProblemSetupException(
      "gasCombustion: unknown chemistryMethod '" +
      d_chemistryMethod + "'. Supported methods: heun, expRB32.",
      __FILE__, __LINE__);
  }

  //__________________________________
  // Unit system.  The ups (and hence the DataWarehouse) is in the user's
  // units; the mechanism and all internal math are SI.  Inputs are
  // multiplied by these factors at the point of read, outputs divided at
  // the point of write.  Everything defaults to SI.
  ProblemSpecP units_ps = gc_ps->findBlock("units");
  d_lenConv  = parseUnit(units_ps, "length",      lenUnits,  "m",  d_lenUnit);
  d_massConv = parseUnit(units_ps, "mass",        massUnits, "kg", d_massUnit);
  d_timeConv = parseUnit(units_ps, "time",        timeUnits, "s",  d_timeUnit);
  d_tempConv = parseUnit(units_ps, "temperature", tempUnits, "K",  d_tempUnit);

  d_rhoConv     = d_massConv / std::pow(d_lenConv, 3);
  d_velConv     = d_lenConv / d_timeConv;
  d_specEngConv = d_velConv * d_velConv;
  d_engConv     = d_massConv * d_specEngConv;
  d_cvConv      = d_specEngConv / d_tempConv;
  d_pressConv   = d_massConv / (d_lenConv * d_timeConv * d_timeConv);
  d_viscConv    = d_massConv / (d_lenConv * d_timeConv);
  d_condConv    = d_massConv * d_lenConv / (std::pow(d_timeConv, 3) * d_tempConv);
  d_diffConv    = d_lenConv * d_lenConv / d_timeConv;
  d_hrrConv     = d_massConv / (d_lenConv * std::pow(d_timeConv, 3));

  //__________________________________
  // Background initial mass fractions (tracked order)
  gc_ps->require("Y_init", d_Yinit_bg);

  if (static_cast<int>(d_Yinit_bg.size()) != d_nTracked) {
    std::ostringstream warn;
    warn << "gasCombustion: <Y_init> has " << d_Yinit_bg.size()
         << " entries, expected " << d_nTracked << " (tracked species:";
    for (int j = 0; j < d_nTracked; j++) {
      warn << " " << d_mech.name(d_mech.trackedToAll(j));
    }
    warn << ")";
    throw ProblemSetupException(warn.str(), __FILE__, __LINE__);
  }

  double Ybg_sum = std::accumulate(d_Yinit_bg.begin(), d_Yinit_bg.end(), 0.0);
  if (Ybg_sum > 1.0 + 1e-6) {
    std::ostringstream warn;
    warn << "gasCombustion: <Y_init> mass fractions sum to " << Ybg_sum
         << " > 1 (" << d_closureName << " would be negative)";
    throw ProblemSetupException(warn.str(), __FILE__, __LINE__);
  }

  //----------------------------------------------------------------
  // Create one passive scalar per tracked species
  //----------------------------------------------------------------
  for (int j = 0; j < d_nTracked; j++) {
    const std::string& sp = d_mech.name(d_mech.trackedToAll(j));
    VarLabel* Y = VarLabel::create("scalar-Y"  + sp,          CCVariable<double>::getTypeDescription());
    VarLabel* S = VarLabel::create("scalar_Y"  + sp + "_src", CCVariable<double>::getTypeDescription());
    d_Y_labels.push_back(Y);
    d_Y_src_labels.push_back(S);
    registerTransportedVariable(d_matl_set, Y, S);
  }

  // d_diffCoef_labels indexed by all-species index
  for (int k = 0; k < d_nAll; k++) {
    d_diffCoef_labels.push_back(VarLabel::create("diffCoef-Y" + d_mech.name(k),
                                                 CCVariable<double>::getTypeDescription()));
  }

  d_dtChem_label = VarLabel::create("dt_chemistry",    CCVariable<double>::getTypeDescription());
  // Which variable limited the smallest chemistry substep: all-species
  // index (closure never occurs), nAll = temperature, -1 = no substepping
  d_dtChemLimiter_label = VarLabel::create("dt_chemistry_limiter", CCVariable<int>::getTypeDescription());
  d_HRR_label    = VarLabel::create("HeatReleaseRate", CCVariable<double>::getTypeDescription());

  //----------------------------------------------------------------
  // Geometry-based initialization
  //----------------------------------------------------------------
  for (ProblemSpecP geom_ps = gc_ps->findBlock("geom_object");
       geom_ps != nullptr;
       geom_ps = geom_ps->findNextBlock("geom_object")) {

    std::vector<GeometryPieceP> pieces;
    GeometryPieceFactory::create(geom_ps, pieces);

    std::vector<double> Yinit;
    geom_ps->require("Y", Yinit);

    if (static_cast<int>(Yinit.size()) != d_nTracked) {
      std::ostringstream warn;
      warn << "gasCombustion geom_object: <Y> must have length " << d_nTracked
           << " (tracked species, mechanism order without " << d_closureName << ")";
      throw ProblemSetupException(warn.str(), __FILE__, __LINE__);
    }

    double Ysum = std::accumulate(Yinit.begin(), Yinit.end(), 0.0);
    if (Ysum > 1.0 + 1e-6) {
      std::ostringstream warn;
      warn << "gasCombustion geom_object: Y mass fractions sum > 1 ("
           << d_closureName << " would be negative)";
      throw ProblemSetupException(warn.str(), __FILE__, __LINE__);
    }

    for (auto& piece : pieces) {
      d_regions.push_back(scinew Region(piece, Yinit));
    }
  }

  //----------------------------------------------------------------
  // File-based initialization (<initProfile>, <initProfile2D>, ...; see
  // gasCombustionInitialization.h).  When present it fills every gas cell
  // except those inside a geom_object region, which keep the region's Y
  // and the T, vel and rho_micro that ICE set there.
  //----------------------------------------------------------------
  d_init = createGasCombustionInit(gc_ps, d_mech);

  std::string mechName = d_mechFile;
  const std::string xmlExt = ".xml";
  if (mechName.size() >= xmlExt.size() &&
      mechName.compare(mechName.size() - xmlExt.size(), xmlExt.size(), xmlExt) == 0) {
    mechName.erase(mechName.size() - xmlExt.size());
  }

  std::string initPath;
  if (d_init) {
    initPath = d_init->describe();
  } else if (!d_regions.empty()) {
    initPath = std::to_string(d_regions.size()) +
               " geom_object region(s) + uniform background (Y_init)";
  } else {
    initPath = "uniform background only (Y_init)";
  }

  const int w = 17;  // label column width
  std::ostringstream msg;
  msg << "gasCombustion: model initialized\n"
      << "  " << std::left << std::setw(w) << "mechanism:" << mechName << "\n"
      << "  " << std::left << std::setw(w)
      << ("species (" + std::to_string(d_nAll) + "):");
  for (int k = 0; k < d_nAll; k++) {
    msg << d_mech.name(k);
    if (k == d_closure)  { msg << "*"; }
    if (k != d_nAll - 1) { msg << ", "; }
  }
  msg << "  (* = closure species)\n"
      << "  " << std::left << std::setw(w) << "units:"
      << "length=" << d_lenUnit << ", mass=" << d_massUnit
      << ", time=" << d_timeUnit << ", temperature=" << d_tempUnit << "\n"
      << "  " << std::left << std::setw(w) << "initialization:" << initPath;
  proc0cout << msg.str() << std::endl;
}

//------------------------------------------------------------------
// Initialization
//------------------------------------------------------------------
void gasCombustion::scheduleInitialize(SchedulerP   & sched,
                                       const LevelP & level)
{
  printSchedule( level, dout_models_gasComb, " gasCombustion::scheduleInitialize" );

  Task* t = scinew Task("gasCombustion::initialize",
                        this, &gasCombustion::initialize);

  for (auto* lbl : d_Y_labels) {
    t->computesVar(lbl);
  }
  // Needed by the stable-timestep task, which also runs in the initialization graph
  for (auto* lbl : d_diffCoef_labels) {
    t->computesVar(lbl);
  }

  if (d_init) {
    MaterialSubset* press_matl = scinew MaterialSubset();
    press_matl->add(0);
    press_matl->addReference();

    t->requiresVar(Task::NewDW, Ilb->vol_frac_CCLabel, d_gn, 0);
    t->modifiesVar(Ilb->temp_CCLabel);
    t->modifiesVar(Ilb->vel_CCLabel);
    t->modifiesVar(Ilb->rho_micro_CCLabel);
    t->modifiesVar(Ilb->rho_CCLabel);
    t->modifiesVar(Ilb->sp_vol_CCLabel);
    t->modifiesVar(Ilb->speedSound_CCLabel);
    t->computesVar(Ilb->press_equil_CCLabel, press_matl);

    press_matl->removeReference();
  } else {
    t->requiresVar(Task::NewDW, Ilb->temp_CCLabel, d_gn, 0);
    t->requiresVar(Task::NewDW, Ilb->rho_CCLabel,  d_gn, 0);
    if (m_materialManager->getNumMatls() > 1) {
      t->requiresVar(Task::NewDW, Ilb->vol_frac_CCLabel, d_gn, 0);   // skip diffCoef in trace cells
    }
  }
  t->modifiesVar(Ilb->specific_heatLabel);
  t->modifiesVar(Ilb->gammaLabel);

  sched->addTask(t, level->eachPatch(), d_matl_set);
}

//______________________________________________________________________
//
void gasCombustion::initialize(const ProcessorGroup *,
                               const PatchSubset    * patches,
                               const MaterialSubset * matls,
                               DataWarehouse        *,
                               DataWarehouse        * new_dw)
{
  const std::vector<double>& Ri = d_mech.Ri();

  for (int p = 0; p < patches->size(); p++) {
    const Patch* patch = patches->get(p);

    printTask( patches, patch, dout_models_gasComb, " gasCombustion::initialize" );

    for (int m = 0; m < matls->size(); m++) {
      int indx = matls->get(m);

      std::vector<CCVariable<double>> Y(d_nTracked);

      for (int k = 0; k < d_nTracked; k++) {
        new_dw->allocateAndPut(Y[k], d_Y_labels[k], indx, patch);
        Y[k].initialize(d_Yinit_bg[k]);
      }

      // per-cell workspace (reused; no per-cell allocation)
      std::vector<double> Yall(d_nAll);
      std::vector<double> cpS, Dk;
      ReactionMech::Workspace w;

      // Diffusion coefficients for the initial stable timestep; left at 0
      // in trace cells and when diffusion is off (as in modifyThermoTransportProperties)
      const bool multiMatl = (m_materialManager->getNumMatls() > 1);
      std::vector<CCVariable<double>> diffCoef(d_nAll);
      for (int k = 0; k < d_nAll; k++) {
        new_dw->allocateAndPut(diffCoef[k], d_diffCoef_labels[k], indx, patch);
        diffCoef[k].initialize(0.0);
      }

      if (d_init) {
        gcInitState state;
        state.Y.resize(d_nTracked);

        constCCVariable<double> vol_frac;
        new_dw->get(vol_frac, Ilb->vol_frac_CCLabel, indx, patch, d_gn, 0);
        // ICE::actuallyInitialize recomputes vol_frac = rho_CC*sp_vol, which floors it
        // at tiny_rho rather than 0, so the tolerance can never go below that floor.
        const double tinyRho  = dynamic_cast<ICEMaterial*>(d_matl)->getTinyRho();
        const double solidTol = std::max(d_init->solidVolFrac(), 2.0 * tinyRho);

        CCVariable<double> temp_CC, rho_micro, rho_CC, sp_vol, speedSound, press_eq;
        CCVariable<Vector> vel_CC;
        new_dw->getModifiable(temp_CC,    Ilb->temp_CCLabel,        indx, patch);
        new_dw->getModifiable(vel_CC,     Ilb->vel_CCLabel,         indx, patch);
        new_dw->getModifiable(rho_micro,  Ilb->rho_micro_CCLabel,   indx, patch);
        new_dw->getModifiable(rho_CC,     Ilb->rho_CCLabel,         indx, patch);
        new_dw->getModifiable(sp_vol,     Ilb->sp_vol_CCLabel,      indx, patch);
        new_dw->getModifiable(speedSound, Ilb->speedSound_CCLabel,  indx, patch);
        new_dw->allocateAndPut(press_eq,  Ilb->press_equil_CCLabel, 0,    patch);

        CCVariable<double> cv, gamma_cc;
        new_dw->getModifiable(cv,       Ilb->specific_heatLabel, indx, patch);
        new_dw->getModifiable(gamma_cc, Ilb->gammaLabel,         indx, patch);

        for (CellIterator iter(patch->getExtraCellIterator()); !iter.done(); ++iter) {
          IntVector c = *iter;

          // Cells with no gas (vol_frac = 0, e.g. inside an MPM solid) keep the
          // T, vel and rho_micro that ICE set there and the background Y_init.
          double volFrac   = std::min(vol_frac[c], 1.0);
          bool   solidCell = (volFrac <= solidTol);

          // Gas cells inside a <geom_object> region take that region's Y and keep
          // the T, vel and rho_micro ICE set there. The profile is not applied.
          bool  inRegion = false;
          Point pt       = patch->cellPosition(c);
          for (auto* r : d_regions) {
            if (r->piece->inside(pt)) {
              inRegion = true;
              for (int k = 0; k < d_nTracked; k++) {
                Y[k][c] = r->Yinit[k];
              }
            }
          }
          bool useProfile = (!solidCell && !inRegion);

          // Gas state from the initialization method
          if (useProfile) {
            d_init->sample(pt, state);
          }

          double T        = useProfile ? state.T   : temp_CC[c];
          double rho_val  = useProfile ? state.rho : rho_micro[c];

          if (useProfile) {
            for (int k = 0; k < d_nTracked; k++) {
              Y[k][c] = state.Y[k];
            }

            temp_CC[c] = T;
            vel_CC[c]  = state.vel;
          }

          double Ysum = 0.0;
          for (int j = 0; j < d_nTracked; j++) {
            int idx   = d_mech.trackedToAll(j);
            Yall[idx] = Y[j][c];
            Ysum     += Y[j][c];
          }
          Yall[d_closure] = 1.0 - Ysum;

          // Mechanism math in SI; the DW fields keep the user's units
          double T_SI   = d_tempConv * T;
          double rho_SI = d_rhoConv  * rho_val;

          double cp_mix = 0.0, R_mix = 0.0;
          d_mech.cpSpecificHeat(T_SI, cpS);
          for (int j = 0; j < d_nAll; j++) {
            cp_mix += Yall[j] * Ri[j] * cpS[j];
            R_mix  += Yall[j] * Ri[j];
          }
          double cv_tmp   = cp_mix - R_mix;
          cv[c]           = cv_tmp / d_cvConv;
          gamma_cc[c]     = cp_mix / cv_tmp;
          double pres_eos = rho_SI * R_mix * T_SI;      // enforce P = ρRT consistency [Pa]
          rho_micro[c]    = rho_val;
          if (useProfile) {
            rho_CC[c]     = rho_val * volFrac;   // macroscopic density = rho_micro * vol_frac
          }
          sp_vol[c]       = 1.0 / rho_val;
          press_eq[c]     = pres_eos / d_pressConv;
          speedSound[c]   = std::sqrt(gamma_cc[c] * pres_eos / rho_SI) / d_velConv;

          if (d_doDiffusion && (!multiMatl || volFrac >= traceVolFrac)) {
            computeCellDiffCoefs(c, T_SI, d_rhoConv * rho_CC[c], Yall, w, Dk, diffCoef);
          }
        }

      } else {
        for (CellIterator iter(patch->getCellIterator()); !iter.done(); iter++) {
          Point pt = patch->cellPosition(*iter);
          for (auto* r : d_regions) {
            if (r->piece->inside(pt)) {
              for (int k = 0; k < d_nTracked; k++) {
                Y[k][*iter] = r->Yinit[k];
              }
            }
          }
        }

        // Correct cv and gamma from mixture species for the first timestep.
        constCCVariable<double> temp_CC, rho_CC, vol_frac;
        new_dw->get(temp_CC, Ilb->temp_CCLabel, indx, patch, d_gn, 0);
        new_dw->get(rho_CC,  Ilb->rho_CCLabel,  indx, patch, d_gn, 0);
        if (multiMatl) {
          new_dw->get(vol_frac, Ilb->vol_frac_CCLabel, indx, patch, d_gn, 0);
        }

        CCVariable<double> cv, gamma_cc;
        new_dw->getModifiable(cv,       Ilb->specific_heatLabel, indx, patch);
        new_dw->getModifiable(gamma_cc, Ilb->gammaLabel,         indx, patch);

        for (CellIterator iter(patch->getExtraCellIterator()); !iter.done(); ++iter) {
          IntVector c = *iter;
          double T = d_tempConv * temp_CC[c];   // [K]

          double Ysum = 0.0;
          for (int j = 0; j < d_nTracked; j++) {
            int idx   = d_mech.trackedToAll(j);
            Yall[idx] = Y[j][c];
            Ysum     += Y[j][c];
          }
          Yall[d_closure] = 1.0 - Ysum;

          double cp_mix = 0.0, R_mix = 0.0;
          d_mech.cpSpecificHeat(T, cpS);
          for (int j = 0; j < d_nAll; j++) {
            cp_mix += Yall[j] * Ri[j] * cpS[j];
            R_mix  += Yall[j] * Ri[j];
          }
          double cv_tmp = cp_mix - R_mix;
          cv[c]         = cv_tmp / d_cvConv;
          gamma_cc[c]   = cp_mix / cv_tmp;

          if (d_doDiffusion && (!multiMatl || vol_frac[c] >= traceVolFrac)) {
            computeCellDiffCoefs(c, T, d_rhoConv * rho_CC[c], Yall, w, Dk, diffCoef);
          }
        }
      }
    }
  }
}

//------------------------------------------------------------------
//  Source terms
//------------------------------------------------------------------
void gasCombustion::scheduleComputeModelSources(SchedulerP   & sched,
                                                const LevelP & level)
{
  printSchedule( level, dout_models_gasComb, " gasCombustion::scheduleComputeModelSources" );

  Task* t = scinew Task("gasCombustion::computeModelSources",
                        this, &gasCombustion::computeModelSources);

  Ghost::GhostType gac = Ghost::AroundCells;

  t->requiresVar(Task::OldDW, Ilb->delTLabel);
  t->requiresVar(Task::OldDW, Ilb->temp_CCLabel, gac, 1);
  t->requiresVar(Task::OldDW, Ilb->rho_CCLabel,  gac, 1);
  if( m_materialManager->getNumMatls() > 1 ){
    t->requiresVar(Task::NewDW, Ilb->vol_frac_CCLabel, gac, 1);   // diffusion face weights
  }

  t->modifiesVar(Ilb->modelEng_srcLabel);
  for (int k = 0; k < d_nTracked; k++) {
    t->requiresVar(Task::OldDW, d_Y_labels[k], gac, 1);
    t->modifiesVar(d_Y_src_labels[k]);
  }

  t->computesVar(d_dtChem_label);
  t->computesVar(d_dtChemLimiter_label);
  t->computesVar(d_HRR_label);

  sched->addTask(t, level->eachPatch(), d_matl_set);
}

//______________________________________________________________________
//
// Constant-volume chemistry RHS at state (T, Y): wraps the mechanism's
// rate/thermo evaluators.  res doubles as reusable scratch.
void gasCombustion::chemStep(double T,
                             const std::vector<double>& Y,
                             double rho_kg,
                             double cellVol,
                             ChemStepResult& res)
{
  const std::vector<double>& Ri = d_mech.Ri();
  const std::vector<double>& Mw = d_mech.Mw();

  // Mixture Specific Heat
  d_mech.cpSpecificHeat(T, res.cp);

  double cp   = 0.0;
  double Rmix = 0.0;
  for (int j = 0; j < d_nAll; j++) {
    cp   += Y[j] * Ri[j] * res.cp[j];
    Rmix += Y[j] * Ri[j];
  }
  double cvTemp = cp - Rmix;

  // Molar Concentrations (mol / cm^3)
  res.conc.resize(d_nAll);
  for (int j = 0; j < d_nAll; j++) {
    res.conc[j] = 1e-3 * rho_kg * Y[j] / Mw[j];
  }

  // Reaction rates and mass sources
  d_mech.globalRates(T, res.conc, res.w, res.q);
  d_mech.massSource(res.q, res.w, res.S);

  res.rhsMass.resize(d_nTracked);
  for (int j = 0; j < d_nTracked; j++) {
    res.rhsMass[j] = res.S[j] / rho_kg;
  }

  double qdot   = d_mech.heatRelease(res.q, T, res.w);
  res.rhsEnergy = qdot / (rho_kg * cvTemp); 
  res.engSrc    = qdot * cellVol;
}

//______________________________________________________________________
//
// subcycleChemisty. Integrates from the begining to the end of the advective
// timestep. Used in computeModelSources to find the species mass fraction
// sources and internal energy source
//
void gasCombustion::subcycleChemistry(const double Tstart,
                                      const std::vector<double>& Ystart,
                                      const double rho_kg,
                                      const double cellVol,
                                      const double dtSI,
                                      const IntVector& c,
                                      subcycleResult& res)

{
  d_integrator->subcycleChemistry(*this, Tstart, Ystart, rho_kg, cellVol, dtSI, c, res);
}
// heunIntegrator uses the 2nd order explicit Heuns method to subcycle the chemistry
void gasCombustion::heunIntegrator::subcycleChemistry(gasCombustion& model,
                                                      const double Tstart,
                                                      const std::vector<double>& Ystart,
                                                      const double rho_kg,
                                                      const double cellVol,
                                                      const double dtSI,
                                                      const IntVector& c,
                                                      subcycleResult& res) const
{
  // ------------------------------------------------------------
  // Constant-Volume ODE Integration t -> t + dt_advection using Heun's Method
  // ------------------------------------------------------------
  res.T = Tstart;
  res.Y = Ystart;
  res.engSrc = 0.0;
  res.massSrc.assign(model.d_nTracked, 0.0);
  res.dtChemMin   = dtSI;
  res.iworstAtMin = -1;

  // short names for the reusable scratch
  ChemStepResult& result1 = res.result1;
  ChemStepResult& result2 = res.result2;
  std::vector<double>& Yorig = res.Yorig;
  std::vector<double>& Ypred = res.Ypred;
  std::vector<double>& Yheun = res.Yheun;
  Ypred = Ystart;
  Yheun = Ystart;

  double dtChem = dtSI;
  double t      = 0.0;
  double Torig;
  double Tpred;              // 1st-order Euler predictor (embedded error estimate)
  double Theun;              // 2nd-order Heun solution
  double Ysum;

  double errNorm     = 1.0;   // weighted-RMS error over full state (normalized: accept if <= 1)
  int    iworst      = -1;    // variable limiting the current trial (all-species index, or nAll = T)

  if (model.d_doChemistry) while (t < dtSI){

    // Change timestep if needed to end exactly at dt_advection
    if ((t + dtChem) > dtSI){
      dtChem = dtSI - t;
      if (dtChem <= 1e-15) break;  // avoid machine-precision steps at end of interval
    }

    Torig = res.T;
    Yorig = res.Y;
    bool accepted = false;

    // Evaluate RHS once per outer step -- reused on every trial step size
    model.chemStep(Torig, Yorig, rho_kg, cellVol, result1);

    while (!accepted && dtChem > 1e-15){
      // Heun-Euler embedded pair (RK2(1)):
      //   predictor  y* = y0 + dt*k1            (1st order, error estimate)
      //   corrector  y1 = y0 + dt/2*(k1 + k2)   (2nd order, carried solution)
      // with k2 = f(y*). Same two RHS evals per trial as step doubling.

      // Euler predictor (full dtChem, reuses result1 on every retry)
      Ysum = 0.0;
      for (int j = 0; j < model.d_nAll; j++){
        if (j == model.d_closure) continue;
        int k = model.d_mech.allToTracked(j);
        Ypred[j] = Yorig[j] + result1.rhsMass[k] * dtChem;
        Ysum += Ypred[j];
      }
      Ypred[model.d_closure] = 1.0 - Ysum;
      Tpred = Torig + dtChem * result1.rhsEnergy;

      // Heun corrector: second RHS eval at the predictor state
      model.chemStep(Tpred, Ypred, rho_kg, cellVol, result2);
      Ysum = 0.0;
      for (int j = 0; j < model.d_nAll; j++){
        if (j == model.d_closure) continue;
        int k = model.d_mech.allToTracked(j);
        Yheun[j] = Yorig[j] + 0.5 * dtChem * (result1.rhsMass[k] + result2.rhsMass[k]);
        Ysum += Yheun[j];
      }
      Yheun[model.d_closure] = 1.0 - Ysum;
      Theun = Torig + 0.5 * dtChem * (result1.rhsEnergy + result2.rhsEnergy);

      // ----------------------------------------------------------
      // Weighted-RMS error over the WHOLE integrated state.
      // Embedded estimate: e = y_heun - y_pred = dt/2*(k2 - k1), the local
      // error of the 1st-order (Euler) member; the 2nd-order Heun solution
      // is what gets carried (local extrapolation).
      // Per-variable scale sc = rtol*|y| + atol: the atol floor stops a trace
      // radical near zero from blowing up the relative error and forcing
      // spurious rejections, while still watching every species.
      // ----------------------------------------------------------
      errNorm = 0.0;
      double worst = 0.0;
      iworst = -1;
      int nNorm = 0;
      for (int j = 0; j < model.d_nAll; j++){
        if (j == model.d_closure) continue;          // closure species: set by difference, not integrated
        double e  = Yheun[j] - Ypred[j];
        double sc = model.d_rtol * std::abs(Yheun[j]) + model.d_atol_Y;
        double r  = e / sc;
        errNorm  += r * r;
        if (std::abs(r) > worst){ worst = std::abs(r); iworst = j; }
        nNorm++;
      }
      {                                        // temperature term, separate Kelvin floor
        double e  = Theun - Tpred;
        double sc = model.d_rtol * std::abs(Theun) + model.d_atol_T;
        double r  = e / sc;
        errNorm  += r * r;
        if (std::abs(r) > worst){ worst = std::abs(r); iworst = model.d_nAll; } // nAll flags T
        nNorm++;
      }
      errNorm = std::sqrt(errNorm / nNorm);
      // Stricter per-component guarantee instead of RMS: replace line above with  errNorm = worst;

      // h_new = safety * h * errNorm^(-1/(p+1)); estimate is for the
      // 1st-order member, so p=1 -> exponent -1/2
      double fac = model.d_safety * std::pow(std::max(errNorm, 1e-300), -0.5);
      fac        = std::min(model.d_max_grow, std::max(model.d_max_shrink, fac));

      if (errNorm <= 1.0){ // accept Heun solution
        for (int j = 0; j < model.d_nTracked; j++){
          res.massSrc[j] += 0.5 * dtChem * (result1.rhsMass[j] + result2.rhsMass[j]);
        }
        res.Y       = Yheun;
        res.engSrc += 0.5 * dtChem * (result1.engSrc + result2.engSrc);
        res.T       = Theun;
        if (dtChem < res.dtChemMin){ res.dtChemMin = dtChem; res.iworstAtMin = iworst; }
        t          += dtChem;
        dtChem     *= fac;
        accepted    = true;
      } else { // reject: shrink and retry from the same start state (result1 still valid)
        dtChem     *= fac;
      }
    } // adaptive time stepping

    // Throw error if never converges
    if (!accepted){
      std::ostringstream warn;
      warn << "Chemistry integration never converged! At cell " << c;
      throw InvalidValue(warn.str(), __FILE__, __LINE__);
    }
  } // dt_advection time integration
}

//______________________________________________________________________
// Load the per-mechanism analytical Jacobian library written by mech2jac.py.
// dlopen is used directly (not Core/Util/soloader) so the path resolves
// relative to the run directory like mechanismFile, and RTLD_LOCAL keeps
// the generated uintahJac_* symbols out of the global namespace.
gasCombustion::expRB32Integrator::expRB32Integrator(const std::string& libPath,
                                                    const ReactionMech& mech)
  : d_libPath(libPath)
{
  // A bare file name would make dlopen search LD_LIBRARY_PATH instead of cwd
  std::string path = (libPath.find('/') == std::string::npos) ? "./" + libPath : libPath;

  d_lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!d_lib) {
    throw ProblemSetupException("gasCombustion: could not load jacobianLibrary '" + libPath +
                                "': " + dlerror() +
                                "\nGenerate it with StandAlone/inputs/SPICE/RX_MODELS/mech2jac.py",
                                __FILE__, __LINE__);
  }

  auto symbol = [&](const char* name) {
    void* s = dlsym(d_lib, name);
    if (!s) {
      dlclose(d_lib);
      d_lib = nullptr;
      throw ProblemSetupException("gasCombustion: jacobianLibrary '" + libPath +
                                  "' has no symbol " + name +
                                  " (not a mech2jac.py library?)", __FILE__, __LINE__);
    }
    return s;
  };

  auto nAllFn    = reinterpret_cast<int (*)()>(symbol("uintahJac_nAll"));
  auto closureFn = reinterpret_cast<int (*)()>(symbol("uintahJac_closure"));
  auto nameFn    = reinterpret_cast<const char* (*)(int)>(symbol("uintahJac_speciesName"));
  d_jacEval      = reinterpret_cast<JacEvalFn>(symbol("uintahJac_eval"));

  // Bulletproofing: the library must be generated from this mechanism with
  // this closure species, or J is the derivative of a different system
  std::ostringstream err;
  if (nAllFn() != mech.nAll()) {
    err << "  species count: library " << nAllFn() << ", mechanism " << mech.nAll() << "\n";
  } else {
    for (int k = 0; k < mech.nAll(); k++) {
      if (mech.name(k) != nameFn(k)) {
        err << "  species " << k << ": library " << nameFn(k)
            << ", mechanism " << mech.name(k) << "\n";
      }
    }
    if (closureFn() != mech.closureIndex()) {
      err << "  closure species: library " << nameFn(closureFn())
          << ", mechanism " << mech.name(mech.closureIndex()) << "\n";
    }
  }
  if (!err.str().empty()) {
    dlclose(d_lib);
    d_lib = nullptr;
    throw ProblemSetupException("gasCombustion: jacobianLibrary '" + libPath +
                                "' does not match the mechanism:\n" + err.str() +
                                "Regenerate it with mech2jac.py (same mechanism file and --closure)",
                                __FILE__, __LINE__);
  }
}

gasCombustion::expRB32Integrator::~expRB32Integrator()
{
  if (d_lib) {
    dlclose(d_lib);
  }
}

// J = df/du at (T, Y) for u = [T, Y_tracked] at fixed rho.  The library is
// stateless (static const tables, stack locals), so this is thread-safe.
void gasCombustion::expRB32Integrator::evaluateJacobian(double T,
                                                        const std::vector<double>& Y,
                                                        double rho,
                                                        std::vector<double>& fJac,
                                                        std::vector<double>& J) const
{
  d_jacEval(T, Y.data(), rho, fJac.data(), J.data());
}

// The library re-implements chemStep's RHS so that J is its exact derivative.
// Confirm once per process that the two RHS agree; a mismatch means the
// library is stale or mech2jac.py has drifted from gasCombustionMechanism.cc.
void gasCombustion::expRB32Integrator::checkLibraryRHS(const gasCombustion& model,
                                                       const ChemStepResult& result,
                                                       const std::vector<double>& fJac,
                                                       const IntVector& c) const
{
  const int N = model.d_nTracked + 1;

  double scale = std::abs(result.rhsEnergy);
  for (int j = 0; j < model.d_nTracked; j++) {
    scale = std::max(scale, std::abs(result.rhsMass[j]));
  }

  // Per-row relative tolerance with a floor tied to the largest row, so
  // near-equilibrium rows (fwd - rev cancellation) don't trip it on roundoff
  std::ostringstream err;
  err << std::setprecision(17);
  for (int i = 0; i < N; i++) {
    double ref  = (i == 0) ? result.rhsEnergy : result.rhsMass[i-1];
    double diff = std::abs(fJac[i] - ref);
    double tol  = 1e-8 * std::max(std::abs(ref), 1e-6 * scale) + 1e-300;
    if (diff > tol) {
      std::string var = (i == 0) ? std::string("T")
                                 : model.d_mech.name(model.d_mech.trackedToAll(i-1));
      err << "  d" << var << "/dt: chemStep " << ref << ", library " << fJac[i] << "\n";
    }
  }
  if (!err.str().empty()) {
    std::ostringstream warn;
    warn << "gasCombustion: jacobianLibrary '" << d_libPath << "' RHS disagrees with chemStep "
         << "at cell " << c << ":\n" << err.str()
         << "Regenerate the library with mech2jac.py";
    throw InvalidValue(warn.str(), __FILE__, __LINE__);
  }
}

// True if any species (closure included) is below -negativeY_tol, the same
// threshold computeStableTimeStep uses to reject a timestep
bool gasCombustion::expRB32Integrator::hasNegativeY(const gasCombustion& model,
                                                    const std::vector<double>& Y) const
{
  for (int j = 0; j < model.d_nAll; j++){
    if (Y[j] < -model.d_negYTol){
      return true;
    }
  }
  return false;
}

// The exponential Rosenbrock 32 method (exprb32, Hochbruck-Ostermann-Schweitzer).
// Embedded pair for adaptive timestep control:
//   predictor  y* = y0 + h phi1(hJ) f(y0)            (2nd order, exponential Rosenbrock-Euler)
//   corrector  y1 = y* + 2h phi3(hJ) D_n             (3rd order, carried solution)
// with D_n = f(y*) - f(y0) - J (y* - y0) and J = df/dy evaluated at y0.
void gasCombustion::expRB32Integrator::subcycleChemistry(gasCombustion& model,
                                                      const double Tstart,
                                                      const std::vector<double>& Ystart,
                                                      const double rho_kg,
                                                      const double cellVol,
                                                      const double dtSI,
                                                      const IntVector& c,
                                                      subcycleResult& res) const
{
  // ------------------------------------------------------------
  // Constant-Volume ODE Integration t -> t + dt_advection using exprb32
  // ------------------------------------------------------------
  res.T = Tstart;
  res.Y = Ystart;
  res.engSrc = 0.0;
  res.massSrc.assign(model.d_nTracked, 0.0);
  res.dtChemMin   = dtSI;
  res.iworstAtMin = -1;

  // State size: temperature + tracked species. J, phi1, phi3 are N x N with
  // row/column 0 = T and row/column i >= 1 = tracked species i-1.
  // Y is ALL-species ordered: map tracked -> all with trackedToAll().
  const int N = model.d_nTracked + 1;

  // short names for the reusable scratch
  ChemStepResult& result1 = res.result1;
  ChemStepResult& result2 = res.result2;
  std::vector<double>& Yorig = res.Yorig;
  std::vector<double>& Ypred = res.Ypred;
  std::vector<double>& Ynew  = res.Yheun;   // reuses the Heun scratch slot for the 3rd-order solution
  Ypred = Ystart;
  Ynew  = Ystart;

  std::vector<double>& du    = res.du;     // predictor increment y* - y0, packed [T, tracked]
  std::vector<double>& Dn_Y  = res.DnY;    // species part of the nonlinear remainder D_n
  std::vector<double>& fJac  = res.fJac;   // library RHS (for the one-time chemStep check)
  std::vector<double>& J     = res.J;      // flat row-major N x N
  std::vector<double>& stepJ = res.stepJ;
  std::vector<double>& phi1  = res.phi1;
  std::vector<double>& phi3  = res.phi3;
  du.resize(N);
  Dn_Y.resize(N-1);
  fJac.resize(N);
  J.resize(N*N);
  stepJ.resize(N*N);
  phi1.resize(N*N);
  phi3.resize(N*N);

  double dtChem = dtSI;
  double t      = 0.0;
  double Torig;
  double Tpred;              // 2nd-order exponential Euler predictor (embedded error estimate)
  double Tnew;               // 3rd-order exprb32 solution
  double Dn_temp;            // temperature part of D_n
  double Ysum;
  double f;

  double errNorm     = 1.0;   // weighted-RMS error over full state (normalized: accept if <= 1)
  int    iworst      = -1;    // variable limiting the current trial (all-species index, or nAll = T)

  if (model.d_doChemistry) while (t < dtSI){

    // Change timestep if needed to end exactly at dt_advection
    if ((t + dtChem) > dtSI){
      dtChem = dtSI - t;
      if (dtChem <= 1e-15) break;  // avoid machine-precision steps at end of interval
    }

    Torig = res.T;
    Yorig = res.Y;
    bool accepted = false;

    // Rates and Jacobian depend only on the start state -- evaluate once per
    // outer step and reuse on every trial step size
    model.chemStep(Torig, Yorig, rho_kg, cellVol, result1);
    evaluateJacobian(Torig, Yorig, rho_kg, fJac, J);
    if (!d_rhsChecked.exchange(true)){
      checkLibraryRHS(model, result1, fJac, c);
    }

    while (!accepted && dtChem > 1e-15){

      // phi functions depend on h*J, so they must be rebuilt for every trial dtChem
      for (int n = 0; n < N*N; n++){
        stepJ[n] = dtChem * J[n];
      }
      // phi1(hJ), phi3(hJ): scaling + modified squaring (gasCombustionPhi.h)
      evaluatePhi13(stepJ, N, phi1, phi3, res.phiWs);

      // Predictor Step y* = y + dt * phi1(h Jn) fn
      // Row 0 (temperature): Tpred = T + dt * sum_k phi1(0,k) * f_k
      Tpred = Torig;
      for (int k = 0; k < N; k++){
        if (k == 0){
          f = result1.rhsEnergy;
        } else {
          f = result1.rhsMass[k-1];
        }
        Tpred += dtChem * (phi1[k] * f);
      }

      // Rows 1..N-1 (tracked species i-1): Ypred_i = Y_i + dt * sum_k phi1(i,k) * f_k
      Ypred = Yorig;
      Ysum  = 0.0;
      for (int i = 1; i < N; i++){
        int a = model.d_mech.trackedToAll(i-1);
        for (int k = 0; k < N; k++){
          if (k == 0){
            f = result1.rhsEnergy;
          } else {
            f = result1.rhsMass[k-1];
          }
          Ypred[a] += dtChem * (phi1[i*N + k] * f);
        }
        Ysum += Ypred[a];
      }
      Ypred[model.d_closure] = 1.0 - Ysum;

      // Positivity: exponential integrators do not preserve Y >= 0. A negative
      // predictor would feed negative concentrations into chemStep (nonphysical
      // rates, NaN for non-integer orders), so shrink and retry before evaluating it.
      if (hasNegativeY(model, Ypred)){
        dtChem *= model.d_max_shrink;
        continue;
      }

      // Evaulate rates at predictor
      model.chemStep(Tpred, Ypred, rho_kg, cellVol, result2);

      // Predictor increment du = y* - y, packed [T, tracked]
      du[0] = Tpred - Torig;
      for (int i = 1; i < N; i++){
        int a = model.d_mech.trackedToAll(i-1);
        du[i] = Ypred[a] - Yorig[a];
      }

      // nonlinear remainder D_n = f(y*) - f(y) - J(y* - y)
      Dn_temp = result2.rhsEnergy - result1.rhsEnergy;
      for (int k = 0; k < N; k++) {
        Dn_temp -= J[k] * du[k];
      }

      for (int j = 0; j < N-1; j++){
        Dn_Y[j] = result2.rhsMass[j] - result1.rhsMass[j];
        for (int k = 0; k < N; k++){
          Dn_Y[j] -= J[(j+1)*N + k] * du[k];
        }
      }

      // Final update y_n+1 = y* + 2 dt * phi3(h Jn) Dn
      Tnew = Tpred;
      for (int k = 0; k < N; k++){
        if (k == 0){
          f = Dn_temp;
        } else {
          f = Dn_Y[k-1];
        }
        Tnew += 2 * dtChem * (phi3[k] * f);
      }

      Ynew = Ypred;
      Ysum = 0.0;
      for (int i = 1; i < N; i++){
        int a = model.d_mech.trackedToAll(i-1);
        for (int k = 0; k < N; k++){
          if (k == 0){
            f = Dn_temp;
          } else {
            f = Dn_Y[k-1];
          }
          Ynew[a] += 2 * dtChem * (phi3[i*N + k] * f);
        }
        Ysum += Ynew[a];
      }
      Ynew[model.d_closure] = 1.0 - Ysum;

      // Positivity of the carried solution: reject locally rather than relying on
      // the global recompute in computeStableTimeStep, which shrinks delT for the
      // whole domain and does not directly control dtChem
      if (hasNegativeY(model, Ynew)){
        dtChem *= model.d_max_shrink;
        continue;
      }

      // ----------------------------------------------------------
      // Weighted-RMS error over the WHOLE integrated state.
      // Embedded estimate: e = y_new - y* = 2h phi3(hJ) D_n, the local
      // error of the 2nd-order (exponential Euler) member; the 3rd-order
      // exprb32 solution is what gets carried (local extrapolation).
      // Same per-variable scale sc = rtol*|y| + atol as the Heun integrator.
      // ----------------------------------------------------------
      errNorm = 0.0;
      double worst = 0.0;
      iworst = -1;
      int nNorm = 0;
      for (int j = 0; j < model.d_nAll; j++){
        if (j == model.d_closure) continue;          // closure species: set by difference, not integrated
        double e  = Ynew[j] - Ypred[j];
        double sc = model.d_rtol * std::abs(Ynew[j]) + model.d_atol_Y;
        double r  = e / sc;
        errNorm  += r * r;
        if (std::abs(r) > worst){ worst = std::abs(r); iworst = j; }
        nNorm++;
      }
      {                                        // temperature term, separate Kelvin floor
        double e  = Tnew - Tpred;
        double sc = model.d_rtol * std::abs(Tnew) + model.d_atol_T;
        double r  = e / sc;
        errNorm  += r * r;
        if (std::abs(r) > worst){ worst = std::abs(r); iworst = model.d_nAll; } // nAll flags T
        nNorm++;
      }
      errNorm = std::sqrt(errNorm / nNorm);

      // h_new = safety * h * errNorm^(-1/(p+1)); estimate is for the
      // 2nd-order member, so p=2 -> exponent -1/3
      double fac = model.d_safety * std::pow(std::max(errNorm, 1e-300), -1.0/3.0);
      fac        = std::min(model.d_max_grow, std::max(model.d_max_shrink, fac));

      if (errNorm <= 1.0){ // accept exprb32 solution
        // Mass source = actual change in carried Y (consistent with res.Y by construction)
        for (int j = 0; j < model.d_nTracked; j++){
          int a = model.d_mech.trackedToAll(j);
          res.massSrc[j] += Ynew[a] - Yorig[a];
        }
        // Energy released this step as the exact state-function difference of the
        // sensible energy at constant volume (same form the caller uses for the ICE
        // source), so per-step increments telescope to that total. A trapezoid of
        // q_dot is inaccurate over the large stiff steps this method takes.
        res.engSrc += rho_kg * cellVol *
                      ( model.d_mech.sensibleEnergy(Tnew, Ynew) - model.d_mech.sensibleEnergy(Torig, Yorig) );
        res.Y       = Ynew;
        res.T       = Tnew;
        if (dtChem < res.dtChemMin){ res.dtChemMin = dtChem; res.iworstAtMin = iworst; }
        t          += dtChem;
        dtChem     *= fac;
        accepted    = true;
      } else { // reject: shrink and retry from the same start state (result1 and J still valid)
        dtChem     *= fac;
      }
    } // adaptive time stepping

    // Throw error if never converges
    if (!accepted){
      std::ostringstream warn;
      warn << "Chemistry integration never converged! At cell " << c;
      throw InvalidValue(warn.str(), __FILE__, __LINE__);
    }
  } // dt_advection time integration
}


//______________________________________________________________________
//
void gasCombustion::computeModelSources(const ProcessorGroup  *,
                                        const PatchSubset     * patches,
                                        const MaterialSubset  * matls,
                                        DataWarehouse         * old_dw,
                                        DataWarehouse         * new_dw)
{
  delt_vartype dtAdv;
  old_dw->get(dtAdv, Ilb->delTLabel, getLevel(patches));

  // Chemistry integrates in SI seconds; dtAdv (and the DW) stay in user
  // units.  The 1e-15 step floors and rtol/atol are SI by definition.
  const double dtSI = d_timeConv * dtAdv;

  const std::vector<double>& Mw = d_mech.Mw();

  for (int p = 0; p < patches->size(); p++) { // loop over patches
    const Patch* patch = patches->get(p);

    printTask( patches, patch, dout_models_gasComb, " gasCombustion::computeModelSources" );

    Vector dx = patch->dCell();   // user length units
    double cellVol = (d_lenConv * dx.x()) * (d_lenConv * dx.y()) * (d_lenConv * dx.z()); // [m^3]

    //__________________________________
    //
    for (int m = 0; m < matls->size(); m++) { // loop over materials
      int indx = matls->get(m);

      CCVariable<double> eng_src;
      new_dw->getModifiable(eng_src, Ilb->modelEng_srcLabel, indx, patch);

      CCVariable<double> dtChem_cc;
      new_dw->allocateAndPut(dtChem_cc, d_dtChem_label, indx, patch);
      dtChem_cc.initialize(dtAdv);

      CCVariable<int> dtChemLimiter_cc;
      new_dw->allocateAndPut(dtChemLimiter_cc, d_dtChemLimiter_label, indx, patch);
      dtChemLimiter_cc.initialize(-1);

      CCVariable<double> hrr;
      new_dw->allocateAndPut(hrr, d_HRR_label, indx, patch);
      hrr.initialize(0.0);

      Ghost::GhostType gac = Ghost::AroundCells;
      std::vector<constCCVariable<double>> Yold(d_nTracked);
      std::vector<CCVariable<double>>      Ysrc(d_nTracked);

      for (int k = 0; k < d_nTracked; k++) {
        old_dw->get( Yold[k], d_Y_labels[k],       indx, patch, gac, 1);
        new_dw->getModifiable( Ysrc[k], d_Y_src_labels[k], indx, patch);
      }

      // Pull in Temperature and density from data warehouse
      constCCVariable<double> temp;
      constCCVariable<double> rho;

      old_dw->get( temp, Ilb->temp_CCLabel, indx, patch, gac, 1);
      old_dw->get( rho,  Ilb->rho_CCLabel,  indx, patch, gac, 1);

      //__________________________________
      // Per-cell state and integrator workspace, hoisted out of the
      // cell loop so vector assignments reuse capacity (no per-cell
      // heap traffic)
      std::vector<double> Y(d_nAll);
      subcycleResult result;

      //__________________________________
      //
      for (CellIterator iter(patch->getCellIterator()); !iter.done(); iter++) {

        IntVector c = *iter;

        if(c == d_debugCell){
          d_debug = true;
        }

        // ----------------------------------------------------
        // Step 1: Build cell state / Bulletproofing
        // ----------------------------------------------------

        // Current Properties for cell, converted to SI at the point of read
        double T      = d_tempConv * temp[c];   // [K]
        double rho_kg = d_rhoConv  * rho[c];    // [kg/m^3]

        //__________________________________
        // Bulletproofing: Density, Temperature, Nasa poly
        if (rho_kg <= 0.0) {
          std::ostringstream warn;
          warn << "gasCombustion: non-positive density rho=" << rho_kg << " kg/m^3 at cell " << c;
          throw InvalidValue(warn.str(), __FILE__, __LINE__);
        }

        
        if (T < d_Twarn_lo || T > d_Twarn_hi) {
            if (T < d_Thard_lo || T > d_Thard_hi) {
                std::ostringstream warn;
                warn << "gasCombustion: temperature T=" << T << " K at cell " << c
                     << " is outside the hard limits [" << d_Thard_lo << ", " << d_Thard_hi << "] K";
                throw InvalidValue(warn.str(), __FILE__, __LINE__);
            } else {
                std::ostringstream warn;
                warn << "gasCombustion WARNING: temperature T=" << T << " K at cell " << c
                     << " is outside the valid NASA-7 polynomial range ["
                     << d_Twarn_lo << ", " << d_Twarn_hi << "] K";
                proc0cout << warn.str() << std::endl;
            }
        }

        // Build the mass fraction array for all species
        double Ysum_build = 0.0;
        for (int j = 0; j < d_nTracked; j++){
          int idx = d_mech.trackedToAll(j);
          Y[idx] = Yold[j][c];
          Ysum_build += Yold[j][c];
        }
        Y[d_closure] = 1.0 - Ysum_build;

        //__________________________________
        // Bulletproofing: check mass fraction species vector
        for (int j = 0; j < d_nAll; j++) {
          if (Y[j] < -d_negYTol) {
            std::ostringstream warn;
            warn << "gasCombustion: negative mass fraction Y[" << j << "]=" << Y[j]
                 << " (" << d_mech.name(j) << ") at cell " << c;
            throw InvalidValue(warn.str(), __FILE__, __LINE__);
          }
        }

        double Ysum = std::accumulate(Y.begin(), Y.end(), 0.0);
        if (Ysum > 1.1 || Ysum < 0.0) {
          std::ostringstream warn;
          warn << "gasCombustion: mass fractions sum to " << Ysum << " at cell " << c
               << ", expected ~1.0";
          throw InvalidValue(warn.str(), __FILE__, __LINE__);
        }

        // ------------------------------------------------------------
        //  Step 2: Constant-Volume ODE Integration t -> t + dt_advection
        // ------------------------------------------------------------
        subcycleChemistry(T, Y, rho_kg, cellVol, dtSI, c, result);

        // ---------------------------------------------
        // Step 3: Write Source terms
        // ---------------------------------------------
        dtChem_cc[c]        = result.dtChemMin / d_timeConv; // back to user time units
        dtChemLimiter_cc[c] = result.iworstAtMin;

        for (int j = 0; j < d_nTracked; j++){
          Ysrc[j][c] += result.massSrc[j];         // []
        }

        // Chemistry energy source as an exact state-function difference of the
        // sensible energy over the constant-volume sub-integration:
        //   de_s = cv dT + sum_k e_s,k dY_k = -sum_k u_f,k(T0) dY_k
        // A path integral of q_dot dt only captures the cv dT part.  ICE adds
        // this to the e_s(T_old,Y_old) carrier, giving e_s(T,Y) exactly.
        eng_src[c] += rho_kg * cellVol *
                      ( d_mech.sensibleEnergy(result.T, result.Y) - d_mech.sensibleEnergy(T, Y) )
                      / d_engConv;                              // user energy units

        hrr[c]      = result.engSrc / (cellVol * dtSI) / d_hrrConv; // user W/m³
      }   // cell iterator

      if (d_doDiffusion) {
        double areaX = (d_lenConv * dx.y()) * (d_lenConv * dx.z()); // [m^2]
        double areaY = (d_lenConv * dx.x()) * (d_lenConv * dx.z());
        double areaZ = (d_lenConv * dx.x()) * (d_lenConv * dx.y());

        //__________________________________
        // Mole fraction gradients at faces via q_flux_allFaces with unit coefficient.
        // Gives -(X_k[R] - X_k[L])/dx at each face — no diffusivity baked in.
        // X_k[nAll]: cell-centered mole fractions; fill from Yold before this block.
        CCVariable<double> ones;
        CCVariable<double> invMwMix;
        new_dw->allocateTemporary(ones,     patch, Ghost::AroundCells, 1);
        new_dw->allocateTemporary(invMwMix, patch, Ghost::AroundCells, 1);
        ones.initialize(1.0);
        invMwMix.initialize(0.0);

        std::vector<CCVariable<double>>   X(d_nAll);       // mole fractions
        std::vector<CCVariable<double>>   Yall(d_nAll);    // mass fractions incl. closure
        std::vector<SFCXVariable<double>> gradX_X(d_nAll); // -(X[R]-X[L])/dx at X-faces
        std::vector<SFCYVariable<double>> gradX_Y(d_nAll); // -(X[T]-X[B])/dy at Y-faces
        std::vector<SFCZVariable<double>> gradX_Z(d_nAll); // -(X[F]-X[K])/dz at Z-faces

        std::vector<SFCXVariable<double>> jX(d_nAll);      // corrected mass flux j_k [kg/m^2/s], all-species index
        std::vector<SFCYVariable<double>> jY(d_nAll);
        std::vector<SFCZVariable<double>> jZ(d_nAll);
        SFCXVariable<double> phiX;                         // energy flux sum_k h_s,k * j_k [W/m^2]
        SFCYVariable<double> phiY;
        SFCZVariable<double> phiZ;

        for (int k = 0; k < d_nAll; k++) {
          new_dw->allocateTemporary(X[k],    patch, Ghost::AroundCells, 1);
          new_dw->allocateTemporary(Yall[k], patch, Ghost::AroundCells, 1);
          X[k].initialize(0.0);
          Yall[k].initialize(0.0);
        }
        for (int k = 0; k < d_nAll; k++) {
          new_dw->allocateTemporary(jX[k], patch, Ghost::AroundCells, 1);
          new_dw->allocateTemporary(jY[k], patch, Ghost::AroundCells, 1);
          new_dw->allocateTemporary(jZ[k], patch, Ghost::AroundCells, 1);
          jX[k].initialize(0.0);
          jY[k].initialize(0.0);
          jZ[k].initialize(0.0);
        }
        new_dw->allocateTemporary(phiX, patch, Ghost::AroundCells, 1); phiX.initialize(0.0);
        new_dw->allocateTemporary(phiY, patch, Ghost::AroundCells, 1); phiY.initialize(0.0);
        new_dw->allocateTemporary(phiZ, patch, Ghost::AroundCells, 1); phiZ.initialize(0.0);

        // ---- Assemble Mole Fraction and inverse average Molecular weight for each cell -----
        for (CellIterator iter = patch->getExtraCellIterator(1); !iter.done(); iter++){
          IntVector c = *iter;

          double Ysum = 0.0;
          for (int j = 0; j < d_nTracked; j++){
            int idx = d_mech.trackedToAll(j);
            Yall[idx][c] = Yold[j][c];
            Ysum        += Yold[j][c];
          }
          Yall[d_closure][c] = 1.0 - Ysum;

          double MwMix_temp = 0.0;
          for (int k = 0; k < d_nAll; k++){
            MwMix_temp += Yall[k][c] / Mw[k];
          }
          invMwMix[c] = MwMix_temp;

          for (int k = 0; k < d_nAll; k++){
            X[k][c] = Yall[k][c] / (MwMix_temp * Mw[k]);
          }
        }
        // ------ Compute mol fraction gradient -nabla X -------
        for (int k = 0; k < d_nAll; k++) {
          q_flux_allFaces(new_dw, patch, false, X[k], ones, ones,
                          gradX_X[k], gradX_Y[k], gradX_Z[k]);
        }

        //__________________________________
        // Face iterator limits — extend hi on patch boundary faces (noNeighborsHigh)
        IntVector offset = IntVector(1,1,1) - patch->noNeighborsHigh();

        IntVector lowX = patch->getSFCXIterator().begin();
        IntVector hiX  = patch->getSFCXIterator().end();
        hiX[0] += offset[0];

        IntVector lowY = patch->getSFCYIterator().begin();
        IntVector hiY  = patch->getSFCYIterator().end();
        hiY[1] += offset[1];

        IntVector lowZ = patch->getSFCZIterator().begin();
        IntVector hiZ  = patch->getSFCZIterator().end();
        hiZ[2] += offset[2];

        //__________________________________
        // Per-face workspace, hoisted (no per-face allocation)
        std::vector<double> Yface(d_nAll), jstar(d_nAll), DkFace;
        std::vector<double> hLeft, hRight;
        ReactionMech::Workspace wFace;

        //__________________________________
        //  Multi-material runs (MPMICE, or several ICE matls): weight each face
        //  flux the way ICE's own conduction operator does (ICE/Core/Diffusion.cc,
        //  use_vol_frac): harmonic mean over the face of vol_frac, and the
        //  material density rho_CC/vol_frac in the flux and in the diffusion
        //  coefficients.  A face with this material on one side only, e.g. gas
        //  against an MPM solid where the gas is a trace (vol_frac ~1e-12),
        //  then carries no diffusive flux.  Without the weight the full gas
        //  side flux lands in a cell holding ~1e-12 of the gas mass, and the
        //  cell averaged rho_CC ~1e-12 inflates the mixture averaged D by the
        //  same factor; its Y and e_s blow up and
        //  ReactionMech::temperatureFromSensibleEnergy fails.  With one
        //  material the weight is 1 and nothing changes.
        const bool multiMatl = ( m_materialManager->getNumMatls() > 1 );
        constCCVariable<double> vol_frac;
        if( multiMatl ){
          new_dw->get( vol_frac, Ilb->vol_frac_CCLabel, indx, patch, gac, 1 );
        }

        // returns the face density [kg/m^3]; weight = face vol_frac factor
        auto faceDensity = [&]( const IntVector& L, const IntVector& R, double& weight ){
          if( !multiMatl ){
            weight = 1.0;
            return d_rhoConv * 0.5*(rho[L] + rho[R]);
          }
          const double fL = vol_frac[L];
          const double fR = vol_frac[R];
          weight = 2.0*fL*fR/( fL + fR + 1.0e-100 );
          return d_rhoConv * 0.5*( rho[L]/fL + rho[R]/fR );
        };

        //__________________________________
        // X-face loop
        // f = face index = left boundary of cell (i,j,k); R shares index f, L is one step left
        for (CellIterator iter(lowX, hiX); !iter.done(); iter++) {
          IntVector f = *iter;
          IntVector L = f + IntVector(-1, 0, 0); // left  cell centre (i-1,j,k): CCVar[L]
          //                                        right cell centre (i,  j,k): CCVar[f]
          // face average of scalar q: 0.5*(q[L] + q[f])
          // gradX_X[k][f] = -(X[k][f] - X[k][L]) / dx.x()

          double wVF;
          double rhoFace      = faceDensity( L, f, wVF );         // [kg/m^3]
          double invMwMixFace = 0.5*(invMwMix[L] + invMwMix[f]);
          double Tface        = d_tempConv * 0.5*(temp[L] + temp[f]); // [K]

          for (int k = 0; k < d_nAll; k++) {
            Yface[k] = 0.5*(Yall[k][L] + Yall[k][f]);
          }

          d_mech.mixtureAvgDiffCoeffs(Tface, rhoFace, Yface, wFace, DkFace);

          double S = 0.0;
          for (int k = 0; k < d_nAll; k++) {
            // gradX is per user length (patch dx); /lenConv makes it per metre
            jstar[k] = wVF * rhoFace * DkFace[k] * Mw[k] * invMwMixFace * gradX_X[k][f] / d_lenConv;
            S += jstar[k]; // correction term
          }
          double sumJX = 0.0;
          for (int k = 0; k < d_nAll; k++) {
            jX[k][f] = jstar[k] - Yface[k] * S;
            sumJX += jX[k][f];
          }
          if (std::abs(sumJX) > 1e-12) {
            std::ostringstream warn;
            warn << "X-face mass flux not conserved at " << f << ": |sum(jX)| = " << std::abs(sumJX);
            throw InvalidValue(warn.str(), __FILE__, __LINE__);
          }
          d_mech.sensibleEnthalpyAllSpecies(d_tempConv * temp[L], hLeft);
          d_mech.sensibleEnthalpyAllSpecies(d_tempConv * temp[f], hRight);
          double tmp = 0.0;
          for (int k = 0; k < d_nAll; k++){
            tmp += jX[k][f] * 0.5 * (hLeft[k] + hRight[k]);
          }
          phiX[f] = tmp;
        }

        //__________________________________
        // Y-face loop
        // f = face index = bottom boundary of cell (i,j,k); R shares index f, L is one step below
        for (CellIterator iter(lowY, hiY); !iter.done(); iter++) {
          IntVector f = *iter;
          IntVector L = f + IntVector(0, -1, 0); // bottom cell centre (i,j-1,k): CCVar[L]
          //                                        top    cell centre (i,j,  k): CCVar[f]
          // face average of scalar q: 0.5*(q[L] + q[f])
          // gradX_Y[k][f] = -(X[k][f] - X[k][L]) / dx.y()

          double wVF;
          double rhoFace      = faceDensity( L, f, wVF );         // [kg/m^3]
          double invMwMixFace = 0.5*(invMwMix[L] + invMwMix[f]);
          double Tface        = d_tempConv * 0.5*(temp[L] + temp[f]); // [K]

          for (int k = 0; k < d_nAll; k++) {
            Yface[k] = 0.5*(Yall[k][L] + Yall[k][f]);
          }

          d_mech.mixtureAvgDiffCoeffs(Tface, rhoFace, Yface, wFace, DkFace);

          double S = 0.0;
          for (int k = 0; k < d_nAll; k++) {
            jstar[k] = wVF * rhoFace * DkFace[k] * Mw[k] * invMwMixFace * gradX_Y[k][f] / d_lenConv;
            S += jstar[k];
          }
          double sumJY = 0.0;
          for (int k = 0; k < d_nAll; k++) {
            jY[k][f] = jstar[k] - Yface[k] * S;
            sumJY += jY[k][f];
          }
          if (std::abs(sumJY) > 1e-12) {
            std::ostringstream warn;
            warn << "Y-face mass flux not conserved at " << f << ": |sum(jY)| = " << std::abs(sumJY);
            throw InvalidValue(warn.str(), __FILE__, __LINE__);
          }
          d_mech.sensibleEnthalpyAllSpecies(d_tempConv * temp[L], hLeft);
          d_mech.sensibleEnthalpyAllSpecies(d_tempConv * temp[f], hRight);
          double tmp = 0.0;
          for (int k = 0; k < d_nAll; k++){
            tmp += jY[k][f] * 0.5 * (hLeft[k] + hRight[k]);
          }
          phiY[f] = tmp;
        }

        //__________________________________
        // Z-face loop
        // f = face index = back boundary of cell (i,j,k); R shares index f, L is one step back
        for (CellIterator iter(lowZ, hiZ); !iter.done(); iter++) {
          IntVector f = *iter;
          IntVector L = f + IntVector(0, 0, -1); // back  cell centre (i,j,k-1): CCVar[L]
          //                                        front cell centre (i,j,k  ): CCVar[f]
          // face average of scalar q: 0.5*(q[L] + q[f])
          // gradX_Z[k][f] = -(X[k][f] - X[k][L]) / dx.z()

          double wVF;
          double rhoFace      = faceDensity( L, f, wVF );         // [kg/m^3]
          double invMwMixFace = 0.5*(invMwMix[L] + invMwMix[f]);
          double Tface        = d_tempConv * 0.5*(temp[L] + temp[f]); // [K]

          for (int k = 0; k < d_nAll; k++) {
            Yface[k] = 0.5*(Yall[k][L] + Yall[k][f]);
          }

          d_mech.mixtureAvgDiffCoeffs(Tface, rhoFace, Yface, wFace, DkFace);

          double S = 0.0;
          for (int k = 0; k < d_nAll; k++) {
            jstar[k] = wVF * rhoFace * DkFace[k] * Mw[k] * invMwMixFace * gradX_Z[k][f] / d_lenConv;
            S += jstar[k];
          }
          double sumJZ = 0.0;
          for (int k = 0; k < d_nAll; k++) {
            jZ[k][f] = jstar[k] - Yface[k] * S;
            sumJZ += jZ[k][f];
          }
          if (std::abs(sumJZ) > 1e-12) {
            std::ostringstream warn;
            warn << "Z-face mass flux not conserved at " << f << ": |sum(jZ)| = " << std::abs(sumJZ);
            throw InvalidValue(warn.str(), __FILE__, __LINE__);
          }
          d_mech.sensibleEnthalpyAllSpecies(d_tempConv * temp[L], hLeft);
          d_mech.sensibleEnthalpyAllSpecies(d_tempConv * temp[f], hRight);
          double tmp = 0.0;
          for (int k = 0; k < d_nAll; k++){
            tmp += jZ[k][f] * 0.5 * (hLeft[k] + hRight[k]);
          }
          phiZ[f] = tmp;
        }

        //__________________________________
        // Cell loop: accumulate -div(j_k)*dt into Ysrc and -div(hs_k*j_k)*dt into eng_src
        // divJ [kg/(m^3*s)]; divJ/rho [1/s]; *dtAdv -> [-] matches Ysrc units
        for (CellIterator iter = patch->getCellIterator(); !iter.done(); iter++) {
          IntVector c  = *iter;
          for (int j = 0; j < d_nTracked; j++) {
            int idx = d_mech.trackedToAll(j);
            double divJ = ((jX[idx][c + IntVector(1,0,0)] - jX[idx][c]) * areaX
                         + (jY[idx][c + IntVector(0,1,0)] - jY[idx][c]) * areaY
                         + (jZ[idx][c + IntVector(0,0,1)] - jZ[idx][c]) * areaZ) / cellVol;
            Ysrc[j][c] -= divJ * dtSI / (d_rhoConv * rho[c]); // [-]
          }
          double divPhi = ((phiX[c + IntVector(1,0,0)] - phiX[c]) * areaX
                         + (phiY[c + IntVector(0,1,0)] - phiY[c]) * areaY
                         + (phiZ[c + IntVector(0,0,1)] - phiZ[c]) * areaZ); // [W]

          eng_src[c] -= divPhi * dtSI / d_engConv;            // user energy units
        }
      }
    }   // matl loop
  }   // patches
}

//------------------------------------------------------------------
// Caloric EOS hooks.  ICE's internal energy carrier for this material is
// the true sensible energy e_s(T,Y); ICE and the exchange model call these
// for every T <-> energy conversion.  The composition comes from whichever
// DW form the call site has available (see FluidsBasedModel::YForm).
//------------------------------------------------------------------
void gasCombustion::gatherMassFractions(std::vector<constCCVariable<double> >& Y,
                                        constCCVariable<double>& massL,
                                        const Patch*   patch,
                                        DataWarehouse* comp_dw,
                                        const YForm    yform,
                                        const int      indx) const
{
  Y.resize(d_nTracked);

  if (yform == YForm::Lagrangian) {   // mass-weighted scalars: Y_L = Y*mass_L
    comp_dw->get(massL, Ilb->mass_L_CCLabel, indx, patch, d_gn, 0);

    for (int k = 0; k < d_nTracked; k++) {
      const VarLabel* label_L = nullptr;
      for (const auto& tvar : d_transVars) {
        if (tvar->var == d_Y_labels[k]) {
          label_L = tvar->var_Lagrangian;
        }
      }
      comp_dw->get(Y[k], label_L, indx, patch, d_gn, 0);
    }
  }
  else {                              // mass-specific primitives
    for (int k = 0; k < d_nTracked; k++) {
      comp_dw->get(Y[k], d_Y_labels[k], indx, patch, d_gn, 0);
    }
  }
}

//______________________________________________________________________
//
void gasCombustion::computeSensibleEnergy(CCVariable<double>   & es,
                                          const Array3<double> & temp,
                                          CellIterator           iter,
                                          const Patch          * patch,
                                          DataWarehouse        * comp_dw,
                                          const YForm            yform,
                                          const int              indx)
{
  printTask( patch, dout_models_gasComb, " gasCombustion::computeSensibleEnergy" );

  std::vector<constCCVariable<double>> Yvar;
  constCCVariable<double> massL;
  gatherMassFractions(Yvar, massL, patch, comp_dw, yform, indx);

  const bool massWeighted = (yform == YForm::Lagrangian);

  std::vector<double> Y(d_nAll);

  for (; !iter.done(); iter++) {
    IntVector c = *iter;

    double Ysum = 0.0;
    for (int j = 0; j < d_nTracked; j++) {
      int idx = d_mech.trackedToAll(j);
      double Yj = massWeighted ? Yvar[j][c]/massL[c] : Yvar[j][c];
      Y[idx]  = Yj;
      Ysum   += Yj;
    }
    Y[d_closure] = 1.0 - Ysum;

    es[c] = d_mech.sensibleEnergy(d_tempConv * temp[c], Y) / d_specEngConv;
  }
}

//______________________________________________________________________
//
void gasCombustion::computeTempFromSensibleEnergy(CCVariable<double>   & temp,
                                                  const Array3<double> & es,
                                                  CellIterator           iter,
                                                  const Patch          * patch,
                                                  DataWarehouse        * comp_dw,
                                                  const YForm            yform,
                                                  const int              indx)
{
  printTask( patch, dout_models_gasComb, " gasCombustion::computeTempFromSensibleEnergy" );

  std::vector<constCCVariable<double>> Yvar;
  constCCVariable<double> massL;
  gatherMassFractions(Yvar, massL, patch, comp_dw, yform, indx);

  const bool massWeighted = (yform == YForm::Lagrangian);

  std::vector<double> Y(d_nAll);

  for (; !iter.done(); iter++) {
    IntVector c = *iter;

    double Ysum = 0.0;
    for (int j = 0; j < d_nTracked; j++) {
      int idx = d_mech.trackedToAll(j);
      double Yj = massWeighted ? Yvar[j][c]/massL[c] : Yvar[j][c];
      Y[idx]  = Yj;
      Ysum   += Yj;
    }
    Y[d_closure] = 1.0 - Ysum;

    double esSI   = d_specEngConv * es[c];           // [J/kg]
    double Tguess = d_mech.Tref() + esSI / 1000.0;   // cv ~ O(1 kJ/kg-K); Newton is monotone

    try {
      temp[c] = d_mech.temperatureFromSensibleEnergy(esSI, Y, Tguess) / d_tempConv;
    }
    catch (const std::exception& e) {
      std::ostringstream warn;
      warn << "gasCombustion at cell " << c << ": " << e.what();
      throw InvalidValue(warn.str(), __FILE__, __LINE__);
    }
  }
}

//------------------------------------------------------------------
// Thermo Transport Properties
//------------------------------------------------------------------
void gasCombustion::scheduleModifyThermoTransportProperties( SchedulerP&        sched,
                                                             const LevelP&      level,
                                                             const MaterialSet* matls )
{
  Task* t = scinew Task("gasCombustion::modifyThermoTransportProperties",
                        this, &gasCombustion::modifyThermoTransportProperties);
  printSchedule( level, dout_models_gasComb, " gasCombustion::scheduleModifyThermoTransportProperties" );

  for (int k = 0; k < d_nTracked; k++) {
    t->requiresVar(Task::OldDW, d_Y_labels[k], d_gn, 0);
  }
  t->requiresVar(Task::OldDW, Ilb->temp_CCLabel, d_gn, 0);
  t->requiresVar(Task::OldDW, Ilb->rho_CCLabel,  d_gn, 0);
  if (m_materialManager->getNumMatls() > 1) {
    t->requiresVar(Task::OldDW, Ilb->vol_frac_CCLabel, d_gn, 0);   // skip diffCoef in trace cells
  }

  t->modifiesVar(Ilb->specific_heatLabel);
  t->modifiesVar(Ilb->gammaLabel);
  t->modifiesVar(Ilb->viscosityLabel);
  t->modifiesVar(Ilb->thermalCondLabel);

  for (int k = 0; k < d_nAll; k++) {
    t->computesVar(d_diffCoef_labels[k]);
  }

  sched->addTask(t, level->eachPatch(), matls);
}

//______________________________________________________________________
//
void gasCombustion::modifyThermoTransportProperties( const ProcessorGroup*,
                                                     const PatchSubset*    patches,
                                                     const MaterialSubset* matls,
                                                     DataWarehouse*        old_dw,
                                                     DataWarehouse*        new_dw )
{
  const std::vector<double>& Ri = d_mech.Ri();
  const std::vector<double>& Mw = d_mech.Mw();

  for (int p = 0; p < patches->size(); p++) {
    const Patch* patch = patches->get(p);
    printTask( patches, patch, dout_models_gasComb, " gasCombustion::modifyThermoTransportProperties" );

    for (int m = 0; m < matls->size(); m++) {
      int indx = matls->get(m);
      std::vector<constCCVariable<double>> Yold(d_nTracked);
      for (int k = 0; k < d_nTracked; k++) {
        old_dw->get(Yold[k], d_Y_labels[k], indx, patch, d_gn, 0);
      }

      constCCVariable<double> temp;
      constCCVariable<double> rho;
      old_dw->get( temp, Ilb->temp_CCLabel, indx, patch, d_gn, 0);
      old_dw->get( rho , Ilb->rho_CCLabel,  indx, patch, d_gn, 0);

      // Trace cells skip the diffusion coefficients (see traceVolFrac)
      const bool multiMatl = (m_materialManager->getNumMatls() > 1);
      constCCVariable<double> vol_frac;
      if (multiMatl) {
        old_dw->get( vol_frac, Ilb->vol_frac_CCLabel, indx, patch, d_gn, 0);
      }

      CCVariable<double> cv, gamma, mu, lambda;
      new_dw->getModifiable(cv,    Ilb->specific_heatLabel, indx, patch);
      new_dw->getModifiable(gamma, Ilb->gammaLabel,         indx, patch);
      new_dw->getModifiable(mu,    Ilb->viscosityLabel,     indx, patch);
      new_dw->getModifiable(lambda,Ilb->thermalCondLabel,   indx, patch);

      std::vector<CCVariable<double>> diffCoef(d_nAll);
      for (int k = 0; k < d_nAll; k++) {
        new_dw->allocateAndPut(diffCoef[k], d_diffCoef_labels[k], indx, patch);
        diffCoef[k].initialize(0.0);
      }

      // Per-cell workspace, hoisted
      std::vector<double> Y(d_nAll), X(d_nAll), cpS, Dk;
      ReactionMech::Workspace w;

      CellIterator iter = patch->getExtraCellIterator();
      for ( ; !iter.done(); iter++) {
        IntVector c = *iter;
        //-------------------------------------------------------------------------
        // Gather Cell State
        //-------------------------------------------------------------------------

        // Build the mass and mole fraction arrays for all species
        double Ysum = 0.0;
        for (int j = 0; j < d_nTracked; j++){
          int idx = d_mech.trackedToAll(j);
          Y[idx]  = Yold[j][c];
          Ysum   += Yold[j][c];
        }
        Y[d_closure] = 1.0 - Ysum;

        double MwMix = 0.0;
        for (int j = 0; j < d_nAll; j++){
          MwMix += Y[j] / Mw[j];
        }

        for (int j = 0; j < d_nAll; j++){
          X[j] = Y[j] / (MwMix * Mw[j]);
        }
        double T = d_tempConv * temp[c]; // Current cell temperature [K]

        //-------------------------------------------------------------------------
        // Cell Specific Heat
        //-------------------------------------------------------------------------
        double cp = 0.0;
        double Rmix = 0.0;
        d_mech.cpSpecificHeat(T, cpS);

        for (int j = 0; j < d_nAll; j++){
          cp   += Y[j] * Ri[j] * cpS[j]; // J/kg-K
          Rmix += Y[j] * Ri[j]; // J/kg-K
        }

        // Ideal gas relations
        // R = Cp - Cv
        // gamma = Cp / Cv
        double cvTmp = cp - Rmix;

        // Bulletproofing
        if (cvTmp < 0.0) {
          std::ostringstream warn;
          warn << "Specific Heat is negative at: " << c << " Cv = " << cvTmp << " J/kg-K";
          throw InvalidValue(warn.str(), __FILE__, __LINE__);
        }

        cv[c]    = cvTmp / d_cvConv;
        gamma[c] = cp / cvTmp;

        //-------------------------------------------------------------------------
        // Cell Viscosity [Pa-s]
        //-------------------------------------------------------------------------
        double muTmp = d_mech.viscosity(T, X, w);

        // Bulletproofing
        if (muTmp < 0.0) {
          std::ostringstream warn;
          warn << "Viscosity is negative at: " << c << " mu = " << muTmp;
          throw InvalidValue(warn.str(), __FILE__, __LINE__);
        }

        mu[c] = muTmp / d_viscConv;

        //-------------------------------------------------------------------------
        // Cell Thermal Conductivity [W / m-K]
        //-------------------------------------------------------------------------
        double lamTmp = d_mech.thermalConductivity(T, X);

        // Bulletproofing
        if (lamTmp < 0.0) {
          std::ostringstream warn;
          warn << "Thermal Conductivy is negative at: " << c << " k = " << lamTmp;
          throw InvalidValue(warn.str(), __FILE__, __LINE__);
        }

        lambda[c] = lamTmp / d_condConv;

        //-------------------------------------------------------------------------
        // Molecular Diffusion coefficients  [m^2/s], all-species indexed
        // (left at 0 in trace cells)
        //-------------------------------------------------------------------------
        if (!multiMatl || vol_frac[c] >= traceVolFrac) {
          computeCellDiffCoefs(c, T, d_rhoConv * rho[c], Y, w, Dk, diffCoef);
        }
      } // cell iterator

      if (!d_doDiffusion) {
        mu.initialize(0.0);
        lambda.initialize(0.0);
        for (int k = 0; k < d_nAll; k++) {
          diffCoef[k].initialize(0.0);
        }
      }

      // Re-apply Last-order viscosity models (e.g. SpongeLayer) so they override the mixture viscosity
      unsigned int numICEMatls = m_materialManager->getNumMatls("ICE");
      for (unsigned int i = 0; i < numICEMatls; i++) {
        ICEMaterial* ice_matl = (ICEMaterial*)m_materialManager->getMaterial("ICE", i);
        if (ice_matl->getDWIndex() == indx) {
          for (auto* viscModel : ice_matl->getDynViscosityModels()) {
            if (viscModel->isLastCallOrder()) {
              viscModel->computeDynViscosity(patch, temp, mu);
            }
          }
          break;
        }
      }
    } // matl loop
  } // patches
}

//______________________________________________________________________
//  Mixture-averaged diffusion coefficients for one cell [user units]
void gasCombustion::computeCellDiffCoefs(const IntVector& c, double T_SI, double rho_SI,
                                         const std::vector<double>& Yall,
                                         ReactionMech::Workspace& w,
                                         std::vector<double>& Dk,
                                         std::vector<CCVariable<double>>& diffCoef) const
{
  d_mech.mixtureAvgDiffCoeffs(T_SI, rho_SI, Yall, w, Dk);
  for (int k = 0; k < d_nAll; k++) {
    diffCoef[k][c] = Dk[k] / d_diffConv;
  }
}

void gasCombustion::scheduleComputeStableTimeStep(SchedulerP& sched,
                                                  const LevelP& level)
{
  printSchedule( level, dout_models_gasComb, " gasCombustion::scheduleComputeStableTimeStep" );

  Task* t = scinew Task("gasCombustion::computeStableTimeStep",
                        this, &gasCombustion::computeStableTimeStep);

  for (int k = 0; k < d_nTracked; k++) {
    t->requiresVar(Task::NewDW, d_Y_labels[k], d_gn, 0);
  }
  if (d_doDiffusion) {
    for (int k = 0; k < d_nAll; k++) {
      t->requiresVar(Task::NewDW, d_diffCoef_labels[k], d_gn, 0);
    }
  }
  t->requiresVar(Task::OldDW, Ilb->timeStepLabel);
  t->requiresVar(Task::OldDW, Ilb->delTLabel, level.get_rep());

  t->computesVar(Ilb->delTLabel, level.get_rep());   // reduced (min) with ICE's value
  t->computesVar(VarLabel::find(recomputeTimeStep_name));

  sched->addTask(t, level->eachPatch(), d_matl_set);
}

//______________________________________________________________________
//
void gasCombustion::computeStableTimeStep(const ProcessorGroup*,
                                          const PatchSubset*    patches,
                                          const MaterialSubset* matls,
                                          DataWarehouse*        old_dw,
                                          DataWarehouse*        new_dw)
{
  const Level* level = getLevel(patches);

  // The initialization graph has no OldDW: nothing to reject or cap there
  const bool isInit = (old_dw == nullptr);
  int    timeStep   = -1;
  double delT       = -1.0;
  if (!isInit) {
    timeStep_vartype timeStepVar;
    delt_vartype     delTVar;
    old_dw->get(timeStepVar, Ilb->timeStepLabel);
    old_dw->get(delTVar,     Ilb->delTLabel, level);
    timeStep = timeStepVar;
    delT     = delTVar;
  }

  //__________________________________
  // Cap after a rejection: 0.75 (= ICE::recomputeDelT) times the rejected
  // delT, grown by dtCap_growth for every step accepted since then
  double dtCap = 1000.0;
  {
    std::lock_guard<std::mutex> lock(d_rejectMutex);
    if (!isInit && d_rejectDelT > 0.0 && timeStep >= d_rejectTimeStep) {
      int nAccepted = timeStep - d_rejectTimeStep + 1;
      dtCap = 0.75 * d_rejectDelT * std::pow(d_dtCapGrowth, nAccepted);
    }
  }

  double deltDiffMin = 1000.0;
  bool   reject      = false;

  for (int p = 0; p < patches->size(); p++) {
    const Patch* patch = patches->get(p);
    printTask( patches, patch, dout_models_gasComb, " gasCombustion::computeStableTimeStep" );

    Vector dx = patch->dCell();
    double invSumInvDxSqr = 1.0 / ( 1.0/(dx.x()*dx.x())
                                  + 1.0/(dx.y()*dx.y())
                                  + 1.0/(dx.z()*dx.z()) );
    double deltDiff = 1000.0;

    for (int m = 0; m < matls->size(); m++) {
      int indx = matls->get(m);

      //__________________________________
      // Positivity of the end-of-step mass fractions (closure by difference)
      std::vector<constCCVariable<double>> Y(d_nTracked);
      for (int k = 0; k < d_nTracked; k++) {
        new_dw->get( Y[k], d_Y_labels[k], indx, patch, d_gn, 0 );
      }

      IntVector worstCell(0, 0, 0);
      int    worstSpecies = -1;           // all-species index
      double worstY       = -d_negYTol;

      for (CellIterator iter = patch->getCellIterator(); !iter.done(); iter++) {
        IntVector c = *iter;
        double Ysum = 0.0;
        for (int k = 0; k < d_nTracked; k++) {
          Ysum += Y[k][c];
          if (Y[k][c] < worstY) {
            worstY       = Y[k][c];
            worstSpecies = d_mech.trackedToAll(k);
            worstCell    = c;
          }
        }
        if (1.0 - Ysum < worstY) {
          worstY       = 1.0 - Ysum;
          worstSpecies = d_closure;
          worstCell    = c;
        }
      }

      if (worstSpecies >= 0 && !isInit) {
        reject = true;
        std::cout << "gasCombustion: REJECTING timestep " << timeStep << " (delT = " << delT
                  << "): Y_" << d_mech.name(worstSpecies) << " = " << worstY
                  << " at cell " << worstCell << " (rank " << Uintah::Parallel::getMPIRank()
                  << ", patch " << patch->getID() << ")" << std::endl;
      }

      //__________________________________
      // Explicit species-diffusion limit
      if (d_doDiffusion) {
        std::vector<constCCVariable<double>> diffCoef(d_nAll);
        for (int k = 0; k < d_nAll; k++) {
          new_dw->get( diffCoef[k], d_diffCoef_labels[k], indx, patch, d_gn, 0 );
        }

        for (CellIterator iter = patch->getCellIterator(); !iter.done(); iter++) {
          IntVector c = *iter;
          double maxDiffCoef = 0.0;
          for (int k = 0; k < d_nAll; k++) {
            maxDiffCoef = std::max(maxDiffCoef, diffCoef[k][c]);
          }
          // explicit diffusion limit: dt <= 1 / (2 D sum(1/dx^2))
          double A = 0.5 * invSumInvDxSqr / (maxDiffCoef + 1e-100);
          deltDiff = std::min(A, deltDiff);
        } // cell loop
      }
    } // matl loop

    new_dw->put(delt_vartype(std::min(deltDiff, dtCap)), Ilb->delTLabel, level);
    deltDiffMin = std::min(deltDiff, deltDiffMin);
  } // patches

  //__________________________________
  // Request the recompute and remember the rejected delT for the cap.
  // A retried step keeps its timestep index, so a second rejection of
  // the same step lowers the remembered delT further.
  if (reject) {
    new_dw->put(bool_or_vartype(true), VarLabel::find(recomputeTimeStep_name));

    std::lock_guard<std::mutex> lock(d_rejectMutex);
    if (timeStep != d_rejectTimeStep || delT < d_rejectDelT) {
      d_rejectDelT     = delT;
      d_rejectTimeStep = timeStep;
    }
  }

  // if (d_doDiffusion) {
  //   std::cout << "gasCombustion: species diffusion delT = " << deltDiffMin
  //             << "  (rank " << Uintah::Parallel::getMPIRank()
  //             << ", L-" << level->getIndex() << ")" << std::endl;
  // }
}
