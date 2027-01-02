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
//  SPICE: Semi-implicit Pressure Iterated Compressible EOS.  See SPICE.h.
//  Port ICE fixes to the tasks marked "Copied from ICE".

#include <CCA/Components/SPICE/SPICE.h>
#include <CCA/Components/SPICE/Advection/CentralUpwindAdvector.h>
#include <CCA/Components/SPICE/Advection/InterfaceSecondOrderAdvector.h>
//  ICE/Advection/SecondOrderBase.h #defines d_SMALL_NUM
#undef d_SMALL_NUM
#include <CCA/Components/SPICE/Core/CutWallFit.h>
#include <CCA/Components/SPICE/Core/SPICELabel.h>
#include <sci_defs/uintah_defs.h>
#ifndef NO_MPM
#  include <CCA/Components/SPICE/Exchange/InterfaceScalarExch.h>
#endif

#include <CCA/Components/ICE/ICE.h>
#include <CCA/Components/ICE/Advection/AdvectionFactory.h>
#include <CCA/Components/ICE/Core/ConservationTest.h>
#include <CCA/Components/ICE/Core/Diffusion.h>
#include <CCA/Components/ICE/Core/ICELabel.h>
#include <CCA/Components/ICE/BoundaryConditions/BoundaryCond.h>
#include <CCA/Components/ICE/BoundaryConditions/C_BC_driver.h>
#include <CCA/Components/ICE/EOS/EquationOfState.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <CCA/Components/ICE/TurbulenceModel/Turbulence.h>
#include <CCA/Components/ICE/WallShearStressModel/WallShearStress.h>
#include <CCA/Components/Models/FluidsBased/FluidsBasedModel.h>
#include <CCA/Components/Models/MultiMatlExchange/ExchangeModel.h>
#include <CCA/Components/MPM/Materials/MPMMaterial.h>

#include <CCA/Ports/DataWarehouse.h>
#include <CCA/Ports/LoadBalancer.h>
#include <CCA/Ports/Output.h>
#include <CCA/Ports/Scheduler.h>

#include <Core/Exceptions/InternalError.h>
#include <Core/Exceptions/InvalidValue.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/Grid/DbgOutput.h>
#include <Core/Grid/Level.h>
#include <Core/Grid/MaterialManager.h>
#include <Core/Grid/Patch.h>
#include <Core/Grid/Task.h>
#include <Core/Grid/Variables/CellIterator.h>
#include <Core/Grid/Variables/PerPatch.h>
#include <Core/Grid/Variables/SoleVariable.h>
#include <Core/Grid/Variables/Utils.h>
#include <Core/Grid/Variables/VarTypes.h>
#include <Core/Math/Expon.h>
#include <Core/Math/MiscMath.h>
#include <Core/Parallel/Parallel.h>
#include <Core/Parallel/ProcessorGroup.h>
#include <Core/ProblemSpec/ProblemSpec.h>
#include <Core/Util/DOUT.hpp>

#include <cfloat>
#include <functional>
#include <cmath>
#include <limits>
#include <iostream>
#include <map>
#include <sstream>
#include <vector>

using Uintah::ICE_Tasks::TaskName;

using namespace std;
using namespace Uintah;
using namespace ExchangeModels;

namespace {
  const int outflowBit = 64;         // cutOpenFaces_CC: gas leaves the domain through a face of the cell
  Dout m_spice_tasks(  "SPICE_tasks",  "SPICE", "Print task scheduling & execution", false );
  Dout m_spice_pitch( "SPICE_PITCH", "SPICE", "Print PITCH outer-loop iteration residual", false );
  Dout m_spice_pressWork( "SPICE_pressWork", "SPICE", "Check the pressure work's face volume flux against the pressure equation (term2)", false );

  //  Hand the per-face override to the advector that carries this material's vol_frac.
  //  nullptr clears it.
  void setFaceFractions( Advector                   * adv,
                         const SFCXVariable<double> * faceFracX,
                         const SFCYVariable<double> * faceFracY,
                         const SFCZVariable<double> * faceFracZ )
  {
    if( auto ktAdv = dynamic_cast<CentralUpwindAdvector*>( adv ) ){
      ktAdv->setFaceFractions( faceFracX, faceFracY, faceFracZ );
    }
    else if( auto soAdv = dynamic_cast<InterfaceSecondOrderAdvector*>( adv ) ){
      soAdv->setFaceFractions( faceFracX, faceFracY, faceFracZ );
    }
    else {
      throw InternalError( "SPICE: <interfaceTransport> donorAcceptor needs the CentralUpwind "
                           "advector for the gas and InterfaceSecondOrderAdvector for MPM materials",
                           __FILE__, __LINE__ );
    }
  }
}

//______________________________________________________________________
//
SPICE::SPICE( const ProcessorGroup  * myworld,
              const MaterialManagerP  materialManager,
              const bool              /*doAMR*/ )
  : ApplicationCommon( myworld, materialManager )
{
  //  ICE shares SPICE's material manager
  d_ice = scinew ICE( myworld, m_materialManager );
  lb    = d_ice->lb;
  Slb   = scinew SPICELabel();
}

//______________________________________________________________________
//
SPICE::~SPICE()
{
  d_pitchSched = nullptr;

  if( d_ktICE_matl && d_ktICE_matl->removeReference() ){
    delete d_ktICE_matl;
  }

  for( auto label : d_pitchTvarAdv0Labels ){
    VarLabel::destroy( label );
  }
  for( auto label : d_cutDeltaTvarLabels ){
    VarLabel::destroy( label );
  }

  delete d_mpmAdvector;

  d_ice->releaseComponents();
  delete d_ice;
  delete Slb;
}

//______________________________________________________________________
//
double SPICE::recomputeDelT( const double delT )
{
  return d_ice->recomputeDelT( delT );
}

//______________________________________________________________________
//  Advection operator factory handed to ICE
Advector* SPICE::createAdvector( ProblemSpecP & cfd_ps,
                                 bool         & useCompatibleFluxes,
                                 int          & orderOfAdvection )
{
  ProblemSpecP advect_ps = cfd_ps->findBlock("advection");
  if( !advect_ps ){
    throw ProblemSetupException("Cannot find advection tag", __FILE__, __LINE__);
  }

  map<string,string> advect_options;
  advect_ps->getAttributes( advect_options );

  if( advect_options["type"] != "CentralUpwind" ){
    if( advect_options.count("limiter") ){
      throw ProblemSetupException(
        "\n ERROR: <advection limiter=\"...\"> only applies to type=\"CentralUpwind\"\n",
        __FILE__, __LINE__);
    }
    return AdvectionFactory::create( cfd_ps, useCompatibleFluxes, orderOfAdvection );
  }

  //__________________________________
  //  CentralUpwind: same attributes as ICE's AdvectionFactory plus the limiter
  if( advect_options["useCompatibleFluxes"] == "false" ||
      advect_options["compatibleFluxes"]    == "false" ){
    useCompatibleFluxes = false;
    proc0cout << "\n--------SPICE::Warning:  You've turned off compatible fluxes.\n"<< endl;
  }

  for( auto & opt : advect_options ){
    const string & name = opt.first;
    if( name != "type" && name != "limiter" &&
        name != "useCompatibleFluxes" && name != "compatibleFluxes" ){
      throw ProblemSetupException(
        "\n ERROR: unknown <advection> attribute (" + name + ")\n", __FILE__, __LINE__);
    }
  }

  string limName = "vanAlbada";
  if( advect_options.count("limiter") ){
    limName = advect_options["limiter"];
  }

  centralUpwind::Limiter lim;
  if( !centralUpwind::limiterFromString( limName, lim ) ){
    throw ProblemSetupException(
      "\n ERROR: <advection type=\"CentralUpwind\"> limiter '" + limName +
      "' is not recognized.  Valid values: vanAlbada, vanLeer, minmod, MC, upwind\n",
      __FILE__, __LINE__);
  }

  orderOfAdvection = 2;
  return scinew CentralUpwindAdvector( lim );
}

//______________________________________________________________________
//
void SPICE::problemSetup( const ProblemSpecP & prob_spec,
                          const ProblemSpecP & restart_prob_spec,
                          GridP              & grid )
{
  if( isAMR() || grid->numLevels() > 1 ){
    throw ProblemSetupException(
      "\n ERROR: SPICE does not support AMR yet (an <AMR> block or more than one level)\n",
      __FILE__, __LINE__);
  }

  //__________________________________
  //  Set up ICE the way MPMICE does and point it at the <CFD><SPICE> block
  d_ice->setComponents( this );
  dynamic_cast<ApplicationCommon*>( d_ice )->problemSetup( prob_spec );

  d_ice->setCFDBlockName( "SPICE" );
  d_ice->setAdvectorFactory(
    [this]( ProblemSpecP & ps, bool & useCompatibleFluxes, int & order ){
      return createAdvector( ps, useCompatibleFluxes, order );
    } );

  d_ice->problemSetup( prob_spec, restart_prob_spec, grid );

  ProblemSpecP cfd_spice_ps = prob_spec->findBlock("CFD")->findBlock("SPICE");

  //__________________________________
  //  CentralUpwind (Kurganov-Tadmor) options
  {
    ProblemSpecP adv_ps = cfd_spice_ps->findBlock("advection");
    string advType;
    adv_ps->getAttribute( "type", advType );

    if( advType == "CentralUpwind" ){
      d_useCentralUpwind = true;

      string limiter;
      if( adv_ps->getAttribute( "limiter", limiter ) ){
        d_ktLimiterName = limiter;
      }
    }

    //__________________________________
    //  Optional <CentralUpwind> block
    ProblemSpecP cu_ps = cfd_spice_ps->findBlock("CentralUpwind");
    if( cu_ps ){
      if( !d_useCentralUpwind ){
        throw ProblemSetupException(
          "\n ERROR: <CentralUpwind> requires <advection type=\"CentralUpwind\">\n",
          __FILE__, __LINE__);
      }

      cu_ps->getWithDefault( "fluxScheme",     d_ktFluxScheme,     string("Kurganov") );
      cu_ps->getWithDefault( "kappaFunction",  d_ktKappaFunction,  string("MachToAcCourant") );
      cu_ps->getWithDefault( "faceVelocity",   d_ktFaceVel,      true );
      cu_ps->getWithDefault( "facePressure",   d_ktFacePress,    true );
      cu_ps->getWithDefault( "ktPressureFlux", d_ktPressureFlux, true );
    }

    //__________________________________
    //  Gas-solid interface (MPM materials)
    //  interfaceTransport: how gas crosses a face that touches a solid cell
    //    upwind        : the donor cell's average composition
    //    donorAcceptor : cut-cell form, see SPICE::computeCentralFluxes
    const bool withMPM = ( m_materialManager->getNumMatls( "MPM" ) > 0 );

    string interfaceTransport = withMPM ? "donorAcceptor" : "upwind";

    if( cu_ps ){
      cu_ps->getWithDefault( "solidCellFrac",  d_ktSolidCellFrac, 1.0e-3 );
      if( !( d_ktSolidCellFrac > 0.0 && d_ktSolidCellFrac < 0.1 ) ){
        throw ProblemSetupException(
          "\n ERROR: <CentralUpwind><solidCellFrac> must be > 0 and < 0.1\n",
          __FILE__, __LINE__);
      }
      cu_ps->get( "interfaceTransport", interfaceTransport );

      for( const char* tag : { "interfaceExchange", "interfaceShear" } ){
        if( cu_ps->findBlock( tag ) ){
          ostringstream msg;
          msg << "\n ERROR: <CentralUpwind><" << tag << "> was removed (2026-12-01).  The solid's"
              << " volume fraction now follows its particles, and the gas-solid shear and heat"
              << " are computed at the surface face.  Delete <" << tag << "> from the input.\n";
          throw ProblemSetupException( msg.str(), __FILE__, __LINE__ );
        }
      }
    }


    if( d_useCentralUpwind ){
      if( interfaceTransport == "donorAcceptor" ){
        d_ktInterfaceDA = true;
      }
      else if( interfaceTransport != "upwind" ){
        throw ProblemSetupException(
          "\n ERROR: <CentralUpwind><interfaceTransport> must be 'upwind' or 'donorAcceptor'\n",
          __FILE__, __LINE__);
      }

      if( d_ktInterfaceDA && !withMPM ){
        throw ProblemSetupException(
          "\n ERROR: <CentralUpwind><interfaceTransport> donorAcceptor needs MPM materials (FSPICE)\n",
          __FILE__, __LINE__);
      }
    }

    //  strings -> enums
    if( d_useCentralUpwind ){
      if( !centralUpwind::limiterFromString( d_ktLimiterName, d_ktLimiter ) ){
        throw ProblemSetupException(
          "\n ERROR: <advection type=\"CentralUpwind\"> unrecognized limiter\n",
          __FILE__, __LINE__);
      }
      if( !centralUpwind::fluxSchemeFromString( d_ktFluxScheme, d_ktScheme ) ){
        throw ProblemSetupException(
          "\n ERROR: <CentralUpwind><fluxScheme> must be 'Kurganov' or 'Tadmor'\n",
          __FILE__, __LINE__);
      }
      if( !centralUpwind::kappaModeFromString( d_ktKappaFunction, d_ktKappaMode ) ){
        throw ProblemSetupException(
          "\n ERROR: <CentralUpwind><kappaFunction> must be 'MachToAcCourant' or 'one'\n",
          __FILE__, __LINE__);
      }
    }
  }

  //__________________________________
  //  Optional <PITCH> block
  ProblemSpecP pitch_ps = cfd_spice_ps->findBlock("PITCH");
  if( pitch_ps ){
    pitch_ps->getWithDefault( "nOuterCorrectors", d_pitchOuter, 1 );
    if( d_pitchOuter < 1 ){
      throw ProblemSetupException(
        "\n ERROR: <PITCH><nOuterCorrectors> must be >= 1\n", __FILE__, __LINE__);
    }

    pitch_ps->getWithDefault( "nCorrectors", d_pitchNCorr, 1 );
    if( d_pitchNCorr < 1 ){
      throw ProblemSetupException(
        "\n ERROR: <PITCH><nCorrectors> must be >= 1\n", __FILE__, __LINE__);
    }

    pitch_ps->getWithDefault( "theta", d_pitchTheta, 0.5 );
    if( d_pitchTheta <= 0.0 || d_pitchTheta > 1.0 ){
      throw ProblemSetupException(
        "\n ERROR: <PITCH><theta> must satisfy 0 < theta <= 1\n", __FILE__, __LINE__);
    }

    pitch_ps->getWithDefault( "outerTolerance", d_pitchTol, 0.0 );
    if( d_pitchTol < 0.0 ){
      throw ProblemSetupException(
        "\n ERROR: <PITCH><outerTolerance> must be >= 0\n", __FILE__, __LINE__);
    }
  }

  //__________________________________
  //  Bulletproofing
  if( m_materialManager->getNumMatls( "MPM" ) > 0 && !d_hostedByFSPICE ){
    throw ProblemSetupException(
      "\n ERROR: SPICE does not support MPM materials (use FSPICE)\n", __FILE__, __LINE__);
  }

  //  one ICE material only, species are transported scalars
  if( m_materialManager->getNumMatls( "ICE" ) != 1 ){
    ostringstream msg;
    msg << "\n ERROR: SPICE requires exactly one ICE material (found "
        << m_materialManager->getNumMatls( "ICE" ) << ").  Use ICE for multi-material problems.\n";
    throw ProblemSetupException( msg.str(), __FILE__, __LINE__ );
  }

  if( d_pitchOuter > 1 ){
    if( d_ice->d_impICE ){
      throw ProblemSetupException(
        "\n ERROR: PITCH outer loop with the implicit pressure solve is not supported yet\n",
        __FILE__, __LINE__);
    }

    // the PITCH sub-graph does not recompute the turbulence variance
    if( d_ice->d_turbulence ){
      throw ProblemSetupException(
        "\n ERROR: PITCH outer loop with a turbulence model is not "
        "supported yet (the sub-graph never recomputes the scalar variance "
        "that scheduleViscousShearStress reads)\n", __FILE__, __LINE__);
    }
  }

  if( d_useCentralUpwind ){
    if( d_ice->d_impICE ){
      throw ProblemSetupException(
        "\n ERROR: <advection type=\"CentralUpwind\"> (Kurganov-Tadmor) with the implicit pressure solve is not supported yet\n",
        __FILE__, __LINE__);
    }

    d_ktICE_matl = scinew MaterialSubset();
    d_ktICE_matl->add( m_materialManager->getMaterial( "ICE", 0 )->getDWIndex() );
    d_ktICE_matl->addReference();

    //  the MPM materials' vol_frac needs a SecondOrder advector, KT is for the gas only
    if( m_materialManager->getNumMatls( "MPM" ) > 0 ){
      d_mpmAdvector = scinew InterfaceSecondOrderAdvector();
    }
  }

  //__________________________________
  //  FSPICE: replace ICE's scalar exchange with InterfaceScalarExch
  if( m_materialManager->getNumMatls( "MPM" ) > 0 ){
#ifndef NO_MPM
    if( dynamic_cast<ExchangeModels::ScalarExch*>( d_ice->d_exchModel ) == nullptr ){
      throw ProblemSetupException(
        "\n ERROR: FSPICE needs the scalar exchange model\n", __FILE__, __LINE__);
    }

    //  the block ICE built its exchange model from
    ProblemSpecP matProp_ps = prob_spec->findBlockWithOutAttribute("MaterialProperties");
    if( !matProp_ps && restart_prob_spec ){
      matProp_ps = restart_prob_spec->findBlockWithOutAttribute("MaterialProperties");
    }

    ExchangeModels::InterfaceScalarExch* exch =
      scinew ExchangeModels::InterfaceScalarExch( matProp_ps, m_materialManager, true );
    exch->problemSetup( matProp_ps );
    exch->setCoveredSolid( d_ktCoveredSolid );

    //  the models ICE handed its exchange model
    std::vector<FluidsBasedModel*> fbModels;
    for( auto& model : d_ice->d_models ){
      FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
      if( fb_model ){
        fbModels.push_back( fb_model );
      }
    }
    if( !fbModels.empty() ){
      exch->setFluidsBasedModels( fbModels );
    }

    delete d_ice->d_exchModel;
    d_ice->d_exchModel = exch;
#else
    throw ProblemSetupException(
      "\n ERROR: FSPICE needs a build with MPM\n", __FILE__, __LINE__);
#endif
  }

  //__________________________________
  //  Startup banner
  proc0cout << "__________________________________ \n"
            << " SPICE: new pressure work formulation (always on)\n";
  if( d_useCentralUpwind ){
    proc0cout << " CentralUpwind advection: "
              << " limiter: "        << d_ktLimiterName
              << " fluxScheme: "     << d_ktFluxScheme
              << " kappaFunction: "  << d_ktKappaFunction
              << " faceVelocity: "   << d_ktFaceVel
              << " facePressure: "   << d_ktFacePress
              << " ktPressureFlux: " << d_ktPressureFlux;
    if( m_materialManager->getNumMatls( "MPM" ) > 0 ){
      proc0cout << " solidCellFrac: "   << d_ktSolidCellFrac
                << " interfaceTransport: " << ( d_ktInterfaceDA ? "donorAcceptor" : "upwind" )
                << " (stock exchange, surface-face shear and heat)";
    }
    proc0cout << "\n";
  }
  if( d_pitchOuter > 1 ){
    proc0cout << " PITCH outer loop: "
              << " nOuterCorrectors: " << d_pitchOuter
              << " nCorrectors: "      << d_pitchNCorr
              << " theta: "            << d_pitchTheta
              << " outerTolerance: "   << d_pitchTol << "\n";
  }
  proc0cout << "__________________________________ \n";

  //__________________________________
  //  PITCH outer-loop sub-scheduler
  if( d_pitchOuter > 1 ){
    d_pitchSched = m_scheduler->createSubScheduler();
    d_pitchSched->initialize(3,1);
    d_pitchSched->clearMappings();
    d_pitchSched->mapDataWarehouse( Task::ParentOldDW, 0 );
    d_pitchSched->mapDataWarehouse( Task::ParentNewDW, 1 );
    d_pitchSched->mapDataWarehouse( Task::OldDW,       2 );
    d_pitchSched->mapDataWarehouse( Task::NewDW,       3 );
    // single level: Coarse == Old/New
    d_pitchSched->mapDataWarehouse( Task::CoarseOldDW, 2 );
    d_pitchSched->mapDataWarehouse( Task::CoarseNewDW, 3 );

    d_recompilePitchSched = true;

    //  one "*_adv0" label per transported variable
    for( auto& model : d_ice->d_models ){
      FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
      if( fb_model ){
        for( auto& tvar : fb_model->d_transVars ){
          d_pitchTvarAdv0Labels.push_back(
            VarLabel::create( tvar->var->getName() + "_adv0",
                              tvar->var->typeDescription() ) );
        }
      }
    }
  }

  //  redistribution in the cut cells
  d_cutRedistribute = d_ice->d_with_mpm && d_ktInterfaceDA;
  if( d_cutRedistribute ){
    for( auto& model : d_ice->d_models ){
      FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
      if( fb_model ){
        for( auto& tvar : fb_model->d_transVars ){
          d_cutDeltaTvarLabels.push_back(
            VarLabel::create( tvar->var->getName() + "_cutDelta",
                              tvar->var->typeDescription() ) );
        }
      }
    }
  }
}

//______________________________________________________________________
//  Forwarded to ICE
void SPICE::outputProblemSpec( ProblemSpecP & root_ps )
{
  d_ice->outputProblemSpec( root_ps );
}

void SPICE::scheduleInitialize( const LevelP & level,
                                SchedulerP   & sched )
{
  d_ice->scheduleInitialize( level, sched );
}

void SPICE::scheduleRestartInitialize( const LevelP & level,
                                       SchedulerP   & sched )
{
  d_ice->scheduleRestartInitialize( level, sched );
}

void SPICE::scheduleComputeStableTimeStep( const LevelP & level,
                                           SchedulerP   & sched )
{
  d_ice->scheduleComputeStableTimeStep( level, sched );
}

void SPICE::scheduleFinalizeTimestep( const LevelP & level,
                                      SchedulerP   & sched )
{
  d_ice->scheduleFinalizeTimestep( level, sched );
}

void SPICE::scheduleAnalysis( const LevelP & level,
                              SchedulerP   & sched )
{
  d_ice->scheduleAnalysis( level, sched );
}

/* _____________________________________________________________________
 Task:  SPICE::scheduleTimeAdvance--
 Purpose:  Schedule all tasks for computing a single timestep.
 Copied from ICE::scheduleTimeAdvance
_____________________________________________________________________*/
void
SPICE::scheduleTimeAdvance( const LevelP & level,
                            SchedulerP   & sched)
{
  printSchedule( level, m_spice_tasks, " --------------------------------------------------------");
  printSchedule( level, m_spice_tasks, " SPICE::scheduleTimeAdvance" );

  const PatchSet* patches = level->eachPatch();
  const MaterialSet* ice_matls = m_materialManager->allMaterials( "ICE" );
  const MaterialSet* all_matls = m_materialManager->allMaterials();

  const MaterialSubset* ice_mss = (ice_matls ? ice_matls->getUnion() : nullptr);

  if(d_ice->d_turbulence){
    // The turblence model is also called directly from
    // accumlateMomentumSourceSinks.
    d_ice->d_turbulence->scheduleComputeVariance(sched, patches, ice_matls);
  }

  scheduleTasks_CustomBCs( sched, level,   ice_matls, lb, d_ice->d_BC_globalVars);

  scheduleFluidChain( sched, level, false );

  if( d_pitchOuter > 1 ){
    // the outer loop needs the first pass's advected state
    scheduleCapturePitchAdv0(             sched, level,   ice_matls);
  }

  d_ice->scheduleConservedtoPrimitive_Vars(sched, patches, ice_mss,
                                                           all_matls,
                                                           "afterAdvection");

  if( d_pitchOuter > 1 ){
    schedulePitchOuterLoop(               sched, level );
  }
}
/* _____________________________________________________________________
 Task:  SPICE::scheduleFluidChain--
 Purpose:  Schedule the fluid dynamics of a single timestep, from the
           thermo/transport properties through the advection step.
           Also used for the PITCH outer loop.
_____________________________________________________________________*/
void
SPICE::scheduleFluidChain( SchedulerP   & sched,
                           const LevelP & level,
                           const bool     inOuterLoop )
{
  const PatchSet* patches = level->eachPatch();
  const MaterialSet* ice_matls = m_materialManager->allMaterials( "ICE" );
  const MaterialSet* mpm_matls = m_materialManager->allMaterials( "MPM" );
  const MaterialSet* all_matls = m_materialManager->allMaterials();

  MaterialSubset* press_matl = d_ice->d_press_matl;
  MaterialSubset* one_matl   = press_matl;
  const MaterialSubset* ice_mss = (ice_matls ? ice_matls->getUnion() : nullptr);
  const MaterialSubset* mpm_mss = (mpm_matls ? mpm_matls->getUnion() : nullptr);

  d_ice->scheduleComputeThermoTransportProperties(sched, level,  ice_matls);

  d_ice->scheduleComputePressure(                sched, patches, press_matl,
                                                                 all_matls);

  // KT own/nei weights
  scheduleComputeCentralWeights(                 sched, patches, ice_matls);

  d_ice->scheduleComputeTempFC(                  sched, patches, ice_mss,
                                                                 mpm_mss,
                                                                 all_matls);

  if( !inOuterLoop ){
    // model sources are evaluated once per timestep
    d_ice->scheduleComputeModelSources(          sched, level,   all_matls);
  }
  else {
    // and frozen in the PITCH outer iterations
    schedulePitchCopyModelSources(              sched, level,   all_matls);
  }

  d_ice->scheduleUpdateVolumeFraction(           sched, level,   press_matl,
                                                                 all_matls);

  scheduleCutWallPlanes(                         sched, patches, ice_mss,
                                                                 mpm_mss,
                                                                 all_matls);

  scheduleComputeVel_FC(                         sched, patches, ice_mss,
                                                                 mpm_mss,
                                                                 press_matl,
                                                                 all_matls);

  d_ice->d_exchModel->sched_PreExchangeTasks(    sched, patches, ice_mss,
                                                                 mpm_mss,
                                                                 all_matls);

  d_ice->d_exchModel->sched_AddExch_VelFC(       sched, patches, ice_mss,
                                                                 mpm_mss,
                                                                 all_matls,
                                                                 d_ice->d_BC_globalVars,
                                                                 false);

  // KT mass fluxes and volumetric face velocity
  scheduleComputeCentralFluxes(                  sched, patches, ice_matls);

  if(d_ice->d_impICE) {        //  I M P L I C I T  (KT and PITCH refuse impICE)

    d_ice->scheduleSetupRHS(                     sched, patches, one_matl,
                                                                 all_matls,
                                                                 false,
                                                                 "computes");

    d_ice->scheduleCompute_maxRHS(               sched, level,   one_matl,
                                                                 all_matls);

    d_ice->scheduleImplicitPressureSolve(        sched, level,   patches,
                                                                 one_matl,
                                                                 press_matl,
                                                                 ice_mss,
                                                                 mpm_mss,
                                                                 all_matls);

    d_ice->scheduleComputeDel_P(                 sched, level,   patches,
                                                                 one_matl,
                                                                 press_matl,
                                                                 all_matls);
  }

  if(!d_ice->d_impICE){         //  E X P L I C I T
    scheduleComputeDelPressAndUpdatePressCC(     sched, patches, press_matl,
                                                                 ice_mss,
                                                                 mpm_mss,
                                                                 all_matls);
  }

  scheduleComputePressFC(                        sched, patches, press_matl,
                                                                 all_matls);

  d_ice->scheduleVelTau_CC(                      sched, patches, ice_matls);

  scheduleViscousShearStress(                    sched, patches, ice_matls);

  scheduleAccumulateMomentumSourceSinks(         sched, patches, press_matl,
                                                                 ice_mss,
                                                                 mpm_mss,
                                                                 all_matls);

  scheduleAccumulateEnergySourceSinks(           sched, patches, ice_mss,
                                                                 mpm_mss,
                                                                 press_matl,
                                                                 all_matls);

  d_ice->scheduleComputeLagrangianValues(        sched, patches, all_matls);

  if( d_ice->d_anyModelOwnsCaloricEOS ){
    // must be scheduled before the exchange task: a model-owned caloric EOS
    // makes the exchange require the Lagrangian transported scalars, and a
    // NewDW requires only binds to computes of earlier-scheduled tasks
    d_ice->scheduleComputeLagrangian_Transported_Vars(sched, patches,
                                                                 all_matls);
  }

  d_ice->d_exchModel->sched_AddExch_Vel_Temp_CC( sched, patches, ice_mss,
                                                                 mpm_mss,
                                                                 all_matls,
                                                                 d_ice->d_BC_globalVars);

  if( !d_ice->d_anyModelOwnsCaloricEOS ){
    // original ordering: no model needs the exchange task to see
    // Lagrangian transported scalars, so run this after exchange as before
    d_ice->scheduleComputeLagrangian_Transported_Vars(sched, patches,
                                                                 all_matls);
  }

  scheduleComputeLagrangianSpecificVolume(       sched, patches, ice_mss,
                                                                 mpm_mss,
                                                                 press_matl,
                                                                 all_matls);

  scheduleAdvectAndAdvanceInTime(                sched, patches, ice_mss,
                                                                 all_matls);
}

/* _____________________________________________________________________
 Task:    SPICE::scheduleComputeVel_FC--
 Purpose: Compute the face centered velocities
 Copied from ICE::scheduleComputeVel_FC
_____________________________________________________________________*/
void SPICE::scheduleComputeVel_FC(SchedulerP            & sched,
                                const PatchSet        * patches,
                                const MaterialSubset  * ice_mss,
                                const MaterialSubset  * mpm_mss,
                                const MaterialSubset  * press_mss,
                                const MaterialSet     * all_matls)
{
  //  ICE's task unless the KT face velocity is on
  if( !( d_useCentralUpwind && d_ktFaceVel ) ){
    d_ice->scheduleComputeVel_FC( sched, patches, ice_mss, mpm_mss, press_mss, all_matls );
    return;
  }

  printSchedule( patches, m_spice_tasks, " SPICE::scheduleComputeVel_FC" );

  Task* t = scinew Task("SPICE::computeVel_FC",
                  this, &SPICE::computeVel_FC);

  Task::MaterialDomainSpec oims = Task::OutOfDomain;  //outside of ice matlSet.

  t->requiresVar( Task::OldDW, lb->delTLabel, getLevel(patches) );
  t->requiresVar( Task::NewDW, lb->press_equil_CCLabel, press_mss, oims, m_gac,1 );
  t->requiresVar( Task::NewDW, lb->sp_vol_CCLabel,    /*all_matls*/ m_gac,1 );
  t->requiresVar( Task::NewDW, lb->rho_CCLabel,       /*all_matls*/ m_gac,1 );

  // the own/nei stencil needs 2 ghost cells
  int velCCGhostCells = ( d_useCentralUpwind && d_ktFaceVel ) ? 2 : 1;
  t->requiresVar( Task::OldDW, lb->vel_CCLabel,         ice_mss,    m_gac,velCCGhostCells );

  if( d_useCentralUpwind && d_ktFaceVel ){
    t->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCXLabel, ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCYLabel, ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCZLabel, ice_mss, m_gn,0 );
    if( d_ice->d_with_mpm ){
      t->requiresVar( Task::NewDW, Slb->ktOpen_FCXLabel, ice_mss, m_gn,0 );
      t->requiresVar( Task::NewDW, Slb->ktOpen_FCYLabel, ice_mss, m_gn,0 );
      t->requiresVar( Task::NewDW, Slb->ktOpen_FCZLabel, ice_mss, m_gn,0 );
    }
  }

  //  wall fit
  if( cutWallFitOn() ){
    t->requiresVar( Task::NewDW, Slb->cutWallNormal_CCLabel, ice_mss, m_gac,1 );
    t->requiresVar( Task::NewDW, Slb->cutWallPlane_CCLabel, ice_mss, m_gac,1 );
    t->requiresVar( Task::NewDW, Slb->cutWallVel_CCLabel, ice_mss, m_gac,1 );
    t->requiresVar( Task::NewDW, Slb->cutWallTemp_CCLabel, ice_mss, m_gac,1 );
    t->requiresVar( Task::NewDW, Slb->gasCentroid_CCLabel, ice_mss, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCXLabel, ice_mss, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCYLabel, ice_mss, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCZLabel, ice_mss, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, ice_mss, m_gac,2 );
    t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel, ice_mss, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel, ice_mss, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel, ice_mss, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel, ice_mss, m_gac,2 );
  }
  if( mpm_mss ){
    t->requiresVar( Task::NewDW,lb->vel_CCLabel,       mpm_mss,  m_gac,1 );
  }

  t->computesVar( lb->uvel_FCLabel );
  t->computesVar( lb->vvel_FCLabel );
  t->computesVar( lb->wvel_FCLabel );
  t->computesVar( lb->grad_P_XFCLabel );
  t->computesVar( lb->grad_P_YFCLabel );
  t->computesVar( lb->grad_P_ZFCLabel );
  sched->addTask(t, patches, all_matls);
}

/* _____________________________________________________________________
 Task:     SPICE::scheduleComputeCentralWeights--
 Purpose:  Compute the Kurganov-Tadmor face weights (alphaOwn, aSf) and the
           blending function kappa
_____________________________________________________________________*/
void SPICE::scheduleComputeCentralWeights(SchedulerP        & sched,
                                        const PatchSet    * patches,
                                        const MaterialSet * ice_matls)
{
  if( !d_useCentralUpwind ){
    return;
  }

  printSchedule( patches, m_spice_tasks, " SPICE::scheduleComputeCentralWeights" );

  Task* t = scinew Task("SPICE::computeCentralWeights",
                  this, &SPICE::computeCentralWeights);

  // same vel_CC that computeVel_FC uses
  t->requiresVar( Task::OldDW, lb->delTLabel, getLevel(patches) );
  t->requiresVar( Task::NewDW, lb->rho_CCLabel,        m_gac,2 );
  t->requiresVar( Task::NewDW, lb->speedSound_CCLabel, m_gac,2 );
  t->requiresVar( Task::OldDW, lb->vel_CCLabel,        m_gac,2 );

  t->computesVar( Slb->ktAlphaOwn_FCXLabel );
  t->computesVar( Slb->ktAlphaOwn_FCYLabel );
  t->computesVar( Slb->ktAlphaOwn_FCZLabel );
  t->computesVar( Slb->ktaSf_FCXLabel );
  t->computesVar( Slb->ktaSf_FCYLabel );
  t->computesVar( Slb->ktaSf_FCZLabel );
  t->computesVar( Slb->ktKappa_FCXLabel );
  t->computesVar( Slb->ktKappa_FCYLabel );
  t->computesVar( Slb->ktKappa_FCZLabel );

  if( d_ice->d_with_mpm ){
    // FSPICE: open-face weight
    t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel, m_gac,1 );
    t->computesVar( Slb->ktOpen_FCXLabel );
    t->computesVar( Slb->ktOpen_FCYLabel );
    t->computesVar( Slb->ktOpen_FCZLabel );
  }

  sched->addTask(t, patches, ice_matls);
}

/* _____________________________________________________________________
 Task:     SPICE::scheduleComputeCentralFluxes--
 Purpose:  Compute the KT face mass fluxes (phiOwn, phiNei) and the face
           velocity ktUvol_FC
_____________________________________________________________________*/
void SPICE::scheduleComputeCentralFluxes(SchedulerP        & sched,
                                       const PatchSet    * patches,
                                       const MaterialSet * ice_matls)
{
  if( !d_useCentralUpwind ){
    return;
  }

  printSchedule( patches, m_spice_tasks, " SPICE::scheduleComputeCentralFluxes" );

  if( d_ktInterfaceDA ){
    Task* r = scinew Task( "SPICE::predictCutRoom", this, &SPICE::predictCutRoom );
    const MaterialSubset* solids = m_materialManager->allMaterials( "MPM" )->getUnion();
    r->requiresVar( Task::OldDW, lb->delTLabel, getLevel(patches) );
    r->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, m_gac, 2 );
    r->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel,  m_gac, 2 );
    r->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel,  m_gac, 2 );
    r->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel,  m_gac, 2 );
    r->requiresVar( Task::NewDW, lb->vel_CCLabel,      solids, Task::OutOfDomain, m_gac, 1 );
    r->requiresVar( Task::NewDW, lb->vol_frac_CCLabel, solids, Task::OutOfDomain, m_gac, 1 );
    r->computesVar( Slb->cutRoomEnd_CCLabel );
    sched->addTask( r, patches, ice_matls );
  }

  Task* t = scinew Task("SPICE::computeCentralFluxes",
                  this, &SPICE::computeCentralFluxes);

  // the cut-cell classes reach m_nCutGhost cells out of the patch
  if( d_ktInterfaceDA ){
    t->requiresVar( Task::OldDW, lb->delTLabel, getLevel(patches) );
    t->requiresVar( Task::NewDW, lb->uvel_FCMELabel,     m_gac,2 );
    t->requiresVar( Task::NewDW, lb->vvel_FCMELabel,     m_gac,2 );
    t->requiresVar( Task::NewDW, lb->wvel_FCMELabel,     m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->cutRoomEnd_CCLabel,     m_gac,m_nCutGhost );
    t->requiresVar( Task::NewDW, Slb->ktOpen_FCXLabel,    m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->ktOpen_FCYLabel,    m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->ktOpen_FCZLabel,    m_gn,0 );
    t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,   m_gac,m_nCutGhost );
    t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel,  m_gac,m_nCutGhost );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel,   m_gac,m_nCutGhost );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel,   m_gac,m_nCutGhost );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel,   m_gac,m_nCutGhost );
    t->requiresVar( Task::OldDW, lb->rho_CCLabel,             m_gac,m_nCutGhost );   // time-n mass
    //  for the face velocity from the pressure jump
    t->requiresVar( Task::NewDW, lb->press_equil_CCLabel, d_ice->d_press_matl, Task::OutOfDomain, m_gac,2 );
    t->requiresVar( Task::NewDW, lb->speedSound_CCLabel,      m_gac,2 );
    //  wall fit
    if( cutWallFitOn() ){
      t->requiresVar( Task::NewDW, Slb->cutWallNormal_CCLabel, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->cutWallPlane_CCLabel, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->cutWallVel_CCLabel, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->cutWallTemp_CCLabel, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasCentroid_CCLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCXLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCYLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCZLabel, m_gac,2 );
      t->requiresVar( Task::OldDW, lb->temp_CCLabel,         m_gac,2 );
    }
  } else {
    t->requiresVar( Task::NewDW, lb->uvel_FCMELabel,     m_gn,0 );
    t->requiresVar( Task::NewDW, lb->vvel_FCMELabel,     m_gn,0 );
    t->requiresVar( Task::NewDW, lb->wvel_FCMELabel,     m_gn,0 );
  }
  t->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCXLabel,m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCYLabel,m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCZLabel,m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->ktaSf_FCXLabel,     m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->ktaSf_FCYLabel,     m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->ktaSf_FCZLabel,     m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->ktKappa_FCXLabel,   m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->ktKappa_FCYLabel,   m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->ktKappa_FCZLabel,   m_gn,0 );
  t->requiresVar( Task::NewDW, lb->rho_CCLabel,        m_gac,2 );

  t->computesVar( Slb->ktPhiOwn_FCXLabel );
  t->computesVar( Slb->ktPhiOwn_FCYLabel );
  t->computesVar( Slb->ktPhiOwn_FCZLabel );
  t->computesVar( Slb->ktPhiNei_FCXLabel );
  t->computesVar( Slb->ktPhiNei_FCYLabel );
  t->computesVar( Slb->ktPhiNei_FCZLabel );
  t->computesVar( Slb->ktUvol_FCXLabel );
  t->computesVar( Slb->ktUvol_FCYLabel );
  t->computesVar( Slb->ktUvol_FCZLabel );
  if( d_ktInterfaceDA ){
    t->computesVar( Slb->gasFaceFrac_FCXLabel );
    t->computesVar( Slb->gasFaceFrac_FCYLabel );
    t->computesVar( Slb->gasFaceFrac_FCZLabel );
    t->computesVar( Slb->daReconFace_FCXLabel );
    t->computesVar( Slb->daReconFace_FCYLabel );
    t->computesVar( Slb->daReconFace_FCZLabel );
    t->computesVar( Slb->daMergeFace_FCXLabel );
    t->computesVar( Slb->daMergeFace_FCYLabel );
    t->computesVar( Slb->daMergeFace_FCZLabel );
    if( d_cutRedistribute ){                     // classes for redistributeCutCells
      t->computesVar( Slb->cutRoomNext_CCLabel );
      t->computesVar( Slb->cutRedistClass_CCLabel );
      t->computesVar( Slb->cutOpenFaces_CCLabel );
      t->computesVar( Slb->sliverOut_CCLabel );
      t->requiresVar( Task::OldDW, lb->vel_CCLabel, m_gac, 2 );        // gas speed at a sliver's open faces
    }
  }

  sched->addTask(t, patches, ice_matls);
}

/* _____________________________________________________________________
 Task:      SPICE::scheduleComputeDelPressAndUpdatePressCC--
 Purpose:   Compute the change in pressure (delP) and add it to the
            equilibration pressure.  Note there could be a change in pressure
            due to changes in mass.
 Copied from ICE::scheduleComputeDelPressAndUpdatePressCC
_____________________________________________________________________*/
void SPICE::scheduleComputeDelPressAndUpdatePressCC(SchedulerP            & sched,
                                                  const PatchSet        * patches,
                                                  const MaterialSubset  * press_matl,
                                                  const MaterialSubset  * ice_matls,
                                                  const MaterialSubset  * mpm_matls,
                                                  const MaterialSet     * matls)
{
  //  ICE's task unless KT is on
  if( !d_useCentralUpwind ){
    d_ice->scheduleComputeDelPressAndUpdatePressCC( sched, patches, press_matl,
                                                    ice_matls, mpm_matls, matls );
    return;
  }

  printSchedule( patches, m_spice_tasks, " SPICE::scheduleComputeDelPressAndUpdatePressCC" );

  Task *task = scinew Task("SPICE::computeDelPressAndUpdatePressCC",this,
                           &SPICE::computeDelPressAndUpdatePressCC);


  Task::MaterialDomainSpec oims = Task::OutOfDomain;  //outside of ice matlSet.

  task->requiresVar( Task::OldDW, lb->timeStepLabel );
  task->requiresVar( Task::OldDW, lb->simulationTimeLabel );
  task->requiresVar( Task::OldDW, lb->delTLabel,getLevel(patches) );
  task->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,   m_gac,2 );
  task->requiresVar( Task::NewDW, lb->uvel_FCMELabel,     m_gac,2 );
  task->requiresVar( Task::NewDW, lb->vvel_FCMELabel,     m_gac,2 );
  task->requiresVar( Task::NewDW, lb->wvel_FCMELabel,     m_gac,2 );

  if( d_useCentralUpwind && d_ktPressureFlux ){
    // same ghost cells as uvel_FCME
    task->requiresVar( Task::NewDW, Slb->ktUvol_FCXLabel, ice_matls, m_gac,2 );
    task->requiresVar( Task::NewDW, Slb->ktUvol_FCYLabel, ice_matls, m_gac,2 );
    task->requiresVar( Task::NewDW, Slb->ktUvol_FCZLabel, ice_matls, m_gac,2 );
  }

  if( d_ktInterfaceDA ){
    // 2 ghost cells to get the high face of the patch's last cell
    task->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCXLabel, ice_matls, m_gac,2 );
    if( d_cutRedistribute ){
      task->requiresVar( Task::NewDW, Slb->sliverOut_CCLabel, ice_matls, m_gn,0 );
    }
    task->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCYLabel, ice_matls, m_gac,2 );
    task->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCZLabel, ice_matls, m_gac,2 );
    task->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, ice_matls, m_gn );
  }

  task->requiresVar( Task::NewDW, lb->sp_vol_CCLabel,     m_gn );
  task->requiresVar( Task::NewDW, lb->rho_CCLabel,        m_gn );
  task->requiresVar( Task::NewDW, lb->speedSound_CCLabel, m_gn );
  task->requiresVar( Task::NewDW, lb->sumKappaLabel,      press_matl,oims,m_gn );
  task->requiresVar( Task::NewDW, lb->press_equil_CCLabel,press_matl,oims,m_gn );
  //__________________________________
  if(d_ice->d_models.size() > 0){
    task->requiresVar( Task::NewDW, lb->modelMass_srcLabel, m_gn );
  }

  computesRequires_CustomBCs(task, TaskName::update_press_CC, lb, ice_matls,
                             d_ice->d_BC_globalVars);

  task->computesVar( lb->press_CCLabel,        press_matl, oims );
  task->computesVar( lb->delP_DilatateLabel,   press_matl, oims );
  task->computesVar( lb->delP_MassXLabel,      press_matl, oims );
  task->computesVar( lb->term2Label,           press_matl, oims );
  task->computesVar( lb->sum_rho_CCLabel,      press_matl, oims );
  task->computesVar( lb->vol_fracX_FCLabel );
  task->computesVar( lb->vol_fracY_FCLabel );
  task->computesVar( lb->vol_fracZ_FCLabel );

  //  face volume flux for the pressure work
  task->computesVar( Slb->volFlux_FCXLabel,    press_matl, oims );
  task->computesVar( Slb->volFlux_FCYLabel,    press_matl, oims );
  task->computesVar( Slb->volFlux_FCZLabel,    press_matl, oims );

  task->computesVar( VarLabel::find(abortTimeStep_name) );
  task->computesVar( VarLabel::find(recomputeTimeStep_name) );

  sched->addTask(task, patches, matls);
}

/* _____________________________________________________________________
 Task:   SPICE::scheduleComputePressFC--
 Purpose: Using the pressure compute the pressure at the cell faces
 Copied from ICE::scheduleComputePressFC
_____________________________________________________________________*/
void SPICE::scheduleComputePressFC( SchedulerP          & sched,
                                  const PatchSet      * patches,
                                  const MaterialSubset* press_matl,
                                  const MaterialSet   * matls)
{
  //  ICE's task unless the KT face pressure is on
  if( !( d_useCentralUpwind && d_ktFacePress ) ){
    d_ice->scheduleComputePressFC( sched, patches, press_matl, matls );
    return;
  }

  printSchedule( patches, m_spice_tasks, " SPICE::scheduleComputePressFC" );

  Task* task = scinew Task("SPICE::computePressFC",
                     this, &SPICE::computePressFC);

  Task::MaterialDomainSpec oims = Task::OutOfDomain;  //outside of ice matlSet.

  // the own/nei stencil needs 2 ghost cells
  int pressCCGhostCells = ( d_useCentralUpwind && d_ktFacePress ) ? 2 : 1;
  task->requiresVar( Task::NewDW,lb->press_CCLabel,   press_matl,oims, m_gac,pressCCGhostCells );
  task->requiresVar( Task::NewDW,lb->sum_rho_CCLabel, press_matl,oims, m_gac,1 );

  if( d_useCentralUpwind && d_ktFacePress ){
    // ICE-material variable in a pressure-material task
    task->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCXLabel, d_ktICE_matl, oims, m_gn,0 );
    task->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCYLabel, d_ktICE_matl, oims, m_gn,0 );
    task->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCZLabel, d_ktICE_matl, oims, m_gn,0 );
    if( d_ice->d_with_mpm ){
      task->requiresVar( Task::NewDW, Slb->ktOpen_FCXLabel, d_ktICE_matl, oims, m_gn,0 );
      task->requiresVar( Task::NewDW, Slb->ktOpen_FCYLabel, d_ktICE_matl, oims, m_gn,0 );
      task->requiresVar( Task::NewDW, Slb->ktOpen_FCZLabel, d_ktICE_matl, oims, m_gn,0 );
    }
    //  FSPICE cut cells.  Face variables need 2 ghost cells for the parallel faces at a patch edge
    if( d_ice->d_with_mpm && d_ktInterfaceDA ){
      task->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,          d_ktICE_matl, oims, m_gac,1 );
      task->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel,     d_ktICE_matl, oims, m_gac,2 );
      task->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel,     d_ktICE_matl, oims, m_gac,2 );
      task->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel,     d_ktICE_matl, oims, m_gac,2 );
      task->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCXLabel, d_ktICE_matl, oims, m_gn,0 );
      task->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCYLabel, d_ktICE_matl, oims, m_gn,0 );
      task->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCZLabel, d_ktICE_matl, oims, m_gn,0 );
      //  the wall's pressure on a covered face
      const MaterialSubset* mpm_mss = m_materialManager->allMaterials( "MPM" )->getUnion();
      task->requiresVar( Task::OldDW, lb->delTLabel, getLevel( patches ) );
      task->requiresVar( Task::OldDW, lb->vel_CCLabel,               d_ktICE_matl, oims, m_gac,1 );
      task->requiresVar( Task::NewDW, lb->rho_CCLabel,               d_ktICE_matl, oims, m_gac,1 );
      task->requiresVar( Task::NewDW, lb->speedSound_CCLabel,        d_ktICE_matl, oims, m_gac,1 );
      task->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel,    d_ktICE_matl, oims, m_gac,1 );
      task->requiresVar( Task::NewDW, lb->vel_CCLabel,               mpm_mss,      oims, m_gac,1 );
      task->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,          mpm_mss,      oims, m_gac,1 );
    }
  }

  task->computesVar( lb->pressX_FCLabel, press_matl, oims);
  task->computesVar( lb->pressY_FCLabel, press_matl, oims);
  task->computesVar( lb->pressZ_FCLabel, press_matl, oims);

  sched->addTask( task, patches, matls);
}

/* _____________________________________________________________________
 Task:     SPICE::scheduleViscousShearStress--
 Purpose:  ICE::scheduleViscousShearStress plus the viscous dissipation
 Copied from ICE::scheduleViscousShearStress
_____________________________________________________________________*/
void SPICE::scheduleViscousShearStress(SchedulerP        & sched,
                                     const PatchSet    * patches,
                                     const MaterialSet * ice_matls)
{
  printSchedule(patches, m_spice_tasks, " SPICE::scheduleViscousShearStress");

  Task* t = scinew Task("SPICE::viscousShearStress",
                  this, &SPICE::viscousShearStress);

  if( d_ice->d_doFullShearStressTask ){
    t->requiresVar( Task::NewDW, lb->viscosityLabel,   m_gac, 2 );
    t->requiresVar( Task::NewDW, lb->velTau_CCLabel,   m_gac, 2 );
    t->requiresVar( Task::NewDW, lb->rho_CCLabel,      m_gac, 2 );
    t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel, m_gac, 2 );
    t->requiresVar( Task::NewDW, lb->isViscosityDefinedFlagLabel,
                                                    m_gn, 0 );

    //  FSPICE: no-slip solid surface
    if( d_ice->d_with_mpm ){
      const MaterialSubset* mpm_mss = m_materialManager->allMaterials( "MPM" )->getUnion();
      t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, m_gac, 2 );
      if( d_ktInterfaceDA ){                                    // cut-face weights
        t->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel, m_gac, 1 );
        t->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel, m_gac, 1 );
        t->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel, m_gac, 1 );
      }
      t->requiresVar( Task::NewDW, lb->vel_CCLabel,      mpm_mss, Task::OutOfDomain, m_gac, 1 );
      t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel, mpm_mss, Task::OutOfDomain, m_gac, 1 );
    }

    t->computesVar( lb->tau_X_FCLabel );
    t->computesVar( lb->tau_Y_FCLabel );
    t->computesVar( lb->tau_Z_FCLabel );
  }

  if( d_ice->d_turbulence ){
    t->requiresVar( Task::NewDW,lb->uvel_FCMELabel,    m_gac, 3 );
    t->requiresVar( Task::NewDW,lb->vvel_FCMELabel,    m_gac, 3 );
    t->requiresVar( Task::NewDW,lb->wvel_FCMELabel,    m_gac, 3 );
    t->computesVar( lb->turb_viscosity_CCLabel );
    t->computesVar( lb->total_viscosity_CCLabel );
  }

  if( d_ice->d_WallShearStressModel ){
    d_ice->d_WallShearStressModel->sched_AddComputeRequires( t, ice_matls->getUnion() );
  }

  t->computesVar( lb->viscous_src_CCLabel );
  t->computesVar( Slb->viscousHeat_CCLabel );
  sched->addTask(t, patches, ice_matls);
}

/* _____________________________________________________________________
 Task:     SPICE::scheduleAccumulateMomentumSourceSinks--
 Purpose:  Sum up all of the momentum sources or sinks
 Copied from ICE::scheduleAccumulateMomentumSourceSinks
_____________________________________________________________________*/
void
SPICE::scheduleAccumulateMomentumSourceSinks(SchedulerP           & sched,
                                           const PatchSet       * patches,
                                           const MaterialSubset * press_mss,
                                           const MaterialSubset * ice_mss,
                                           const MaterialSubset * mpm_mss,
                                           const MaterialSet    * matls)
{
  printSchedule( patches, m_spice_tasks, " SPICE::scheduleAccumulateMomentumSourceSinks" );

  Task* t = scinew Task("SPICE::accumulateMomentumSourceSinks",
            this, &SPICE::accumulateMomentumSourceSinks);

  Task::MaterialDomainSpec oims = Task::OutOfDomain;  //outside of ice matlSet.

  t->requiresVar( Task::OldDW, lb->delTLabel,getLevel(patches));
  t->requiresVar( Task::NewDW, lb->pressX_FCLabel,     press_mss, oims, m_gac,1);
  t->requiresVar( Task::NewDW, lb->pressY_FCLabel,     press_mss, oims, m_gac,1);
  t->requiresVar( Task::NewDW, lb->pressZ_FCLabel,     press_mss, oims, m_gac,1);
  t->requiresVar( Task::NewDW, lb->viscous_src_CCLabel, ice_mss,  m_gn,0);

  //  wall shear, interface owners are up to 3 cells outside the patch
  const bool shear = d_ice->d_with_mpm;
  const Ghost::GhostType gShear = shear ? m_gac : m_gn;
  t->requiresVar( Task::NewDW, lb->rho_CCLabel,         gShear, shear ? 2 : 0 );
  t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,    gShear, shear ? 4 : 0 );
  if( shear ){
    t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, ice_mss, m_gac, 6 );   // pairs + wall-property cell
    t->requiresVar( Task::NewDW, Slb->surfaceAreaN_CCLabel, ice_mss, m_gac, 3 );
    t->requiresVar( Task::NewDW, Slb->surfacePlane_CCLabel, ice_mss, m_gac, 3 );
    t->requiresVar( Task::NewDW, Slb->gasCentroid_CCLabel, ice_mss, m_gac, 4 );
    t->requiresVar( Task::NewDW, Slb->solidCentroid_CCLabel, ice_mss, m_gac, 4 );
    t->requiresVar( Task::OldDW, lb->vel_CCLabel,           ice_mss, m_gac, 5 );   // wall stencil
    t->requiresVar( Task::OldDW, lb->rho_CCLabel,           ice_mss, m_gac, 2 );
    t->requiresVar( Task::NewDW, lb->viscosityLabel,        ice_mss, m_gac, 6 );
    t->requiresVar( Task::NewDW, lb->vel_CCLabel,           mpm_mss, m_gac, 4 );
  }

  //  FSPICE cut cells: pressure force over the open part of the cell
  if( d_ice->d_with_mpm && d_ktInterfaceDA ){
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel, ice_mss, m_gac, 1 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel, ice_mss, m_gac, 1 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel, ice_mss, m_gac, 1 );
    t->requiresVar( Task::NewDW, lb->press_CCLabel,         press_mss, oims, m_gac, 1 );   // grad p
    t->requiresVar( Task::NewDW, lb->speedSound_CCLabel,    ice_mss, m_gn, 0 );            // rho c
    t->computesVar( Slb->cutWallPress_CCLabel, ice_mss );
  }

  t->computesVar( lb->mom_source_CCLabel );
  if( d_cutRedistribute ){
    t->computesVar( Slb->cutDeferredMom_CCLabel, ice_mss );
    t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, ice_mss, m_gn, 0 );
  }
  if( shear ){
    t->computesVar( Slb->interfaceShearForce_CCLabel, ice_mss );
  }
  sched->addTask(t, patches, matls);
}

/* _____________________________________________________________________
 Task:     scheduleAccumulateEnergySourceSinks--
 Purpose:  Accumulate all of the energy sources and sinks
 Copied from ICE::scheduleAccumulateEnergySourceSinks
_____________________________________________________________________*/
void SPICE::scheduleAccumulateEnergySourceSinks(SchedulerP          & sched,
                                              const PatchSet      * patches,
                                              const MaterialSubset* ice_mss,
                                              const MaterialSubset* mpm_mss,
                                              const MaterialSubset* press_mss,
                                              const MaterialSet   * matls)

{
  printSchedule( patches, m_spice_tasks, " SPICE::scheduleAccumulateEnergySourceSinks" );

  Task* t = scinew Task("SPICE::accumulateEnergySourceSinks",
                  this, &SPICE::accumulateEnergySourceSinks);

  Task::MaterialDomainSpec oims = Task::OutOfDomain;  //outside of ice matlSet.

  t->requiresVar( Task::OldDW, lb->simulationTimeLabel );
  t->requiresVar( Task::OldDW, lb->delTLabel, getLevel(patches) );
  t->requiresVar( Task::NewDW, lb->press_CCLabel,     press_mss,oims, m_gac,1 );
  t->requiresVar( Task::NewDW, lb->sum_rho_CCLabel,   press_mss,oims, m_gac,1 );
  t->requiresVar( Task::NewDW, lb->pressX_FCLabel,    press_mss,oims, m_gac,1 );
  t->requiresVar( Task::NewDW, lb->pressY_FCLabel,    press_mss,oims, m_gac,1 );
  t->requiresVar( Task::NewDW, lb->pressZ_FCLabel,    press_mss,oims, m_gac,1 );

  //  face volume flux of the pressure equation
  if( d_useCentralUpwind && !d_ice->d_impICE ){
    //  from SPICE's pressure task
    t->requiresVar( Task::NewDW, Slb->volFlux_FCXLabel, press_mss,oims, m_gac,1 );
    t->requiresVar( Task::NewDW, Slb->volFlux_FCYLabel, press_mss,oims, m_gac,1 );
    t->requiresVar( Task::NewDW, Slb->volFlux_FCZLabel, press_mss,oims, m_gac,1 );
  }
  else{
    //  ICE's pressure task or the implicit solve: rebuilt in the task
    t->requiresVar( Task::NewDW, lb->uvel_FCMELabel,    m_gac,1 );
    t->requiresVar( Task::NewDW, lb->vvel_FCMELabel,    m_gac,1 );
    t->requiresVar( Task::NewDW, lb->wvel_FCMELabel,    m_gac,1 );
    t->requiresVar( Task::NewDW, lb->vol_fracX_FCLabel, m_gac,1 );
    t->requiresVar( Task::NewDW, lb->vol_fracY_FCLabel, m_gac,1 );
    t->requiresVar( Task::NewDW, lb->vol_fracZ_FCLabel, m_gac,1 );
  }
  //  debug output
  if( m_spice_pressWork.active() && !d_ice->d_impICE ){
    t->requiresVar( Task::NewDW, lb->term2Label,        press_mss,oims, m_gn,0 );
  }
  //  heat of the wall shear
  const bool shear = d_ice->d_with_mpm;
  const int  gVel  = shear ? 5 : 1;   // wall stencil
  t->requiresVar( Task::OldDW, lb->vel_CCLabel,       ice_mss, m_gac,gVel );
  t->requiresVar( Task::NewDW, lb->f_theta_CCLabel,            m_gn );
  if(d_ice->d_with_mpm){
    //  time n velocity, computed by FSPICE::interpolateNCToCC_0
    t->requiresVar( Task::NewDW, lb->vel_CCLabel,     mpm_mss, m_gac,gVel );

    //  placeholder trace gas has no pressure work
    if( d_ktInterfaceDA ){
      t->requiresVar( Task::NewDW, Slb->solidInteriorP_CCLabel, ice_mss, m_gn );

      //  cut cells: the gas's own pressure work
      t->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCXLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCYLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCZLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->cutWallPress_CCLabel, ice_mss, m_gn,0 );   // pressure on the surface piece
      if( d_useCentralUpwind && d_ktPressureFlux ){
        t->requiresVar( Task::NewDW, Slb->ktUvol_FCXLabel,    ice_mss, m_gac,1 );
        t->requiresVar( Task::NewDW, Slb->ktUvol_FCYLabel,    ice_mss, m_gac,1 );
        t->requiresVar( Task::NewDW, Slb->ktUvol_FCZLabel,    ice_mss, m_gac,1 );
      } else {
        t->requiresVar( Task::NewDW, lb->uvel_FCMELabel,      ice_mss, m_gac,1 );
        t->requiresVar( Task::NewDW, lb->vvel_FCMELabel,      ice_mss, m_gac,1 );
        t->requiresVar( Task::NewDW, lb->wvel_FCMELabel,      ice_mss, m_gac,1 );
      }
    }
  }
  //  wall conduction, interface owners are up to 3 cells outside the patch
  const bool cond = d_ice->d_with_mpm;
  const int  gWide = ( cond || shear ) ? 2 : 1;
  const int  gFar  = ( cond || shear ) ? 4 : 1;
  t->requiresVar( Task::OldDW, lb->temp_CCLabel,      ice_mss, m_gac,( cond || shear ) ? 5 : 1 );   // wall stencil
  t->requiresVar( Task::NewDW, lb->thermalCondLabel,  ice_mss, m_gac,( cond || shear ) ? 6 : 1 );   // wall-property cell
  t->requiresVar( Task::NewDW, lb->rho_CCLabel,                m_gac,gWide );
  t->requiresVar( Task::NewDW, lb->sp_vol_CCLabel,             m_gac,1 );
  t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,           m_gac,gFar );
  if( cond || shear ){
    t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, ice_mss, m_gac, 6 );   // pairs + wall-property cell
    t->requiresVar( Task::NewDW, Slb->surfaceAreaN_CCLabel, ice_mss, m_gac, 3 );
    t->requiresVar( Task::NewDW, Slb->surfacePlane_CCLabel, ice_mss, m_gac, 3 );
    t->requiresVar( Task::NewDW, Slb->gasCentroid_CCLabel, ice_mss, m_gac, 4 );
    t->requiresVar( Task::NewDW, Slb->solidCentroid_CCLabel, ice_mss, m_gac, 4 );
    t->requiresVar( Task::OldDW, lb->rho_CCLabel,           ice_mss, m_gac, 2 );
  }
  if( cond ){
    t->requiresVar( Task::NewDW, lb->specific_heatLabel,    ice_mss, m_gac, 2 );
    t->requiresVar( Task::NewDW, lb->temp_CCLabel,          mpm_mss, m_gac, 4 );
  }
  if( shear ){
    t->requiresVar( Task::NewDW, lb->viscosityLabel,        ice_mss, m_gac, 6 );
  }

  //  viscous dissipation
  t->requiresVar( Task::NewDW, Slb->viscousHeat_CCLabel,       ice_mss, m_gn, 0 );

  t->computesVar( lb->int_eng_source_CCLabel );
  t->computesVar( lb->heatCond_src_CCLabel );
  if( cond ){
    t->computesVar( Slb->interfaceHeatRate_CCLabel, ice_mss );
  }
  if( d_cutRedistribute ){                     // heat shared with the neighbours (sharedPart)
    t->requiresVar( Task::NewDW, Slb->cutDeferredMom_CCLabel, ice_mss, m_gn, 0 );
    t->requiresVar( Task::NewDW, lb->mom_source_CCLabel,      ice_mss, m_gn, 0 );
    t->computesVar( Slb->cutDeferredHeat_CCLabel, ice_mss );
  }
  sched->addTask(t, patches, matls);
}

/* _____________________________________________________________________
 Task:     scheduleComputeLagrangianSpecificVolume--
 Purpose:
_____________________________________________________________________*/
void SPICE::scheduleComputeLagrangianSpecificVolume(SchedulerP            & sched,
                                                  const PatchSet        * patches,
                                                  const MaterialSubset  * ice_mss,
                                                  const MaterialSubset  * mpm_mss,
                                                  const MaterialSubset  * press_mss,
                                                  const MaterialSet     * matls)
{
  printSchedule( patches, m_spice_tasks, " SPICE::scheduleComputeLagrangianSpecificVolume" );

  Task* t = scinew Task("SPICE::computeLagrangianSpecificVolume",this,
                        &SPICE::computeLagrangianSpecificVolume);

  Task::MaterialDomainSpec oims = Task::OutOfDomain;  //outside of ice matlSet.

  t->requiresVar( Task::OldDW, lb->delTLabel,getLevel(patches));
  t->requiresVar( Task::NewDW, lb->rho_CCLabel,         m_gn );
  t->requiresVar( Task::NewDW, lb->sp_vol_CCLabel,      m_gn );
  t->requiresVar( Task::NewDW, lb->Tdot_CCLabel,        m_gn );
  t->requiresVar( Task::NewDW, lb->f_theta_CCLabel,     m_gn );
  t->requiresVar( Task::NewDW, lb->compressibilityLabel,m_gn );
  t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,    m_gac,1 );

  t->requiresVar( Task::OldDW, lb->temp_CCLabel,        ice_mss, m_gn );
  t->requiresVar( Task::NewDW, lb->specific_heatLabel,  ice_mss, m_gn );

  if( mpm_mss ){
    t->requiresVar( Task::NewDW, lb->temp_CCLabel,      mpm_mss, m_gn );
  }

  t->requiresVar( Task::NewDW, lb->delP_DilatateLabel,  press_mss,oims,m_gn );
  t->requiresVar( Task::NewDW, lb->press_CCLabel,       press_mss,oims,m_gn );
  if(d_ice->d_with_mpm){
   t->requiresVar( Task::NewDW,lb->TMV_CCLabel,       press_mss,oims, m_gn );
  }

  if(d_ice->d_models.size() > 0){
    t->requiresVar( Task::NewDW, lb->modelVol_srcLabel,    m_gn);
  }

  t->computesVar( lb->sp_vol_L_CCLabel );
  t->computesVar( lb->sp_vol_src_CCLabel );

  t->computesVar( VarLabel::find(abortTimeStep_name) );
  t->computesVar( VarLabel::find(recomputeTimeStep_name) );

  sched->addTask(t, patches, matls);
}

/* _____________________________________________________________________
 Task:     SPICE::schedulePitchCopyModelSources--
 Purpose:  PITCH sub-graph: copy the model sources from ParentNewDW.
           Must compute the same labels as ICE::zeroModelSources().
_____________________________________________________________________*/
void SPICE::schedulePitchCopyModelSources(SchedulerP        & sched,
                                         const LevelP      & level,
                                         const MaterialSet * matls)
{
  if(d_ice->d_models.size() != 0){

    printSchedule( level, m_spice_tasks, " SPICE::schedulePitchCopyModelSources" );

    Task* t = scinew Task("SPICE::pitchCopyModelSources",this,
                          &SPICE::pitchCopyModelSources);

    t->requiresVar( Task::ParentNewDW, lb->modelMass_srcLabel, m_gn,0 );
    t->requiresVar( Task::ParentNewDW, lb->modelMom_srcLabel,  m_gn,0 );
    t->requiresVar( Task::ParentNewDW, lb->modelEng_srcLabel,  m_gn,0 );
    t->requiresVar( Task::ParentNewDW, lb->modelVol_srcLabel,  m_gn,0 );

    t->computesVar( lb->modelMass_srcLabel );
    t->computesVar( lb->modelMom_srcLabel );
    t->computesVar( lb->modelEng_srcLabel );
    t->computesVar( lb->modelVol_srcLabel );

    //__________________________________
    // Model with transported variables.
    for(vector<ModelInterface*>::iterator m_iter  = d_ice->d_models.begin();
                                          m_iter != d_ice->d_models.end(); m_iter++){

      FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( *m_iter );

      if( fb_model && fb_model->d_transVars.size() ){
        for( auto& tvar : fb_model->d_transVars ){
          if(tvar->src){
            t->requiresVar( Task::ParentNewDW, tvar->src, tvar->matls, m_gn,0 );
            t->computesVar( tvar->src, tvar->matls );
          }
        }
      }
    }

    sched->addTask(t, level->eachPatch(), matls);
  }
}

/* _____________________________________________________________________
 Task:     SPICE::scheduleCapturePitchAdv0--
 Purpose:  Copy the first pass's advected state into the "*_adv0" labels for
           SPICE::pitchBlend
_____________________________________________________________________*/
void SPICE::scheduleCapturePitchAdv0(SchedulerP        & sched,
                                    const LevelP      & level,
                                    const MaterialSet * matls)
{
  printSchedule( level, m_spice_tasks, " SPICE::scheduleCapturePitchAdv0" );

  Task* t = scinew Task("SPICE::capturePitchAdv0", this, &SPICE::capturePitchAdv0);

  t->requiresVar( Task::NewDW, lb->mass_advLabel,   m_gn,0 );
  t->requiresVar( Task::NewDW, lb->mom_advLabel,    m_gn,0 );
  t->requiresVar( Task::NewDW, lb->eng_advLabel,    m_gn,0 );
  t->requiresVar( Task::NewDW, lb->sp_vol_advLabel, m_gn,0 );

  t->computesVar( Slb->mass_adv0Label );
  t->computesVar( Slb->mom_adv0Label );
  t->computesVar( Slb->eng_adv0Label );
  t->computesVar( Slb->sp_vol_adv0Label );

  int idx = 0;
  for( auto& model : d_ice->d_models ){
    FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
    if( fb_model ){
      for( auto& tvar : fb_model->d_transVars ){
        const VarLabel* adv0 = pitchTvarAdv0Label(idx);
        t->requiresVar( Task::NewDW, tvar->var_adv, tvar->matls, m_gn,0 );
        t->computesVar( adv0, tvar->matls );
      }
    }
  }

  sched->addTask(t, level->eachPatch(), matls);
}

/* _____________________________________________________________________
 Task:     SPICE::schedulePitchBlend--
 Purpose:  PITCH sub-graph: Crank-Nicolson blend of the advected state
           X^k = X^n + (1-theta)*(X_adv0 - X^n) + theta*(X_sub - X^{k-1})
_____________________________________________________________________*/
void SPICE::schedulePitchBlend(SchedulerP        & sched,
                              const LevelP      & level,
                              const MaterialSet * ice_matls)
{
  printSchedule( level, m_spice_tasks, " SPICE::schedulePitchBlend" );

  const MaterialSubset* ice_mss = ice_matls->getUnion();

  Task* t = scinew Task("SPICE::pitchBlend", this, &SPICE::pitchBlend);

  // X^n
  t->requiresVar( Task::ParentOldDW, lb->rho_CCLabel,     ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentOldDW, lb->vel_CCLabel,     ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentOldDW, lb->temp_CCLabel,    ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentOldDW, lb->sp_vol_CCLabel,  ice_mss, m_gn,0 );

  // X_adv0
  t->requiresVar( Task::ParentNewDW, Slb->mass_adv0Label,     ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentNewDW, Slb->mom_adv0Label,      ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentNewDW, Slb->eng_adv0Label,      ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentNewDW, Slb->sp_vol_adv0Label,   ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentNewDW, lb->specific_heatLabel, ice_mss, m_gn,0 );

  // X^{k-1}
  t->requiresVar( Task::OldDW, lb->rho_CCLabel,    ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->vel_CCLabel,    ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->temp_CCLabel,   ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->sp_vol_CCLabel, ice_mss, m_gn,0 );

  // cv of this iteration
  t->requiresVar( Task::NewDW, lb->specific_heatLabel, ice_mss, m_gn,0 );

  // X_sub, blended in place
  t->modifiesVar( lb->mass_advLabel );
  t->modifiesVar( lb->mom_advLabel );
  t->modifiesVar( lb->eng_advLabel );
  t->modifiesVar( lb->sp_vol_advLabel );

  int idx = 0;
  for( auto& model : d_ice->d_models ){
    FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
    if( fb_model ){
      for( auto& tvar : fb_model->d_transVars ){
        const VarLabel* adv0 = pitchTvarAdv0Label(idx);

        t->requiresVar( Task::ParentOldDW, tvar->var, tvar->matls, m_gn,0 );
        t->requiresVar( Task::ParentNewDW, adv0,      tvar->matls, m_gn,0 );
        t->requiresVar( Task::OldDW,       tvar->var, tvar->matls, m_gn,0 );
        t->modifiesVar( tvar->var_adv, tvar->matls );
      }
    }
  }

  sched->addTask(t, level->eachPatch(), ice_matls);
}

/* _____________________________________________________________________
 Task:     SPICE::schedulePitchResidual--
 Purpose:  PITCH sub-graph: max over the interior cells of |drho|/rho and |dT|/T,
           used for the optional <outerTolerance>
_____________________________________________________________________*/
void SPICE::schedulePitchResidual(SchedulerP        & sched,
                                 const LevelP      & level,
                                 const MaterialSet * ice_matls)
{
  printSchedule( level, m_spice_tasks, " SPICE::schedulePitchResidual" );

  Task* t = scinew Task("SPICE::pitchResidual", this, &SPICE::pitchResidual);

  t->requiresVar( Task::OldDW, lb->rho_CCLabel,  m_gn,0 );
  t->requiresVar( Task::OldDW, lb->temp_CCLabel, m_gn,0 );
  t->requiresVar( Task::NewDW, lb->rho_CCLabel,  m_gn,0 );
  t->requiresVar( Task::NewDW, lb->temp_CCLabel, m_gn,0 );

  if( d_ice->d_with_mpm ){
    // solid cells are skipped
    t->requiresVar( Task::ParentNewDW, lb->vol_frac_CCLabel, m_gn,0 );
    if( d_ktInterfaceDA ){
      t->requiresVar( Task::ParentNewDW, Slb->cutRoomEnd_CCLabel, m_gn,0 );
    }
  }

  t->computesVar( Slb->pitchResidualLabel );

  sched->addTask(t, level->eachPatch(), ice_matls);
}

/* _____________________________________________________________________
 Task:     SPICE::schedulePitchOuterLoop--
 Purpose:  Re-run the fluid chain in a sub-scheduler for the outer iterations
           k=1..nOuterCorrectors-1 and copy the final primitives back
_____________________________________________________________________*/
void SPICE::schedulePitchOuterLoop( SchedulerP & sched, const LevelP & level )
{
  if( d_pitchOuter < 2 ){
    return;
  }

  // compiling the outer taskgraph means the inner one must be recompiled too
  d_recompilePitchSched = true;

  printSchedule( level, m_spice_tasks, " SPICE::schedulePitchOuterLoop" );

  const MaterialSet* ice_matls = m_materialManager->allMaterials( "ICE" );
  const MaterialSet* all_matls = m_materialManager->allMaterials();
  const MaterialSubset* ice_mss = ice_matls->getUnion();

  Task* t = scinew Task("SPICE::pitchOuterLoop", this, &SPICE::pitchOuterLoop, level);
  t->hasSubScheduler();
  t->setType( Task::OncePerProc );

  t->requiresVar( Task::OldDW, lb->timeStepLabel );
  t->requiresVar( Task::OldDW, lb->simulationTimeLabel );
  t->requiresVar( Task::OldDW, lb->delTLabel, level.get_rep() );

  // u^n primitives
  t->requiresVar( Task::OldDW, lb->rho_CCLabel,    ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->vel_CCLabel,    ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->temp_CCLabel,   ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->sp_vol_CCLabel, ice_mss, m_gn,0 );
  if( d_ice->d_with_mpm ){
    // time-n pressure for pitchRestartSolidCells
    t->requiresVar( Task::OldDW, lb->press_CCLabel, d_ice->d_press_matl, m_gn,0 );
    // The following are only read in the sub-graph through ParentNewDW.
    // Require them here so they are not scrubbed.
    //
    // cut-cell surface geometry
    t->requiresVar( Task::NewDW, Slb->surfaceAreaN_CCLabel,  ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->surfacePlane_CCLabel,  ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->gasCentroid_CCLabel,   ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->solidCentroid_CCLabel, ice_mss, m_gn,0 );
  }
  if( d_ice->d_with_mpm && d_ktInterfaceDA ){
    // gas apertures
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel, ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel, ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel, ice_mss, m_gn,0 );
    // cells the surface enters in this step (pitchLeastGas)
    t->requiresVar( Task::NewDW, Slb->cutRoomEnd_CCLabel,   ice_mss, m_gn,0 );
  }

  // X_adv0
  t->requiresVar( Task::NewDW, Slb->mass_adv0Label,   ice_mss, m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->mom_adv0Label,    ice_mss, m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->eng_adv0Label,    ice_mss, m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->sp_vol_adv0Label, ice_mss, m_gn,0 );

  // model sources
  if( d_ice->d_models.size() != 0 ){
    t->requiresVar( Task::NewDW, lb->modelMass_srcLabel, m_gn,0 );
    t->requiresVar( Task::NewDW, lb->modelMom_srcLabel,  m_gn,0 );
    t->requiresVar( Task::NewDW, lb->modelEng_srcLabel,  m_gn,0 );
    t->requiresVar( Task::NewDW, lb->modelVol_srcLabel,  m_gn,0 );
  }

  // first iterate
  t->requiresVar( Task::NewDW, lb->specific_heatLabel, ice_mss,      m_gn,0 );
  t->requiresVar( Task::NewDW, lb->speedSound_CCLabel, ice_mss,      m_gn,0 );
  t->requiresVar( Task::NewDW, lb->press_CCLabel,      d_ice->d_press_matl, m_gn,0 );
  t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,   ice_mss,      m_gn,0 );

  // overwritten with the final iterate
  t->modifiesVar( lb->rho_CCLabel,    ice_mss );
  t->modifiesVar( lb->vel_CCLabel,    ice_mss );
  t->modifiesVar( lb->temp_CCLabel,   ice_mss );
  t->modifiesVar( lb->sp_vol_CCLabel, ice_mss );
  t->modifiesVar( lb->machLabel,      ice_mss );

  Task::MaterialDomainSpec oims = Task::OutOfDomain;
  t->modifiesVar( lb->press_CCLabel, d_ice->d_press_matl, oims );

  int idx = 0;
  for( auto& model : d_ice->d_models ){
    FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
    if( fb_model ){
      for( auto& tvar : fb_model->d_transVars ){
        const VarLabel* adv0 = pitchTvarAdv0Label(idx);

        t->requiresVar( Task::OldDW, tvar->var, tvar->matls, m_gn,0 );
        t->requiresVar( Task::NewDW, adv0,      tvar->matls, m_gn,0 );
        if(tvar->src){
          t->requiresVar( Task::NewDW, tvar->src, tvar->matls, m_gn,0 );
        }
        t->modifiesVar( tvar->var, tvar->matls );
      }
    }
  }

  // once per processor: the sub-graph execute() is collective
  const PatchSet * perProcPatches = m_loadBalancer->getPerProcessorPatchSet(level);

  // FSPICE: frozen-solid fields
  if( d_pitchRequiresHook ){
    d_pitchRequiresHook( t );
  }

  sched->addTask(t, perProcPatches, all_matls);
}

/* _____________________________________________________________________
 Task:      SPICE::cutWallGas
 Purpose:   Internal energy and specific volume of the gas at the wall's
            temperature, for the wall fit (CutWallFit.h)
_____________________________________________________________________  */
void SPICE::scheduleCutWallGas( SchedulerP        & sched,
                                const PatchSet    * patches,
                                const MaterialSet * ice_matls )
{
  if( !cutWallFitOn() ){
    return;
  }
  printSchedule( patches, m_spice_tasks, " SPICE::scheduleCutWallGas" );
  Task* t = scinew Task( "SPICE::cutWallGas", this, &SPICE::cutWallGas );
  t->requiresVar( Task::OldDW, lb->delTLabel, getLevel( patches ) );
  t->requiresVar( Task::OldDW, lb->temp_CCLabel,           m_gn, 0 );
  t->requiresVar( Task::NewDW, lb->Tdot_CCLabel,           m_gn, 0 );
  t->requiresVar( Task::NewDW, Slb->cutWallNormal_CCLabel, m_gn, 0 );
  t->requiresVar( Task::NewDW, Slb->cutWallTemp_CCLabel,   m_gn, 0 );
  t->requiresVar( Task::NewDW, lb->mass_L_CCLabel,         m_gn, 0 );
  t->requiresVar( Task::NewDW, lb->eng_L_ME_CCLabel,       m_gn, 0 );
  t->requiresVar( Task::NewDW, lb->sp_vol_L_CCLabel,       m_gn, 0 );
  t->requiresVar( Task::NewDW, lb->specific_heatLabel,     m_gn, 0 );
  for( auto& model : d_ice->d_models ){
    FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
    if( fb_model ){
      for( auto& tvar : fb_model->d_transVars ){
        t->requiresVar( Task::NewDW, tvar->var_Lagrangian, tvar->matls, m_gn, 0 );
      }
    }
  }
  t->computesVar( Slb->cutWallHeat_CCLabel );
  t->computesVar( Slb->cutWallSpVol_CCLabel );
  sched->addTask( t, patches, ice_matls );
}

void SPICE::cutWallGas( const ProcessorGroup *,
                        const PatchSubset    * patches,
                        const MaterialSubset * /*matls*/,
                        DataWarehouse        * old_dw,
                        DataWarehouse        * new_dw )
{
  delt_vartype delT;
  old_dw->get( delT, lb->delTLabel, getLevel( patches ) );
  const int indx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();

  FluidsBasedModel* eosOwner = nullptr;
  for( auto& model : d_ice->d_models ){
    FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
    if( fb_model && fb_model->ownsCaloricEOS( indx ) ){
      eosOwner = fb_model;
    }
  }

  for( int p = 0; p < patches->size(); p++ ){
    const Patch* patch = patches->get( p );
    printTask( patches, patch, m_spice_tasks, "SPICE::cutWallGas" );

    constCCVariable<double> tempOld, Tdot, wallTemp, mass_L, int_eng_L_ME, sp_vol_L, cv;
    constCCVariable<Vector> wallN;
    old_dw->get( tempOld,      lb->temp_CCLabel,           indx, patch, m_gn, 0 );
    new_dw->get( Tdot,         lb->Tdot_CCLabel,           indx, patch, m_gn, 0 );
    new_dw->get( wallN,        Slb->cutWallNormal_CCLabel, indx, patch, m_gn, 0 );
    new_dw->get( wallTemp,     Slb->cutWallTemp_CCLabel,   indx, patch, m_gn, 0 );
    new_dw->get( mass_L,       lb->mass_L_CCLabel,         indx, patch, m_gn, 0 );
    new_dw->get( int_eng_L_ME, lb->eng_L_ME_CCLabel,       indx, patch, m_gn, 0 );
    new_dw->get( sp_vol_L,     lb->sp_vol_L_CCLabel,       indx, patch, m_gn, 0 );
    new_dw->get( cv,           lb->specific_heatLabel,     indx, patch, m_gn, 0 );

    CCVariable<double> heatWall, spVolWall;
    new_dw->allocateAndPut( heatWall,  Slb->cutWallHeat_CCLabel,  indx, patch );
    new_dw->allocateAndPut( spVolWall, Slb->cutWallSpVol_CCLabel, indx, patch );
    heatWall.initialize( 0.0 );
    spVolWall.initialize( 0.0 );

    CCVariable<double> es;
    if( eosOwner ){
      //  no surface near: the gas's own temperature
      CCVariable<double> tempAt;
      new_dw->allocateTemporary( tempAt, patch );
      new_dw->allocateTemporary( es,     patch );
      for( CellIterator iter = patch->getCellIterator(); !iter.done(); iter++ ){
        const IntVector c = *iter;
        tempAt[c] = ( wallN[c].length2() > 0.0 ) ? wallTemp[c] : tempOld[c];
      }
      eosOwner->computeSensibleEnergy( es, tempAt, patch->getCellIterator(), patch, new_dw,
                                       FluidsBasedModel::YForm::Lagrangian, indx );
    }

    for( CellIterator iter = patch->getCellIterator(); !iter.done(); iter++ ){
      const IntVector c = *iter;
      if( !( wallN[c].length2() > 0.0 && mass_L[c] > 0.0 ) ){
        continue;
      }
      if( eosOwner ){
        heatWall[c]  = es[c];
        spVolWall[c] = sp_vol_L[c]/mass_L[c]*wallTemp[c]/( tempOld[c] + Tdot[c]*delT );
      } else {
        heatWall[c]  = cv[c]*wallTemp[c];
        spVolWall[c] = sp_vol_L[c]*heatWall[c]/int_eng_L_ME[c];
      }
    }
  }
}

/* _____________________________________________________________________
 Task:     scheduleAdvectAndAdvanceInTime--
 Purpose:  Advect the conserved quantities, mass, momentum, energy
           specific volume and any passive scalar variables.
 Copied from ICE::scheduleAdvectAndAdvanceInTime
_____________________________________________________________________*/
void SPICE::scheduleAdvectAndAdvanceInTime(SchedulerP     & sched,
                                    const PatchSet      * patches,
                                    const MaterialSubset* ice_matlsub,
                                    const MaterialSet   * ice_matls)
{
  scheduleCutWallGas( sched, patches, ice_matls );              // gas at the wall for the wall fit

  printSchedule( patches, m_spice_tasks, " SPICE::scheduleAdvectAndAdvanceInTime" );

  Task* t = scinew Task("SPICE::advectAndAdvanceInTime",this,
                        &SPICE::advectAndAdvanceInTime);


  t->requiresVar( Task::OldDW, lb->delTLabel,getLevel(patches));
  t->requiresVar( Task::NewDW, lb->uvel_FCMELabel,   m_gac,2 );
  t->requiresVar( Task::NewDW, lb->vvel_FCMELabel,   m_gac,2 );
  t->requiresVar( Task::NewDW, lb->wvel_FCMELabel,   m_gac,2 );
  //  the wall fit needs both sides of a ghost cell's faces
  const int nFit = cutWallFitOn() ? 3 : 2;
  t->requiresVar( Task::NewDW, lb->mom_L_ME_CCLabel, m_gac,nFit );
  t->requiresVar( Task::NewDW, lb->mass_L_CCLabel,   m_gac,nFit );
  t->requiresVar( Task::NewDW, lb->eng_L_ME_CCLabel, m_gac,nFit );
  t->requiresVar( Task::NewDW, lb->sp_vol_L_CCLabel, m_gac,2 );

  if( d_useCentralUpwind ){
    // 2 ghost cells to get the high face of the last cell
    t->requiresVar( Task::NewDW, Slb->ktPhiOwn_FCXLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->ktPhiOwn_FCYLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->ktPhiOwn_FCZLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->ktPhiNei_FCXLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->ktPhiNei_FCYLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->ktPhiNei_FCZLabel, m_gac,2 );
    if( d_ktInterfaceDA ){
      t->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCXLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCYLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCZLabel, m_gac,2 );
      // interface faces with reconstructed values
      t->requiresVar( Task::NewDW, Slb->daReconFace_FCXLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->daReconFace_FCYLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->daReconFace_FCZLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, m_gac,nFit );
      // small-cell merging
      t->requiresVar( Task::NewDW, Slb->daMergeFace_FCXLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->daMergeFace_FCYLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->daMergeFace_FCZLabel, m_gac,2 );
    }
  }

  //  wall fit
  if( cutWallFitOn() ){
    t->requiresVar( Task::NewDW, Slb->cutWallNormal_CCLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->cutWallPlane_CCLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->cutWallVel_CCLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->cutWallHeat_CCLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->cutWallSpVol_CCLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->gasCentroid_CCLabel, m_gac,nFit );
    t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCXLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCYLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCZLabel, m_gac,2 );
    t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,     m_gac,nFit );
  }
  if(d_ice->d_doRefluxing){
    d_ice->computesRequires_AMR_Refluxing(t, ice_matls);
  }

  t->computesVar( lb->mass_advLabel );
  t->computesVar( lb->mom_advLabel );
  t->computesVar( lb->eng_advLabel );
  t->computesVar( lb->sp_vol_advLabel );
  if( d_cutRedistribute ){                         // advected changes
    t->computesVar( Slb->cutDeltaMass_CCLabel );
    t->computesVar( Slb->cutDeltaMom_CCLabel );
    t->computesVar( Slb->cutDeltaEng_CCLabel );
    t->computesVar( Slb->cutDeltaSpVol_CCLabel );
  }
  //__________________________________
  // Model with transported variables.
  int cutIdx = 0;
  if(d_ice->d_models.size()){
    for(vector<ModelInterface*>::iterator m_iter  = d_ice->d_models.begin();
                                          m_iter != d_ice->d_models.end(); m_iter++){

      FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( *m_iter );

      if( fb_model && fb_model->d_transVars.size() ){

        vector<TransportedVariable*>::iterator t_iter;

        for(t_iter  = fb_model->d_transVars.begin();
            t_iter != fb_model->d_transVars.end(); t_iter++){
          TransportedVariable* tvar = *t_iter;

          t->requiresVar( Task::NewDW, tvar->var_Lagrangian, tvar->matls, m_gac, 2);
          t->computesVar( tvar->var_adv, tvar->matls);
          if( d_cutRedistribute ){
            t->computesVar( d_cutDeltaTvarLabels.at( cutIdx++ ), tvar->matls );
          }
        }
      }
    }
  }

  t->computesVar( VarLabel::find(abortTimeStep_name) );
  t->computesVar( VarLabel::find(recomputeTimeStep_name) );

  sched->addTask(t, patches, ice_matls);
}
/* _____________________________________________________________________
 Task:      SPICE::computeCentralWeights
 Purpose:   Kurganov-Tadmor face weights (alphaOwn, aSf) and the blending
            function kappa.  PIMPLE_KT_method.pdf Section 4
_____________________________________________________________________  */
void SPICE::computeCentralWeights(const ProcessorGroup  *,
                                const PatchSubset     * patches,
                                const MaterialSubset  * /*matls*/,
                                DataWarehouse         * old_dw,
                                DataWarehouse         * new_dw)
{
  using namespace Uintah::centralUpwind;

  for(int p = 0; p<patches->size(); p++){
    const Patch* patch = patches->get(p);
    printTask(patches, patch, m_spice_tasks, "SPICE::computeCentralWeights" );

    Vector dx = patch->dCell();
    const Level* level = getLevel(patches);
    IntVector lo, hi;
    level->findCellIndexRange(lo, hi);
    IntVector periodic = level->getPeriodicBoundaries();

    delt_vartype delT;
    old_dw->get(delT, lb->delTLabel, level);

    vector<IntVector> adj_offset(3);
    adj_offset[0] = IntVector(-1, 0, 0);    // X faces
    adj_offset[1] = IntVector(0, -1, 0);    // Y faces
    adj_offset[2] = IntVector(0,  0, -1);   // Z faces

    unsigned int numMatls = m_materialManager->getNumMatls( "ICE" );
    for(unsigned int m = 0; m < numMatls; m++) {
      ICEMaterial* ice_matl = (ICEMaterial*) m_materialManager->getMaterial( "ICE", m );
      int indx = ice_matl->getDWIndex();

      constCCVariable<double> rho_CC;
      constCCVariable<double> speedSound;
      constCCVariable<Vector> vel_CC;
      new_dw->get( rho_CC,     lb->rho_CCLabel,        indx,patch,m_gac,2 );
      new_dw->get( speedSound, lb->speedSound_CCLabel, indx,patch,m_gac,2 );
      old_dw->get( vel_CC,     lb->vel_CCLabel,        indx,patch,m_gac,2 );

      SFCXVariable<double> alphaOwnX, aSfX, kappaX;
      SFCYVariable<double> alphaOwnY, aSfY, kappaY;
      SFCZVariable<double> alphaOwnZ, aSfZ, kappaZ;

      new_dw->allocateAndPut( alphaOwnX, Slb->ktAlphaOwn_FCXLabel, indx,patch );
      new_dw->allocateAndPut( alphaOwnY, Slb->ktAlphaOwn_FCYLabel, indx,patch );
      new_dw->allocateAndPut( alphaOwnZ, Slb->ktAlphaOwn_FCZLabel, indx,patch );
      new_dw->allocateAndPut( aSfX,      Slb->ktaSf_FCXLabel,      indx,patch );
      new_dw->allocateAndPut( aSfY,      Slb->ktaSf_FCYLabel,      indx,patch );
      new_dw->allocateAndPut( aSfZ,      Slb->ktaSf_FCZLabel,      indx,patch );
      new_dw->allocateAndPut( kappaX,    Slb->ktKappa_FCXLabel,    indx,patch );
      new_dw->allocateAndPut( kappaY,    Slb->ktKappa_FCYLabel,    indx,patch );
      new_dw->allocateAndPut( kappaZ,    Slb->ktKappa_FCZLabel,    indx,patch );

      // FSPICE only
      constCCVariable<double> vol_frac;
      SFCXVariable<double>    openX;
      SFCYVariable<double>    openY;
      SFCZVariable<double>    openZ;
      if( d_ice->d_with_mpm ){
        new_dw->get( vol_frac, lb->vol_frac_CCLabel, indx,patch,m_gac,1 );
        new_dw->allocateAndPut( openX, Slb->ktOpen_FCXLabel, indx,patch );
        new_dw->allocateAndPut( openY, Slb->ktOpen_FCYLabel, indx,patch );
        new_dw->allocateAndPut( openZ, Slb->ktOpen_FCZLabel, indx,patch );
      }

      // initialize the whole array
      IntVector lowIndex(patch->getExtraSFCXLowIndex());
      alphaOwnX.initialize( 0.5, lowIndex, patch->getExtraSFCXHighIndex() );
      alphaOwnY.initialize( 0.5, lowIndex, patch->getExtraSFCYHighIndex() );
      alphaOwnZ.initialize( 0.5, lowIndex, patch->getExtraSFCZHighIndex() );
      aSfX.initialize( 0.0, lowIndex, patch->getExtraSFCXHighIndex() );
      aSfY.initialize( 0.0, lowIndex, patch->getExtraSFCYHighIndex() );
      aSfZ.initialize( 0.0, lowIndex, patch->getExtraSFCZHighIndex() );
      kappaX.initialize( 1.0, lowIndex, patch->getExtraSFCXHighIndex() );
      kappaY.initialize( 1.0, lowIndex, patch->getExtraSFCYHighIndex() );
      kappaZ.initialize( 1.0, lowIndex, patch->getExtraSFCZHighIndex() );
      if( d_ice->d_with_mpm ){
        openX.initialize( 1.0, lowIndex, patch->getExtraSFCXHighIndex() );
        openY.initialize( 1.0, lowIndex, patch->getExtraSFCYHighIndex() );
        openZ.initialize( 1.0, lowIndex, patch->getExtraSFCZHighIndex() );
      }

      //__________________________________
      //  X,Y,Z faces: same range as computeVelFace
      for( int dir = 0; dir < 3; dir++ ){
        CellIterator it = (dir==0) ? patch->getSFCXIterator() :
                          (dir==1) ? patch->getSFCYIterator() :
                                     patch->getSFCZIterator();
        for(; !it.done(); it++){
          IntVector N   = *it;                     // "nei" cell
          IntVector P   = N + adj_offset[dir];      // "own" cell
          IntVector Pm1 = P + adj_offset[dir];
          IntVector Np1 = N - adj_offset[dir];

          bool firstOrderOwn, firstOrderNei;
          centralUpwind::ktStencilFlags(Pm1, Np1, dir, lo, hi, periodic,
                        firstOrderOwn, firstOrderNei);

          // qm1/qp2 are not used on a first order side, but stay inside the array
          const IntVector & Pm1Safe = firstOrderOwn ? P : Pm1;
          const IntVector & Np1Safe = firstOrderNei ? N : Np1;

          double uOwn, uNei, cOwn, cNei;
          ownNei( vel_CC[Pm1Safe][dir], vel_CC[P][dir], vel_CC[N][dir], vel_CC[Np1Safe][dir],
                 d_ktLimiter, firstOrderOwn, firstOrderNei, uOwn, uNei );
          ownNei( speedSound[Pm1Safe], speedSound[P], speedSound[N], speedSound[Np1Safe],
                 d_ktLimiter, firstOrderOwn, firstOrderNei, cOwn, cNei );

          double alphaOwn, aSf, amax;
          weights( uOwn, uNei, cOwn, cNei, d_ktScheme, alphaOwn, aSf, amax );

          double alphaNei = 1.0 - alphaOwn;
          const double tiny = 1.0e-100;         // d_ice->d_SMALL_NUM
          double maF  = std::fabs( alphaOwn*uOwn + alphaNei*uNei ) /
                       std::max( alphaOwn*cOwn + alphaNei*cNei, tiny );
          double coAc = amax*delT/dx[dir];
          double kappaVal = kappa( maF, coAc, d_ktKappaMode );

          if( d_ice->d_with_mpm ){
            // FSPICE: KT only acts between open gas cells.  w = 0 is the stock ICE upwind flux.
            const double s    = d_ktSolidCellFrac;
            const double fMin = std::min( vol_frac[P], vol_frac[N] );
            double w = ( fMin - (1.0 - 10.0*s) )/( 9.0*s );
            w = std::min( 1.0, std::max( 0.0, w ) );
            kappaVal *= w;
            if( dir == 0 ){ openX[N] = w; } else if( dir == 1 ){ openY[N] = w; } else { openZ[N] = w; }
          }

          if( dir == 0 ){
            alphaOwnX[N] = alphaOwn;  aSfX[N] = aSf;  kappaX[N] = kappaVal;
          } else if( dir == 1 ){
            alphaOwnY[N] = alphaOwn;  aSfY[N] = aSf;  kappaY[N] = kappaVal;
          } else {
            alphaOwnZ[N] = alphaOwn;  aSfZ[N] = aSf;  kappaZ[N] = kappaVal;
          }
        }
      }
    } // matls loop
  }  // patch loop
}

/* _____________________________________________________________________
 Task:      SPICE::predictCutRoom
 Purpose:   FSPICE: gas room of each cell at the end of the step, from the
            motion of the surface.  The solid's volume in c changes at
            dV_s/dt = u_s . sum_f alpha_f A_f n_f      (outward face normals)
            What a surface sweeps beyond its cell goes to the next cell.
_____________________________________________________________________  */
void SPICE::predictCutRoom( const ProcessorGroup *,
                            const PatchSubset    * patches,
                            const MaterialSubset * /*matls*/,
                            DataWarehouse        * old_dw,
                            DataWarehouse        * new_dw )
{
  const Level* level = getLevel( patches );
  IntVector loI, hiI;
  level->findInteriorCellIndexRange( loI, hiI );
  const IntVector periodic = level->getPeriodicBoundaries();
  const IntVector unit[3]  = { IntVector(1,0,0), IntVector(0,1,0), IntVector(0,0,1) };
  auto interiorCell = [&]( const IntVector & c ) -> bool {
    for( int k = 0; k < 3; k++ ){
      if( periodic[k] == 0 && ( c[k] < loI[k] || c[k] >= hiI[k] ) ){
        return false;
      }
    }
    return true;
  };
  delt_vartype delT;
  old_dw->get( delT, lb->delTLabel, level );

  for( int p = 0; p < patches->size(); p++ ){
    const Patch* patch = patches->get( p );
    printTask( patches, patch, m_spice_tasks, "SPICE::predictCutRoom" );
    const Vector dx      = patch->dCell();
    const double cellVol = dx.x()*dx.y()*dx.z();
    const double area[3] = { dx.y()*dx.z(), dx.x()*dx.z(), dx.x()*dx.y() };

    const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );
    std::vector< constCCVariable<Vector> > velS( numMPM );
    std::vector< constCCVariable<double> > vfS( numMPM );
    for( unsigned int i = 0; i < numMPM; i++ ){
      const int mi = m_materialManager->getMaterial( "MPM", i )->getDWIndex();
      new_dw->get( velS[i], lb->vel_CCLabel,      mi, patch, m_gac, 1 );
      new_dw->get( vfS[i],  lb->vol_frac_CCLabel, mi, patch, m_gac, 1 );
    }

    for( unsigned int m = 0; m < m_materialManager->getNumMatls( "ICE" ); m++ ){
      const int indx = m_materialManager->getMaterial( "ICE", m )->getDWIndex();
      constCCVariable<double> solidP;
      constSFCXVariable<double> aperX;
      constSFCYVariable<double> aperY;
      constSFCZVariable<double> aperZ;
      new_dw->get( solidP, Slb->solidVolFracP_CCLabel, indx, patch, m_gac, 2 );
      new_dw->get( aperX,  Slb->gasAperture_FCXLabel,  indx, patch, m_gac, 2 );
      new_dw->get( aperY,  Slb->gasAperture_FCYLabel,  indx, patch, m_gac, 2 );
      new_dw->get( aperZ,  Slb->gasAperture_FCZLabel,  indx, patch, m_gac, 2 );
      auto aperture = [&]( const int k, const IntVector & f ) -> double {
        return ( k == 0 ) ? aperX[f] : ( k == 1 ) ? aperY[f] : aperZ[f];
      };
      CCVariable<double> roomEnd;
      new_dw->allocateAndPut( roomEnd, Slb->cutRoomEnd_CCLabel, indx, patch );
      for( CellIterator it( roomEnd.getLowIndex(), roomEnd.getHighIndex() ); !it.done(); it++ ){
        roomEnd[*it] = 1.0 - solidP[*it];
      }
      //  room at the end of the step, not clipped.  u: the solid's velocity,
      //  sweeps: part of the cell swept along x, y and z, > 0 covered, < 0 uncovered
      auto moved = [&]( const IntVector & c, Vector & u, Vector & sweeps ) -> double {
        const double r = 1.0 - solidP[c];
        double vf = 0.0;
        u = Vector( 0.0, 0.0, 0.0 );
        sweeps = Vector( 0.0, 0.0, 0.0 );
        if( !( solidP[c] > 0.0 ) ){
          return r;
        }
        for( unsigned int i = 0; i < numMPM; i++ ){
          vf += vfS[i][c];
          u  += velS[i][c]*vfS[i][c];
        }
        if( !( vf > 0.0 ) ){
          return r;
        }
        u /= vf;
        for( int k = 0; k < 3; k++ ){
          sweeps[k] = delT*u[k]*area[k]*( aperture( k, c + unit[k] ) - aperture( k, c ) )/cellVol;
        }
        return r - ( sweeps[0] + sweeps[1] + sweeps[2] );
      };
      //  swept beyond the neighbour, > 0: room, < 0: solid
      CCVariable<double> fromNext;
      new_dw->allocateTemporary( fromNext, patch );
      fromNext.initialize( 0.0 );
      for( CellIterator it( patch->getCellLowIndex() - IntVector(1,1,1), patch->getCellHighIndex() + IntVector(1,1,1) ); !it.done(); it++ ){
        const IntVector b = *it;
        if( !interiorCell( b ) ){
          continue;
        }
        Vector u, sweeps;
        const double r = moved( b, u, sweeps );
        if( patch->containsCell( b ) ){
          roomEnd[b] = std::min( 1.0, std::max( 0.0, r ) );
        }
        if( r >= 0.0 && r <= 1.0 ){
          continue;
        }
        const double rest = ( r < 0.0 ) ? r : r - 1.0;
        double w[3] = { 0.0, 0.0, 0.0 };
        double sum  = 0.0;
        for( int k = 0; k < 3; k++ ){
          const IntVector n = ( u[k] > 0.0 ) ? b + unit[k] : b - unit[k];
          if( sweeps[k]*rest < 0.0 && interiorCell( n ) && ( ( rest < 0.0 ) ? solidP[n] < 1.0 : solidP[n] > 0.0 ) ){
            w[k] = std::fabs( sweeps[k] );
            sum += w[k];
          }
        }
        for( int k = 0; k < 3; k++ ){
          const IntVector n = ( u[k] > 0.0 ) ? b + unit[k] : b - unit[k];
          if( w[k] > 0.0 && patch->containsCell( n ) ){
            fromNext[n] += rest*w[k]/sum;
          }
        }
      }
      for( CellIterator it = patch->getCellIterator(); !it.done(); it++ ){
        const IntVector c = *it;
        if( fromNext[c] != 0.0 ){
          roomEnd[c] = std::min( 1.0, std::max( 0.0, roomEnd[c] + fromNext[c] ) );
        }
      }
    }
  }
}

/* _____________________________________________________________________
 Task:      SPICE::computeCentralFluxes
 Purpose:   KT mass fluxes (phiOwn, phiNei) and face velocity ktUvol_FC.
            PIMPLE_KT_method.pdf Section 5.
            For the cut cells see "Cut-cell transport" in SPICE/CLAUDE.md
_____________________________________________________________________  */
void SPICE::computeCentralFluxes(const ProcessorGroup  *,
                               const PatchSubset     * patches,
                               const MaterialSubset  * /*matls*/,
                               DataWarehouse         * old_dw,
                               DataWarehouse         * new_dw)
{
  using namespace Uintah::centralUpwind;

  for(int p = 0; p<patches->size(); p++){
    const Patch* patch = patches->get(p);
    printTask(patches, patch, m_spice_tasks, "SPICE::computeCentralFluxes" );

    vector<IntVector> adj_offset(3);
    adj_offset[0] = IntVector(-1, 0, 0);
    adj_offset[1] = IntVector(0, -1, 0);
    adj_offset[2] = IntVector(0,  0, -1);

    unsigned int numMatls = m_materialManager->getNumMatls( "ICE" );
    for(unsigned int m = 0; m < numMatls; m++) {
      ICEMaterial* ice_matl = (ICEMaterial*) m_materialManager->getMaterial( "ICE", m );
      int indx = ice_matl->getDWIndex();

      constSFCXVariable<double> uvel_FC, alphaOwnX, aSfX, kappaX;
      constSFCYVariable<double> vvel_FC, alphaOwnY, aSfY, kappaY;
      constSFCZVariable<double> wvel_FC, alphaOwnZ, aSfZ, kappaZ;
      constCCVariable<double>   rho_CC;

      // must match scheduleComputeCentralFluxes
      const Ghost::GhostType gFC = d_ktInterfaceDA ? m_gac : m_gn;
      const int              nFC = d_ktInterfaceDA ? 2 : 0;
      new_dw->get( uvel_FC,   lb->uvel_FCMELabel,      indx,patch,gFC,nFC );
      new_dw->get( vvel_FC,   lb->vvel_FCMELabel,      indx,patch,gFC,nFC );
      new_dw->get( wvel_FC,   lb->wvel_FCMELabel,      indx,patch,gFC,nFC );
      new_dw->get( alphaOwnX, Slb->ktAlphaOwn_FCXLabel,  indx,patch,m_gn,0 );
      new_dw->get( alphaOwnY, Slb->ktAlphaOwn_FCYLabel,  indx,patch,m_gn,0 );
      new_dw->get( alphaOwnZ, Slb->ktAlphaOwn_FCZLabel,  indx,patch,m_gn,0 );
      new_dw->get( aSfX,      Slb->ktaSf_FCXLabel,       indx,patch,m_gn,0 );
      new_dw->get( aSfY,      Slb->ktaSf_FCYLabel,       indx,patch,m_gn,0 );
      new_dw->get( aSfZ,      Slb->ktaSf_FCZLabel,       indx,patch,m_gn,0 );
      new_dw->get( kappaX,    Slb->ktKappa_FCXLabel,     indx,patch,m_gn,0 );
      new_dw->get( kappaY,    Slb->ktKappa_FCYLabel,     indx,patch,m_gn,0 );
      new_dw->get( kappaZ,    Slb->ktKappa_FCZLabel,     indx,patch,m_gn,0 );
      new_dw->get( rho_CC,    lb->rho_CCLabel,          indx,patch,m_gac,2 );

      SFCXVariable<double> phiOwnX, phiNeiX, uVolX;
      SFCYVariable<double> phiOwnY, phiNeiY, uVolY;
      SFCZVariable<double> phiOwnZ, phiNeiZ, uVolZ;

      new_dw->allocateAndPut( phiOwnX, Slb->ktPhiOwn_FCXLabel, indx,patch );
      new_dw->allocateAndPut( phiOwnY, Slb->ktPhiOwn_FCYLabel, indx,patch );
      new_dw->allocateAndPut( phiOwnZ, Slb->ktPhiOwn_FCZLabel, indx,patch );
      new_dw->allocateAndPut( phiNeiX, Slb->ktPhiNei_FCXLabel, indx,patch );
      new_dw->allocateAndPut( phiNeiY, Slb->ktPhiNei_FCYLabel, indx,patch );
      new_dw->allocateAndPut( phiNeiZ, Slb->ktPhiNei_FCZLabel, indx,patch );
      new_dw->allocateAndPut( uVolX,   Slb->ktUvol_FCXLabel,   indx,patch );
      new_dw->allocateAndPut( uVolY,   Slb->ktUvol_FCYLabel,   indx,patch );
      new_dw->allocateAndPut( uVolZ,   Slb->ktUvol_FCZLabel,   indx,patch );

      IntVector lowIndex(patch->getExtraSFCXLowIndex());
      phiOwnX.initialize( 0.0, lowIndex, patch->getExtraSFCXHighIndex() );
      phiOwnY.initialize( 0.0, lowIndex, patch->getExtraSFCYHighIndex() );
      phiOwnZ.initialize( 0.0, lowIndex, patch->getExtraSFCZHighIndex() );
      phiNeiX.initialize( 0.0, lowIndex, patch->getExtraSFCXHighIndex() );
      phiNeiY.initialize( 0.0, lowIndex, patch->getExtraSFCYHighIndex() );
      phiNeiZ.initialize( 0.0, lowIndex, patch->getExtraSFCZHighIndex() );
      uVolX.initialize( 0.0, lowIndex, patch->getExtraSFCXHighIndex() );
      uVolY.initialize( 0.0, lowIndex, patch->getExtraSFCYHighIndex() );
      uVolZ.initialize( 0.0, lowIndex, patch->getExtraSFCZHighIndex() );

      const Level* level = getLevel(patches);
      IntVector lo, hi;
      level->findCellIndexRange(lo, hi);
      IntVector periodic = level->getPeriodicBoundaries();
      IntVector loI, hiI;                     // interior cells
      level->findInteriorCellIndexRange(loI, hiI);
      const double tiny = 1.0e-100;             // d_ice->d_SMALL_NUM

      //__________________________________
      //  donorAcceptor inputs/outputs
      constSFCXVariable<double> openX;
      constSFCYVariable<double> openY;
      constSFCZVariable<double> openZ;
      constCCVariable<double>   volFrac;        // gas
      constCCVariable<Vector>   gasVel;         // at the start of the step
      constCCVariable<double>   pressEq;        // from EqPress
      constCCVariable<double>   gasSound;
      constCCVariable<double>   solidP;         // solid fraction from the particles
      constCCVariable<double>   rhoN;           // time-n gas density
      constSFCXVariable<double> aperX;          // open fraction of each face
      constSFCYVariable<double> aperY;
      constSFCZVariable<double> aperZ;
      SFCXVariable<double>      gasFracX;
      SFCYVariable<double>      gasFracY;
      SFCZVariable<double>      gasFracZ;
      SFCXVariable<double>      reconX;
      SFCYVariable<double>      reconY;
      SFCZVariable<double>      reconZ;
      SFCXVariable<double>      mergeX;
      SFCYVariable<double>      mergeY;
      SFCZVariable<double>      mergeZ;
      double delT = 0.0;
      Vector dx   = patch->dCell();
      const double cellVol = dx.x()*dx.y()*dx.z();
      const double area[3] = { dx.y()*dx.z(), dx.x()*dx.z(), dx.x()*dx.y() };

      if( d_ktInterfaceDA ){
        delt_vartype delT_var;
        old_dw->get( delT_var, lb->delTLabel, level );
        delT = delT_var;
        new_dw->get( openX,   Slb->ktOpen_FCXLabel,  indx,patch,m_gn,0 );
        new_dw->get( openY,   Slb->ktOpen_FCYLabel,  indx,patch,m_gn,0 );
        new_dw->get( openZ,   Slb->ktOpen_FCZLabel,  indx,patch,m_gn,0 );
        new_dw->get( volFrac, lb->vol_frac_CCLabel, indx,patch,m_gac,m_nCutGhost );
        new_dw->get( solidP,    Slb->solidVolFracP_CCLabel,  indx,patch,m_gac,m_nCutGhost );
        old_dw->get( rhoN,      lb->rho_CCLabel,             indx,patch,m_gac,m_nCutGhost );
        new_dw->get( pressEq,   lb->press_equil_CCLabel,     0,   patch,m_gac,2 );
        if( d_cutRedistribute ){
          old_dw->get( gasVel,  lb->vel_CCLabel,             indx,patch,m_gac,2 );
        }
        new_dw->get( gasSound,  lb->speedSound_CCLabel,      indx,patch,m_gac,2 );
        new_dw->get( aperX,     Slb->gasAperture_FCXLabel,   indx,patch,m_gac,m_nCutGhost );
        new_dw->get( aperY,     Slb->gasAperture_FCYLabel,   indx,patch,m_gac,m_nCutGhost );
        new_dw->get( aperZ,     Slb->gasAperture_FCZLabel,   indx,patch,m_gac,m_nCutGhost );
        new_dw->allocateAndPut( gasFracX, Slb->gasFaceFrac_FCXLabel, indx,patch );
        new_dw->allocateAndPut( gasFracY, Slb->gasFaceFrac_FCYLabel, indx,patch );
        new_dw->allocateAndPut( gasFracZ, Slb->gasFaceFrac_FCZLabel, indx,patch );
        gasFracX.initialize( -1.0, lowIndex, patch->getExtraSFCXHighIndex() );
        gasFracY.initialize( -1.0, lowIndex, patch->getExtraSFCYHighIndex() );
        gasFracZ.initialize( -1.0, lowIndex, patch->getExtraSFCZHighIndex() );
        new_dw->allocateAndPut( reconX, Slb->daReconFace_FCXLabel, indx,patch );
        new_dw->allocateAndPut( reconY, Slb->daReconFace_FCYLabel, indx,patch );
        new_dw->allocateAndPut( reconZ, Slb->daReconFace_FCZLabel, indx,patch );
        reconX.initialize( 0.0, lowIndex, patch->getExtraSFCXHighIndex() );
        reconY.initialize( 0.0, lowIndex, patch->getExtraSFCYHighIndex() );
        reconZ.initialize( 0.0, lowIndex, patch->getExtraSFCZHighIndex() );
        new_dw->allocateAndPut( mergeX, Slb->daMergeFace_FCXLabel, indx,patch );
        new_dw->allocateAndPut( mergeY, Slb->daMergeFace_FCYLabel, indx,patch );
        new_dw->allocateAndPut( mergeZ, Slb->daMergeFace_FCZLabel, indx,patch );
        mergeX.initialize( 0.0, lowIndex, patch->getExtraSFCXHighIndex() );
        mergeY.initialize( 0.0, lowIndex, patch->getExtraSFCYHighIndex() );
        mergeZ.initialize( 0.0, lowIndex, patch->getExtraSFCZHighIndex() );
      }

      const IntVector unit[3] = { IntVector(1,0,0), IntVector(0,1,0), IntVector(0,0,1) };

      //  face velocity, 0 outside the fetched window
      auto faceVel = [&]( int dir, const IntVector & f ) -> double {
        auto inside = [&]( const IntVector & l, const IntVector & h ){
          return f.x() >= l.x() && f.y() >= l.y() && f.z() >= l.z() &&
                 f.x() <  h.x() && f.y() <  h.y() && f.z() <  h.z();
        };
        if( dir == 0 ){ return inside( uvel_FC.getLowIndex(), uvel_FC.getHighIndex() ) ? uvel_FC[f] : 0.0; }
        if( dir == 1 ){ return inside( vvel_FC.getLowIndex(), vvel_FC.getHighIndex() ) ? vvel_FC[f] : 0.0; }
        return inside( wvel_FC.getLowIndex(), wvel_FC.getHighIndex() ) ? wvel_FC[f] : 0.0;
      };

      //__________________________________
      //  Gas transport at a solid (FSPICE), cut-cell finite-volume form:
      //      d(rho phi V)/dt + sum_f alpha_f rho_f u_f A_f = 0
      //  phi = 1 - s: gas room of the cell,  alpha_f: open fraction of the face.
      //  small cells:   mixed with, or filled from, their neighbours
      //  dead cells:    send their gas to their open neighbours
      //  slivers:       pass on what flows in
      //  trace gas:     placeholder inside the solid, not moved
      const double traceVolFrac = 1.0e-3;     // as in LODI2.cc, gasCombustion, FSPICE EqPress
      const double drainMax     = 0.5;
      const double keepFrac     = 1.0e-6;     // gas a closing cell keeps
      const double tinyRho      = ice_matl->getTinyRho();
      const double phiMix       = 0.5;
      const double phiMin       = 1.0 - d_ktCoveredSolid;   // a covered cell's room

      auto interiorCell = [&]( const IntVector & c ) -> bool {
        for( int k = 0; k < 3; k++ ){
          if( periodic[k] == 0 && ( c[k] < loI[k] || c[k] >= hiI[k] ) ){
            return false;
          }
        }
        return true;
      };
      auto aperture = [&]( int dir, const IntVector & f ) -> double {
        return ( dir == 0 ) ? aperX[f] : ( dir == 1 ) ? aperY[f] : aperZ[f];
      };
      auto gasReal = [&]( const IntVector & c ) -> bool { return volFrac[c] >= 10.0*traceVolFrac; };
      //  gas room at the end of the step
      constCCVariable<double> roomEnd;                  // SPICE::predictCutRoom
      if( d_ktInterfaceDA ){
        new_dw->get( roomEnd, Slb->cutRoomEnd_CCLabel, indx,patch,m_gac,m_nCutGhost );
      }
      auto roomNext = [&]( const IntVector & c ) -> double { return roomEnd[c]; };
      //  dead: covered by the surface at the end of the step.
      //  A cell whose room does not change is only dead below phiMin/2.
      auto dead    = [&]( const IntVector & c ) -> bool {
        if( !( interiorCell( c ) && solidP[c] > 0.0 ) ){
          return false;
        }
        const double r  = 1.0 - solidP[c];
        const double rN = roomNext( c );
        const double swept = std::fabs( rN - r );
        if( !( rN < phiMin ) ){
          return false;
        }
        const bool staticRoom = swept <= 1.0e-6;
        return !( staticRoom && r >= 0.5*phiMin );
      };
      auto closing = [&]( const IntVector & c ) -> bool { return dead( c ) && gasReal( c ); };
      auto openC   = [&]( const IntVector & c ) -> bool { return gasReal( c ) && !dead( c ); };
      //  a cut cell with real gas that is not closing is redistributed (redistributeCutCells)
      auto redistributed = [&]( const IntVector & c ) -> bool {
        return d_cutRedistribute && interiorCell( c ) && solidP[c] > 0.0 && gasReal( c ) && !dead( c );
      };
      //  sliver: a cell with too little room to hold real gas
      auto sliver  = [&]( const IntVector & c ) -> bool {
        if( !( interiorCell( c ) && solidP[c] > 0.0 && solidP[c] < 1.0 ) || gasReal( c ) ){
          return false;
        }
        const double rN = roomNext( c );
        return rN > 0.0 && ( rN < 10.0*traceVolFrac || dead( c ) );
      };
      //  small: a cell that is filled from, or mixed with, its neighbours
      auto small   = [&]( const IntVector & c ) -> bool {
        if( d_cutRedistribute ){
          return interiorCell( c ) && !gasReal( c ) && !dead( c ) && !sliver( c );
        }
        return interiorCell( c ) && solidP[c] > 0.0 && roomNext( c ) < phiMix && !dead( c );
      };
      auto target  = [&]( const IntVector & c ) -> bool {
        return interiorCell( c ) && openC( c ) && roomNext( c ) >= phiMix;
      };
      auto openNb = [&]( const IntVector & c ) -> bool { return interiorCell( c ) && openC( c ); };
      //  c's open area toward the cells pick() selects
      auto openArea = [&]( const IntVector & c, auto && pick ) -> double {
        double a = 0.0;
        for( int k = 0; k < 3; k++ ){
          const IntVector lo_nb = c - unit[k];
          const IntVector hi_nb = c + unit[k];
          if( pick( lo_nb ) ){
            a += aperture( k, c )*area[k];
          }
          if( pick( hi_nb ) ){
            a += aperture( k, hi_nb )*area[k];
          }
        }
        return a;
      };
      //  open area toward the targets, or toward all real gas where there are none
      auto feedArea = [&]( const IntVector & S ) -> double {
        const double a = openArea( S, target );
        return ( a > tiny || !d_cutRedistribute ) ? a : openArea( S, openNb );
      };
      auto feeds = [&]( const IntVector & T, const IntVector & S ) -> bool {
        return target( T ) || ( d_cutRedistribute && openNb( T ) && !( openArea( S, target ) > tiny ) );
      };
      //  a sliver passes the gas on if it has open faces
      auto passes  = [&]( const IntVector & c ) -> bool {
        return d_cutRedistribute && sliver( c ) && openArea( c, openNb ) > tiny;
      };
      //  a domain boundary face the gas leaves through
      auto outflowFace = [&]( const IntVector & c, int k, bool high ) -> bool {
        const IntVector nb = high ? c + unit[k] : c - unit[k];
        if( interiorCell( nb ) ){
          return false;
        }
        const double u = high ? faceVel( k, c + unit[k] ) : -faceVel( k, c );
        return u > 0.0;
      };
      if( d_cutRedistribute ){
        CCVariable<double> roomNextCC, redistClass;
        new_dw->allocateAndPut( roomNextCC,  Slb->cutRoomNext_CCLabel,    indx, patch );
        new_dw->allocateAndPut( redistClass, Slb->cutRedistClass_CCLabel, indx, patch );
        CCVariable<int> openFaces;
        new_dw->allocateAndPut( openFaces, Slb->cutOpenFaces_CCLabel, indx, patch );
        openFaces.initialize( 0 );
        roomNextCC.initialize( 1.0 );
        redistClass.initialize( 0.0 );
        CCVariable<Matrix3> sliverOut;
        new_dw->allocateAndPut( sliverOut, Slb->sliverOut_CCLabel, indx, patch );
        sliverOut.initialize( Matrix3( 0.0 ) );
        for( CellIterator it = patch->getCellIterator(); !it.done(); it++ ){
          const IntVector c = *it;
          roomNextCC[c]  = roomNext( c );
          for( int k = 0; k < 3; k++ ){
            openFaces[c] += ( ( aperture( k, c ) > 0.0 ) ? 1 << ( 2*k ) : 0 ) +
                            ( ( aperture( k, c + unit[k] ) > 0.0 ) ? 2 << ( 2*k ) : 0 );
          }
          for( int k = 0; k < 3; k++ ){
            if( outflowFace( c, k, false ) || outflowFace( c, k, true ) ){
              openFaces[c] |= outflowBit;
            }
          }
          if( redistributed( c ) ){
            redistClass[c] = 2.0;
          } else if( interiorCell( c ) && openC( c ) ){
            redistClass[c] = 1.0;
          } else if( small( c ) && feedArea( c ) > tiny ){
            redistClass[c] = 0.5;                // uncovered: filled this step
          } else if( passes( c ) ){
            redistClass[c] = 0.5;                // sliver: passes on what flows in
            Matrix3 out( 0.0 );
            double sum = 0.0;
            for( int k = 0; k < 3; k++ ){
              const IntVector lo_nb = c - unit[k];
              const IntVector hi_nb = c + unit[k];
              if( interiorCell( lo_nb ) && openC( lo_nb ) ){
                out(0,k) = aperture( k, c )*area[k]*std::max( 0.0, -gasVel[lo_nb][k] );
              }
              if( interiorCell( hi_nb ) && openC( hi_nb ) ){
                out(1,k) = aperture( k, hi_nb )*area[k]*std::max( 0.0, gasVel[hi_nb][k] );
              }
              sum += out(0,k) + out(1,k);
            }
            for( int k = 0; k < 3; k++ ){
              out(0,k) = ( sum > 0.0 ) ? out(0,k)/sum : 0.0;
              out(1,k) = ( sum > 0.0 ) ? out(1,k)/sum : 0.0;
            }
            out(2,0)     = 1.0;
            sliverOut[c] = out;
          } else if( closing( c ) ){
            redistClass[c] = 0.25;               // covered: emptied this step
            //  no open face to gas: the closed faces count as open
            if( !( openArea( c, openNb ) > tiny ) ){
              for( int k = 0; k < 3; k++ ){
                openFaces[c] |= ( openNb( c - unit[k] ) ? 1 << ( 2*k ) : 0 ) |
                                ( openNb( c + unit[k] ) ? 2 << ( 2*k ) : 0 );
              }
            }
          }
        }
      }
      //  a closing cell's share toward the neighbour across face (dir, f): by open area, or by
      //  the neighbours' room once its faces are shut.  An outflow face counts as an open neighbour.
      auto closeShare = [&]( const IntVector & c, int dir, const IntVector & f, const IntVector & nb ) -> double {
        const double aOpen = openArea( c, openNb );
        if( aOpen > tiny ){
          return aperture( dir, f )*area[dir]/aOpen;
        }
        double sum = 0.0;
        for( int k = 0; k < 3; k++ ){
          if( openNb( c - unit[k] ) ){ sum += area[k]*roomNext( c - unit[k] ); }
          else if( outflowFace( c, k, false ) ){ sum += area[k]; }
          if( openNb( c + unit[k] ) ){ sum += area[k]*roomNext( c + unit[k] ); }
          else if( outflowFace( c, k, true ) ){ sum += area[k]; }
        }
        const double w = interiorCell( nb ) ? roomNext( nb ) : 1.0;
        return ( sum > 0.0 ) ? area[dir]*w/sum : 0.0;
      };
      //  mixing mass from small cell S to target T, before the target's limit
      auto mixMassRaw = [&]( const IntVector & S, const IntVector & T, double alphaA ) -> double {
        const double w   = alphaA/std::max( feedArea( S ), tiny );
        const double mS  = rhoN[S]*cellVol;
        const double mT  = rhoN[T]*cellVol;
        const double pS  = roomNext( S );
        const double pT  = roomNext( T );
        return w*( mS*pT - mT*pS )/( pS + pT );
      };
      //  a target gives at most half its gas to its small neighbours
      auto fillDemand = [&]( const IntVector & T ) -> double {
        double d = 0.0;
        for( int k = 0; k < 3; k++ ){
          const IntVector lo_nb = T - unit[k];
          const IntVector hi_nb = T + unit[k];
          if( interiorCell( lo_nb ) && small( lo_nb ) && feeds( T, lo_nb ) ){
            d += std::max( 0.0, -mixMassRaw( lo_nb, T, aperture( k, T )*area[k] ) );
          }
          if( interiorCell( hi_nb ) && small( hi_nb ) && feeds( T, hi_nb ) ){
            d += std::max( 0.0, -mixMassRaw( hi_nb, T, aperture( k, hi_nb )*area[k] ) );
          }
        }
        return d;
      };
      auto mixMass = [&]( const IntVector & S, const IntVector & T, double alphaA ) -> double {
        const double dm = mixMassRaw( S, T, alphaA );
        if( dm >= 0.0 ){
          //  a covered cell keeps a trace
          return std::min( dm, ( 1.0 - keepFrac )*rhoN[S]*cellVol );
        }
        const double cap = drainMax*rhoN[T]*cellVol;
        const double d   = fillDemand( T );
        return ( d > cap ) ? dm*cap/d : dm;
      };

      //  share of a small cell's gas that is mixed into its targets
      auto mixedOut = [&]( const IntVector & c ) -> double {
        if( !( interiorCell( c ) && small( c ) ) ){
          return 0.0;
        }
        const double m = rhoN[c]*cellVol;
        if( !( m > 0.0 ) ){
          return 0.0;
        }
        double out = 0.0;
        for( int k = 0; k < 3; k++ ){
          const IntVector lo_nb = c - unit[k];
          const IntVector hi_nb = c + unit[k];
          if( feeds( lo_nb, c ) && aperture( k, c ) > 0.0 ){
            out += std::max( 0.0, mixMass( c, lo_nb, aperture( k, c )*area[k] ) );
          }
          if( feeds( hi_nb, c ) && aperture( k, hi_nb ) > 0.0 ){
            out += std::max( 0.0, mixMass( c, hi_nb, aperture( k, hi_nb )*area[k] ) );
          }
        }
        return std::min( 1.0, out/m );
      };

      //  gas displaced by a shrinking cell and its share at the outflow faces
      auto expelMass = [&]( const IntVector & c ) -> double {
        const double r = 1.0 - solidP[c];
        if( !( r > tiny ) ){
          return ( 1.0 - keepFrac )*rhoN[c]*cellVol;
        }
        return std::min( 1.0 - keepFrac, std::max( 0.0, 1.0 - roomNext( c )/r ) )*rhoN[c]*cellVol;
      };
      auto outflowShare = [&]( const IntVector & c, int dir ) -> double {
        double a = 0.0;
        for( int k = 0; k < 3; k++ ){
          if( outflowFace( c, k, false ) ){ a += area[k]; }
          if( outflowFace( c, k, true ) ){  a += area[k]; }
        }
        return ( a > 0.0 ) ? area[dir]/a : 0.0;
      };

      //  Velocity from the pressure jump between two cells of real gas,
      //      -( p_N - p_P )/( Z_P + Z_N ),   Z: impedance
      //  The jump is taken at the end of the step (backward Euler).
      auto jumpFace = [&]( const IntVector & a, const IntVector & b ) -> bool {
        return interiorCell( a ) && interiorCell( b ) && ( solidP[a] > 0.0 || solidP[b] > 0.0 ) && openC( a ) && openC( b );
      };
      //  open area per volume through which c's pressure answers its neighbours'
      auto jumpWidth = [&]( const IntVector & c ) -> double {
        double w = 0.0;
        for( int k = 0; k < 3; k++ ){
          if( jumpFace( c - unit[k], c ) ){ w += aperture( k, c )/dx[k]; }
          if( jumpFace( c, c + unit[k] ) ){ w += aperture( k, c + unit[k] )/dx[k]; }
        }
        return w;
      };
      //  impedance of a wave that takes c's gas from p to pStar:
      //      Z = rho c sqrt( 1 + ( gamma + 1 )/( 2 gamma ) ( pStar/p - 1 ) ),   pStar > p
      //  rho c otherwise
      auto acousticImpedance = [&]( const IntVector & c ) -> double {
        return rho_CC[c]/std::max( std::min( 1.0, volFrac[c] ), tiny )*gasSound[c];
      };
      auto waveImpedance = [&]( const IntVector & c, const double pStar ) -> double {
        const double z = acousticImpedance( c );
        if( !( pStar > pressEq[c] ) || !( pressEq[c] > 0.0 ) ){
          return z;
        }
        const double gamma = std::max( z*gasSound[c]/pressEq[c], 1.0 );
        return z*std::sqrt( 1.0 + 0.5*( gamma + 1.0 )/gamma*( pStar/pressEq[c] - 1.0 ) );
      };
      //  added to the face velocity u_f: the pressure jump's part, and the change from
      //  density to impedance weighting
      auto jumpVel = [&]( int k, const IntVector & P, const IntVector & N ) -> double {
        const double pStar = std::max( pressEq[P], pressEq[N] );
        const double zP    = waveImpedance( P, pStar );
        const double zN    = waveImpedance( N, pStar );
        const double zSum  = std::max( zP + zN, tiny );
        const double dP    = pressEq[N] - pressEq[P];
        const double rP    = rho_CC[P]/std::max( std::min( 1.0, volFrac[P] ), tiny );
        const double rN    = rho_CC[N]/std::max( std::min( 1.0, volFrac[N] ), tiny );
        const double shift = ( zP/zSum - rP/std::max( rP + rN, tiny ) )*( gasVel[P][k] - gasVel[N][k] );
        const double closes = delT*( acousticImpedance( P )*gasSound[P]*jumpWidth( P )/std::max( 1.0 - solidP[P], 10.0*traceVolFrac ) +
                                     acousticImpedance( N )*gasSound[N]*jumpWidth( N )/std::max( 1.0 - solidP[N], 10.0*traceVolFrac ) )/zSum;
        return shift - dP/( zSum*( 1.0 + closes ) );
      };
      //  velocity of the gas at face f, including the pressure jump's part
      auto gasFaceVel = [&]( int k, const IntVector & f ) -> double {
        const IntVector P = f - unit[k];
        if( interiorCell( P ) && interiorCell( f ) ){
          if( openC( P ) && passes( f ) ){
            return gasVel[P][k];
          }
          if( openC( f ) && passes( P ) ){
            return gasVel[f][k];
          }
        }
        const double u = faceVel( k, f );
        return jumpFace( P, f ) ? u + jumpVel( k, P, f ) : u;
      };
      //  gas outflux volume of cell c over the step
      auto outfluxVol = [&]( const IntVector & c ) -> double {
        double v = 0.0;
        for( int k = 0; k < 3; k++ ){
          v += area[k]*( std::max( 0.0, -gasFaceVel( k, c ) ) + std::max( 0.0, gasFaceVel( k, c + unit[k] ) ) );
        }
        return delT*v;
      };

      //  phi: gas mass flux, + from P to N.  Returns the gas's share of the face volume flux.
      //  u_f: face velocity, updated with the pressure jump's part.
      //  rhoP, rhoN_f: gas density at the face from the wall fit, 0: the donor cell's
      auto cutCellFlux = [&]( const IntVector & P, const IntVector & N, int dir,
                              double & u_f, double rhoP, double rhoN_f, double & phi ) -> double {
        phi = 0.0;
        const double alpha = aperture( dir, N );
        const double A     = area[dir];
        const bool inner = interiorCell( P ) && interiorCell( N );

        //  a closing cell sends its gas to its open neighbours
        if( inner && closing( P ) && openC( N ) ){
          phi =  ( 1.0 - keepFrac )*rhoN[P]*cellVol*closeShare( P, dir, N, N )/( A*delT );
          return alpha;
        }
        if( inner && closing( N ) && openC( P ) ){
          phi = -( 1.0 - keepFrac )*rhoN[N]*cellVol*closeShare( N, dir, N, P )/( A*delT );
          return alpha;
        }
        //  ... or out through an outflow face
        if( interiorCell( P ) && !interiorCell( N ) && closing( P ) && outflowFace( P, dir, true ) &&
            !( openArea( P, openNb ) > tiny ) ){
          phi =  ( 1.0 - keepFrac )*rhoN[P]*cellVol*closeShare( P, dir, N, N )/( A*delT );
          return alpha;
        }
        if( interiorCell( N ) && !interiorCell( P ) && closing( N ) && outflowFace( N, dir, false ) &&
            !( openArea( N, openNb ) > tiny ) ){
          phi = -( 1.0 - keepFrac )*rhoN[N]*cellVol*closeShare( N, dir, N, P )/( A*delT );
          return alpha;
        }
        //  a closing cell's other faces carry nothing
        if( closing( P ) || closing( N ) ){
          return 0.0;
        }
        if( !( alpha > 0.0 ) ){
          return 0.0;
        }
        //  nor does a domain boundary face of a closed cell
        if( !inner && ( dead( P ) || dead( N ) ) ){
          return 0.0;
        }

        //  a small cell with only an outflow face: the displaced gas leaves through it
        if( interiorCell( P ) && !interiorCell( N ) && small( P ) && outflowFace( P, dir, true ) &&
            !( feedArea( P ) > tiny ) ){
          phi =  expelMass( P )*outflowShare( P, dir )/( A*delT );
          return alpha;
        }
        if( interiorCell( N ) && !interiorCell( P ) && small( N ) && outflowFace( N, dir, false ) &&
            !( feedArea( N ) > tiny ) ){
          phi = -expelMass( N )*outflowShare( N, dir )/( A*delT );
          return alpha;
        }

        //  small-cell mixing replaces the upwind flux across a small cell's face to a target
        if( inner && small( P ) && feeds( N, P ) ){
          phi =  mixMass( P, N, alpha*A )/( A*delT );
          return alpha;
        }
        if( inner && small( N ) && feeds( P, N ) ){
          phi = -mixMass( N, P, alpha*A )/( A*delT );
          return alpha;
        }

        //  transport through the open part between two cells with real gas, through a domain
        //  boundary face, or into a sliver with its own cell's velocity
        if( inner && openC( P ) && passes( N ) ){
          u_f = gasVel[P][dir];
        } else if( inner && openC( N ) && passes( P ) ){
          u_f = gasVel[N][dir];
        }
        const bool into = ( u_f > 0.0 ) ? openC( P ) && passes( N ) : ( u_f < 0.0 ) ? openC( N ) && passes( P ) : false;
        if( inner && !( openC( P ) && openC( N ) ) && !into ){
          return alpha;
        }
        if( jumpFace( P, N ) ){
          u_f += jumpVel( dir, P, N );
        }
        const IntVector D = ( u_f >= 0.0 ) ? P : N;
        const double fgD = std::min( 1.0, std::max( 0.0, volFrac[D] ) );
        const double Vf  = std::fabs( u_f )*delT*A;
        if( Vf <= 0.0 ){
          return alpha;
        }
        double Vg = alpha*Vf;
        const double rhoD = rho_CC[D]/std::max( fgD, tiny );
        const double rhoFit = ( D == P ) ? rhoP : rhoN_f;
        const double rhoF   = ( rhoFit > 0.0 ) ? rhoFit : rhoD;
        if( solidP[D] > 0.0 ){
          const double outShare   = Vf/std::max( outfluxVol( D ), Vf );
          const double aboveFloor = std::max( 0.0, 1.0 - tinyRho/std::max( rho_CC[D], tiny ) );
          const double denser     = std::min( 1.0, rhoD/std::max( rhoF, tiny ) );   // the cap is on the mass
          //  at most half the cell's gas, more where the surface takes room from it
          const double left       = std::min( 1.0, roomNext( D )/std::max( 1.0 - solidP[D], tiny ) );
          const double drain      = 1.0 - ( 1.0 - drainMax )*left;
          Vg = std::min( Vg, drain*aboveFloor*fgD*cellVol*outShare*( 1.0 - mixedOut( D ) )*denser );
        }
        const double gasFrac = Vg/Vf;
        phi = u_f*rhoF*gasFrac;
        return gasFrac;
      };

      //__________________________________
      //  FSPICE: beside a cut wall the face density comes from the wall fit of the temperature,
      //  at the cell's pressure
      const bool wallFitOn = d_ktInterfaceDA && cutWallFitOn();
      constCCVariable<double> tempG;
      constCCVariable<double> fitSolid, fitGas, wallPlane, wallTemp;
      constCCVariable<Vector> fitCentroid, wallN, wallVel;
      constSFCXVariable<Vector> faceCenX;
      constSFCYVariable<Vector> faceCenY;
      constSFCZVariable<Vector> faceCenZ;
      if( wallFitOn ){
        new_dw->get( fitSolid, Slb->solidVolFracP_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( fitGas, lb->vol_frac_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( fitCentroid, Slb->gasCentroid_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( wallN, Slb->cutWallNormal_CCLabel, indx,patch,m_gac,1 );
        new_dw->get( wallPlane, Slb->cutWallPlane_CCLabel, indx,patch,m_gac,1 );
        new_dw->get( wallVel, Slb->cutWallVel_CCLabel, indx,patch,m_gac,1 );
        new_dw->get( wallTemp, Slb->cutWallTemp_CCLabel, indx,patch,m_gac,1 );
        new_dw->get( faceCenX, Slb->gasFaceCentroid_FCXLabel, indx,patch,m_gac,2 );
        new_dw->get( faceCenY, Slb->gasFaceCentroid_FCYLabel, indx,patch,m_gac,2 );
        new_dw->get( faceCenZ, Slb->gasFaceCentroid_FCZLabel, indx,patch,m_gac,2 );
        old_dw->get( tempG, lb->temp_CCLabel, indx,patch,m_gac,2 );
      }
      const CutWallFit fit{ fitSolid, fitGas, fitCentroid, wallN, wallPlane, dx, 10.0*traceVolFrac, loI, hiI, periodic };
      auto faceOffset = [&]( const int dir, const IntVector & f, const double side ) -> Vector {
        Vector off = ( dir == 0 ) ? faceCenX[f] : ( dir == 1 ) ? faceCenY[f] : faceCenZ[f];
        off[dir] += side*0.5*dx[dir];
        return off;
      };
      //  The density is limited like the velocity and the energy (limitToRest)
      auto volumeLeaving = [&]( const IntVector & c ) -> double {      // share of c's gas volume
        double v = 0.0;
        for( int k = 0; k < 3; k++ ){
          v += area[k]*( aperture( k, c )*std::max( 0.0, -gasFaceVel( k, c ) ) +
                         aperture( k, c + unit[k] )*std::max( 0.0, gasFaceVel( k, c + unit[k] ) ) );
        }
        return std::min( 1.0, v*delT/( std::min( 1.0, volFrac[c] )*cellVol ) );
      };
      auto fitDensity = [&]( const IntVector & c, const IntVector & other, const int dir, const IntVector & f, const double side ) -> double {
        const IntVector w = fit.planeCell( c, other );
        const double T = fit.faceValue( tempG, wallTemp, c, other, faceOffset( dir, f, side ) );
        double tMin, tMax;
        fit.range( tempG, wallTemp[w], c, tMin, tMax );
        double denser = tempG[c]/T;                    // over the cell's own density, at its pressure
        limitToRest( denser, 1.0, tempG[c]/tMax, tempG[c]/tMin, volumeLeaving( c ) );
        return rho_CC[c]/std::min( 1.0, volFrac[c] )*denser;
      };

      for( int dir = 0; dir < 3; dir++ ){
        CellIterator it = (dir==0) ? patch->getSFCXIterator() :
                          (dir==1) ? patch->getSFCYIterator() :
                                     patch->getSFCZIterator();
        for(; !it.done(); it++){
          IntVector N   = *it;
          IntVector P   = N + adj_offset[dir];
          IntVector Pm1 = P + adj_offset[dir];
          IntVector Np1 = N - adj_offset[dir];

          bool firstOrderOwn, firstOrderNei;
          centralUpwind::ktStencilFlags(Pm1, Np1, dir, lo, hi, periodic,
                        firstOrderOwn, firstOrderNei);

          const IntVector & Pm1Safe = firstOrderOwn ? P : Pm1;
          const IntVector & Np1Safe = firstOrderNei ? N : Np1;

          double rhoOwn, rhoNei;
          ownNei( rho_CC[Pm1Safe], rho_CC[P], rho_CC[N], rho_CC[Np1Safe],
                 d_ktLimiter, firstOrderOwn, firstOrderNei, rhoOwn, rhoNei );

          const bool fitFace = wallFitOn && fit.applies( P, N, aperture( dir, N ) ) && openC( P ) && openC( N );
          if( fitFace ){
            rhoOwn = fitDensity( P, N, dir, N,  1.0 );
            rhoNei = fitDensity( N, P, dir, N, -1.0 );
            //  the advection uses the fit too.  Species: 2 the donor's value, 3 the reconstructed one
            const double fitted = ( target( P ) && target( N ) ) ? 3.0 : 2.0;
            if( dir == 0 ){ reconX[N] = fitted; } else if( dir == 1 ){ reconY[N] = fitted; } else { reconZ[N] = fitted; }
          }
          //  flow into a sliver: the open cell's fit
          const bool intoSliver = wallFitOn && aperture( dir, N ) > 0.0 &&
                                  ( ( openC( P ) && passes( N ) && fit.nearWall( P ) ) ||
                                    ( openC( N ) && passes( P ) && fit.nearWall( N ) ) );
          if( intoSliver ){
            if( openC( P ) ){
              rhoOwn = fitDensity( P, N, dir, N,  1.0 );
            } else {
              rhoNei = fitDensity( N, P, dir, N, -1.0 );
            }
            if( dir == 0 ){ reconX[N] = 2.0; } else if( dir == 1 ){ reconY[N] = 2.0; } else { reconZ[N] = 2.0; }
          }

          double alphaOwn = (dir==0)? alphaOwnX[N] : (dir==1)? alphaOwnY[N] : alphaOwnZ[N];
          double aSf      = (dir==0)? aSfX[N]      : (dir==1)? aSfY[N]      : aSfZ[N];
          double kap      = (dir==0)? kappaX[N]     : (dir==1)? kappaY[N]     : kappaZ[N];
          double u_f       = (dir==0)? uvel_FC[N]    : (dir==1)? vvel_FC[N]    : wvel_FC[N];
          double alphaNei = 1.0 - alphaOwn;

          //  Domain boundary face with no flow (wall or symmetry plane): no KT dissipation
          if( u_f == 0.0 && periodic[dir] == 0 && ( P[dir] < loI[dir] || N[dir] >= hiI[dir] ) ){
            kap = 0.0;
          }

          //  KT own/nei fluxes, blended with the upwind flux
          double aphivOwn = alphaOwn*u_f - aSf;
          double aphivNei = alphaNei*u_f + aSf;

          double rhoUp = upwindValue( u_f, rhoOwn, rhoNei );
          double rhoOwnEff = kap*rhoOwn + (1.0-kap)*rhoUp;
          double rhoNeiEff = kap*rhoNei + (1.0-kap)*rhoUp;

          double phiOwn = aphivOwn*rhoOwnEff;
          double phiNei = aphivNei*rhoNeiEff;

          phiOwn += (1.0-kap)*phiNei;
          phiNei *= kap;

          double rhoF = kap*(alphaOwn*rhoOwn + alphaNei*rhoNei) + (1.0-kap)*rhoUp;
          double uVol = (phiOwn + phiNei)/std::max(rhoF, tiny);

          //  FSPICE: faces that touch a solid cell.  The pressure equation's volume flux stays
          //  u_f, only the gas's share of it changes.
          if( d_ktInterfaceDA ){
            const double open = (dir==0)? openX[N] : (dir==1)? openY[N] : openZ[N];
            if( open < 1.0 ){
              double phiDA = 0.0;
              double uGas  = u_f;
              const double gasFrac = cutCellFlux( P, N, dir, uGas, ( fitFace || intoSliver ) ? rhoOwn : 0.0, ( fitFace || intoSliver ) ? rhoNei : 0.0, phiDA );
              phiOwn = phiDA;
              phiNei = 0.0;
              uVol   = uGas;
              if( dir == 0 ){ gasFracX[N] = gasFrac; } else if( dir == 1 ){ gasFracY[N] = gasFrac; } else { gasFracZ[N] = gasFrac; }
              //  faces between two regular gas cells use reconstructed values, the others the donor's
              const double recon = ( target( P ) && target( N ) ) ? 1.0 : 0.0;
              if( !fitFace && !intoSliver ){
                if( dir == 0 ){ reconX[N] = recon; } else if( dir == 1 ){ reconY[N] = recon; } else { reconZ[N] = recon; }
              }
              //  share of a small cell that is merged with this target, > 0: P is the small cell
              double merge = 0.0;
              if( interiorCell( P ) && interiorCell( N ) && aperture( dir, N ) > 0.0 ){
                if( small( P ) && feeds( N, P ) ){
                  merge =  aperture( dir, N )*area[dir]/std::max( feedArea( P ), tiny );
                } else if( small( N ) && feeds( P, N ) ){
                  merge = -aperture( dir, N )*area[dir]/std::max( feedArea( N ), tiny );
                }
              }
              if( dir == 0 ){ mergeX[N] = merge; } else if( dir == 1 ){ mergeY[N] = merge; } else { mergeZ[N] = merge; }
            }
          }

          if( dir == 0 ){
            phiOwnX[N] = phiOwn;  phiNeiX[N] = phiNei;  uVolX[N] = uVol;
          } else if( dir == 1 ){
            phiOwnY[N] = phiOwn;  phiNeiY[N] = phiNei;  uVolY[N] = uVol;
          } else {
            phiOwnZ[N] = phiOwn;  phiNeiZ[N] = phiNei;  uVolZ[N] = uVol;
          }
        }
      }
    } // matls loop
  }  // patch loop
}

/* _____________________________________________________________________
 Function:  SPICE::computeVelFace
 Purpose:   compute the face centered velocities minus the exchange
            contribution.
 Copied from ICE::computeVelFace
_____________________________________________________________________*/
template<class T, class AT> void SPICE::computeVelFace(int dir,
                                           CellIterator it,
                                           IntVector adj_offset,
                                           double dx,
                                           double delT,
                                           double gravity,
                                           constCCVariable<double>& rho_CC,
                                           constCCVariable<double>& sp_vol_CC,
                                           constCCVariable<Vector>& vel_CC,
                                           constCCVariable<double>& press_CC,
                                           T& vel_FC,
                                           T& grad_P_FC,
                                           bool include_acc,
                                           const KTFaceVelInfo<AT>* kt)
{
  double inv_dx = 1.0/dx;

  double one_or_zero=1.;
  if(!include_acc){
    one_or_zero=0.0;
  }

  for(;!it.done(); it++){
    IntVector R = *it;
    IntVector L = R + adj_offset;

    double rho_FC = rho_CC[L] + rho_CC[R];
#if SCI_ASSERTION_LEVEL >=2
    if (rho_FC <= 0.0) {
      cout << d_myworld->myRank() << " rho_fc <= 0: " << rho_FC << " with L= " << L << " ("
           << rho_CC[L] << ") R= " << R << " (" << rho_CC[R]<< ")\n";
    }
#endif
    ASSERT(rho_FC > 0.0);

    //__________________________________
    // interpolation to the face
    double term1;
    if( kt ){
      // KT face velocity: own/nei velocities weighted by alphaOwn
      IntVector Pm1 = L + adj_offset;
      IntVector Np1 = R - adj_offset;

      bool firstOrderOwn, firstOrderNei;
      centralUpwind::ktStencilFlags( Pm1, Np1, dir, kt->lo, kt->hi, kt->periodic,
                      firstOrderOwn, firstOrderNei );

      const IntVector & Pm1Safe = firstOrderOwn ? L : Pm1;
      const IntVector & Np1Safe = firstOrderNei ? R : Np1;

      double uOwn, uNei;
      Uintah::centralUpwind::ownNei( vel_CC[Pm1Safe][dir], vel_CC[L][dir],
                                     vel_CC[R][dir], vel_CC[Np1Safe][dir],
                                     d_ktLimiter, firstOrderOwn, firstOrderNei,
                                     uOwn, uNei );

      double alphaOwn = (*kt->alphaOwn)[R];
      term1 = alphaOwn*uOwn + (1.0 - alphaOwn)*uNei;

      if( kt->open ){
        // FSPICE: blend toward the density-weighted average next to solid cells
        const double w = (*kt->open)[R];
        if( w < 1.0 ){
          double term1_ICE = ( rho_CC[L] * vel_CC[L][dir] +
                               rho_CC[R] * vel_CC[R][dir] )/rho_FC;
          term1 = w*term1 + (1.0 - w)*term1_ICE;
        }
      }
      if( kt->wallFit ){
        (*kt->wallFit)( R, term1 );          // FSPICE: beside a cut wall
      }
    }
    else {
      term1 = (rho_CC[L] * vel_CC[L][dir] +
              rho_CC[R] * vel_CC[R][dir])/(rho_FC);
    }
    //__________________________________
    // pressure term
    double sp_vol_brack = 2.*(sp_vol_CC[L] * sp_vol_CC[R])/
                             (sp_vol_CC[L] + sp_vol_CC[R]);

    grad_P_FC[R] = (press_CC[R] - press_CC[L]) * inv_dx;
    double term2 = delT * sp_vol_brack * grad_P_FC[R];

    //__________________________________
    // gravity term
    double term3 =  delT * gravity;

    vel_FC[R] = term1 - one_or_zero*term2 + one_or_zero*term3;
  }
}

/*_____________________________________________________________________
 Task:     SPICE::computeVel_FC
 Purpose:
         This function calculates the face centered velocities on all faces
         in the domain.
 Copied from ICE::computeVel_FC
_____________________________________________________________________  */
void SPICE::computeVel_FC(const ProcessorGroup  *,
                        const PatchSubset     * patches,
                        const MaterialSubset  * /*matls*/,
                        DataWarehouse         * old_dw,
                        DataWarehouse         * new_dw)
{
  for(int p = 0; p<patches->size(); p++){
    const Patch* patch = patches->get(p);
    printTask(patches, patch, m_spice_tasks, "ICE::computeVel_FCVel" );

    Vector dx      = patch->dCell();
    Vector gravity = d_ice->getGravity();

    constCCVariable<double> press_CC;
    new_dw->get( press_CC,lb->press_equil_CCLabel, 0, patch,m_gac,1);

    delt_vartype delT;
    old_dw->get(delT, lb->delTLabel, getLevel(patches));

    // cell range for the own/nei stencil test
    const Level* level = getLevel(patches);
    IntVector ktLo, ktHi;
    level->findCellIndexRange(ktLo, ktHi);
    IntVector ktPeriodic = level->getPeriodicBoundaries();

    // Compute the face centered velocities
    unsigned int numMatls = m_materialManager->getNumMatls();
    for(unsigned int m = 0; m < numMatls; m++) {

      Material* matl = m_materialManager->getMaterial( m );
      int indx = matl->getDWIndex();
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
      MPMMaterial* mpm_matl = dynamic_cast<MPMMaterial*>(matl);

      // KT is for the ICE material only
      bool useKT = d_useCentralUpwind && d_ktFaceVel && ice_matl;

      constCCVariable<double> rho_CC;
      constCCVariable<double> sp_vol_CC;
      constCCVariable<Vector> vel_CC;

      constSFCXVariable<double> ktAlphaOwnX;
      constSFCYVariable<double> ktAlphaOwnY;
      constSFCZVariable<double> ktAlphaOwnZ;
      constSFCXVariable<double> ktOpenX;
      constSFCYVariable<double> ktOpenY;
      constSFCZVariable<double> ktOpenZ;

      if(ice_matl){
        new_dw->get( rho_CC, lb->rho_CCLabel, indx,patch,m_gac,1 );
        // must match scheduleComputeVel_FC
        int velCCGhostCells = useKT ? 2 : 1;
        old_dw->get( vel_CC, lb->vel_CCLabel, indx,patch,m_gac,velCCGhostCells );

        if( useKT ){
          new_dw->get( ktAlphaOwnX, Slb->ktAlphaOwn_FCXLabel, indx,patch,m_gn,0 );
          new_dw->get( ktAlphaOwnY, Slb->ktAlphaOwn_FCYLabel, indx,patch,m_gn,0 );
          new_dw->get( ktAlphaOwnZ, Slb->ktAlphaOwn_FCZLabel, indx,patch,m_gn,0 );
          if( d_ice->d_with_mpm ){
            new_dw->get( ktOpenX, Slb->ktOpen_FCXLabel, indx,patch,m_gn,0 );
            new_dw->get( ktOpenY, Slb->ktOpen_FCYLabel, indx,patch,m_gn,0 );
            new_dw->get( ktOpenZ, Slb->ktOpen_FCZLabel, indx,patch,m_gn,0 );
          }
        }
      }
      else {
        new_dw->get( rho_CC, lb->rho_CCLabel, indx,patch,m_gac,1 );
        new_dw->get( vel_CC, lb->vel_CCLabel, indx,patch,m_gac,1 );
      }
      new_dw->get( sp_vol_CC, lb->sp_vol_CCLabel,indx,patch,m_gac,1 );

      SFCXVariable<double> uvel_FC;
      SFCYVariable<double> vvel_FC;
      SFCZVariable<double> wvel_FC;

      SFCXVariable<double> grad_P_XFC;
      SFCYVariable<double> grad_P_YFC;
      SFCZVariable<double> grad_P_ZFC;

      new_dw->allocateAndPut( uvel_FC, lb->uvel_FCLabel, indx,patch );
      new_dw->allocateAndPut( vvel_FC, lb->vvel_FCLabel, indx,patch );
      new_dw->allocateAndPut( wvel_FC, lb->wvel_FCLabel, indx,patch );
      // debugging variables
      new_dw->allocateAndPut( grad_P_XFC, lb->grad_P_XFCLabel, indx,patch );
      new_dw->allocateAndPut( grad_P_YFC, lb->grad_P_YFCLabel, indx,patch );
      new_dw->allocateAndPut( grad_P_ZFC, lb->grad_P_ZFCLabel, indx,patch );

      IntVector lowIndex(patch->getExtraSFCXLowIndex());
      uvel_FC.initialize( 0.0, lowIndex,patch->getExtraSFCXHighIndex() );
      vvel_FC.initialize( 0.0, lowIndex,patch->getExtraSFCYHighIndex() );
      wvel_FC.initialize( 0.0, lowIndex,patch->getExtraSFCZHighIndex() );

      grad_P_XFC.initialize(0.0);
      grad_P_YFC.initialize(0.0);
      grad_P_ZFC.initialize(0.0);

      vector<IntVector> adj_offset(3);
      adj_offset[0] = IntVector(-1, 0, 0);    // X faces
      adj_offset[1] = IntVector(0, -1, 0);    // Y faces
      adj_offset[2] = IntVector(0,  0, -1);   // Z faces

      CellIterator XFC_iterator = patch->getSFCXIterator();
      CellIterator YFC_iterator = patch->getSFCYIterator();
      CellIterator ZFC_iterator = patch->getSFCZIterator();

      bool include_acc = true;
      if(mpm_matl && d_ice->d_with_rigid_mpm){
        include_acc = false;
      }

      //__________________________________
      //  FSPICE: beside a cut wall use the wall fit, the mean of its two sides
      const bool wallFitOn = useKT && cutWallFitOn();
      constCCVariable<double> fitSolid, fitGas, wallPlane, wallTemp;
      constCCVariable<Vector> fitCentroid, wallN, wallVel;
      constSFCXVariable<Vector> faceCenX;
      constSFCYVariable<Vector> faceCenY;
      constSFCZVariable<Vector> faceCenZ;
      constSFCXVariable<double> fitAperX;
      constSFCYVariable<double> fitAperY;
      constSFCZVariable<double> fitAperZ;
      if( wallFitOn ){
        new_dw->get( fitSolid, Slb->solidVolFracP_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( fitGas, lb->vol_frac_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( fitCentroid, Slb->gasCentroid_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( wallN, Slb->cutWallNormal_CCLabel, indx,patch,m_gac,1 );
        new_dw->get( wallPlane, Slb->cutWallPlane_CCLabel, indx,patch,m_gac,1 );
        new_dw->get( wallVel, Slb->cutWallVel_CCLabel, indx,patch,m_gac,1 );
        new_dw->get( wallTemp, Slb->cutWallTemp_CCLabel, indx,patch,m_gac,1 );
        new_dw->get( faceCenX, Slb->gasFaceCentroid_FCXLabel, indx,patch,m_gac,2 );
        new_dw->get( faceCenY, Slb->gasFaceCentroid_FCYLabel, indx,patch,m_gac,2 );
        new_dw->get( faceCenZ, Slb->gasFaceCentroid_FCZLabel, indx,patch,m_gac,2 );
        new_dw->get( fitAperX, Slb->gasAperture_FCXLabel, indx,patch,m_gac,2 );
        new_dw->get( fitAperY, Slb->gasAperture_FCYLabel, indx,patch,m_gac,2 );
        new_dw->get( fitAperZ, Slb->gasAperture_FCZLabel, indx,patch,m_gac,2 );
      }
      const double traceVolFrac = 1.0e-3;     // as in LODI2.cc, gasCombustion, FSPICE EqPress
      IntVector fitLo, fitHi;
      level->findInteriorCellIndexRange( fitLo, fitHi );
      const CutWallFit fit{ fitSolid, fitGas, fitCentroid, wallN, wallPlane, dx, 10.0*traceVolFrac, fitLo, fitHi, ktPeriodic };
      auto faceOffset = [&]( const int dir, const IntVector & f, const double side ) -> Vector {
        Vector off = ( dir == 0 ) ? faceCenX[f] : ( dir == 1 ) ? faceCenY[f] : faceCenZ[f];
        off[dir] += side*0.5*dx[dir];
        return off;
      };
      auto fitVelocity = [&]( const int dir, const IntVector & R, double & u ) -> bool {
        const IntVector L = R + adj_offset[dir];
        const double alpha = ( dir == 0 ) ? fitAperX[R] : ( dir == 1 ) ? fitAperY[R] : fitAperZ[R];
        if( !fit.applies( L, R, alpha ) ){
          return false;
        }
        u = 0.5*( fit.faceValue( vel_CC, wallVel, L, R, faceOffset( dir, R,  1.0 ) )[dir] +
                  fit.faceValue( vel_CC, wallVel, R, L, faceOffset( dir, R, -1.0 ) )[dir] );
        return true;
      };
      const std::function<bool(const IntVector &, double &)> fitX = [&]( const IntVector & R, double & u ){ return fitVelocity( 0, R, u ); };
      const std::function<bool(const IntVector &, double &)> fitY = [&]( const IntVector & R, double & u ){ return fitVelocity( 1, R, u ); };
      const std::function<bool(const IntVector &, double &)> fitZ = [&]( const IntVector & R, double & u ){ return fitVelocity( 2, R, u ); };

      //__________________________________
      //  Compute vel_FC for each face
      KTFaceVelInfo<constSFCXVariable<double> > ktInfoX{ &ktAlphaOwnX, ktLo, ktHi, ktPeriodic,
                                                         d_ice->d_with_mpm ? &ktOpenX : nullptr,
                                                         wallFitOn ? &fitX : nullptr };
      KTFaceVelInfo<constSFCYVariable<double> > ktInfoY{ &ktAlphaOwnY, ktLo, ktHi, ktPeriodic,
                                                         d_ice->d_with_mpm ? &ktOpenY : nullptr,
                                                         wallFitOn ? &fitY : nullptr };
      KTFaceVelInfo<constSFCZVariable<double> > ktInfoZ{ &ktAlphaOwnZ, ktLo, ktHi, ktPeriodic,
                                                         d_ice->d_with_mpm ? &ktOpenZ : nullptr,
                                                         wallFitOn ? &fitZ : nullptr };

      computeVelFace<SFCXVariable<double>, constSFCXVariable<double> >(0, XFC_iterator,
                                       adj_offset[0],dx[0],delT,gravity[0],
                                       rho_CC,sp_vol_CC,vel_CC,press_CC,
                                       uvel_FC, grad_P_XFC, include_acc,
                                       useKT ? &ktInfoX : nullptr);

      computeVelFace<SFCYVariable<double>, constSFCYVariable<double> >(1, YFC_iterator,
                                       adj_offset[1],dx[1],delT,gravity[1],
                                       rho_CC,sp_vol_CC,vel_CC,press_CC,
                                       vvel_FC, grad_P_YFC, include_acc,
                                       useKT ? &ktInfoY : nullptr);

      computeVelFace<SFCZVariable<double>, constSFCZVariable<double> >(2, ZFC_iterator,
                                       adj_offset[2],dx[2],delT,gravity[2],
                                       rho_CC,sp_vol_CC,vel_CC,press_CC,
                                       wvel_FC, grad_P_ZFC, include_acc,
                                       useKT ? &ktInfoZ : nullptr);

      //__________________________________
      // (*)vel_FC BC are updated in
      // ICE::addExchangeContributionToFCVel()

    } // matls loop
  }  // patch loop
}
/*_____________________________________________________________________
 Task:     SPICE::computeDelPressAndUpdatePressCC--
 Purpose:
         This function calculates the change in pressure explicitly.
         Note:  Units of delp_Dilatate and delP_MassX are [Pa]
         Reference:  Multimaterial Formalism eq. 1.5
 Copied from ICE::computeDelPressAndUpdatePressCC
_____________________________________________________________________  */
void SPICE::computeDelPressAndUpdatePressCC(const ProcessorGroup  *,
                                          const PatchSubset     * patches,
                                          const MaterialSubset  * /*matls*/,
                                          DataWarehouse         * old_dw,
                                          DataWarehouse         * new_dw)
{
  timeStep_vartype timeStep;
  old_dw->get(timeStep, lb->timeStepLabel);
  bool isNotInitialTimeStep = (timeStep > 0);

  for(int p=0;p<patches->size();p++){

    const Patch* patch = patches->get(p);
    printTask(patches, patch, m_spice_tasks, "SPICE::computeDelPressAndUpdatePressCC" );

    delt_vartype delT;
    old_dw->get(delT, lb->delTLabel, getLevel(patches) );

    Vector dx      = patch->dCell();
    double inv_vol = 1.0/(dx.x()*dx.y()*dx.z());

    unsigned int numMatls = m_materialManager->getNumMatls();

    Advector* advector = d_ice->d_advector->clone(new_dw,patch,isRegridTimeStep());

    // the MPM materials' vol_frac uses a SecondOrder advector
    Advector* mpmAdvector = nullptr;
    if( d_ice->d_with_mpm && d_mpmAdvector ){
      mpmAdvector = d_mpmAdvector->clone(new_dw,patch,isRegridTimeStep());
    }

    CCVariable<double> q_advected;
    CCVariable<double> delP_Dilatate;
    CCVariable<double> delP_MassX;
    CCVariable<double> sum_rho_CC;
    CCVariable<double> press_CC;
    CCVariable<double> term1;
    CCVariable<double> term2;
    constCCVariable<double> sumKappa;
    constCCVariable<double> press_equil;

    vector<CCVariable<double> > placeHolder(0);
    vector<constCCVariable<double> > sp_vol_CC(numMatls);

    const IntVector gc(1,1,1);
    new_dw->get( sumKappa,                lb->sumKappaLabel,      0,patch,m_gn,0 );
    new_dw->get( press_equil,             lb->press_equil_CCLabel,0,patch,m_gn,0 );

    new_dw->allocateAndPut( press_CC,     lb->press_CCLabel,      0, patch );
    new_dw->allocateAndPut( delP_Dilatate,lb->delP_DilatateLabel, 0, patch );
    new_dw->allocateAndPut( delP_MassX,   lb->delP_MassXLabel,    0, patch );
    new_dw->allocateAndPut( term2,        lb->term2Label,         0, patch );
    new_dw->allocateAndPut( sum_rho_CC,   lb->sum_rho_CCLabel,    0, patch );

    //  mixture face volume flux, for the pressure work
    SFCXVariable<double> volFluxX;
    SFCYVariable<double> volFluxY;
    SFCZVariable<double> volFluxZ;
    new_dw->allocateAndPut( volFluxX, Slb->volFlux_FCXLabel, 0, patch );
    new_dw->allocateAndPut( volFluxY, Slb->volFlux_FCYLabel, 0, patch );
    new_dw->allocateAndPut( volFluxZ, Slb->volFlux_FCZLabel, 0, patch );
    volFluxX.initialize( 0.0 );
    volFluxY.initialize( 0.0 );
    volFluxZ.initialize( 0.0 );

    new_dw->allocateTemporary( q_advected, patch );
    new_dw->allocateTemporary( term1,      patch );

    term1.initialize(0.);
    term2.initialize(0.);
    sum_rho_CC.initialize(0.0);
    delP_Dilatate.initialize(0.0);
    delP_MassX.initialize(0.0);

    //__________________________________
    //  donorAcceptor: at gas/solid faces the gas carries gasFaceFrac of the face volume flux
    //  and the MPM matls carry the rest
    constSFCXVariable<double> gasFracX;
    constSFCYVariable<double> gasFracY;
    constSFCZVariable<double> gasFracZ;
    constCCVariable<double>   iceVolFrac;
    if( d_ktInterfaceDA ){
      const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
      new_dw->get( gasFracX,   Slb->gasFaceFrac_FCXLabel, iceIndx,patch,m_gac,2 );
      new_dw->get( gasFracY,   Slb->gasFaceFrac_FCYLabel, iceIndx,patch,m_gac,2 );
      new_dw->get( gasFracZ,   Slb->gasFaceFrac_FCZLabel, iceIndx,patch,m_gac,2 );
      new_dw->get( iceVolFrac, lb->vol_frac_CCLabel,     iceIndx,patch,m_gac,2 );
    }

    //  volume fraction of all MPM materials
    CCVariable<double> solidVolFrac;
    if( d_ktInterfaceDA ){
      new_dw->allocateTemporary( solidVolFrac, patch, m_gac, 2 );
      solidVolFrac.initialize( 0.0 );
      for( unsigned int m = 0; m < m_materialManager->getNumMatls( "MPM" ); m++ ){
        constCCVariable<double> vf;
        new_dw->get( vf, lb->vol_frac_CCLabel, m_materialManager->getMaterial( "MPM", m )->getDWIndex(), patch, m_gac, 2 );
        for( CellIterator it( solidVolFrac.getLowIndex(), solidVolFrac.getHighIndex() ); !it.done(); it++ ){
          solidVolFrac[*it] += vf[*it];
        }
      }
    }
    const double solidTiny = 1.0e-9;               // as InterfaceScalarExch

    //  face override of this matl, -1 off the interface faces
    auto faceOverride = [&]( auto & ovr, const auto & gasFrac, const auto & vel_FC,
                             const constCCVariable<double> & matlVolFrac,
                             bool isICE, const IntVector & offset ){
      const IntVector l = Max( ovr.getLowIndex(),  gasFrac.getLowIndex() );
      const IntVector h = Min( ovr.getHighIndex(), gasFrac.getHighIndex() );
      ovr.initialize( -1.0 );
      for( CellIterator it( l, h ); !it.done(); it++ ){
        const IntVector f = *it;
        const double g = gasFrac[f];
        if( g < 0.0 ){
          continue;
        }
        if( isICE ){
          ovr[f] = g;
          continue;
        }
        //  this matl's part of the solid, from the donor cell or, if that is a gas cell, the other cell
        IntVector D = ( vel_FC[f] >= 0.0 ) ? f - offset : f;
        if( !( solidVolFrac[D] > solidTiny ) ){
          D = ( vel_FC[f] >= 0.0 ) ? f : f - offset;
        }
        const double solid = solidVolFrac[D];
        const double part  = ( solid > solidTiny ) ? matlVolFrac[D]/solid : 0.0;
        ovr[f] = std::min( 1.0, std::max( 0.0, (1.0 - g)*part ) );
      }
    };

    for(unsigned int m = 0; m < numMatls; m++) {
      Material* matl = m_materialManager->getMaterial( m );
      int indx = matl->getDWIndex();
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
      Advector* adv = ( !ice_matl && mpmAdvector ) ? mpmAdvector : advector;

      constCCVariable<double> speedSound;
      constCCVariable<double> vol_frac;
      constCCVariable<double> rho_CC;
      constSFCXVariable<double> uvel_FC;
      constSFCYVariable<double> vvel_FC;
      constSFCZVariable<double> wvel_FC;

      // MPM materials keep uvel_FCME
      if( d_useCentralUpwind && d_ktPressureFlux && ice_matl ){
        // KT volumetric face velocity
        new_dw->get( uvel_FC, Slb->ktUvol_FCXLabel, indx,patch,m_gac,2 );
        new_dw->get( vvel_FC, Slb->ktUvol_FCYLabel, indx,patch,m_gac,2 );
        new_dw->get( wvel_FC, Slb->ktUvol_FCZLabel, indx,patch,m_gac,2 );
      } else {
        new_dw->get( uvel_FC, lb->uvel_FCMELabel,  indx,patch,m_gac,2 );
        new_dw->get( vvel_FC, lb->vvel_FCMELabel,  indx,patch,m_gac,2 );
        new_dw->get( wvel_FC, lb->wvel_FCMELabel,  indx,patch,m_gac,2 );
      }
      new_dw->get( vol_frac,    lb->vol_frac_CCLabel,   indx,patch,m_gac,2 );
      new_dw->get( rho_CC,      lb->rho_CCLabel,        indx,patch,m_gn,0 );
      new_dw->get( sp_vol_CC[m],lb->sp_vol_CCLabel,     indx,patch,m_gn,0 );
      new_dw->get( speedSound,  lb->speedSound_CCLabel, indx,patch,m_gn,0 );

      SFCXVariable<double> vol_fracX_FC;
      SFCYVariable<double> vol_fracY_FC;
      SFCZVariable<double> vol_fracZ_FC;

      new_dw->allocateAndPut( vol_fracX_FC, lb->vol_fracX_FCLabel, indx,patch );
      new_dw->allocateAndPut( vol_fracY_FC, lb->vol_fracY_FCLabel, indx,patch );
      new_dw->allocateAndPut( vol_fracZ_FC, lb->vol_fracZ_FCLabel, indx,patch );


      // lowIndex is the same for all vel_FC
      IntVector lowIndex(patch->getExtraSFCXLowIndex());
      double nan= getNan();
      vol_fracX_FC.initialize( nan, lowIndex,patch->getExtraSFCXHighIndex() );
      vol_fracY_FC.initialize( nan, lowIndex,patch->getExtraSFCYHighIndex() );
      vol_fracZ_FC.initialize( nan, lowIndex,patch->getExtraSFCZHighIndex() );

      //__________________________________
      // Advection preprocessing
      // - divide vol_frac_cc/vol
      bool bulletProof_test=true;
      advectVarBasket* varBasket = scinew advectVarBasket();

      adv->inFluxOutFluxVolume(uvel_FC,vvel_FC,wvel_FC,delT,patch,indx,
                               bulletProof_test, new_dw, varBasket);

      SFCXVariable<double> ovrX;
      SFCYVariable<double> ovrY;
      SFCZVariable<double> ovrZ;
      if( d_ktInterfaceDA ){
        new_dw->allocateTemporary( ovrX, patch, m_gac, 2 );
        new_dw->allocateTemporary( ovrY, patch, m_gac, 2 );
        new_dw->allocateTemporary( ovrZ, patch, m_gac, 2 );
        faceOverride( ovrX, gasFracX, uvel_FC, vol_frac, ice_matl != nullptr, IntVector(1,0,0) );
        faceOverride( ovrY, gasFracY, vvel_FC, vol_frac, ice_matl != nullptr, IntVector(0,1,0) );
        faceOverride( ovrZ, gasFracZ, wvel_FC, vol_frac, ice_matl != nullptr, IntVector(0,0,1) );
        setFaceFractions( adv, &ovrX, &ovrY, &ovrZ );
      }
      //__________________________________
      //   advect vol_frac
      varBasket->doRefluxing = false;  // don't need to reflux here
      adv->advectQ(vol_frac, patch, q_advected, varBasket,
                   vol_fracX_FC, vol_fracY_FC,  vol_fracZ_FC, new_dw);

      if( d_ktInterfaceDA ){
        setFaceFractions( adv, nullptr, nullptr, nullptr );   // ovr* go out of scope
      }

      //__________________________________
      //  This matl's face volume flux, must match what advectQ put in q_advected
      auto addVolFlux = [&]( auto & volFlux, const auto & velFC, const auto & volFracFC,
                             const auto & ovr, bool useOvr, CellIterator it,
                             const IntVector & offset ){
        for( ; !it.done(); it++ ){
          const IntVector f     = *it;
          const IntVector donor = ( velFC[f] >= 0.0 ) ? f - offset : f;
          double frac = volFracFC[f];
          if( useOvr && ovr[f] >= 0.0 ){
            frac = ovr[f];
          }
          else if( vol_frac[donor] == 0.0 ){
            frac = 0.0;
          }
          volFlux[f] += frac * velFC[f];
        }
      };
      //  faces this patch owns
      addVolFlux( volFluxX, uvel_FC, vol_fracX_FC, ovrX, d_ktInterfaceDA,
                  patch->getSFCXIterator(), IntVector(1,0,0) );
      addVolFlux( volFluxY, vvel_FC, vol_fracY_FC, ovrY, d_ktInterfaceDA,
                  patch->getSFCYIterator(), IntVector(0,1,0) );
      addVolFlux( volFluxZ, wvel_FC, vol_fracZ_FC, ovrZ, d_ktInterfaceDA,
                  patch->getSFCZIterator(), IntVector(0,0,1) );

      delete varBasket;

      //  the gas that passes through a sliver does not press on the solid there
      constCCVariable<Matrix3> sliverOut;
      constSFCXVariable<double> uFace;
      constSFCYVariable<double> vFace;
      constSFCZVariable<double> wFace;
      const bool slivers = ice_matl && d_cutRedistribute;
      if( slivers ){
        new_dw->get( sliverOut, Slb->sliverOut_CCLabel, indx, patch, m_gn, 0 );
        new_dw->get( uFace, lb->uvel_FCMELabel, indx, patch, m_gac, 1 );
        new_dw->get( vFace, lb->vvel_FCMELabel, indx, patch, m_gac, 1 );
        new_dw->get( wFace, lb->wvel_FCMELabel, indx, patch, m_gac, 1 );
      }
      for(CellIterator iter=patch->getCellIterator(); !iter.done();iter++) {
        IntVector c = *iter;
        if( slivers && sliverOut[c](2,0) > 0.0 ){
          const IntVector x = c + IntVector( 1, 0, 0 );
          const IntVector y = c + IntVector( 0, 1, 0 );
          const IntVector z = c + IntVector( 0, 0, 1 );
          auto g = [&]( const double frac ) -> double { return std::max( 0.0, frac ); };
          term2[c] += delT*( ( g( gasFracX[x] )*uFace[x] - g( gasFracX[c] )*uFace[c] )/dx.x() +
                             ( g( gasFracY[y] )*vFace[y] - g( gasFracY[c] )*vFace[c] )/dx.y() +
                             ( g( gasFracZ[z] )*wFace[z] - g( gasFracZ[c] )*wFace[c] )/dx.z() );
          continue;
        }
        term2[c] -= q_advected[c];
      }

      //__________________________________
      //   term1 contribution from models
      if(d_ice->d_models.size() > 0){
        constCCVariable<double> modelMass_src, modelVol_src;
        new_dw->get(modelMass_src, lb->modelMass_srcLabel, indx, patch, m_gn,0);

        for(CellIterator iter=patch->getCellIterator(); !iter.done();iter++) {
         IntVector c = *iter;
         term1[c] += modelMass_src[c] * (sp_vol_CC[m][c]* inv_vol);
        }
      }

      //__________________________________
      //  compute sum_rho_CC used by press_FC
      for(CellIterator iter=patch->getExtraCellIterator(); !iter.done();iter++){
        IntVector c = *iter;
        sum_rho_CC[c] += rho_CC[c];
      }
    }  //matl loop
    delete advector;
    delete mpmAdvector;

    //__________________________________
    //  add delP to press_equil
    //  AMR:  hit the extra cells, BC aren't set an you need a valid pressure there
    // THIS COULD BE TROUBLE
    for(CellIterator iter = patch->getExtraCellIterator(); !iter.done(); iter++) {
      IntVector c = *iter;
      press_CC[c] = press_equil[c];
    }

    //  FSPICE: a nearly closed cut cell keeps its neighbours' pressure
    constCCVariable<double> solidPD;
    if( d_ktInterfaceDA ){
      new_dw->get( solidPD, Slb->solidVolFracP_CCLabel, m_materialManager->getMaterial( "ICE", 0 )->getDWIndex(), patch, m_gn, 0 );
    }
    for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++) {
      IntVector c = *iter;
      double inv_sumKappa = 1.0/sumKappa[c];
      if( d_ktInterfaceDA && solidPD[c] < 1.0 && iceVolFrac[c] >= 1.0e-2 ){
        inv_sumKappa *= 1.0 - sharedPart( 1.0 - solidPD[c] );
      }
      delP_MassX[c]    =  term1[c] * inv_sumKappa;
      delP_Dilatate[c] = -term2[c] * inv_sumKappa;
      press_CC[c]      =  press_equil[c] + delP_MassX[c] + delP_Dilatate[c];
      press_CC[c]      = max(1.0e-12, press_CC[c]);  // CLAMP
//      delP_Dilatate[c] = press_CC[c] - delP_MassX[c] - press_equil[c];

    }

    //__________________________________
    //  set boundary conditions
    customBC_localVars* BC_localVars   = scinew customBC_localVars();

    preprocess_CustomBCs(TaskName::update_press_CC,old_dw, new_dw, lb,  patch, 999,
                          d_ice->d_BC_globalVars, BC_localVars);

    setBC(press_CC, placeHolder, sp_vol_CC, d_ice->d_surroundingMatl_indx,
          "sp_vol", "Pressure", patch ,m_materialManager, 0, new_dw,
          d_ice->d_BC_globalVars, BC_localVars, isNotInitialTimeStep );
    delete_CustomBCs(d_ice->d_BC_globalVars, BC_localVars);

  }  // patch loop

}

//______________________________________________________________________
//  Gas pressure on cut-cell faces and on the surface piece
//  (Colella et al., J. Comput. Phys. 211, 2006, eqs. 18-21, 49)
namespace {
  const double cutGasMin = 1.0e-2;   // a cell holds real gas, 10x the trace volume fraction

  //  1: trace gas, 0: real gas, linear between
  double traceWeight( double vf )
  {
    const double t = 1.0e-3;
    return std::min( 1.0, std::max( 0.0, ( 10.0*t - vf )/( 9.0*t ) ) );
  }
  //  also 1 where the gas is locked to the solid
  double lockWeightCC( double vf, double s, double phiMin )
  {
    if( !( s > 1.0e-9 ) ){
      return 0.0;
    }
    const double wMixed = ( s - ( 1.0 - 0.5*phiMin ) )/( 0.25*phiMin );
    return std::min( 1.0, std::max( traceWeight( vf ), std::max( 0.0, wMixed ) ) );
  }

  //  open part of face R, as far as the cell beyond it holds gas.  Otherwise it is a wall.
  template<class AV, class VF>
  double gasAperture( const AV & aper, const IntVector & R, const VF & gasVF, const IntVector & other )
  {
    return aper[R]*( 1.0 - traceWeight( gasVF[other] ) );
  }

  template<class V>
  bool inWindow( const V & v, const IntVector & c )
  {
    const IntVector lo = v.getLowIndex();
    const IntVector hi = v.getHighIndex();
    return c.x() >= lo.x() && c.y() >= lo.y() && c.z() >= lo.z() &&
           c.x() <  hi.x() && c.y() <  hi.y() && c.z() <  hi.z();
  }

  //  Gas pressure at the centroid of face R's open part and its weight wOut against the stock
  //  face pressure.  False if the face is closed.
  template<class AV, class CV>
  bool cutFacePressure( int dir, const IntVector & R, const AV & aper, const CV & cen,
                        const constCCVariable<double> & gasVF,
                        const constCCVariable<double> & press,
                        const Vector & dx, double & pOut, double & wOut )
  {
    IntVector e( 0, 0, 0 );
    e[dir] = 1;
    const IntVector L = R - e;
    wOut = 1.0 - std::max( traceWeight( gasVF[L] ), traceWeight( gasVF[R] ) );
    if( !( aper[R] > 0.0 ) || !( wOut > 0.0 ) ){
      return false;
    }
    const double pf = 0.5*( press[L] + press[R] );
    if( aper[R] >= 1.0 ){
      pOut = pf;
      return true;
    }
    auto usable = [&]( const IntVector & F ) -> bool {
      return inWindow( gasVF, F - e ) && inWindow( gasVF, F ) && inWindow( aper, F ) &&
             aper[F] > 0.0 && gasVF[F - e] >= cutGasMin && gasVF[F] >= cutGasMin;
    };
    auto pFace = [&]( const IntVector & F ) -> double {
      return 0.5*( press[F - e] + press[F] );
    };
    const Vector off = cen[R];
    const int t1 = ( dir + 1 )%3;
    const int t2 = ( dir + 2 )%3;
    double s1 = std::min( 1.0, std::fabs( off[t1] )/dx[t1] );
    double s2 = std::min( 1.0, std::fabs( off[t2] )/dx[t2] );
    IntVector d1( 0, 0, 0 ), d2( 0, 0, 0 );
    d1[t1] = ( off[t1] >= 0.0 ) ? 1 : -1;
    d2[t2] = ( off[t2] >= 0.0 ) ? 1 : -1;
    double p1 = pf, p2 = pf, p12 = pf;
    if( s1 > 0.0 ){
      if( usable( R + d1 ) ){
        p1 = pFace( R + d1 );
      } else {
        s1 = 0.0;
      }
    }
    if( s2 > 0.0 ){
      if( usable( R + d2 ) ){
        p2 = pFace( R + d2 );
      } else {
        s2 = 0.0;
      }
    }
    if( s1 > 0.0 && s2 > 0.0 ){
      if( usable( R + d1 + d2 ) ){
        p12 = pFace( R + d1 + d2 );
      } else if( s1 >= s2 ){
        s2 = 0.0;
      } else {
        s1 = 0.0;
      }
    }
    pOut = ( 1.0 - s1 )*( 1.0 - s2 )*pf + s1*( 1.0 - s2 )*p1 + ( 1.0 - s1 )*s2*p2 + s1*s2*p12;
    return true;
  }

  //  Centroid of the polygon where the plane n.x = d cuts the box prod_i [-L_i/2, L_i/2].
  //  False if the plane misses the box.
  bool planeBoxCentroid( const Vector & n, const Vector & L, double d, Vector & xB )
  {
    Vector pts[24];
    int np = 0;
    const double tol = 1.0e-12*( L.x() + L.y() + L.z() );
    const double h[3] = { 0.5*L.x(), 0.5*L.y(), 0.5*L.z() };
    for( int k = 0; k < 3; k++ ){                 // edges along axis k
      const int a = ( k + 1 )%3;
      const int b = ( k + 2 )%3;
      for( int sa = -1; sa <= 1; sa += 2 ){
        for( int sb = -1; sb <= 1; sb += 2 ){
          Vector p0( 0.0, 0.0, 0.0 );
          p0[a] = sa*h[a];
          p0[b] = sb*h[b];
          p0[k] = -h[k];
          Vector p1 = p0;
          p1[k] = h[k];
          const double f0 = Dot( n, p0 ) - d;
          const double f1 = Dot( n, p1 ) - d;
          const bool on0 = std::fabs( f0 ) <= tol;
          const bool on1 = std::fabs( f1 ) <= tol;
          if( on0 || on1 ){
            if( on0 ){ pts[np++] = p0; }        // repeated corners add no area
            if( on1 ){ pts[np++] = p1; }
          } else if( ( f0 < 0.0 ) != ( f1 < 0.0 ) ){
            pts[np++] = p0 + ( p1 - p0 )*( f0/( f0 - f1 ) );
          }
        }
      }
    }
    if( np < 3 ){
      return false;
    }
    Vector mid( 0.0, 0.0, 0.0 );
    for( int i = 0; i < np; i++ ){
      mid += pts[i];
    }
    mid *= 1.0/(double)np;
    //  order the vertices by angle about n, then fan from the mean
    Vector u = ( std::fabs( n.x() ) < 0.9 ) ? Cross( n, Vector( 1.0, 0.0, 0.0 ) ) : Cross( n, Vector( 0.0, 1.0, 0.0 ) );
    u.normalize();
    const Vector v = Cross( n, u );
    double ang[24];
    for( int i = 0; i < np; i++ ){
      ang[i] = std::atan2( Dot( pts[i] - mid, v ), Dot( pts[i] - mid, u ) );
    }
    for( int i = 1; i < np; i++ ){                // insertion sort
      for( int j = i; j > 0 && ang[j] < ang[j - 1]; j-- ){
        std::swap( ang[j], ang[j - 1] );
        std::swap( pts[j], pts[j - 1] );
      }
    }
    double area = 0.0;
    Vector acc( 0.0, 0.0, 0.0 );
    for( int i = 0; i < np; i++ ){
      const Vector & p = pts[i];
      const Vector & q = pts[( i + 1 )%np];
      const double a = 0.5*Cross( p - mid, q - mid ).length();
      area += a;
      acc  += ( mid + p + q )*( a/3.0 );
    }
    xB = ( area > 0.0 ) ? acc*( 1.0/area ) : mid;
    return true;
  }

  //______________________________________________________________________
  //  Viscous and conductive flux through an open face next to a cut cell: rescale ICE's
  //  face flux to the open area times the full coefficient, alpha_f A_f coeff_f grad
  template<class FV, class AV>
  void cutFaceDiffusionWeight( const IntVector & lo, const IntVector & hi, int dir,
                               const AV & aper, const constCCVariable<double> & s,
                               const constCCVariable<double> & vf,
                               const CCVariable<double> & coeff, double phiMin, FV & flux )
  {
    IntVector e( 0, 0, 0 );
    e[dir] = 1;
    const double solidTiny = 1.0e-9;
    for( CellIterator it( lo, hi + e ); !it.done(); it++ ){
      const IntVector R = *it;
      const IntVector L = R - e;
      if( !( s[L] > solidTiny || s[R] > solidTiny ) ){
        continue;
      }
      const double wLock = std::max( lockWeightCC( vf[L], s[L], phiMin ), lockWeightCC( vf[R], s[R], phiMin ) );
      if( !( wLock < 1.0 ) ){
        continue;
      }
      const double tL = coeff[L]*vf[L];
      const double tR = coeff[R]*vf[R];
      const double wOld = 2.0*tL*tR/( tL + tR + 1.0e-100 );
      if( !( wOld > 0.0 ) ){
        continue;
      }
      const double cF = 2.0*coeff[L]*coeff[R]/( coeff[L] + coeff[R] );
      flux[R] = flux[R]*( 1.0 + ( 1.0 - wLock )*( aper[R]*cF/wOld - 1.0 ) );
    }
  }
}

/* _____________________________________________________________________
 Function:  SPICE::computePressFace--
 Purpose:   Driver function that is called by task computePressFC
 Copied from ICE::computePressFace
_____________________________________________________________________  */
template <class T, class AT> void SPICE::computePressFace(CellIterator iter,
                                              int dir,
                                              IntVector adj_offset,
                                              constCCVariable<double>& sum_rho,
                                              constCCVariable<double>& press_CC,
                                              T& press_FC,
                                              const KTFacePressInfo<AT>* kt)
{
  for(;!iter.done(); iter++){
    IntVector R = *iter;
    IntVector L = R + adj_offset;

    if( kt ){
      // KT face pressure: alphaOwn*pOwn + alphaNei*pNei
      IntVector Pm1 = L + adj_offset;
      IntVector Np1 = R - adj_offset;

      bool firstOrderOwn, firstOrderNei;
      centralUpwind::ktStencilFlags( Pm1, Np1, dir, kt->lo, kt->hi, kt->periodic,
                      firstOrderOwn, firstOrderNei );

      const IntVector & Pm1Safe = firstOrderOwn ? L : Pm1;
      const IntVector & Np1Safe = firstOrderNei ? R : Np1;

      double pOwn, pNei;
      Uintah::centralUpwind::ownNei( press_CC[Pm1Safe], press_CC[L],
                                     press_CC[R], press_CC[Np1Safe],
                                     d_ktLimiter, firstOrderOwn, firstOrderNei,
                                     pOwn, pNei );

      double alphaOwn = (*kt->alphaOwn)[R];
      press_FC[R] = alphaOwn*pOwn + (1.0 - alphaOwn)*pNei;

      if( kt->open ){
        // FSPICE: blend toward the stock face pressure next to solid cells.  On an open face
        // between two gas cells use the gas's own pressure.
        const double w = (*kt->open)[R];
        if( w < 1.0 ){
          double pICE = ( press_CC[R] * sum_rho[L] + press_CC[L] * sum_rho[R] )/
                        ( sum_rho[R] + sum_rho[L] );
          double pGas, wGas;
          if( kt->cutFace && (*kt->cutFace)( R, pGas, wGas ) ){
            pICE += wGas*( pGas - pICE );
          }
          press_FC[R] = w*press_FC[R] + (1.0 - w)*pICE;
        }
      }
    }
    else {
      press_FC[R] = (press_CC[R] * sum_rho[L] + press_CC[L] * sum_rho[R])/
        (sum_rho[R] + sum_rho[L]);
    }
  }
}

/* _____________________________________________________________________
 Task:  SPICE::computePressFC--
 Purpose:
         This function calculates the face centered pressure on each of the
         cell faces for every cell in the computational domain and a single
         layer of ghost cells.
 Copied from ICE::computePressFC
_____________________________________________________________________  */
void SPICE::computePressFC(const ProcessorGroup *,
                         const PatchSubset    * patches,
                         const MaterialSubset * /*matls*/,
                         DataWarehouse        * old_dw,
                         DataWarehouse        * new_dw)
{
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);

    printTask(patches, patch, m_spice_tasks, "SPICE::computePressFC" );

    constCCVariable<double> press_CC;
    constCCVariable<double> sum_rho_CC;

    // must match scheduleComputePressFC
    bool useKT = d_useCentralUpwind && d_ktFacePress;
    int pressCCGhostCells = useKT ? 2 : 1;

    new_dw->get( press_CC,  lb->press_CCLabel,   0,patch,m_gac,pressCCGhostCells );
    new_dw->get( sum_rho_CC,lb->sum_rho_CCLabel, 0,patch,m_gac,1 );

    constSFCXVariable<double> ktAlphaOwnX;
    constSFCYVariable<double> ktAlphaOwnY;
    constSFCZVariable<double> ktAlphaOwnZ;
    constSFCXVariable<double> ktOpenX;
    constSFCYVariable<double> ktOpenY;
    constSFCZVariable<double> ktOpenZ;
    IntVector ktLo, ktHi, ktPeriodic;

    if( useKT ){
      int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
      new_dw->get( ktAlphaOwnX, Slb->ktAlphaOwn_FCXLabel, iceIndx,patch,m_gn,0 );
      new_dw->get( ktAlphaOwnY, Slb->ktAlphaOwn_FCYLabel, iceIndx,patch,m_gn,0 );
      new_dw->get( ktAlphaOwnZ, Slb->ktAlphaOwn_FCZLabel, iceIndx,patch,m_gn,0 );
      if( d_ice->d_with_mpm ){
        new_dw->get( ktOpenX, Slb->ktOpen_FCXLabel, iceIndx,patch,m_gn,0 );
        new_dw->get( ktOpenY, Slb->ktOpen_FCYLabel, iceIndx,patch,m_gn,0 );
        new_dw->get( ktOpenZ, Slb->ktOpen_FCZLabel, iceIndx,patch,m_gn,0 );
      }

      const Level* level = getLevel(patches);
      level->findCellIndexRange(ktLo, ktHi);
      ktPeriodic = level->getPeriodicBoundaries();
    }

    SFCXVariable<double> pressX_FC;
    SFCYVariable<double> pressY_FC;
    SFCZVariable<double> pressZ_FC;

    new_dw->allocateAndPut( pressX_FC, lb->pressX_FCLabel, 0, patch );
    new_dw->allocateAndPut( pressY_FC, lb->pressY_FCLabel, 0, patch );
    new_dw->allocateAndPut( pressZ_FC, lb->pressZ_FCLabel, 0, patch );

    vector<IntVector> adj_offset(3);
    adj_offset[0] = IntVector(-1, 0, 0);    // X faces
    adj_offset[1] = IntVector(0, -1, 0);    // Y faces
    adj_offset[2] = IntVector(0,  0, -1);   // Z faces

    KTFacePressInfo<constSFCXVariable<double> > ktInfoX{ &ktAlphaOwnX, ktLo, ktHi, ktPeriodic,
                                                         d_ice->d_with_mpm ? &ktOpenX : nullptr };
    KTFacePressInfo<constSFCYVariable<double> > ktInfoY{ &ktAlphaOwnY, ktLo, ktHi, ktPeriodic,
                                                         d_ice->d_with_mpm ? &ktOpenY : nullptr };
    KTFacePressInfo<constSFCZVariable<double> > ktInfoZ{ &ktAlphaOwnZ, ktLo, ktHi, ktPeriodic,
                                                         d_ice->d_with_mpm ? &ktOpenZ : nullptr };

    //__________________________________
    //  FSPICE cut cells: gas pressure at the centroid of each face's open part
    constCCVariable<double>   gasVF;
    constSFCXVariable<double> aperX;
    constSFCYVariable<double> aperY;
    constSFCZVariable<double> aperZ;
    constSFCXVariable<Vector> cenX;
    constSFCYVariable<Vector> cenY;
    constSFCZVariable<Vector> cenZ;
    std::function<bool(const IntVector &, double &, double &)> cutX, cutY, cutZ;
    if( useKT && d_ice->d_with_mpm && d_ktInterfaceDA ){
      const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
      new_dw->get( gasVF, lb->vol_frac_CCLabel,           iceIndx, patch, m_gac, 1 );
      new_dw->get( aperX, Slb->gasAperture_FCXLabel,      iceIndx, patch, m_gac, 2 );
      new_dw->get( aperY, Slb->gasAperture_FCYLabel,      iceIndx, patch, m_gac, 2 );
      new_dw->get( aperZ, Slb->gasAperture_FCZLabel,      iceIndx, patch, m_gac, 2 );
      new_dw->get( cenX,  Slb->gasFaceCentroid_FCXLabel,  iceIndx, patch, m_gn,  0 );
      new_dw->get( cenY,  Slb->gasFaceCentroid_FCYLabel,  iceIndx, patch, m_gn,  0 );
      new_dw->get( cenZ,  Slb->gasFaceCentroid_FCZLabel,  iceIndx, patch, m_gn,  0 );
      const Vector dxV = patch->dCell();
      cutX = [&, dxV]( const IntVector & R, double & p, double & w ){
        return cutFacePressure( 0, R, aperX, cenX, gasVF, press_CC, dxV, p, w );
      };
      cutY = [&, dxV]( const IntVector & R, double & p, double & w ){
        return cutFacePressure( 1, R, aperY, cenY, gasVF, press_CC, dxV, p, w );
      };
      cutZ = [&, dxV]( const IntVector & R, double & p, double & w ){
        return cutFacePressure( 2, R, aperZ, cenZ, gasVF, press_CC, dxV, p, w );
      };
      ktInfoX.cutFace = &cutX;
      ktInfoY.cutFace = &cutY;
      ktInfoZ.cutFace = &cutZ;
    }

    //__________________________________
    //  For each face compute the pressure
    computePressFace<SFCXVariable<double>, constSFCXVariable<double> >(patch->getSFCXIterator(), 0,
                                       adj_offset[0], sum_rho_CC, press_CC,
                                       pressX_FC, useKT ? &ktInfoX : nullptr);

    computePressFace<SFCYVariable<double>, constSFCYVariable<double> >(patch->getSFCYIterator(), 1,
                                       adj_offset[1], sum_rho_CC, press_CC,
                                       pressY_FC, useKT ? &ktInfoY : nullptr);

    computePressFace<SFCZVariable<double>, constSFCZVariable<double> >(patch->getSFCZIterator(), 2,
                                       adj_offset[2], sum_rho_CC, press_CC,
                                       pressZ_FC, useKT ? &ktInfoZ : nullptr);

    //__________________________________
    //  A wall that lies on a grid face: p + Z u, u the gas's velocity into the solid,
    //  Z = rho c/( 1 + c dt/dx ), but not below the pressure an expansion leaves at the wall
    if( useKT && d_ice->d_with_mpm && d_ktInterfaceDA ){
      const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
      const Vector dx   = patch->dCell();
      const double cutGasMin = 1.0e-2;                   // 10 traceVolFrac: real gas
      delt_vartype delT;
      old_dw->get( delT, lb->delTLabel, getLevel( patches ) );
      constCCVariable<double> rhoGas, sound, solidP;
      constCCVariable<Vector> velGas;
      old_dw->get( velGas, lb->vel_CCLabel,            iceIndx, patch, m_gac, 1 );
      new_dw->get( rhoGas, lb->rho_CCLabel,            iceIndx, patch, m_gac, 1 );
      new_dw->get( sound,  lb->speedSound_CCLabel,     iceIndx, patch, m_gac, 1 );
      new_dw->get( solidP, Slb->solidVolFracP_CCLabel, iceIndx, patch, m_gac, 1 );
      const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );
      std::vector<constCCVariable<Vector> > velS( numMPM );
      std::vector<constCCVariable<double> > vfS( numMPM );
      for( unsigned int i = 0; i < numMPM; i++ ){
        const int mi = m_materialManager->getMaterial( "MPM", i )->getDWIndex();
        new_dw->get( velS[i], lb->vel_CCLabel,      mi, patch, m_gac, 1 );
        new_dw->get( vfS[i],  lb->vol_frac_CCLabel, mi, patch, m_gac, 1 );
      }
      IntVector loI, hiI;
      getLevel( patches )->findInteriorCellIndexRange( loI, hiI );
      const IntVector periodicBC = getLevel( patches )->getPeriodicBoundaries();

      auto wallFaces = [&]( int dir, CellIterator it, auto & press_FC ){
        IntVector e( 0, 0, 0 );
        e[dir] = 1;
        for( ; !it.done(); it++ ){
          const IntVector R = *it;
          const IntVector L = R - e;
          if( periodicBC[dir] == 0 && ( L[dir] < loI[dir] || R[dir] >= hiI[dir] ) ){
            continue;                                    // a face of the domain
          }
          const bool gasL = gasVF[L] >= cutGasMin && !( solidP[L] > 0.0 );
          const bool gasR = gasVF[R] >= cutGasMin && !( solidP[R] > 0.0 );
          //  gas in a cell without room has the solid's pressure
          const double roomMin = 0.25*( 1.0 - d_ktCoveredSolid );    // as in accumulateMomentumSourceSinks
          const bool wallL = !( 1.0 - solidP[L] > roomMin );
          const bool wallR = !( 1.0 - solidP[R] > roomMin );
          if( !( ( gasL && wallR ) || ( gasR && wallL ) ) ){
            continue;
          }
          const IntVector g = gasL ? L : R;
          const IntVector s = gasL ? R : L;
          double vf = 0.0;
          double uS = 0.0;
          for( unsigned int i = 0; i < numMPM; i++ ){
            vf += vfS[i][s];
            uS += vfS[i][s]*velS[i][s][dir];
          }
          uS = ( vf > 0.0 ) ? uS/vf : 0.0;
          const double into = ( gasL ? 1.0 : -1.0 )*( velGas[g][dir] - uS );
          const double p    = press_CC[g];
          const double rho  = rhoGas[g]/gasVF[g];
          const double Z    = rho*sound[g]/( 1.0 + sound[g]*(double)delT/dx[dir] );
          const double gam  = rho*sound[g]*sound[g]/p;
          const double b    = std::max( 0.0, 1.0 + 0.5*( gam - 1.0 )*into/sound[g] );
          press_FC[R] = ( into < 0.0 ) ? std::max( p + Z*into, p*std::pow( b, 2.0*gam/( gam - 1.0 ) ) )
                                       : p + Z*into;
        }
      };
      wallFaces( 0, patch->getSFCXIterator(), pressX_FC );
      wallFaces( 1, patch->getSFCYIterator(), pressY_FC );
      wallFaces( 2, patch->getSFCZIterator(), pressZ_FC );
    }
  }  // patch loop
}

/*______________________________________________________________________
 Task:     SPICE::viscousShearStress
 Purpose:  ICE::viscousShearStress plus the viscous dissipation.
 Copied from ICE::viscousShearStress

 Dissipation:  Q_c = sum_faces (A/2) tau_f . (u_nb - u_c), half of each face's to each cell.

 FSPICE: cells whose gas is locked to the solid reflect the velocity of the gas beside
 them about the solid's, as ICE does at a Dirichlet wall.  The stress on the surface
 itself is SPICE::interfaceShear's.
______________________________________________________________________*/
void SPICE::viscousShearStress(const ProcessorGroup *,
                               const PatchSubset    * patches,
                               const MaterialSubset * /*matls*/,
                               DataWarehouse        * old_dw,
                               DataWarehouse        * new_dw)
{
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches, patch, m_spice_tasks, "SPICE::viscousShearStress" );

    IntVector right, left, top, bottom, front, back;

    Vector dx    = patch->dCell();
    double areaX = dx.y() * dx.z();
    double areaY = dx.x() * dx.z();
    double areaZ = dx.x() * dx.y();

    //__________________________________
    //  Matl loop
    unsigned int numMatls = m_materialManager->getNumMatls( "ICE" );

    for (unsigned int m = 0; m < numMatls; m++) {
      ICEMaterial* ice_matl = (ICEMaterial*) m_materialManager->getMaterial( "ICE", m);
      int indx = ice_matl->getDWIndex();

      CCVariable<Vector>   viscous_src;
      CCVariable<double>   viscousHeat;
      new_dw->allocateAndPut( viscous_src,  lb->viscous_src_CCLabel,  indx, patch);
      new_dw->allocateAndPut( viscousHeat,  Slb->viscousHeat_CCLabel, indx, patch);
      viscous_src.initialize( Vector(0.,0.,0.) );
      viscousHeat.initialize( 0.0 );

      //__________________________________
      // Compute Viscous diffusion for this matl
      if( d_ice->d_doFullShearStressTask ){

        PerPatch<int> computePatchFlag;
        new_dw->get( computePatchFlag, lb->isViscosityDefinedFlagLabel, indx, patch);

        SFCXVariable<Vector> tau_X_FC;
        SFCYVariable<Vector> tau_Y_FC;
        SFCZVariable<Vector> tau_Z_FC;

        new_dw->allocateAndPut( tau_X_FC, lb->tau_X_FCLabel, indx,patch );
        new_dw->allocateAndPut( tau_Y_FC, lb->tau_Y_FCLabel, indx,patch );
        new_dw->allocateAndPut( tau_Z_FC, lb->tau_Z_FCLabel, indx,patch );

        tau_X_FC.initialize( Vector(0.0) );  // DEFAULT VALUE
        tau_Y_FC.initialize( Vector(0.0) );
        tau_Z_FC.initialize( Vector(0.0) );

        //__________________________________
        //  compute the shear stress terms
        if( ice_matl->isDynViscosityDefined() || computePatchFlag ) {

          CCVariable<double>        tot_viscosity;     // total viscosity
          CCVariable<double>        viscosity;         // total *OR* molecular viscosity;
          constCCVariable<double>   molecularVis;      // molecular viscosity
          constCCVariable<Vector>   velTau_CC;
          constCCVariable<double>   vol_frac;
          constCCVariable<double>   rho_CC;

          new_dw->get( vol_frac,     lb->vol_frac_CCLabel, indx, patch, m_gac,2 );
          new_dw->get( rho_CC,       lb->rho_CCLabel,      indx, patch, m_gac,2 );
          new_dw->get( molecularVis, lb->viscosityLabel,   indx, patch, m_gac,2 );
          new_dw->get( velTau_CC,    lb->velTau_CCLabel,   indx, patch, m_gac,2 );

          //  FSPICE: reflect the gas velocity in cells locked to the solid
          CCVariable<Vector> velTauWall;
          if( d_ice->d_with_mpm ){
            constCCVariable<double> s;
            new_dw->get( s, Slb->solidVolFracP_CCLabel, indx, patch, m_gac,2 );

            const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );
            std::vector< constCCVariable<Vector> > velS( numMPM );
            std::vector< constCCVariable<double> > vfS( numMPM );
            for( unsigned int i = 0; i < numMPM; i++ ){
              const int mpmIndx = m_materialManager->getMaterial( "MPM", i )->getDWIndex();
              new_dw->get( velS[i], lb->vel_CCLabel,      mpmIndx, patch, m_gac,1 );
              new_dw->get( vfS[i],  lb->vol_frac_CCLabel, mpmIndx, patch, m_gac,1 );
            }

            new_dw->allocateTemporary( velTauWall, patch, m_gac,2 );
            velTauWall.copyData( velTau_CC );

            //  cells the stencil reads: the patch plus one layer, inside the domain
            const Level* level = patch->getLevel();
            IntVector loI, hiI;
            level->findInteriorCellIndexRange( loI, hiI );
            const IntVector periodic = level->getPeriodicBoundaries();
            IntVector lo = patch->getCellLowIndex()  - IntVector( 1, 1, 1 );
            IntVector hi = patch->getCellHighIndex() + IntVector( 1, 1, 1 );
            for( int k = 0; k < 3; k++ ){
              if( periodic[k] == 0 ){
                lo[k] = std::max( lo[k], loI[k] );
                hi[k] = std::min( hi[k], hiI[k] );
              }
            }
            auto inDomain = [&]( const IntVector & c ) -> bool {
              for( int k = 0; k < 3; k++ ){
                if( periodic[k] == 0 && ( c[k] < loI[k] || c[k] >= hiI[k] ) ){
                  return false;
                }
              }
              return true;
            };
            const IntVector unit[3] = { IntVector(1,0,0), IntVector(0,1,0), IntVector(0,0,1) };

            //  as InterfaceScalarExch::lockWeight, with the sharp solid fraction
            const double traceVolFrac = 1.0e-3;
            const double phiMin       = 1.0 - d_ktCoveredSolid;
            auto lockW = [&]( const IntVector & c ) -> double {
              if( !( s[c] > 1.0e-9 ) ){
                return 0.0;
              }
              const double wTrace = ( 10.0*traceVolFrac - vol_frac[c] )/( 9.0*traceVolFrac );
              const double wMixed = ( s[c] - ( 1.0 - 0.5*phiMin ) )/( 0.25*phiMin );
              return std::min( 1.0, std::max( 0.0, std::max( wTrace, wMixed ) ) );
            };
            for( CellIterator it( lo, hi ); !it.done(); it++ ){
              const IntVector c = *it;
              const double w = lockW( c );
              if( !( w > 0.0 ) ){
                continue;
              }
              double vfSum = 0.0;
              Vector uS( 0.0, 0.0, 0.0 );
              for( unsigned int i = 0; i < numMPM; i++ ){
                vfSum += vfS[i][c];
                uS    += velS[i][c]*vfS[i][c];
              }
              if( !( vfSum > 0.0 ) ){
                continue;
              }
              uS = uS/vfSum;

              Vector refl( 0.0, 0.0, 0.0 );
              int nGas = 0;
              for( int d = 0; d < 3; d++ ){
                for( int side = -1; side <= 1; side += 2 ){
                  const IntVector g = c + unit[d]*side;
                  if( inDomain( g ) && lockW( g ) < 1.0 ){
                    refl += uS*2.0 - velTau_CC[g];
                    nGas++;
                  }
                }
              }
              if( nGas > 0 ){
                velTauWall[c] = refl*( w/(double)nGas ) + velTau_CC[c]*( 1.0 - w );
              }
            }
            velTau_CC = velTauWall;
          }

          // don't alter the original value
          new_dw->allocateTemporary( tot_viscosity, patch, m_gac,2 );
          new_dw->allocateTemporary( viscosity,     patch, m_gac,2 );
          viscosity.copyData(molecularVis);

          // Use temporary arrays to eliminate the communication of shear stress components
          // across the network.  Normally you would compute them in a separate task and then
          // require them with ghostCells to compute the divergence.
          SFCXVariable<Vector> Ttau_X_FC;
          SFCYVariable<Vector> Ttau_Y_FC;
          SFCZVariable<Vector> Ttau_Z_FC;

          new_dw->allocateTemporary( Ttau_X_FC, patch, m_gac,1 );
          new_dw->allocateTemporary( Ttau_Y_FC, patch, m_gac,1 );
          new_dw->allocateTemporary( Ttau_Z_FC, patch, m_gac,1 );

          Vector evilNum( std::numeric_limits<double>::quiet_NaN() );

          Ttau_X_FC.initialize( evilNum );
          Ttau_Y_FC.initialize( evilNum );
          Ttau_Z_FC.initialize( evilNum );

          // turbulence model
          if( d_ice->d_turbulence ){
            d_ice->d_turbulence->callTurb( new_dw, patch, velTau_CC, rho_CC, vol_frac, indx, lb,
                                           m_materialManager, molecularVis, tot_viscosity );
            viscosity.copyData(tot_viscosity);
          }

          computeTauComponents( patch, vol_frac, velTau_CC, viscosity, Ttau_X_FC, Ttau_Y_FC, Ttau_Z_FC);

          //  FSPICE cut cells: full viscosity on the open faces
          if( d_ice->d_with_mpm && d_ktInterfaceDA ){
            constCCVariable<double>   sC;
            constSFCXVariable<double> aX;
            constSFCYVariable<double> aY;
            constSFCZVariable<double> aZ;
            new_dw->get( sC, Slb->solidVolFracP_CCLabel, indx, patch, m_gac, 1 );
            new_dw->get( aX, Slb->gasAperture_FCXLabel,  indx, patch, m_gac, 1 );
            new_dw->get( aY, Slb->gasAperture_FCYLabel,  indx, patch, m_gac, 1 );
            new_dw->get( aZ, Slb->gasAperture_FCZLabel,  indx, patch, m_gac, 1 );
            const double phiMin = 1.0 - d_ktCoveredSolid;
            const IntVector lo = patch->getCellLowIndex();
            const IntVector hi = patch->getCellHighIndex();
            cutFaceDiffusionWeight( lo, hi, 0, aX, sC, vol_frac, viscosity, phiMin, Ttau_X_FC );
            cutFaceDiffusionWeight( lo, hi, 1, aY, sC, vol_frac, viscosity, phiMin, Ttau_Y_FC );
            cutFaceDiffusionWeight( lo, hi, 2, aZ, sC, vol_frac, viscosity, phiMin, Ttau_Z_FC );
          }


          // wall model
          if( d_ice->d_WallShearStressModel ){
            d_ice->d_WallShearStressModel -> computeWallShearStresses( old_dw, new_dw, patch, indx,
                                                                       vol_frac, velTau_CC, molecularVis, rho_CC,
                                                                       Ttau_X_FC, Ttau_Y_FC, Ttau_Z_FC);
          }

          for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
            IntVector c = *iter;
            right    = c + IntVector(1,0,0);    left     = c + IntVector(0,0,0);
            top      = c + IntVector(0,1,0);    bottom   = c + IntVector(0,0,0);
            front    = c + IntVector(0,0,1);    back     = c + IntVector(0,0,0);

            viscous_src[c].x(  (Ttau_X_FC[right].x() - Ttau_X_FC[left].x())  * areaX +
                               (Ttau_Y_FC[top].x()   - Ttau_Y_FC[bottom].x())* areaY +
                               (Ttau_Z_FC[front].x() - Ttau_Z_FC[back].x())  * areaZ  );

            viscous_src[c].y(  (Ttau_X_FC[right].y() - Ttau_X_FC[left].y())  * areaX +
                               (Ttau_Y_FC[top].y()   - Ttau_Y_FC[bottom].y())* areaY +
                               (Ttau_Z_FC[front].y() - Ttau_Z_FC[back].y())  * areaZ  );

            viscous_src[c].z(  (Ttau_X_FC[right].z() - Ttau_X_FC[left].z())  * areaX +
                               (Ttau_Y_FC[top].z()   - Ttau_Y_FC[bottom].z())* areaY +
                               (Ttau_Z_FC[front].z() - Ttau_Z_FC[back].z())  * areaZ  );

            //  viscous dissipation: half of each face's A tau . (u_R - u_L) to each cell
            const Vector u_c = velTau_CC[c];
            viscousHeat[c] = 0.5*(
                ( Dot( Ttau_X_FC[right], velTau_CC[c + IntVector(1,0,0)] - u_c )
                + Dot( Ttau_X_FC[left],  u_c - velTau_CC[c - IntVector(1,0,0)] ) ) * areaX
              + ( Dot( Ttau_Y_FC[top],    velTau_CC[c + IntVector(0,1,0)] - u_c )
                + Dot( Ttau_Y_FC[bottom], u_c - velTau_CC[c - IntVector(0,1,0)] ) ) * areaY
              + ( Dot( Ttau_Z_FC[front], velTau_CC[c + IntVector(0,0,1)] - u_c )
                + Dot( Ttau_Z_FC[back],  u_c - velTau_CC[c - IntVector(0,0,1)] ) ) * areaZ );
          }
          // copy the temporary data
          tau_X_FC.copyPatch( Ttau_X_FC, tau_X_FC.getLowIndex(), tau_X_FC.getHighIndex() );
          tau_Y_FC.copyPatch( Ttau_Y_FC, tau_Y_FC.getLowIndex(), tau_Y_FC.getHighIndex() );
          tau_Z_FC.copyPatch( Ttau_Z_FC, tau_Z_FC.getLowIndex(), tau_Z_FC.getHighIndex() );

          IntVector badCell;
          if ( is_NanInf_V( viscous_src, badCell) ) {
            ostringstream warn;
            warn << "SPICE::viscousShearStress: " << badCell << ", viscousSrc is either a Nan or Inf.\n "
                 << "Primitive Variables: "
                 << " vol_frac: " << vol_frac[badCell] << " rho_CC: " << rho_CC[badCell]
                 << "\n  viscosity: " << viscosity[badCell] << " velTau_CC:" << velTau_CC[badCell]
                 << "\n viscous_src: " << viscous_src[badCell];
            throw InvalidValue(warn.str(), __FILE__, __LINE__);
          }
          if ( is_NanInf( viscousHeat, badCell) ) {
            ostringstream warn;
            warn << "SPICE::viscousShearStress: " << badCell << ", viscousHeat is either a Nan or Inf.\n "
                 << " velTau_CC:" << velTau_CC[badCell] << " viscosity: " << viscosity[badCell];
            throw InvalidValue(warn.str(), __FILE__, __LINE__);
          }
        } // compute on this patch
      } // isViscosityDefined
    }  // matl loop
  }  // patch loop
}

namespace {
  //  an open cell with real gas next to a cell with solid
  bool besideSolid( const constCCVariable<double> & solid, const constCCVariable<double> & gasFrac, const IntVector & c )
  {
    if( solid[c] > 0.0 || !( gasFrac[c] >= 1.0e-2 ) ){   // 10 traceVolFrac
      return false;
    }
    for( int d = 0; d < 3; d++ ){
      IntVector e( 0, 0, 0 );
      e[d] = 1;
      if( solid[c - e] > 0.0 || solid[c + e] > 0.0 ){
        return true;
      }
    }
    return false;
  }
}

/* _____________________________________________________________________
 Task:      SPICE::accumulateMomentumSourceSinks
 Purpose:   accumulate all of the sources/sinks of momentum
 Copied from ICE::accumulateMomentumSourceSinks
_____________________________________________________________________  */
void SPICE::accumulateMomentumSourceSinks(const ProcessorGroup  *,
                                        const PatchSubset     * patches,
                                        const MaterialSubset  * /*matls*/,
                                        DataWarehouse         * old_dw,
                                        DataWarehouse         * new_dw)
{
  const Level* level = getLevel(patches);
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);

    printTask(patches, patch, m_spice_tasks, "SPICE::accumulateMomentumSourceSinks" );

    IntVector right, left, top, bottom, front, back;

    delt_vartype delT;
    old_dw->get(delT, lb->delTLabel, level);

    Vector dx      = patch->dCell();
    double vol     = dx.x() * dx.y() * dx.z();
    Vector gravity = d_ice->getGravity();

    double areaX = dx.y() * dx.z();
    double areaY = dx.x() * dx.z();
    double areaZ = dx.x() * dx.y();

    constSFCXVariable<double> pressX_FC;
    constSFCYVariable<double> pressY_FC;
    constSFCZVariable<double> pressZ_FC;


    new_dw->get( pressX_FC,lb->pressX_FCLabel, 0, patch,m_gac,1 );
    new_dw->get( pressY_FC,lb->pressY_FCLabel, 0, patch,m_gac,1 );
    new_dw->get( pressZ_FC,lb->pressZ_FCLabel, 0, patch,m_gac,1 );

    unsigned int numMatls  = m_materialManager->getNumMatls();

    //__________________________________
    //  FSPICE cut cells: pressure force on the gas over the open part of its cell
    //      F_gas = - sum_f alpha_f A_f n_f ( press_FC - p_B )
    //  The solids take the rest of the cell's force.
    const bool cutCells = d_ice->d_with_mpm && d_ktInterfaceDA;
    const double traceVolFrac = 1.0e-3;
    const double solidTiny    = 1.0e-9;
    CCVariable<Vector> cutGasForce;
    CCVariable<double> cutGasFrac, cutSolidFrac;
    if( cutCells ){
      const int iceIndx0 = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
      constSFCXVariable<double> aperX;
      constSFCYVariable<double> aperY;
      constSFCZVariable<double> aperZ;
      constCCVariable<double>   pressCC;
      new_dw->get( aperX,   Slb->gasAperture_FCXLabel, iceIndx0, patch, m_gac, 1 );
      new_dw->get( aperY,   Slb->gasAperture_FCYLabel, iceIndx0, patch, m_gac, 1 );
      new_dw->get( aperZ,   Slb->gasAperture_FCZLabel, iceIndx0, patch, m_gac, 1 );
      new_dw->get( pressCC, lb->press_CCLabel,         0,        patch, m_gac, 1 );

      constCCVariable<Vector> surfAreaN, gasCentroid;
      constCCVariable<double> surfPlane;
      new_dw->get( surfAreaN,   Slb->surfaceAreaN_CCLabel, iceIndx0, patch, m_gn, 0 );
      new_dw->get( surfPlane,   Slb->surfacePlane_CCLabel, iceIndx0, patch, m_gn, 0 );
      new_dw->get( gasCentroid, Slb->gasCentroid_CCLabel,  iceIndx0, patch, m_gn, 0 );

      new_dw->allocateTemporary( cutGasForce,  patch );
      new_dw->allocateTemporary( cutGasFrac,   patch );
      new_dw->allocateTemporary( cutSolidFrac, patch );
      cutGasForce.initialize( Vector( 0.0, 0.0, 0.0 ) );
      cutGasFrac.initialize( 0.0 );
      cutSolidFrac.initialize( 0.0 );

      //  one cell out, for the wall pressure's gradient
      CCVariable<double> gasFracG, gasMassC, gasCmass;
      CCVariable<Vector> gasMomC, solidVelSum;
      new_dw->allocateTemporary( gasFracG,    patch, m_gac, 1 );
      new_dw->allocateTemporary( gasMassC,    patch );
      new_dw->allocateTemporary( gasCmass,    patch );
      new_dw->allocateTemporary( gasMomC,     patch );
      new_dw->allocateTemporary( solidVelSum, patch );
      gasFracG.initialize( 0.0 );
      gasMassC.initialize( 0.0 );
      gasCmass.initialize( 0.0 );
      gasMomC.initialize( Vector( 0.0, 0.0, 0.0 ) );
      solidVelSum.initialize( Vector( 0.0, 0.0, 0.0 ) );
      for(unsigned int m = 0; m < numMatls; m++) {
        Material* matl = m_materialManager->getMaterial( m );
        const int mi   = matl->getDWIndex();
        constCCVariable<double> vf;
        new_dw->get( vf, lb->vol_frac_CCLabel, mi, patch, m_gac, 1 );
        const bool isICE = ( dynamic_cast<ICEMaterial*>( matl ) != nullptr );
        if( isICE ){
          for(CellIterator iter = patch->getExtraCellIterator( 1 ); !iter.done();iter++){
            gasFracG[*iter] += vf[*iter];
          }
          constCCVariable<double> rhoM, cM;
          constCCVariable<Vector> velM;
          new_dw->get( rhoM, lb->rho_CCLabel,        mi, patch, m_gn, 0 );
          new_dw->get( cM,   lb->speedSound_CCLabel, mi, patch, m_gn, 0 );
          old_dw->get( velM, lb->vel_CCLabel,        mi, patch, m_gn, 0 );
          for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
            const IntVector c = *iter;
            gasMassC[c] += rhoM[c]*vol;
            gasCmass[c] += cM[c]*rhoM[c]*vol;
            gasMomC[c]  += velM[c]*( rhoM[c]*vol );
          }
        } else {
          constCCVariable<Vector> velM;
          new_dw->get( velM, lb->vel_CCLabel, mi, patch, m_gn, 0 );
          for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
            solidVelSum[*iter] += velM[*iter]*vf[*iter];
          }
        }
        for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
          const IntVector c = *iter;
          if( isICE ){
            cutGasFrac[c]   += vf[c];
          } else {
            cutSolidFrac[c] += vf[c];
          }
        }
      }

      //  Gas pressure on the surface piece, at its centroid x_B:
      //      p_B = p_c + grad(p) . (x_B - x_g) + Z (u_g - u_s) . n,   Z = rho c / (1 + c dt A_B / V_gas)
      CCVariable<double> cutWallPress;
      new_dw->allocateAndPut( cutWallPress, Slb->cutWallPress_CCLabel, iceIndx0, patch );
      for(CellIterator iter = patch->getExtraCellIterator(); !iter.done();iter++){
        cutWallPress[*iter] = pressCC[*iter];
      }
      constCCVariable<double> solidPart;
      new_dw->get( solidPart, Slb->solidVolFracP_CCLabel, iceIndx0, patch, m_gac, 1 );
      const double roomMin = 0.25*( 1.0 - d_ktCoveredSolid );    // below, the gas is locked to the solid
      //  a neighbour without room is a wall
      for(CellIterator iter = patch->getExtraCellIterator( 1 ); !iter.done();iter++){
        if( !( 1.0 - solidPart[*iter] > roomMin ) ){
          gasFracG[*iter] = 0.0;
        }
      }
      for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
        const IntVector c = *iter;
        if( !( cutGasFrac[c] >= 10.0*traceVolFrac && cutSolidFrac[c] > solidTiny ) ){
          cutGasFrac[c] = 0.0;               // MPMICE's form here
          continue;
        }
        //  gas in a cell without room takes no push and does no work
        if( !( 1.0 - solidPart[c] > roomMin ) ){
          continue;
        }
        const IntVector r = c + IntVector(1,0,0);
        const IntVector t = c + IntVector(0,1,0);
        const IntVector f = c + IntVector(0,0,1);
        const double pc = pressCC[c];
        double pB = pc;
        const double areaB = surfAreaN[c].length();
        if( areaB > 0.0 ){
          const Vector nB = surfAreaN[c]*( 1.0/areaB );
          Vector xB;
          if( planeBoxCentroid( nB, dx, surfPlane[c], xB ) ){
            Vector grad( 0.0, 0.0, 0.0 );
            for( int k = 0; k < 3; k++ ){
              IntVector e( 0, 0, 0 );
              e[k] = 1;
              //  only gas this cell is joined to by an open face
              const double aUp = ( k == 0 ) ? aperX[c + e] : ( k == 1 ) ? aperY[c + e] : aperZ[c + e];
              const double aDn = ( k == 0 ) ? aperX[c]     : ( k == 1 ) ? aperY[c]     : aperZ[c];
              const bool up = aUp > 0.0 && gasFracG[c + e] >= cutGasMin;
              const bool dn = aDn > 0.0 && gasFracG[c - e] >= cutGasMin;
              if( up && dn ){
                grad[k] = ( pressCC[c + e] - pressCC[c - e] )/( 2.0*dx[k] );
              } else if( up ){
                grad[k] = ( pressCC[c + e] - pc )/dx[k];
              } else if( dn ){
                grad[k] = ( pc - pressCC[c - e] )/dx[k];
              }
            }
            //  the extrapolated part can't be negative
            pB = std::max( 0.0, pB + Dot( grad, xB - gasCentroid[c] ) );
          }
          if( gasMassC[c] > 0.0 && cutSolidFrac[c] > 0.0 ){
            const double rhoGas = gasMassC[c]/( cutGasFrac[c]*vol );
            const double cGas   = gasCmass[c]/gasMassC[c];
            const Vector uRel   = gasMomC[c]/gasMassC[c] - solidVelSum[c]/cutSolidFrac[c];
            const double vGas   = cutGasFrac[c]*vol;
            const double Z      = rhoGas*cGas/( 1.0 + cGas*(double)delT*areaB/vGas );
            pB += Z*Dot( uRel, nB );
          }
        }
        cutWallPress[c] = pB;
        const IntVector l = c - IntVector(1,0,0);
        const IntVector b = c - IntVector(0,1,0);
        const IntVector k = c - IntVector(0,0,1);
        cutGasForce[c] = Vector(
          -areaX*( gasAperture( aperX, r, gasFracG, r )*( pressX_FC[r] - pB ) - gasAperture( aperX, c, gasFracG, l )*( pressX_FC[c] - pB ) ),
          -areaY*( gasAperture( aperY, t, gasFracG, t )*( pressY_FC[t] - pB ) - gasAperture( aperY, c, gasFracG, b )*( pressY_FC[c] - pB ) ),
          -areaZ*( gasAperture( aperZ, f, gasFracG, f )*( pressZ_FC[f] - pB ) - gasAperture( aperZ, c, gasFracG, k )*( pressZ_FC[c] - pB ) ) );
      }
    }

    //__________________________________
    //  Wall shear
    CCVariable<Vector> shearGas;
    std::vector< CCVariable<Vector> > shearSolid;
    std::vector<int> mpmDWIndex;
    const bool shear = d_ice->d_with_mpm;
    const int  gasIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
    if( shear ){
      const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );
      shearSolid.resize( numMPM );
      for(unsigned int i = 0; i < numMPM; i++){
        mpmDWIndex.push_back( m_materialManager->getMaterial( "MPM", i )->getDWIndex() );
        new_dw->allocateTemporary( shearSolid[i], patch );
        shearSolid[i].initialize( Vector( 0.0, 0.0, 0.0 ) );
      }
      new_dw->allocateTemporary( shearGas, patch );
      shearGas.initialize( Vector( 0.0, 0.0, 0.0 ) );
      interfaceShear( patch, old_dw, new_dw, delT, shearGas, shearSolid, nullptr );

      //  output: force of the gas on the solids [N], in the gas cell
      CCVariable<Vector> shearForce;
      new_dw->allocateAndPut( shearForce, Slb->interfaceShearForce_CCLabel, gasIndx, patch );
      for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
        const IntVector c = *iter;
        shearForce[c] = -shearGas[c]*( 1.0/(double)delT );
      }
    }

    //__________________________________
    //  Matl loop
    for(unsigned int m = 0; m < numMatls; m++) {
      Material* matl        = m_materialManager->getMaterial( m );
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
      int indx = matl->getDWIndex();

      constCCVariable<double>  vol_frac;
      constCCVariable<double>  rho_CC;
      CCVariable<Vector>   mom_source;

      new_dw->get( vol_frac,  lb->vol_frac_CCLabel, indx,patch,m_gn,0 );
      new_dw->get( rho_CC,    lb->rho_CCLabel,      indx,patch,m_gn,0 );

      new_dw->allocateAndPut(mom_source,  lb->mom_source_CCLabel,  indx, patch);
      mom_source.initialize( Vector(0.,0.,0.) );

      //__________________________________
      //  accumulate sources MPM and ICE matls
      for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
        IntVector c = *iter;

        right    = c + IntVector(1,0,0);    left     = c;
        top      = c + IntVector(0,1,0);    bottom   = c;
        front    = c + IntVector(0,0,1);    back     = c;

        double press_src_X = ( pressX_FC[right] - pressX_FC[left] )   * vol_frac[c];
        double press_src_Y = ( pressY_FC[top]   - pressY_FC[bottom] ) * vol_frac[c];
        double press_src_Z = ( pressZ_FC[front] - pressZ_FC[back] )   * vol_frac[c];

        mom_source[c].x( -press_src_X * areaX );
        mom_source[c].y( -press_src_Y * areaY );
        mom_source[c].z( -press_src_Z * areaZ );
      }

      //  FSPICE cut cells: the gas's force, shared by the ICE matls by volume
      if( cutCells ){
        for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
          IntVector c = *iter;
          if( !( cutGasFrac[c] > 0.0 ) ){
            continue;
          }
          right    = c + IntVector(1,0,0);
          top      = c + IntVector(0,1,0);
          front    = c + IntVector(0,0,1);
          const Vector total( -( pressX_FC[right] - pressX_FC[c] )*areaX,
                              -( pressY_FC[top]   - pressY_FC[c] )*areaY,
                              -( pressZ_FC[front] - pressZ_FC[c] )*areaZ );
          if( ice_matl ){
            mom_source[c] = cutGasForce[c]*( vol_frac[c]/cutGasFrac[c] );
          } else {
            mom_source[c] = ( total - cutGasForce[c] )*( vol_frac[c]/cutSolidFrac[c] );
          }
        }
      }

      //__________________________________
      //  Add user defined pressure gradient
      Vector evilNumV( d_ice->d_EVIL_NUM );

      if( d_ice->d_fixedPressGrad.length() != evilNumV.length() ) {

        Vector oneZero;
        oneZero.x(  ( d_ice->d_fixedPressGrad.x() == d_ice->d_EVIL_NUM) ? 1.0 : 0.0 );
        oneZero.y(  ( d_ice->d_fixedPressGrad.y() == d_ice->d_EVIL_NUM) ? 1.0 : 0.0 );
        oneZero.z(  ( d_ice->d_fixedPressGrad.z() == d_ice->d_EVIL_NUM) ? 1.0 : 0.0 );

        double src_X    = d_ice->d_fixedPressGrad.x() * dx.x() * areaX ;
        double src_Y    = d_ice->d_fixedPressGrad.y() * dx.y() * areaY ;
        double src_Z    = d_ice->d_fixedPressGrad.z() * dx.z() * areaZ ;
        Vector pressSrc = Vector( src_X, src_Y, src_Z );
        Vector one( 1.0, 1.0, 1.0 );

        for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
          IntVector c = *iter;

          Vector fixedPressSrc = pressSrc * vol_frac[c];
          mom_source[c] = mom_source[c] + (one - oneZero) * fixedPressSrc;
        }
      }

      //__________________________________
      //  ICE _matls:
      if(ice_matl){
        constCCVariable<Vector> viscous_src;
        new_dw->get( viscous_src, lb->viscous_src_CCLabel, indx, patch,m_gn,0 );

        for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
          IntVector c = *iter;
          double mass = rho_CC[c] * vol;

          mom_source[c] = (mom_source[c] + viscous_src[c] + mass * gravity );
        }
      }  //ice_matl

      //__________________________________
      //  All Matls
      for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
        IntVector c = *iter;
        mom_source[c] *= delT;
      }

      //__________________________________
      //  Wall shear, already momentum over the step
      if( shear ){
        const CCVariable<Vector>* src = ( indx == gasIndx ) ? &shearGas : nullptr;
        for( size_t i = 0; i < mpmDWIndex.size(); i++ ){
          if( mpmDWIndex[i] == indx ){
            src = &shearSolid[i];
          }
        }
        if( src ){
          for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
            const IntVector c = *iter;
            mom_source[c] += (*src)[c];
          }
        }
      }

      //__________________________________
      //  a nearly closed cut cell shares the forces with its neighbours (redistributeCutCells)
      if( ice_matl && d_cutRedistribute ){
        //  So does a push that would change the gas's speed by more than the speed of sound
        constCCVariable<double> solidP, soundSpeed;
        new_dw->get( solidP,     Slb->solidVolFracP_CCLabel, indx, patch, m_gac, 1 );
        new_dw->get( soundSpeed, lb->speedSound_CCLabel,     indx, patch, m_gn, 0 );
        CCVariable<Vector> deferred;
        new_dw->allocateAndPut( deferred, Slb->cutDeferredMom_CCLabel, indx, patch );
        deferred.initialize( Vector( 0.0, 0.0, 0.0 ) );
        for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
          const IntVector c = *iter;
          if( cutGasFrac[c] > 0.0 || besideSolid( solidP, vol_frac, c ) ){
            const double canTake = soundSpeed[c]*rho_CC[c]*vol;
            const double push    = mom_source[c].length();
            const double waits   = ( push > canTake ) ? 1.0 - canTake/push : 0.0;
            deferred[c]    = mom_source[c]*std::max( sharedPart( 1.0 - solidP[c] ), waits );
            mom_source[c] -= deferred[c];
          }
        }
      }

    }  // matls loop
  }  //patches
}

/* _____________________________________________________________________
 Task:      SPICE::accumulateEnergySourceSinks--
 Purpose:   This function accumulates all of the sources/sinks of energy
            Currently the kinetic energy isn't included.
 Copied from ICE::accumulateEnergySourceSinks
_____________________________________________________________________  */
void SPICE::accumulateEnergySourceSinks(const ProcessorGroup  *,
                                      const PatchSubset     * patches,
                                      const MaterialSubset  * /*matls*/,
                                      DataWarehouse         * old_dw,
                                      DataWarehouse         * new_dw)
{
  simTime_vartype simTimeVar;
  old_dw->get(simTimeVar, lb->simulationTimeLabel);
  double simTime = simTimeVar;

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches, patch, m_spice_tasks, "SPICE::accumulateEnergySourceSinks" );

    delt_vartype delT;
    old_dw->get(delT, lb->delTLabel, getLevel(patches));

    Vector dx = patch->dCell();
    double vol=dx.x()*dx.y()*dx.z();

    double areaX = dx.y() * dx.z();
    double areaY = dx.x() * dx.z();
    double areaZ = dx.x() * dx.y();

    constCCVariable<double> sp_vol_CC;
    constCCVariable<double> vol_frac;
    constCCVariable<double> f_theta;
    constCCVariable<double> press_CC;
    constCCVariable<double> sum_rho_CC;
    constCCVariable<double> rho_CC;

    constSFCXVariable<double> pressX_FC;
    constSFCYVariable<double> pressY_FC;
    constSFCZVariable<double> pressZ_FC;

    new_dw->get( press_CC,   lb->press_CCLabel,   0,patch,m_gac,1 );
    new_dw->get( sum_rho_CC, lb->sum_rho_CCLabel, 0,patch,m_gac,1 );
    new_dw->get( pressX_FC,  lb->pressX_FCLabel,  0,patch,m_gac,1 );
    new_dw->get( pressY_FC,  lb->pressY_FCLabel,  0,patch,m_gac,1 );
    new_dw->get( pressZ_FC,  lb->pressZ_FCLabel,  0,patch,m_gac,1 );

    unsigned int numMatls = m_materialManager->getNumMatls();

    //__________________________________
    //  phi: mixture face volume flux sum_m volFrac_FC*u_f [m/s]
    constSFCXVariable<double> phiX;
    constSFCYVariable<double> phiY;
    constSFCZVariable<double> phiZ;

    if( d_useCentralUpwind && !d_ice->d_impICE ){
      new_dw->get( phiX, Slb->volFlux_FCXLabel, 0, patch, m_gac,1 );
      new_dw->get( phiY, Slb->volFlux_FCYLabel, 0, patch, m_gac,1 );
      new_dw->get( phiZ, Slb->volFlux_FCZLabel, 0, patch, m_gac,1 );
    }
    else{
      //  ICE's pressure task or the implicit solve: rebuild it
      SFCXVariable<double> phiXsum;
      SFCYVariable<double> phiYsum;
      SFCZVariable<double> phiZsum;
      new_dw->allocateTemporary( phiXsum, patch, m_gac, 1 );
      new_dw->allocateTemporary( phiYsum, patch, m_gac, 1 );
      new_dw->allocateTemporary( phiZsum, patch, m_gac, 1 );
      phiXsum.initialize( 0.0 );
      phiYsum.initialize( 0.0 );
      phiZsum.initialize( 0.0 );
      const IntVector lo = patch->getCellLowIndex();
      const IntVector hi = patch->getCellHighIndex();

      for(unsigned int m = 0; m < numMatls; m++) {
        int indx = m_materialManager->getMaterial( m )->getDWIndex();
        constSFCXVariable<double> uFC, fracX;
        constSFCYVariable<double> vFC, fracY;
        constSFCZVariable<double> wFC, fracZ;
        constCCVariable<double>   volFracCC;
        new_dw->get( uFC,       lb->uvel_FCMELabel,    indx, patch, m_gac,1 );
        new_dw->get( vFC,       lb->vvel_FCMELabel,    indx, patch, m_gac,1 );
        new_dw->get( wFC,       lb->wvel_FCMELabel,    indx, patch, m_gac,1 );
        new_dw->get( fracX,     lb->vol_fracX_FCLabel, indx, patch, m_gac,1 );
        new_dw->get( fracY,     lb->vol_fracY_FCLabel, indx, patch, m_gac,1 );
        new_dw->get( fracZ,     lb->vol_fracZ_FCLabel, indx, patch, m_gac,1 );
        new_dw->get( volFracCC, lb->vol_frac_CCLabel,  indx, patch, m_gac,1 );

        auto addPhi = [&]( auto & phi, const auto & velFC, const auto & frac,
                           const IntVector & offset ){
          //  both faces of every cell
          for( CellIterator it( lo, hi + offset ); !it.done(); it++ ){
            const IntVector f     = *it;
            const IntVector donor = ( velFC[f] >= 0.0 ) ? f - offset : f;
            const double    theta = ( volFracCC[donor] == 0.0 ) ? 0.0 : frac[f];
            phi[f] += theta * velFC[f];
          }
        };
        addPhi( phiXsum, uFC, fracX, IntVector(1,0,0) );
        addPhi( phiYsum, vFC, fracY, IntVector(0,1,0) );
        addPhi( phiZsum, wFC, fracZ, IntVector(0,0,1) );
      }
      phiX = phiXsum;
      phiY = phiYsum;
      phiZ = phiZsum;
    }

    //  debugging: phi must reproduce term2
    if( m_spice_pressWork.active() && !d_ice->d_impICE ){
      constCCVariable<double> term2;
      new_dw->get( term2, lb->term2Label, 0, patch, m_gn,0 );
      double maxMiss  = 0.0;
      double maxTerm2 = 0.0;
      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        IntVector c = *iter;
        const double dilatation = ( delT/vol ) *
            ( ( phiX[c + IntVector(1,0,0)] - phiX[c] ) * areaX
            + ( phiY[c + IntVector(0,1,0)] - phiY[c] ) * areaY
            + ( phiZ[c + IntVector(0,0,1)] - phiZ[c] ) * areaZ );
        maxMiss  = std::max( maxMiss,  std::fabs( dilatation - term2[c] ) );
        maxTerm2 = std::max( maxTerm2, std::fabs( term2[c] ) );
      }
      DOUTR( m_spice_pressWork, "SPICE_pressWork patch " << patch->getID()
             << " max|phi dilatation - term2| " << maxMiss << " max|term2| " << maxTerm2 );
    }

    //______________________________________________________________________
    //  C O N S I S T E N T   P R E S S U R E   W O R K
    //
    //      int_eng_source_m = f_theta_m * ( -delT*( TE_flux - KE_work ) )
    //
    //  TE_flux: flux of press_FC*phi,  KE_work: kinetic energy added by the pressure force.
    //  Both use the same press_FC as the momentum equation, so IE + KE is conserved.
    //  Computed once for the mixture and split by f_theta = vol_frac*kappa/sumKappa.
    //
    //  With MPM materials the work is done face by face with the mixture velocity W.
    //  The MPM materials' share is dropped, MPM keeps its own energy.
    //
    //  See "Consistent pressure work" in SPICE/CLAUDE.md
    CCVariable<Vector> W;              // sum over matls of vol_frac * vel_CC
    CCVariable<double> KE_work;        // KE production by the pressure force
    CCVariable<double> netPressWork;   // mixture pressure work, before the f_theta split

    new_dw->allocateTemporary( W,            patch, m_gac, 1 );
    new_dw->allocateTemporary( KE_work,      patch );
    new_dw->allocateTemporary( netPressWork, patch );

    W.initialize( Vector(0.0,0.0,0.0) );
    KE_work.initialize( 0.0 );
    netPressWork.initialize( 0.0 );

    //  FSPICE only
    CCVariable<double> sum_volFrac;    // normalizes W
    CCVariable<double> sum_rho_ICE;    // ICE mass per volume
    CCVariable<Vector> sum_dp;         // mixture pressure force
    CCVariable<double> sum_mass;       // mixture mass

    if( d_ice->d_with_mpm ){
      new_dw->allocateTemporary( sum_volFrac, patch, m_gac, 1 );
      new_dw->allocateTemporary( sum_rho_ICE, patch, m_gac, 1 );
      new_dw->allocateTemporary( sum_dp,      patch );
      new_dw->allocateTemporary( sum_mass,    patch );

      sum_volFrac.initialize( 0.0 );
      sum_rho_ICE.initialize( 0.0 );
      sum_dp.initialize( Vector(0.0,0.0,0.0) );
      sum_mass.initialize( 0.0 );
    }

    for(unsigned int m = 0; m < numMatls; m++) {
      Material* matl        = m_materialManager->getMaterial( m );
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
      int indx = matl->getDWIndex();

      constCCVariable<double> volFrac;
      constCCVariable<double> rho;
      constCCVariable<Vector> vel_CC;

      new_dw->get( volFrac, lb->vol_frac_CCLabel, indx,patch,m_gac,1 );
      new_dw->get( rho,     lb->rho_CCLabel,      indx,patch,m_gac,1 );

      if( ice_matl ){
        old_dw->get( vel_CC,  lb->vel_CCLabel,    indx,patch,m_gac,1 );
      } else {                  // MPM matl
        new_dw->get( vel_CC,  lb->vel_CCLabel,    indx,patch,m_gac,1 );
      }

      //  the iterator must cover the ghost layer
      for(CellIterator iter = patch->getExtraCellIterator(1); !iter.done(); iter++){
        IntVector c = *iter;
        W[c] += volFrac[c] * vel_CC[c];
      }

      if( d_ice->d_with_mpm ){
        for(CellIterator iter = patch->getExtraCellIterator(1); !iter.done(); iter++){
          IntVector c = *iter;
          sum_volFrac[c] += volFrac[c];
          if( ice_matl ){
            sum_rho_ICE[c] += rho[c];
          }
        }
      }

      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        IntVector c     = *iter;
        IntVector right = c + IntVector(1,0,0);
        IntVector top   = c + IntVector(0,1,0);
        IntVector front = c + IntVector(0,0,1);

        //  pressure part of mom_source, must match accumulateMomentumSourceSinks.
        //  Gravity and the viscous source are left out.
        double dp_X = ( pressX_FC[right] - pressX_FC[c] ) * areaX * volFrac[c];
        double dp_Y = ( pressY_FC[top]   - pressY_FC[c] ) * areaY * volFrac[c];
        double dp_Z = ( pressZ_FC[front] - pressZ_FC[c] ) * areaZ * volFrac[c];

        //  the KE change is mom_source . u^{n+1/2}
        if( d_ice->d_with_mpm ){       // half step on the mixture
          sum_dp[c]   += Vector( dp_X, dp_Y, dp_Z );
          sum_mass[c] += rho[c] * vol;
        }
        else{
          double halfInvMass = 1.0/( 2.0 * rho[c] * vol );

          double uHalf = vel_CC[c].x() - dp_X * delT * halfInvMass;
          double vHalf = vel_CC[c].y() - dp_Y * delT * halfInvMass;
          double wHalf = vel_CC[c].z() - dp_Z * delT * halfInvMass;

          KE_work[c] += uHalf * dp_X + vHalf * dp_Y + wHalf * dp_Z;
        }
      }
    }

    if( d_ice->d_with_mpm ){
      //__________________________________
      //  FSPICE: face by face form of -delT*( div(W press) - W.grad(press_FC) )
      for(CellIterator iter = patch->getExtraCellIterator(1); !iter.done(); iter++){
        IntVector c = *iter;
        W[c] /= sum_volFrac[c];
      }

      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        IntVector c      = *iter;
        IntVector right  = c + IntVector(1,0,0);
        IntVector top    = c + IntVector(0,1,0);
        IntVector front  = c + IntVector(0,0,1);

        //  each face:  nu * press_FC * ( phi_f - W_c ) * area,   nu = +1 high face, -1 low
        double TE_minus_KE =
            pressX_FC[right]*( phiX[right] - W[c].x() )*areaX
          - pressX_FC[c]    *( phiX[c]     - W[c].x() )*areaX
          + pressY_FC[top]  *( phiY[top]   - W[c].y() )*areaY
          - pressY_FC[c]    *( phiY[c]     - W[c].y() )*areaY
          + pressZ_FC[front]*( phiZ[front] - W[c].z() )*areaZ
          - pressZ_FC[c]    *( phiZ[c]     - W[c].z() )*areaZ;

        //  u^{n+1/2} part of KE_work, ICE gets its mass share
        double ICE_massFrac = sum_rho_ICE[c] * vol / sum_mass[c];
        double KE_halfStep  = ICE_massFrac * delT * sum_dp[c].length2()/( 2.0 * sum_mass[c] );

        netPressWork[c] = -delT * ( TE_minus_KE + KE_halfStep );
      }
    }

    else{
      //__________________________________
      //  mixture pressure work:  -delT*( div(press_FC*phi) - KE_work )
      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        IntVector c     = *iter;
        IntVector right = c + IntVector(1,0,0);
        IntVector top   = c + IntVector(0,1,0);
        IntVector front = c + IntVector(0,0,1);

        double TE_flux =
            ( pressX_FC[right]*phiX[right] - pressX_FC[c]*phiX[c] ) * areaX
          + ( pressY_FC[top]  *phiY[top]   - pressY_FC[c]*phiY[c] ) * areaY
          + ( pressZ_FC[front]*phiZ[front] - pressZ_FC[c]*phiZ[c] ) * areaZ;

        netPressWork[c] = -delT * (TE_flux - KE_work[c]);
      }
    }

    //__________________________________
    //  placeholder trace gas has no pressure work
    constCCVariable<double> interiorP;
    constCCVariable<double> solidFracP;
    const bool placeholderWork = d_ice->d_with_mpm && d_ktInterfaceDA;
    const double traceVolFrac = 1.0e-3;     // as in FSPICE EqPress, LODI2.cc, gasCombustion
    if( placeholderWork ){
      const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
      new_dw->get( interiorP,  Slb->solidInteriorP_CCLabel, iceIndx, patch, m_gn, 0 );
      new_dw->get( solidFracP, Slb->solidVolFracP_CCLabel,  iceIndx, patch, m_gn, 0 );
    }

    //__________________________________
    //  Heat across the gas/solid interface
    CCVariable<double> condGas;
    std::vector< CCVariable<double> > condSolid;
    std::vector<int> mpmDWIndex;
    const bool conduction = d_ice->d_with_mpm;
    if( conduction ){
      const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );
      condSolid.resize( numMPM );
      for(unsigned int i = 0; i < numMPM; i++){
        mpmDWIndex.push_back( m_materialManager->getMaterial( "MPM", i )->getDWIndex() );
        new_dw->allocateTemporary( condSolid[i], patch );
        condSolid[i].initialize( 0.0 );
      }
      new_dw->allocateTemporary( condGas, patch );
      condGas.initialize( 0.0 );
      interfaceConduction( patch, old_dw, new_dw, delT, condGas, condSolid );

      //  output: heat from the gas to the solids [W], in the gas cell
      const int condGasIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
      CCVariable<double> heatRate;
      new_dw->allocateAndPut( heatRate, Slb->interfaceHeatRate_CCLabel, condGasIndx, patch );
      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        const IntVector c = *iter;
        heatRate[c] = -condGas[c]*( 1.0/(double)delT );
      }
    }

    //__________________________________
    //  Heat of the wall shear, in the gas cell
    CCVariable<double> shearHeat;
    const bool shear = d_ice->d_with_mpm;
    const int  shearGasIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
    if( shear ){
      const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );
      CCVariable<Vector> momGas;
      std::vector< CCVariable<Vector> > momSolid( numMPM );
      for(unsigned int i = 0; i < numMPM; i++){
        new_dw->allocateTemporary( momSolid[i], patch );
        momSolid[i].initialize( Vector( 0.0, 0.0, 0.0 ) );
      }
      new_dw->allocateTemporary( momGas, patch );
      momGas.initialize( Vector( 0.0, 0.0, 0.0 ) );
      new_dw->allocateTemporary( shearHeat, patch );
      shearHeat.initialize( 0.0 );
      interfaceShear( patch, old_dw, new_dw, delT, momGas, momSolid, &shearHeat );
    }

    //__________________________________
    //  FSPICE cut cells: the gas's own pressure work,
    //      dIE = - dt sum_f nu A_f [ p_f g_f u_f - p_c alpha_f u_s - alpha_f (p_f - p_c) u_g ]
    //            - dt^2 |F_gas|^2/(2 m_gas)
    //  g_f u_f: the gas's face volume flux, u_s: the solid's velocity.
    //  Same cells as the force in accumulateMomentumSourceSinks.
    CCVariable<double> cutGasWork, cutGasFracE;
    CCVariable<double> cutGasKick;            // the last term
    const bool cutWork = d_ice->d_with_mpm && d_ktInterfaceDA;
    if( cutWork ){
      const double traceVolFrac = 1.0e-3;
      const double solidTiny    = 1.0e-9;
      const int iceIndx0 = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
      constSFCXVariable<double> aperX, gfX, ufX;
      constSFCYVariable<double> aperY, gfY, ufY;
      constSFCZVariable<double> aperZ, gfZ, ufZ;
      new_dw->get( aperX, Slb->gasAperture_FCXLabel, iceIndx0, patch, m_gac,1 );
      new_dw->get( aperY, Slb->gasAperture_FCYLabel, iceIndx0, patch, m_gac,1 );
      new_dw->get( aperZ, Slb->gasAperture_FCZLabel, iceIndx0, patch, m_gac,1 );
      new_dw->get( gfX,   Slb->gasFaceFrac_FCXLabel, iceIndx0, patch, m_gac,1 );
      new_dw->get( gfY,   Slb->gasFaceFrac_FCYLabel, iceIndx0, patch, m_gac,1 );
      new_dw->get( gfZ,   Slb->gasFaceFrac_FCZLabel, iceIndx0, patch, m_gac,1 );
      if( d_useCentralUpwind && d_ktPressureFlux ){
        new_dw->get( ufX, Slb->ktUvol_FCXLabel, iceIndx0, patch, m_gac,1 );
        new_dw->get( ufY, Slb->ktUvol_FCYLabel, iceIndx0, patch, m_gac,1 );
        new_dw->get( ufZ, Slb->ktUvol_FCZLabel, iceIndx0, patch, m_gac,1 );
      } else {
        new_dw->get( ufX, lb->uvel_FCMELabel,   iceIndx0, patch, m_gac,1 );
        new_dw->get( ufY, lb->vvel_FCMELabel,   iceIndx0, patch, m_gac,1 );
        new_dw->get( ufZ, lb->wvel_FCMELabel,   iceIndx0, patch, m_gac,1 );
      }

      new_dw->allocateTemporary( cutGasWork,  patch );
      new_dw->allocateTemporary( cutGasKick,  patch );
      cutGasKick.initialize( 0.0 );
      new_dw->allocateTemporary( cutGasFracE, patch );
      cutGasWork.initialize( 0.0 );
      cutGasFracE.initialize( 0.0 );
      constCCVariable<double> cutWallPress;     // p_B
      new_dw->get( cutWallPress, Slb->cutWallPress_CCLabel, iceIndx0, patch, m_gn, 0 );

      CCVariable<double> solidFracE, gasMass, gasFracG;
      CCVariable<Vector> uGasMom, uSolidSum;
      new_dw->allocateTemporary( gasFracG,   patch, m_gac, 1 );
      gasFracG.initialize( 0.0 );
      new_dw->allocateTemporary( solidFracE, patch );
      new_dw->allocateTemporary( gasMass,    patch );
      new_dw->allocateTemporary( uGasMom,    patch );
      new_dw->allocateTemporary( uSolidSum,  patch );
      solidFracE.initialize( 0.0 );
      gasMass.initialize( 0.0 );
      uGasMom.initialize( Vector( 0.0, 0.0, 0.0 ) );
      uSolidSum.initialize( Vector( 0.0, 0.0, 0.0 ) );
      for(unsigned int m = 0; m < numMatls; m++) {
        Material* matl = m_materialManager->getMaterial( m );
        const int mi   = matl->getDWIndex();
        const bool isICE = ( dynamic_cast<ICEMaterial*>( matl ) != nullptr );
        constCCVariable<double> vf, rhoM;
        constCCVariable<Vector> velM;
        new_dw->get( vf,   lb->vol_frac_CCLabel, mi, patch, m_gac, 1 );
        new_dw->get( rhoM, lb->rho_CCLabel,      mi, patch, m_gn, 0 );
        if( isICE ){
          for(CellIterator iter = patch->getExtraCellIterator( 1 ); !iter.done(); iter++){
            gasFracG[*iter] += vf[*iter];
          }
          old_dw->get( velM, lb->vel_CCLabel,    mi, patch, m_gn, 0 );
        } else {
          new_dw->get( velM, lb->vel_CCLabel,    mi, patch, m_gn, 0 );
        }
        for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
          const IntVector c = *iter;
          if( isICE ){
            cutGasFracE[c] += vf[c];
            gasMass[c]     += rhoM[c]*vol;
            uGasMom[c]     += velM[c]*( rhoM[c]*vol );
          } else {
            solidFracE[c]  += vf[c];
            uSolidSum[c]   += velM[c]*vf[c];
          }
        }
      }

      constCCVariable<double> solidPart;
      new_dw->get( solidPart, Slb->solidVolFracP_CCLabel, iceIndx0, patch, m_gac, 1 );
      const double roomMin = 0.25*( 1.0 - d_ktCoveredSolid );    // as in accumulateMomentumSourceSinks
      for(CellIterator iter = patch->getExtraCellIterator( 1 ); !iter.done(); iter++){
        if( !( 1.0 - solidPart[*iter] > roomMin ) ){
          gasFracG[*iter] = 0.0;             // a cell without room is a wall
        }
      }
      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        const IntVector c = *iter;
        if( !( cutGasFracE[c] >= 10.0*traceVolFrac && solidFracE[c] > solidTiny && gasMass[c] > 0.0 ) ){
          cutGasFracE[c] = 0.0;              // MPMICE's mixture work here
          continue;
        }
        if( !( 1.0 - solidPart[c] > roomMin ) ){
          continue;                          // no work
        }
        const Vector uG = uGasMom[c]/gasMass[c];
        const Vector uS = uSolidSum[c]/solidFracE[c];
        const double pc = press_CC[c];
        //  the face flux split as  p_c (g u_f - alpha u_s)  +  (p_f - p_c)(g u_f - alpha u_g)
        double fluxIso  = 0.0;
        double fluxFace = 0.0;
        Vector force( 0.0, 0.0, 0.0 );
        Vector openAN( 0.0, 0.0, 0.0 );            // -(surface area vector)
        Vector gasAN( 0.0, 0.0, 0.0 );             // with the gas's apertures
        //  one face: nu = +1 high face, -1 low face
        auto face = [&]( int k, double nu, double alpha, double alphaGas, double gf, double uf, double pf, double A ){
          const double g = ( gf >= 0.0 ) ? gf : alpha;
          fluxIso  += nu*A*pc*( g*uf - alpha*uS[k] );
          //  the gas's part of the opening, as in the force
          const double gGas = ( alpha > 0.0 ) ? g*( alphaGas/alpha ) : g;
          fluxFace += nu*A*( pf - pc )*( gGas*uf - alphaGas*uG[k] );
          force[k] -= nu*A*alphaGas*( pf - pc );
          openAN[k] += nu*A*alpha;
          gasAN[k]  += nu*A*alphaGas;
        };
        const IntVector r = c + IntVector(1,0,0);
        const IntVector t = c + IntVector(0,1,0);
        const IntVector f = c + IntVector(0,0,1);
        face( 0, -1.0, aperX[c], gasAperture( aperX, c, gasFracG, c - IntVector(1,0,0) ), gfX[c], ufX[c], pressX_FC[c], areaX );
        face( 0, +1.0, aperX[r], gasAperture( aperX, r, gasFracG, r ), gfX[r], ufX[r], pressX_FC[r], areaX );
        face( 1, -1.0, aperY[c], gasAperture( aperY, c, gasFracG, c - IntVector(0,1,0) ), gfY[c], ufY[c], pressY_FC[c], areaY );
        face( 1, +1.0, aperY[t], gasAperture( aperY, t, gasFracG, t ), gfY[t], ufY[t], pressY_FC[t], areaY );
        face( 2, -1.0, aperZ[c], gasAperture( aperZ, c, gasFracG, c - IntVector(0,0,1) ), gfZ[c], ufZ[c], pressZ_FC[c], areaZ );
        face( 2, +1.0, aperZ[f], gasAperture( aperZ, f, gasFracG, f ), gfZ[f], ufZ[f], pressZ_FC[f], areaZ );
        //  The second part, and the surface's p_B - p_c, can heat the gas but not cool it below
        //  the isentropic -p_c dV
        const double dpB      = cutWallPress[c] - pc;
        const double fluxWall = dpB*( Dot( gasAN, uG ) - Dot( openAN, uS ) );
        force += gasAN*dpB;
        const double isoWork  = -delT*fluxIso;
        const double faceWork = std::max( -delT*( fluxFace + fluxWall ), 0.0 );
        cutGasKick[c] = delT*delT*force.length2()/( 2.0*gasMass[c] );
        cutGasWork[c] = isoWork + faceWork - cutGasKick[c];
      }
    }

    for(unsigned int m = 0; m < numMatls; m++) {
      Material* matl = m_materialManager->getMaterial( m );
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);

      int indx = matl->getDWIndex();
      CCVariable<double> int_eng_source;
      CCVariable<double> heatCond_src;

      new_dw->get( sp_vol_CC,  lb->sp_vol_CCLabel,      indx,patch,m_gac,1 );
      new_dw->get( rho_CC,     lb->rho_CCLabel,         indx,patch,m_gac,1 );
      new_dw->get( vol_frac,   lb->vol_frac_CCLabel,    indx,patch,m_gac,1 );
      new_dw->get( f_theta,    lb->f_theta_CCLabel,     indx,patch,m_gn,0 );

      new_dw->allocateAndPut( int_eng_source,
                               lb->int_eng_source_CCLabel,indx,patch);
      new_dw->allocateAndPut( heatCond_src,
                               lb->heatCond_src_CCLabel,  indx,patch);
      int_eng_source.initialize(0.0);
      heatCond_src.initialize(0.0);

      //__________________________________
      //  Source due to conduction ICE only
      if(ice_matl){
        double thermalCond_test = ice_matl->getThermalConductivity();
        if(thermalCond_test != 0.0 ){
          constCCVariable<double> Temp_CC;
          constCCVariable<double> thermalCond;

          new_dw->get( thermalCond, lb->thermalCondLabel, indx,patch,m_gac,1 );
          old_dw->get( Temp_CC,     lb->temp_CCLabel,     indx,patch,m_gac,1 );

          //  The extra cell holds the face temperature: T_tau[ec] = 2 T[ec] - T[in],
          //  as ICE::computeVelTau_CCFace does for the velocity
          CCVariable<double> TempTau;
          new_dw->allocateTemporary( TempTau, patch, m_gac, 1 );
          TempTau.copyData( Temp_CC );
          if( patch->hasBoundaryFaces() ){
            vector<Patch::FaceType> bf;
            patch->getBoundaryFaces( bf );
            for( const Patch::FaceType face : bf ){
              const IntVector oneCell = patch->faceDirection( face );
              for( CellIterator it = patch->getFaceIterator( face, Patch::ExtraMinusEdgeCells ); !it.done(); it++ ){
                const IntVector ec = *it;
                TempTau[ec] = 2.0*Temp_CC[ec] - Temp_CC[ec - oneCell];
              }
            }
          }

          bool use_vol_frac = true; // include vol_frac in diffusion calc.
          if( cutWork ){
            //  FSPICE cut cells: full conductivity on the open faces
            SFCXVariable<double> qX;
            SFCYVariable<double> qY;
            SFCZVariable<double> qZ;
            q_flux_allFaces( new_dw, patch, use_vol_frac, TempTau, thermalCond, vol_frac, qX, qY, qZ );
            constCCVariable<double>   sC;
            constSFCXVariable<double> aX;
            constSFCYVariable<double> aY;
            constSFCZVariable<double> aZ;
            new_dw->get( sC, Slb->solidVolFracP_CCLabel, indx, patch, m_gac, 1 );
            new_dw->get( aX, Slb->gasAperture_FCXLabel,  indx, patch, m_gac, 1 );
            new_dw->get( aY, Slb->gasAperture_FCYLabel,  indx, patch, m_gac, 1 );
            new_dw->get( aZ, Slb->gasAperture_FCZLabel,  indx, patch, m_gac, 1 );
            const double phiMin = 1.0 - d_ktCoveredSolid;
            const IntVector lo = patch->getCellLowIndex();
            const IntVector hi = patch->getCellHighIndex();
            cutFaceDiffusionWeight( lo, hi, 0, aX, sC, vol_frac, thermalCond, phiMin, qX );
            cutFaceDiffusionWeight( lo, hi, 1, aY, sC, vol_frac, thermalCond, phiMin, qY );
            cutFaceDiffusionWeight( lo, hi, 2, aZ, sC, vol_frac, thermalCond, phiMin, qZ );
            for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
              const IntVector c = *iter;
              heatCond_src[c] = -( ( qX[c + IntVector(1,0,0)] - qX[c] )*areaX +
                                   ( qY[c + IntVector(0,1,0)] - qY[c] )*areaY +
                                   ( qZ[c + IntVector(0,0,1)] - qZ[c] )*areaZ )*delT;
            }
          } else {
            scalarDiffusionOperator(new_dw, patch, use_vol_frac, TempTau,
                                    vol_frac, heatCond_src, thermalCond, delT);
          }
        }

        //__________________________________
        //   Flow work
        if( ice_matl->getIncludeFlowWork() ){
          for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
            IntVector c = *iter;
            double pressWork = 0.0;
            //  trace gas in a cell holding solid has no flow work
            if( cutWork && cutGasFracE[c] > 0.0 ){
              //  cut cell: the gas's own work, shared by volume
              pressWork = cutGasWork[c]*( vol_frac[c]/cutGasFracE[c] );
            }
            else if( placeholderWork && ( interiorP[c] > 0.5 || solidFracP[c] > 0.0 ) &&
                ( vol_frac[c] < 10.0*traceVolFrac || solidFracP[c] > 1.0 - 0.5*( 1.0 - d_ktCoveredSolid ) ) ){
              //  placeholder weight, also where the cell is treated as MPMICE's mixture
              const double phiMin = 1.0 - d_ktCoveredSolid;
              const double placeTrace = ( 10.0*traceVolFrac - vol_frac[c] )/( 9.0*traceVolFrac );
              const double placeMixed = ( solidFracP[c] - ( 1.0 - 0.5*phiMin ) )/( 0.25*phiMin );
              const double place =
                std::min( 1.0, std::max( 0.0, std::max( placeTrace, placeMixed ) ) );
              pressWork = ( 1.0 - place )*f_theta[c]*netPressWork[c];
            } else {
              pressWork = f_theta[c] * netPressWork[c];
            }
            int_eng_source[c] += pressWork + heatCond_src[c];
          }
        }
      }

      //__________________________________
      //  Interface conduction: the gas loses what the solid gains
      if( conduction ){
        const CCVariable<double>* cond = nullptr;
        if( ice_matl ){
          cond = &condGas;
        }
        for( size_t i = 0; i < mpmDWIndex.size(); i++ ){
          if( mpmDWIndex[i] == indx ){
            cond = &condSolid[i];
          }
        }
        if( cond ){
          for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
            const IntVector c = *iter;
            int_eng_source[c] += (*cond)[c];
            heatCond_src[c]   += (*cond)[c];
          }
        }
      }

      //__________________________________
      //  viscous dissipation
      if( ice_matl ){
        constCCVariable<double> viscousHeat;
        new_dw->get( viscousHeat, Slb->viscousHeat_CCLabel, indx, patch, m_gn, 0 );
        for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
          const IntVector c = *iter;
          int_eng_source[c] += viscousHeat[c]*delT;
        }
      }

      //__________________________________
      //  heat of the wall shear
      if( shear && indx == shearGasIndx ){
        for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
          const IntVector c = *iter;
          int_eng_source[c] += shearHeat[c];
        }
      }

      //__________________________________
      //  User specified source/sink
      if (  d_ice->d_add_heat &&
            simTime >= d_ice->d_add_heat_t_start &&
            simTime <= d_ice->d_add_heat_t_final ) {

        for (int i = 0; i<(int) d_ice->d_add_heat_matls.size(); i++) {
          if((int)m == d_ice->d_add_heat_matls[i] ){
            for(CellIterator iter = patch->getCellIterator();!iter.done(); iter++){
              IntVector c = *iter;
              if ( vol_frac[c] > 0.001) {
                int_eng_source[c] += d_ice->d_add_heat_coeff[i] * delT * rho_CC[c] * vol;
              }
            }  // iter loop
          }  // if right matl
        }
      }  // if add heat

      //__________________________________
      //  a nearly closed cut cell shares the heat with its neighbours (redistributeCutCells).
      //  So does any cut cell that would lose more than half its heat in a step.
      if( ice_matl && d_cutRedistribute ){
        constCCVariable<double> cv, tempOld;
        constCCVariable<Vector> laterMom, momSrc;
        new_dw->get( laterMom, Slb->cutDeferredMom_CCLabel, indx, patch, m_gn, 0 );
        new_dw->get( momSrc,   lb->mom_source_CCLabel,      indx, patch, m_gn, 0 );
        new_dw->get( cv,      lb->specific_heatLabel, indx, patch, m_gn, 0 );
        old_dw->get( tempOld, lb->temp_CCLabel,       indx, patch, m_gn, 0 );
        CCVariable<double> deferred;
        new_dw->allocateAndPut( deferred, Slb->cutDeferredHeat_CCLabel, indx, patch );
        deferred.initialize( 0.0 );
        constCCVariable<double> solidNear;
        new_dw->get( solidNear, Slb->solidVolFracP_CCLabel, indx, patch, m_gac, 1 );
        for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
          const IntVector c = *iter;
          const bool beside = !( cutGasFracE[c] > 0.0 ) && besideSolid( solidNear, vol_frac, c );
          if( cutGasFracE[c] > 0.0 || beside ){
            //  the kinetic energy of the part of the push that acts now
            const double part      = sharedPart( 1.0 - solidFracP[c] );
            const double pushLater = laterMom[c].length();
            const double pushAll   = pushLater + momSrc[c].length();
            const double kick      = beside ? pushAll*pushAll/( 2.0*rho_CC[c]*vol ) :
                                              cutGasKick[c]*( vol_frac[c]/cutGasFracE[c] );
            const double pushWaits = ( pushAll > 0.0 ) ? pushLater/pushAll : part;
            const double heat      = int_eng_source[c] + kick;
            const double canLose   = 0.5*rho_CC[c]*vol*cv[c]*tempOld[c];
            const double waits     = std::max( part, ( -heat > canLose ) ? 1.0 + canLose/heat : 0.0 );
            if( waits > 0.0 || pushWaits > 0.0 ){
              const double now  = ( 1.0 - waits )*heat - ( 1.0 - pushWaits )*( 1.0 - pushWaits )*kick;
              deferred[c]       = int_eng_source[c] - now;
              int_eng_source[c] = now;
            }
          }
        }
      }

    }  // matl loop
  }  // patch loop
}

namespace {
  //______________________________________________________________________
  //  Cut-cell surface geometry per cell, see FSPICE::computeSurfaceGeometry
  struct SurfaceGeometry {
    const constCCVariable<Vector> & areaN;
    const constCCVariable<double> & plane;
    const constCCVariable<Vector> & gasCentroid;
    const constCCVariable<Vector> & solidCentroid;
    const Vector                    dx;
  };

  //______________________________________________________________________
  //  Gas-side normal gradient at the surface piece's centroid x_B (Johansen & Colella,
  //  J. Comput. Phys. 147, 1998), from two points on the normal at d1 < d2:
  //      dphi/dn = ( phi_eff - phi_wall )/deltaEff,   deltaEff = d1 d2/(d1 + d2),
  //      phi_eff = ( d2^2 phi(P1) - d1^2 phi(P2) )/( d2^2 - d1^2 )
  //  phi_eff is stored as weights on up to 8 pure gas cells.  The cells' weights vary
  //  smoothly with where the surface cuts the grid.
  struct EBStencil {
    bool      ok{ false };
    int       n{ 0 };
    IntVector cell[16];
    double    c[16];
    double    deltaEff{ 0.0 };
  };

  template< class InDomain >
  void ebNormalStencil( const IntVector & b, const Vector & n, double cb, const Vector & dx,
                        const constCCVariable<double> & s, const InDomain & inDomain, EBStencil & eb )
  {
    eb.ok = false;
    eb.n  = 0;
    Vector xB;
    if( !planeBoxCentroid( n, dx, cb, xB ) ){
      return;
    }
    int ds = 0;
    for( int k = 1; k < 3; k++ ){
      if( std::fabs( n[k] ) > std::fabs( n[ds] ) ){
        ds = k;
      }
    }
    const double nd = n[ds];
    const int    sg = ( nd > 0.0 ) ? 1 : -1;
    const int    t1 = ( ds + 1 )%3;
    const int    t2 = ( ds + 2 )%3;
    //  ignore weights that are only round-off
    const double roundOff = 1.0e-6;
    double half = 0.0;
    double tilt = 0.0;
    for( int k = 0; k < 3; k++ ){
      half += 0.5*std::fabs( n[k] )*dx[k];
      if( k != ds ){
        tilt += std::fabs( n[k] )*dx[k];
      }
    }
    //  points on the planes k = 1 .. 4: distance d[k-1], share[k-1], 0: no point
    const int nP = 4;
    double    d[nP], share[nP], w[nP][4];
    IntVector cl[nP][4];
    for( int p = 0; p < nP; p++ ){
      const int k = p + 1;
      const double dP = ( xB[ds] + k*sg*dx[ds] )/nd;   // > 0: into the gas
      const Vector P  = xB - n*dP;
      const double q1 = P[t1]/dx[t1];
      const double q2 = P[t2]/dx[t2];
      const double f1 = q1 - std::floor( q1 );
      const double f2 = q2 - std::floor( q2 );
      const int    b1 = (int)std::floor( q1 );
      const int    b2 = (int)std::floor( q2 );
      double off = 0.0;                                // mean distance minus dP
      share[p] = 0.0;
      int m = 0;
      for( int a1 = 0; a1 < 2; a1++ ){
        for( int a2 = 0; a2 < 2; a2++ ){
          const double wt = ( a1 ? f1 : 1.0 - f1 )*( a2 ? f2 : 1.0 - f2 );
          IntVector o( 0, 0, 0 );
          o[ds] = -k*sg;
          o[t1] = b1 + a1;
          o[t2] = b2 + a2;
          cl[p][m] = b + o;
          w[p][m]  = 0.0;
          //  at most 4 cells from the owner: the callers' ghost layers
          if( wt > roundOff && std::abs( o[0] ) <= 4 && std::abs( o[1] ) <= 4 && std::abs( o[2] ) <= 4 &&
              inDomain( cl[p][m] ) && inWindow( s, cl[p][m] ) && s[cl[p][m]] <= 1.0e-9 ){
            const double more = -( n[t1]*( o[t1]*dx[t1] - P[t1] ) + n[t2]*( o[t2]*dx[t2] - P[t2] ) );
            const double beta = ( tilt > roundOff*half ) ? std::min( 1.0, std::max( 0.0, ( dP + more - half )/tilt ) ) : 1.0;
            w[p][m]   = wt*beta;
            share[p] += w[p][m];
            off      += w[p][m]*more;
          }
          m++;
        }
      }
      d[p] = ( share[p] > roundOff ) ? dP + off/share[p] : 0.0;
      if( !( d[p] > 0.0 ) ){
        share[p] = 0.0;
      }
    }
    //  the pairs (k, k+1), nearest first: the wall gradient is
    //      sum_pairs part ( phi_eff - phi_wall )/delta,   delta = d1 d2/(d1 + d2)
    double coef[nP] = { 0.0, 0.0, 0.0, 0.0 };
    double left = 1.0, sumG = 0.0;
    int    only = -1;                                  // the pair, where one takes all
    for( int p = 0; p < nP - 1 && left > roundOff; p++ ){
      if( !( share[p] > 0.0 && share[p+1] > 0.0 && d[p+1] > d[p] ) ){
        continue;
      }
      double part = ( share[p] > 1.0 - roundOff ) ? left : left*share[p];
      if( part == 1.0 ){
        only = p;
      }
      left -= part;
      const double den = d[p+1]*d[p+1] - d[p]*d[p];
      const double g   = part*( d[p] + d[p+1] )/( d[p]*d[p+1] );
      coef[p]   += g*d[p+1]*d[p+1]/den;
      coef[p+1] -= g*d[p]*d[p]/den;
      sumG      += g;
    }
    if( !( sumG > 0.0 ) ){
      return;
    }
    if( only >= 0 ){
      const double den = d[only+1]*d[only+1] - d[only]*d[only];
      coef[only]   =  d[only+1]*d[only+1]/den;
      coef[only+1] = -d[only]*d[only]/den;
      eb.deltaEff  =  d[only]*d[only+1]/( d[only] + d[only+1] );
    } else {
      for( int p = 0; p < nP; p++ ){
        coef[p] /= sumG;
      }
      eb.deltaEff = ( 1.0 - left )/sumG;               // (left > 0: no gas for the rest of the pairs)
    }
    for( int p = 0; p < nP; p++ ){
      if( coef[p] == 0.0 ){
        continue;
      }
      for( int m = 0; m < 4; m++ ){
        if( w[p][m] > 0.0 ){
          eb.cell[eb.n] = cl[p][m];
          eb.c[eb.n]    = ( share[p] > 1.0 - roundOff && w[p][m] > 1.0 - roundOff ) ? coef[p] : coef[p]*w[p][m]/share[p];
          eb.n++;
        }
      }
    }
    eb.ok = true;
  }

  //______________________________________________________________________
  //  The gas node - solid node pairs of the surface piece in cell b, used by
  //  SPICE::interfaceConduction and SPICE::interfaceShear.
  //      fn( g, sc, wc, A, n, deltaG, deltaS, eb )
  //  g, sc:          gas and solid nodes, g must hold real gas
  //  wc:             cell whose gas gives the wall's properties
  //  A:              the pair's share of the surface area [m^2]
  //  n:              surface normal (into the solid)
  //  deltaG, deltaS: normal distances of the nodes' centroids to the surface [m]
  //  eb:             wall-normal stencil (ebNormalStencil)
  //  The piece's area is shared among the directions by n_d^2, and blended between nodes as
  //  the surface crosses the cell.
  template< class InDomain, class GasReal, class Fn >
  void forInterfacePairs( const IntVector & b, const constCCVariable<double> & s,
                          const SurfaceGeometry & geo, const InDomain & inDomain,
                          const GasReal & gasReal, Fn && fn )
  {
    const IntVector unit[3] = { IntVector(1,0,0), IntVector(0,1,0), IntVector(0,0,1) };
    const Vector & dx = geo.dx;
    const double sb = s[b];
    const Vector aN  = geo.areaN[b];
    const double aLen = aN.length();
    //  b's own gas can be a gas node
    const bool ownGas = gasReal( b );

    //__________________________________
    //  the surface piece from the cut-cell geometry
    if( aLen > 0.0 ){
      const Vector n = aN/aLen;
      const double cb = geo.plane[b];
      EBStencil eb;
      ebNormalStencil( b, n, cb, dx, s, inDomain, eb );
      const double deltaMin = 1.0e-3*std::min( dx.x(), std::min( dx.y(), dx.z() ) );
      bool   use[3] = { false, false, false };
      double wSum   = 0.0;
      for( int d = 0; d < 3; d++ ){
        if( !( n[d]*n[d] > 1.0e-12 ) ){
          continue;
        }
        const IntVector a = ( n[d] > 0.0 ) ? b - unit[d] : b + unit[d];
        if( !inDomain( a ) ){
          continue;
        }
        if( !gasReal( a ) && !( sb < 0.5 && ownGas ) ){
          continue;                                    // no gas on this side
        }
        use[d] = true;
        wSum  += n[d]*n[d];
      }
      if( !( wSum > 0.0 ) ){
        return;
      }
      //  normal distance of a node's centroid to the piece's plane
      auto offset = [&]( const IntVector & cell ) -> Vector {
        const IntVector o = cell - b;
        return Vector( o.x()*dx.x(), o.y()*dx.y(), o.z()*dx.z() );
      };
      int dCur  = 0;
      int sgCur = 1;
      auto pair = [&]( const IntVector & g, const IntVector & sc, double w ){
        if( !( w > 0.0 ) ){
          return;
        }
        const double deltaG = std::max( deltaMin, cb - Dot( n, offset( g ) + geo.gasCentroid[g] ) );
        const double deltaS = std::max( deltaMin, Dot( n, offset( sc ) + geo.solidCentroid[sc] ) - cb );
        //  wall properties: the solid node if it is wholly solid, else up to two cells further in
        IntVector wc = sc;
        for( int st = 0; st < 2 && s[wc] < 1.0; st++ ){
          const IntVector nx = wc + unit[dCur]*sgCur;
          if( !inDomain( nx ) ){
            break;
          }
          wc = nx;
        }
        if( !( s[wc] >= 1.0 ) ){
          wc = sc;
        }
        fn( g, sc, wc, w*aLen, n, deltaG, deltaS, eb );
      };
      for( int d = 0; d < 3; d++ ){
        if( !use[d] ){
          continue;
        }
        const double wd = n[d]*n[d]/wSum;
        const IntVector a = ( n[d] > 0.0 ) ? b - unit[d] : b + unit[d];
        const IntVector c = ( n[d] > 0.0 ) ? b + unit[d] : b - unit[d];
        dCur  = d;
        sgCur = ( n[d] > 0.0 ) ? 1 : -1;
        if( sb >= 0.5 ){
          //  less than half room: the gas node is the gas-side neighbour
          pair( a, b, wd );
        } else {
          const double phi = 2.0*std::max( sb, 0.0 );
          //  gas node: b below s_b = 1/4, a above 1/2, blended between
          double lam = std::min( 1.0, std::max( 0.0, ( sb - 0.25 )/0.25 ) );
          if( !ownGas ){
            lam = 1.0;
          } else if( !gasReal( a ) ){
            lam = 0.0;
          }
          pair( b, b, wd*phi*( 1.0 - lam ) );
          pair( a, b, wd*phi*lam );
          pair( b, c, wd*( 1.0 - phi )*( 1.0 - lam ) );
          pair( a, c, wd*( 1.0 - phi )*lam );
        }
      }
      return;
    }

    //__________________________________
    //  two surface pieces in one cut cell: per direction, from s
    if( !( sb > 0.0 && sb < 1.0 ) ){
      return;
    }
    double gs[3] = { 0.0, 0.0, 0.0 };
    double gs2   = 0.0;
    for( int d = 0; d < 3; d++ ){
      const IntVector pl = inDomain( b + unit[d] ) ? b + unit[d] : b;
      const IntVector mi = inDomain( b - unit[d] ) ? b - unit[d] : b;
      gs[d] = s[pl] - s[mi];
      gs2  += gs[d]*gs[d];
    }
    if( !( gs2 > 0.0 ) ){
      return;
    }
    const double gLen = std::sqrt( gs2 );
    const Vector n( gs[0]/gLen, gs[1]/gLen, gs[2]/gLen );
    const double faceA[3] = { dx.y()*dx.z(), dx.x()*dx.z(), dx.x()*dx.y() };
    const EBStencil noEB{};

    for( int d = 0; d < 3; d++ ){
      if( gs[d] == 0.0 ){
        continue;
      }
      const IntVector a = ( gs[d] > 0.0 ) ? b - unit[d] : b + unit[d];
      const IntVector c = ( gs[d] > 0.0 ) ? b + unit[d] : b - unit[d];
      if( !inDomain( a ) ){
        continue;
      }
      const bool gasA = gasReal( a );
      if( sb >= 0.5 ? !( gasA || ownGas ) : !ownGas ){
        continue;                                      // no gas on this side
      }
      const double wd = gs[d]*gs[d]/gs2;
      const double xi = 1.0 - sb;
      const double h  = dx[d];
      const double A  = faceA[d];
      if( sb >= 0.5 ){
        const double theta = !ownGas ? 0.0 : ( !gasA ? 1.0 : 2.0*( 1.0 - sb ) );
        //  gas a (full cell), solid b (partial)
        fn( a, b, b, wd*( 1.0 - theta )*A, n, ( xi + 0.5 )*h, 0.5*sb*h, noEB );
        //  gas b (sliver), solid b
        fn( b, b, b, wd*theta*A,           n, 0.5*xi*h,       0.5*sb*h, noEB );
      } else {
        const double phi = 2.0*sb;
        fn( b, b, b, wd*phi*A,             n, 0.5*xi*h,       0.5*sb*h, noEB );
        //  gas b, solid c (full cell)
        fn( b, c, c, wd*( 1.0 - phi )*A,   n, 0.5*xi*h,       ( 1.5 - xi )*h, noEB );
      }
    }
  }
}

/* _____________________________________________________________________
 Function:  SPICE::interfaceConduction
 Purpose:   FSPICE: heat conducted across the gas/solid surface in one time step,
            energy sources for the gas (gasSrc, J) and each MPM material (solidSrc, J).
            The gas loses what the solids gain.

            q A = G (T_g - T_s),     G = A / ( delta_g/k_g + delta_s/k_s )

            delta: distance of the centroids to the surface, k_g: harmonic mean of the gas
            node's value and the value at the surface temperature.  Point implicit per pair:

            dE = G dt (T_g - T_s) / ( 1 + dt SumG_g/C_g + dt SumG_s/C_s )

            SumG: conductances of all pairs on a node, C = rho V cv.
            Uses start-of-step values, so every PITCH iteration gives the same energy.
_____________________________________________________________________  */
void SPICE::interfaceConduction( const Patch                       * patch,
                               DataWarehouse                     * old_dw,
                               DataWarehouse                     * new_dw,
                               const double                        delT,
                               CCVariable<double>                & gasSrc,
                               std::vector< CCVariable<double> > & solidSrc )
{
  //  same test as accumulateEnergySourceSinks uses for the gas's own conduction
  ICEMaterial* gasMatl = (ICEMaterial*) m_materialManager->getMaterial( "ICE", 0 );
  if( gasMatl->getThermalConductivity() == 0.0 ){
    return;
  }
  const int gasIndx = gasMatl->getDWIndex();
  const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );

  const Vector dx   = patch->dCell();
  const double vol  = dx.x()*dx.y()*dx.z();
  const double tiny = 1.0e-100;

  //  ghost cells: owners 3, their nodes 4, the wall-property cell 6
  constCCVariable<double> s, Tg, kg, rhoG, cvG;
  new_dw->get( s,    Slb->solidVolFracP_CCLabel, gasIndx, patch, m_gac, 6 );
  constCCVariable<Vector> surfAreaN, gasCentroid, solidCentroid;
  constCCVariable<double> surfPlane;
  new_dw->get( surfAreaN,     Slb->surfaceAreaN_CCLabel,  gasIndx, patch, m_gac, 3 );
  new_dw->get( surfPlane,     Slb->surfacePlane_CCLabel,  gasIndx, patch, m_gac, 3 );
  new_dw->get( gasCentroid,   Slb->gasCentroid_CCLabel,   gasIndx, patch, m_gac, 4 );
  new_dw->get( solidCentroid, Slb->solidCentroid_CCLabel, gasIndx, patch, m_gac, 4 );
  const SurfaceGeometry geo{ surfAreaN, surfPlane, gasCentroid, solidCentroid, patch->dCell() };
  constCCVariable<double> vfG;                  // cells with real gas
  new_dw->get( vfG,  lb->vol_frac_CCLabel,      gasIndx, patch, m_gac, 4 );
  const double realGas = 10.0*1.0e-3;           // 10 traceVolFrac
  auto gasReal = [&]( const IntVector & c ) -> bool { return vfG[c] >= realGas; };
  old_dw->get( Tg,   lb->temp_CCLabel,          gasIndx, patch, m_gac, 5 );
  new_dw->get( kg,   lb->thermalCondLabel,      gasIndx, patch, m_gac, 6 );
  old_dw->get( rhoG, lb->rho_CCLabel,           gasIndx, patch, m_gac, 2 );
  new_dw->get( cvG,  lb->specific_heatLabel,    gasIndx, patch, m_gac, 2 );

  std::vector< constCCVariable<double> > Ts( numMPM ), rhoS( numMPM ), vfS( numMPM );
  std::vector<double> kS( numMPM ), cvS( numMPM );
  for( unsigned int i = 0; i < numMPM; i++ ){
    MPMMaterial* mpm_matl = (MPMMaterial*) m_materialManager->getMaterial( "MPM", i );
    const int indx = mpm_matl->getDWIndex();
    new_dw->get( Ts[i],   lb->temp_CCLabel,     indx, patch, m_gac, 4 );
    new_dw->get( rhoS[i], lb->rho_CCLabel,      indx, patch, m_gac, 2 );
    new_dw->get( vfS[i],  lb->vol_frac_CCLabel, indx, patch, m_gac, 4 );
    kS[i]  = mpm_matl->getThermalConductivity();
    cvS[i] = mpm_matl->getSpecificHeat();
  }

  //__________________________________
  //  the patch's cells grown by g layers, not past a non-periodic domain face
  const Level* level = patch->getLevel();
  IntVector loI, hiI;
  level->findInteriorCellIndexRange( loI, hiI );
  const IntVector periodic = level->getPeriodicBoundaries();

  auto inDomain = [&]( const IntVector & c ) -> bool {
    for( int k = 0; k < 3; k++ ){
      if( periodic[k] == 0 && ( c[k] < loI[k] || c[k] >= hiI[k] ) ){
        return false;
      }
    }
    return true;
  };
  auto window = [&]( int g, IntVector & l, IntVector & h ){
    l = patch->getCellLowIndex()  - IntVector( g, g, g );
    h = patch->getCellHighIndex() + IntVector( g, g, g );
    for( int k = 0; k < 3; k++ ){
      if( periodic[k] == 0 ){
        l[k] = std::max( l[k], loI[k] );
        h[k] = std::min( h[k], hiI[k] );
      }
    }
  };
  IntVector l0, h0, l1, h1, l2, h2, l3, h3;
  window( 0, l0, h0 );
  window( 1, l1, h1 );
  window( 2, l2, h2 );
  window( 3, l3, h3 );
  auto inBox = []( const IntVector & c, const IntVector & l, const IntVector & h ) -> bool {
    return c.x() >= l.x() && c.y() >= l.y() && c.z() >= l.z() &&
           c.x() <  h.x() && c.y() <  h.y() && c.z() <  h.z();
  };
  auto inW0 = [&]( const IntVector & c ){ return inBox( c, l0, h0 ); };
  auto inW2 = [&]( const IntVector & c ){ return inBox( c, l2, h2 ); };

  //__________________________________
  //  the pairs of owner cell b that have a node where need() holds:
  //  fn( gas cell, solid cell, MPM material, G, Gw, Tw )
  //  G: two-point conductance,  Gw (Tw - T_s): the flux, from the wall-normal stencil if
  //  there is one
  auto forPairs = [&]( const IntVector & b, auto && need, auto && fn ){
    forInterfacePairs( b, s, geo, inDomain, gasReal,
      [&]( const IntVector & g, const IntVector & sc, const IntVector & wc, double A,
           const Vector & /*n*/, double deltaG, double deltaS, const EBStencil & eb ){
        if( !( A > 0.0 ) || !inDomain( sc ) || !need( g, sc ) ){
          return;
        }
        const double kG = kg[g];
        if( !( kG > 0.0 ) ){
          return;
        }
        //  harmonic mean of the gas node's conductivity and that at the surface temperature
        const double kW = kg[wc];
        const double k  = ( wc != g && kW > 0.0 ) ? 2.0*kG*kW/( kG + kW ) : kG;
        double vfSum = 0.0;
        for( unsigned int i = 0; i < numMPM; i++ ){
          vfSum += vfS[i][sc];
        }
        if( !( vfSum > 0.0 ) ){
          return;
        }
        for( unsigned int i = 0; i < numMPM; i++ ){
          const double share = vfS[i][sc]/vfSum;
          if( !( share > 0.0 && kS[i] > 0.0 ) ){
            continue;
          }
          //  two-point conductance
          const double G = share*A/( deltaG/k + deltaS/kS[i] );
          double Gw = G;
          double Tw = Tg[g];
          bool   ebIn = eb.ok;                 // owners can reach past the window
          for( int e = 0; ebIn && e < eb.n; e++ ){
            ebIn = inWindow( Tg, eb.cell[e] );
          }
          if( ebIn ){
            Tw = 0.0;
            for( int e = 0; e < eb.n; e++ ){
              Tw += Tg[eb.cell[e]]*eb.c[e];
            }
            //  conductivity at the surface temperature
            const double kWall = ( kW > 0.0 ) ? kW : k;
            Gw = share*A/( eb.deltaEff/kWall + deltaS/kS[i] );
          }
          fn( g, sc, i, G, Gw, Tw );
        }
      });
  };

  //__________________________________
  //  1) every node's total conductance, nodes up to 2 cells outside the patch
  CCVariable<double> sumGg;
  std::vector< CCVariable<double> > sumGs( numMPM );
  new_dw->allocateTemporary( sumGg, patch, m_gac, 2 );
  sumGg.initialize( 0.0 );
  for( unsigned int i = 0; i < numMPM; i++ ){
    new_dw->allocateTemporary( sumGs[i], patch, m_gac, 2 );
    sumGs[i].initialize( 0.0 );
  }
  auto needW2 = [&]( const IntVector & g, const IntVector & sc ){ return inW2( g ) || inW2( sc ); };
  for( CellIterator it( l3, h3 ); !it.done(); it++ ){
    forPairs( *it, needW2, [&]( const IntVector & g, const IntVector & sc, unsigned int i, double G,
                                double /*Gw*/, double /*Tw*/ ){
      if( inW2( g ) ){
        sumGg[g] += G;
      }
      if( inW2( sc ) ){
        sumGs[i][sc] += G;
      }
    });
  }

  //__________________________________
  //  2) the energy each pair moves, on this patch's nodes
  auto needW0 = [&]( const IntVector & g, const IntVector & sc ){ return inW0( g ) || inW0( sc ); };
  for( CellIterator it( l1, h1 ); !it.done(); it++ ){
    forPairs( *it, needW0, [&]( const IntVector & g, const IntVector & sc, unsigned int i, double /*G*/,
                                double Gw, double Tw ){
      const double Cg   = std::max( rhoG[g]*vol*cvG[g],      tiny );
      const double Cs   = std::max( rhoS[i][sc]*vol*cvS[i],  tiny );
      const double damp = 1.0/( 1.0 + delT*sumGg[g]/Cg + delT*sumGs[i][sc]/Cs );
      const double dE   = Gw*delT*( Tw - Ts[i][sc] )*damp;
      if( inW0( g ) ){
        gasSrc[g] -= dE;
      }
      if( inW0( sc ) ){
        solidSrc[i][sc] += dE;
      }
    });
  }
}

/* _____________________________________________________________________
 Function:  SPICE::interfaceShear
 Purpose:   FSPICE: wall shear between the gas and the solid in one time step,
            momentum for the gas (gasMom, kg m/s) and each MPM material (solidMom).
            gasHeat (J, optional): the kinetic energy the shear dissipates.
            The gas loses what the solids gain.

            Same pairs as interfaceConduction.  With u = v_g - v_s, u_n its part along the
            surface normal and u_t the rest, and G = A mu/delta_g:

            J = G dt [ u_t/( 1 + dt SumG_g/m_g + dt SumG_s/m_s )
            + (4/3) u_n/( 1 + (4/3)( dt SumG_g/m_g + dt SumG_s/m_s ) ) ]

            Heat:  D = J.u - |J|^2 (1/m_g + 1/m_s)/2
            Uses start-of-step values, so every caller sees the same pairs.
_____________________________________________________________________  */
void SPICE::interfaceShear( const Patch                       * patch,
                          DataWarehouse                     * old_dw,
                          DataWarehouse                     * new_dw,
                          const double                        delT,
                          CCVariable<Vector>                & gasMom,
                          std::vector< CCVariable<Vector> > & solidMom,
                          CCVariable<double>                * gasHeat )
{
  ICEMaterial* gasMatl = (ICEMaterial*) m_materialManager->getMaterial( "ICE", 0 );
  //  same test as SPICE::viscousShearStress
  if( !gasMatl->isDynViscosityDefined() ){
    return;
  }
  const int gasIndx = gasMatl->getDWIndex();
  const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );

  const Vector dx   = patch->dCell();
  const double vol  = dx.x()*dx.y()*dx.z();
  const double tiny = 1.0e-100;

  //  ghost cells as interfaceConduction
  constCCVariable<double> s, mu, rhoG;
  constCCVariable<Vector> velG;
  new_dw->get( s,    Slb->solidVolFracP_CCLabel, gasIndx, patch, m_gac, 6 );
  constCCVariable<Vector> surfAreaN, gasCentroid, solidCentroid;
  constCCVariable<double> surfPlane;
  new_dw->get( surfAreaN,     Slb->surfaceAreaN_CCLabel,  gasIndx, patch, m_gac, 3 );
  new_dw->get( surfPlane,     Slb->surfacePlane_CCLabel,  gasIndx, patch, m_gac, 3 );
  new_dw->get( gasCentroid,   Slb->gasCentroid_CCLabel,   gasIndx, patch, m_gac, 4 );
  new_dw->get( solidCentroid, Slb->solidCentroid_CCLabel, gasIndx, patch, m_gac, 4 );
  const SurfaceGeometry geo{ surfAreaN, surfPlane, gasCentroid, solidCentroid, patch->dCell() };
  constCCVariable<double> vfG;                  // cells with real gas
  new_dw->get( vfG,  lb->vol_frac_CCLabel,      gasIndx, patch, m_gac, 4 );
  const double realGas = 10.0*1.0e-3;           // 10 traceVolFrac
  auto gasReal = [&]( const IntVector & c ) -> bool { return vfG[c] >= realGas; };
  old_dw->get( velG, lb->vel_CCLabel,           gasIndx, patch, m_gac, 5 );
  new_dw->get( mu,   lb->viscosityLabel,        gasIndx, patch, m_gac, 6 );
  old_dw->get( rhoG, lb->rho_CCLabel,           gasIndx, patch, m_gac, 2 );

  std::vector< constCCVariable<Vector> > velS( numMPM );
  std::vector< constCCVariable<double> > rhoS( numMPM ), vfS( numMPM );
  for( unsigned int i = 0; i < numMPM; i++ ){
    const int indx = m_materialManager->getMaterial( "MPM", i )->getDWIndex();
    new_dw->get( velS[i], lb->vel_CCLabel,      indx, patch, m_gac, 4 );
    new_dw->get( rhoS[i], lb->rho_CCLabel,      indx, patch, m_gac, 2 );
    new_dw->get( vfS[i],  lb->vol_frac_CCLabel, indx, patch, m_gac, 4 );
  }

  //__________________________________
  //  the patch's cells grown by g layers, not past a non-periodic domain face
  const Level* level = patch->getLevel();
  IntVector loI, hiI;
  level->findInteriorCellIndexRange( loI, hiI );
  const IntVector periodic = level->getPeriodicBoundaries();

  auto inDomain = [&]( const IntVector & c ) -> bool {
    for( int k = 0; k < 3; k++ ){
      if( periodic[k] == 0 && ( c[k] < loI[k] || c[k] >= hiI[k] ) ){
        return false;
      }
    }
    return true;
  };
  auto window = [&]( int g, IntVector & l, IntVector & h ){
    l = patch->getCellLowIndex()  - IntVector( g, g, g );
    h = patch->getCellHighIndex() + IntVector( g, g, g );
    for( int k = 0; k < 3; k++ ){
      if( periodic[k] == 0 ){
        l[k] = std::max( l[k], loI[k] );
        h[k] = std::min( h[k], hiI[k] );
      }
    }
  };
  IntVector l0, h0, l1, h1, l2, h2, l3, h3;
  window( 0, l0, h0 );
  window( 1, l1, h1 );
  window( 2, l2, h2 );
  window( 3, l3, h3 );
  auto inBox = []( const IntVector & c, const IntVector & l, const IntVector & h ) -> bool {
    return c.x() >= l.x() && c.y() >= l.y() && c.z() >= l.z() &&
           c.x() <  h.x() && c.y() <  h.y() && c.z() <  h.z();
  };
  auto inW0 = [&]( const IntVector & c ){ return inBox( c, l0, h0 ); };
  auto inW2 = [&]( const IntVector & c ){ return inBox( c, l2, h2 ); };

  //__________________________________
  //  the pairs of owner cell b that have a node where need() holds:
  //  fn( gas cell, solid cell, MPM material, G, Gw, u_t, u_n, rel )
  //  G: two-point drag coefficient,  Gw u_t, Gw u_n: the wall flux, from the wall-normal
  //  stencil if there is one,  rel: the gas node's velocity relative to the solid's
  auto forPairs = [&]( const IntVector & b, auto && need, auto && fn ){
    forInterfacePairs( b, s, geo, inDomain, gasReal,
      [&]( const IntVector & g, const IntVector & sc, const IntVector & wc, double A,
           const Vector & n, double deltaG, double /*deltaS*/, const EBStencil & eb ){
        if( !( A > 0.0 ) || !inDomain( sc ) || !need( g, sc ) ){
          return;
        }
        const double mG = mu[g];
        if( !( mG > 0.0 ) ){
          return;
        }
        //  harmonic mean of the gas node's viscosity and that at the surface temperature
        const double mW = mu[wc];
        const double m  = ( wc != g && mW > 0.0 ) ? 2.0*mG*mW/( mG + mW ) : mG;
        double vfSum = 0.0;
        for( unsigned int i = 0; i < numMPM; i++ ){
          vfSum += vfS[i][sc];
        }
        if( !( vfSum > 0.0 ) ){
          return;
        }
        for( unsigned int i = 0; i < numMPM; i++ ){
          const double share = vfS[i][sc]/vfSum;
          if( !( share > 0.0 ) ){
            continue;
          }
          const Vector rel = velG[g] - velS[i][sc];
          if( !( rel.length() > 1.0e-12*( velG[g].length() + velS[i][sc].length() ) ) ){
            continue;
          }
          //  two-point drag: tau = mu u_t/delta_g
          const double G = share*A*m/deltaG;
          Vector relW = rel;
          double Gw   = G;
          bool   ebIn = eb.ok;                 // owners can reach past the window
          for( int e = 0; ebIn && e < eb.n; e++ ){
            ebIn = inWindow( velG, eb.cell[e] );
          }
          if( ebIn ){
            Vector uEff( 0.0, 0.0, 0.0 );
            for( int e = 0; e < eb.n; e++ ){
              uEff += velG[eb.cell[e]]*eb.c[e];
            }
            relW = uEff - velS[i][sc];
            //  viscosity at the surface temperature
            const double mWall = ( mW > 0.0 ) ? mW : m;
            Gw   = share*A*mWall/eb.deltaEff;
          }
          const Vector un = Dot( relW, n )*n;
          const Vector ut = relW - un;
          fn( g, sc, i, G, Gw, ut, un, rel );
        }
      });
  };

  //__________________________________
  //  1) every node's total drag coefficient, nodes up to 2 cells outside the patch
  CCVariable<double> sumGg;
  std::vector< CCVariable<double> > sumGs( numMPM );
  new_dw->allocateTemporary( sumGg, patch, m_gac, 2 );
  sumGg.initialize( 0.0 );
  for( unsigned int i = 0; i < numMPM; i++ ){
    new_dw->allocateTemporary( sumGs[i], patch, m_gac, 2 );
    sumGs[i].initialize( 0.0 );
  }
  auto needW2 = [&]( const IntVector & g, const IntVector & sc ){ return inW2( g ) || inW2( sc ); };
  for( CellIterator it( l3, h3 ); !it.done(); it++ ){
    forPairs( *it, needW2, [&]( const IntVector & g, const IntVector & sc, unsigned int i, double G,
                                double /*Gw*/, const Vector & /*ut*/, const Vector & /*un*/,
                                const Vector & /*rel*/ ){
      if( inW2( g ) ){
        sumGg[g] += G;
      }
      if( inW2( sc ) ){
        sumGs[i][sc] += G;
      }
    });
  }

  //__________________________________
  //  2) the momentum each pair moves (and its heat), on this patch's nodes
  auto needW0 = [&]( const IntVector & g, const IntVector & sc ){ return inW0( g ) || inW0( sc ); };
  for( CellIterator it( l1, h1 ); !it.done(); it++ ){
    forPairs( *it, needW0, [&]( const IntVector & g, const IntVector & sc, unsigned int i, double /*G*/,
                                double Gw, const Vector & ut, const Vector & un, const Vector & rel ){
      const double mg    = std::max( rhoG[g]*vol,     tiny );
      const double ms    = std::max( rhoS[i][sc]*vol, tiny );
      const double stiff = delT*sumGg[g]/mg + delT*sumGs[i][sc]/ms;
      const double dampT = 1.0/( 1.0 + stiff );
      const double dampN = 1.0/( 1.0 + stiff*4.0/3.0 );
      const Vector J     = ut*( Gw*delT*dampT ) + un*( Gw*delT*dampN*4.0/3.0 );
      if( inW0( g ) ){
        gasMom[g] -= J;
        if( gasHeat ){
          ( *gasHeat )[g] += Dot( J, rel ) - 0.5*J.length2()*( 1.0/mg + 1.0/ms );
        }
      }
      if( inW0( sc ) ){
        solidMom[i][sc] += J;
      }
    });
  }
}

/* _____________________________________________________________________
 Task:  computeLagrangianSpecificVolume--
 purpose:  Compute the larganginan specific volume  mass * spec_vol
 Copied from ICE::computeLagrangianSpecificVolume
_____________________________________________________________________  */
void SPICE::computeLagrangianSpecificVolume(const ProcessorGroup  *,
                                          const PatchSubset     * patches,
                                          const MaterialSubset  * /*matls*/,
                                          DataWarehouse         * old_dw,
                                          DataWarehouse         * new_dw)
{
  const Level* level = getLevel(patches);

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);

    printTask(patches, patch, m_spice_tasks, "SPICE::computeLagrangianSpecificVolume" );

    delt_vartype delT;
    old_dw->get(delT, lb->delTLabel, level);

    unsigned int numALLMatls = m_materialManager->getNumMatls();
    Vector  dx = patch->dCell();
    const double traceVolFrac = 1.0e-3;     // as in FSPICE EqPress, LODI2.cc, gasCombustion
    double vol = dx.x()*dx.y()*dx.z();

    std::vector<constCCVariable<double> > Tdot(numALLMatls);
    std::vector<constCCVariable<double> > vol_frac(numALLMatls);
    std::vector<constCCVariable<double> > Temp_CC(numALLMatls);
    std::vector<CCVariable<double> > alpha(numALLMatls);

    constCCVariable<double> rho_CC;
    constCCVariable<double> f_theta;
    constCCVariable<double> sp_vol_CC;
    constCCVariable<double> cv;
    constCCVariable<double> delP;
    constCCVariable<double> P;
    constCCVariable<double> TMV_CC;
    CCVariable<double> sum_therm_exp;
    vector<double> if_mpm_matl_ignore(numALLMatls);

    new_dw->allocateTemporary(sum_therm_exp,patch);
    new_dw->get( delP, lb->delP_DilatateLabel, 0,patch,m_gn,0 );
    new_dw->get( P,    lb->press_CCLabel,      0,patch,m_gn,0 );
    sum_therm_exp.initialize(0.);

    if(d_ice->d_with_mpm){
      new_dw->get( TMV_CC, lb->TMV_CCLabel, 0,patch,m_gn,0 );
    }
    else {
      CCVariable<double>  TMV_create;
      new_dw->allocateTemporary(TMV_create,  patch);
      TMV_create.initialize(vol);
      TMV_CC = TMV_create; // reference created data
    }

    for(unsigned int m = 0; m < numALLMatls; m++) {
      Material* matl = m_materialManager->getMaterial( m );
      MPMMaterial* mpm_matl = dynamic_cast<MPMMaterial*>(matl);
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
      int indx = matl->getDWIndex();

      new_dw->get( Tdot[m],    lb->Tdot_CCLabel,    indx,patch,m_gn,0 );
      new_dw->get( vol_frac[m],lb->vol_frac_CCLabel,indx,patch,m_gac,1 );
      new_dw->allocateTemporary(alpha[m],patch);

      if (ice_matl) {
        old_dw->get( Temp_CC[m], lb->temp_CCLabel,  indx,patch,m_gn,0 );
      }
      if (mpm_matl) {
        new_dw->get( Temp_CC[m],lb->temp_CCLabel,   indx,patch,m_gn,0 );
      }
    }

    //__________________________________
    // Sum of thermal expansion
    // ignore contributions from mpm_matls
    // UNTIL we have temperature dependent EOS's for the solids
    for(unsigned int m = 0; m < numALLMatls; m++) {
      Material* matl = m_materialManager->getMaterial( m );
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
      int indx = matl->getDWIndex();

      if (ice_matl) {
       if_mpm_matl_ignore[m]=1.0;
       new_dw->get( sp_vol_CC, lb->sp_vol_CCLabel,    indx,patch,m_gn,0 );
       new_dw->get( cv,        lb->specific_heatLabel,indx,patch,m_gn,0 );

       for(CellIterator iter=patch->getExtraCellIterator();!iter.done();iter++){
          IntVector c = *iter;
          alpha[m][c]=
            ice_matl->getEOS()->getAlpha(Temp_CC[m][c], sp_vol_CC[c], P[c], cv[c]);
          sum_therm_exp[c] += vol_frac[m][c] * alpha[m][c] * Tdot[m][c];
        }
      }
      else {
        if_mpm_matl_ignore[m]=0.0;
        alpha[m].initialize(0.0);
      }
    }

    //__________________________________
    for(unsigned int m = 0; m < numALLMatls; m++) {
      Material* matl = m_materialManager->getMaterial( m );
      int indx = matl->getDWIndex();

      CCVariable<double> sp_vol_L;
      CCVariable<double> sp_vol_src;
      constCCVariable<double> kappa;

      new_dw->allocateAndPut(sp_vol_L,  lb->sp_vol_L_CCLabel,   indx,patch);
      new_dw->allocateAndPut(sp_vol_src,lb->sp_vol_src_CCLabel, indx,patch);

      sp_vol_src.initialize(0.);

      double tiny_rho = 1.e-12;
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);

      if (ice_matl) {
        tiny_rho = ice_matl->getTinyRho();
      }

      new_dw->get( sp_vol_CC,  lb->sp_vol_CCLabel,     indx,patch,m_gn,0 );
      new_dw->get( rho_CC,     lb->rho_CCLabel,        indx,patch,m_gn,0 );
      new_dw->get( f_theta,    lb->f_theta_CCLabel,    indx,patch,m_gn,0 );
      new_dw->get( kappa,      lb->compressibilityLabel,indx,patch,m_gn,0 );

      //__________________________________
      //  compute sp_vol_L * mass
      for(CellIterator iter=patch->getExtraCellIterator();!iter.done();iter++){
        IntVector c = *iter;
        sp_vol_L[c] = (rho_CC[c] * vol)*sp_vol_CC[c];
      }

      //__________________________________
      //   Contributions from models
      constCCVariable<double> Modelsp_vol_src;
      if(d_ice->d_models.size() > 0){
        new_dw->get( Modelsp_vol_src, lb->modelVol_srcLabel, indx, patch,m_gn,0 );

        for(CellIterator iter=patch->getCellIterator(); !iter.done();iter++) {
         IntVector c = *iter;
         sp_vol_L[c] += Modelsp_vol_src[c];
        }
      }

      //__________________________________
      //  add the sources to sp_vol_L
      for(CellIterator iter=patch->getCellIterator();!iter.done();iter++){
        IntVector c = *iter;
        //__________________________________
        //  term1: compression, this matl's f_theta share of the cell's volume change (vol)
        //  term2: thermal expansion of the matl's own volume (vol_frac*TMV)
        double term1 = -vol_frac[m][c] * kappa[c] * vol * delP[c];
        double term2 = delT * TMV_CC[c] *
                             (vol_frac[m][c] * alpha[m][c] * Tdot[m][c] -
                                               f_theta[c] * sum_therm_exp[c]);

        // This is actually mass * sp_vol
        double src    = term1 + if_mpm_matl_ignore[m] * term2;
        //  FSPICE: trace gas in a solid cell takes a loss implicitly, never below zero
        if( ice_matl && d_ice->d_with_mpm && d_cutRedistribute && vol_frac[m][c] < 10.0*traceVolFrac &&
            src < 0.0 && sp_vol_L[c] > 0.0 ){
          src *= sp_vol_L[c]/( sp_vol_L[c] - src );
        }
        sp_vol_L[c]  += src;
        sp_vol_src[c] = src/(rho_CC[c] * vol);
      }

      if(d_ice->d_clampSpecificVolume){
        for(CellIterator iter=patch->getCellIterator();!iter.done();iter++){
          IntVector c = *iter;
/*`==========TESTING==========*/
          sp_vol_L[c] = max(sp_vol_L[c], tiny_rho * vol * sp_vol_CC[c]);
/*==========TESTING==========`*/
        }
      }

      //__________________________________
      // Apply boundary conditions
      setSpecificVolBC(sp_vol_L, "SpecificVol", true ,rho_CC,vol_frac[m],
                       patch,m_materialManager, indx);


      //____ B U L L E T   P R O O F I N G----
      // ignore BP if recompute time step has already been requested
      //  Only the gas: nothing reads a solid's sp_vol_L
      IntVector neg_cell;
      bool rts = new_dw->recomputeTimeStep();

      if (ice_matl && !areAllValuesPositive(sp_vol_L, neg_cell) && !rts) {
        cout << "\nICE:WARNING......Negative specific Volume"<< endl;
        cout << "cell              "<< neg_cell << " level " <<  level->getIndex() << endl;
        cout << "matl              "<< indx << endl;
        cout << "sum_thermal_exp   "<< sum_therm_exp[neg_cell] << endl;
        cout << "sp_vol_src        "<< sp_vol_src[neg_cell] << endl;
        cout << "mass sp_vol_L     "<< sp_vol_L[neg_cell] << endl;
        cout << "mass sp_vol_L_old "
             << (rho_CC[neg_cell]*vol*sp_vol_CC[neg_cell]) << endl;
        cout << "-----------------------------------"<<endl;
//        ostringstream warn;
//        int L = level->getIndex();
//        warn<<"ERROR ICE:("<<L<<"):computeLagrangianSpecificVolumeRF, mat "<<indx
//            << " cell " <<neg_cell << " sp_vol_L is negative\n";
//        throw InvalidValue(warn.str(), __FILE__, __LINE__);

        new_dw->put( bool_or_vartype(true), VarLabel::find(abortTimeStep_name));
        new_dw->put( bool_or_vartype(true), VarLabel::find(recomputeTimeStep_name));
      }
    }  // end numALLMatl loop
  }  // patch loop

}


/* _____________________________________________________________________
 Task:      advectAndAdvanceInTime--
 Purpose:
         This task calculates the The cell-centered, time n+1, mass, momentum
         internal energy, sp_vol
 Copied from ICE::advectAndAdvanceInTime
_____________________________________________________________________  */
void SPICE::advectAndAdvanceInTime(const ProcessorGroup * /*pg*/,
                                 const PatchSubset    * patches,
                                 const MaterialSubset * /*matls*/,
                                 DataWarehouse        * old_dw,
                                 DataWarehouse        * new_dw)
{
  const Level* level = getLevel(patches);

  // the advection calculations care about the position of the old dw subcycle
  double AMR_subCycleProgressVar = getSubCycleProgress(old_dw);

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);

    ostringstream msg;
    msg << "SPICE::advectAndAdvanceInTime: progressVar " << AMR_subCycleProgressVar;
    printTask(patches, patch, m_spice_tasks, msg.str() );

    delt_vartype delT;
    old_dw->get( delT, lb->delTLabel, level );

    Advector* advector = d_ice->d_advector->clone(new_dw,patch,isRegridTimeStep());

    CCVariable<double>  q_advected;
    CCVariable<Vector>  qV_advected;
    new_dw->allocateTemporary( q_advected,   patch );
    new_dw->allocateTemporary( qV_advected,  patch );

    unsigned int numMatls = m_materialManager->getNumMatls( "ICE" );

    Vector dx  = patch->dCell();
    double vol = dx.x() * dx.y() * dx.z();

    for (unsigned int m = 0; m < numMatls; m++ ) {
      ICEMaterial* ice_matl = (ICEMaterial*) m_materialManager->getMaterial( "ICE",  m );
      int indx = ice_matl->getDWIndex();

      CCVariable<double> mass_adv;
      CCVariable<double> int_eng_adv;
      CCVariable<double> sp_vol_adv;
      CCVariable<Vector> mom_adv;

      constCCVariable<double> int_eng_L_ME;
      constCCVariable<double> mass_L,sp_vol_L;
      constCCVariable<Vector> mom_L_ME;
      constSFCXVariable<double > uvel_FC;
      constSFCYVariable<double > vvel_FC;
      constSFCZVariable<double > wvel_FC;

      new_dw->get( uvel_FC,     lb->uvel_FCMELabel,   indx,patch,m_gac,2 );
      new_dw->get( vvel_FC,     lb->vvel_FCMELabel,   indx,patch,m_gac,2 );
      new_dw->get( wvel_FC,     lb->wvel_FCMELabel,   indx,patch,m_gac,2 );

      const int nFit = cutWallFitOn() ? 3 : 2;        // see scheduleAdvectAndAdvanceInTime
      new_dw->get( mass_L,      lb->mass_L_CCLabel,   indx,patch,m_gac,nFit );
      new_dw->get( mom_L_ME,    lb->mom_L_ME_CCLabel, indx,patch,m_gac,nFit );
      new_dw->get( sp_vol_L,    lb->sp_vol_L_CCLabel, indx,patch,m_gac,2 );
      new_dw->get( int_eng_L_ME,lb->eng_L_ME_CCLabel, indx,patch,m_gac,nFit );

      constSFCXVariable<double> ktPhiOwnX, ktPhiNeiX;
      constSFCYVariable<double> ktPhiOwnY, ktPhiNeiY;
      constSFCZVariable<double> ktPhiOwnZ, ktPhiNeiZ;
      if( d_useCentralUpwind ){
        new_dw->get( ktPhiOwnX, Slb->ktPhiOwn_FCXLabel, indx,patch,m_gac,2 );
        new_dw->get( ktPhiOwnY, Slb->ktPhiOwn_FCYLabel, indx,patch,m_gac,2 );
        new_dw->get( ktPhiOwnZ, Slb->ktPhiOwn_FCZLabel, indx,patch,m_gac,2 );
        new_dw->get( ktPhiNeiX, Slb->ktPhiNei_FCXLabel, indx,patch,m_gac,2 );
        new_dw->get( ktPhiNeiY, Slb->ktPhiNei_FCYLabel, indx,patch,m_gac,2 );
        new_dw->get( ktPhiNeiZ, Slb->ktPhiNei_FCZLabel, indx,patch,m_gac,2 );
      }
      constSFCXVariable<double> gasFracX;
      constSFCYVariable<double> gasFracY;
      constSFCZVariable<double> gasFracZ;
      constSFCXVariable<double> reconX;
      constSFCYVariable<double> reconY;
      constSFCZVariable<double> reconZ;
      constCCVariable<double>   solidFracP;
      constSFCXVariable<double> mergeX;
      constSFCYVariable<double> mergeY;
      constSFCZVariable<double> mergeZ;
      if( d_ktInterfaceDA ){
        new_dw->get( gasFracX, Slb->gasFaceFrac_FCXLabel, indx,patch,m_gac,2 );
        new_dw->get( gasFracY, Slb->gasFaceFrac_FCYLabel, indx,patch,m_gac,2 );
        new_dw->get( gasFracZ, Slb->gasFaceFrac_FCZLabel, indx,patch,m_gac,2 );
        new_dw->get( reconX,   Slb->daReconFace_FCXLabel, indx,patch,m_gac,2 );
        new_dw->get( reconY,   Slb->daReconFace_FCYLabel, indx,patch,m_gac,2 );
        new_dw->get( reconZ,   Slb->daReconFace_FCZLabel, indx,patch,m_gac,2 );
        new_dw->get( solidFracP, Slb->solidVolFracP_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( mergeX,   Slb->daMergeFace_FCXLabel, indx,patch,m_gac,2 );
        new_dw->get( mergeY,   Slb->daMergeFace_FCYLabel, indx,patch,m_gac,2 );
        new_dw->get( mergeZ,   Slb->daMergeFace_FCZLabel, indx,patch,m_gac,2 );
      }

      //__________________________________
      //  FSPICE: merge a small cut cell S with its targets T (Hu et al., J. Comput. Phys. 219,
      //  2006).  Momentum, total energy, sp_vol and transported scalars:
      //      dQ_S = -dQ_T = w mu (q_T - q_S),   mu = m_S m_T/(m_S + m_T)
      //  w: the small cell's open-area share toward T (daMergeFace)
      const IntVector unitV[3] = { IntVector(1,0,0), IntVector(0,1,0), IntVector(0,0,1) };
      const double tinyMass = 1.0e-100;
      auto mergeW = [&]( int k, const IntVector & f ) -> double {
        return ( k == 0 ) ? mergeX[f] : ( k == 1 ) ? mergeY[f] : mergeZ[f];
      };
      //  a target's total pull from its small neighbours, capped at 1
      auto targetCap = [&]( const IntVector & T ) -> double {
        double pull = 0.0;
        for( int k = 0; k < 3; k++ ){
          const double wLo = mergeW( k, T );                 // > 0: T - unit is small
          const double wHi = mergeW( k, T + unitV[k] );      // < 0: T + unit is small
          if( wLo > 0.0 ){
            const IntVector S = T - unitV[k];
            pull += wLo*mass_L[S]/std::max( mass_L[S] + mass_L[T], tinyMass );
          }
          if( wHi < 0.0 ){
            const IntVector S = T + unitV[k];
            pull += -wHi*mass_L[S]/std::max( mass_L[S] + mass_L[T], tinyMass );
          }
        }
        return ( pull > 1.0 ) ? 1.0/pull : 1.0;
      };
      //  qAdvected += the exchange of the extensive quantity qL
      auto mergeSmallCells = [&]( auto & qAdvected, const auto & qL ){
        if( !d_ktInterfaceDA ){
          return;
        }
        for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
          const IntVector c = *iter;
          for( int k = 0; k < 3; k++ ){
            for( int side = 0; side < 2; side++ ){
              const IntVector f = ( side == 0 ) ? c : c + unitV[k];
              const double w = mergeW( k, f );
              if( w == 0.0 ){
                continue;
              }
              const IntVector lo = f - unitV[k];
              const IntVector S  = ( w > 0.0 ) ? lo : f;
              const IntVector T  = ( w > 0.0 ) ? f  : lo;
              const double mS = mass_L[S];
              const double mT = mass_L[T];
              if( !( mS > 0.0 && mT > 0.0 ) ){
                continue;
              }
              const double coef = std::fabs( w )*( mS*mT/( mS + mT ) )*targetCap( T );
              const auto dQ = ( qL[T]*( 1.0/mT ) - qL[S]*( 1.0/mS ) )*coef;   // into S
              if( c == S ){
                qAdvected[c] += dQ;
              } else {
                qAdvected[c] -= dQ;
              }
            }
          }
        }
      };

      new_dw->allocateAndPut( mass_adv,    lb->mass_advLabel,   indx,patch );
      new_dw->allocateAndPut( mom_adv,     lb->mom_advLabel,    indx,patch );
      new_dw->allocateAndPut( int_eng_adv, lb->eng_advLabel,    indx,patch );
      new_dw->allocateAndPut( sp_vol_adv,  lb->sp_vol_advLabel, indx,patch );

      mass_adv.initialize(0.0);
      mom_adv.initialize(Vector(0.0,0.0,0.0));
      int_eng_adv.initialize(0.0);
      sp_vol_adv.initialize(0.0);
      q_advected.initialize(0.0);
      qV_advected.initialize(Vector(0.0,0.0,0.0));

      //__________________________________
      // common variables that get passed into the advection operators
      advectVarBasket* varBasket = scinew advectVarBasket();
      varBasket->new_dw = new_dw;
      varBasket->old_dw = old_dw;
      varBasket->indx   = indx;
      varBasket->patch  = patch;
      varBasket->level  = level;
      varBasket->lb     = lb;
      varBasket->doRefluxing = d_ice->d_doRefluxing;
      varBasket->useCompatibleFluxes = d_ice->d_useCompatibleFluxes;
      varBasket->AMR_subCycleProgressVar = AMR_subCycleProgressVar;

      //  KT fluxes, set before any advect call
      if( d_useCentralUpwind ){
        CentralUpwindAdvector* ktAdvector = dynamic_cast<CentralUpwindAdvector*>( advector );
        if( !ktAdvector ){
          throw InternalError( "SPICE::advectAndAdvanceInTime: CentralUpwind is on but "
                               "the advector is not a CentralUpwindAdvector", __FILE__, __LINE__ );
        }

        const SFCXVariable<double>& phiOwnXRef = ktPhiOwnX;
        const SFCYVariable<double>& phiOwnYRef = ktPhiOwnY;
        const SFCZVariable<double>& phiOwnZRef = ktPhiOwnZ;
        const SFCXVariable<double>& phiNeiXRef = ktPhiNeiX;
        const SFCYVariable<double>& phiNeiYRef = ktPhiNeiY;
        const SFCZVariable<double>& phiNeiZRef = ktPhiNeiZ;

        ktAdvector->setCentralFluxes( &phiOwnXRef, &phiOwnYRef, &phiOwnZRef,
                                      &phiNeiXRef, &phiNeiYRef, &phiNeiZRef );

        //  FSPICE: faces that carry the donor's value, and the wall-side stencil
        if( d_ktInterfaceDA ){
          const SFCXVariable<double>& gasFracXRef = gasFracX;
          const SFCYVariable<double>& gasFracYRef = gasFracY;
          const SFCZVariable<double>& gasFracZRef = gasFracZ;
          ktAdvector->setInterfaceFaces( &gasFracXRef, &gasFracYRef, &gasFracZRef );
          const SFCXVariable<double>& reconXRef = reconX;
          const SFCYVariable<double>& reconYRef = reconY;
          const SFCZVariable<double>& reconZRef = reconZ;
          const CCVariable<double>&   solidRef  = solidFracP;
          ktAdvector->setWallStencil( &reconXRef, &reconYRef, &reconZRef, &solidRef );
        }
      }

      //__________________________________
      //   Advection preprocessing
      bool bulletProof_test=true;
      advector->inFluxOutFluxVolume(uvel_FC, vvel_FC, wvel_FC, delT, patch,indx,
                                    bulletProof_test, new_dw, varBasket);

      //__________________________________
      //  FSPICE: wall fit of velocity, internal energy and specific volume
      CentralUpwindAdvector* fitAdvector = cutWallFitOn() ? dynamic_cast<CentralUpwindAdvector*>( advector ) : nullptr;
      constCCVariable<double> fitSolid, fitGas, wallPlane, heatWall, spVolWall;
      constCCVariable<Vector> fitCentroid, wallN, wallVel;
      constSFCXVariable<Vector> faceCenX;
      constSFCYVariable<Vector> faceCenY;
      constSFCZVariable<Vector> faceCenZ;
      const double traceVolFrac = 1.0e-3;     // as in LODI2.cc, gasCombustion, FSPICE EqPress
      IntVector fitLo, fitHi;
      level->findInteriorCellIndexRange( fitLo, fitHi );
      const CutWallFit fit{ fitSolid, fitGas, fitCentroid, wallN, wallPlane, dx, 10.0*traceVolFrac, fitLo, fitHi, level->getPeriodicBoundaries() };
      if( fitAdvector ){
        new_dw->get( fitSolid, Slb->solidVolFracP_CCLabel, indx,patch,m_gac,nFit );
        new_dw->get( fitGas, lb->vol_frac_CCLabel, indx,patch,m_gac,nFit );
        new_dw->get( fitCentroid, Slb->gasCentroid_CCLabel, indx,patch,m_gac,nFit );
        new_dw->get( wallN, Slb->cutWallNormal_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( wallPlane, Slb->cutWallPlane_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( wallVel, Slb->cutWallVel_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( heatWall, Slb->cutWallHeat_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( spVolWall, Slb->cutWallSpVol_CCLabel, indx,patch,m_gac,2 );
        new_dw->get( faceCenX, Slb->gasFaceCentroid_FCXLabel, indx,patch,m_gac,2 );
        new_dw->get( faceCenY, Slb->gasFaceCentroid_FCYLabel, indx,patch,m_gac,2 );
        new_dw->get( faceCenZ, Slb->gasFaceCentroid_FCZLabel, indx,patch,m_gac,2 );
        const CCVariable<Vector> & velAtWall  = wallVel;
        const CCVariable<double> & heatAtWall = heatWall;
        fitAdvector->setWallFit( &fit, &faceCenX, &faceCenY, &faceCenZ, int_eng_L_ME, mom_L_ME, mass_L,
                                 &velAtWall, &heatAtWall, new_dw, patch );
      }

      //__________________________________
      // mass
      advector->advectMass(mass_L, q_advected,  varBasket);

      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++) {
        IntVector c = *iter;
        mass_adv[c]  = (mass_L[c] + q_advected[c]);
      }

      //__________________________________
      // momentum
      varBasket->is_Q_massSpecific   = true;
      varBasket->desc = "mom";
      if( fitAdvector ){
        fitAdvector->setFitQuantity( CentralUpwindAdvector::FitQuantity::velocity );
      }
      advector->advectQ(mom_L_ME,mass_L,qV_advected, varBasket);
      mergeSmallCells( qV_advected, mom_L_ME );

      for(CellIterator iter = patch->getCellIterator(); !iter.done();  iter++){
        IntVector c = *iter;
        mom_adv[c] = (mom_L_ME[c] + qV_advected[c]) ;
      }

      //__________________________________
      // internal energy
      //  Advect total energy and recover the internal energy from the advected momentum:
      //      int_eng_adv = E_adv - |mom_adv|^2/(2 mass_adv)
      //  The kinetic energy lost by the momentum advection becomes heat.
      {
        CCVariable<double> E_L;
        new_dw->allocateTemporary( E_L, patch, m_gac, 2 );

        //  floor the mass as in computeLagrangianValues
        double minMass = ice_matl->getTinyRho() * vol;

        int NGC = 2;  // number of ghostCells
        for(CellIterator iter = patch->getExtraCellIterator(NGC); !iter.done(); iter++){
          IntVector c = *iter;
          E_L[c] = int_eng_L_ME[c] + 0.5 * mom_L_ME[c].length2()/std::max( mass_L[c], minMass );
        }

        varBasket->is_Q_massSpecific = true;
        varBasket->desc = "int_eng";
        if( fitAdvector ){
          fitAdvector->setFitQuantity( CentralUpwindAdvector::FitQuantity::totalEnergy );
        }
        advector->advectQ( E_L, mass_L, q_advected, varBasket );
        mergeSmallCells( q_advected, E_L );

        for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
          IntVector c = *iter;
          double KE_fromMom = 0.5 * mom_adv[c].length2()/std::max( mass_adv[c], minMass );
          int_eng_adv[c] = E_L[c] + q_advected[c] - KE_fromMom;
        }
      }

      //__________________________________
      // sp_vol[m] * mass
      varBasket->is_Q_massSpecific = true;
      varBasket->desc = "sp_vol";
      if( fitAdvector ){
        const CCVariable<double> & spVolAtWall = spVolWall;
        fitAdvector->setFitQuantity( CentralUpwindAdvector::FitQuantity::scalar, &spVolAtWall );
      }
      advector->advectQ(sp_vol_L,mass_L, q_advected, varBasket);
      if( fitAdvector ){
        fitAdvector->setFitQuantity( CentralUpwindAdvector::FitQuantity::none );   // species
      }
      mergeSmallCells( q_advected, sp_vol_L );

      for(CellIterator iter = patch->getCellIterator(); !iter.done();  iter++){
        IntVector c = *iter;
        sp_vol_adv[c] = (sp_vol_L[c] + q_advected[c]) ;
      }

      //__________________________________
      //  advected change, for redistributeCutCells
      if( d_cutRedistribute ){
        CCVariable<double> dM, dE, dV;
        CCVariable<Vector> dP;
        new_dw->allocateAndPut( dM, Slb->cutDeltaMass_CCLabel,  indx, patch );
        new_dw->allocateAndPut( dP, Slb->cutDeltaMom_CCLabel,   indx, patch );
        new_dw->allocateAndPut( dE, Slb->cutDeltaEng_CCLabel,   indx, patch );
        new_dw->allocateAndPut( dV, Slb->cutDeltaSpVol_CCLabel, indx, patch );
        dM.initialize( 0.0 );
        dP.initialize( Vector( 0.0, 0.0, 0.0 ) );
        dE.initialize( 0.0 );
        dV.initialize( 0.0 );
        const double minMass = ice_matl->getTinyRho()*vol;
        for(CellIterator iter = patch->getCellIterator(); !iter.done();  iter++){
          const IntVector c = *iter;
          const double E_L   = int_eng_L_ME[c] + 0.5*mom_L_ME[c].length2()/std::max( mass_L[c], minMass );
          const double E_adv = int_eng_adv[c]  + 0.5*mom_adv[c].length2()/std::max( mass_adv[c], minMass );
          dM[c] = mass_adv[c]   - mass_L[c];
          dP[c] = mom_adv[c]    - mom_L_ME[c];
          dE[c] = E_adv         - E_L;
          dV[c] = sp_vol_adv[c] - sp_vol_L[c];
        }
      }


      //__________________________________
      // Model with transported variables.
      if( CentralUpwindAdvector* ktAdvector = dynamic_cast<CentralUpwindAdvector*>( advector ) ){
        ktAdvector->setKeepSpeciesInRange( true );
      }
      int cutIdx = 0;
      if(d_ice->d_models.size()){
        for(vector<ModelInterface*>::iterator m_iter  = d_ice->d_models.begin();
                                              m_iter != d_ice->d_models.end(); m_iter++){
          FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( *m_iter );

          if( fb_model && fb_model->d_transVars.size() ){
            vector<TransportedVariable*>::iterator t_iter;

            for(t_iter  = fb_model->d_transVars.begin();
                t_iter != fb_model->d_transVars.end(); t_iter++){

              TransportedVariable* tvar = *t_iter;

              if(tvar->matls->contains(indx)){
                string Labelname = tvar->var->getName();

                CCVariable<double>      q_adv;
                constCCVariable<double> q_L_CC;

                new_dw->allocateAndPut(q_adv, tvar->var_adv,        indx, patch);
                new_dw->get(           q_L_CC,tvar->var_Lagrangian, indx, patch, m_gac, 2);

                q_adv.initialize(d_ice->d_EVIL_NUM);

                varBasket->desc = Labelname;
                varBasket->is_Q_massSpecific = true;

                advector->advectQ( q_L_CC, mass_L, q_advected, varBasket );
                mergeSmallCells( q_advected, q_L_CC );

                for(CellIterator iter = patch->getCellIterator(); !iter.done();  iter++){
                  IntVector c = *iter;
                  q_adv[c] = (q_L_CC[c] + q_advected[c]) ;
                }
                if( d_cutRedistribute ){                 // advected change
                  CCVariable<double> dQ;
                  new_dw->allocateAndPut( dQ, d_cutDeltaTvarLabels.at( cutIdx ), indx, patch );
                  dQ.initialize( 0.0 );
                  for(CellIterator iter = patch->getCellIterator(); !iter.done();  iter++){
                    const IntVector c = *iter;
                    dQ[c] = q_adv[c] - q_L_CC[c];
                  }
                }
              }
              cutIdx++;
            }
          }
        }
      }

      if( CentralUpwindAdvector* ktAdvector = dynamic_cast<CentralUpwindAdvector*>( advector ) ){
        ktAdvector->setKeepSpeciesInRange( false );
      }
      delete varBasket;
    }  // ice_matls loop
    delete advector;
  }  // patch loop
}
/* _____________________________________________________________________
 Task:      SPICE::redistributeCutCells
 Purpose:   FSPICE: hybrid conservative / nonconservative update of the cut cells
            with redistribution (Colella, Graves, Keen & Modiano, J. Comput. Phys. 211,
            2006, eqs. 11-16).

            A cut cell of room kappa keeps  kappa D^C + (1 - kappa) D^NC  of its change dX and
            gives up
            delta = (1 - kappa)( dX - kappa V D^NC )
            to its neighbours, weighted by their mass.  Conserves mass, momentum, total energy,
            sp_vol*mass and the transported scalars.

            D is that relaxation, M an exchange of equal gas volumes.  The cell takes the
            largest share of D that keeps every cell it touches within the gas states around
            it, and M for the rest.

            See "Redistribution" in SPICE/CLAUDE.md
_____________________________________________________________________  */
void SPICE::scheduleRedistributeCutCells( SchedulerP           & sched,
                                          const PatchSet       * patches,
                                          const MaterialSubset * ice_mss,
                                          const MaterialSubset * mpm_mss,
                                          const MaterialSet    * ice_matls )
{
  if( !d_cutRedistribute ){
    return;
  }
  printSchedule( patches, m_spice_tasks, " SPICE::scheduleRedistributeCutCells" );
  Task* t = scinew Task( "SPICE::redistributeCutCells", this, &SPICE::redistributeCutCells );
  const int ng = m_nRedistGhost;
  t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel,  m_gac, ng );
  t->requiresVar( Task::NewDW, Slb->solidVolFracNext_CCLabel, m_gac, ng );
  t->requiresVar( Task::NewDW, Slb->cutRoomNext_CCLabel,    m_gac, ng );   // computeCentralFluxes' classes
  t->requiresVar( Task::NewDW, Slb->cutRedistClass_CCLabel, m_gac, ng );
  t->requiresVar( Task::NewDW, Slb->cutOpenFaces_CCLabel,   m_gac, ng );
  t->requiresVar( Task::NewDW, Slb->sliverOut_CCLabel,      m_gac, ng );
  t->requiresVar( Task::NewDW, lb->speedSound_CCLabel,      m_gac, ng );
  t->requiresVar( Task::NewDW, Slb->cutDeltaMass_CCLabel,   m_gac, ng );
  t->requiresVar( Task::NewDW, Slb->cutDeltaMom_CCLabel,    m_gac, ng );
  t->requiresVar( Task::NewDW, Slb->cutDeltaEng_CCLabel,    m_gac, ng );
  t->requiresVar( Task::NewDW, Slb->cutDeltaSpVol_CCLabel,  m_gac, ng );
  t->requiresVar( Task::NewDW, lb->mass_L_CCLabel,          m_gac, ng );
  t->requiresVar( Task::NewDW, lb->mom_L_ME_CCLabel,        m_gac, ng );
  t->requiresVar( Task::NewDW, lb->eng_L_ME_CCLabel,        m_gac, ng );
  t->requiresVar( Task::NewDW, lb->sp_vol_L_CCLabel,        m_gac, ng );
  t->requiresVar( Task::NewDW, lb->mom_source_CCLabel,      m_gac, ng );   // the step's sources
  t->requiresVar( Task::NewDW, lb->int_eng_source_CCLabel,  m_gac, ng );
  t->requiresVar( Task::NewDW, Slb->cutDeferredMom_CCLabel, m_gac, ng );
  t->requiresVar( Task::NewDW, Slb->cutDeferredHeat_CCLabel, m_gac, ng );
  if( !d_ice->d_models.empty() ){
    t->requiresVar( Task::NewDW, lb->modelEng_srcLabel,     m_gac, ng );
    t->requiresVar( Task::NewDW, lb->modelMass_srcLabel,    m_gac, ng );
    t->requiresVar( Task::NewDW, lb->modelMom_srcLabel,     m_gac, ng );
  }
  t->modifiesVar( lb->mass_advLabel );
  t->modifiesVar( lb->mom_advLabel );
  t->modifiesVar( lb->eng_advLabel );
  t->modifiesVar( lb->sp_vol_advLabel );
  int idx = 0;
  for( auto& model : d_ice->d_models ){
    FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
    if( fb_model ){
      for( auto& tvar : fb_model->d_transVars ){
        t->requiresVar( Task::NewDW, d_cutDeltaTvarLabels.at( idx++ ), tvar->matls, m_gac, ng );
        t->requiresVar( Task::NewDW, tvar->var_Lagrangian, tvar->matls, m_gac, ng );
        if( tvar->src ){
          t->requiresVar( Task::NewDW, tvar->src, tvar->matls, m_gac, ng );
        }
        t->modifiesVar( tvar->var_adv, tvar->matls );
      }
    }
  }
  sched->addTask( t, patches, ice_matls );
}

void SPICE::redistributeCutCells( const ProcessorGroup *,
                                  const PatchSubset    * patches,
                                  const MaterialSubset * /*matls*/,
                                  DataWarehouse        * /*old_dw*/,
                                  DataWarehouse        * new_dw )
{
  const Level* level = getLevel( patches );
  IntVector loI, hiI;
  level->findInteriorCellIndexRange( loI, hiI );
  const IntVector periodic = level->getPeriodicBoundaries();

  for( int p = 0; p < patches->size(); p++ ){
    const Patch* patch = patches->get( p );
    printTask( patches, patch, m_spice_tasks, "SPICE::redistributeCutCells" );
    const Vector dx  = patch->dCell();
    const double vol = dx.x()*dx.y()*dx.z();

    auto interiorCell = [&]( const IntVector & c ) -> bool {
      for( int k = 0; k < 3; k++ ){
        if( periodic[k] == 0 && ( c[k] < loI[k] || c[k] >= hiI[k] ) ){
          return false;
        }
      }
      return true;
    };

    for( unsigned int m = 0; m < m_materialManager->getNumMatls( "ICE" ); m++ ){
      ICEMaterial* ice_matl = (ICEMaterial*) m_materialManager->getMaterial( "ICE", m );
      const int indx       = ice_matl->getDWIndex();
      const double minMass = ice_matl->getTinyRho()*vol;
      const int    ng      = m_nRedistGhost;

      constCCVariable<double> s, sNext, roomNext, cls;
      new_dw->get( s,        Slb->solidVolFracP_CCLabel,  indx, patch, m_gac, ng );
      new_dw->get( sNext,    Slb->solidVolFracNext_CCLabel, indx, patch, m_gac, ng );
      new_dw->get( roomNext, Slb->cutRoomNext_CCLabel,    indx, patch, m_gac, ng );
      new_dw->get( cls,      Slb->cutRedistClass_CCLabel, indx, patch, m_gac, ng );
      constCCVariable<double> soundSpeed;
      new_dw->get( soundSpeed, lb->speedSound_CCLabel,  indx, patch, m_gac, ng );
      constCCVariable<Matrix3> sliverOut;
      new_dw->get( sliverOut, Slb->sliverOut_CCLabel,     indx, patch, m_gac, ng );

      //__________________________________
      //  the window: the patch and its ghost layers, cells numbered 0 .. nCell-1.
      //  ring(c): how many layers outside the patch c lies
      const IntVector pLo = patch->getCellLowIndex();
      const IntVector pHi = patch->getCellHighIndex();
      const IntVector wLo = cls.getLowIndex();
      const IntVector wHi = cls.getHighIndex();
      const IntVector wN  = wHi - wLo;
      const int nCell = wN.x()*wN.y()*wN.z();
      auto id = [&]( const IntVector & c ) -> int {
        return ( c.x() - wLo.x() ) + wN.x()*( ( c.y() - wLo.y() ) + wN.y()*( c.z() - wLo.z() ) );
      };
      auto ring = [&]( const IntVector & c ) -> int {
        int r = 0;
        for( int k = 0; k < 3; k++ ){
          r = std::max( r, std::max( pLo[k] - c[k], c[k] - ( pHi[k] - 1 ) ) );
        }
        return r;
      };

      //  cells no patch fills (narrow periodic domains) are left out
      std::vector<char> filled( nCell, 0 );
      Level::selectType around;
      level->selectPatches( wLo, wHi, around );
      for( const Patch * q : around ){
        const IntVector lo = Max( wLo, q->getCellLowIndex() );
        const IntVector hi = Min( wHi, q->getCellHighIndex() );
        for( CellIterator it( lo, hi ); !it.done(); it++ ){
          filled[id( *it )] = 1;
        }
      }

      //  computeCentralFluxes' classes
      std::vector<char> member( nCell, 0 ), counted( nCell, 0 ), donor( nCell, 0 );
      std::vector<char>   emptied( nCell, 0 );         // no room left at the end of the step
      std::vector<double> gain( nCell, 0.0 );          // room beyond the predicted one
      bool anyDonor = false;
      for( CellIterator it( wLo, wHi ); !it.done(); it++ ){
        const IntVector c = *it;
        if( !interiorCell( c ) || !filled[id( c )] ){
          continue;
        }
        const int i = id( c );
        counted[i]  = ( cls[c] >= 0.25 );
        member[i]   = ( cls[c] >= 1.0 );
        donor[i]    = ( cls[c] >= 2.0 );
        if( cls[c] >= 0.5 ){
          //  too little room for real gas: the cell closes now and gives all its gas away
          double found = 1.0 - sNext[c];
          //  so does a sliver
          if( found < cutGasMin || sliverOut[c](2,0) > 0.0 ){
            found      = 0.0;
            emptied[i] = 1;
            member[i]  = 0;
            donor[i]   = 0;
          }
          gain[i] = found - roomNext[c];
        }
        anyDonor    = anyDonor || donor[i] || ( counted[i] && !member[i] ) || gain[i] != 0.0;
      }
      constCCVariable<Vector> laterP;
      constCCVariable<double> laterH;
      new_dw->get( laterP, Slb->cutDeferredMom_CCLabel,  indx, patch, m_gac, ng );
      new_dw->get( laterH, Slb->cutDeferredHeat_CCLabel, indx, patch, m_gac, ng );
      for( CellIterator it( wLo, wHi ); !it.done() && !anyDonor; it++ ){
        if( !filled[id( *it )] ){
          continue;
        }
        anyDonor = laterP[*it].length2() > 0.0 || laterH[*it] != 0.0;    // what waits must be taken
      }
      if( !anyDonor ){
        continue;                                      // no cut cell near
      }

      //__________________________________
      //  the fields, all extensive.
      //  XL: Lagrangian state,  dX: change by the advection,  src: change by the sources (part of XL)
      struct Species { TransportedVariable* tvar; const VarLabel* dLabel; };
      std::vector<Species> species;
      {
        int idx = 0;
        for( auto& model : d_ice->d_models ){
          FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
          if( !fb_model ){
            continue;
          }
          for( auto& tvar : fb_model->d_transVars ){
            const VarLabel* dLabel = d_cutDeltaTvarLabels.at( idx++ );
            if( tvar->matls->contains( indx ) ){
              species.push_back( Species{ tvar, dLabel } );
            }
          }
        }
      }
      const int fM = 0, fP = 1, fE = 4, fV = 5, fQ = 6;
      const int nS = (int)species.size();
      const int nF = fQ + nS;
      std::vector<double> XL( nCell*nF, 0.0 ), dX( nCell*nF, 0.0 ), src( nCell*nF, 0.0 );
      std::vector<double> kapN( nCell, 0.0 ), kapE( nCell, 0.0 );
      std::vector<double> shared( nCell, 0.0 );        // sharedPart
      std::vector<char>   waited( nCell, 0 );          // the cell has sources still to take ...
      std::vector<double> later( nCell*nF, 0.0 );      // ... these

      {
        constCCVariable<double> dM, dE, dV, massL, engL, spVolL, heatSrc, modelEng;
        constCCVariable<Vector> dP, momL, momSrc;
        new_dw->get( dM,      Slb->cutDeltaMass_CCLabel,   indx, patch, m_gac, ng );
        new_dw->get( dP,      Slb->cutDeltaMom_CCLabel,    indx, patch, m_gac, ng );
        new_dw->get( dE,      Slb->cutDeltaEng_CCLabel,    indx, patch, m_gac, ng );
        new_dw->get( dV,      Slb->cutDeltaSpVol_CCLabel,  indx, patch, m_gac, ng );
        new_dw->get( massL,   lb->mass_L_CCLabel,          indx, patch, m_gac, ng );
        new_dw->get( momL,    lb->mom_L_ME_CCLabel,        indx, patch, m_gac, ng );
        new_dw->get( engL,    lb->eng_L_ME_CCLabel,        indx, patch, m_gac, ng );
        new_dw->get( spVolL,  lb->sp_vol_L_CCLabel,        indx, patch, m_gac, ng );
        new_dw->get( momSrc,  lb->mom_source_CCLabel,      indx, patch, m_gac, ng );
        new_dw->get( heatSrc, lb->int_eng_source_CCLabel,  indx, patch, m_gac, ng );
        const bool models = !d_ice->d_models.empty();
        constCCVariable<double> modelMass;
        constCCVariable<Vector> modelMom;
        if( models ){
          new_dw->get( modelEng,  lb->modelEng_srcLabel,   indx, patch, m_gac, ng );
          new_dw->get( modelMass, lb->modelMass_srcLabel,  indx, patch, m_gac, ng );
          new_dw->get( modelMom,  lb->modelMom_srcLabel,   indx, patch, m_gac, ng );
        }
        for( CellIterator it( wLo, wHi ); !it.done(); it++ ){
          const IntVector c = *it;
          const int i = id( c );
          if( !counted[i] ){
            continue;
          }
          shared[i] = donor[i] ? sharedPart( roomNext[c] ) : 0.0;
          kapN[i] = 1.0 - s[c];
          kapE[i] = roomNext[c];
          double* x = &XL[i*nF];
          double* d = &dX[i*nF];
          double* q = &src[i*nF];
          const double mL = std::max( massL[c], minMass );
          x[fM] = massL[c];
          d[fM] = dM[c];
          //  mass, momentum and heat made by a model go together
          const Vector made = models ? momSrc[c] + modelMom[c] : momSrc[c];
          q[fM] = models ? modelMass[c] : 0.0;
          for( int k = 0; k < 3; k++ ){
            x[fP + k] = momL[c][k];
            d[fP + k] = dP[c][k];
            q[fP + k] = made[k];
          }
          x[fE] = engL[c] + 0.5*momL[c].length2()/mL;
          d[fE] = dE[c];
          //  energy of the step's sources: kinetic energy of the forces and all the heat
          const double before = mL/std::max( mL - q[fM], minMass );       // 1 without new gas
          q[fE] = 0.5*( momL[c].length2() - ( momL[c] - made ).length2()*before )/mL
                + heatSrc[c] + ( models ? modelEng[c] : 0.0 );
          q[fV] = q[fM]*spVolL[c]/mL;
          x[fV] = spVolL[c];
          d[fV] = dV[c];
          //  what waited: the forces, their work, and the heat
          if( laterP[c].length2() > 0.0 || laterH[c] != 0.0 ){
            waited[i] = 1;
            const Vector f = laterP[c];
            const double dEng = laterH[c] + ( Dot( momL[c], f ) + 0.5*f.length2() )/mL;
            double* l = &later[i*nF];
            for( int k = 0; k < 3; k++ ){
              l[fP + k] = f[k];
            }
            l[fE] = dEng;
            for( int k = 0; k < nF; k++ ){
              q[k] += l[k];
            }
          }
        }
        for( int a = 0; a < nS; a++ ){
          constCCVariable<double> dQ, qL, qSrc;
          new_dw->get( dQ, species[a].dLabel,               indx, patch, m_gac, ng );
          new_dw->get( qL, species[a].tvar->var_Lagrangian, indx, patch, m_gac, ng );
          if( species[a].tvar->src ){
            new_dw->get( qSrc, species[a].tvar->src,        indx, patch, m_gac, ng );
          }
          for( CellIterator it( wLo, wHi ); !it.done(); it++ ){
            const IntVector c = *it;
            const int i = id( c );
            if( counted[i] ){
              XL[i*nF + fQ + a]  = qL[c];
              dX[i*nF + fQ + a]  = dQ[c];
              src[i*nF + fQ + a] = ( species[a].tvar->src ? qSrc[c]*massL[c] : 0.0 )
                                 + src[i*nF + fM]*qL[c]/std::max( massL[c], minMass );
            }
          }
        }
      }
      //  the state after the advection, without what waits
      std::vector<double> UA( nCell*nF );
      for( int i = 0; i < nCell*nF; i++ ){
        UA[i] = XL[i] + dX[i];
      }
      auto mass = [&]( const std::vector<double> & U, int i ) -> double { return std::max( U[i*nF], minMass ); };

      //__________________________________
      //  Each cut cell c trades with its neighbours k in its 3x3x3 block.  Both sum to zero:
      //   D  the relaxation of the cell's change
      //   M  an exchange of equal gas volumes at the two cells' own states
      struct Trade {
        IntVector           c;
        int                 i;                         // the cut cell
        std::vector<int>    k;                         // its neighbours
        std::vector<double> w, v;                      // k's share of what c gives; M's gas volume
        std::vector<double> z;                         // gas volume exchanged in D too (sharedPart)
        double              g{ 0.0 };                  // gas displaced by a moving surface, + from c
        std::vector<double> e;                         // gas volume k gives c (+) for its new room, or takes (-)
        std::vector<double> delta;                     // the change c hands on
        std::vector<double> D, M;                      // [neighbour][field], what k gets
      };
      std::vector<Trade> trades;
      std::vector<double> massOut( nCell, 0.0 );       // share of its gas a cell gives to moving surfaces
      std::vector<double> volOut( nCell, 0.0 );        // gas volume a cell trades away in M
      std::vector<double> asked( nCell, 0.0 );         // gas asked of a cell for new room, relative to its own

      //  Only cells c is joined to through open faces and cells with gas.
      //  Without an open face: the whole block.
      constCCVariable<int> openFaces;
      new_dw->get( openFaces, Slb->cutOpenFaces_CCLabel, indx, patch, m_gac, ng );
      auto openFace = [&]( const IntVector & a, const int d, const int side ) -> bool {
        return openFaces[a] & ( ( side > 0 ? 2 : 1 ) << ( 2*d ) );
      };
      std::function< bool( const IntVector &, const IntVector & ) > joined =
        [&]( const IntVector & a, const IntVector & b ) -> bool {
        if( a == b ){
          return true;
        }
        for( int d = 0; d < 3; d++ ){
          const int side = b[d] - a[d];
          if( side != 0 && openFace( a, d, side ) ){
            IntVector next = a;
            next[d] = b[d];
            if( ( next == b || counted[id( next )] ) && joined( next, b ) ){
              return true;
            }
          }
        }
        return false;
      };
      auto forJoined = [&]( const IntVector & c, auto && fn ){
        bool closed = true;
        for( int d = 0; d < 3; d++ ){
          closed = closed && !openFace( c, d, -1 ) && !openFace( c, d, 1 );
        }
        //  the same if the cell and all it is joined to close
        if( !closed && emptied[id( c )] ){
          closed = true;
          for( CellIterator it( c - IntVector( 1, 1, 1 ), c + IntVector( 2, 2, 2 ) ); !it.done(); it++ ){
            const IntVector k = *it;
            if( k != c && k.x() >= wLo.x() && k.y() >= wLo.y() && k.z() >= wLo.z() &&
                k.x() <  wHi.x() && k.y() <  wHi.y() && k.z() <  wHi.z() && member[id( k )] && joined( c, k ) ){
              closed = false;
            }
          }
        }
        for( CellIterator it( c - IntVector( 1, 1, 1 ), c + IntVector( 2, 2, 2 ) ); !it.done(); it++ ){
          const IntVector k = *it;
          if( k.x() >= wLo.x() && k.y() >= wLo.y() && k.z() >= wLo.z() &&
              k.x() <  wHi.x() && k.y() <  wHi.y() && k.z() <  wHi.z() && ( closed || joined( c, k ) ) ){
            fn( id( k ) );
          }
        }
      };

      std::vector<double> sumD( nF ), sumS( nF );
      for( CellIterator it( wLo, wHi ); !it.done(); it++ ){
        const IntVector c = *it;
        const int i = id( c );
        const bool filled = counted[i] && !member[i] && !emptied[i] && cls[c] >= 0.5;   // uncovered
        if( !( donor[i] || waited[i] || gain[i] != 0.0 || filled ) || ring( c ) > ng - 1 ){
          continue;
        }
        Trade t;
        t.c = c;
        t.i = i;
        std::vector<int> others;                        // joined cells with gas, but no members (closing, emptied)
        double kE = 0.0, kN = 0.0, kM = 0.0, mSum = 0.0, room = 0.0;
        std::fill( sumD.begin(), sumD.end(), 0.0 );
        std::fill( sumS.begin(), sumS.end(), 0.0 );
        auto roomGain = [&]( int k ) -> double {        // change of k's gas density by the swept room alone
          return ( kapE[k] == kapN[k] || !( kapN[k] > 0.0 ) ) ? 0.0 : XL[k*nF]*( 1.0 - kapE[k]/kapN[k] );
        };
        forJoined( c, [&]( int k ){
          if( counted[k] ){
            kE += kapE[k];
            for( int f = 0; f < nF; f++ ){
              sumD[f] += dX[k*nF + f];
            }
          }
          if( member[k] ){
            kN   += kapN[k];
            kM   += kapE[k];
            room += roomGain( k );
            for( int f = 0; f < nF; f++ ){
              sumS[f] += src[k*nF + f];
            }
            if( k != i ){
              t.k.push_back( k );
              mSum += std::max( UA[k*nF], 0.0 );
            }
          } else if( counted[k] && k != i ){
            others.push_back( k );
          }
        });
        const bool alone = t.k.empty() || !( mSum > 0.0 ) || !( kM > ( member[i] ? kapE[i] : 0.0 ) );
        const int  nM    = alone ? 0 : (int)t.k.size(); // the first nM of t.k trade gas
        //  what waited goes to all that hold gas
        if( waited[i] ){
          t.k.insert( t.k.end(), others.begin(), others.end() );
        }
        if( ( alone && !waited[i] ) || t.k.empty() ){
          continue;
        }
        if( alone ){
          const int nK = (int)t.k.size();
          t.w.assign( nK, 0.0 );
          t.v.assign( nK, 0.0 );
          t.z.assign( nK, 0.0 );
          t.e.assign( nK, 0.0 );
          t.delta.assign( nF, 0.0 );
          trades.push_back( std::move( t ) );
          continue;
        }

        //  D: the part of its change the cell hands on,
        //      delta = (1 - kappa')( dX - kappa' sum dX_k/sum kappa'_k ) + (1 - kappa)( src - kappa sum src_k/sum kappa_k )
        //  kappa' the room at the end of the step, kappa at its start
        t.delta.resize( nF );
        for( int f = 0; f < nF; f++ ){
          t.delta[f] = !donor[i] ? 0.0 :
                       ( 1.0 - kapE[i] )*( dX[i*nF + f]  - kapE[i]*sumD[f]/kE )
                     + ( 1.0 - kapN[i] )*( src[i*nF + f] - kapN[i]*sumS[f]/kN );
        }
        //  ... and the room a moving surface sweeps, at the state of the cell it leaves
        double g = !donor[i] ? 0.0 : ( 1.0 - shared[i] )*( 1.0 - kapE[i] )*( roomGain( i ) - kapE[i]*room/kM );
        //  a limit on g holds back delta in the same measure, in a uniform flow they cancel
        const double gMost = ( g > 0.0 ) ? 0.5*mass( UA, i ) : 0.25*mSum;
        if( std::fabs( g ) > gMost ){
          const double part = gMost/std::fabs( g );
          g *= part;
          for( int f = 0; f < nF; f++ ){
            t.delta[f] *= part;
          }
        }
        t.g = g;

        //  a sliver hands its gas to the neighbours it flows out to
        const Matrix3 & so = sliverOut[c];
        double outSum = 0.0;
        auto outShare = [&]( int k ) -> double {
          for( int d = 0; d < 3; d++ ){
            IntVector e( 0, 0, 0 );
            e[d] = 1;
            if( so(0,d) > 0.0 && k == id( c - e ) ){ return so(0,d); }
            if( so(1,d) > 0.0 && k == id( c + e ) ){ return so(1,d); }
          }
          return 0.0;
        };
        if( emptied[i] && so(2,0) > 0.0 ){
          for( int k : t.k ){
            outSum += outShare( k );
          }
        }

        //  an uncovered cell that is not yet full takes the rest from all the gas around it
        const double wanted = gain[i] + ( filled ? std::max( 0.0, kapE[i] - UA[i*nF + fV]/vol ) : 0.0 );

        t.w.assign( t.k.size(), 0.0 );
        t.v.assign( t.k.size(), 0.0 );
        t.z.assign( t.k.size(), 0.0 );
        t.e.assign( t.k.size(), 0.0 );
        for( int n = 0; n < nM; n++ ){
          const int k = t.k[n];
          t.w[n]      = std::max( UA[k*nF], 0.0 )/mSum;
          const double wV = !donor[i] ? 0.0 : kapE[i]*kapE[k]/( kM - kapE[i] );
          t.v[n]      = std::max( 1.0 - kapE[i], shared[i] )*wV;
          t.z[n]      = shared[i]*wV;
          //  new room is filled by the neighbours' gas as it is, at no work
          t.e[n]      = ( outSum > 0.0 ) ? wanted*outShare( k )/outSum :
                                           wanted*kapE[k]/( kM - ( member[i] ? kapE[i] : 0.0 ) );
          if( t.e[n] > 0.0 ){
            asked[k] += t.e[n]/kapE[k];
          } else if( t.e[n] < 0.0 && kapE[i] > 0.0 ){
            massOut[i] -= t.e[n]/kapE[i];
          }
          volOut[i]  += t.v[n];
          volOut[k]  += t.v[n];
          if( g < 0.0 ){
            massOut[k] += -g*t.w[n]/mass( UA, k );
          }
        }
        if( g > 0.0 ){
          massOut[i] += g/mass( UA, i );
        }
        trades.push_back( std::move( t ) );
      }
      //  a cell asked for S times what it holds gives the share S/( 1 + S )
      for( int k = 0; k < nCell; k++ ){
        massOut[k] += asked[k]/( 1.0 + asked[k] );
      }
      //  the trades take no more of a cell than it holds: the displaced gas first, then M
      const double keep = 1.0 - 1.0e-6;                // the most a cell may give
      for( Trade & t : trades ){
        const int i  = t.i;
        const int nK = (int)t.k.size();
        t.D.assign( nK*nF, 0.0 );
        t.M.assign( nK*nF, 0.0 );
        auto fit = [&]( int k ) -> double {
          return std::min( 1.0, ( 1.0 - std::min( keep, massOut[k] ) )*kapE[k]/std::max( volOut[k], 1.0e-100 ) );
        };
        //  never the last trace
        auto fitOut = [&]( int k ) -> double {
          const double most = std::min( keep, std::max( 0.0, 1.0 - minMass/std::max( UA[k*nF], minMass ) ) );
          return std::min( 1.0, most/std::max( massOut[k], 1.0e-100 ) );
        };
        //  what an emptied cell keeps has the state its gas had before the fluxes
        double givenOut = 0.0;                         // share of its mass it gives away
        if( emptied[i] && XL[i*nF + fM] > minMass ){
          for( int n = 0; n < nK; n++ ){
            if( t.e[n] < 0.0 && kapE[i] > 0.0 ){
              givenOut -= t.e[n]/kapE[i]*fitOut( i );
            }
          }
        }
        const double kept = ( givenOut > 0.0 ) ? ( 1.0 - givenOut )*UA[i*nF + fM]/XL[i*nF + fM] : 0.0;
        for( int n = 0; n < nK; n++ ){
          const int k    = t.k[n];
          const int from = ( t.g > 0.0 ) ? i : k;
          const double r = t.g*t.w[n]/mass( UA, from )*fitOut( from );
          const int eFrom = ( t.e[n] > 0.0 ) ? k : i;
          const double spread = ( t.e[n] > 0.0 ) ? 1.0/( 1.0 + asked[k] ) : 1.0;
          const double e  = ( t.e[n] != 0.0 && kapE[eFrom] > 0.0 ) ? -t.e[n]/kapE[eFrom]*spread*fitOut( eFrom ) : 0.0;
          const double a = std::min( fit( i ), fit( k ) );
          const double v = t.v[n]*a;
          const double z = t.z[n]*a;
          for( int f = 0; f < nF; f++ ){
            //  its species go in proportion
            const double carried = ( givenOut > 0.0 && eFrom == i && f >= fP && f <= fE ) ?
                                   e/givenOut*( UA[i*nF + f] - kept*XL[i*nF + f] ) : e*UA[eFrom*nF + f];
            const double mix  = ( donor[i] && t.v[n] > 0.0 ) ? UA[i*nF + f]/kapE[i] - UA[k*nF + f]/kapE[k] : 0.0;
            //  delta and the swept room's gas belong together
            t.D[n*nF + f] = carried + z*mix + ( 1.0 - shared[i] )*t.w[n]*t.delta[f] + r*UA[from*nF + f];
            t.M[n*nF + f] = carried + v*mix;
          }
        }
      }
      //  What waited is taken by the cell and all it is joined to, in proportion to the gas each
      //  holds after M: the same change of velocity for all
      {
        std::vector<double> held( UA );                 // the state after M
        for( const Trade & t : trades ){
          for( size_t n = 0; n < t.k.size(); n++ ){
            for( int f = 0; f <= fE; f++ ){
              held[t.k[n]*nF + f] += t.M[n*nF + f];
              held[t.i*nF + f]    -= t.M[n*nF + f];
            }
          }
        }
        std::vector<double> warmth( nCell, 0.0 );       // c^2
        for( CellIterator it( wLo, wHi ); !it.done(); it++ ){
          warmth[id( *it )] = soundSpeed[*it]*soundSpeed[*it];
        }
        //  emptied cells pass on what they are handed: first the others hand on, then the emptied ones
        std::vector<double> passes( nCell*nF, 0.0 );    // what an emptied cell hands on
        for( int k = 0; k < nCell; k++ ){
          if( emptied[k] && waited[k] ){
            for( int f = 0; f < nF; f++ ){
              passes[k*nF + f] = later[k*nF + f];
            }
          }
        }
        //  the same change of velocity for all.  The energy pays for the work on each, the rest is
        //  heat: a gain shared by mass, a loss by the heat each holds
        auto handOn = [&]( Trade & t, const double* what, const bool fromEmptied ){
          const int nK = (int)t.k.size();
          auto on = [&]( const int k ) -> bool { return emptied[k] && !fromEmptied; };
          auto weight = [&]( const int k ) -> double {
            return std::max( on( k ) ? UA[k*nF + fM] : held[k*nF + fM], 0.0 );
          };
          double all = weight( t.i );
          for( int k : t.k ){
            all += weight( k );
          }
          if( !( all > 0.0 ) ){
            return;
          }
          const Vector push( what[fP], what[fP + 1], what[fP + 2] );
          //  work of the push on cell k's share of the gas
          auto work = [&]( const int k ) -> double {
            const double m = weight( k );
            if( !( m > 0.0 ) ){
              return 0.0;
            }
            const Vector u( held[k*nF + fP]/m, held[k*nF + fP + 1]/m, held[k*nF + fP + 2]/m );
            return m/all*( Dot( push, u ) + 0.5*push.length2()/all );
          };
          double heat = what[fE], hot = 0.0, here = 0.0;
          auto count = [&]( const int k ){
            if( on( k ) ){
              heat -= weight( k )/all*what[fE];
            } else {
              heat -= work( k );
              hot  += weight( k )*warmth[k];
              here += weight( k );
            }
          };
          count( t.i );
          for( int k : t.k ){
            count( k );
          }
          for( int n = 0; n < nK; n++ ){
            const int    k = t.k[n];
            const double w = weight( k )/all;
            if( !( w > 0.0 ) ){
              continue;
            }
            const double part = ( donor[t.i] && !on( k ) ) ? shared[t.i] : 1.0;
            for( int f = fP; f <= fE; f++ ){
              double got = w*what[f];
              if( f == fE && !on( k ) ){
                got = work( k ) + heat*( ( heat < 0.0 && hot > 0.0 ) ? weight( k )*warmth[k]/hot : weight( k )/here );
              }
              t.M[n*nF + f] += got;
              t.D[n*nF + f] += part*got;
              if( on( k ) ){
                passes[k*nF + f] += got;
              }
            }
          }
        };
        //  gas that left the domain took its push with it
        {
          std::vector<double> gasNear( nCell, 0.0 );    // gas of the cell and all it is joined to
          for( int k = 0; k < nCell; k++ ){
            gasNear[k] = std::max( held[k*nF + fM], 0.0 );
          }
          for( const Trade & t : trades ){
            for( int k : t.k ){
              gasNear[t.i] += std::max( emptied[k] ? UA[k*nF + fM] : held[k*nF + fM], 0.0 );
            }
          }
          for( CellIterator it( wLo, wHi ); !it.done(); it++ ){
            const IntVector c = *it;
            const int k = id( c );
            if( ( openFaces[c] & outflowBit ) && waited[k] && !donor[k] && !emptied[k] ){
              const double stays = std::min( 1.0, gasNear[k]/std::max( XL[k*nF + fM], minMass ) );
              for( int f = 0; f < nF && stays < 1.0; f++ ){
                later[k*nF + f] *= stays;
              }
            }
          }
        }
        for( Trade & t : trades ){
          if( waited[t.i] && !emptied[t.i] ){
            handOn( t, &later[t.i*nF], false );
          }
        }
        for( Trade & t : trades ){
          if( emptied[t.i] ){
            handOn( t, &passes[t.i*nF], true );
          }
        }
      }

      //__________________________________
      //  Largest share 0 <= a <= 1 of D, one for all fields and neighbours, that keeps mass,
      //  species, volume and temperature of every cell it touches within the gas states around it.
      //   UB = UA + the sum of M,  A = D - M, limited as in flux-corrected transport
      //   (Zalesak 1979; Guermond, Nazarov, Popov & Tomas 2018)
      const int nT = (int)trades.size();
      std::vector<double> UB( UA );
      for( int i = 0; i < nCell*nF; i++ ){              // what waited is the cell's own until handed on
        UB[i] += later[i];
      }
      std::vector< std::vector<int> > hits( nCell );   // the trades that change a cell
      std::vector< std::vector<double> > own( nT );    // A of the cut cell itself
      for( int j = 0; j < nT; j++ ){
        Trade & t = trades[j];
        own[j].assign( nF, 0.0 );
        hits[t.i].push_back( j );
        for( size_t n = 0; n < t.k.size(); n++ ){
          const int k = t.k[n];
          hits[k].push_back( j );
          for( int f = 0; f < nF; f++ ){
            UB[k*nF + f]   += t.M[n*nF + f];
            UB[t.i*nF + f] -= t.M[n*nF + f];
            t.D[n*nF + f]  -= t.M[n*nF + f];           // A from here on
            own[j][f]      -= t.D[n*nF + f];
          }
        }
      }
      auto aOf = [&]( int j, int i ) -> const double* { // trade j's A into cell i
        const Trade & t = trades[j];
        if( t.i == i ){
          return own[j].data();
        }
        for( size_t n = 0; n < t.k.size(); n++ ){
          if( t.k[n] == i ){
            return &t.D[n*nF];
          }
        }
        return nullptr;
      };

      std::vector<double> share( nT, 1.0 );
      for( CellIterator it( wLo, wHi ); !it.done(); it++ ){
        const IntVector c = *it;
        const int i = id( c );
        if( !member[i] || hits[i].empty() || ring( c ) > 2 ){   // what the trades of the patch's cells touch
          continue;
        }
        const double* B  = &UB[i*nF];
        const double  mB = std::max( B[fM], minMass );
        //  a small margin, otherwise round-off decides in gas of one temperature
        const double margin = 1.0e-6*soundSpeed[c]*soundSpeed[c];
        const Vector  uB( B[fP]/mB, B[fP + 1]/mB, B[fP + 2]/mB );   // the frame: c's own gas at rest

        //  the coldest and the hottest gas around c.  e: specific internal energy,
        //  h: e plus the kinetic energy relative to c's gas
        double eMin = std::numeric_limits<double>::max();
        double hMax = -std::numeric_limits<double>::max();
        auto see = [&]( double M, const Vector & P, double E ){
          if( !( M > minMass ) ){
            return;
          }
          const Vector u = P/M;
          const double e = E/M - 0.5*u.length2();
          eMin = std::min( eMin, e );
          hMax = std::max( hMax, e + 0.5*( u - uB ).length2() );
        };
        forJoined( c, [&]( int k ){
          if( member[k] ){
            const double* x = &XL[k*nF];
            const double* q = &src[k*nF];
            const double* a = &UA[k*nF];
            const double* l = &later[k*nF];              // part of q, not of x
            see( x[fM], Vector( x[fP] + l[fP] - q[fP], x[fP + 1] + l[fP + 1] - q[fP + 1], x[fP + 2] + l[fP + 2] - q[fP + 2] ),
                 x[fE] + l[fE] - q[fE] );
            if( !waited[k] ){
              see( x[fM], Vector( x[fP], x[fP + 1], x[fP + 2] ), x[fE] );
              see( a[fM], Vector( a[fP], a[fP + 1], a[fP + 2] ), a[fE] );
            }
          }
        });
        eMin -= margin;
        hMax += margin;

        //  a field combination linear in U that must stay >= 0
        const int nH = (int)hits[i].size();
        std::vector<const double*> A( nH );
        for( int n = 0; n < nH; n++ ){
          A[n] = aOf( hits[i][n], i );
        }
        const double u2 = uB.length2();
        auto inFrame = [&]( const double* U ) -> double { // total energy in c's frame
          return U[fE] - ( uB.x()*U[fP] + uB.y()*U[fP + 1] + uB.z()*U[fP + 2] ) + 0.5*u2*U[fM];
        };
        auto keepPositive = [&]( auto && L ){
          const double q0 = std::max( L( B ), 0.0 );
          double down = 0.0;
          for( int n = 0; n < nH; n++ ){
            down += std::min( L( A[n] ), 0.0 );
          }
          if( down < 0.0 && q0 + down < 0.0 ){
            const double r = ( 1.0 - 1.0e-12 )*q0/( -down );
            for( int n = 0; n < nH; n++ ){
              if( L( A[n] ) < 0.0 ){
                share[hits[i][n]] = std::min( share[hits[i][n]], r );
              }
            }
          }
        };
        for( int a = 0; a < nS; a++ ){
          keepPositive( [&]( const double* U ) -> double { return U[fQ + a]; } );
        }
        //  mass less the transported species
        keepPositive( [&]( const double* U ) -> double {
          double r = U[fM];
          for( int a = 0; a < nS; a++ ){
            r -= U[fQ + a];
          }
          return r;
        } );
        keepPositive( [&]( const double* U ) -> double { return hMax*U[fM] - inFrame( U ); } );
        //  volume
        keepPositive( [&]( const double* U ) -> double { return U[fV]; } );

        //  the coldest: E' - |P'|^2/(2 M) - eMin M >= 0, concave in U.  It holds for c's state if
        //  it holds for each UB + a A/lam, lam the weights of the trades
        double red = 0.0;
        std::vector<double> lam( nH, 0.0 );
        for( int n = 0; n < nH; n++ ){
          const double* a = A[n];
          const Vector  pA( a[fP] - uB.x()*a[fM], a[fP + 1] - uB.y()*a[fM], a[fP + 2] - uB.z()*a[fM] );
          lam[n] = std::max( 0.0, eMin*a[fM] - inFrame( a ) ) + 0.5*pA.length2()/mB;
          red   += lam[n];
        }
        if( red > 0.0 ){
          const double g0 = std::max( 0.0, inFrame( B ) - eMin*B[fM] );
          double sum = 0.0;
          for( int n = 0; n < nH; n++ ){
            lam[n] = lam[n]/red + 1.0e-3/nH;
            sum   += lam[n];
          }
          for( int n = 0; n < nH; n++ ){
            const double* a = A[n];
            const double  l = lam[n]/sum;
            const double  am = a[fM]/l;
            const Vector  ap( ( a[fP] - uB.x()*a[fM] )/l, ( a[fP + 1] - uB.y()*a[fM] )/l, ( a[fP + 2] - uB.z()*a[fM] )/l );
            const double  ae = inFrame( a )/l - eMin*am;
            //  ( g0 + x ae )( mB + x am ) - x^2 |ap|^2/2 >= 0
            const double q2 = ae*am - 0.5*ap.length2();
            const double q1 = g0*am + ae*mB;
            const double q0 = g0*mB;
            if( mB + am > 0.0 && q2 + q1 + q0 >= 0.0 ){
              continue;                                // the set is convex: holds for all x <= 1
            }
            double x = 0.0;
            if( q0 > 0.0 ){
              const double root = std::sqrt( std::max( 0.0, q1*q1 - 4.0*q2*q0 ) );
              const double q    = -0.5*( q1 + ( ( q1 >= 0.0 ) ? root : -root ) );
              const double x1   = ( q  != 0.0 ) ? q0/q : 2.0;
              const double x2   = ( q2 != 0.0 ) ? q/q2 : 2.0;
              x = 1.0;
              if( x1 > 0.0 ){
                x = std::min( x, x1 );
              }
              if( x2 > 0.0 ){
                x = std::min( x, x2 );
              }
            }
            share[hits[i][n]] = std::min( share[hits[i][n]], ( 1.0 - 1.0e-12 )*x );
          }
        }
      }

      //__________________________________
      //  the new state of the patch's cells
      CCVariable<double> mass_adv, int_eng_adv, sp_vol_adv;
      CCVariable<Vector> mom_adv;
      new_dw->getModifiable( mass_adv,    lb->mass_advLabel,   indx, patch );
      new_dw->getModifiable( mom_adv,     lb->mom_advLabel,    indx, patch );
      new_dw->getModifiable( int_eng_adv, lb->eng_advLabel,    indx, patch );
      new_dw->getModifiable( sp_vol_adv,  lb->sp_vol_advLabel, indx, patch );
      std::vector< CCVariable<double> > q_adv( nS );
      for( int a = 0; a < nS; a++ ){
        new_dw->getModifiable( q_adv[a], species[a].tvar->var_adv, indx, patch );
      }
      std::vector<double> net( nF );
      for( CellIterator iter = patch->getCellIterator(); !iter.done(); iter++ ){
        const IntVector c = *iter;
        const int i = id( c );
        if( hits[i].empty() && !waited[i] ){
          continue;                                    // untouched
        }
        for( int f = 0; f < nF; f++ ){
          net[f] = UB[i*nF + f] - UA[i*nF + f];         // includes the sources that waited
        }
        for( int j : hits[i] ){
          const double* a = aOf( j, i );
          for( int f = 0; f < nF; f++ ){
            net[f] += share[j]*a[f];
          }
        }
        const double E_new = int_eng_adv[c] + 0.5*mom_adv[c].length2()/std::max( mass_adv[c], minMass ) + net[fE];
        mass_adv[c]   += net[fM];
        mom_adv[c]    += Vector( net[fP], net[fP + 1], net[fP + 2] );
        sp_vol_adv[c] += net[fV];
        //  the fluxes took more volume than the cell had: keep the gas's density
        if( !( sp_vol_adv[c] > 0.0 ) && mass_adv[c] > 0.0 && XL[i*nF + fM] > 0.0 && XL[i*nF + fV] > 0.0 ){
          sp_vol_adv[c] = mass_adv[c]*XL[i*nF + fV]/XL[i*nF + fM];
        }
        int_eng_adv[c] = E_new - 0.5*mom_adv[c].length2()/std::max( mass_adv[c], minMass );
        for( int a = 0; a < nS; a++ ){
          q_adv[a][c] += net[fQ + a];
        }
      }
    }  // ICE matls
  }  // patches
}

/* _____________________________________________________________________
 Task:      SPICE::cutWallPlanes
 Purpose:   FSPICE: the wall seen by each gas cell in or next to a cut cell, for the
            wall fit (CutWallFit.h).
            A cut cell sees its own surface piece, an uncut cell the nearest pieces of its 3x3x3
            block that face it.  No fit without viscosity and conductivity, or at a face-aligned wall.
_____________________________________________________________________  */
bool SPICE::cutWallFitOn() const
{
  if( !( d_useCentralUpwind && d_ktFaceVel && d_ktInterfaceDA && d_ice->d_with_mpm ) ){
    return false;
  }
  ICEMaterial* gasMatl = (ICEMaterial*) m_materialManager->getMaterial( "ICE", 0 );
  return gasMatl->isDynViscosityDefined() && gasMatl->getThermalConductivity() != 0.0;
}

void SPICE::scheduleCutWallPlanes( SchedulerP           & sched,
                                   const PatchSet       * patches,
                                   const MaterialSubset * ice_mss,
                                   const MaterialSubset * mpm_mss,
                                   const MaterialSet    * all_matls )
{
  if( !cutWallFitOn() ){
    return;
  }
  printSchedule( patches, m_spice_tasks, " SPICE::scheduleCutWallPlanes" );
  Task* t = scinew Task( "SPICE::cutWallPlanes", this, &SPICE::cutWallPlanes );
  t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, ice_mss, m_gac, 1 );
  t->requiresVar( Task::NewDW, Slb->surfaceAreaN_CCLabel,  ice_mss, m_gac, 1 );
  t->requiresVar( Task::NewDW, Slb->surfacePlane_CCLabel,  ice_mss, m_gac, 1 );
  t->requiresVar( Task::NewDW, lb->vel_CCLabel,            mpm_mss, m_gac, 1 );
  t->requiresVar( Task::NewDW, lb->temp_CCLabel,           mpm_mss, m_gac, 1 );
  t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,       mpm_mss, m_gac, 1 );
  t->computesVar( Slb->cutWallNormal_CCLabel, ice_mss );
  t->computesVar( Slb->cutWallPlane_CCLabel,  ice_mss );
  t->computesVar( Slb->cutWallVel_CCLabel,    ice_mss );
  t->computesVar( Slb->cutWallTemp_CCLabel,   ice_mss );
  sched->addTask( t, patches, all_matls );
}

void SPICE::cutWallPlanes( const ProcessorGroup *,
                           const PatchSubset    * patches,
                           const MaterialSubset * /*matls*/,
                           DataWarehouse        * /*old_dw*/,
                           DataWarehouse        * new_dw )
{
  const Level* level = getLevel( patches );
  IntVector loI, hiI;
  level->findInteriorCellIndexRange( loI, hiI );
  const IntVector periodic = level->getPeriodicBoundaries();
  const int indx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
  const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );

  for( int p = 0; p < patches->size(); p++ ){
    const Patch* patch = patches->get( p );
    printTask( patches, patch, m_spice_tasks, "SPICE::cutWallPlanes" );
    const Vector dx = patch->dCell();

    constCCVariable<double> s, plane;
    constCCVariable<Vector> areaN;
    new_dw->get( s,     Slb->solidVolFracP_CCLabel, indx, patch, m_gac, 1 );
    new_dw->get( areaN, Slb->surfaceAreaN_CCLabel,  indx, patch, m_gac, 1 );
    new_dw->get( plane, Slb->surfacePlane_CCLabel,  indx, patch, m_gac, 1 );
    std::vector< constCCVariable<Vector> > velS( numMPM );
    std::vector< constCCVariable<double> > tempS( numMPM ), vfS( numMPM );
    for( unsigned int i = 0; i < numMPM; i++ ){
      const int mi = m_materialManager->getMaterial( "MPM", i )->getDWIndex();
      new_dw->get( velS[i],  lb->vel_CCLabel,      mi, patch, m_gac, 1 );
      new_dw->get( tempS[i], lb->temp_CCLabel,     mi, patch, m_gac, 1 );
      new_dw->get( vfS[i],   lb->vol_frac_CCLabel, mi, patch, m_gac, 1 );
    }
    CCVariable<Vector> wallN, wallVel;
    CCVariable<double> wallPlane, wallTemp;
    new_dw->allocateAndPut( wallN,     Slb->cutWallNormal_CCLabel, indx, patch );
    new_dw->allocateAndPut( wallPlane, Slb->cutWallPlane_CCLabel,  indx, patch );
    new_dw->allocateAndPut( wallVel,   Slb->cutWallVel_CCLabel,    indx, patch );
    new_dw->allocateAndPut( wallTemp,  Slb->cutWallTemp_CCLabel,   indx, patch );
    wallN.initialize( Vector( 0.0, 0.0, 0.0 ) );
    wallPlane.initialize( 0.0 );
    wallVel.initialize( Vector( 0.0, 0.0, 0.0 ) );
    wallTemp.initialize( 0.0 );

    auto solidShare = [&]( const IntVector & b ) -> double {
      double vf = 0.0;
      for( unsigned int i = 0; i < numMPM; i++ ){
        vf += vfS[i][b];
      }
      return vf;
    };
    //  a cell the surface cuts, with one surface piece
    auto piece = [&]( const IntVector & b ) -> bool {
      for( int k = 0; k < 3; k++ ){
        if( periodic[k] == 0 && ( b[k] < loI[k] || b[k] >= hiI[k] ) ){
          return false;
        }
      }
      return s[b] > 0.0 && s[b] < 1.0 && areaN[b].length2() > 0.0 && solidShare( b ) > 0.0;
    };

    for( CellIterator iter = patch->getCellIterator(); !iter.done(); iter++ ){
      const IntVector c = *iter;
      if( !( s[c] < 1.0 ) ){
        continue;
      }
      const bool own = piece( c );
      if( s[c] > 0.0 && !own ){                     // two surfaces in one cell
        continue;
      }
      //  the plane of piece b seen from c's centre
      auto planeFrom = [&]( const IntVector & b, const Vector & n ) -> double {
        const Vector xb( ( b.x() - c.x() )*dx.x(), ( b.y() - c.y() )*dx.y(), ( b.z() - c.z() )*dx.z() );
        return plane[b] + Dot( n, xb );
      };
      const IntVector one( 1, 1, 1 );
      const IntVector l = own ? c : c - one;
      const IntVector h = own ? c + one : c + one + one;
      double dMin = std::numeric_limits<double>::max();
      Vector nMin( 0.0, 0.0, 0.0 );
      if( !own ){
        for( CellIterator it( l, h ); !it.done(); it++ ){
          if( piece( *it ) ){
            const Vector n = areaN[*it]*( 1.0/areaN[*it].length() );
            const double d = planeFrom( *it, n );
            if( d > 0.0 && d < dMin ){
              dMin = d;
              nMin = n;
            }
          }
        }
        if( !( nMin.length2() > 0.0 ) ){
          continue;
        }
      }
      double wSum = 0.0, dSum = 0.0, tSum = 0.0, vfSum = 0.0;
      Vector nSum( 0.0, 0.0, 0.0 ), uSum( 0.0, 0.0, 0.0 );
      for( CellIterator it( l, h ); !it.done(); it++ ){
        const IntVector b = *it;
        if( !piece( b ) ){
          continue;
        }
        const double A = areaN[b].length();
        const Vector n = areaN[b]*( 1.0/A );
        const double d = planeFrom( b, n );
        if( !own && !( d > 0.0 && Dot( n, nMin ) > 0.0 ) ){
          continue;
        }
        const IntVector o = b - c;
        const double w = own ? 1.0 : A*CutWallFit::share( o );
        wSum += w;
        nSum += n*w;
        dSum += d*w;
        for( unsigned int i = 0; i < numMPM; i++ ){
          const double wS = w*vfS[i][b]/solidShare( b );
          uSum  += velS[i][b]*wS;
          tSum  += tempS[i][b]*wS;
          vfSum += wS;
        }
      }
      const double nLen = nSum.length();
      if( !( wSum > 0.0 && nLen > 0.0 ) ){
        continue;
      }
      wallN[c]     = nSum*( 1.0/nLen );
      wallPlane[c] = dSum/nLen;
      wallVel[c]   = uSum*( 1.0/vfSum );
      wallTemp[c]  = tSum/vfSum;
      //  no fit at a corner: full gas cells must lie before the plane, full solid cells behind it
      for( CellIterator it( c - one, c + one + one ); !it.done(); it++ ){
        const IntVector b = *it;
        bool inside = b != c;
        for( int k = 0; k < 3; k++ ){
          inside = inside && ( periodic[k] != 0 || ( b[k] >= loI[k] && b[k] < hiI[k] ) );
        }
        if( !inside ){
          continue;
        }
        const Vector x( ( b.x() - c.x() )*dx.x(), ( b.y() - c.y() )*dx.y(), ( b.z() - c.z() )*dx.z() );
        const double d = wallPlane[c] - Dot( wallN[c], x );
        if( ( !( s[b] > 0.0 ) && !( d > 0.0 ) ) || ( !( s[b] < 1.0 ) && !( d < 0.0 ) ) ){
          wallN[c] = Vector( 0.0, 0.0, 0.0 );
          break;
        }
      }
    }
  }  // patches
}

/* _____________________________________________________________________
 Task:      SPICE::cutInflowBC
 Purpose:   FSPICE: inflow on a domain face the solid cuts.  The extra cell's rho_CC is the
            prescribed density times the gas room of the cell beside it.  No inflow beside
            a cell without gas.
_____________________________________________________________________  */
void SPICE::scheduleCutInflowBC( SchedulerP        & sched,
                                 const PatchSet    * patches,
                                 const MaterialSet * ice_matls )
{
  if( !d_cutRedistribute ){
    return;
  }
  printSchedule( patches, m_spice_tasks, " SPICE::scheduleCutInflowBC" );
  Task* t = scinew Task( "SPICE::cutInflowBC", this, &SPICE::cutInflowBC );
  t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel,  m_gn, 0 );
  t->requiresVar( Task::NewDW, Slb->cutRoomNext_CCLabel,    m_gn, 0 );
  t->requiresVar( Task::NewDW, Slb->cutRedistClass_CCLabel, m_gn, 0 );
  t->modifiesVar( lb->rho_CCLabel );
  t->modifiesVar( lb->sp_vol_CCLabel );
  t->modifiesVar( lb->temp_CCLabel );
  t->modifiesVar( lb->vel_CCLabel );
  for( auto& model : d_ice->d_models ){
    FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
    if( fb_model ){
      for( auto& tvar : fb_model->d_transVars ){
        t->modifiesVar( tvar->var, tvar->matls );
      }
    }
  }
  sched->addTask( t, patches, ice_matls );
}

void SPICE::cutInflowBC( const ProcessorGroup *,
                         const PatchSubset    * patches,
                         const MaterialSubset * /*matls*/,
                         DataWarehouse        * /*old_dw*/,
                         DataWarehouse        * new_dw )
{
  for( int p = 0; p < patches->size(); p++ ){
    const Patch* patch = patches->get( p );
    printTask( patches, patch, m_spice_tasks, "SPICE::cutInflowBC" );
    if( !patch->hasBoundaryFaces() ){
      continue;
    }
    const IntVector lo = patch->getCellLowIndex();
    const IntVector hi = patch->getCellHighIndex();
    auto inPatch = [&]( const IntVector & c ) -> bool {
      return c.x() >= lo.x() && c.y() >= lo.y() && c.z() >= lo.z() &&
             c.x() <  hi.x() && c.y() <  hi.y() && c.z() <  hi.z();
    };
    std::vector<Patch::FaceType> bf;
    patch->getBoundaryFaces( bf );

    for( unsigned int m = 0; m < m_materialManager->getNumMatls( "ICE" ); m++ ){
      const int indx = m_materialManager->getMaterial( "ICE", m )->getDWIndex();

      constCCVariable<double> s, roomNext, cls;
      new_dw->get( s,        Slb->solidVolFracP_CCLabel,  indx, patch, m_gn, 0 );
      new_dw->get( roomNext, Slb->cutRoomNext_CCLabel,    indx, patch, m_gn, 0 );
      new_dw->get( cls,      Slb->cutRedistClass_CCLabel, indx, patch, m_gn, 0 );

      CCVariable<double> rho_CC, sp_vol_CC, temp_CC;
      CCVariable<Vector> vel_CC;
      new_dw->getModifiable( rho_CC,    lb->rho_CCLabel,    indx, patch );
      new_dw->getModifiable( sp_vol_CC, lb->sp_vol_CCLabel, indx, patch );
      new_dw->getModifiable( temp_CC,   lb->temp_CCLabel,   indx, patch );
      new_dw->getModifiable( vel_CC,    lb->vel_CCLabel,    indx, patch );

      std::vector< CCVariable<double>* > scalars;
      for( auto& model : d_ice->d_models ){
        FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
        if( !fb_model ){
          continue;
        }
        for( auto& tvar : fb_model->d_transVars ){
          if( tvar->matls->contains( indx ) ){
            scalars.push_back( scinew CCVariable<double>() );
            new_dw->getModifiable( *scalars.back(), tvar->var, indx, patch );
          }
        }
      }

      for( const Patch::FaceType face : bf ){
        const IntVector outward = patch->faceDirection( face );
        const int numChildren   = patch->getBCDataArray( face )->getNumberChildren( indx );

        for( int child = 0; child < numChildren; child++ ){
          double rhoIn = -9.0;
          std::string bc_kind = "NotSet";
          Iterator bound_ptr;
          const bool found = getIteratorBCValueBCKind<double>( patch, face, child, "Density", indx,
                                                               rhoIn, bound_ptr, bc_kind );
          if( !found || bc_kind != "Dirichlet" ){
            continue;
          }
          for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ){
            const IntVector ec = *bound_ptr;
            const IntVector c  = ec - outward;
            if( !inPatch( c ) || !( s[c] > 0.0 ) ){
              continue;                              // no solid: the prescribed state
            }
            if( cls[c] >= 0.5 ){                     // gas flows in through the open part
              rho_CC[ec]    = roomNext[c]*rhoIn;
              sp_vol_CC[ec] = 1.0/rhoIn;
            } else {                                 // no gas beside this face
              rho_CC[ec]    = rho_CC[c];
              sp_vol_CC[ec] = sp_vol_CC[c];
              temp_CC[ec]   = temp_CC[c];
              vel_CC[ec]    = vel_CC[c];
              for( auto* q : scalars ){
                (*q)[ec] = (*q)[c];
              }
            }
          }
        }
      }
      for( auto* q : scalars ){
        delete q;
      }
    }  // ICE matls
  }  // patches
}

/* _____________________________________________________________________
 Task:      SPICE::pitchCopyModelSources
 Purpose:   PITCH sub-graph: copy the model sources from ParentNewDW.
            Must match the labels of ICE::zeroModelSources.
_____________________________________________________________________  */
void SPICE::pitchCopyModelSources(const ProcessorGroup  *,
                                 const PatchSubset     * patches,
                                 const MaterialSubset  * matls,
                                 DataWarehouse         * /*old_dw*/,
                                 DataWarehouse         * new_dw)
{
  DataWarehouse* pNewDW = new_dw->getOtherDataWarehouse(Task::ParentNewDW);

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);

    printTask(patches, patch, m_spice_tasks, "SPICE::pitchCopyModelSources" );

    for(int m=0;m<matls->size();m++){
      int matl = matls->get(m);

      constCCVariable<double> mass_src, energy_src, vol_src;
      constCCVariable<Vector> mom_src;
      pNewDW->get( mass_src,   lb->modelMass_srcLabel, matl, patch, m_gn,0 );
      pNewDW->get( energy_src, lb->modelEng_srcLabel,  matl, patch, m_gn,0 );
      pNewDW->get( mom_src,    lb->modelMom_srcLabel,  matl, patch, m_gn,0 );
      pNewDW->get( vol_src,    lb->modelVol_srcLabel,  matl, patch, m_gn,0 );

      CCVariable<double> mass_src_new, energy_src_new, vol_src_new;
      CCVariable<Vector> mom_src_new;
      new_dw->allocateAndPut( mass_src_new,   lb->modelMass_srcLabel, matl, patch );
      new_dw->allocateAndPut( energy_src_new, lb->modelEng_srcLabel,  matl, patch );
      new_dw->allocateAndPut( mom_src_new,    lb->modelMom_srcLabel,  matl, patch );
      new_dw->allocateAndPut( vol_src_new,    lb->modelVol_srcLabel,  matl, patch );

      mass_src_new.copyData(mass_src);
      energy_src_new.copyData(energy_src);
      mom_src_new.copyData(mom_src);
      vol_src_new.copyData(vol_src);
    }

    //__________________________________
    // Model with transported variables.
    if(d_ice->d_models.size()){
      for( auto& model : d_ice->d_models ){
        FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );

        if( fb_model && fb_model->d_transVars.size() ){
          for( auto& tvar : fb_model->d_transVars ){

            if(!tvar->src){
              continue;
            }

            for(int m=0;m<tvar->matls->size();m++){
              int matl = tvar->matls->get(m);

              constCCVariable<double> src_old;
              pNewDW->get( src_old, tvar->src, matl, patch, m_gn,0 );

              CCVariable<double> src_new;
              new_dw->allocateAndPut( src_new, tvar->src, matl, patch );
              src_new.copyData(src_old);
            }
          }
        }
      }
    }
  }  // patch loop
}

/* _____________________________________________________________________
 Task:      SPICE::capturePitchAdv0
 Purpose:   Copy the first pass's advected state into the "*_adv0" labels
_____________________________________________________________________  */
void SPICE::capturePitchAdv0(const ProcessorGroup  *,
                            const PatchSubset     * patches,
                            const MaterialSubset  * matls,
                            DataWarehouse         * /*old_dw*/,
                            DataWarehouse         * new_dw)
{
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);

    printTask(patches, patch, m_spice_tasks, "SPICE::capturePitchAdv0" );

    for(int m=0;m<matls->size();m++){
      int matl = matls->get(m);

      constCCVariable<double> mass_adv, eng_adv, sp_vol_adv;
      constCCVariable<Vector> mom_adv;
      new_dw->get( mass_adv,   lb->mass_advLabel,   matl, patch, m_gn,0 );
      new_dw->get( mom_adv,    lb->mom_advLabel,    matl, patch, m_gn,0 );
      new_dw->get( eng_adv,    lb->eng_advLabel,    matl, patch, m_gn,0 );
      new_dw->get( sp_vol_adv, lb->sp_vol_advLabel, matl, patch, m_gn,0 );

      CCVariable<double> mass_adv0, eng_adv0, sp_vol_adv0;
      CCVariable<Vector> mom_adv0;
      new_dw->allocateAndPut( mass_adv0,   Slb->mass_adv0Label,   matl, patch );
      new_dw->allocateAndPut( mom_adv0,    Slb->mom_adv0Label,    matl, patch );
      new_dw->allocateAndPut( eng_adv0,    Slb->eng_adv0Label,    matl, patch );
      new_dw->allocateAndPut( sp_vol_adv0, Slb->sp_vol_adv0Label, matl, patch );

      mass_adv0.copyData(mass_adv);
      mom_adv0.copyData(mom_adv);
      eng_adv0.copyData(eng_adv);
      sp_vol_adv0.copyData(sp_vol_adv);
    }

    int idx = 0;
    for( auto& model : d_ice->d_models ){
      FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
      if( fb_model ){
        for( auto& tvar : fb_model->d_transVars ){
          const VarLabel* adv0 = pitchTvarAdv0Label(idx);

          for(int m=0;m<tvar->matls->size();m++){
            int matl = tvar->matls->get(m);

            constCCVariable<double> var_adv;
            new_dw->get( var_adv, tvar->var_adv, matl, patch, m_gn,0 );

            CCVariable<double> var_adv0;
            new_dw->allocateAndPut( var_adv0, adv0, matl, patch );
            var_adv0.copyData(var_adv);
          }
        }
      }
    }
  }  // patch loop
}

/* _____________________________________________________________________
 Task:      SPICE::pitchBlend
 Purpose:   PITCH sub-graph: Crank-Nicolson blend of the conserved state,
            X^k = X^n + (1-theta)*(X_adv0 - X^n) + theta*(X_sub - X^{k-1})
            Total energy is blended, not internal energy.
_____________________________________________________________________  */
void SPICE::pitchBlend(const ProcessorGroup  *,
                      const PatchSubset     * patches,
                      const MaterialSubset  * matls,
                      DataWarehouse         * old_dw,
                      DataWarehouse         * new_dw)
{
  DataWarehouse* pOldDW = new_dw->getOtherDataWarehouse(Task::ParentOldDW);
  DataWarehouse* pNewDW = new_dw->getOtherDataWarehouse(Task::ParentNewDW);

  const double th = d_pitchTheta;

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);

    printTask(patches, patch, m_spice_tasks, "SPICE::pitchBlend" );

    Vector dx  = patch->dCell();
    double vol = dx.x()*dx.y()*dx.z();

    for(int m=0;m<matls->size();m++){
      int indx = matls->get(m);

      constCCVariable<double> rho_n, temp_n, sp_vol_n;
      constCCVariable<Vector> vel_n;
      pOldDW->get( rho_n,    lb->rho_CCLabel,    indx, patch, m_gn,0 );
      pOldDW->get( vel_n,    lb->vel_CCLabel,    indx, patch, m_gn,0 );
      pOldDW->get( temp_n,   lb->temp_CCLabel,   indx, patch, m_gn,0 );
      pOldDW->get( sp_vol_n, lb->sp_vol_CCLabel, indx, patch, m_gn,0 );

      constCCVariable<double> mass_adv0, eng_adv0, sp_vol_adv0, cv_pNew;
      constCCVariable<Vector> mom_adv0;
      pNewDW->get( mass_adv0,   Slb->mass_adv0Label,     indx, patch, m_gn,0 );
      pNewDW->get( mom_adv0,    Slb->mom_adv0Label,      indx, patch, m_gn,0 );
      pNewDW->get( eng_adv0,    Slb->eng_adv0Label,      indx, patch, m_gn,0 );
      pNewDW->get( sp_vol_adv0, Slb->sp_vol_adv0Label,   indx, patch, m_gn,0 );
      pNewDW->get( cv_pNew,     lb->specific_heatLabel, indx, patch, m_gn,0 );

      constCCVariable<double> rho_km1, temp_km1, sp_vol_km1, cv_new;
      constCCVariable<Vector> vel_km1;
      old_dw->get( rho_km1,    lb->rho_CCLabel,    indx, patch, m_gn,0 );
      old_dw->get( vel_km1,    lb->vel_CCLabel,    indx, patch, m_gn,0 );
      old_dw->get( temp_km1,   lb->temp_CCLabel,   indx, patch, m_gn,0 );
      old_dw->get( sp_vol_km1, lb->sp_vol_CCLabel, indx, patch, m_gn,0 );
      new_dw->get( cv_new,     lb->specific_heatLabel, indx, patch, m_gn,0 );

      CCVariable<double> mass_sub, eng_sub, sp_vol_sub;
      CCVariable<Vector> mom_sub;
      new_dw->getModifiable( mass_sub,   lb->mass_advLabel,   indx, patch );
      new_dw->getModifiable( mom_sub,    lb->mom_advLabel,    indx, patch );
      new_dw->getModifiable( eng_sub,    lb->eng_advLabel,    indx, patch );
      new_dw->getModifiable( sp_vol_sub, lb->sp_vol_advLabel, indx, patch );

      //__________________________________
      //  Does a model own this material's caloric EOS?
      FluidsBasedModel* eosOwner = nullptr;
      for( auto& model : d_ice->d_models ){
        FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
        if( fb_model && fb_model->ownsCaloricEOS( indx ) ){
          eosOwner = fb_model;
        }
      }

      CCVariable<double> es_n, es_km1;
      if( eosOwner ){
        new_dw->allocateTemporary(es_n,   patch);
        new_dw->allocateTemporary(es_km1, patch);
        // Y^n is in ParentOldDW, Y^{k-1} in the sub old_dw
        eosOwner->computeSensibleEnergy( es_n, temp_n,
                              patch->getCellIterator(), patch, pOldDW,
                              FluidsBasedModel::YForm::OldPrimitive, indx );
        eosOwner->computeSensibleEnergy( es_km1, temp_km1,
                              patch->getCellIterator(), patch, old_dw,
                              FluidsBasedModel::YForm::OldPrimitive, indx );
      }

      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        IntVector c = *iter;

        double mass_n   = rho_n[c]   * vol;
        double mass_km1 = rho_km1[c] * vol;
        double mass_a0  = mass_adv0[c];
        double mass_s   = mass_sub[c];

        Vector mom_n   = vel_n[c]   * mass_n;
        Vector mom_km1 = vel_km1[c] * mass_km1;
        Vector mom_a0  = mom_adv0[c];
        Vector mom_s   = mom_sub[c];

        double spv_n   = sp_vol_n[c]   * mass_n;
        double spv_km1 = sp_vol_km1[c] * mass_km1;
        double spv_a0  = sp_vol_adv0[c];
        double spv_s   = sp_vol_sub[c];

        double ie_n   = eosOwner ? mass_n   * es_n[c]
                                 : mass_n   * cv_pNew[c] * temp_n[c];
        double ie_km1 = eosOwner ? mass_km1 * es_km1[c]
                                 : mass_km1 * cv_new[c]  * temp_km1[c];
        double ie_a0  = eng_adv0[c];
        double ie_s   = eng_sub[c];

        double E_n   = ie_n   + 0.5*mom_n.length2()   / mass_n;
        double E_km1 = ie_km1 + 0.5*mom_km1.length2() / mass_km1;
        double E_a0  = ie_a0  + 0.5*mom_a0.length2()  / mass_a0;
        double E_s   = ie_s   + 0.5*mom_s.length2()   / mass_s;

        double mass_k = mass_n + (1.0-th)*(mass_a0 - mass_n) + th*(mass_s - mass_km1);
        Vector mom_k  = mom_n  + (mom_a0 - mom_n)*(1.0-th)    + (mom_s - mom_km1)*th;
        double spv_k  = spv_n  + (1.0-th)*(spv_a0 - spv_n)    + th*(spv_s - spv_km1);
        double E_k    = E_n    + (1.0-th)*(E_a0 - E_n)        + th*(E_s - E_km1);

        mass_sub[c]   = mass_k;
        mom_sub[c]    = mom_k;
        sp_vol_sub[c] = spv_k;
        // internal energy from the blended total energy and momentum
        eng_sub[c]    = E_k - 0.5*mom_k.length2()/mass_k;
      }
    }  // matl loop

    //__________________________________
    //  Species: same blend of mass*Y
    int idx = 0;
    for( auto& model : d_ice->d_models ){
      FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
      if( fb_model ){
        for( auto& tvar : fb_model->d_transVars ){
          const VarLabel* adv0 = pitchTvarAdv0Label(idx);

          for(int m=0;m<tvar->matls->size();m++){
            int indx = tvar->matls->get(m);

            constCCVariable<double> Y_n, Y_km1, var_adv0, rho_n2, rho_km1_2;
            pOldDW->get( Y_n,       tvar->var,       indx, patch, m_gn,0 );
            old_dw->get( Y_km1,     tvar->var,       indx, patch, m_gn,0 );
            pNewDW->get( var_adv0,  adv0,            indx, patch, m_gn,0 );
            pOldDW->get( rho_n2,    lb->rho_CCLabel, indx, patch, m_gn,0 );
            old_dw->get( rho_km1_2, lb->rho_CCLabel, indx, patch, m_gn,0 );

            CCVariable<double> var_sub;
            new_dw->getModifiable( var_sub, tvar->var_adv, indx, patch );

            for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
              IntVector c = *iter;

              double mass_n   = rho_n2[c]    * vol;
              double mass_km1 = rho_km1_2[c] * vol;

              double sp_n   = mass_n   * Y_n[c];
              double sp_km1 = mass_km1 * Y_km1[c];
              double sp_a0  = var_adv0[c];
              double sp_s   = var_sub[c];

              var_sub[c] = sp_n + (1.0-th)*(sp_a0 - sp_n) + th*(sp_s - sp_km1);
            }
          }
        }
      }
    }
  }  // patch loop
}

//  The least gas a cell holds at either end of the step
static void pitchLeastGas( const Patch                   * patch,
                           const constCCVariable<double> & vol_frac,
                           const constCCVariable<double> & roomEnd,
                           const bool                      isMoving,
                           CCVariable<double>            & leastGas )
{
  leastGas.copyData( vol_frac );
  if( !isMoving ){
    return;
  }
  for( CellIterator iter = patch->getCellIterator(); !iter.done(); iter++ ){
    const IntVector& c = *iter;
    leastGas[c] = std::min( vol_frac[c], roomEnd[c] );
  }
}

/* _____________________________________________________________________
 Task:      SPICE::pitchResidual
 Purpose:   PITCH sub-graph: max over interior cells of
            max(|rho_new-rho_old|/rho_new, |T_new-T_old|/T_new)
_____________________________________________________________________  */
void SPICE::pitchResidual(const ProcessorGroup  *,
                         const PatchSubset     * patches,
                         const MaterialSubset  * matls,
                         DataWarehouse         * old_dw,
                         DataWarehouse         * new_dw)
{
  double residual = 0.0;

  DataWarehouse* pNewDW = d_ice->d_with_mpm ? new_dw->getOtherDataWarehouse(Task::ParentNewDW)
                                     : nullptr;
  //  cut cells are reset before each outer iteration, leave them out of the residual
  const double fSolid = 1.0 - d_ktSolidCellFrac;

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);

    printTask(patches, patch, m_spice_tasks, "SPICE::pitchResidual" );

    for(int m=0;m<matls->size();m++){
      int indx = matls->get(m);

      constCCVariable<double> rho_old, temp_old, rho_new, temp_new;
      old_dw->get( rho_old,  lb->rho_CCLabel,  indx, patch, m_gn,0 );
      old_dw->get( temp_old, lb->temp_CCLabel, indx, patch, m_gn,0 );
      new_dw->get( rho_new,  lb->rho_CCLabel,  indx, patch, m_gn,0 );
      new_dw->get( temp_new, lb->temp_CCLabel, indx, patch, m_gn,0 );

      constCCVariable<double> vol_frac, roomEnd;
      CCVariable<double> leastGas;
      if( d_ice->d_with_mpm ){
        pNewDW->get( vol_frac, lb->vol_frac_CCLabel, indx, patch, m_gn,0 );
        if( d_ktInterfaceDA ){
          pNewDW->get( roomEnd, Slb->cutRoomEnd_CCLabel, indx, patch, m_gn,0 );
        }
        new_dw->allocateTemporary( leastGas, patch );
        pitchLeastGas( patch, vol_frac, roomEnd, d_ktInterfaceDA, leastGas );
      }

      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        IntVector c = *iter;

        if( d_ice->d_with_mpm && leastGas[c] < fSolid ){
          continue;
        }

        double rRho  = std::fabs(rho_new[c]  - rho_old[c] ) / rho_new[c];
        double rTemp = std::fabs(temp_new[c] - temp_old[c]) / temp_new[c];

        residual = std::max( residual, std::max(rRho, rTemp) );
      }
    }
  }

  new_dw->put( max_vartype(residual), Slb->pitchResidualLabel );
}

//  Replace q by its time-n value in solid cells of subOldDW.
//  q may share memory with ParentNewDW (transferFrom), so put a fresh copy.
template<class T>
static void pitchRestoreSolidCells( const Patch                  * patch,
                                     const VarLabel               * label,
                                     const int                      indx,
                                     const CCVariable<double>     & leastGas,
                                     const double                   fSolid,
                                     DataWarehouse                * pOldDW,
                                     DataWarehouse                * subOldDW )
{
  constCCVariable<T> q_n, q_k;
  pOldDW->get(   q_n, label, indx, patch, Ghost::None, 0 );
  subOldDW->get( q_k, label, indx, patch, Ghost::None, 0 );

  CCVariable<T> q;
  q.allocate( q_k.getLowIndex(), q_k.getHighIndex() );
  q.copyData( q_k );

  for( CellIterator iter = patch->getExtraCellIterator(); !iter.done(); iter++ ){
    const IntVector& c = *iter;
    if( leastGas[c] < fSolid ){
      q[c] = q_n[c];
    }
  }

  subOldDW->put( q, label, indx, patch, true );   // replace
}

/* _____________________________________________________________________
 Task:      SPICE::pitchRestartSolidCells
 Purpose:   FSPICE: reset the ICE material's state in solid and cut cells of the sub OldDW
            to time n before each outer iteration
_____________________________________________________________________  */
void SPICE::pitchRestartSolidCells( const PatchSubset    * patches,
                                   const MaterialSubset * ice_mss,
                                   DataWarehouse        * pOldDW,
                                   DataWarehouse        * pNewDW,
                                   DataWarehouse        * subOldDW )
{
  const double fSolid = 1.0 - d_ktSolidCellFrac;   // below this: solid cell

  d_pitchSched->setInitTimestep(true);

  for( int p = 0; p < patches->size(); p++ ){
    const Patch* patch = patches->get(p);

    for( int m = 0; m < ice_mss->size(); m++ ){
      const int indx = ice_mss->get(m);

      constCCVariable<double> vol_frac, roomEnd;   // first pass's values
      pNewDW->get( vol_frac, lb->vol_frac_CCLabel, indx, patch, Ghost::None, 0 );
      if( d_ktInterfaceDA ){
        pNewDW->get( roomEnd, Slb->cutRoomEnd_CCLabel, indx, patch, Ghost::None, 0 );
      }
      CCVariable<double> leastGas;
      subOldDW->allocateTemporary( leastGas, patch );
      pitchLeastGas( patch, vol_frac, roomEnd, d_ktInterfaceDA, leastGas );

      pitchRestoreSolidCells<double>( patch, lb->rho_CCLabel,    indx, leastGas, fSolid, pOldDW, subOldDW );
      pitchRestoreSolidCells<double>( patch, lb->temp_CCLabel,   indx, leastGas, fSolid, pOldDW, subOldDW );
      pitchRestoreSolidCells<double>( patch, lb->sp_vol_CCLabel, indx, leastGas, fSolid, pOldDW, subOldDW );
      pitchRestoreSolidCells<Vector>( patch, lb->vel_CCLabel,    indx, leastGas, fSolid, pOldDW, subOldDW );

      //  The pressure too: in a solid cell EqPress returns about the pressure it starts from
      if( m == 0 ){
        const int press_indx = d_ice->d_press_matl->get(0);
        pitchRestoreSolidCells<double>( patch, lb->press_CCLabel, press_indx, leastGas, fSolid, pOldDW, subOldDW );
      }

      for( auto& model : d_ice->d_models ){
        FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
        if( fb_model ){
          for( auto& tvar : fb_model->d_transVars ){
            if( tvar->matls->contains(indx) ){
              pitchRestoreSolidCells<double>( patch, tvar->var, indx, leastGas, fSolid, pOldDW, subOldDW );
            }
          }
        }
      }
    }
  }

  d_pitchSched->setInitTimestep(false);
}


/* _____________________________________________________________________
 Task:      SPICE::pitchOuterLoop
 Purpose:   Run d_pitchSched for the outer iterations k=1..nOuter-1, starting from the
            main graph's primitives, and copy the final iterate's primitives back
_____________________________________________________________________  */
void
SPICE::pitchOuterLoop( const ProcessorGroup * pg,
                      const PatchSubset    * patches,
                      const MaterialSubset * /*matls*/,
                      DataWarehouse        * ParentOldDW,
                      DataWarehouse        * ParentNewDW,
                      LevelP                 level )
{
  if( d_pitchOuter < 2 ){
    return;
  }

  // The step is already rejected: skip the outer iterations.  All ranks must agree,
  // the sub-graph execute is collective.
  int localSkip = ( ParentNewDW->recomputeTimeStep() || ParentNewDW->abortTimeStep() ) ? 1 : 0;
  int skip      = 0;
  Uintah::MPI::Allreduce( &localSkip, &skip, 1, MPI_INT, MPI_MAX, pg->getComm() );
  if( skip ){
    return;
  }

  const GridP grid = level->getGrid();

  DataWarehouse::ScrubMode ParentOldDW_scrubmode =
                           ParentOldDW->setScrubbing(DataWarehouse::ScrubNone);
  DataWarehouse::ScrubMode ParentNewDW_scrubmode =
                           ParentNewDW->setScrubbing(DataWarehouse::ScrubNone);

  const PatchSubset* patch_sub = patches;
  const MaterialSet* ice_matls = m_materialManager->allMaterials( "ICE" );
  const MaterialSubset* ice_mss = ice_matls->getUnion();

  d_pitchSched->setParentDWs(ParentOldDW, ParentNewDW);
  d_pitchSched->advanceDataWarehouse(grid);

  if( d_recompilePitchSched ){
    d_pitchSched->initialize(3, 1);
    // custom BC tasks before the chain, as in scheduleTimeAdvance
    scheduleTasks_CustomBCs(   d_pitchSched, level,  ice_matls, lb, d_ice->d_BC_globalVars );
    if( d_pitchChainHook ){
      d_pitchChainHook( d_pitchSched, level );   // FSPICE: gas-only chain, frozen solid
    } else {
      scheduleFluidChain(               d_pitchSched, level,  true );
    }
    schedulePitchBlend(                d_pitchSched, level,  ice_matls );
    // conservedtoPrimitive_Vars tests for the string "afterAdvection".
    // ice_matls: the MPM materials must not get temp_CC/vel_CC/mach here.
    d_ice->scheduleConservedtoPrimitive_Vars(  d_pitchSched, level->eachPatch(),
                                        ice_mss, ice_matls, "afterAdvection" );
    scheduleCutInflowBC(               d_pitchSched, level->eachPatch(), ice_matls );
    schedulePitchResidual(             d_pitchSched, level,  ice_matls );
    d_pitchSched->compile();
    d_recompilePitchSched = false;
  }

  // fill slot 3 with the main graph's primitives
  d_pitchSched->setInitTimestep(true);
  d_pitchSched->advanceDataWarehouse(grid);

  DataWarehouse* seedDW = d_pitchSched->get_dw(3);

  seedDW->transferFrom( ParentNewDW, lb->rho_CCLabel,        patch_sub, ice_mss );
  seedDW->transferFrom( ParentNewDW, lb->vel_CCLabel,        patch_sub, ice_mss );
  seedDW->transferFrom( ParentNewDW, lb->temp_CCLabel,       patch_sub, ice_mss );
  seedDW->transferFrom( ParentNewDW, lb->sp_vol_CCLabel,     patch_sub, ice_mss );
  seedDW->transferFrom( ParentNewDW, lb->press_CCLabel,      patch_sub, d_ice->d_press_matl );
  seedDW->transferFrom( ParentNewDW, lb->speedSound_CCLabel, patch_sub, ice_mss );
  seedDW->transferFrom( ParentNewDW, lb->specific_heatLabel, patch_sub, ice_mss );
  // needed from OldDW by LODI and gasCombustion
  seedDW->transferFrom( ParentNewDW, lb->vol_frac_CCLabel,   patch_sub, ice_mss );

  for( auto& model : d_ice->d_models ){
    FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
    if( fb_model ){
      for( auto& tvar : fb_model->d_transVars ){
        seedDW->transferFrom( ParentNewDW, tvar->var, patch_sub, tvar->matls );
      }
    }
  }

  d_pitchSched->setInitTimestep(false);

  double residual = 0.0;

  for (int k = 1; k < d_pitchOuter; k++) {

    d_pitchSched->advanceDataWarehouse(grid);

    DataWarehouse* subOldDW = d_pitchSched->get_dw(2);
    DataWarehouse* subNewDW = d_pitchSched->get_dw(3);

    // re-put every outer iteration, needs the init flag
    timeStep_vartype timeStepVar;
    simTime_vartype  simTimeVar;
    delt_vartype     delTVar;
    ParentOldDW->get( timeStepVar, lb->timeStepLabel );
    ParentOldDW->get( simTimeVar,  lb->simulationTimeLabel );
    ParentOldDW->get( delTVar,     lb->delTLabel, level.get_rep() );
    // for k >= 2, subOldDW is the previous iteration's NewDW, finalized by execute()
    const bool subOldDW_wasFinalized = subOldDW->isFinalized();
    if( subOldDW_wasFinalized ){
      subOldDW->unfinalize();
    }

    d_pitchSched->setInitTimestep(true);
    subOldDW->put( timeStepVar, lb->timeStepLabel );
    subOldDW->put( simTimeVar,  lb->simulationTimeLabel );
    subOldDW->put( delTVar,     lb->delTLabel, level.get_rep() );
    d_pitchSched->setInitTimestep(false);

    subOldDW->setScrubbing(DataWarehouse::ScrubNone);
    subNewDW->setScrubbing(DataWarehouse::ScrubNone);

    if( d_ice->d_with_mpm ){
      // FSPICE: cells containing solid restart from their time-n state
      pitchRestartSolidCells( patch_sub, ice_mss, ParentOldDW, ParentNewDW, subOldDW );
    }
    //  after the restart's puts
    if( subOldDW_wasFinalized ){
      subOldDW->refinalize();
    }

    d_pitchSched->execute();

    max_vartype residualVar;
    subNewDW->get( residualVar, Slb->pitchResidualLabel );
    residual = residualVar;

    if( pg->myRank() == 0 ){
      DOUT( m_spice_pitch, "  PITCH outer iteration " << k << " of "
            << (d_pitchOuter - 1) << "   timestep " << timeStepVar
            << "   residual " << residual );
    }

    // forward a timestep-recompute request out of the sub-graph
    bool_or_vartype recomputeVar(false);
    if( subNewDW->exists( VarLabel::find(recomputeTimeStep_name) ) ){
      subNewDW->get( recomputeVar, VarLabel::find(recomputeTimeStep_name) );
      if( recomputeVar ){
        ParentNewDW->put( bool_or_vartype(true),
                          VarLabel::find(recomputeTimeStep_name) );
        ParentOldDW->setScrubbing(ParentOldDW_scrubmode);
        ParentNewDW->setScrubbing(ParentNewDW_scrubmode);
        return;
      }
    }

    // forward an abort request out of the sub-graph
    bool_or_vartype abortVar(false);
    if( subNewDW->exists( VarLabel::find(abortTimeStep_name) ) ){
      subNewDW->get( abortVar, VarLabel::find(abortTimeStep_name) );
      if( abortVar ){
        ParentNewDW->put( bool_or_vartype(true),
                          VarLabel::find(abortTimeStep_name) );
      }
    }

    if( d_pitchTol > 0.0 && residual < d_pitchTol ){
      break;
    }
  }

  // copy the final outer iterate's primitives back to the main graph
  DataWarehouse* subNewDW = d_pitchSched->get_dw(3);

  for (int p = 0; p < patches->size(); p++) {
    const Patch* patch = patches->get(p);

    for (int m = 0; m < ice_mss->size(); m++) {
      int indx = ice_mss->get(m);

      constCCVariable<double> rho, temp, sp_vol, mach;
      constCCVariable<Vector> vel;
      subNewDW->get( rho,    lb->rho_CCLabel,    indx, patch, m_gn, 0 );
      subNewDW->get( vel,    lb->vel_CCLabel,    indx, patch, m_gn, 0 );
      subNewDW->get( temp,   lb->temp_CCLabel,   indx, patch, m_gn, 0 );
      subNewDW->get( sp_vol, lb->sp_vol_CCLabel, indx, patch, m_gn, 0 );
      subNewDW->get( mach,   lb->machLabel,      indx, patch, m_gn, 0 );

      CCVariable<double> rho_out, temp_out, sp_vol_out, mach_out;
      CCVariable<Vector> vel_out;
      ParentNewDW->getModifiable( rho_out,    lb->rho_CCLabel,    indx, patch );
      ParentNewDW->getModifiable( vel_out,    lb->vel_CCLabel,    indx, patch );
      ParentNewDW->getModifiable( temp_out,   lb->temp_CCLabel,   indx, patch );
      ParentNewDW->getModifiable( sp_vol_out, lb->sp_vol_CCLabel, indx, patch );
      ParentNewDW->getModifiable( mach_out,   lb->machLabel,      indx, patch );

      for (CellIterator iter(patch->getExtraCellIterator()); !iter.done(); iter++) {
        IntVector c = *iter;
        rho_out[c]    = rho[c];
        vel_out[c]    = vel[c];
        temp_out[c]   = temp[c];
        sp_vol_out[c] = sp_vol[c];
        mach_out[c]   = mach[c];
      }
    }
  }

  for (int p = 0; p < patches->size(); p++) {
    const Patch* patch = patches->get(p);

    for (int m = 0; m < d_ice->d_press_matl->size(); m++) {
      int indx = d_ice->d_press_matl->get(m);

      constCCVariable<double> press;
      subNewDW->get( press, lb->press_CCLabel, indx, patch, m_gn, 0 );

      CCVariable<double> press_out;
      ParentNewDW->getModifiable( press_out, lb->press_CCLabel, indx, patch );

      for (CellIterator iter(patch->getExtraCellIterator()); !iter.done(); iter++) {
        IntVector c = *iter;
        press_out[c] = press[c];
      }
    }
  }

  for( auto& model : d_ice->d_models ){
    FluidsBasedModel* fb_model = dynamic_cast<FluidsBasedModel*>( model );
    if( fb_model ){
      for( auto& tvar : fb_model->d_transVars ){

        for (int p = 0; p < patches->size(); p++) {
          const Patch* patch = patches->get(p);

          for (int mm = 0; mm < tvar->matls->size(); mm++) {
            int tindx = tvar->matls->get(mm);

            constCCVariable<double> var_sub;
            subNewDW->get( var_sub, tvar->var, tindx, patch, m_gn, 0 );

            CCVariable<double> var_out;
            ParentNewDW->getModifiable( var_out, tvar->var, tindx, patch );

            for (CellIterator iter(patch->getExtraCellIterator()); !iter.done(); iter++) {
              IntVector c = *iter;
              var_out[c] = var_sub[c];
            }
          }
        }
      }
    }
  }

  ParentOldDW->setScrubbing(ParentOldDW_scrubmode);
  ParentNewDW->setScrubbing(ParentNewDW_scrubmode);
}

