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
//
//  The task bodies below marked "Copied from ICE::<name>" started as the
//  ICE code of the PIMPLE/KT development (commit 0cb7e2c071 plus the pure
//  ICE parts of 4bd76cca21 and c7ccb2c5a6).  Keep them diffable against
//  their ICE originals so ICE fixes can be ported.

#include <CCA/Components/SPICE/SPICE.h>
#include <CCA/Components/SPICE/Advection/CentralUpwindAdvector.h>
#include <CCA/Components/SPICE/Advection/InterfaceSecondOrderAdvector.h>
//  ICE/Advection/SecondOrderBase.h #defines d_SMALL_NUM, which would clobber
//  the d_SMALL_NUM members declared in ICE.h and ExchangeModel.h below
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
  const int outflowBit = 64;         // cutOpenFaces_CC: gas leaves the domain by a face of the cell (bits 1 to 32: its open faces)
  Dout m_spice_tasks(  "SPICE_tasks",  "SPICE", "Print task scheduling & execution", false );
  Dout m_spice_pitch( "SPICE_PITCH", "SPICE", "Print PITCH outer-loop iteration residual", false );
  Dout m_spice_pressWork( "SPICE_pressWork", "SPICE", "Check the pressure work's face volume flux against the pressure equation (term2)", false );

  //  FSPICE no-penetration face partition: hand the per-face override to
  //  whichever advector carries this material's vol_frac (the KT advector
  //  for the gas, the SecondOrder copy for MPM materials).  nullptr clears it.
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
  //  ICE shares SPICE's material manager, as it does with MPMICE
  d_ice = scinew ICE( myworld, m_materialManager );
  lb    = d_ice->lb;
  Slb   = scinew SPICELabel();
}

//______________________________________________________________________
//
SPICE::~SPICE()
{
  //  the PITCH sub-graph holds tasks bound to both SPICE and d_ice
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
//  Advection operator factory handed to ICE.  ICE calls it from its own
//  problemSetup with the <CFD><SPICE> block.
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
  //  CentralUpwind.  Same attribute handling as ICE's AdvectionFactory,
  //  plus the optional limiter.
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
  //  Set up ICE the way MPMICE does: hand it this component's ports, let
  //  the base class read the <Time>/<AMR> settings into it, then point it
  //  at the <CFD><SPICE> block and at SPICE's advection factory.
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
  //  CentralUpwind (Kurganov-Tadmor) options.  createAdvector() already
  //  validated the <advection> attributes.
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
    //  Optional <CentralUpwind> block with the Kurganov-Tadmor scheme details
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
    //  Gas-solid interface (MPM materials, FSPICE).
    //  The solid's volume fraction follows where its particles are (FSPICE::
    //  interpolateNCToCC_0 takes it from solidVolFracP_CC), so a wall cell is
    //  solid and the cell in front of it is gas.  Coupling:
    //   - ICE's scalar exchange (K, H theta^g theta^s) where the gas is the
    //     solid's trace placeholder (or the equilibration's mixture fallback),
    //     none in a cut cell with real gas (InterfaceScalarExch::lockWeight);
    //     the face exchange gives the surface face the solid's normal velocity;
    //   - shear and heat across the surface face, which the harmonic-mean face
    //     coefficients cannot carry (the solid cell holds only trace gas):
    //     SPICE::interfaceShear and SPICE::interfaceConduction, the gas side
    //     over the distance from its centroid to the surface, the solid side
    //     likewise, booked equal and opposite;
    //   - in a cell a surface cuts, the gas's own pressure force and pressure
    //     work (accumulateMomentumSourceSinks, accumulateEnergySourceSinks).
    //  interfaceTransport: how gas crosses a face that touches a solid cell
    //    upwind        : stock, the donor cell's average composition crosses
    //    donorAcceptor : the cut-cell (embedded boundary) form: aperture
    //                    fluxes, small-cell mixing, dead cells, see
    //                    SPICE::computeCentralFluxes (the name is historical)
    //  <interfaceExchange> and <interfaceShear> (the earlier layer models) no
    //  longer exist.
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

    //  Convert the strings to enums once here so the per-face math never
    //  re-parses strings.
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
  //  Bulletproofing that needs ICE's setup (impICE, materials, models)
  if( m_materialManager->getNumMatls( "MPM" ) > 0 && !d_hostedByFSPICE ){
    throw ProblemSetupException(
      "\n ERROR: SPICE does not support MPM materials (use FSPICE)\n", __FILE__, __LINE__);
  }

  //  SPICE is a single-fluid code: one ICE material, with any species carried
  //  as transported scalars (e.g. gasCombustion), as in reactingPimpleCentralFoam.
  //  The KT face reconstruction and the PITCH blend are single-material, and
  //  the multi-material f_theta split of the pressure work is untested here.
  //  Use ICE for multi-material problems.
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

    // The PITCH sub-graph re-runs scheduleFluidChain() and recomputes the
    // LODI maxMach_<face> values, but not the turbulence variance, which
    // scheduleTimeAdvance computes outside the fluid chain.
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

    //  MPM materials' vol_frac in the pressure equation keeps a SecondOrder
    //  advector (KT applies to the gas only).  With the KT advector, gas
    //  stayed trapped inside a moving piston.
    if( m_materialManager->getNumMatls( "MPM" ) > 0 ){
      d_mpmAdvector = scinew InterfaceSecondOrderAdvector();
    }
  }

  //__________________________________
  //  FSPICE: ICE's scalar exchange applied to the mass each material really has
  //  in the cell (InterfaceScalarExch: the solid's volume fraction follows its
  //  particles, its Lagrangian cell mass is the MPMICE node average)
  if( m_materialManager->getNumMatls( "MPM" ) > 0 ){
#ifndef NO_MPM
    if( dynamic_cast<ExchangeModels::ScalarExch*>( d_ice->d_exchModel ) == nullptr ){
      throw ProblemSetupException(
        "\n ERROR: FSPICE needs the scalar exchange model\n", __FILE__, __LINE__);
    }

    //  the <MaterialProperties> block ICE built its exchange model from
    ProblemSpecP matProp_ps = prob_spec->findBlockWithOutAttribute("MaterialProperties");
    if( !matProp_ps && restart_prob_spec ){
      matProp_ps = restart_prob_spec->findBlockWithOutAttribute("MaterialProperties");
    }

    ExchangeModels::InterfaceScalarExch* exch =
      scinew ExchangeModels::InterfaceScalarExch( matProp_ps, m_materialManager, true );
    exch->problemSetup( matProp_ps );
    exch->setCoveredSolid( d_ktCoveredSolid );

    //  the same fluids-based models ICE handed its exchange model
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
  //  PITCH outer-loop sub-scheduler, created exactly like ICE's implicit
  //  pressure sub-scheduler.
  if( d_pitchOuter > 1 ){
    d_pitchSched = m_scheduler->createSubScheduler();
    d_pitchSched->initialize(3,1);
    d_pitchSched->clearMappings();
    d_pitchSched->mapDataWarehouse( Task::ParentOldDW, 0 );
    d_pitchSched->mapDataWarehouse( Task::ParentNewDW, 1 );
    d_pitchSched->mapDataWarehouse( Task::OldDW,       2 );
    d_pitchSched->mapDataWarehouse( Task::NewDW,       3 );
    // single-level convention (matches SchedulerCommon's own default
    // mapping): Coarse == Old/New so getSubCycleProgress() degenerates
    // safely.
    d_pitchSched->mapDataWarehouse( Task::CoarseOldDW, 2 );
    d_pitchSched->mapDataWarehouse( Task::CoarseNewDW, 3 );

    d_recompilePitchSched = true;

    //  One "*_adv0" capture label per transported variable, in the nested
    //  (model, transported variable) order every loop over d_models uses.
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

  //  steps D1/D2: the cut cells' hybrid update with redistribution
  //  (redistributeCutCells), at static walls (D1) and at slowly moving ones (D2)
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
//  Forwarded to ICE unchanged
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
           Copied from ICE::scheduleTimeAdvance (keep the two in step).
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
    // snapshot the k=0 (main graph) advected conserved state so the outer
    // loop's sub-graph can read it from ParentNewDW without also modifying
    // the same label (mass_adv/mom_adv/eng_adv/sp_vol_adv/tvar->var_adv)
    // in its own NewDW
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
 Purpose:  Schedule the fluid-dynamics portion of a single timestep, from
           the thermo/transport properties through the advection step,
           so it can be scheduled again for the PITCH outer loop.

           ICE tasks are scheduled through d_ice.  The tasks SPICE owns are
           scheduled here; computeVel_FC, computePressFC and
           computeDelPressAndUpdatePressCC schedule the SPICE copy only when
           the Kurganov-Tadmor option that changes them is on, and ICE's
           otherwise (see SPICE::scheduleComputeVel_FC).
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

  // KT own/nei weights (alphaOwn, aSf, kappa): pure functions of
  // rho_CC/speedSound_CC/vel_CC, so they can be computed as soon as the
  // equilibration pressure step has produced rho_CC/speedSound_CC.
  scheduleComputeCentralWeights(                 sched, patches, ice_matls);

  d_ice->scheduleComputeTempFC(                  sched, patches, ice_mss,
                                                                 mpm_mss,
                                                                 all_matls);

  if( !inOuterLoop ){
    // chemistry/model sources are evaluated once per timestep, before the
    // PITCH outer loop (reactingPimpleCentralFoam: reaction->correct()
    // precedes pimple.loop())
    d_ice->scheduleComputeModelSources(          sched, level,   all_matls);
  }
  else {
    // PITCH outer iterations k>=1: model sources are FROZEN at the k=0
    // value -- copy them from ParentNewDW instead of recomputing them.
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

  // KT per-face mass fluxes (phiOwn, phiNei) and the KT volumetric face
  // velocity: need uvel_FCME (just computed above) and the weights from
  // scheduleComputeCentralWeights.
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
_____________________________________________________________________*/
//  Copied from ICE::scheduleComputeVel_FC and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
void SPICE::scheduleComputeVel_FC(SchedulerP            & sched,
                                const PatchSet        * patches,
                                const MaterialSubset  * ice_mss,
                                const MaterialSubset  * mpm_mss,
                                const MaterialSubset  * press_mss,
                                const MaterialSet     * all_matls)
{
  //  ICE's task unless the KT face velocity is on.  The flags are fixed at
  //  problemSetup, so the main graph and the PITCH sub-graph (and FSPICE)
  //  always choose the same way.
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

  // KT face velocity: the own/nei stencil reads vel_CC two cells out, so
  // use 2 ghost cells when it is on.  Must match the get() in
  // SPICE::computeVel_FC.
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

  //  the quadratic wall fit (CutWallFit.h)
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
Purpose:  Compute the per-face Kurganov-Tadmor weights (alphaOwn, aSf)
          and the blending function kappa (PDF Section 4).  Scheduled
          after the equilibration pressure and before computeVel_FC,
          which uses alphaOwn.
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

  // same vel_CC source (OldDW) that computeVel_FC uses for ICE matls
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
    // FSPICE: open-face weight from the ICE material's volume fraction
    t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel, m_gac,1 );
    t->computesVar( Slb->ktOpen_FCXLabel );
    t->computesVar( Slb->ktOpen_FCYLabel );
    t->computesVar( Slb->ktOpen_FCZLabel );
  }

  sched->addTask(t, patches, ice_matls);
}

/* _____________________________________________________________________
Task:     SPICE::scheduleComputeCentralFluxes--
Purpose:  Compute the KT per-face mass fluxes (phiOwn, phiNei) and the
          KT face velocity ktUvol_FC (PDF Section 5) from uvel_FCME and
          the computeCentralWeights output.  Scheduled after
          sched_AddExch_VelFC and before the pressure update.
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

  // donorAcceptor caps a donor's gas outflow by its total outflux volume,
  // so it needs the face velocities around a ghost donor cell too.  The
  // cut-cell classes (small, target, dead, room) reach 4 cells out of the
  // patch: a ghost donor's mixing share (mixedOut) -> its target's fill demand
  // (fillDemand) -> that target's small neighbours -> their open area
  // (feedArea) -> target -> roomNext.  Their inputs come with
  // m_nCutGhost layers (review.md item 1: they were read past a 2-layer window).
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
    t->requiresVar( Task::OldDW, lb->rho_CCLabel,             m_gac,m_nCutGhost );   // transfers: time-n mass
    //  the gas's pressure and sound speed: the face velocity's answer to a pressure jump
    t->requiresVar( Task::NewDW, lb->press_equil_CCLabel, d_ice->d_press_matl, Task::OutOfDomain, m_gac,2 );
    t->requiresVar( Task::NewDW, lb->speedSound_CCLabel,      m_gac,2 );
    //  the quadratic wall fit (CutWallFit.h)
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
    if( d_cutRedistribute ){                     // step D: the classes redistributeCutCells reads
      t->computesVar( Slb->cutRoomNext_CCLabel );
      t->computesVar( Slb->cutRedistClass_CCLabel );
      t->computesVar( Slb->cutOpenFaces_CCLabel );
      t->computesVar( Slb->sliverOut_CCLabel );
      t->requiresVar( Task::OldDW, lb->vel_CCLabel, m_gac, 2 );        // the gas's speed at a sliver's open faces
    }
  }

  sched->addTask(t, patches, ice_matls);
}

/* _____________________________________________________________________
 Task:      SPICE::scheduleComputeDelPressAndUpdatePressCC--
 Purpose:   Compute the change in pressure (delP) and add it to the
            equilibration pressure.  Note there could be a change in pressure
            due to changes in mass.
_____________________________________________________________________*/
//  Copied from ICE::scheduleComputeDelPressAndUpdatePressCC and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
void SPICE::scheduleComputeDelPressAndUpdatePressCC(SchedulerP            & sched,
                                                  const PatchSet        * patches,
                                                  const MaterialSubset  * press_matl,
                                                  const MaterialSubset  * ice_matls,
                                                  const MaterialSubset  * mpm_matls,
                                                  const MaterialSet     * matls)
{
  //  ICE's task unless KT is on (see scheduleComputeVel_FC)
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
    // KT acoustic-dissipation term for the pEqn's convective term: same
    // ghost as uvel_FCME above, since computeCentralFluxes fills
    // ktUvol_FC over the same face range as computeVel_FC/uvel_FCME.
    task->requiresVar( Task::NewDW, Slb->ktUvol_FCXLabel, ice_matls, m_gac,2 );
    task->requiresVar( Task::NewDW, Slb->ktUvol_FCYLabel, ice_matls, m_gac,2 );
    task->requiresVar( Task::NewDW, Slb->ktUvol_FCZLabel, ice_matls, m_gac,2 );
  }

  if( d_ktInterfaceDA ){
    // no-penetration gas share of each interface face flux; gac 2 (as for
    // uvel_FCME) so the high face of the patch's last cell is fetched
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

  //  the pressure equation's face volume flux, for the pressure work
  //  (accumulateEnergySourceSinks, PressureWorkFix.md)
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
_____________________________________________________________________*/
//  Copied from ICE::scheduleComputePressFC and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
void SPICE::scheduleComputePressFC( SchedulerP          & sched,
                                  const PatchSet      * patches,
                                  const MaterialSubset* press_matl,
                                  const MaterialSet   * matls)
{
  //  ICE's task unless the KT face pressure is on (see scheduleComputeVel_FC)
  if( !( d_useCentralUpwind && d_ktFacePress ) ){
    d_ice->scheduleComputePressFC( sched, patches, press_matl, matls );
    return;
  }

  printSchedule( patches, m_spice_tasks, " SPICE::scheduleComputePressFC" );

  Task* task = scinew Task("SPICE::computePressFC",
                     this, &SPICE::computePressFC);

  Task::MaterialDomainSpec oims = Task::OutOfDomain;  //outside of ice matlSet.

  // KT face pressure: the own/nei stencil reads press_CC two cells out,
  // so use 2 ghost cells when it is on.  Must match the get() in
  // SPICE::computePressFC.
  int pressCCGhostCells = ( d_useCentralUpwind && d_ktFacePress ) ? 2 : 1;
  task->requiresVar( Task::NewDW,lb->press_CCLabel,   press_matl,oims, m_gac,pressCCGhostCells );
  task->requiresVar( Task::NewDW,lb->sum_rho_CCLabel, press_matl,oims, m_gac,1 );

  if( d_useCentralUpwind && d_ktFacePress ){
    // ktAlphaOwn is an ICE-material variable while press_CC/press_FC use
    // the pressure material, so it needs its own out-of-domain subset.
    task->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCXLabel, d_ktICE_matl, oims, m_gn,0 );
    task->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCYLabel, d_ktICE_matl, oims, m_gn,0 );
    task->requiresVar( Task::NewDW, Slb->ktAlphaOwn_FCZLabel, d_ktICE_matl, oims, m_gn,0 );
    if( d_ice->d_with_mpm ){
      task->requiresVar( Task::NewDW, Slb->ktOpen_FCXLabel, d_ktICE_matl, oims, m_gn,0 );
      task->requiresVar( Task::NewDW, Slb->ktOpen_FCYLabel, d_ktICE_matl, oims, m_gn,0 );
      task->requiresVar( Task::NewDW, Slb->ktOpen_FCZLabel, d_ktICE_matl, oims, m_gn,0 );
    }
    //  FSPICE cut cells (step A): the gas's face pressure at the open parts
    //  (a face variable "around cells, 1" is only the patch's own faces; the parallel
    //  faces beside them, which cutFacePressure reads, need 2: with 1 they were missing at
    //  every patch edge and the face pressure stayed that of the face's centre there)
    if( d_ice->d_with_mpm && d_ktInterfaceDA ){
      task->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,          d_ktICE_matl, oims, m_gac,1 );
      task->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel,     d_ktICE_matl, oims, m_gac,2 );
      task->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel,     d_ktICE_matl, oims, m_gac,2 );
      task->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel,     d_ktICE_matl, oims, m_gac,2 );
      task->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCXLabel, d_ktICE_matl, oims, m_gn,0 );
      task->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCYLabel, d_ktICE_matl, oims, m_gn,0 );
      task->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCZLabel, d_ktICE_matl, oims, m_gn,0 );
      //  ... and the wall's pressure on a covered face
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
Purpose:  ICE::scheduleViscousShearStress plus
            - viscousHeat_CC: the viscous dissipation inside the gas (W per cell)
_____________________________________________________________________*/
//  Copied from ICE::scheduleViscousShearStress and modified for SPICE.  Keep it
//  diffable against the ICE original so ICE fixes can be ported.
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

    //  FSPICE: the no-slip solid surface in velTau (see SPICE::viscousShearStress)
    if( d_ice->d_with_mpm ){
      const MaterialSubset* mpm_mss = m_materialManager->allMaterials( "MPM" )->getUnion();
      t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, m_gac, 2 );
      if( d_ktInterfaceDA ){                                    // step C: cut-face weights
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
_____________________________________________________________________*/
//  Copied from ICE::scheduleAccumulateMomentumSourceSinks and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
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

  //  Wall shear (SPICE::interfaceShear): interface owners up to 3
  //  cells outside the patch, as interfaceConduction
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
    t->requiresVar( Task::OldDW, lb->vel_CCLabel,           ice_mss, m_gac, 5 );   // step C: wall stencil
    t->requiresVar( Task::OldDW, lb->rho_CCLabel,           ice_mss, m_gac, 2 );
    t->requiresVar( Task::NewDW, lb->viscosityLabel,        ice_mss, m_gac, 6 );
    t->requiresVar( Task::NewDW, lb->vel_CCLabel,           mpm_mss, m_gac, 4 );
  }

  //  FSPICE cut cells: the gas's pressure force over the open part of its cell
  if( d_ice->d_with_mpm && d_ktInterfaceDA ){
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel, ice_mss, m_gac, 1 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel, ice_mss, m_gac, 1 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel, ice_mss, m_gac, 1 );
    t->requiresVar( Task::NewDW, lb->press_CCLabel,         press_mss, oims, m_gac, 1 );   // step A: grad p
    t->requiresVar( Task::NewDW, lb->speedSound_CCLabel,    ice_mss, m_gn, 0 );            // step A: rho c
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
           Copied from ICE::scheduleAccumulateEnergySourceSinks: consistent
           pressure-work formulation only.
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

  //  the pressure equation's face volume flux (PressureWorkFix.md)
  if( d_useCentralUpwind && !d_ice->d_impICE ){
    //  SPICE's own pressure task stored it (computeDelPressAndUpdatePressCC)
    t->requiresVar( Task::NewDW, Slb->volFlux_FCXLabel, press_mss,oims, m_gac,1 );
    t->requiresVar( Task::NewDW, Slb->volFlux_FCYLabel, press_mss,oims, m_gac,1 );
    t->requiresVar( Task::NewDW, Slb->volFlux_FCZLabel, press_mss,oims, m_gac,1 );
  }
  else{
    //  ICE's pressure task (explicit without KT) or the implicit solve, which
    //  leaves the converged values in these: rebuilt in the task
    t->requiresVar( Task::NewDW, lb->uvel_FCMELabel,    m_gac,1 );
    t->requiresVar( Task::NewDW, lb->vvel_FCMELabel,    m_gac,1 );
    t->requiresVar( Task::NewDW, lb->wvel_FCMELabel,    m_gac,1 );
    t->requiresVar( Task::NewDW, lb->vol_fracX_FCLabel, m_gac,1 );
    t->requiresVar( Task::NewDW, lb->vol_fracY_FCLabel, m_gac,1 );
    t->requiresVar( Task::NewDW, lb->vol_fracZ_FCLabel, m_gac,1 );
  }
  //  SCI_DEBUG SPICE_pressWork: the flux against the pressure equation's
  //  dilatation.  Explicit only: impICE keeps the mass exchange term in term2.
  if( m_spice_pressWork.active() && !d_ice->d_impICE ){
    t->requiresVar( Task::NewDW, lb->term2Label,        press_mss,oims, m_gn,0 );
  }
  //  Wall shear: the shear's heat (SPICE::interfaceShear)
  const bool shear = d_ice->d_with_mpm;
  const int  gVel  = shear ? 5 : 1;   // step C: the wall stencil (interfaceShear)
  t->requiresVar( Task::OldDW, lb->vel_CCLabel,       ice_mss, m_gac,gVel );
  t->requiresVar( Task::NewDW, lb->f_theta_CCLabel,            m_gn );
  if(d_ice->d_with_mpm){
    //  MPM matls are part of the mixture W; their time n CC velocity is
    //  computed in the new DW by FSPICE::interpolateNCToCC_0
    t->requiresVar( Task::NewDW, lb->vel_CCLabel,     mpm_mss, m_gac,gVel );

    //  donorAcceptor: placeholder trace gas books no pressure work
    if( d_ktInterfaceDA ){
      t->requiresVar( Task::NewDW, Slb->solidInteriorP_CCLabel, ice_mss, m_gn );

      //  cut cells: the gas's own pressure work (apertures, its face share
      //  and face velocity, as the pressure equation used them)
      t->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCXLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCYLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->gasFaceFrac_FCZLabel, ice_mss, m_gac,1 );
      t->requiresVar( Task::NewDW, Slb->cutWallPress_CCLabel, ice_mss, m_gn,0 );   // step A: p_B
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
  //  Interface conduction (SPICE::interfaceConduction): interface
  //  owners up to 3 cells outside the patch, their nodes up to 4, the
  //  wall-property cell up to 6; pair conductances on nodes up to 2 cells out
  const bool cond = d_ice->d_with_mpm;
  const int  gWide = ( cond || shear ) ? 2 : 1;
  const int  gFar  = ( cond || shear ) ? 4 : 1;
  t->requiresVar( Task::OldDW, lb->temp_CCLabel,      ice_mss, m_gac,( cond || shear ) ? 5 : 1 );   // step C: wall stencil
  t->requiresVar( Task::NewDW, lb->thermalCondLabel,  ice_mss, m_gac,( cond || shear ) ? 6 : 1 );   // the wall-property cell: 6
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

  //  viscous dissipation inside the gas (SPICE::viscousShearStress)
  t->requiresVar( Task::NewDW, Slb->viscousHeat_CCLabel,       ice_mss, m_gn, 0 );

  t->computesVar( lb->int_eng_source_CCLabel );
  t->computesVar( lb->heatCond_src_CCLabel );
  if( cond ){
    t->computesVar( Slb->interfaceHeatRate_CCLabel, ice_mss );
  }
  if( d_cutRedistribute ){                     // a nearly closed cell's heat, taken with its neighbours (sharedPart)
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
Purpose:  PITCH outer iterations k>=1 freeze the chemistry/model sources
          at their k=0 value (reactingPimpleCentralFoam calls
          reaction->correct() once, before pimple.loop()).  Scheduled by
          scheduleFluidChain() in place of scheduleComputeModelSources()
          when inOuterLoop==true: computes, in the sub-graph's own NewDW,
          exactly the label set ICE::zeroModelSources() computes, by
          copying from Task::ParentNewDW (the main graph's k=0 result).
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
Purpose:  Snapshot the main graph's (k=0) advected conserved state into
          the "*_adv0" labels right after scheduleAdvectAndAdvanceInTime,
          so SPICE::pitchBlend can read it from ParentNewDW without also
          modifying mass_adv/mom_adv/eng_adv/sp_vol_adv/tvar->var_adv (the
          SAME labels) in the sub-graph's own NewDW.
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
Purpose:  PITCH outer iteration k (sub-graph only): combine the k=0
          advected state with this iteration's freshly advected state
          using the Crank-Nicolson theta blend
            X^k = X^n + (1-theta)*(X_adv0 - X^n) + theta*(X_sub - X^{k-1})
          (reactingPimpleCentralFoam, ddt CrankNicolson).  Total energy is
          blended (not int_eng directly), to avoid creating/destroying
          heat through the KE nonlinearity; see SPICE::pitchBlend.
_____________________________________________________________________*/
void SPICE::schedulePitchBlend(SchedulerP        & sched,
                              const LevelP      & level,
                              const MaterialSet * ice_matls)
{
  printSchedule( level, m_spice_tasks, " SPICE::schedulePitchBlend" );

  const MaterialSubset* ice_mss = ice_matls->getUnion();

  Task* t = scinew Task("SPICE::pitchBlend", this, &SPICE::pitchBlend);

  // X^n : ParentOldDW primitives
  t->requiresVar( Task::ParentOldDW, lb->rho_CCLabel,     ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentOldDW, lb->vel_CCLabel,     ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentOldDW, lb->temp_CCLabel,    ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentOldDW, lb->sp_vol_CCLabel,  ice_mss, m_gn,0 );

  // X_adv0 : ParentNewDW captured k=0 advected conserved state
  t->requiresVar( Task::ParentNewDW, Slb->mass_adv0Label,     ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentNewDW, Slb->mom_adv0Label,      ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentNewDW, Slb->eng_adv0Label,      ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentNewDW, Slb->sp_vol_adv0Label,   ice_mss, m_gn,0 );
  t->requiresVar( Task::ParentNewDW, lb->specific_heatLabel, ice_mss, m_gn,0 );

  // X^{k-1} : sub OldDW primitives (the previous outer iterate)
  t->requiresVar( Task::OldDW, lb->rho_CCLabel,    ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->vel_CCLabel,    ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->temp_CCLabel,   ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->sp_vol_CCLabel, ice_mss, m_gn,0 );

  // cv for THIS sub-graph iteration, pairs with the sub OldDW's temp_CC
  // exactly as computeLagrangianValues pairs OldDW temp with NewDW cv.
  t->requiresVar( Task::NewDW, lb->specific_heatLabel, ice_mss, m_gn,0 );

  // X_sub : this iteration's raw advected result (computed earlier in
  // this same sub-graph by SPICE::advectAndAdvanceInTime) -- blended in place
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
Purpose:  PITCH outer iteration k (sub-graph only, scheduled after
          conservedtoPrimitive_Vars): residual = max over interior cells
          of max(|rho_new-rho_old|/rho_new, |T_new-T_old|/T_new), used for
          the optional <outerTolerance> early exit.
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
    // solid cells are skipped in the residual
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
Purpose:  For nOuterCorrectors > 1, re-run the fluid chain in a
          sub-scheduler for outer iterations k=1..nOuterCorrectors-1,
          seeded from the main graph's own k=0 primitives, and copy the
          final iterate's primitives back.  Scheduled in
          scheduleTimeAdvance immediately after
          scheduleConservedtoPrimitive_Vars.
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

  // u^n primitives, read inside the sub-graph via ParentOldDW
  t->requiresVar( Task::OldDW, lb->rho_CCLabel,    ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->vel_CCLabel,    ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->temp_CCLabel,   ice_mss, m_gn,0 );
  t->requiresVar( Task::OldDW, lb->sp_vol_CCLabel, ice_mss, m_gn,0 );
  if( d_ice->d_with_mpm ){
    // time-n pressure for the solid-cell restart (pitchRestartSolidCells)
    t->requiresVar( Task::OldDW, lb->press_CCLabel, d_ice->d_press_matl, m_gn,0 );
    // the cut-cell surface geometry (FSPICE::computeSurfaceGeometry) of the
    // surface shear and heat, copied into the sub-graph by
    // FSPICE::pitchCopySolidVolFracP: kept until the sub-graph reads it
    t->requiresVar( Task::NewDW, Slb->surfaceAreaN_CCLabel,  ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->surfacePlane_CCLabel,  ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->gasCentroid_CCLabel,   ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->solidCentroid_CCLabel, ice_mss, m_gn,0 );
  }
  if( d_ice->d_with_mpm && d_ktInterfaceDA ){
    // the gas apertures (FSPICE::computeSurfaceGeometry), copied into the
    // sub-graph by FSPICE::pitchCopySolidVolFracP via ParentNewDW: required
    // here so the scheduler keeps them until the sub-graph reads them
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCXLabel, ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCYLabel, ice_mss, m_gn,0 );
    t->requiresVar( Task::NewDW, Slb->gasAperture_FCZLabel, ice_mss, m_gn,0 );
    // the cells the surface enters in this step (pitchLeastGas)
    t->requiresVar( Task::NewDW, Slb->cutRoomEnd_CCLabel,   ice_mss, m_gn,0 );
  }

  // X_adv0 (k=0 captured advected state), read inside the sub-graph via
  // ParentNewDW
  t->requiresVar( Task::NewDW, Slb->mass_adv0Label,   ice_mss, m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->mom_adv0Label,    ice_mss, m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->eng_adv0Label,    ice_mss, m_gn,0 );
  t->requiresVar( Task::NewDW, Slb->sp_vol_adv0Label, ice_mss, m_gn,0 );

  // frozen model sources (copied every outer iteration by
  // SPICE::pitchCopyModelSources, via ParentNewDW) -- require them here too
  // so the scheduler doesn't scrub them before the sub-graph reads them
  if( d_ice->d_models.size() != 0 ){
    t->requiresVar( Task::NewDW, lb->modelMass_srcLabel, m_gn,0 );
    t->requiresVar( Task::NewDW, lb->modelMom_srcLabel,  m_gn,0 );
    t->requiresVar( Task::NewDW, lb->modelEng_srcLabel,  m_gn,0 );
    t->requiresVar( Task::NewDW, lb->modelVol_srcLabel,  m_gn,0 );
  }

  // k=0 seed material, from ParentNewDW (the main graph's own primitives)
  t->requiresVar( Task::NewDW, lb->specific_heatLabel, ice_mss,      m_gn,0 );
  t->requiresVar( Task::NewDW, lb->speedSound_CCLabel, ice_mss,      m_gn,0 );
  t->requiresVar( Task::NewDW, lb->press_CCLabel,      d_ice->d_press_matl, m_gn,0 );
  t->requiresVar( Task::NewDW, lb->vol_frac_CCLabel,   ice_mss,      m_gn,0 );

  // rho/vel/temp/sp_vol/mach: already computed for k=0 by
  // conservedtoPrimitive_Vars just before this task; overwritten with the
  // outer loop's converged iterate.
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

  // once per processor (like impICE's implicitPressureSolve): the sub-graph
  // execute() is collective and must see every local patch seeded at once
  const PatchSet * perProcPatches = m_loadBalancer->getPerProcessorPatchSet(level);

  // FSPICE: the frozen-solid fields the sub-graph reads via ParentNewDW
  if( d_pitchRequiresHook ){
    d_pitchRequiresHook( t );
  }

  sched->addTask(t, perProcPatches, all_matls);
}

/* _____________________________________________________________________
 Task:      SPICE::cutWallGas
 Purpose:   The heat and the specific volume the wall fit takes at the wall
            (CutWallFit.h): those of the cell's own gas, at its pressure and
            composition, at the wall's temperature.  Where a model owns the
            caloric EOS the energy the advection carries is e_s(T,Y), counted
            from the mechanism's reference temperature, so the wall's is the
            model's too: with cv*T_wall a 300 K wall stood for gas at 590 K.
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
      //  where no surface is near, the gas's own temperature: nothing reads it there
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
_____________________________________________________________________*/
//  Copied from ICE::scheduleAdvectAndAdvanceInTime and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
void SPICE::scheduleAdvectAndAdvanceInTime(SchedulerP     & sched,
                                    const PatchSet      * patches,
                                    const MaterialSubset* ice_matlsub,
                                    const MaterialSet   * ice_matls)
{
  scheduleCutWallGas( sched, patches, ice_matls );              // the wall fit's gas at the wall

  printSchedule( patches, m_spice_tasks, " SPICE::scheduleAdvectAndAdvanceInTime" );

  Task* t = scinew Task("SPICE::advectAndAdvanceInTime",this,
                        &SPICE::advectAndAdvanceInTime);


  t->requiresVar( Task::OldDW, lb->delTLabel,getLevel(patches));
  t->requiresVar( Task::NewDW, lb->uvel_FCMELabel,   m_gac,2 );
  t->requiresVar( Task::NewDW, lb->vvel_FCMELabel,   m_gac,2 );
  t->requiresVar( Task::NewDW, lb->wvel_FCMELabel,   m_gac,2 );
  //  the wall fit's share (setWallFit) needs both sides of a ghost cell's faces: 3
  const int nFit = cutWallFitOn() ? 3 : 2;
  t->requiresVar( Task::NewDW, lb->mom_L_ME_CCLabel, m_gac,nFit );
  t->requiresVar( Task::NewDW, lb->mass_L_CCLabel,   m_gac,nFit );
  t->requiresVar( Task::NewDW, lb->eng_L_ME_CCLabel, m_gac,nFit );
  t->requiresVar( Task::NewDW, lb->sp_vol_L_CCLabel, m_gac,2 );

  if( d_useCentralUpwind ){
    // gac 2, like uvel_FCME: the last interior cell reads its high face
    // (c+1), which belongs to the neighbor patch.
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
      // which interface faces advect reconstructed values, and the solid
      // fraction for the wall-side stencil cells (CentralUpwindAdvector)
      t->requiresVar( Task::NewDW, Slb->daReconFace_FCXLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->daReconFace_FCYLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->daReconFace_FCZLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, m_gac,nFit );
      // small-cell merging faces (cause H); ghost 2: a target's other small
      // neighbours set its cap
      t->requiresVar( Task::NewDW, Slb->daMergeFace_FCXLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->daMergeFace_FCYLabel, m_gac,2 );
      t->requiresVar( Task::NewDW, Slb->daMergeFace_FCZLabel, m_gac,2 );
    }
  }

  //  the quadratic wall fit (CutWallFit.h)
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
  if( d_cutRedistribute ){                         // step D1: the advected changes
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
 Purpose:   Per-face Kurganov-Tadmor weights (alphaOwn, aSf) and the
            blending function kappa.  PIMPLE_KT_method.pdf Section 4;
            math in Core/CentralUpwind.h.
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

      // FSPICE only: gas volume fraction in, open-face weights out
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

      // initialize the whole allocated array so no garbage remains where
      // this patch's own face range (below) doesn't reach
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
      //  X,Y,Z faces: identical to computeVelFace's face range/offset
      //  (patch->getSFC{X,Y,Z}Iterator(), adj_offset) so this and
      //  computeVel_FC agree on which cell owns which face.
      for( int dir = 0; dir < 3; dir++ ){
        CellIterator it = (dir==0) ? patch->getSFCXIterator() :
                          (dir==1) ? patch->getSFCYIterator() :
                                     patch->getSFCZIterator();
        for(; !it.done(); it++){
          IntVector N   = *it;                     // face index == "nei" cell
          IntVector P   = N + adj_offset[dir];      // "own" cell
          IntVector Pm1 = P + adj_offset[dir];
          IntVector Np1 = N - adj_offset[dir];

          bool firstOrderOwn, firstOrderNei;
          centralUpwind::ktStencilFlags(Pm1, Np1, dir, lo, hi, periodic,
                        firstOrderOwn, firstOrderNei);

          // When a side is first order, ownNei() ignores qm1/qp2, but the
          // argument is still read before the call.  Pass P/N instead so
          // the read stays inside the array.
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
          const double tiny = 1.0e-100;         // matches d_ice->d_SMALL_NUM
          double maF  = std::fabs( alphaOwn*uOwn + alphaNei*uNei ) /
                       std::max( alphaOwn*cOwn + alphaNei*cNei, tiny );
          double coAc = amax*delT/dx[dir];
          double kappaVal = kappa( maF, coAc, d_ktKappaMode );

          if( d_ice->d_with_mpm ){
            // FSPICE: KT acts only between open-gas cells.  w = 1 when the smaller
            // gas vol_frac of the two cells is >= 1-s, 0 when <= 1-10s, linear in
            // between (s = solidCellFrac).  w = 0 turns this face into the stock ICE
            // upwind flux (kappa = 0 => phiOwn = u_f*rhoUp, phiNei = 0, ktUvol = u_f);
            // without it KT's aSf term moves trace gas in and out of the solid.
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
 Purpose:   FSPICE: the gas room of each cell at the end of the step, by the
            motion of the surface.

 The solid's volume in c changes at
     dV_s/dt = u_s . sum_f alpha_f A_f n_f      (outward face normals),
 the surface's area vector by the apertures' closure.  A surface that sweeps past
 the end of its cell goes on in the next one: the room a cell cannot lose any more
 (it has none left) is lost by the cell the solid moves into, and the room it cannot
 gain (it is all gas) is gained by the cell the solid leaves, shared by what the
 surface sweeps along x, y and z (not by the solid's velocity: a wall that slides
 along itself sweeps nothing that way).
   Several solids in a cell count as one, at their mean velocity: what two that close
 on each other inside a cell sweep is not seen here, but by the particles' own room at the
 end of the step (redistributeCutCells, gain).
   Clipped at the cell instead, the gas next to a piston lost the swept room twice in
 the step its face crossed into the cell, by flowing away and by finding less room:
 14 % under in pressure and 26 K of heat each time, on any grid (200 m/s, 8 % of a cell
 a step, 2026-12-23).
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
      //  the room at the end of the step, not clipped; u the solid's velocity
      //  sweeps: the part of the cell the surface's motion along x, y and z covers, > 0, or bares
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
      //  what a neighbour's surface sweeps beyond the neighbour, > 0: room, < 0: solid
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
 Purpose:   Per-face KT mass fluxes (phiOwn, phiNei) and the KT face
            velocity ktUvol_FC.  PIMPLE_KT_method.pdf Section 5.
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

      // must match the ghost counts in scheduleComputeCentralFluxes (gac 2,
      // not 1: an SFC fetch with gac 1 can miss the neighbor patch's face)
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
      IntVector loI, hiI;                     // interior cells: domain boundary faces
      level->findInteriorCellIndexRange(loI, hiI);
      const double tiny = 1.0e-100;             // matches d_ice->d_SMALL_NUM

      //__________________________________
      //  FSPICE <interfaceTransport> donorAcceptor inputs/outputs
      constSFCXVariable<double> openX;
      constSFCYVariable<double> openY;
      constSFCZVariable<double> openZ;
      constCCVariable<double>   volFrac;        // gas (the single ICE matl), from EqPress
      constCCVariable<Vector>   gasVel;         // the gas's velocity at the start of the step
      constCCVariable<double>   pressEq;        // the cell's pressure, from EqPress
      constCCVariable<double>   gasSound;       // the gas's sound speed
      constCCVariable<double>   solidP;         // solid fraction from the particles (sharp)
      constCCVariable<double>   rhoN;           // time-n gas density: the mass the advection moves
      constSFCXVariable<double> aperX;          // gas fraction of each face's area (the particles' level set)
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

      //  face velocity, 0 outside the fetched window (a donor in the
      //  extra-cell layer of a non-periodic domain face has no outer face)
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
      //  Gas transport at a solid (FSPICE): the cut-cell finite-volume form.
      //  The particles' level set gives each face the part of its area outside
      //  the solid, the gas aperture alpha_f (FSPICE::computeSurfaceGeometry), and
      //  each cell its gas room phi = 1 - s.  Over the gas part of a cell
      //      d(rho phi V)/dt + sum_f alpha_f rho_f u_f A_f = 0
      //  (no flux through the surface, which moves with the solid).  Between
      //  two cells holding real gas the gas crosses the face's open part,
      //  alpha_f times the upwind flux; a cut donor gives at most half its gas
      //  per step (all faces), never below its tiny_rho.
      //
      //  Rooms below are the room at the end of the step (roomNext).
      //  Small cells: a cut cell whose room is below phiMix = 1/2 is mixed,
      //  every step, with its neighbours of room >= phiMix that hold real gas:
      //  mass moves across their common open area until the two gas densities
      //  (mass over room) are equal,
      //      dm = ( m_S phi_T - m_T phi_S )/( phi_S + phi_T ),
      //  shared among the targets by open area (Hu, Khoo, Adams & Huang, J.
      //  Comput. Phys. 219 (2006), conservative mixing of small cut cells).
      //  A cell the surface uncovers fills, and one it covers empties, at the
      //  rate its room changes, with the neighbour's state: no gas compressed
      //  into or stretched over the last part of a cell (a one-shot transfer at
      //  10% room left the fresh cell behind a receding piston empty until then,
      //  and the solid's EOS expanded into it: gas behind it 70 K cold).
      //  Dead cells (room below phiMin = 1 - coveredSolid or below what the
      //  surface sweeps in a step; a static sliver only below phiMin/2) take no gas; one
      //  that still holds real gas sends it, in one step, to its open
      //  neighbours, by open area, or by their room once its faces are shut.
      //  (Not the nodes' solid flag solidInteriorP_CC: with GIMP it is set in
      //  cut cells with half their room left.)
      //  Trace gas (EqPress gas vol_frac < 10 traceVolFrac) is the solid's
      //  placeholder: locked to it (InterfaceScalarExch), moved by no face flux.
      //  The mixing and closing fluxes move mass, and through the advectors
      //  (setInterfaceFaces) the donor's momentum, energy and species, from the
      //  time-n mass (the same in every PITCH outer iteration); the pressure
      //  equation sees the geometric aperture, and the mixed mass is the
      //  equilibration's to resolve the next step.
      const double traceVolFrac = 1.0e-3;     // as in LODI2.cc, gasCombustion, FSPICE EqPress
      const double drainMax     = 0.5;
      const double keepFrac     = 1.0e-6;     // gas a closing cell keeps (its state stays defined)
      const double tinyRho      = ice_matl->getTinyRho();
      const double phiMix       = 0.5;
      const double phiMin       = 1.0 - d_ktCoveredSolid;   // a cell this full of solid is covered

      //  (loI, hiI: the level's interior cells, above)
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
      //  the gas room at the end of the step (predictCutRoom).  Mixing and closing aim at
      //  this room, so a cell the surface sweeps (0.08-0.23 of its room per step in T1 and
      //  C6) is not compressed, and is empty before its last face closes (alpha = 0 cuts it
      //  off for good: 8% of the gas was left inside the riding piston).
      constCCVariable<double> roomEnd;                  // SPICE::predictCutRoom
      if( d_ktInterfaceDA ){
        new_dw->get( roomEnd, Slb->cutRoomEnd_CCLabel, indx,patch,m_gac,m_nCutGhost );
      }
      auto roomNext = [&]( const IntVector & c ) -> double { return roomEnd[c]; };
      //  dead: the surface (nearly) covers c by the end of the step.  What it sweeps beyond
      //  the cell goes on into the next one (predictCutRoom), so nothing is squeezed in the
      //  last of a cell, at any speed.  (Closed a step ahead instead, where less room was left
      //  than a step sweeps, a cell gave its gas to a neighbour that had no room for it yet:
      //  7 % too much in the cell in front of a piston, in every cell it crossed.)
      //  A cell
      //  whose room is not changing (a static surface) is dead only below
      //  phiMin/2, where the equilibration and the exchange treat it as the
      //  solid's mixture anyway: a static sliver of room phiMin/2..phiMin is a
      //  small cell, mixed with its targets, and its open faces carry gas.
      //  (Emptying it left a square bump on a static tilted wall: at 26.6 deg
      //  the 91.8%-solid cells were closed, the faces they share with their
      //  neighbours (apertures 0.27, 0.5) took the solid's zero velocity, and
      //  uniform flow along the wall built stagnation and suction pressures, a
      //  drag of order the wall shear.)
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
      //  step D: a cut cell that holds real gas and is not closing is
      //  redistributed (redistributeCutCells), whatever its wall's speed; the
      //  mixing below only fills a cell the surface is uncovering (trace gas
      //  until it is filled) and the closing cells empty as before
      auto redistributed = [&]( const IntVector & c ) -> bool {
        return d_cutRedistribute && interiorCell( c ) && solidP[c] > 0.0 && gasReal( c ) && !dead( c );
      };
      //  A cell without real gas is one of three.  It is filled (small, below) if by the end
      //  of the step it has room for real gas; if not, it passes on what flows into it
      //  (sliver, passes); and if no open face joins it to real gas, it is left alone.
      //  A sliver: some room, but under the limit of real gas (10 traceVolFrac), or soon
      //  covered (dead): it can hold none
      auto sliver  = [&]( const IntVector & c ) -> bool {
        if( !( interiorCell( c ) && solidP[c] > 0.0 && solidP[c] < 1.0 ) || gasReal( c ) ){
          return false;
        }
        const double rN = roomNext( c );
        return rN > 0.0 && ( rN < 10.0*traceVolFrac || dead( c ) );
      };
      //  (with step D a cell is small whatever its room.  Limited to rooms under phiMix, a cell
      //  that opened where no neighbour had phiMix yet was not filled then, and not later, once
      //  it was past phiMix itself: a void inside a crushed block at 99.6 % room, beside gas
      //  at 36 bar, until its trace of gas ran out of heat; S5/q2, 2026-12-23)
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
      //  a small cell S mixes with its targets, and with step D, where it has none, with
      //  every neighbour that holds real gas.  feedArea: its open area toward them
      auto feedArea = [&]( const IntVector & S ) -> double {
        const double a = openArea( S, target );
        return ( a > tiny || !d_cutRedistribute ) ? a : openArea( S, openNb );
      };
      auto feeds = [&]( const IntVector & T, const IntVector & S ) -> bool {
        return target( T ) || ( d_cutRedistribute && openNb( T ) && !( openArea( S, target ) > tiny ) );
      };
      //  Gas passes through a sliver: what flows into its open faces it hands on to the
      //  gas around it in the same step (redistributeCutCells: a cell with no room for
      //  real gas empties).  A 1 % sliver at a wall of slope 1:3 leaves 8 % of a face
      //  open; closed to the gas, but not to the volume flux of the pressure equation, it
      //  stood in the flow along the wall as a step: 2.2 kPa over before it, 1.8 kPa
      //  under behind it, and a drag of half the wall shear (18.4 deg, where the wall
      //  cuts the cells to .58, .25, .01 and .91 room, 2026-12-23).
      auto passes  = [&]( const IntVector & c ) -> bool {
        return d_cutRedistribute && sliver( c ) && openArea( c, openNb ) > tiny;
      };
      //  a domain-boundary face the gas leaves by (its boundary velocity points
      //  out: an outflow; 0 at a wall or symmetry plane)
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
            redistClass[c] = 0.5;                // uncovered: the mixing fills it this step
          } else if( passes( c ) ){
            redistClass[c] = 0.5;                // a sliver: hands on what flows into it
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
            redistClass[c] = 0.25;               // covered: it empties into its neighbours this step
            //  With no gas behind its open faces the gas leaves through shut ones (closeShare).
            //  What waits of its forces and heat goes the same way: these faces count as open
            //  to it.  (Else it found no gas to go to and stayed, -5.7e-9 J on the millionth of
            //  the gas a closed cell keeps: heat below zero, V4/soft, S3/q2, S5/q2, 2026-12-29)
            if( !( openArea( c, openNb ) > tiny ) ){
              for( int k = 0; k < 3; k++ ){
                openFaces[c] |= ( openNb( c - unit[k] ) ? 1 << ( 2*k ) : 0 ) |
                                ( openNb( c + unit[k] ) ? 2 << ( 2*k ) : 0 );
              }
            }
          }
        }
      }
      //  a closing cell's share toward the open neighbour across face (dir, f):
      //  by open area, or, once its faces are shut, by the neighbours' room
      //  (the gas merges into the neighbours whatever the apertures).  An
      //  outflow face of the domain counts as an open neighbour with full room:
      //  a surface reaching an outflow pushes the gas out through it (C6 wedge
      //  base at x+: its last cell had no other way out, and the gas the
      //  surface closed in was compressed to 1e8 K)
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
      //  mixing mass from small cell S to target T across this face (signed),
      //  before the target's limit
      auto mixMassRaw = [&]( const IntVector & S, const IntVector & T, double alphaA ) -> double {
        const double w   = alphaA/std::max( feedArea( S ), tiny );
        const double mS  = rhoN[S]*cellVol;
        const double mT  = rhoN[T]*cellVol;
        const double pS  = roomNext( S );
        const double pT  = roomNext( T );
        return w*( mS*pT - mT*pS )/( pS + pT );
      };
      //  a target fills all its small neighbours at once: their total draw is
      //  held to half its gas (along an oblique surface one gas cell feeds
      //  several cut cells)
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
          //  a cell the surface has covered keeps a trace (its state stays
          //  defined): with no room left the equal density is zero
          return std::min( dm, ( 1.0 - keepFrac )*rhoN[S]*cellVol );
        }
        const double cap = drainMax*rhoN[T]*cellVol;
        const double d   = fillDemand( T );
        return ( d > cap ) ? dm*cap/d : dm;
      };

      //  the share of a small cell's gas its mixing sends to its targets this
      //  step (its upwind outflow elsewhere draws on what is left)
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

      //  the gas a shrinking cell displaces, at its density, and its share of
      //  the cell's outflow faces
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

      //  The velocity a pressure jump drives through the open part between two
      //  cells of real gas: the Riemann solution's
      //      -( p_N - p_P )/( Z_P + Z_N )
      //  Z is the gas's impedance: rho c for sound and, on the side of the lower pressure,
      //  the mass flux through the shock that takes it to the higher one ( waveImpedance ).
      //  With rho c there the gas crossed too fast behind a detonation, which runs into the
      //  fresh gas at four times its sound speed.
      //  The jump is the one at the end of the step (backward Euler: the flow it drives
      //  closes it, the faster the less gas room the cells have and the more faces
      //  they lose it through), so a small cell is not overshot at any time step.
      //  Gas flowing along a wall has no jump across these faces, so nothing is mixed
      //  into its profile (KT's flux, with its density and velocity jumps, moved the
      //  n4 wall shear by +17 and +22 points at 5.7 and 9.5 deg).
      //  KT is off at every face of a cut cell (ktOpen: trace gas must not move), and
      //  u_f alone is the heavier side's velocity: slivers behind a closed cell drained
      //  along the wall at 1.7 km/s and were not refilled from the gas above, 127 kPa
      //  over 17 kPa across an open face that carried gas away from them (the channel,
      //  4903 K at step 30049; the star G3/d48, 2026-12-22).
      auto jumpFace = [&]( const IntVector & a, const IntVector & b ) -> bool {
        return interiorCell( a ) && interiorCell( b ) && ( solidP[a] > 0.0 || solidP[b] > 0.0 ) && openC( a ) && openC( b );
      };
      //  the open area per volume through which c's pressure answers its neighbours'
      auto jumpWidth = [&]( const IntVector & c ) -> double {
        double w = 0.0;
        for( int k = 0; k < 3; k++ ){
          if( jumpFace( c - unit[k], c ) ){ w += aperture( k, c )/dx[k]; }
          if( jumpFace( c, c + unit[k] ) ){ w += aperture( k, c + unit[k] )/dx[k]; }
        }
        return w;
      };
      //  a wave that takes c's gas from its pressure p to pStar:
      //      Z = rho c sqrt( 1 + ( gamma + 1 )/( 2 gamma ) ( pStar/p - 1 ) ),   pStar > p
      //  (the shock relations of a gas with gamma = rho c^2/p); rho c otherwise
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
      //  added to the face velocity u_f: the pressure jump's part above, and what weighting
      //  the two cells' velocities by impedance instead of by density changes, as in
      //      ( Z_P u_P + Z_N u_N - ( p_N - p_P ) )/( Z_P + Z_N )
      //  ( in smooth gas a product of two jumps ).  The two cells' rooms keep their part in
      //  u_f's weights: a cell with little gas counts for little.  u_f also holds the push of the pressure
      //  over the step ( computeVelFace ), and keeps it: in a small cell the jump's part is
      //  damped to a fraction, and with the push taken out the pressure along a wall with 1 %
      //  slivers was three times as uneven and dragged on it by 9 % of its friction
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
      //  the velocity the gas crosses face f with: the pressure jump's part included, and
      //  into a sliver its own cell's (as cutCellFlux: the shares of a cell's outflow must
      //  count what flows there, or together they pass what the cell holds)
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
      //  gas outflux volume of cell c over the step (all 6 faces)
      auto outfluxVol = [&]( const IntVector & c ) -> double {
        double v = 0.0;
        for( int k = 0; k < 3; k++ ){
          v += area[k]*( std::max( 0.0, -gasFaceVel( k, c ) ) + std::max( 0.0, gasFaceVel( k, c + unit[k] ) ) );
        }
        return delT*v;
      };

      //  phi: the gas mass flux (kg/m^2/s, + from P to N); returns the gas's
      //  share of the face volume flux for the pressure equation.  u_f: the face
      //  velocity; out, with the pressure jump's part between two cells of real gas
      //  rhoP, rhoN: the gas's density at the face from either side (the wall fit); 0: the
      //  donor cell's own
      auto cutCellFlux = [&]( const IntVector & P, const IntVector & N, int dir,
                              double & u_f, double rhoP, double rhoN_f, double & phi ) -> double {
        phi = 0.0;
        const double alpha = aperture( dir, N );
        const double A     = area[dir];
        const bool inner = interiorCell( P ) && interiorCell( N );

        //  a cell the surface covers this step sends its gas to its open
        //  neighbours (through any face: the gas merges into them)
        if( inner && closing( P ) && openC( N ) ){
          phi =  ( 1.0 - keepFrac )*rhoN[P]*cellVol*closeShare( P, dir, N, N )/( A*delT );
          return alpha;
        }
        if( inner && closing( N ) && openC( P ) ){
          phi = -( 1.0 - keepFrac )*rhoN[N]*cellVol*closeShare( N, dir, N, P )/( A*delT );
          return alpha;
        }
        //  ... or out through an outflow face of the domain, once it has no
        //  open face left inside it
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
        //  a closing cell's other faces carry nothing: its transfers above take
        //  all its gas (a domain-boundary face's upwind outflow on top of them
        //  drained 144% of the cell, C6 wedge base at x+)
        if( closing( P ) || closing( N ) ){
          return 0.0;
        }
        if( !( alpha > 0.0 ) ){
          return 0.0;
        }
        //  nor does a domain-boundary face whose cell the surface holds closed: its
        //  velocity can be a prescribed inflow's, and no gas goes into a closed cell
        //  (inside the domain the openC test below does this).  The channel's inlet cell
        //  [0,59], just opened to 0.4 % room, took a full cell's inflow: 1.8e8 Pa, and
        //  5041 K in the cell above it (dc2MPM15mm, step 16186; as step 21434 before).
        if( !inner && ( dead( P ) || dead( N ) ) ){
          return 0.0;
        }

        //  a small cell with no target inside the domain but an outflow face
        //  (a surface sweeping the domain's last cells: the wedge base reaching
        //  x+ covers the whole column at once): the outflow is its target, and
        //  the gas the surface displaces leaves at the cell's density,
        //      dm = m ( 1 - roomNext/room )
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

        //  small-cell mixing: across a small cell's face to a target the
        //  mixing is the transport (it already sets the end-of-step mass for
        //  equal density at the end-of-step room; the upwind flux on top of
        //  it overfilled the cell behind the receding piston by rho u dt A,
        //  7-17% over its neighbour's pressure: its gas lagged the surface by
        //  50 m/s and the neighbour was compressed against it, +2 K a step)
        if( inner && small( P ) && feeds( N, P ) ){
          phi =  mixMass( P, N, alpha*A )/( A*delT );
          return alpha;
        }
        if( inner && small( N ) && feeds( P, N ) ){
          phi = -mixMass( N, P, alpha*A )/( A*delT );
          return alpha;
        }

        //  transport through the open part: two cells with real gas, or a
        //  domain-boundary face (its boundary condition's flux: 0 at a wall or
        //  symmetry plane, the inflow at an inlet)
        //  (or into a sliver, which hands the gas on.  The face velocity there is the
        //  solid's (InterfaceScalarExch: the sliver holds the solid and no gas); the gas
        //  crosses the open part at its own cell's, without the sliver's pressure, which
        //  is the solid's)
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
          //  (at most half its gas; where the surface takes room from the cell, all but
          //  half of what the room left holds: held to half, the gas a fast piston
          //  swept out of its face cell stayed, was squeezed and heated there)
          const double left       = std::min( 1.0, roomNext( D )/std::max( 1.0 - solidP[D], tiny ) );
          const double drain      = 1.0 - ( 1.0 - drainMax )*left;
          Vg = std::min( Vg, drain*aboveFloor*fgD*cellVol*outShare*( 1.0 - mixedOut( D ) )*denser );
        }
        const double gasFrac = Vg/Vf;
        phi = u_f*rhoF*gasFrac;
        return gasFrac;
      };

      //__________________________________
      //  FSPICE: beside a cut wall the gas's density at the open part of a face comes
      //  from the quadratic wall fit of its temperature, at its own cell's pressure
      //  (CutWallFit.h).  Only where gas flows from one cell of real gas to another:
      //  filling and closing move a cell's gas as it is.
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
      //  The density goes out with the same limit as the velocity and the heat it carries
      //  (limitToRest): what stays in the cell is, at the cell's pressure, no lighter and
      //  no denser than the gas around it and gas at the wall's temperature.  With the heat
      //  limited and the density not, a full cell beside a cold wall sent out dense gas at
      //  too much energy, its pressure fell and its neighbours pressed it hot: 2600 K in gas
      //  that starts at 2400 K (rayleighColdWall_45deg, 2026-12-22).
      auto volumeLeaving = [&]( const IntVector & c ) -> double {      // the share of c's gas volume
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

          // see the Pm1Safe/Np1Safe comment in SPICE::computeCentralWeights
          const IntVector & Pm1Safe = firstOrderOwn ? P : Pm1;
          const IntVector & Np1Safe = firstOrderNei ? N : Np1;

          double rhoOwn, rhoNei;
          ownNei( rho_CC[Pm1Safe], rho_CC[P], rho_CC[N], rho_CC[Np1Safe],
                 d_ktLimiter, firstOrderOwn, firstOrderNei, rhoOwn, rhoNei );

          const bool fitFace = wallFitOn && fit.applies( P, N, aperture( dir, N ) ) && openC( P ) && openC( N );
          if( fitFace ){
            rhoOwn = fitDensity( P, N, dir, N,  1.0 );
            rhoNei = fitDensity( N, P, dir, N, -1.0 );
            //  2, 3: the advection takes the fit too (the species: 2 the donor's own
            //  value, 3 the reconstructed one, as 0 and 1)
            const double fitted = ( target( P ) && target( N ) ) ? 3.0 : 2.0;
            if( dir == 0 ){ reconX[N] = fitted; } else if( dir == 1 ){ reconY[N] = fitted; } else { reconZ[N] = fitted; }
          }
          //  what passes into a sliver is the gas next to the wall, slow and at the wall's
          //  temperature: the open cell's fit there too (with the cell's mean speed and
          //  heat the friction of a 18.4 deg wall came out 11 % high at n16)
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

          //  Domain boundary face with no flow through it (a wall or symmetry
          //  plane: the boundary condition set u_f = 0).  The face state is the
          //  boundary's, so there is no own/nei jump for KT to dissipate
          //  (OpenFOAM: own = nei = the boundary value on a boundary patch).
          //  Reconstructing own from the extra cell instead put a flux
          //  aSf*kappa*rho*(q_ec - q_1) through the wall: a numerical wall drag
          //  and, against a Dirichlet temperature, a heat flux.  kappa = 0 is
          //  the stock ICE flux, u_f times the upwind value = 0.  In- and outflow
          //  faces keep KT.
          if( u_f == 0.0 && periodic[dir] == 0 && ( P[dir] < loI[dir] || N[dir] >= hiI[dir] ) ){
            kap = 0.0;
          }

          //  Names in reactingPimpleCentralFoam:
          //    aphivOwn/aphivNei   <-> aphiv_own/aphiv_nei
          //    rhoOwnEff/rhoNeiEff <-> kappa blend of own/nei and upwind density
          //    phiOwn/phiNei shift <-> updateKappa.H
          double aphivOwn = alphaOwn*u_f - aSf;
          double aphivNei = alphaNei*u_f + aSf;

          double rhoUp = upwindValue( u_f, rhoOwn, rhoNei );
          double rhoOwnEff = kap*rhoOwn + (1.0-kap)*rhoUp;
          double rhoNeiEff = kap*rhoNei + (1.0-kap)*rhoUp;

          double phiOwn = aphivOwn*rhoOwnEff;
          double phiNei = aphivNei*rhoNeiEff;

          phiOwn += (1.0-kap)*phiNei;     // updateKappa.H
          phiNei *= kap;

          double rhoF = kap*(alphaOwn*rhoOwn + alphaNei*rhoNei) + (1.0-kap)*rhoUp;
          double uVol = (phiOwn + phiNei)/std::max(rhoF, tiny);

          //  FSPICE no-penetration transport on faces that touch a solid cell
          //  (ktOpen < 1, where kappa is already blended toward 0).  The gas
          //  volume flux the pressure equation sees stays u_f; only the gas's
          //  share of it (gasFaceFrac) changes.
          if( d_ktInterfaceDA ){
            const double open = (dir==0)? openX[N] : (dir==1)? openY[N] : openZ[N];
            if( open < 1.0 ){
              //  (B, the face velocity at the open part's centroid, Colella et
              //  al. 2006 eqs. 18-21, was tried twice and dropped 2026-12-09:
              //  no measurable gain at n8 and, with 2d, a late C6 crash; the
              //  open-part centroids stay, for the face pressures of step A)
              double phiDA = 0.0;
              double uGas  = u_f;
              const double gasFrac = cutCellFlux( P, N, dir, uGas, ( fitFace || intoSliver ) ? rhoOwn : 0.0, ( fitFace || intoSliver ) ? rhoNei : 0.0, phiDA );
              phiOwn = phiDA;
              phiNei = 0.0;
              uVol   = uGas;
              if( dir == 0 ){ gasFracX[N] = gasFrac; } else if( dir == 1 ){ gasFracY[N] = gasFrac; } else { gasFracZ[N] = gasFrac; }
              //  Cause F (2026-12-07): plain transport between two regular gas
              //  cells (open, room >= phiMix: cutCellFlux's last branch, at most
              //  a Courant share of the donor's gas per step) advects
              //  reconstructed face values; the donor's own value (first order)
              //  is kept for mixing and closing transfers, which may take up to
              //  half a donor's gas.  At a tilted wall the first-order donor
              //  value on these faces acted as a cross-stream viscosity
              //  ~ |u| h, 10-20x the gas's at cell Reynolds numbers 25-37: the
              //  near-wall rows flattened and wall shear/heat came out 1.5x.
              const double recon = ( target( P ) && target( N ) ) ? 1.0 : 0.0;
              if( !fitFace && !intoSliver ){
                if( dir == 0 ){ reconX[N] = recon; } else if( dir == 1 ){ reconY[N] = recon; } else { reconZ[N] = recon; }
              }
              //  Cause H (2026-12-08): a small cell's gas is merged with its
              //  targets' (SPICE::advectAndAdvanceInTime), by the open-area share
              //  its mass mixing uses (mixMassRaw).  + : P is the small cell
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
_____________________________________________________________________*/
//  Copied from ICE::computeVelFace and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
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
      // KT face velocity (PDF Section 7): limited own/nei velocities
      // weighted by alphaOwn, as in reactingPimpleCentralFoam
      IntVector Pm1 = L + adj_offset;
      IntVector Np1 = R - adj_offset;

      bool firstOrderOwn, firstOrderNei;
      centralUpwind::ktStencilFlags( Pm1, Np1, dir, kt->lo, kt->hi, kt->periodic,
                      firstOrderOwn, firstOrderNei );

      // see the Pm1Safe/Np1Safe comment in SPICE::computeCentralWeights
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
        // FSPICE: blend toward the stock density-weighted average next to solid cells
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
 _____________________________________________________________________  */
//  Copied from ICE::computeVel_FC and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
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

    // KT (Kurganov-Tadmor) central-upwind face velocity needs the level's
    // cell index range/periodicity for the own/nei stencil validity test
    // (ktStencilFlags); cheap, so just compute it once per patch.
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

      // KT face velocity is only implemented for ICE materials (see
      // problemSetup -- CentralUpwind requires a single ICE material).
      // MPM materials keep the original density-weighted average.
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
        // widen to gac 2 only when the KT own/nei stencil (Pm1/Np1) needs
        // the extra layer; keep the baseline gac 1 otherwise (must match
        // the requiresVar ghost count in scheduleComputeVel_FC).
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
      //  FSPICE: beside a cut wall the gas's velocity at the open part of a face
      //  comes from the quadratic wall fit, the mean of its two sides (CutWallFit.h)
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
 _____________________________________________________________________  */
//  Copied from ICE::computeDelPressAndUpdatePressCC and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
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

    // FSPICE + CentralUpwind: MPM materials' vol_frac keeps the stock
    // SecondOrder advector (KT applies to the ICE material only)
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

    //  the mixture face volume flux this task's dilatation (term2) is built
    //  from, for the pressure work (PressureWorkFix.md)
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
    //  FSPICE <interfaceTransport> donorAcceptor: at gas/solid faces the gas
    //  carries gasFaceFrac of the face volume flux and the MPM matls carry the
    //  rest (split by their donor-cell fractions), so the face partition is
    //  complementary and the same one the gas mass flux used
    //  (SPICE::computeCentralFluxes).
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

    //  the MPM materials' volume fractions together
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
    const double solidTiny = 1.0e-9;               // as InterfaceScalarExch: below this no solid

    //  per-material face override: the gas share for the ICE matl, this
    //  matl's part of the rest for an MPM matl, -1 off the interface faces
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
        //  this matl's part of the solid: in its donor cell, or, where that is a gas cell
        //  (the solid leaves it), in the face's other cell.  (It was vol_frac/(1 - the
        //  gas's vol_frac) in the donor whatever it held: round-off over round-off in a
        //  gas cell, .34 on one patch layout and .51 on another where the one solid's part
        //  is 1, and 8 Pa in the cut cell of a disk that moves at 1 m/s)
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

      // MPM materials: no KT fluxes, keep uvel_FCME
      if( d_useCentralUpwind && d_ktPressureFlux && ice_matl ){
        // KT acoustic-dissipation term: use the KT volumetric face
        // velocity U_KT = u_f + kappa*aSf*(rhoNei-rhoOwn)/rhoF (see
        // SPICE::computeCentralFluxes) in place of the raw uvel_FCME, so
        // the pEqn convective term picks up the central-upwind
        // dissipation (explicit form).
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
      //  This matl's face volume flux, exactly what advectQ just put in
      //  q_advected (PressureWorkFix.md 4.8): the override where one was set,
      //  0 where the donor cell holds none of this matl (save_q_FC stores q_CC
      //  there although the flux was 0), else the face value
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
      //  faces this patch owns, as CentralUpwindAdvector saves qFace on them
      //  (includes the domain-boundary + face, Patch::getSFCXHighIndex)
      addVolFlux( volFluxX, uvel_FC, vol_fracX_FC, ovrX, d_ktInterfaceDA,
                  patch->getSFCXIterator(), IntVector(1,0,0) );
      addVolFlux( volFluxY, vvel_FC, vol_fracY_FC, ovrY, d_ktInterfaceDA,
                  patch->getSFCYIterator(), IntVector(0,1,0) );
      addVolFlux( volFluxZ, wvel_FC, vol_fracZ_FC, ovrZ, d_ktInterfaceDA,
                  patch->getSFCZIterator(), IntVector(0,0,1) );

      delete varBasket;

      //  (FSPICE: the gas that passes through a sliver is not in it and does not press
      //  on the solid there: for the sliver's own dilatation the open parts of its faces
      //  move with the solid, as its face velocities (InterfaceScalarExch) say)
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

    //  FSPICE: a nearly closed cut cell keeps its neighbours' pressure (sharedPart:
    //  redistributeCutCells gives it their gas each step); its own faces' flows over
    //  a few percent of a cell say nothing about it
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
//  Step A helpers (FSPICE cut cells): the gas pressure on cut-cell faces and
//  on the surface piece (review.md item A; Colella et al. 2006 eqs. 18-21, 49)
namespace {
  const double cutGasMin = 1.0e-2;   // a cell holds real gas: 10x the trace volume fraction

  //  How much of a cell's gas is a placeholder rather than real gas: 1 below
  //  the trace volume fraction 1e-3, 0 above 10x it, linear between: the trace
  //  part of InterfaceScalarExch::lockWeight.  The cut-cell rules below blend
  //  with it instead of switching at one value.
  double traceWeight( double vf )
  {
    const double t = 1.0e-3;
    return std::min( 1.0, std::max( 0.0, ( 10.0*t - vf )/( 9.0*t ) ) );
  }
  //  ... and with the mixed-cell part: a cell this full of solid has its gas
  //  locked to the solid (s from 1 - phiMin/2 to 1 - phiMin/4)
  double lockWeightCC( double vf, double s, double phiMin )
  {
    if( !( s > 1.0e-9 ) ){
      return 0.0;
    }
    const double wMixed = ( s - ( 1.0 - 0.5*phiMin ) )/( 0.25*phiMin );
    return std::min( 1.0, std::max( traceWeight( vf ), std::max( 0.0, wMixed ) ) );
  }

  //  The part of face R through which the gas of one of its cells feels the
  //  pressure beyond: the open part, as far as the cell beyond it (other) holds
  //  gas.  A sliver the surface holds closed has an open face but no gas: its
  //  pressure is the solid's placeholder, and to the gas in front of it that face
  //  is a wall, which pushes back with the gas's own pressure (the surface piece's
  //  p_B).  Taken as open, a closed sliver's 3.9 MPa drove the 46 kPa gas beside it
  //  by 130 m/s a step (dc2MPM15mm, [5,180]: 8300 m/s, then 5009 K).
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

  //  The gas pressure at the centroid of face R's open part (direction dir,
  //  cells L = R - e and R), and its weight wOut against the stock face
  //  pressure: 1 - the larger trace weight of the two cells (0 where either
  //  holds only the solid's placeholder gas).  False if the face is closed.
  //  Linear in the face-centre values (p_L + p_R)/2 of R and of its
  //  neighbouring parallel faces toward the centroid offset (eqs. 18, 21).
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

  //  Centroid of the polygon where the plane n.x = d cuts the box
  //  prod_i [-L_i/2, L_i/2] (x relative to the box centre): the surface
  //  piece's centroid x_B.  Box corners on the plane count, so a plane lying on
  //  a face (a face-aligned surface) gives that face.  Returns false if the
  //  plane misses the box.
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
            if( on0 ){ pts[np++] = p0; }        // (a corner is listed by each of its edges:
            if( on1 ){ pts[np++] = p1; }        //  repeats add no area)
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
  //  Step C (review.md item C): the viscous and conductive flux through an open
  //  face next to a cut cell.  ICE weights each face by the harmonic mean of
  //  coeff*vol_frac of its two cells (ICE/Core/Diffusion.cc), so a fully open
  //  face beside a cell 70% solid carries 46% of its flux, and a partly open
  //  face whatever the two volume fractions give.  The finite-volume face flux
  //  is the open area times the full coefficient: alpha_f A_f coeff_f grad.
  //  The face value flux[R] (ICE's, built with the old weight) is rescaled by
  //  alpha_f coeff_f / (old weight), coeff_f the harmonic mean of the two
  //  cells' coefficients, on faces next to a cut cell (between two uncut
  //  cells the factor is 1: aligned walls and gas-only keep their bits).  It is
  //  blended back to the stock flux by the larger lock weight of the two cells
  //  (lockWeightCC: placeholder gas, or gas locked to the solid in a cell
  //  nearly full of it, is the wall's ghost and its flux the wall pair's), so
  //  nothing switches at one value of s or vol_frac.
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
  _____________________________________________________________________  */
//  Copied from ICE::computePressFace and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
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
      // KT face pressure (PDF Section 7): alphaOwn*pOwn + alphaNei*pNei,
      // as in reactingPimpleCentralFoam pEqn.H.  This is not a Riemann p*
      // (no impedance jump term); a dissipative p* can collapse a
      // detonation induction zone.  If induction-zone problems appear,
      // try <facePressure>false</facePressure> first.
      IntVector Pm1 = L + adj_offset;
      IntVector Np1 = R - adj_offset;

      bool firstOrderOwn, firstOrderNei;
      centralUpwind::ktStencilFlags( Pm1, Np1, dir, kt->lo, kt->hi, kt->periodic,
                      firstOrderOwn, firstOrderNei );

      // see the Pm1Safe/Np1Safe comment in SPICE::computeCentralWeights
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
        // FSPICE: blend toward the stock sum_rho-weighted face pressure next to solid cells.
        // Step A: on an open face between two cells that hold gas, the gas's own
        // pressure at the open part's centroid instead (computePressFC).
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
  _____________________________________________________________________  */
//  Copied from ICE::computePressFC and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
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

    // KT (Kurganov-Tadmor) central-upwind face pressure: the own/nei
    // reconstruction stencil reads press_CC two cells out (Pm1/Np1), so
    // widen the ghost count only when the flag is on -- must match the
    // requiresVar ghost count in scheduleComputePressFC.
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
    //  FSPICE cut cells (step A; review.md item A, Colella et al. 2006 eqs. 18-21, 49):
    //  on an open face between two cells that both hold gas, the face pressure is
    //  the gas's own: the linear interpolation (p_L + p_R)/2 at the face centre,
    //  carried to the centroid of the face's open part with the neighbouring
    //  parallel faces (bilinear in 3D; a neighbour face that is covered or lacks
    //  gas drops that direction).  It replaces the stock sum_rho-weighted average,
    //  which the solid's density dominates (the gas saw its lighter neighbour's
    //  pressure).  With these face pressures and the wall pressure at the surface
    //  centroid (accumulateMomentumSourceSinks) the cut-cell gas force is exact
    //  for a linear pressure field.  Both cells of a face use the same value, so
    //  the face force stays conservative; faces next to a cell without gas keep
    //  the stock blend.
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
    //  A wall that lies on a grid face: the gas cell in front of it holds no piece of the
    //  surface (accumulateMomentumSourceSinks' p_B), and with the cell's own pressure on
    //  that face nothing held gas that left the wall: behind the flat base of a cone put
    //  into a Mach 3 flow it kept its 1042 m/s until the cell was empty (.7 Pa; G7/d16).
    //  So the face has p_B's form, p + Z u with u the gas's velocity into the solid and
    //  Z = rho c/( 1 + c dt/dx ), as while the same wall cuts the cell; but never less than
    //  the pressure an expansion leaves at a wall, p ( 1 + (gamma-1)/2 u/c )^( 2 gamma/(gamma-1) ),
    //  gamma = rho c^2/p: p + Z u is negative from about Mach .9 on.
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
          //  (whatever gas is shut in where the solid leaves no room: its pressure is the
          //  solid's.  Taken for a gas beside it, 94 bar of contact stress under a block that had
          //  landed pushed the open gas at 1 bar to 1.6 km/s in one step; rl083, 2026-12-25)
          const double roomMin = 0.25*( 1.0 - d_ktCoveredSolid );    // as the force (accumulateMomentumSourceSinks)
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
Purpose:  ICE::viscousShearStress plus the viscous dissipation inside the gas.

 Viscous dissipation, the theta^r tau^r : grad u^r term of the multi-material
 energy equation (Guilkey et al. 2004, Eq. 3): ICE books the
 viscous stresses as a momentum source only, so the kinetic energy they remove
 was lost: no viscous heating, no recovery temperature in a compressible
 boundary layer (an adiabatic M 2.5 wall stays ~300 K too cold).  With the face
 traction tau_f (the stress vector on the face, as viscous_src uses it) and the
 face velocity u_f = (u_c + u_nb)/2, the work the faces do on cell c minus the
 kinetic energy its momentum source adds (u_c . viscous_src) is
     Q_c = sum_faces  (A/2) tau_f . (u_nb - u_c)   (outward faces; = for the
           + face tau . (u_R - u_c), for the - face tau . (u_c - u_L))
 i.e. each face's dissipation A tau_f . (u_R - u_L) split half to each cell.
 Summed over cells the face work telescopes, so total energy is conserved.

 FSPICE: the solid surface is a no-slip wall for the gas, and the gas sees it
 as ICE's gas sees a Dirichlet velocity wall.  ICE puts the wall at the face
 by reflecting the ghost cell, velTau = 2 u_wall - u_1
 (ICE::computeVelTau_CCFace), so the edge velocities the stress stencil
 averages from 4 cells (computeTauX/Y/Z_driver) are the wall's on the wall's
 edges.  Here a cell whose gas is the solid's (locked to it: trace gas, or
 the equilibration's mixture fallback; weight w = InterfaceScalarExch::
 lockWeight) plays the ghost: next to cells with free gas its velTau is
 w (2 u_s - u_g) + (1 - w) u (u_g the mean over those neighbours at a corner),
 u_s = the MPM materials' velocity by volume fraction.  Without it the stencil
 averaged the trace gas's velocity (the solid's) into those edges, half a cell
 off the surface.  A cut cell holding real gas (w = 0) keeps its gas's own
 velocity: its gas is a gas, and the wall acts on it through the surface
 shear.  (Reflecting every cell with s >= 1/2 did so too in cut cells with real
 gas; on a 45 deg wall that made a second, spurious wall half a cell inside the
 gas: the 71%-solid cut cells' gas gained 1.5 tau_w A per step viscously while
 the surface shear took 1.6.)  The surface face's own stress is
 SPICE::interfaceShear's (vis_FC ~ 0 across that face: the harmonic mean of
 mu*vol_frac against the trace gas).
______________________________________________________________________*/
//  Copied from ICE::viscousShearStress and modified for SPICE.  Keep it diffable
//  against the ICE original so ICE fixes can be ported.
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

          //  FSPICE: cells whose gas is locked to the solid, next to cells with
          //  free gas, reflect the gas velocity about the solid's (see the header)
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

            //  cells the stencil reads: the patch plus one layer, inside the
            //  domain (the extra cells keep their boundary values)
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

            //  the lock weight of InterfaceScalarExch::lockWeight (1 for trace
            //  gas or the mixture fallback, 0 for real gas in a cut cell), with
            //  the sharp fraction s for the solid's (s = sum of the MPM vol_frac)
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

          //  FSPICE cut cells (step C): the open faces' full viscosity
          //  (cutFaceDiffusionWeight)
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

            //  viscous dissipation: each face's A tau . (u_R - u_L), half to each cell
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
  //  An open cell that holds real gas, with solid in a cell across one of its faces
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
    //  FSPICE cut cells: the pressure force on the gas over the open part of
    //  its cell.  MPMICE gives every material -vol_frac * grad(press_FC), the
    //  force on a mixture whose materials share the cell.  In a cell a sharp
    //  surface cuts, the gas lies on one side of the surface: the face on the
    //  solid's side carries the solid's pressure, not the gas's, and the
    //  surface pushes the gas with the gas's own pressure.  Over the gas part
    //  of the cell (apertures alpha_f, FSPICE::computeSurfaceGeometry)
    //      F_gas = - sum_f alpha_f A_f n_f ( press_FC - press_CC )
    //  (the surface term -p A_Gamma n_Gamma = +p sum_f alpha_f A_f n_f by the
    //  geometric closure).  Where every face is open this is -A grad(press_FC),
    //  MPMICE's force.  The solids take the rest of the cell's force, so the
    //  total, -A grad(press_FC), is MPMICE's: in the piston's front cell the
    //  gas is pushed ahead and the solid held back by the gas's pressure.
    //  With -vol_frac grad p the solid-side face (the piston's own ~1 bar)
    //  pushed that gas back onto the piston, and only the 1e15 lock had moved
    //  it.  Applies where real gas (vol_frac >= 10 traceVolFrac) shares the
    //  cell with solid; elsewhere (gas, solid, trace gas inside the solid)
    //  MPMICE's form is unchanged.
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

      //  the gas fraction one cell out (the wall pressure's gradient), and the
      //  gas's mass, momentum (time n) and sound speed, the solids' velocity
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

      //  Step A (review.md item A; Colella et al. 2006 eqs. 49-51): the
      //  surface pushes the cut cell's gas with the gas pressure at the surface
      //  piece's centroid x_B, not at the cell centre:
      //      p_B = p_c + grad(p) . (x_B - x_g)
      //  (p_c is the gas's cell average, the value at its centroid x_g for a
      //  linear field; grad p from the neighbours that hold gas, central where
      //  both do, else one-sided).  With the face pressures at the open parts
      //  (computePressFC) the force -sum_f alpha_f A_f n_f (p_f - p_B) is then
      //  exact for a linear pressure field (a gas at rest under gravity beside a
      //  tilted wall stays at rest).  The wall's own pressure acts along its
      //  normal only, so p_B changes the normal force, never the shear direction.
      //  Plus the reflecting-wall Riemann pressure for the gas's velocity into
      //  the surface relative to the solid (eq. 51, acoustic form),
      //      p_B += Z (u_g - u_s) . n,   Z = rho c / (1 + c dt A_B / V_gas),
      //  rho c limited so that one step removes at most the whole relative
      //  normal velocity (an explicit rho c would overshoot in cells with
      //  V_gas < c dt A_B, the small cut cells).
      CCVariable<double> cutWallPress;
      new_dw->allocateAndPut( cutWallPress, Slb->cutWallPress_CCLabel, iceIndx0, patch );
      for(CellIterator iter = patch->getExtraCellIterator(); !iter.done();iter++){
        cutWallPress[*iter] = pressCC[*iter];
      }
      constCCVariable<double> solidPart;
      new_dw->get( solidPart, Slb->solidVolFracP_CCLabel, iceIndx0, patch, m_gac, 1 );
      const double roomMin = 0.25*( 1.0 - d_ktCoveredSolid );    // below, the gas is locked to the solid (InterfaceScalarExch::lockWeight)
      //  gas shut in a neighbour without room is no gas to this cell: that face is a wall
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
        //  Gas shut in where the solid leaves it no room takes no push, and does no work
        //  (accumulateEnergySourceSinks), until it has room again: the solid carries the
        //  pressure.  (A face its neighbour's plane kept 85 % open pushed it to 7 km/s.
        //  MPMICE's mixture force is no way out: 80 km/s after 750 steps; f01163, f03374)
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
              //  (gas this cell's gas is joined to, by an open face: what lies beyond the solid
              //  is another gas.  55 bar on the far side of a thin wall made p_B 9 bar in gas at
              //  .03 bar: S7/q2, 2026-12-24)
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
            //  (no less than nothing: extrapolated from a sliver at 1e-12 Pa beside gas at 1 bar
            //  it came out at -1e5 Pa.  Only this part: below, the pull on gas that leaves the
            //  wall holds it back; without it a cell behind a piston at 8 c ran out of heat)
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
    //  Wall shear: the wall shear between the gas and the solids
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

      //  output: the force the gas exerts on the solids [N], in the gas cell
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

      //  FSPICE cut cells (above): the gas's force over its open part, shared
      //  by the ICE matls by volume; the solids take the rest of -A grad(p)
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
      //  Wall shear: the gas loses what the solids gain (already
      //  momentum over the step)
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
      //  a nearly closed cut cell: its gas takes the forces together with its
      //  neighbours' (sharedPart, redistributeCutCells)
      if( ice_matl && d_cutRedistribute ){
        //  So does what would change the speed of its gas by more than the speed of sound in
        //  one step: a push meant for more gas than the cell holds
        //  (and in the open cell beside a solid: the gas crushed in a sliver, at 50 to 100
        //  times the pressure around it, pushes there for the whole step, though it lasts a
        //  part of it: 1.6 km/s in one step beside a block landing on a wall)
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
 _____________________________________________________________________  */
//  Copied from ICE::accumulateEnergySourceSinks and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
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
    //  phi: the pressure equation's mixture face volume flux sum_m volFrac_FC*u_f
    //  [m/s] on both faces of every cell of the patch (PressureWorkFix.md 4.2)
    constSFCXVariable<double> phiX;
    constSFCYVariable<double> phiY;
    constSFCZVariable<double> phiZ;

    if( d_useCentralUpwind && !d_ice->d_impICE ){
      new_dw->get( phiX, Slb->volFlux_FCXLabel, 0, patch, m_gac,1 );
      new_dw->get( phiY, Slb->volFlux_FCYLabel, 0, patch, m_gac,1 );
      new_dw->get( phiZ, Slb->volFlux_FCZLabel, 0, patch, m_gac,1 );
    }
    else{
      //  ICE's pressure task or the implicit solve: no face override exists on
      //  these paths; same empty donor rule as
      //  SPICE::computeDelPressAndUpdatePressCC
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
          //  both faces of every cell: cell low .. cell high + offset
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

    //  SCI_DEBUG SPICE_pressWork: phi must reproduce the dilatation the
    //  pressure equation used, (delT/vol)*sum_d (phi_hi - phi_lo)*area = term2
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
    //  Build the flow work from the same face pressure operator the momentum
    //  equation uses (press<X,Y,Z>_FC) instead of from delP_Dilatate, so the
    //  internal energy this task removes is exactly the kinetic energy
    //  accumulateMomentumSourceSinks adds.  Without that pairing IE + KE is not
    //  conserved discretely and the post shock temperature is underpredicted.
    //
    //      int_eng_source_m = f_theta_m * ( -delT*( TE_flux - KE_work ) )
    //
    //  KE_work is the exact discrete KE production of the pressure force summed
    //  over all matls; it matches mom_source term for term.  TE_flux is the flux
    //  of press_FC*phi, where phi = sum_m volFrac_FC*u_f is the mixture face
    //  volume flux the pressure equation built its dilatation from (stored by
    //  SPICE::computeDelPressAndUpdatePressCC, rebuilt above from the converged
    //  face fields for ICE's pressure task and the implicit solve).  One value
    //  per face, so the flux telescopes and IE + KE is conserved, and
    //      TE_flux - KE_work = press_CC*(volume change of the pressure equation)
    //                          + sum_faces (press_FC - press_CC)*(phi - u^{n+1/2})*A
    //  the second term a product of two small differences: the internal energy
    //  change implies the pressure the pressure equation solved for.
    //  (Until 2026-11 the flux carried W, a cross weighted average of the old
    //  time CELL CENTRED velocities.  Where div(W) differed from the face
    //  dilatation the fluid was compressed by one volume change and heated for
    //  another: an EOS pressure 3-5% off the solved one per implicit step
    //  (impHotBlob), and gas cooled at constant density wherever a cell
    //  velocity had no face counterpart.  PressureWorkFix.md.)
    //
    //  The mixture compresses as one at a single equilibrated pressure, so the
    //  work is computed once for the mixture and split by
    //  f_theta = vol_frac*kappa/sumKappa -- the same compressibility weighting
    //  the delP_Dilatate form carried, since
    //     TMV*vol_frac*kappa*press*delP_Dilatate
    //       == f_theta * ( press * total mixture volume change ).
    //  Keeping that weighting matters: in a stiff/compliant pair (water/air) the
    //  compliant material must absorb nearly all of the compression work.
    //
    //  Reduces to the single material form identically: vol_frac and f_theta are
    //  literally 1.0 there.
    //
    //  M P M I C E  (d_ice->d_with_mpm)
    //  The same work face by face, relative to the cell's own mixture velocity
    //  W_c:  nu*press_FC*(phi_f - W_c)*A.  The two cells of a face together book
    //  press_FC*(W_n - W_c)*A whatever phi is; phi sets the split.
    //  Each of the points below is needed because a trace ICE matl inside a solid cell
    //  (vol_frac ~1e-12, inflated to ~1e-7 in a partly filled boundary cell)
    //  takes an f_theta share of 1e-3..1 of whatever work that cell is
    //  given, while holding ~1e-13 of the energy that work is measured
    //  against.  Any residual the operator leaves in a solid cell drives it
    //  negative (pistonValidation: Negative int_eng_L on the piston face).
    //
    //   1) W runs over ALL matls and is normalized by sum(vol_frac).  A solid
    //      occupies volume and moves, so it is part of the mixture volume
    //      flux; with W over ICE matls only, the ICE volume fraction dropping
    //      from ~1 to 1e-12 across the solid boundary reads as a jump in W.
    //      Normalizing removes the equilibration tolerance
    //      (sum(vol_frac) = 1 +- 1e-8), so a rigidly moving solid has
    //      div(W) = 0 to round off.
    //
    //   2) Each face's work, press_FC*(W_R - W_L)*A, is split between its two
    //      cells by where the face volume flux phi lies between W_L and W_R.
    //      At a gas/solid face whose flux follows the solid (what
    //      donorAcceptor builds) the solid cell books ~0 and the gas cell the
    //      whole face work, i.e. the work is done on the gas the solid pushes.
    //      (Until 2026-11 the split was by ICE mass, with W in place of phi.)
    //
    //   3) The u^{n+1/2} half step is taken on the mixture,
    //      U^{n+1/2}.sum(dp), and ICE is charged its mass share of it.  The
    //      momentum exchange moves the matls as one, so the |dp|^2 dt/(2 mass)
    //      a trace ICE matl would gain before the exchange relocks it to its
    //      host never materializes, and a solid's KE is MPM's business.
    //
    //  The MPM share of netPressWork (f_theta_MPM) is dropped below: MPM keeps
    //  its own energy books.
    //
    //  KNOWN LIMITATION: a phase that is present only in trace amounts and is
    //  far more compressible than its host (air suspended in water at
    //  vol_frac ~ 1e-12) gets an f_theta share in which its own vol_frac
    //  cancels, so kappa_m/sumKappa (~1e4 there) multiplies whatever residual
    //  this operator leaves (waterAirOscillator).  With phi from the pressure
    //  equation the leading residual, div(W) against the face dilatation, is
    //  gone; the (press_FC - press_CC)*(phi - u) term above remains.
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
    CCVariable<double> sum_volFrac;    // normalizes W                          1)
    CCVariable<double> sum_rho_ICE;    // ICE mass per volume, face split       2)
    CCVariable<Vector> sum_dp;         // mixture pressure force, half step     3)
    CCVariable<double> sum_mass;       // mixture mass,           half step     3)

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
      } else {                  // MPM matl: time n CC velocity from interpolateNCToCC_0
        new_dw->get( vel_CC,  lb->vel_CCLabel,    indx,patch,m_gac,1 );
      }

      //  a gac,1 fill needs the matching ghost count on the iterator, otherwise
      //  the layer at inter-patch faces is skipped and W is left zero there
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

        //  the pressure part of mom_source, matching accumulateMomentumSourceSinks
        //  term for term.  Gravity and the viscous source are deliberately left
        //  out: they do real work on KE and must not be drained from IE.
        double dp_X = ( pressX_FC[right] - pressX_FC[c] ) * areaX * volFrac[c];
        double dp_Y = ( pressY_FC[top]   - pressY_FC[c] ) * areaY * volFrac[c];
        double dp_Z = ( pressZ_FC[front] - pressZ_FC[c] ) * areaZ * volFrac[c];

        //  The exact discrete KE change from the pressure force is
        //  mom_source . u^{n+1/2}, NOT mom_source . u^n, because
        //  mom_L = mass*u^n + mom_source.  Using u^n leaves a spurious
        //  +|mom_source|^2/(2 mass) of heating every step: always positive,
        //  growing as |grad p|^2, so it over-predicts the post-shock
        //  temperature at strong shocks (and vanishes as delT -> 0).
        if( d_ice->d_with_mpm ){       // mixture half step, 3)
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
      //  FSPICE: face by face form of -delT*( div(W press) - W.grad(press_FC) ),
      //  see 1) - 3) above
      for(CellIterator iter = patch->getExtraCellIterator(1); !iter.done(); iter++){
        IntVector c = *iter;
        W[c] /= sum_volFrac[c];
      }

      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        IntVector c      = *iter;
        IntVector right  = c + IntVector(1,0,0);
        IntVector top    = c + IntVector(0,1,0);
        IntVector front  = c + IntVector(0,0,1);

        //  cell c's piece of TE_flux - KE_work from each face:
        //    nu * press_FC * ( phi_f - W_c ) * area,   nu = +1 high face, -1 low
        //  phi is the pressure equation's mixture face volume flux; the face
        //  total is press_FC*(W_n - W_c)*area, split by where phi lies between
        //  W_c and W_n (PressureWorkFix.md 4.5, 6)
        double TE_minus_KE =
            pressX_FC[right]*( phiX[right] - W[c].x() )*areaX
          - pressX_FC[c]    *( phiX[c]     - W[c].x() )*areaX
          + pressY_FC[top]  *( phiY[top]   - W[c].y() )*areaY
          - pressY_FC[c]    *( phiY[c]     - W[c].y() )*areaY
          + pressZ_FC[front]*( phiZ[front] - W[c].z() )*areaZ
          - pressZ_FC[c]    *( phiZ[c]     - W[c].z() )*areaZ;

        //  the u^{n+1/2} part of KE_work, taken on the mixture: ICE is charged
        //  its mass share of dt*|sum dp|^2/(2*mixture mass)
        double ICE_massFrac = sum_rho_ICE[c] * vol / sum_mass[c];
        double KE_halfStep  = ICE_massFrac * delT * sum_dp[c].length2()/( 2.0 * sum_mass[c] );

        netPressWork[c] = -delT * ( TE_minus_KE + KE_halfStep );
      }
    }

    else{
      //__________________________________
      //  mixture pressure work:  -delT*( div(press_FC*phi) - KE_work ), phi the
      //  pressure equation's face volume flux, so the internal energy change is
      //  -press * (the volume change the pressure equation used) to leading
      //  order, while the flux still telescopes (PressureWorkFix.md 4.4-4.5)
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
    //  Interface conduction: placeholder trace gas books no
    //  pressure work.  Trace gas inside the solid (vol_frac below 1e-3 where
    //  all 8 nodes are at least 5% solid; weighted 1 -> 0 up to 1e-2 as in FSPICE
    //  EqPress) deforms with its host, whose cell pressure (~1 MPa in a shocked
    //  wall) is ~150x its own: host work at that pressure heated it to 4000 K
    //  inside the T5s wall (heat exchange 0).  Its energy has no meaning, and
    //  its density is frozen in EqPress too.
    //  All other gas books its share of the conservative face form above.
    //  (Until 2026-10-28 gas next to a solid booked its 'realized' work
    //  vol*f*kappa*p*delP_Dilatate instead: the face form overheated the gas
    //  cell in front of a wall, whose node-smeared solid locked its gas to the
    //  wall and hid its mass from EqPress.  With the gas pressure from the
    //  gas's mass (FSPICE EqPress) and no face momentum lock between particle-
    //  free cells (ScalarExch::vel_FC_exchange) the face form gives the exact
    //  interface temperature (T2: 492.7 K, exact 492.3 K), and the realized
    //  form, not telescoping, lost energy: T3 drift -2.3% vs -1.0%.)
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
    //  Interface conduction: heat across the gas/solid interface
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

      //  output: the heat the gas gives the solids [W], in the gas cell
      const int condGasIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
      CCVariable<double> heatRate;
      new_dw->allocateAndPut( heatRate, Slb->interfaceHeatRate_CCLabel, condGasIndx, patch );
      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        const IntVector c = *iter;
        heatRate[c] = -condGas[c]*( 1.0/(double)delT );
      }
    }

    //__________________________________
    //  Wall shear: the kinetic energy the wall shear dissipates,
    //  heat in the gas cell (the shear's momentum is booked in
    //  accumulateMomentumSourceSinks from the same inputs)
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
    //  FSPICE cut cells: the gas's own pressure work.  In a cell a sharp
    //  surface cuts, the gas is pushed by its own force (SPICE::
    //  accumulateMomentumSourceSinks: F_gas = -sum_f alpha_f A_f n_f (p_f - p_c))
    //  and moves with its own velocity, not with the mixture's W: f_theta times
    //  the mixture work above pairs the IE with W.(total force), which there
    //  holds the solid's face pressures and velocity (terms each the size of the
    //  gas's whole energy per step, C6 wedge: +-28 K a step in cells the
    //  receding surface uncovered, 650-930 K in a 200 K expansion).  Its total
    //  energy gains the face flux and the work of the moving surface,
    //      dE_gas/dt = - sum_f nu g_f p_f u_f A_f + p_c u_s . sum_f alpha_f A_f n_f
    //  (g_f u_f the gas's face volume flux the pressure equation used, u_s the
    //  solid's velocity, the surface's area vector by the apertures' closure),
    //  its KE gains F_gas . u^{n+1/2}, and so
    //      dIE = - dt sum_f nu A_f [ p_f g_f u_f - p_c alpha_f u_s - alpha_f (p_f - p_c) u_g ]
    //            - dt^2 |F_gas|^2/(2 m_gas)
    //  = - p_c (the gas's volume change, relative to the moving surface)
    //    + (p_f - p_c)(u_f - u_g) terms (with g_f = alpha_f).
    //  Same cells as the force: real gas sharing the cell with solid.
    CCVariable<double> cutGasWork, cutGasFracE;
    CCVariable<double> cutGasKick;            // the last term, the kinetic energy of the push itself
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
      constCCVariable<double> cutWallPress;     // p_B (step A, accumulateMomentumSourceSinks)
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
      const double roomMin = 0.25*( 1.0 - d_ktCoveredSolid );    // as the force (accumulateMomentumSourceSinks)
      for(CellIterator iter = patch->getExtraCellIterator( 1 ); !iter.done(); iter++){
        if( !( 1.0 - solidPart[*iter] > roomMin ) ){
          gasFracG[*iter] = 0.0;             // (a face to a cell without room is a wall, as for the force)
        }
      }
      for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
        const IntVector c = *iter;
        if( !( cutGasFracE[c] >= 10.0*traceVolFrac && solidFracE[c] > solidTiny && gasMass[c] > 0.0 ) ){
          cutGasFracE[c] = 0.0;              // MPMICE's mixture work here
          continue;
        }
        if( !( 1.0 - solidPart[c] > roomMin ) ){
          continue;                          // shut in: no work
        }
        const Vector uG = uGasMom[c]/gasMass[c];
        const Vector uS = uSolidSum[c]/solidFracE[c];
        const double pc = press_CC[c];
        //  the face flux split as  p_c (g u_f - alpha u_s)  +  (p_f - p_c)(g u_f - alpha u_g)
        double fluxIso  = 0.0;
        double fluxFace = 0.0;
        Vector force( 0.0, 0.0, 0.0 );
        Vector openAN( 0.0, 0.0, 0.0 );            // sum_f nu alpha_f A_f e_k = -(surface area vector)
        Vector gasAN( 0.0, 0.0, 0.0 );             // ... with the gas's apertures (gasAperture)
        //  one face: nu = +1 high face, -1 low face
        //  (a face with no gas behind it, gasAperture < alpha, pushes like a wall,
        //  but it is the grid's and sweeps no volume: only the surface moves with u_s)
        auto face = [&]( int k, double nu, double alpha, double alphaGas, double gf, double uf, double pf, double A ){
          const double g = ( gf >= 0.0 ) ? gf : alpha;
          fluxIso  += nu*A*pc*( g*uf - alpha*uS[k] );
          //  the gas's part of the opening, as in the force: a closed sliver behind the face
          //  holds the solid's pressure, and its work heated the gas beside it to 8400 K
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
        //  Cause G (2026-12-08): the second part is the work of the face-to-cell
        //  pressure differences on the face-to-cell velocity differences, second
        //  order where the flow is resolved.  It may heat the gas (kinetic energy
        //  the cell velocity does not carry) but not cool it below the isentropic
        //  -p_c dV: an inviscid gas cannot lose entropy.  Behind the C6 wedge's
        //  receding rear tip the uncovered cells' gas ran at 220-275 m/s toward the
        //  symmetry plane while its inflow face carried 110-215 m/s and the
        //  symmetry face 0, against face-to-cell pressure jumps of 20-40 kPa (gas
        //  at 10-20 kPa): this part cooled it 9-19 K a step, as much as -p_c dV,
        //  to 165-170 K (physical floor ~210 K at 250 m/s, 290 K ambient).  The
        //  cooling it no longer books is energy the cell's velocity overstated.
        //  Step A: the surface pushes with p_B, not p_c.  Its excess p_B - p_c
        //  adds  (p_B - p_c)(u_g - u_s) . sum_f nu alpha_f A_f e_k  to the face
        //  part (its Riemann share heats: rho c ((u_g - u_s).n)^2 A_B dt) and
        //  (p_B - p_c) times the open area vector to the force.
        const double dpB      = cutWallPress[c] - pc;
        const double fluxWall = dpB*( Dot( gasAN, uG ) - Dot( openAN, uS ) );
        force += gasAN*dpB;
        //  (More than half the cell's heat in a step, of a sliver at many times its
        //  neighbour's pressure, waits and is shared with the gas around it, below: the
        //  neighbour gets this work from its own side of the face, so a bound on it here
        //  would make energy)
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

          //  The temperature a domain face sees, the way ICE's velTau_CC treats
          //  the velocity for the viscous stress (ICE::computeVelTau_CCFace):
          //  the extra cell holds the face value, so T_tau[ec] = 2 T[ec] - T[in].
          //  A Dirichlet wall's temperature then acts at the face, where its
          //  no-slip acts; with T[ec] = T[in] (Neumann, symmetry) nothing changes.
          //  The stock extra-cell value puts the isothermal plane half a cell
          //  outside the face.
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
            //  FSPICE cut cells (step C): the open faces' full conductivity
            //  (cutFaceDiffusionWeight), then scalarDiffusionOperator's divergence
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
        //  netPressWork is the mixture pressure work computed above; f_theta is
        //  this material's compressibility weighted share of it.
        if( ice_matl->getIncludeFlowWork() ){
          for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
            IntVector c = *iter;
            double pressWork = 0.0;
            //  placeholder: trace gas in a cell holding solid (a cut cell the
            //  surface closed, SPICE::computeCentralFluxes, or the solid's
            //  interior) books no flow work: with ~1e-13 of the cell's energy
            //  its f_theta share of the solid's p dV is meaningless
            if( cutWork && cutGasFracE[c] > 0.0 ){
              //  cut cell: the gas's own work (above), shared by volume
              pressWork = cutGasWork[c]*( vol_frac[c]/cutGasFracE[c] );
            }
            else if( placeholderWork && ( interiorP[c] > 0.5 || solidFracP[c] > 0.0 ) &&
                ( vol_frac[c] < 10.0*traceVolFrac || solidFracP[c] > 1.0 - 0.5*( 1.0 - d_ktCoveredSolid ) ) ){
              //  placeholder weight: 1 at vol_frac <= traceVolFrac, 0 at >= 10*traceVolFrac;
              //  also where FSPICE's equilibration treats the cell as MPMICE's
              //  mixture (room below phiMin/2, InterfaceScalarExch::lockWeight):
              //  gas the surface closed in faster than its predicted room is
              //  squeezed there to the solid's pressure, and its f_theta share
              //  of the solid's work took it to 1e8 K (C6 wedge base, x+ corner)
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
      //  (also added to heatCond_src, which is output only past this point)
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
      //  viscous dissipation inside the gas (SPICE::viscousShearStress): the
      //  kinetic energy the viscous momentum source removes, as heat
      if( ice_matl ){
        constCCVariable<double> viscousHeat;
        new_dw->get( viscousHeat, Slb->viscousHeat_CCLabel, indx, patch, m_gn, 0 );
        for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
          const IntVector c = *iter;
          int_eng_source[c] += viscousHeat[c]*delT;
        }
      }

      //__________________________________
      //  Wall shear: the shear's dissipated kinetic energy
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
      //  a nearly closed cut cell: its gas takes the heat together with its
      //  neighbours' (sharedPart, redistributeCutCells)
      //  So does any cut cell with what would take more than half the heat its gas holds.
      //  Through an open face the little gas of a small room can expand by several times its
      //  volume in one step, and the work at the old pressure then exceeds its heat: 137 % in
      //  a crack of .28 cells opening at 30 m/s, two cells of 14 % room side by side
      //  (2026-12-25).  Elsewhere a step takes far less: nothing waits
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
            //  Of the push the part 1 - pushWaits acts now, and its own kinetic energy
            //  ( 1 - pushWaits )^2 kick is the cell's to pay; the rest goes with the push that
            //  waits.  (Handed on without its push, the neighbours paid for a gas that had been
            //  sped up by 1.4 km/s: heat below zero in the burning grain R9/q1)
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
  //  The cut-cell surface geometry of FSPICE::computeSurfaceGeometry, per cell:
  //  the area vector A n of the surface piece it holds (n into the solid;
  //  zero where it holds none, or two), its plane n.(x - x_cell) = c, and the
  //  centroids of its gas and solid parts (offsets from the cell centre).
  struct SurfaceGeometry {
    const constCCVariable<Vector> & areaN;
    const constCCVariable<double> & plane;
    const constCCVariable<Vector> & gasCentroid;
    const constCCVariable<Vector> & solidCentroid;
    const Vector                    dx;
  };

  //______________________________________________________________________
  //  Step C (review.md item C; Johansen & Colella 1998, Colella et al. 2006
  //  refs [9, 11, 18]): the gas-side normal gradient at the surface piece's
  //  centroid x_B from two points on the normal into the gas, at distances
  //  d1 < d2 where the normal crosses the k-th and (k+1)-th planes of cell
  //  centres across the dominant direction, each point interpolated
  //  (bi)linearly from the cell centres on its plane.  The quadratic through
  //  the wall value and the two points gives
  //      dphi/dn = ( phi_eff - phi_wall )/deltaEff,   deltaEff = d1 d2/(d1 + d2),
  //      phi_eff = ( d2^2 phi(P1) - d1^2 phi(P2) )/( d2^2 - d1^2 ),
  //  exact for a quadratic profile.  phi_eff is stored as weights c_i on up
  //  to 8 cells.  Every weighted cell must be pure gas (s = 0: its value is at
  //  its centre): the planes k = 1, 2 first, then 2, 3 and 3, 4 (a cut cell next
  //  to the piece); only where no pair has pure gas (a gas gap under two cells)
  //  does the pair's own two-point form stay.  The same stencil serves every
  //  orientation, a face-aligned surface included.
  //
  //  Which cells count changes smoothly with where the surface cuts the grid.  A cell
  //  whose centre stands n from the surface holds no solid from half = 1/2 sum_i |n_i| dx_i
  //  on; the cells of one plane differ in n by up to tilt = sum_(i != d) |n_i| dx_i.  Each
  //  counts with
  //      beta = ( n - half )/tilt,  0 <= beta <= 1,
  //  a plane's point is the mean of its cells (interpolation weight x beta) at their
  //  mean distance, and the pair (k, k+1) takes the share B_k = sum w beta of its first
  //  plane, the next pair the rest.  A switch instead, from one pair to the next as soon
  //  as a cell held 1 % of solid, moved the points out a whole row: the gas beside a
  //  tilted wall is nearly uniform, so its friction goes as 1/d1 + 1/d2, and walls of one
  //  slope 1:3 had 32 to 40 % too little of it (n4) by how they cut the grid, 9 points
  //  apart at n8 and 7 at n16 (2026-12-23).  With one weight for every wall of a slope it
  //  varies by 2 %.  Along a grid axis tilt = 0: the first pair alone.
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
    //  a weight that is only the round-off of a point standing on the next cell's
    //  centre line does not count: 4e-12 of a cut cell moved the points of a 45 deg
    //  wall out a layer (deltaEff 0.85 -> 1.61 dx, its friction 0.61 of itself)
    const double roundOff = 1.0e-6;
    double half = 0.0;
    double tilt = 0.0;
    for( int k = 0; k < 3; k++ ){
      half += 0.5*std::fabs( n[k] )*dx[k];
      if( k != ds ){
        tilt += std::fabs( n[k] )*dx[k];
      }
    }
    //  the points: plane k = 1 .. 4, d[k-1] its distance, share[k-1] = B_k (0: no point)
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
      double off = 0.0;                                // the mean distance less dP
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
          //  (at most 4 cells from the owner in any direction: the callers' ghost
          //  layers, so the choice never depends on the patch layout)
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
  //  The gas node - solid node pairs of the surface piece in cell b: the
  //  geometry of SPICE::interfaceConduction, shared with SPICE::interfaceShear.
  //      fn( g, sc, wc, A, n, deltaG, deltaS, eb )
  //  g, sc = the gas and solid nodes; wc = the cell whose (trace) gas gives the
  //  wall's properties (the nearest wholly solid cell from sc into the solid,
  //  at most 2 cells on); A = the pair's share of the surface area
  //  [m^2]; n = the surface normal (into the solid); deltaG, deltaS = the
  //  normal distances [m] of the gas node's gas centroid and of the solid
  //  node's solid centroid to the surface; eb = the piece's wall-normal
  //  stencil (step C, ebNormalStencil; eb.ok false where none).
  //
  //  Owners are the cells with a surface piece, A n = -sum_f alpha_f A_f n_f
  //  (computeSurfaceGeometry): cut cells, and one cell of each face-aligned
  //  surface.  The piece's area is shared among the directions d by n_d^2
  //  (over the directions whose gas-side neighbour a = b - sign(n_d) e_d is in
  //  the domain), and in each direction among pairs blended as the surface
  //  crosses b so the conductance changes continuously:
  //      solid node:  s_b >= 1/2: b;   s_b < 1/2: b phi + c (1 - phi),
  //                   phi = 2 s_b,   c = b + sign(n_d) e_d;
  //      gas node:    s_b <= 1/4: b's own gas;  s_b >= 1/2: a;  lam = (s_b - 1/4)/(1/4)
  //                   of a between.  A cut cell with half its room or less has its
  //                   gas pocket refilled every step from its upstream neighbour
  //                   (flow along a staircase zigzags between cells), so its state
  //                   is that of about half a cell out, not of its centroid: at
  //                   45 deg the 71%-solid cells' gas, 0.17 dx from the wall, moved
  //                   at 283 m/s like the gas 0.55 dx out, and its pair's gradient
  //                   was ~3x too steep.
  //  Only a cell holding real gas can be a gas node (gasReal, gas vol_frac >= 10
  //  traceVolFrac, the test of computeCentralFluxes).  The heat and the shear are
  //  the flowing gas's (the stencil eb), so the cell they are charged to must hold
  //  that gas: a direction whose gas side has none is dropped and its share of the
  //  area goes to the others.  Picked by direction alone, a nearly solid cell the
  //  surface had closed, with 1e-6 of its gas left, paid for heat and shear drawn
  //  at the 426 K, 1630 m/s of the gas above: -30 to -100 kJ/kg a step, colder than
  //  the 300 K steel, 81 K (dc2MPM15mm, [118,59] at step 1929; 2026-12-19).  (The
  //  solid's own placeholder gas was charged the same; ICE's min_int_eng floor, all
  //  the energy its mass holds, hid it.)
  //  The shares add up to the piece's area, and the distances are measured
  //  along n from the piece's plane, so a tilted surface gets its true area
  //  and its true normal gradients; at a face-aligned surface this is the
  //  two-point flux across the face, distances dx/2.
  //  A cut cell holding two surface pieces (a solid thinner than a cell; its
  //  A n then cancels, computeSurfaceGeometry stores 0) keeps the per-direction
  //  form from s alone: n = grad s/|grad s|, the surface along each d at
  //  xi = 1 - s_b from the gas-side face, the face area normal to d.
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
    //  b's own gas can be a gas node (below half solid; the pairs say where)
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
          continue;                                    // no gas to exchange on this side
        }
        use[d] = true;
        wSum  += n[d]*n[d];
      }
      if( !( wSum > 0.0 ) ){
        return;
      }
      //  the normal distances to the piece's plane of a gas node's gas
      //  centroid and of a solid node's solid centroid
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
        //  the cell whose gas gives the wall's properties: the solid node if
        //  it is wholly solid (its trace gas is held at the solid's
        //  temperature), else up to two cells further into the solid along d
        //  (a cut cell holds real gas at its own temperature: on a 45 deg wall
        //  its viscosity was 3.2x the wall's, and the shear and heat ~2x)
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
          //  b's own gas pocket (room <= 1/2) is refilled from its upstream
          //  neighbour every step: its state is not that of its centroid,
          //  so the gas node is the gas-side neighbour a
          pair( a, b, wd );
        } else {
          const double phi = 2.0*std::max( sb, 0.0 );
          //  gas node: b's own gas below s_b = 1/4, a above 1/2, blended
          //  between (continuous as a moving surface crosses the cell)
          //  (all from the one that holds real gas, where only one does)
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
    //  two surface pieces in one cut cell: the per-direction form from s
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
        continue;                                      // no gas to exchange on this side
      }
      const double wd = gs[d]*gs[d]/gs2;
      const double xi = 1.0 - sb;
      const double h  = dx[d];
      const double A  = faceA[d];
      if( sb >= 0.5 ){
        const double theta = !ownGas ? 0.0 : ( !gasA ? 1.0 : 2.0*( 1.0 - sb ) );
        //  gas a (full cell, at xi + 1/2), solid b (partial, centroid at sb/2)
        fn( a, b, b, wd*( 1.0 - theta )*A, n, ( xi + 0.5 )*h, 0.5*sb*h, noEB );
        //  gas b (sliver, centroid at xi/2), solid b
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
 Purpose:   FSPICE: the heat conducted across the gas/solid surface in one
            time step, as energy sources for the gas (gasSrc, J) and for each
            MPM material (solidSrc, J).  The gas loses exactly what the solids
            gain.

 Why: with the solid's volume fraction where its particles are, the cell in
 front of a wall holds gas only and the wall cell solid only.  ICE's
 conduction across that face uses the harmonic mean of k*vol_frac, which is
 ~0 against the trace gas inside the solid, so the surface face needs its own
 flux.  This is the face flux of the conduction term at a sharp surface, not
 a sub-grid model: the two-point series conductance
     q A = G (T_g - T_s),     G = A / ( delta_g/k_g + delta_s/k_s ),
 delta = each centroid's distance to the surface (dx/2 at a face-aligned
 wall), k_s = the MPM thermal_conductivity, and k_g the gas's conductivity
 over its half cell by SPICE's rule at a Dirichlet wall: the harmonic mean of
 thermalCond_CC at the gas node and at the surface temperature.  The surface
 value is the gas's own in the solid cell (trace gas held at the solid's
 temperature by the exchange), as the ghost cell's is at a domain wall, so a
 sharp surface and a domain wall conduct alike.  (k at the gas node alone
 overstated hot-gas-on-cold-wall fluxes, ~+50% at 1200 K on 300 K; the
 harmonic mean understates them by about as much; both converge.)
 Nothing is conducted when the gas material's <thermal_conductivity> is 0.

 Where the surface is: the cut-cell geometry of FSPICE::computeSurfaceGeometry
 (forInterfacePairs).  Each cell holding a piece of the surface has its area
 vector A n = -sum_f alpha_f A_f n_f (the apertures' closure; n into the
 solid) and its plane; the pairs (gas node, solid node) of the piece share its
 area A, and delta_g, delta_s are the normal distances of the gas node's gas
 centroid and the solid node's solid centroid to that plane.  So a tilted
 surface conducts over its true area along its true normal (a 45 deg wall
 through per-direction face areas had sqrt 2 too much area), and a
 face-aligned surface is the two-point flux across the face, delta = dx/2.
 The pairs are blended as the surface crosses a cell so that G changes
 continuously (see forInterfacePairs).  With several MPM materials each takes
 its share of the MPM vol_frac.

 Time integration, per pair, point implicit:
     dE = G dt (T_g - T_s) / ( 1 + dt SumG_g/C_g + dt SumG_s/C_s )
 SumG = the conductances of every pair on that node, C = its heat capacity
 rho V cv: the explicit flux when dt SumG/C << 1, no overshoot for a node
 with little gas.  Inputs are start-of-step values (gas T and rho from the
 old DW, solid T from interpolateNCToCC_0), so each PITCH outer iteration
 books the same energy; the result does not depend on the patch layout.
 _____________________________________________________________________  */
void SPICE::interfaceConduction( const Patch                       * patch,
                               DataWarehouse                     * old_dw,
                               DataWarehouse                     * new_dw,
                               const double                        delT,
                               CCVariable<double>                & gasSrc,
                               std::vector< CCVariable<double> > & solidSrc )
{
  //  the gas conducts only when its <thermal_conductivity> is nonzero: the same
  //  test accumulateEnergySourceSinks applies to the gas's own conduction
  //  (with gasCombustion, thermalCond_CC then holds the mixture conductivity).
  //  Conducting across the interface without conducting inside the gas
  //  drains only the gas cell at the wall.
  ICEMaterial* gasMatl = (ICEMaterial*) m_materialManager->getMaterial( "ICE", 0 );
  if( gasMatl->getThermalConductivity() == 0.0 ){
    return;
  }
  const int gasIndx = gasMatl->getDWIndex();
  const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );

  const Vector dx   = patch->dCell();
  const double vol  = dx.x()*dx.y()*dx.z();
  const double tiny = 1.0e-100;

  //  ghosts: owners up to 3 cells outside the patch, their nodes up to 4, the
  //  wall-property cell up to 2 more
  constCCVariable<double> s, Tg, kg, rhoG, cvG;
  new_dw->get( s,    Slb->solidVolFracP_CCLabel, gasIndx, patch, m_gac, 6 );
  constCCVariable<Vector> surfAreaN, gasCentroid, solidCentroid;
  constCCVariable<double> surfPlane;
  new_dw->get( surfAreaN,     Slb->surfaceAreaN_CCLabel,  gasIndx, patch, m_gac, 3 );
  new_dw->get( surfPlane,     Slb->surfacePlane_CCLabel,  gasIndx, patch, m_gac, 3 );
  new_dw->get( gasCentroid,   Slb->gasCentroid_CCLabel,   gasIndx, patch, m_gac, 4 );
  new_dw->get( solidCentroid, Slb->solidCentroid_CCLabel, gasIndx, patch, m_gac, 4 );
  const SurfaceGeometry geo{ surfAreaN, surfPlane, gasCentroid, solidCentroid, patch->dCell() };
  constCCVariable<double> vfG;                  // which cells hold real gas (forInterfacePairs)
  new_dw->get( vfG,  lb->vol_frac_CCLabel,      gasIndx, patch, m_gac, 4 );
  const double realGas = 10.0*1.0e-3;           // 10 traceVolFrac, as computeCentralFluxes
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
  //  index windows: the patch's cells grown by g layers, not past a
  //  non-periodic domain face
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
  //  G = the pair's two-point conductance (the damping's); Gw (Tw - T_s) the
  //  flux: step C, the wall-normal stencil's gas side (deltaEff, phi_eff = Tw)
  //  where the piece has one, else the gas node's own (Gw = G, Tw = T_g)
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
        //  the gas's conductivity across the half cell to the surface: SPICE's
        //  Dirichlet-wall rule, the harmonic mean of its value at the surface
        //  temperature (the trace gas in the solid cell, held at the solid's
        //  temperature, plays the wall's ghost) and at the gas node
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
          //  two-point conductance: gas centroid to the surface (deltaG) in
          //  series with the surface to the solid centroid (deltaS)
          const double G = share*A/( deltaG/k + deltaS/kS[i] );
          double Gw = G;
          double Tw = Tg[g];
          bool   ebIn = eb.ok;                 // (step 1's owners reach past the window; it uses G only)
          for( int e = 0; ebIn && e < eb.n; e++ ){
            ebIn = inWindow( Tg, eb.cell[e] );
          }
          if( ebIn ){
            Tw = 0.0;
            for( int e = 0; e < eb.n; e++ ){
              Tw += Tg[eb.cell[e]]*eb.c[e];
            }
            //  the gradient is the wall's: the conductivity at the surface
            //  temperature (the wall-property cell's), not the half-cell mean
            const double kWall = ( kW > 0.0 ) ? kW : k;
            Gw = share*A/( eb.deltaEff/kWall + deltaS/kS[i] );
          }
          fn( g, sc, i, G, Gw, Tw );
        }
      });
  };

  //__________________________________
  //  1) every node's total conductance (nodes up to 2 cells outside the
  //     patch: a pair with one node in the patch can have its other node there; the
  //     owners of these are up to 3 cells out)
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
  //  2) the energy each pair moves, booked on this patch's nodes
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
 Purpose:   FSPICE: the wall shear between the gas and the solid over one
            time step: momentum for the gas (gasMom, kg m/s) and for each MPM
            material (solidMom); the gas loses exactly what the solids gain.
            gasHeat (J, optional): the kinetic energy the shear dissipates,
            booked as heat in the gas cell.

 The momentum form of SPICE::interfaceConduction, on the same pairs
 (forInterfacePairs), and for the same reason: ICE's viscous stress carries
 nothing across the surface face (harmonic mean of mu*vol_frac, ~0 against the
 trace gas inside the solid).  The surface is no-slip, so per pair the gas's
 velocity relative to the solid, tangential to the surface (n = the surface
 normal of the cut-cell geometry, forInterfacePairs),
     u_t = (v_g - v_s) - ((v_g - v_s).n) n,
 gives tau = mu u_t/delta_g, delta_g = the gas centroid's distance to the
 surface along n (dx/2 at a face-aligned wall), over the surface's true area
 (forInterfacePairs): the same face gradient ICE uses at a
 Dirichlet velocity wall (velTau_CC), with ICE's face viscosity there, the
 harmonic mean of the gas node's and the surface-temperature value (the gas
 in the solid cell, as for interfaceConduction's k_g).  The normal part of the relative
 velocity, u_n = ((v_g - v_s).n) n, carries ICE's normal stress at that wall,
 (4/3) mu u_n/delta_g (tau_nn = 2 mu du_n/dn - (2/3) mu div u with the
 reflected ghost, whose tangential derivatives vanish on the wall face); the
 no-penetration itself is the face exchange's.  G = A mu/delta_g (kg/s) is
 applied point implicitly (A = the pair's share of the surface area),
     J = G dt [ u_t/( 1 + dt SumG_g/m_g + dt SumG_s/m_s )
              + (4/3) u_n/( 1 + (4/3)( dt SumG_g/m_g + dt SumG_s/m_s ) ) ],
 m = the node's mass.  No shear when the gas material has no viscosity
 (isDynViscosityDefined, as ICE's own viscous stress), or where it is 0.
 Heat: D = J.u - |J|^2 (1/m_g + 1/m_s)/2 >= 0 (u = v_g - v_s), the kinetic
 energy the pair loses, goes into the gas cell, so the shear conserves energy.
 Inputs are start-of-step values (gas velocity and density from the old DW,
 solid velocity from interpolateNCToCC_0), so accumulateMomentumSourceSinks
 and accumulateEnergySourceSinks (each calls this) and every PITCH outer
 iteration see the same pairs.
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
  //  the wall shear is the surface face's part of the gas's viscous stress:
  //  off when the gas material has none, the switch SPICE::viscousShearStress
  //  uses.  (With gasCombustion the viscosity field is filled whatever the
  //  input says; testing it turned the wall shear on for an inviscid gas,
  //  a no-slip wall with no viscosity to spread it.)
  if( !gasMatl->isDynViscosityDefined() ){
    return;
  }
  const int gasIndx = gasMatl->getDWIndex();
  const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );

  const Vector dx   = patch->dCell();
  const double vol  = dx.x()*dx.y()*dx.z();
  const double tiny = 1.0e-100;

  //  ghosts as interfaceConduction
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
  constCCVariable<double> vfG;                  // which cells hold real gas (forInterfacePairs)
  new_dw->get( vfG,  lb->vol_frac_CCLabel,      gasIndx, patch, m_gac, 4 );
  const double realGas = 10.0*1.0e-3;           // 10 traceVolFrac, as computeCentralFluxes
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
  //  index windows (as interfaceConduction)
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
  //  G = the pair's two-point drag coefficient (the damping's), Gw u_t / Gw u_n
  //  = the wall flux's drive: step C, the wall-normal stencil's gradient where
  //  the piece has one (Gw = G deltaG/deltaEff, u from its phi_eff), else the
  //  gas node's own (Gw = G); rel = the gas node's velocity relative to the
  //  solid's (the dissipated energy's)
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
        //  the gas's viscosity across the half cell to the surface: SPICE's
        //  Dirichlet-wall rule (harmonic mean of the surface-temperature value,
        //  the trace gas in the solid cell, and the gas node's), as in
        //  interfaceConduction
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
          //  two-point drag: tau = mu u_t/delta_g, delta_g the gas centroid's
          //  normal distance to the no-slip surface (normal stress: 4/3 of it)
          const double G = share*A*m/deltaG;
          Vector relW = rel;
          double Gw   = G;
          bool   ebIn = eb.ok;                 // (step 1's owners reach past the window; it uses G only)
          for( int e = 0; ebIn && e < eb.n; e++ ){
            ebIn = inWindow( velG, eb.cell[e] );
          }
          if( ebIn ){
            Vector uEff( 0.0, 0.0, 0.0 );
            for( int e = 0; e < eb.n; e++ ){
              uEff += velG[eb.cell[e]]*eb.c[e];
            }
            relW = uEff - velS[i][sc];
            //  the gradient is the wall's: the viscosity at the surface
            //  temperature (the wall-property cell's), not the half-cell mean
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
  //  1) every node's total drag coefficient (nodes up to 2 cells outside the
  //     patch: a pair with one node in the patch can have its other node there; the
  //     owners of these are up to 3 cells out)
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
  //  2) the momentum each pair moves (and the heat it makes), booked on this
  //     patch's nodes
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
        //  term1: compression.  delP_Dilatate is the net face volume flux
        //  over (vol*sumKappa), so vol_frac*kappa*vol*delP is this matl's
        //  f_theta share of that flux.  Keep vol here.
        //
        //  term2: thermal expansion, a fraction of the matl's own volume
        //  mass*sp_vol = vol_frac*TMV (FSPICE and MPMICE normalize vol_frac by TMV,
        //  pure ICE has TMV = vol).  With vol in its place the change was
        //  scaled by vol/TMV: gas cooled by the wall in a cell with TMV < vol
        //  lost more than its whole volume (sp_vol_L < 0,
        //  detonationChannelMPM).  With TMV an ideal gas gives
        //  sp_vol_L/sp_vol_old = T_new/T_old, always > 0.
        double term1 = -vol_frac[m][c] * kappa[c] * vol * delP[c];
        double term2 = delT * TMV_CC[c] *
                             (vol_frac[m][c] * alpha[m][c] * Tdot[m][c] -
                                               f_theta[c] * sum_therm_exp[c]);

        // This is actually mass * sp_vol
        double src    = term1 + if_mpm_matl_ignore[m] * term2;
        //  FSPICE, the trace of gas a cell of solid keeps: the change is linear in delP and Tdot,
        //  and beside a solid whose pressure jumps it can take more than the trace's whole volume
        //  (a few 1e-12 to 1e-9 of the cell; 83 rejected steps in the crushed block S5/q1).  A
        //  loss is taken implicitly, V -> V/( 1 + |src|/V ): the same to first order, never below zero.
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
      //  Only the gas: it is what the advection carries on.  A solid's volume comes from
      //  its particles, and nothing reads its sp_vol_L.  Where the solid is absent that is
      //  a placeholder (mass*sp_vol 1e-27) whose compression can exceed it many times at
      //  any time step, so the step was rejected and halved for ever (a 4-cell film burst
      //  by a detonation, edge case R4/t4: 12 000 rejections, delT 1e-11 s).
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
 _____________________________________________________________________  */
//  Copied from ICE::advectAndAdvanceInTime and modified for SPICE.  Keep it diffable against the
//  ICE original so ICE fixes can be ported.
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
      //  FSPICE small-cell merging (cause H, 2026-12-08).  A small cut cell S
      //  (room < 1/2) is mixed with its targets T (Hu, Khoo, Adams & Huang, J.
      //  Comput. Phys. 219 (2006)) in every conserved variable, not only in mass:
      //  its specific momentum, total energy, sp_vol and transported scalars are
      //  relaxed onto its targets', face by face, by the open-area share w its
      //  mass mixing uses (daMergeFace),
      //      dQ_S = -dQ_T = w mu (q_T - q_S),   mu = m_S m_T/(m_S + m_T),
      //  from the Lagrangian state (ghosted, so both patches of a face book the
      //  same exchange: conservative).  With one target S and T leave at their
      //  mass-weighted mean; a target several small cells pull on is capped at a
      //  total pull of 1 (no overshoot).  Kinetic energy the merge removes stays
      //  in E, so int_eng_adv takes it (E is merged with the momentum).
      //  Why: a small cell's gas responds alone to the cut-cell pressure force
      //  over its open faces, F = -A sum alpha (p_f - p_c), on a few percent of a
      //  cell's gas: at 26.6 deg the 92%-solid static slivers (room 0.08, open
      //  face 0.25) took 30 m/s a step from the cut cells' +-2..5% pressure
      //  scatter and ran at 1.6-1.9x the free stream (717 vs 472 m/s at 0.4 us,
      //  still above it at 25 us), feeding the near-wall rows.  Merged, the pair
      //  feels the force on the pair (the shared face cancels) on the pair's mass.
      //  Grid-aligned static walls have no small cell: unchanged.
      const IntVector unitV[3] = { IntVector(1,0,0), IntVector(0,1,0), IntVector(0,0,1) };
      const double tinyMass = 1.0e-100;
      auto mergeW = [&]( int k, const IntVector & f ) -> double {
        return ( k == 0 ) ? mergeX[f] : ( k == 1 ) ? mergeY[f] : mergeZ[f];
      };
      //  a target's total pull from its small neighbours, capped at 1
      auto targetCap = [&]( const IntVector & T ) -> double {
        double pull = 0.0;
        for( int k = 0; k < 3; k++ ){
          const double wLo = mergeW( k, T );                 // + : T - unit is small
          const double wHi = mergeW( k, T + unitV[k] );      // - : T + unit is small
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
      //  qAdvected += the merge exchange of the extensive Lagrangian quantity qL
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

      //  KT fluxes: set before any advect call so mass/mom/int_eng/
      //  sp_vol/transported-var advection all pick up the central-upwind
      //  fluxes (CentralUpwindAdvector::advectMass/advectQ throw without
      //  them).  The ICE original carried them in advectVarBasket.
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

        //  FSPICE no-penetration faces carry the donor's own specific values
        //  (first order) where the transfer may take up to half a donor's gas
        //  (mixing, closing): a reconstructed face value would overdraw its
        //  energy.  Plain transport between two regular gas cells (daReconFace
        //  = 1) advects reconstructed values, and wall-side stencil cells are
        //  replaced by the gas profile's linear continuation (cause F,
        //  CentralUpwindAdvector::advectQ_massSpecific)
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
      //  FSPICE: the quadratic wall fit of the carried velocity, heat and specific
      //  volume (CutWallFit.h), with the wall's values: its velocity, the gas's heat
      //  and volume at its temperature.  The species have none.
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
      //  Advect total energy, E = int_eng + KE, and recover the internal
      //  energy from the advected momentum:
      //      int_eng_adv = E_adv - |mom_adv|^2/(2 mass_adv)
      //  Advective KE dissipation -> heat (DeBar-style fix): upwind advection
      //  of momentum is diffusive, so the KE of the advected momentum is less
      //  than the KE the same operator transports conservatively.  Physically
      //  that deficit is the irreversible shock heating (entropy production);
      //  without it the post-shock temperature is underpredicted, and the
      //  error grows with shock strength.  Advecting E conservatively hands the
      //  deficit to int_eng, so IE + KE is conserved jointly across the
      //  advection step.  Identical to advecting int_eng and KE separately and
      //  adding the KE deficit, up to the limiter of a limited (second order,
      //  central upwind) reconstruction, which now acts on E; one advected
      //  quantity instead of two.  AMR refluxing corrects E through the
      //  int_eng flux labels.  Companion to the consistent pressure-work
      //  formulation in accumulateEnergySourceSinks.
      {
        CCVariable<double> E_L;
        new_dw->allocateTemporary( E_L, patch, m_gac, 2 );

        //  a material can be all but absent from a multi-material cell, so floor
        //  the mass the same way computeLagrangianValues does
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
        fitAdvector->setFitQuantity( CentralUpwindAdvector::FitQuantity::none );   // the species, below
      }
      mergeSmallCells( q_advected, sp_vol_L );

      for(CellIterator iter = patch->getCellIterator(); !iter.done();  iter++){
        IntVector c = *iter;
        sp_vol_adv[c] = (sp_vol_L[c] + q_advected[c]) ;
      }

      //__________________________________
      //  step D1: each cell's advected change, for redistributeCutCells (total
      //  energy: the E the advection moved, as int_eng_adv was built from it)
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
                if( d_cutRedistribute ){                 // step D1: the advected change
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
 Task:      SPICE::redistributeCutCells   (FSPICE step D)
 Purpose:   Colella, Graves, Keen & Modiano, J. Comput. Phys. 211 (2006)
            eqs. 11-16: the hybrid conservative / nonconservative update of a
            cut cell with redistribution of the difference.
 For each conserved X (mass, momentum, total energy, sp_vol*mass and every
 transported scalar) the step gave cell c the change dX_c: its face fluxes
 (SPICE::advectAndAdvanceInTime) and its sources (forces and their work, friction,
 conduction, reactions).  Per unit gas volume, in a cell of room kappa = 1 - s (V
 the cell volume):
     D^C_c  = dX_c/(kappa_c V)
     D^NC_c = sum_{k in N(c)} kappa_k D^C_k / sum kappa_k      (3x3(x3) block,
              cells holding real gas, c included)
 The cut cell keeps the hybrid kappa_c D^C_c + (1 - kappa_c) D^NC_c, i.e. it
 gives up
     delta_c = (1 - kappa_c)( dX_c - kappa_c V D^NC_c ),
 which its neighbours k take in proportion to their gas mass after the
 advection (eq. 15, mass weighting).  A small cell then changes like its
 neighbourhood (stable at the regular cell's time step) and the total is
 conserved.  The fluxes use the room at the end of the step (the transport's
 prediction), the sources the room at its start, when they acted (Day et al. 2022).
 Every field takes the same operations.  A source left out is not balanced: in a
 steady flame the cell would keep its heat of reaction and hand on the cold gas
 that carries it away.
 Bounds.  An averaged change is no change of the cell's own gas where the
 neighbours hold other gas (a shock, a flame, a contact): density, composition and
 heat then leave the range of every gas around (a 10:1 contact along a cut row ran to
 7000 K in three steps).  So the cell takes only the share a <= 1 of the relaxation, one
 for all fields and neighbours, that keeps every cell it touches between the gas
 states of its neighbourhood, and mixes states with its neighbours for the rest.
 Moving walls.
  - The swept room's change of density is relaxed with the fluxes that answer it:
    in a uniform flow that carries the surface along the two cancel.
  - A cell finds the room the surface leaves it at the end of the step
    (FSPICE::computeSolidVolFracNext), not quite the predicted one: its neighbours' gas
    fills the difference as it is, at no work.
  - A cell of a few percent room (sharedPart) is no cell of its own: its gas is its
    neighbours', and the forces and heat it could not take alone (cutDeferred*) are
    taken together: once the gas is exchanged, the cell and all it is joined to take them
    in proportion to their mass, so the gas moves as one.  So a cell opens and closes
    without a jump, but for the last 1%.
 Which cells take part is computeCentralFluxes' classification (cutRedistClass_CC),
 one rule for every wall speed.  Cells it does not touch keep their bits.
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
      //  ring(c) = how many layers outside the patch c lies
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

      //  the cells some patch fills.  Beyond a periodic face the level keeps only the images
      //  of the patches that touch it: where those are narrower than the window, what lies
      //  behind them was never written, and is no cell here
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

      //  the classes are computeCentralFluxes' (one rule, every wall speed)
      std::vector<char> member( nCell, 0 ), counted( nCell, 0 ), donor( nCell, 0 );
      std::vector<char>   emptied( nCell, 0 );         // the surface leaves the cell no room by the end of the step
      std::vector<double> gain( nCell, 0.0 );          // room found at the end of the step beyond the transport's prediction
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
          //  (a room below the limit of real gas, cutGasMin, holds none next step: the
          //  surface got further than the transport predicted.  The cell closes now: it
          //  gives its gas away in one piece and is no neighbour to anyone.  Left in the
          //  exchange with a millionth of its gas, its energy came out as -4e7 J/kg:
          //  the imploded tube S7/q1, 2026-12-23)
          double found = 1.0 - sNext[c];
          //  (so does a sliver, wherever the surface ends: what flowed in must go on)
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
        continue;                                      // no cut cell near: bits kept
      }

      //__________________________________
      //  the fields, all extensive: mass, momentum, total energy, sp_vol*mass and
      //  the transported variables (species).  Per field: XL the Lagrangian state,
      //  dX its change by the advection, src the change its forces and heat
      //  sources made in the Lagrangian phase (part of XL)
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
      std::vector<double> shared( nCell, 0.0 );        // sharedPart: how far a cell's gas is its neighbours'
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
          //  (gas a model makes comes with its mass, momentum and heat together: with the
          //  heat alone handed on, the new gas of a burning surface stayed behind cold)
          const Vector made = models ? momSrc[c] + modelMom[c] : momSrc[c];
          q[fM] = models ? modelMass[c] : 0.0;
          for( int k = 0; k < 3; k++ ){
            x[fP + k] = momL[c][k];
            d[fP + k] = dP[c][k];
            q[fP + k] = made[k];
          }
          x[fE] = engL[c] + 0.5*momL[c].length2()/mL;
          d[fE] = dE[c];
          //  the energy the step's sources gave: the forces' kinetic energy and all
          //  the heat (pressure work, friction, conduction, reactions)
          const double before = mL/std::max( mL - q[fM], minMass );       // 1 without new gas
          q[fE] = 0.5*( momL[c].length2() - ( momL[c] - made ).length2()*before )/mL
                + heatSrc[c] + ( models ? modelEng[c] : 0.0 );
          q[fV] = q[fM]*spVolL[c]/mL;
          x[fV] = spVolL[c];
          d[fV] = dV[c];
          //  what waited (sharedPart): the forces, their work on the gas as it moves
          //  after the part it took, and the heat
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
      //  the state after the advection, without what waits: that is no gas state of the cell
      //  alone (a push meant for the gas around it, on 1 % of a cell: kinetic energy past
      //  the total)
      std::vector<double> UA( nCell*nF );
      for( int i = 0; i < nCell*nF; i++ ){
        UA[i] = XL[i] + dX[i];
      }
      auto mass = [&]( const std::vector<double> & U, int i ) -> double { return std::max( U[i*nF], minMass ); };

      //__________________________________
      //  Each cut cell c trades with its neighbours k (the members of its 3x3x3
      //  block).  Two trades of every field, both summing to zero over c and its k:
      //   D  the relaxation of the cell's change (Colella et al. 2006), field by field;
      //   M  an exchange of equal gas volumes at the two cells' own states: a mixing,
      //      so whatever it leaves is an average of gas that exists.
      struct Trade {
        IntVector           c;
        int                 i;                         // the cut cell
        std::vector<int>    k;                         // its neighbours
        std::vector<double> w, v;                      // k's share of what c gives; M's gas volume
        std::vector<double> z;                         // the gas volume c and k exchange in D too (sharedPart)
        double              g{ 0.0 };                  // the gas a moving surface displaces, + from c
        std::vector<double> e;                         // the gas volume k gives c (+) for the room c found, or takes (-)
        std::vector<double> delta;                     // the change c hands on
        std::vector<double> D, M;                      // [neighbour][field], what k gets
      };
      std::vector<Trade> trades;
      std::vector<double> massOut( nCell, 0.0 );       // the share of its gas a cell gives to moving surfaces
      std::vector<double> volOut( nCell, 0.0 );        // the gas volume a cell trades away in M
      std::vector<double> asked( nCell, 0.0 );         // the gas asked of a cell for new room, in cells' full of its own

      //  The cells of c's 3x3x3 block its gas is joined to: from c along x, y and z
      //  through open faces and cells that hold gas, in any order.  What lies behind a thin sheet is another gas:
      //  traded with, a shock's gas passed through a tilted sheet two cells thick, 5.6 %
      //  more mass behind it.  (A cell without an open face, just uncovered or about to be
      //  covered, has none to tell by: all of the block)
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
        //  (nor has a cell the surface leaves no room, if all it is joined to closes as well:
        //  its gas has to go somewhere)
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
        auto roomGain = [&]( int k ) -> double {        // the change the swept room alone makes in k's gas density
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
        //  What waited goes to all that hold gas.  (A cell that closes among cells that
        //  close sent its gas on to them; kept, its push and heat fell on the millionth of
        //  its gas left behind: 4e8 m/s, a body landing flat on a wall, 2026-12-25)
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
        //  (kappa' the room at the end of the step, where the fluxes leave the gas;
        //  kappa that at its start, where the forces and heat sources acted)
        t.delta.resize( nF );
        for( int f = 0; f < nF; f++ ){
          t.delta[f] = !donor[i] ? 0.0 :
                       ( 1.0 - kapE[i] )*( dX[i*nF + f]  - kapE[i]*sumD[f]/kE )
                     + ( 1.0 - kapN[i] )*( src[i*nF + f] - kapN[i]*sumS[f]/kN );
        }
        //  ... and the room a moving surface sweeps: gas, at the state of the cell it leaves
        double g = !donor[i] ? 0.0 : ( 1.0 - shared[i] )*( 1.0 - kapE[i] )*( roomGain( i ) - kapE[i]*room/kM );
        //  (a limit on it holds back the change handed on in the same measure: in a uniform
        //  flow that carries the surface along the two cancel only together.  With g alone
        //  held to half the cell's gas, a piston's face cell came out 18 % too dense at 10 %
        //  room: 36 kPa over, and a kick of 7 m/s to its neighbour in every cell it crossed)
        const double gMost = ( g > 0.0 ) ? 0.5*mass( UA, i ) : 0.25*mSum;
        if( std::fabs( g ) > gMost ){
          const double part = gMost/std::fabs( g );
          g *= part;
          for( int f = 0; f < nF; f++ ){
            t.delta[f] *= part;
          }
        }
        t.g = g;

        //  a sliver hands its gas to the neighbours it flows out to, if any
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

        //  A cell the surface uncovers is filled through its open faces.  What the cells
        //  there cannot give, because they were uncovered a moment ago themselves, comes
        //  from all the gas around it: the volume of gas that came in, against its room.
        //  With a tenth of its gas it took a full step's pressure forces next: heat below
        //  zero at a ring moving at 200 m/s and in a crack opening at 1000 m/s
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
          //  the room the surface leaves the cell beyond the transport's prediction
          //  (or takes from it) is filled by the neighbours' gas as it is, at no work:
          //  it is where the sampled surface stands, not a motion of the gas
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
      //  Gas that spreads into new room has one density there and where it comes from: asked
      //  for S times what it holds, a cell gives the share S/( 1 + S ).  (Several cells that
      //  open at once ask the same neighbour: given in full, it kept 6 % of its gas)
      for( int k = 0; k < nCell; k++ ){
        massOut[k] += asked[k]/( 1.0 + asked[k] );
      }
      //  together the trades take no more of a cell than it holds: first what the moving
      //  surface displaces, then the exchange of volumes from the rest
      const double keep = 1.0 - 1.0e-6;                // the most a cell may give (its state stays defined)
      for( Trade & t : trades ){
        const int i  = t.i;
        const int nK = (int)t.k.size();
        t.D.assign( nK*nF, 0.0 );
        t.M.assign( nK*nF, 0.0 );
        auto fit = [&]( int k ) -> double {
          return std::min( 1.0, ( 1.0 - std::min( keep, massOut[k] ) )*kapE[k]/std::max( volOut[k], 1.0e-100 ) );
        };
        //  (never the last trace: a sliver nothing flows into gave a millionth of its
        //  trace away each step until nothing defined was left)
        auto fitOut = [&]( int k ) -> double {
          const double most = std::min( keep, std::max( 0.0, 1.0 - minMass/std::max( UA[k*nF], minMass ) ) );
          return std::min( 1.0, most/std::max( massOut[k], 1.0e-100 ) );
        };
        //  What an emptied cell keeps, a millionth of its mass, keeps the state its gas had
        //  before the step's fluxes; the neighbours get all the rest.  The forces on it are
        //  worked out for the gas it had: where most of that flowed out in the same step, the
        //  push landed on what was left, whose kinetic energy (4.6e-8 J) then passed its
        //  total energy (3.9e-8 J).  Mixed with the neighbours' gas that is sound, alone it is
        //  no gas state (S5/q2, 2026-12-24)
        double givenOut = 0.0;                         // the share of its mass it gives away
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
            //  (its species go in proportion: a species the fluxes took to zero stays there)
            const double carried = ( givenOut > 0.0 && eFrom == i && f >= fP && f <= fE ) ?
                                   e/givenOut*( UA[i*nF + f] - kept*XL[i*nF + f] ) : e*UA[eFrom*nF + f];
            const double mix  = ( donor[i] && t.v[n] > 0.0 ) ? UA[i*nF + f]/kapE[i] - UA[k*nF + f]/kapE[k] : 0.0;
            //  (delta and the swept room's gas belong together: in a uniform flow that
            //  carries the surface along they cancel)
            t.D[n*nF + f] = carried + z*mix + ( 1.0 - shared[i] )*t.w[n]*t.delta[f] + r*UA[from*nF + f];
            t.M[n*nF + f] = carried + v*mix;
          }
        }
      }
      //  What waited: taken by the cell and all it is joined to, in proportion to the gas
      //  each holds after the exchange M.  Every one is then pushed to the same change of
      //  velocity, and nothing is thrown at a cell that has just given its gas away.
      //  (By the mass before the exchange, a cell that then kept 1/15 of it ended at -8e4
      //  J/kg.)  D hands on the shared part this way and relaxes the rest with the sources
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
        std::vector<double> warmth( nCell, 0.0 );       // c^2, how much heat a kilogram of the cell's gas holds
        for( CellIterator it( wLo, wHi ); !it.done(); it++ ){
          warmth[id( *it )] = soundSpeed[*it]*soundSpeed[*it];
        }
        //  An emptied cell passes on what it is handed, too: a row of cells that closes in one
        //  step hands its push from cell to cell, and it stays with none that keeps no gas.
        //  So first the others hand on, to the emptied ones by the gas these had to give;
        //  then the emptied ones, all they have.
        std::vector<double> passes( nCell*nF, 0.0 );    // what an emptied cell hands on
        for( int k = 0; k < nCell; k++ ){
          if( emptied[k] && waited[k] ){
            for( int f = 0; f < nF; f++ ){
              passes[k*nF + f] = later[k*nF + f];
            }
          }
        }
        //  All take the same change of velocity; the energy pays for the work of that on each,
        //  and what is left over is heat: a gain shared by mass, a loss by the heat each
        //  holds.  (By mass, a cell's cold remnant among gas five times as hot paid what it
        //  did not have.)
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
          //  the work of the push on cell k's share of the gas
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
        //  Gas that left the domain took its push with it.  (A row closing at an outflow sent
        //  its gas out, and the push stayed, on what is left of a closed cell: f01311; one in
        //  the domain's corner has no neighbour at all: f01276)
        {
          std::vector<double> gasNear( nCell, 0.0 );    // the gas of the cell and all it is joined to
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
      //  How much of D a cut cell may take in place of M: the largest share
      //  0 <= a <= 1, one for all its fields and all its neighbours (so mass, species,
      //  momentum and energy stay those of one gas), that leaves every cell it touches a
      //  gas state between those of its neighbourhood: no species or mass below zero, no
      //  gas colder than the coldest or hotter than the hottest (kinetic energy the
      //  mixing stops counted) among the cells around it, before and after their own
      //  fluxes and sources.  D is a change averaged over the neighbourhood, and where
      //  the neighbours hold different gases (a shock, a flame, a contact) the change of
      //  one is no change the other can undergo.  Smooth flow stays inside the bounds:
      //  a = 1, the relaxation alone.
      //   UB = UA + the sum of M;   the rest A = D - M, limited as in flux-corrected
      //   transport (Zalesak 1979) for the bounds linear in U, and by convexity for the
      //   coldest (Guermond, Nazarov, Popov & Tomas 2018)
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
        if( !member[i] || hits[i].empty() || ring( c ) > 2 ){   // (what the trades of the patch's cells touch)
          continue;
        }
        const double* B  = &UB[i*nF];
        const double  mB = std::max( B[fM], minMass );
        //  the bounds on the heat have a margin, a millionth of c^2 (.0002 K in air): in gas of one
        //  temperature the coldest gas is every gas, the margin was zero, and round-off
        //  alone made the share 0 or 1 (a cylinder in gas at rest: its two halves .06 %
        //  apart in density after one step).  With it the share is continuous
        const double margin = 1.0e-6*soundSpeed[c]*soundSpeed[c];
        const Vector  uB( B[fP]/mB, B[fP + 1]/mB, B[fP + 2]/mB );   // the frame: c's own gas at rest

        //  the coldest and the hottest gas around c.  e = specific internal energy;
        //  h = e plus the kinetic energy relative to c's gas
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
            const double* l = &later[k*nF];              // (part of q, not of x)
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
        //  mass, less the transported species: the closure species'
        keepPositive( [&]( const double* U ) -> double {
          double r = U[fM];
          for( int a = 0; a < nS; a++ ){
            r -= U[fQ + a];
          }
          return r;
        } );
        keepPositive( [&]( const double* U ) -> double { return hMax*U[fM] - inFrame( U ); } );
        //  the volume (mass times specific volume): a trade can bring mass and take volume.  A cell
        //  with 1.4 % room between two torn voids was left with less than none (S7/q2, 2026-12-24)
        keepPositive( [&]( const double* U ) -> double { return U[fV]; } );

        //  the coldest: E' - |P'|^2/(2 M) - eMin M >= 0, concave in U.  c's state is an
        //  average (weights lam) of the states UB + a A/lam, one per trade, so it holds
        //  if each of them holds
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
          continue;                                    // untouched (no cut cell near): bits kept
        }
        for( int f = 0; f < nF; f++ ){
          net[f] = UB[i*nF + f] - UA[i*nF + f];         // (its sources that waited included)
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
        //  (the volume is no conserved quantity: the gas fills its room next step.  Where the
        //  fluxes took more of it than the cell had, as between gas and a void, the gas
        //  keeps the density it had)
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
            face values of CutWallFit.h.
 A cut cell sees its own surface piece.  An uncut cell sees the pieces of its 3x3x3
 block that face it: the one nearest to its centre, averaged with those turned the
 same way (weight: area / offset^2), so the plane depends neither on the loop order
 nor on the patches.  No fit where the gas slips along the wall or takes no heat from
 it (no viscosity or conductivity: SPICE::interfaceShear and interfaceConduction are
 off), and none at a face-aligned wall, which cuts no cell.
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
      if( s[c] > 0.0 && !own ){                     // two surfaces in one cell: no single wall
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
      //  Is the surface around c this plane?  Every cell full of gas lies before it and
      //  every cell full of solid behind it.  At a corner, where they do not, a plane
      //  would stand for a wall that is not there: no fit (R5_faceV, over the plate's
      //  corner: 540 K in gas that comes in at 332 K).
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
 Purpose:   the gas a boundary condition prescribes on a domain face the solid
            cuts (FSPICE).  A prescribed density (an inflow) is the gas's own;
            an extra cell's rho_CC is gas mass over cell volume, so beside a cut
            cell it is that density times the cell's gas room, with the gas's own
            specific volume.  Beside a cell that holds no gas (solid, or nearly
            covered) nothing flows in, and the extra cell keeps the interior
            cell's placeholder state, as a zero-gradient face does.  The room and
            the classes are computeCentralFluxes', so the inflow follows the
            surface as it moves.
            Without it the extra cell holds a full cell of gas on top of the
            solid's volume, and the inflow's velocity shears the placeholder gas
            of a solid row.  Faces no solid cuts keep their bits.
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
 Purpose:   PITCH sub-graph: copy the (frozen) model sources computed by
            the main graph's ICE::zeroModelSources + the models'
            scheduleComputeModelSources out of Task::ParentNewDW, exactly
            mirroring the label set ICE::zeroModelSources computes.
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
 Purpose:   Snapshot the main graph's (k=0) mass_adv/mom_adv/eng_adv/
            sp_vol_adv/tvar->var_adv into the "*_adv0" labels.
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
 Purpose:   PITCH sub-graph, outer iteration k: Crank-Nicolson theta
            blend of the conserved state,
              X^k = X^n + (1-theta)*(X_adv0 - X^n) + theta*(X_sub - X^{k-1})
            with energy blended as TOTAL energy (int_eng + kinetic) so the
            blend doesn't create/destroy heat through the KE nonlinearity
            (reactingPimpleCentralFoam, ddt CrankNicolson correspondence:
            theta=0.5, nOuter=2 => Heun/SSP-RK2; theta=1 => Euler-implicit
            Picard).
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
      //  Does a model own this material's caloric EOS?  If so the
      //  internal-energy carrier is the true sensible energy e_s(T,Y), not
      //  cv*T (mirrors ICE::computeLagrangianValues's eosOwner lookup).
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
        // Y^n lives in ParentOldDW, Y^{k-1} lives in the sub old_dw -- both
        // as tvar->var (mass-specific primitives), i.e. YForm::OldPrimitive.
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
        // back out int_eng from the blended TOTAL energy and the blended
        // momentum/mass (avoids creating/destroying heat through the KE
        // nonlinearity -- see Docs/PIMPLE_KT_method.pdf, Section 8).
        eng_sub[c]    = E_k - 0.5*mom_k.length2()/mass_k;
      }
    }  // matl loop

    //__________________________________
    //  Species (transported variables): same theta blend, in the
    //  extensive (mass-weighted) form mass*Y.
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

//  The least gas a cell holds at either end of the step (roomEnd: predictCutRoom), k=0
//  values: the cells the solid is in at some time of the step do not iterate.
//    A full cell the surface enters in the step has lost the swept room's gas at its end;
//  iterated, that mass filled the whole cell again: 7 % under in pressure in the cell in
//  front of a piston, each time its face crossed into one (200 m/s, 2026-12-24).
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
 Purpose:   PITCH sub-graph, after conservedtoPrimitive_Vars: residual =
            max over interior cells of
            max(|rho_new-rho_old|/rho_new, |T_new-T_old|/T_new).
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
  //  Cut cells (gas vol_frac < 0.999) are left out of the residual and reset to
  //  time n before each outer iteration (pitchRestartSolidCells).  review.md
  //  item 4 flagged this; letting them iterate (threshold 0.01, no real gas)
  //  crashed T2 and T3 and broke T1's equilibration (2026-12-08): the cut-cell
  //  transfers read the time-n mass from OldDW, which in the recursion is the
  //  iterate.  Open: route those reads to the parent OldDW, then revisit.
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

//  Replace q by its time-n value (pOldDW) in solid cells, in subOldDW.  The
//  seeded q_k may share memory with ParentNewDW (transferFrom), so write a
//  fresh copy and put it with replace.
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
 Purpose:   FSPICE only.  Before each outer iteration, reset the ICE
            material's rho/temp/sp_vol/vel and transported variables in
            solid and cut cells (gas vol_frac < 1 - solidCellFrac at either end of
            the step, k=0 value) of the sub OldDW to their time-n values.
 _____________________________________________________________________  */
void SPICE::pitchRestartSolidCells( const PatchSubset    * patches,
                                   const MaterialSubset * ice_mss,
                                   DataWarehouse        * pOldDW,
                                   DataWarehouse        * pNewDW,
                                   DataWarehouse        * subOldDW )
{
  const double fSolid = 1.0 - d_ktSolidCellFrac;   // gas vol_frac below this => solid cell (see pitchResidual)

  d_pitchSched->setInitTimestep(true);

  for( int p = 0; p < patches->size(); p++ ){
    const Patch* patch = patches->get(p);

    for( int m = 0; m < ice_mss->size(); m++ ){
      const int indx = ice_mss->get(m);

      constCCVariable<double> vol_frac, roomEnd;   // k=0 values, fixed for the step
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

      //  The pressure too (press matl).  The gas's EqPress pressure follows
      //  from its restored state, but in a solid cell EqPress returns
      //  essentially the pressure it starts from, so starting from the seeded
      //  k=0 result adds the solid's dilatation pressure change once per
      //  outer iteration (nOuter 2 doubled the swing of a deforming wall's
      //  cell pressure and collapsed it to zero on unloading).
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
 Purpose:   Drive d_pitchSched through outer iterations k=1..nOuter-1,
            seeded from the main graph's own k=0 primitives, and copy the
            final iterate's primitives back.  Follows the structure of
            Uintah_TS's ICE::sdcSweep (DW slot mapping, recompile, seeding
            slot 3 via setInitTimestep(true)+advanceDataWarehouse+
            transferFrom, per-iteration advanceDataWarehouse, re-putting
            timeStep/simTime/delT bracketed by setInitTimestep, ScrubNone,
            recomputeTimeStep/abortTimeStep forwarding, copy-back).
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

  // The k=0 pass already asked to recompute/abort this step: skip the outer
  // iterations (the step is discarded and its state may be invalid).  All
  // ranks must agree, since the sub-graph execute is collective.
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
    // matches scheduleTimeAdvance's own ordering (custom BC tasks BEFORE
    // the chain): with LODI, computesRequires_CustomBCs wires maxMach_<face>
    // into several of scheduleFluidChain's own tasks, so it must be
    // computed in THIS (sub-graph) NewDW every recompile, not reused from
    // the main graph's k=0 value.
    scheduleTasks_CustomBCs(   d_pitchSched, level,  ice_matls, lb, d_ice->d_BC_globalVars );
    if( d_pitchChainHook ){
      d_pitchChainHook( d_pitchSched, level );   // FSPICE: gas-only chain, frozen solid
    } else {
      scheduleFluidChain(               d_pitchSched, level,  true );
    }
    schedulePitchBlend(                d_pitchSched, level,  ice_matls );
    // "afterAdvection" (not a literal "pitchOuterLoop" string):
    // conservedtoPrimitive_Vars gates its computesVar(temp_CC/vel_CC/
    // mach/species) on this exact string.  ice_matls (not all_matls): in
    // FSPICE the MPM materials must not get temp_CC/vel_CC/mach computed.
    d_ice->scheduleConservedtoPrimitive_Vars(  d_pitchSched, level->eachPatch(),
                                        ice_mss, ice_matls, "afterAdvection" );
    scheduleCutInflowBC(               d_pitchSched, level->eachPatch(), ice_matls );
    schedulePitchResidual(             d_pitchSched, level,  ice_matls );
    d_pitchSched->compile();
    d_recompilePitchSched = false;
  }

  // prime slot 3 and seed it with u^0 == u^n primitives (k=0 IS the main
  // graph's own, already-computed result)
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
  // the LODI trace-cell guard (and gasCombustion's, multi-matl only) reads
  // vol_frac_CC from OldDW; k=0's value is the previous-pass estimate, as
  // the main graph's OldDW vol_frac is for the k=0 pass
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

    // re-put every outer iteration (does not survive rotation);
    // DWDatabase::put needs the init flag to register a not-yet-known key,
    // so bracket it as below.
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
      // FSPICE: cells containing solid restart from their time-n state every
      // outer iteration (solid is frozen at n), so pitchBlend gives them
      // (1-theta)*X^0 + theta*X_sub: conservative and positive for any theta.
      pitchRestartSolidCells( patch_sub, ice_mss, ParentOldDW, ParentNewDW, subOldDW );
    }
    //  (after the restart's puts, too: with 3 or more outer corrections a debug build stopped here)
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

