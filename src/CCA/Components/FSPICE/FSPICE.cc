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
//  FSPICE: SPICE coupled to MPM.  See FSPICE.h.
//  Many of the tasks below are copies of MPMICE's, port MPMICE fixes here too.

#include <CCA/Components/FSPICE/FSPICE.h>
#include <CCA/Components/FSPICE/Core/FSPICELabel.h>

#include <CCA/Components/SPICE/SPICE.h>
#include <CCA/Components/SPICE/Core/SPICELabel.h>

#include <CCA/Components/MPMICE/Core/MPMICELabel.h>

#include <CCA/Components/ICE/Core/ICELabel.h>
#include <CCA/Components/ICE/BoundaryConditions/BoundaryCond.h>
#include <CCA/Components/ICE/EOS/EquationOfState.h>
#include <CCA/Components/ICE/ICE.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <CCA/Components/Models/ParticleBased/ParticleModel.h>
#include <CCA/Components/Models/MultiMatlExchange/ExchangeModel.h>
#include <CCA/Components/Models/MultiMatlExchange/Scalar.h>
#include <CCA/Components/MPM/Materials/ConstitutiveModel/ConstitutiveModel.h>
#include <CCA/Components/MPM/Core/MPMLabel.h>
#include <CCA/Components/MPM/Core/MPMBoundCond.h>
#include <CCA/Components/MPM/Materials/MPMMaterial.h>
#include <CCA/Components/MPM/Materials/Contact/Contact.h>
#include <CCA/Components/MPM/PhysicalBC/MPMPhysicalBC.h>
#include <CCA/Components/MPM/RigidMPM.h>
#include <CCA/Components/MPM/SerialMPM.h>
#include <CCA/Components/MPM/ThermalContact/ThermalContact.h>
#include <CCA/Components/OnTheFlyAnalysis/AnalysisModuleFactory.h>

#include <CCA/Ports/Output.h>
#include <CCA/Ports/Scheduler.h>
#include <CCA/Ports/SolverInterface.h>

#include <Core/Exceptions/InvalidValue.h>
#include <Core/Exceptions/ConvergenceFailure.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/Grid/Task.h>
#include <Core/Grid/Variables/CellIterator.h>
#include <Core/Grid/Variables/NodeIterator.h>
#include <Core/Grid/Variables/VarTypes.h>
#include <Core/Grid/Variables/Utils.h>
#include <Core/Grid/DbgOutput.h>
#include <Core/Math/MiscMath.h>
#include <Core/Parallel/Parallel.h>
#include <Core/Util/DebugStream.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <errno.h>
#include <fenv.h>

using Uintah::ICE_Tasks::TaskName;

using namespace Uintah;
using namespace std;
//__________________________________
//  To turn on normal output
//  setenv SCI_DEBUG "FSPICE_NORMAL_COUT:+,FSPICE_DOING_COUT".....
//  FSPICE_NORMAL_COUT:  dumps out during problemSetup
//  FSPICE_DOING_COUT:   dumps when tasks are scheduled and performed
//  default is OFF

static DebugStream cout_norm("FSPICE_NORMAL_COUT", false);
static DebugStream cout_doing("FSPICE_DOING_COUT", false);
static DebugStream ds_EqPress("FSPICE_DBG_EqPress",false);

//______________________________________________________________________
//
FSPICE::FSPICE( const ProcessorGroup * myworld,
                const MaterialManagerP materialManager,
                const SolidType        solidType )
  : ApplicationCommon( myworld, materialManager )
{
  MIlb = scinew MPMICELabel();
  FSlb = scinew FSPICELabel();

  d_rigidMPM = false;
  d_testForNegTemps_mpm = true;

  if( solidType == RIGID_MPM ){
    d_mpm = scinew RigidMPM( myworld, m_materialManager );
    d_rigidMPM = true;
  }
  else {
    d_mpm = scinew SerialMPM( myworld, m_materialManager );
  }

  //  SPICE and its ICE object share FSPICE's material manager
  d_spice = scinew SPICE( myworld, m_materialManager );
  d_ice   = d_spice->d_ice;

  Ilb = d_ice->lb;
  Mlb = d_mpm->lb;
  Slb = d_spice->Slb;

  d_SMALL_NUM = d_ice->d_SMALL_NUM;
  d_TINY_RHO  = 1.e-12;  // Note, within FSPICE (as in MPMICE), d_TINY_RHO is
                         // only applied to MPM materials, for which its value
                         // is hardcoded, unlike the situation for ice materials

  d_switchCriteria = 0;
}
//______________________________________________________________________
//
FSPICE::~FSPICE()
{
  d_mpm->releaseComponents();
  d_spice->releaseComponents();

  delete MIlb;
  delete FSlb;
  delete d_mpm;
  delete d_spice;     // deletes d_ice

  if(d_analysisModules.size() != 0){
    vector<AnalysisModule*>::iterator iter;
    for( iter  = d_analysisModules.begin();
         iter != d_analysisModules.end(); iter++){
      AnalysisModule* am = *iter;
      am->releaseComponents();
      delete am;
    }
  }
}

//__________________________________
//    For recomputing timesteps
double FSPICE::recomputeDelT(const double delT)
{
  if( d_gasOnly ){
    return d_spice->recomputeDelT( delT );
  }
  return delT / 2.0;
}
//______________________________________________________________________
//
void FSPICE::problemSetup(const ProblemSpecP& prob_spec,
                          const ProblemSpecP& restart_prob_spec,
                          GridP& grid)
{
  cout_doing << "Doing FSPICE::problemSetup " << endl;

  //__________________________________
  //  Without MPM materials FSPICE is SPICE
  ProblemSpecP matProp_ps = prob_spec->findBlockWithOutAttribute("MaterialProperties");
  if( !matProp_ps && restart_prob_spec ){
    matProp_ps = restart_prob_spec->findBlockWithOutAttribute("MaterialProperties");
  }
  ProblemSpecP mpmMatl_ps = ( matProp_ps ? matProp_ps->findBlock("MPM") : nullptr );
  d_gasOnly = !( mpmMatl_ps && mpmMatl_ps->findBlock("material") );

  if( d_gasOnly ){
    proc0cout << "__________________________________ \n"
              << " FSPICE: no MPM materials, running as SPICE\n";

    d_spice->setComponents( this );
    dynamic_cast<ApplicationCommon*>( d_spice )->problemSetup( prob_spec );
    d_spice->problemSetup( prob_spec, restart_prob_spec, grid );
    return;
  }

  //__________________________________
  //  bulletproofing: the cut-cell face data reach two cells beyond a patch
  for( int l = 0; grid && l < grid->numLevels(); l++ ){
    const LevelP level       = grid->getLevel( l );
    const IntVector periodic = level->getPeriodicBoundaries();
    IntVector low, high;
    level->findInteriorCellIndexRange( low, high );
    for( int k = 0; k < 3; k++ ){
      if( periodic[k] != 0 && high[k] - low[k] < 4 ){
        ostringstream msg;
        msg << "\n ERROR: FSPICE: the domain is periodic in " << "xyz"[k] << " and only " << high[k] - low[k]
            << " cell(s) wide there.  Give it 4 or more, or symmetry faces.\n";
        throw ProblemSetupException( msg.str(), __FILE__, __LINE__ );
      }
    }
  }

  //__________________________________
  //  M P M
  d_mpm->setComponents( this );
  dynamic_cast<ApplicationCommon*>(d_mpm)->problemSetup( prob_spec );

  d_mpm->setWithICE();
  d_mpm->problemSetup(prob_spec, restart_prob_spec,grid);
  //__________________________________
  //  A rigid/specified contact makes its material rigid and SerialMPM::computeInternalForce
  //  skips its stress.  Without a velocity profile nothing holds that material.
  if( !d_rigidMPM ){
    for( unsigned int m = 0; m < m_materialManager->getNumMatls( "MPM" ); m++ ){
      MPMMaterial* mpm_matl = (MPMMaterial*) m_materialManager->getMaterial( "MPM", m );
      if( mpm_matl->getIsRigid() ){
        proc0cout << "\nWARNING FSPICE: MPM material " << m << " is flagged rigid by its"
                  << " <contact> block (rigid/specified).  Its stress is NOT applied"
                  << " (SerialMPM::computeInternalForce); unless the contact prescribes its"
                  << " velocity it is an unconstrained, stress-free solid.  Remove the"
                  << " contact block for an elastic/deformable material.\n" << std::endl;
      }
    }
  }

  d_8or27 = d_mpm->flags->d_8or27;
  if(d_8or27==8){
    NGN=1;
  } else{
    NGN=2;
  }

  Ghost::GhostType gp;
  int ngc_p;
  d_mpm->getParticleGhostLayer(gp, ngc_p);

  //__________________________________
  //  S P I C E  (and its ICE)
  d_spice->setComponents( this );
  dynamic_cast<ApplicationCommon*>( d_spice )->problemSetup( prob_spec );

  d_spice->setHostedByFSPICE();

  d_ice->setWithMPM();

  // Communicate the particle ghost from MPM to ICE. Used only in the
  // HEChem/Unsteady_Burn model.
  d_ice->setParticleGhostLayer(gp, ngc_p);

  if(d_rigidMPM){
   d_ice->setWithRigidMPM();
  }

  d_switchCriteria = dynamic_cast<SwitchingCriteria*>
    (getPort("switch_criteria"));

  if (d_switchCriteria) {
    d_switchCriteria->problemSetup(prob_spec,restart_prob_spec,m_materialManager);
  }

  d_spice->problemSetup(prob_spec, restart_prob_spec,grid);

  if( d_spice->d_pitchOuter > 1 ){
    // bulletproofing: the PITCH sub-graph has no MPM nodal data for the exchange pre-tasks
    if( !dynamic_cast<ExchangeModels::ScalarExch*>( d_ice->d_exchModel ) ){
      throw ProblemSetupException(
        "\n ERROR: PITCH outer loop in FSPICE requires the scalar exchange model\n",
        __FILE__, __LINE__);
    }

    // same block that ExchangeCoefficients::problemSetup reads
    ProblemSpecP matProp_ps = prob_spec->findBlockWithOutAttribute("MaterialProperties");
    if( !matProp_ps && restart_prob_spec ){
      matProp_ps = restart_prob_spec->findBlockWithOutAttribute("MaterialProperties");
    }
    ProblemSpecP exch_ps = ( matProp_ps ? matProp_ps->findBlock("exchange_properties") : nullptr );
    bool convective = false;
    if( exch_ps ){
      exch_ps->get("do_convective_heat_transfer", convective);
    }
    if( convective ){
      throw ProblemSetupException(
        "\n ERROR: PITCH outer loop in FSPICE does not support convective heat transfer yet\n",
        __FILE__, __LINE__);
    }

    d_spice->setPitchHooks( [this]( SchedulerP& s, const LevelP& l ){ scheduleGasChainForPitch( s, l ); },
                             [this]( Task* t ){ pitchFrozenSolidRequires( t ); } );
  }

  ProblemSpecP mpm_ps = 0;
  mpm_ps = prob_spec->findBlock("MPM");

  if(!mpm_ps){
    mpm_ps = restart_prob_spec->findBlock("MPM");
  }
  mpm_ps->get("testForNegTemps_mpm",d_testForNegTemps_mpm);

  if (cout_norm.active()) {
    cout_norm << "Done with problemSetup \t\t\t FSPICE" <<endl;
    cout_norm << "--------------------------------\n"<<endl;
  }

  //__________________________________
  //  Set up data analysis modules
  d_analysisModules = AnalysisModuleFactory::create(d_myworld,
                                                    m_materialManager,
                                                    prob_spec,
                                                    "DataAnalysis");

  if(d_analysisModules.size() != 0){
    vector<AnalysisModule*>::iterator iter;
    for( iter  = d_analysisModules.begin();
         iter != d_analysisModules.end(); iter++){
      AnalysisModule* am = *iter;
      am->setComponents( dynamic_cast<ApplicationInterface*>( this ) );
      am->problemSetup(prob_spec, restart_prob_spec, grid,
                       d_mpm->d_particleState, d_mpm->d_particleState_preReloc);
    }
  }
}

//______________________________________________________________________
//
void FSPICE::outputProblemSpec(ProblemSpecP& root_ps)
{
  if( d_gasOnly ){
    d_spice->outputProblemSpec( root_ps );
    return;
  }

  d_mpm->outputProblemSpec(root_ps);
  d_spice->outputProblemSpec(root_ps);

  // Global flags required by FSPICE
  ProblemSpecP mpm_ps = root_ps->findBlock("MPM");
  mpm_ps->appendElement("testForNegTemps_mpm", d_testForNegTemps_mpm);

  //__________________________________
  //  output data analysis modules
  if( d_analysisModules.size() != 0 ){

    vector<AnalysisModule*>::iterator iter;
    for( iter  = d_analysisModules.begin();
         iter != d_analysisModules.end(); iter++){
      AnalysisModule* am = *iter;

      am->outputProblemSpec( root_ps );
    }
  }
}

//______________________________________________________________________
//
void FSPICE::scheduleInitialize(const LevelP& level,
                            SchedulerP& sched)
{
  if( d_gasOnly ){
    d_spice->scheduleInitialize( level, sched );
    return;
  }

  printSchedule(level,cout_doing,"FSPICE::scheduleInitialize");

  d_mpm->scheduleInitialize(level, sched);
  d_spice->scheduleInitialize(level, sched);

  //__________________________________
  //  What isn't initialized in either ice or mpm
  Task* t = scinew Task("FSPICE::actuallyInitialize",
                  this, &FSPICE::actuallyInitialize);

  // Get the material subsets
  const MaterialSubset* ice_matls = m_materialManager->allMaterials( "ICE" )->getUnion();
  const MaterialSubset* mpm_matls = m_materialManager->allMaterials( "MPM" )->getUnion();

  t->requiresVar(Task::NewDW, Ilb->timeStepLabel);
  // These values are calculated for ICE materials in d_ice->actuallyInitialize(...)
  //  so they are only needed for MPM
  t->computesVar(MIlb->vel_CCLabel,       mpm_matls);
  t->computesVar(Ilb->rho_CCLabel,        mpm_matls);
  t->computesVar(Ilb->temp_CCLabel,       mpm_matls);
  t->computesVar(Ilb->sp_vol_CCLabel,     mpm_matls);
  t->computesVar(Ilb->speedSound_CCLabel, mpm_matls);
  t->computesVar(Mlb->heatRate_CCLabel,   mpm_matls);

  // This is compute in d_ice->actuallyInitalize(...), and it is needed in
  //  MPMICE's actuallyInitialize()
  t->requiresVar(Task::NewDW, Ilb->vol_frac_CCLabel, ice_matls, Ghost::None, 0);

  if (d_switchCriteria) {
    d_switchCriteria->scheduleInitialize(level,sched);
  }

  //__________________________________
  // dataAnalysis
  if(d_analysisModules.size() != 0){
    vector<AnalysisModule*>::iterator iter;
    for( iter  = d_analysisModules.begin();
         iter != d_analysisModules.end(); iter++){
      AnalysisModule* am = *iter;
      am->scheduleInitialize( sched, level);
    }
  }

  sched->addTask(t, level->eachPatch(), m_materialManager->allMaterials());

  //  refill the cut cells' gas
  scheduleInitializeCutCellGas( level, sched );
}

//______________________________________________________________________
//
void FSPICE::scheduleRestartInitialize(const LevelP& level,
                                       SchedulerP& sched)
{
  if( d_gasOnly ){
    d_spice->scheduleRestartInitialize( level, sched );
    return;
  }

  printSchedule(level,cout_doing,"FSPICE::scheduleRestartInitialize");

  d_mpm->scheduleRestartInitialize(level, sched);
  d_spice->scheduleRestartInitialize(level, sched);

  //__________________________________
  // dataAnalysis
  if(d_analysisModules.size() != 0){
    vector<AnalysisModule*>::iterator iter;
    for( iter  = d_analysisModules.begin();
         iter != d_analysisModules.end(); iter++){
      AnalysisModule* am = *iter;
      am->scheduleRestartInitialize( sched, level);
    }
  }
}

//______________________________________________________________________
//
void FSPICE::scheduleComputeStableTimeStep(const LevelP& level,
                                      SchedulerP& sched)
{
  // Schedule computing the ICE stable timestep (SPICE forwards to ICE)
  d_spice->scheduleComputeStableTimeStep(level, sched);
  // MPM stable timestep is a by product of the CM
}

//______________________________________________________________________
//
void FSPICE::scheduleAnalysis( const LevelP & level,
                               SchedulerP   & sched )
{
  if( d_gasOnly ){
    d_spice->scheduleAnalysis( level, sched );
  }
}

//______________________________________________________________________
//
void
FSPICE::scheduleTimeAdvance(const LevelP& inlevel, SchedulerP& sched)
{
  if( d_gasOnly ){
    d_spice->scheduleTimeAdvance( inlevel, sched );
    return;
  }

  //  single level: the MPM and ICE levels are the same
  const LevelP& mpm_level = inlevel;

  const PatchSet* mpm_patches = mpm_level->eachPatch();
  const MaterialSet* ice_matls = m_materialManager->allMaterials( "ICE" );
  const MaterialSet* mpm_matls = m_materialManager->allMaterials( "MPM" );
  const MaterialSet* all_matls = m_materialManager->allMaterials();
  MaterialSubset* press_matl   = d_ice->d_press_matl;
  MaterialSubset* one_matl     = d_ice->d_press_matl;

  const MaterialSubset* ice_mss = ice_matls->getUnion();
  const MaterialSubset* mpm_mss = mpm_matls->getUnion();

  // subset used by the MPM reduction variables
  MaterialSubset* reduction_mss = m_materialManager->createReductionSubset( "MPM" );

  cout_doing << "---------------------------------------------------------Level "
             << inlevel->getIndex()<< endl;

 //__________________________________
 // Scheduling
  for (int l = 0; l < inlevel->getGrid()->numLevels(); l++) {
    const LevelP& ice_level = inlevel->getGrid()->getLevel(l);
    d_ice->scheduleComputeThermoTransportProperties(sched, ice_level,ice_matls);

    scheduleTasks_CustomBCs(                        sched, ice_level,ice_matls, Ilb, d_ice->d_BC_globalVars);
  }

  // diagnostic task
  //d_mpm->scheduleTotalParticleCount(          sched, mpm_patches, mpm_matls);

  d_mpm->scheduleApplyExternalLoads(          sched, mpm_patches, mpm_matls);
  d_mpm->scheduleComputeCurrentParticleSize(  sched, mpm_patches, mpm_matls);
  d_mpm->scheduleInterpolateParticlesToGrid(  sched, mpm_patches, mpm_matls,
                                                              reduction_mss);
  d_mpm->scheduleComputeHeatExchange(         sched, mpm_patches, mpm_matls);

  if(d_mpm->flags->d_computeNormals){
    d_mpm->scheduleComputeNormals(            sched, mpm_patches, mpm_matls);
  }
  if(d_mpm->flags->d_useLogisticRegression){
    d_mpm->scheduleFindSurfaceParticles(      sched, mpm_patches, mpm_matls);
    d_mpm->scheduleComputeLogisticRegression( sched, mpm_patches, mpm_matls);
  }
  d_mpm->scheduleExMomInterpolated(           sched, mpm_patches, mpm_matls);

  // solid volume fraction from the particles at time n
  scheduleComputeSolidVolFracP(               sched, mpm_patches, ice_mss,
                                                                  mpm_mss,
                                                                  all_matls );
  scheduleComputeSurfaceGeometry(             sched, mpm_patches, ice_mss,
                                                                  all_matls );

  // schedule the interpolation of mass and volume to the cell centers
  scheduleInterpolateNCToCC_0(                sched, mpm_patches, one_matl,
                                                                  mpm_matls);

  if( d_spice->d_pitchOuter > 1 ){
    // the solid's time-n CC state, before EqPress/exchange modify it
    schedulePitchCaptureSolid0(              sched, mpm_patches, mpm_matls );
  }


  for (int l = 0; l < inlevel->getGrid()->numLevels(); l++) {
    const LevelP& ice_level = inlevel->getGrid()->getLevel(l);
    const PatchSet* ice_patches = ice_level->eachPatch();

    scheduleComputePressure(                  sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  press_matl,
                                                                  all_matls);

    // KT (CentralUpwind) tasks
    d_spice->scheduleComputeCentralWeights(     sched, ice_patches, ice_matls);

    d_ice->scheduleComputeTempFC(             sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  all_matls);
    d_ice->scheduleComputeModelSources(       sched, ice_level,   all_matls);

    d_ice->scheduleUpdateVolumeFraction(      sched, ice_level,   press_matl,
                                                                  all_matls);

    d_spice->scheduleCutWallPlanes( sched, ice_patches, ice_mss, mpm_mss, all_matls );      // planes for the wall fit

    d_spice->scheduleComputeVel_FC(             sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  press_matl,
                                                                  all_matls);

    d_ice->d_exchModel->sched_PreExchangeTasks( sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  all_matls);

    d_ice->d_exchModel->sched_AddExch_VelFC(  sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  all_matls,
                                                                  d_ice->d_BC_globalVars,
                                                                  false);

    d_spice->scheduleComputeCentralFluxes(      sched, ice_patches, ice_matls);

  }
  if(d_ice->d_impICE) {        //  I M P L I C I T, won't work with AMR yet
    // we should use the AMR multi-level pressure solve
    for (int l = 0; l < inlevel->getGrid()->numLevels(); l++) {
      const LevelP& ice_level = inlevel->getGrid()->getLevel(l);
      const PatchSet* ice_patches = ice_level->eachPatch();

      d_ice->scheduleSetupRHS(                sched, ice_patches, one_matl,
                                                                  all_matls,
                                                                  false,
                                                                  "computes");
      d_ice->scheduleCompute_maxRHS(          sched, ice_level,    one_matl,
                                                                   all_matls);

      d_ice->scheduleImplicitPressureSolve(   sched, ice_level,   ice_patches,
                                                                  one_matl,
                                                                  press_matl,
                                                                  ice_mss,
                                                                  mpm_mss,
                                                                  all_matls);

      d_ice->scheduleComputeDel_P(            sched, ice_level,   ice_patches,
                                                                  one_matl,
                                                                  press_matl,
                                                                  all_matls);
    }
  }                           //  IMPLICIT AND EXPLICIT


  if(!(d_ice->d_impICE)){       //  E X P L I C I T
    for (int l = 0; l < inlevel->getGrid()->numLevels(); l++) {
      const LevelP& ice_level = inlevel->getGrid()->getLevel(l);
      const PatchSet* ice_patches = ice_level->eachPatch();

      d_spice->scheduleComputeDelPressAndUpdatePressCC(
                                              sched, ice_patches, press_matl,
                                                                  ice_mss,
                                                                  mpm_mss,
                                                                  all_matls);
    }
  }

  for (int l = 0; l < inlevel->getGrid()->numLevels(); l++) {
    const LevelP& ice_level = inlevel->getGrid()->getLevel(l);
    const PatchSet* ice_patches = ice_level->eachPatch();

    d_spice->scheduleComputePressFC(            sched, ice_patches, press_matl,
                                                                  all_matls);

    d_ice->scheduleVelTau_CC(                 sched, ice_patches, ice_matls);

    d_spice->scheduleViscousShearStress(      sched, ice_patches, ice_matls);

    d_spice->scheduleAccumulateMomentumSourceSinks(
                                              sched, ice_patches, press_matl,
                                                                  ice_mss,
                                                                  mpm_mss,
                                                                  all_matls);

    d_spice->scheduleAccumulateEnergySourceSinks(sched, ice_patches,ice_mss,
                                                                  mpm_mss,
                                                                  press_matl,
                                                                  all_matls);
  }

  if(!d_rigidMPM){

    scheduleInterpolatePressCCToPressNC(      sched, mpm_patches, press_matl,
                                                                  mpm_matls);

    scheduleInterpolatePAndGradP(             sched, mpm_patches, press_matl,
                                                                  one_matl,
                                                                  mpm_mss,
                                                                  mpm_matls);
  }

  if(d_mpm->d_bndy_traction_faces.size()>0) {
    d_mpm->scheduleComputeContactArea(        sched, mpm_patches, mpm_matls);
  }
  d_mpm->scheduleComputeInternalForce(        sched, mpm_patches, mpm_matls);
  d_mpm->scheduleComputeInternalHeatRate(     sched, mpm_patches, mpm_matls);
  d_mpm->scheduleComputeNodalHeatFlux(        sched, mpm_patches, mpm_matls);
  d_mpm->scheduleSolveHeatEquations(          sched, mpm_patches, mpm_matls);
  d_mpm->scheduleComputeAndIntegrateAcceleration(sched, mpm_patches, mpm_matls,
                                                                     reduction_mss);
  d_mpm->scheduleIntegrateTemperatureRate(    sched, mpm_patches, mpm_matls);

  scheduleComputeGridVelocityStarBC(          sched, mpm_patches, mpm_matls);

  scheduleComputeLagrangianValuesMPM(         sched, mpm_patches, one_matl,
                                                                  mpm_matls);


  for (int l = 0; l < inlevel->getGrid()->numLevels(); l++) {
    const LevelP& ice_level = inlevel->getGrid()->getLevel(l);
    const PatchSet* ice_patches = ice_level->eachPatch();

    d_ice->scheduleComputeLagrangianValues(   sched, ice_patches, ice_matls);

    // must be scheduled before the exchange task: a model-owned caloric EOS
    // makes the exchange require the Lagrangian transported scalars, and a
    // NewDW requires only binds to computes of earlier-scheduled tasks
    d_ice->scheduleComputeLagrangian_Transported_Vars(
                                              sched, ice_patches, ice_matls);

    d_ice->d_exchModel->sched_AddExch_Vel_Temp_CC(
                                              sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  all_matls,
                                                                  d_ice->d_BC_globalVars);

    d_spice->scheduleComputeLagrangianSpecificVolume(
                                              sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  press_matl,
                                                                  all_matls);

  }

  scheduleComputeCCVelAndTempRates(           sched, mpm_patches, mpm_matls);


  scheduleInterpolateCCToNC(                  sched, mpm_patches, mpm_matls);

  d_mpm->scheduleExMomIntegrated(             sched, mpm_patches, mpm_matls);
  d_mpm->scheduleSetGridBoundaryConditions(   sched, mpm_patches, mpm_matls);
  d_mpm->scheduleInterpolateToParticlesAndUpdate(sched, mpm_patches, mpm_matls);
  d_mpm->scheduleComputeParticleGradients(       sched, mpm_patches, mpm_matls);
  d_mpm->scheduleComputeStressTensor(         sched, mpm_patches, mpm_matls);
  d_mpm->scheduleFinalParticleUpdate(         sched, mpm_patches, mpm_matls);
  if( d_mpm->flags->d_computeScaleFactor ){
    d_mpm->scheduleComputeParticleScaleFactor(sched, mpm_patches, mpm_matls);
  }
  //  solid fraction at the end of the step
  scheduleComputeSolidVolFracNext(            sched, mpm_patches, ice_mss, mpm_mss, all_matls );

  for (int l = 0; l < inlevel->getGrid()->numLevels(); l++) {
    const LevelP& ice_level = inlevel->getGrid()->getLevel(l);
    const PatchSet* ice_patches = ice_level->eachPatch();

    d_spice->scheduleAdvectAndAdvanceInTime(   sched, ice_patches,ice_mss,
                                                                ice_matls);
    d_spice->scheduleRedistributeCutCells(     sched, ice_patches, ice_mss, mpm_mss, ice_matls);

    if( d_spice->d_pitchOuter > 1 ){
      d_spice->scheduleCapturePitchAdv0(      sched, ice_level,  ice_matls);
    }

    d_ice->scheduleConservedtoPrimitive_Vars(sched, ice_patches,ice_mss,
                                                    ice_matls,"afterAdvection");
    d_spice->scheduleCutInflowBC(              sched, ice_patches, ice_matls );

    if( d_spice->d_pitchOuter > 1 ){
      d_spice->schedulePitchOuterLoop(        sched, ice_level );
    }
  }
  if (reduction_mss->removeReference()){
    delete reduction_mss;
  }
} // end scheduleTimeAdvance()

//______________________________________________________________________
//  PITCH outer loop: gas-only sub-graph, MPM solid frozen at the first pass.
//  scheduleGasChainForPitch is scheduleTimeAdvance without the MPM tasks.

//______________________________________________________________________
//  Main graph: capture the solid's time-n CC state
void FSPICE::schedulePitchCaptureSolid0( SchedulerP         & sched,
                                          const PatchSet     * patches,
                                          const MaterialSet  * mpm_matls )
{
  printSchedule(patches, cout_doing, "FSPICE::schedulePitchCaptureSolid0");

  Task* t = scinew Task("FSPICE::pitchCaptureSolid0",
                        this, &FSPICE::pitchCaptureSolid0);

  t->requiresVar( Task::NewDW, MIlb->vel_CCLabel,   Ghost::None, 0 );
  t->requiresVar( Task::NewDW, MIlb->temp_CCLabel,  Ghost::None, 0 );
  t->requiresVar( Task::NewDW, Ilb->sp_vol_CCLabel, Ghost::None, 0 );

  t->computesVar( FSlb->pitchSolidVel0Label );
  t->computesVar( FSlb->pitchSolidTemp0Label );
  t->computesVar( FSlb->pitchSolidSpVol0Label );

  sched->addTask(t, patches, mpm_matls);
}

//______________________________________________________________________
//
void FSPICE::pitchCaptureSolid0( const ProcessorGroup *,
                                  const PatchSubset    * patches,
                                  const MaterialSubset * matls,
                                  DataWarehouse        *,
                                  DataWarehouse        * new_dw )
{
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing pitchCaptureSolid0");

    for(int m=0;m<matls->size();m++){
      int indx = matls->get(m);

      constCCVariable<Vector> vel;
      constCCVariable<double> temp, sp_vol;
      new_dw->get( vel,    MIlb->vel_CCLabel,   indx, patch, Ghost::None, 0 );
      new_dw->get( temp,   MIlb->temp_CCLabel,  indx, patch, Ghost::None, 0 );
      new_dw->get( sp_vol, Ilb->sp_vol_CCLabel, indx, patch, Ghost::None, 0 );

      CCVariable<Vector> vel0;
      CCVariable<double> temp0, sp_vol0;
      new_dw->allocateAndPut( vel0,    FSlb->pitchSolidVel0Label,   indx, patch );
      new_dw->allocateAndPut( temp0,   FSlb->pitchSolidTemp0Label,  indx, patch );
      new_dw->allocateAndPut( sp_vol0, FSlb->pitchSolidSpVol0Label, indx, patch );

      vel0.copyData( vel );
      temp0.copyData( temp );
      sp_vol0.copyData( sp_vol );
    }
  }
}

//______________________________________________________________________
//  Sub-graph: the MPM materials' fields
void FSPICE::schedulePitchCopyFrozenSolid( SchedulerP         & sched,
                                            const PatchSet     * patches,
                                            const MaterialSet  * mpm_matls )
{
  printSchedule(patches, cout_doing, "FSPICE::schedulePitchCopyFrozenSolid");

  Task* t = scinew Task("FSPICE::pitchCopyFrozenSolid",
                        this, &FSPICE::pitchCopyFrozenSolid);

  t->requiresVar( Task::ParentNewDW, FSlb->pitchSolidVel0Label,   Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, FSlb->pitchSolidTemp0Label,  Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, FSlb->pitchSolidSpVol0Label, Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Ilb->rho_CCLabel,             Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Ilb->mass_L_CCLabel,          Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Ilb->mom_L_CCLabel,           Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Ilb->int_eng_L_CCLabel,       Ghost::None, 0 );

  t->computesVar( MIlb->vel_CCLabel );
  t->computesVar( MIlb->temp_CCLabel );
  t->computesVar( Ilb->sp_vol_CCLabel );
  t->computesVar( Ilb->rho_CCLabel );
  t->computesVar( Ilb->mass_L_CCLabel );
  t->computesVar( Ilb->mom_L_CCLabel );
  t->computesVar( Ilb->int_eng_L_CCLabel );

  sched->addTask(t, patches, mpm_matls);
}

//______________________________________________________________________
//  Deep copies, the gas tasks modify these in place
void FSPICE::pitchCopyFrozenSolid( const ProcessorGroup *,
                                    const PatchSubset    * patches,
                                    const MaterialSubset * matls,
                                    DataWarehouse        *,
                                    DataWarehouse        * new_dw )
{
  DataWarehouse* pNewDW = new_dw->getOtherDataWarehouse(Task::ParentNewDW);

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing pitchCopyFrozenSolid");

    for(int m=0;m<matls->size();m++){
      int indx = matls->get(m);

      constCCVariable<Vector> vel0, mom_L_p;
      constCCVariable<double> temp0, sp_vol0, rho_p, mass_L_p, int_eng_L_p;
      pNewDW->get( vel0,        FSlb->pitchSolidVel0Label,   indx, patch, Ghost::None, 0 );
      pNewDW->get( temp0,       FSlb->pitchSolidTemp0Label,  indx, patch, Ghost::None, 0 );
      pNewDW->get( sp_vol0,     FSlb->pitchSolidSpVol0Label, indx, patch, Ghost::None, 0 );
      pNewDW->get( rho_p,       Ilb->rho_CCLabel,             indx, patch, Ghost::None, 0 );
      pNewDW->get( mass_L_p,    Ilb->mass_L_CCLabel,          indx, patch, Ghost::None, 0 );
      pNewDW->get( mom_L_p,     Ilb->mom_L_CCLabel,           indx, patch, Ghost::None, 0 );
      pNewDW->get( int_eng_L_p, Ilb->int_eng_L_CCLabel,       indx, patch, Ghost::None, 0 );

      CCVariable<Vector> vel, mom_L;
      CCVariable<double> temp, sp_vol, rho, mass_L, int_eng_L;
      new_dw->allocateAndPut( vel,       MIlb->vel_CCLabel,     indx, patch );
      new_dw->allocateAndPut( temp,      MIlb->temp_CCLabel,    indx, patch );
      new_dw->allocateAndPut( sp_vol,    Ilb->sp_vol_CCLabel,   indx, patch );
      new_dw->allocateAndPut( rho,       Ilb->rho_CCLabel,      indx, patch );
      new_dw->allocateAndPut( mass_L,    Ilb->mass_L_CCLabel,   indx, patch );
      new_dw->allocateAndPut( mom_L,     Ilb->mom_L_CCLabel,    indx, patch );
      new_dw->allocateAndPut( int_eng_L, Ilb->int_eng_L_CCLabel,indx, patch );

      vel.copyData( vel0 );
      temp.copyData( temp0 );
      sp_vol.copyData( sp_vol0 );
      rho.copyData( rho_p );
      mass_L.copyData( mass_L_p );
      mom_L.copyData( mom_L_p );
      int_eng_L.copyData( int_eng_L_p );
    }
  }
}

//______________________________________________________________________
//  Keep the frozen-solid fields alive for the sub-graph
void FSPICE::pitchFrozenSolidRequires( Task* t )
{
  const MaterialSubset* mpm_mss = m_materialManager->allMaterials("MPM")->getUnion();

  t->requiresVar( Task::NewDW, FSlb->pitchSolidVel0Label,   mpm_mss, Ghost::None, 0 );
  t->requiresVar( Task::NewDW, FSlb->pitchSolidTemp0Label,  mpm_mss, Ghost::None, 0 );
  t->requiresVar( Task::NewDW, FSlb->pitchSolidSpVol0Label, mpm_mss, Ghost::None, 0 );
  t->requiresVar( Task::NewDW, Ilb->rho_CCLabel,             mpm_mss, Ghost::None, 0 );
  t->requiresVar( Task::NewDW, Ilb->mass_L_CCLabel,          mpm_mss, Ghost::None, 0 );
  t->requiresVar( Task::NewDW, Ilb->mom_L_CCLabel,           mpm_mss, Ghost::None, 0 );
  t->requiresVar( Task::NewDW, Ilb->int_eng_L_CCLabel,       mpm_mss, Ghost::None, 0 );

  {
    const MaterialSubset* ice_mss = m_materialManager->allMaterials("ICE")->getUnion();
    t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel,  ice_mss, Ghost::None, 0 );
    t->requiresVar( Task::NewDW, Slb->solidInteriorP_CCLabel, ice_mss, Ghost::None, 0 );
    t->requiresVar( Task::NewDW, Slb->heldGas_CCLabel,        ice_mss, Ghost::None, 0 );
    if( d_spice->cutRedistributeOn() ){
      t->requiresVar( Task::NewDW, Slb->solidVolFracNext_CCLabel, ice_mss, Ghost::None, 0 );
    }
    //  only read inside the sub-graph, would be scrubbed otherwise
    t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCXLabel, ice_mss, Ghost::None, 0 );
    t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCYLabel, ice_mss, Ghost::None, 0 );
    t->requiresVar( Task::NewDW, Slb->gasFaceCentroid_FCZLabel, ice_mss, Ghost::None, 0 );
  }
}

//______________________________________________________________________
namespace {
  //______________________________________________________________________
  //  Solid fraction and interior flag of each cell from the nodal particle volume.
  //  rNode must cover the patch's nodes and one layer beyond.
  void sharpSolidFraction( const Patch        * patch,
                           NCVariable<double> & rNode,
                           CCVariable<double> & solidFrac,
                           CCVariable<double> & interior )
  {
    const Vector dx      = patch->dCell();
    const double cellVol = dx.x()*dx.y()*dx.z();
    solidFrac.initialize( 0.0 );

    //  A node on a non-periodic domain face has half the control volume per face it lies on
    IntVector loI, hiI;
    patch->getLevel()->findInteriorCellIndexRange( loI, hiI );
    const IntVector periodic = patch->getLevel()->getPeriodicBoundaries();

    for( NodeIterator it = patch->getExtraNodeIterator(1); !it.done(); it++ ){
      const IntVector n = *it;
      if( n.x() >= rNode.getLowIndex().x() && n.y() >= rNode.getLowIndex().y() && n.z() >= rNode.getLowIndex().z() &&
          n.x() <  rNode.getHighIndex().x() && n.y() <  rNode.getHighIndex().y() && n.z() <  rNode.getHighIndex().z() ){
        double faceFactor = 1.0;
        for( int k = 0; k < 3; k++ ){
          if( periodic[k] == 0 && ( n[k] == loI[k] || n[k] == hiI[k] ) ){
            faceFactor *= 2.0;
          }
        }
        rNode[n] *= faceFactor/cellVol;
      }
    }

    //  fraction of each cell where the interpolant exceeds 1/2
    const double iso = 0.5;

    //  interior: all 8 nodes at least rInterior solid
    const double rInterior = 0.05;

    for( CellIterator iter = patch->getExtraCellIterator(); !iter.done(); iter++ ){
      const IntVector c = *iter;
      double r[2][2][2];
      double rMin = 1e300, rMax = -1e300;
      for( int i = 0; i < 2; i++ ){
        for( int j = 0; j < 2; j++ ){
          for( int k = 0; k < 2; k++ ){
            r[i][j][k] = rNode[ c + IntVector(i,j,k) ];
            rMin = std::min( rMin, r[i][j][k] );
            rMax = std::max( rMax, r[i][j][k] );
          }
        }
      }
      interior[c] = ( rMin >= rInterior ) ? 1.0 : 0.0;

      if( rMin > iso ){
        solidFrac[c] = 1.0;
        continue;
      }
      if( rMax <= iso ){
        solidFrac[c] = 0.0;
        continue;
      }
      //  Interpolate the signed distance, not the volume: r = 1/2 + d - d|d|/2 across a flat surface.
      //  Exact along the axis the surface crosses most squarely, sampled along the others.
      double d[2][2][2];
      double slope[3] = { 0.0, 0.0, 0.0 };
      for( int i = 0; i < 2; i++ ){
        for( int j = 0; j < 2; j++ ){
          for( int k = 0; k < 2; k++ ){
            const double q = std::min( 0.5, std::fabs( r[i][j][k] - iso ) );
            //  avoid round-off in the root near r = 1/2 + 1/2
            const double left = 1.0 - 2.0*q;
            const double a = ( left > 1.0e-12 ) ? 1.0 - std::sqrt( left ) : 1.0;
            d[i][j][k] = ( r[i][j][k] > iso ) ? a : -a;
          }
        }
      }
      for( int i = 0; i < 2; i++ ){
        for( int j = 0; j < 2; j++ ){
          slope[0] += std::fabs( d[1][i][j] - d[0][i][j] );
          slope[1] += std::fabs( d[i][1][j] - d[i][0][j] );
          slope[2] += std::fabs( d[i][j][1] - d[i][j][0] );
        }
      }
      const int m  = ( slope[0] >= slope[1] && slope[0] >= slope[2] ) ? 0 : ( slope[1] >= slope[2] ) ? 1 : 2;
      const int t1 = ( m + 1 )%3;
      const int t2 = ( m + 2 )%3;
      const int k1 = ( slope[t1] > 1.0e-9 ) ? 16 : 1;
      const int k2 = ( slope[t2] > 1.0e-9 ) ? 16 : 1;
      double part = 0.0;
      for( int a = 0; a < k1; a++ ){
        for( int b = 0; b < k2; b++ ){
          const double w1 = ( a + 0.5 )/k1;
          const double w2 = ( b + 0.5 )/k2;
          double f[2];
          for( int e = 0; e < 2; e++ ){                    // the two ends along axis m
            f[e] = 0.0;
            for( int i = 0; i < 2; i++ ){
              for( int j = 0; j < 2; j++ ){
                int n[3];
                n[m]  = e;
                n[t1] = i;
                n[t2] = j;
                f[e] += d[n[0]][n[1]][n[2]]*( i ? w1 : 1.0 - w1 )*( j ? w2 : 1.0 - w2 );
              }
            }
          }
          if( f[0] > 0.0 && f[1] > 0.0 ){
            part += 1.0;
          } else if( f[0] > 0.0 || f[1] > 0.0 ){
            part += std::max( f[0], f[1] )/std::fabs( f[1] - f[0] );
          }
        }
      }
      part /= (double)( k1*k2 );
      //  below the smallest sample: none
      const double least = 1.0/256.0;
      solidFrac[c] = ( part < least ) ? 0.0 : ( part > 1.0 - least ) ? 1.0 : part;
    }
  }
}

//______________________________________________________________________
//  Solid volume fraction of each cell from the MPM particles at time n.
//  r_n = 2^f * sum_m gVolume_m / V_cell is the solid fraction at node n, f the number of
//  non-periodic domain faces the node lies on.  The surface is at r = 1/2.
void FSPICE::scheduleComputeSolidVolFracP( SchedulerP           & sched,
                                           const PatchSet       * patches,
                                           const MaterialSubset * ice_matls,
                                           const MaterialSubset * mpm_matls,
                                           const MaterialSet    * all_matls )
{
  printSchedule(patches, cout_doing, "FSPICE::scheduleComputeSolidVolFracP");

  Task* t = scinew Task("FSPICE::computeSolidVolFracP",
                        this, &FSPICE::computeSolidVolFracP);

  t->requiresVar( Task::NewDW, Mlb->gVolumeLabel,    mpm_matls,          Ghost::AroundCells, 1 );

  t->requiresVar( Task::OldDW, Ilb->vol_frac_CCLabel, ice_matls,          Ghost::None, 0 );

  t->computesVar( Slb->solidVolFracP_CCLabel,  ice_matls );
  t->computesVar( Slb->solidInteriorP_CCLabel, ice_matls );
  t->computesVar( Slb->heldGas_CCLabel,        ice_matls );

  sched->addTask(t, patches, all_matls);
}

//______________________________________________________________________
//
void FSPICE::computeSolidVolFracP( const ProcessorGroup *,
                                   const PatchSubset    * patches,
                                   const MaterialSubset *,
                                   DataWarehouse        * old_dw,
                                   DataWarehouse        * new_dw )
{
  const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
  const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing computeSolidVolFracP");

    CCVariable<double> solidFrac, interior;
    new_dw->allocateAndPut( solidFrac, Slb->solidVolFracP_CCLabel,  iceIndx, patch );
    new_dw->allocateAndPut( interior,  Slb->solidInteriorP_CCLabel, iceIndx, patch );

    //  the gas each cell held when its press_CC was solved
    CCVariable<double> heldGas;
    new_dw->allocateAndPut( heldGas, Slb->heldGas_CCLabel, iceIndx, patch );
    heldGas.initialize( 0.0 );
    const unsigned int numICE = m_materialManager->getNumMatls( "ICE" );
    for(unsigned int m = 0; m < numICE; m++){
      constCCVariable<double> gasFrac;
      old_dw->get( gasFrac, Ilb->vol_frac_CCLabel, m_materialManager->getMaterial( "ICE", m )->getDWIndex(),
                   patch, Ghost::None, 0 );
      for( CellIterator it = patch->getExtraCellIterator(); !it.done(); it++ ){
        heldGas[*it] += gasFrac[*it];
      }
    }

    //  nodal solid volume fraction
    NCVariable<double> rNode;
    new_dw->allocateTemporary( rNode, patch, Ghost::AroundCells, 1 );
    rNode.initialize( 0.0 );

    for(unsigned int m = 0; m < numMPM; m++){
      const int indx = m_materialManager->getMaterial( "MPM", m )->getDWIndex();
      constNCVariable<double> gVolume;
      new_dw->get( gVolume, Mlb->gVolumeLabel, indx, patch, Ghost::AroundCells, 1 );
      for( NodeIterator it = patch->getExtraNodeIterator(1); !it.done(); it++ ){
        const IntVector n = *it;
        if( n.x() >= gVolume.getLowIndex().x() && n.y() >= gVolume.getLowIndex().y() && n.z() >= gVolume.getLowIndex().z() &&
            n.x() <  gVolume.getHighIndex().x() && n.y() <  gVolume.getHighIndex().y() && n.z() <  gVolume.getHighIndex().z() ){
          rNode[n] += gVolume[n];
        }
      }
    }
    sharpSolidFraction( patch, rNode, solidFrac, interior );
  }  // patches
}

//______________________________________________________________________
//  Tasks:  FSPICE::computeSolidVolumeNext, FSPICE::computeSolidVolFracNext
//  Solid fraction at the end of the step, from the moved particles.  Equals the next
//  step's solidVolFracP_CC.
//  A particle may have left a neighbor patch through any side, so these tasks need a
//  layer of particles all around.
void FSPICE::stepParticleLayer( Ghost::GhostType & gp, int & ngp ) const
{
  d_mpm->getParticleGhostLayer( gp, ngp );
  if( ngp < 2 ){
    gp  = Ghost::AroundCells;
    ngp = 1;
  }
}

void FSPICE::scheduleComputeSolidVolFracNext( SchedulerP           & sched,
                                              const PatchSet       * patches,
                                              const MaterialSubset * ice_matls,
                                              const MaterialSubset * mpm_matls,
                                              const MaterialSet    * all_matls )
{
  if( !d_spice->cutRedistributeOn() ){
    return;
  }
  printSchedule(patches, cout_doing, "FSPICE::scheduleComputeSolidVolFracNext");

  //  Uintah keeps one set of ghost particles for all tasks: don't ask for more layers than MPM does
  Ghost::GhostType gp;
  int ngp;
  stepParticleLayer( gp, ngp );

  Task* t = scinew Task("FSPICE::copyStepPositions",
                        this, &FSPICE::copyStepPositions);
  t->requiresVar( Task::NewDW, Mlb->pXLabel_preReloc, mpm_matls, Ghost::None, 0 );
  t->computesVar( Slb->pXNextLabel, mpm_matls );
  sched->addTask(t, patches, all_matls);

  t = scinew Task("FSPICE::computeSolidVolumeNext",
                  this, &FSPICE::computeSolidVolumeNext);
  t->requiresVar( Task::OldDW, Mlb->pXLabel,                           mpm_matls, gp, ngp );
  t->requiresVar( Task::NewDW, Slb->pXNextLabel,                       mpm_matls, gp, ngp );
  t->requiresVar( Task::NewDW, Mlb->pVolumeLabel_preReloc,             mpm_matls, gp, ngp );
  t->requiresVar( Task::NewDW, Mlb->pSizeLabel_preReloc,               mpm_matls, gp, ngp );
  t->requiresVar( Task::NewDW, Mlb->pDeformationMeasureLabel_preReloc, mpm_matls, gp, ngp );
  t->computesVar( Slb->solidVolumeNext_NCLabel, ice_matls );
  t->computesVar( Slb->cornerVolumeNext_CCLabel, ice_matls );
  sched->addTask(t, patches, all_matls);

  t = scinew Task("FSPICE::computeSolidVolFracNext",
                  this, &FSPICE::computeSolidVolFracNext);
  t->requiresVar( Task::NewDW, Slb->solidVolumeNext_NCLabel, ice_matls, Ghost::AroundCells, 1 );
  t->requiresVar( Task::NewDW, Slb->cornerVolumeNext_CCLabel, ice_matls, Ghost::AroundCells, 2 );
  t->computesVar( Slb->solidVolFracNext_CCLabel, ice_matls );
  sched->addTask(t, patches, all_matls);
}

//  Copy of pXLabel_preReloc that neighbor patches can require
void FSPICE::copyStepPositions( const ProcessorGroup *,
                                const PatchSubset    * patches,
                                const MaterialSubset *,
                                DataWarehouse        * old_dw,
                                DataWarehouse        * new_dw )
{
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing copyStepPositions");
    for(unsigned int m = 0; m < m_materialManager->getNumMatls( "MPM" ); m++){
      const int indx = m_materialManager->getMaterial( "MPM", m )->getDWIndex();
      ParticleSubset* pset = old_dw->getParticleSubset( indx, patch );
      constParticleVariable<Point> px;
      ParticleVariable<Vector>     pxNext;
      new_dw->get( px, Mlb->pXLabel_preReloc, pset );
      new_dw->allocateAndPut( pxNext, Slb->pXNextLabel, pset );
      for( ParticleSubset::iterator iter = pset->begin(); iter != pset->end(); iter++ ){
        pxNext[*iter] = px[*iter].asVector();
      }
    }
  }
}

void FSPICE::computeSolidVolumeNext( const ProcessorGroup *,
                                     const PatchSubset    * patches,
                                     const MaterialSubset *,
                                     DataWarehouse        * old_dw,
                                     DataWarehouse        * new_dw )
{
  const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
  Ghost::GhostType gp;
  int ngp;
  stepParticleLayer( gp, ngp );
  const std::string interpType = d_mpm->flags->d_interpolator_type;
  const bool sizeDeforms = ( interpType == "cpdi" || interpType == "fast_cpdi" || interpType == "cpti" );

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing computeSolidVolumeNext");

    NCVariable<double> volNode;
    new_dw->allocateAndPut( volNode, Slb->solidVolumeNext_NCLabel, iceIndx, patch );
    volNode.initialize( 0.0 );
    CCVariable<Matrix3> corner;
    new_dw->allocateAndPut( corner, Slb->cornerVolumeNext_CCLabel, iceIndx, patch );
    corner.initialize( Matrix3( 0.0 ) );
    const Level* level    = patch->getLevel();
    const bool   ownCell  = ( ngp < 2 );           // linear functions
    //  positions across a periodic edge are a domain length off
    IntVector loI, hiI;
    level->findInteriorCellIndexRange( loI, hiI );
    const IntVector periodic = level->getPeriodicBoundaries();
    const Vector    length   = ( hiI - loI ).asVector()*patch->dCell();

    ParticleInterpolator* interpolator = d_mpm->flags->d_interpolator->clone( patch );
    std::vector<IntVector> ni( interpolator->size() );
    std::vector<double>    S( interpolator->size() );

    for(unsigned int m = 0; m < m_materialManager->getNumMatls( "MPM" ); m++){
      MPMMaterial* mpm_matl = (MPMMaterial*) m_materialManager->getMaterial( "MPM", m );
      if( !mpm_matl->getIsActive() ){
        continue;
      }
      const int indx = mpm_matl->getDWIndex();
      ParticleSubset* pset = old_dw->getParticleSubset( indx, patch, gp, ngp, Mlb->pXLabel );
      constParticleVariable<Point>   pxOld;
      constParticleVariable<Vector>  pxNext;
      constParticleVariable<double>  pvolume;
      constParticleVariable<Matrix3> psize, pF;
      old_dw->get( pxOld,   Mlb->pXLabel,                           pset );
      new_dw->get( pxNext,  Slb->pXNextLabel,                       pset );
      new_dw->get( pvolume, Mlb->pVolumeLabel_preReloc,             pset );
      new_dw->get( psize,   Mlb->pSizeLabel_preReloc,               pset );
      new_dw->get( pF,      Mlb->pDeformationMeasureLabel_preReloc, pset );

      for( ParticleSubset::iterator iter = pset->begin(); iter != pset->end(); iter++ ){
        const particleIndex idx = *iter;
        Point px = pxNext[idx].asPoint();
        for( int k = 0; k < 3; k++ ){
          if( periodic[k] != 0 ){
            px(k) += length[k]*std::rint( ( pxOld[idx](k) - px(k) )/length[k] );
          }
        }
        const Matrix3 size = sizeDeforms ? pF[idx]*psize[idx] : psize[idx];
        const int NN = interpolator->findCellAndWeights( px, ni, S, size );
        if( ownCell ){
          const IntVector c = level->getCellIndex( px );
          if( !patch->containsCell( c ) ){
            continue;
          }
          for( int k = 0; k < NN; k++ ){
            const IntVector o = ni[k] - c;
            if( o.x() >= 0 && o.y() >= 0 && o.z() >= 0 && o.x() <= 1 && o.y() <= 1 && o.z() <= 1 ){
              const int L = 4*o.x() + 2*o.y() + o.z();
              corner[c]( L/3, L%3 ) += pvolume[idx]*S[k];
            }
          }
          continue;
        }
        for( int k = 0; k < NN; k++ ){
          if( patch->containsNode( ni[k] ) ){
            volNode[ni[k]] += pvolume[idx]*S[k];
          }
        }
      }
    }
    delete interpolator;
  }  // patches
}

void FSPICE::computeSolidVolFracNext( const ProcessorGroup *,
                                      const PatchSubset    * patches,
                                      const MaterialSubset *,
                                      DataWarehouse        *,
                                      DataWarehouse        * new_dw )
{
  const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing computeSolidVolFracNext");

    CCVariable<double> solidFrac, interior;
    new_dw->allocateAndPut( solidFrac, Slb->solidVolFracNext_CCLabel, iceIndx, patch );
    new_dw->allocateTemporary( interior, patch );

    constNCVariable<double> volNode;
    new_dw->get( volNode, Slb->solidVolumeNext_NCLabel, iceIndx, patch, Ghost::AroundCells, 1 );
    NCVariable<double> rNode;
    new_dw->allocateTemporary( rNode, patch, Ghost::AroundCells, 1 );
    rNode.initialize( 0.0 );
    const IntVector lo = volNode.getLowIndex();
    const IntVector hi = volNode.getHighIndex();
    for( NodeIterator it = patch->getExtraNodeIterator(1); !it.done(); it++ ){
      const IntVector n = *it;
      if( n.x() >= lo.x() && n.y() >= lo.y() && n.z() >= lo.z() &&
          n.x() <  hi.x() && n.y() <  hi.y() && n.z() <  hi.z() ){
        rNode[n] = volNode[n];
      }
    }
    constCCVariable<Matrix3> corner;
    new_dw->get( corner, Slb->cornerVolumeNext_CCLabel, iceIndx, patch, Ghost::AroundCells, 2 );
    const IntVector cLo = corner.getLowIndex();
    const IntVector cHi = corner.getHighIndex();
    for( NodeIterator it( rNode.getLowIndex(), rNode.getHighIndex() ); !it.done(); it++ ){
      const IntVector n = *it;
      for( int L = 0; L < 8; L++ ){
        const IntVector c = n - IntVector( L/4, ( L/2 )%2, L%2 );
        if( c.x() >= cLo.x() && c.y() >= cLo.y() && c.z() >= cLo.z() &&
            c.x() <  cHi.x() && c.y() <  cHi.y() && c.z() <  cHi.z() ){
          rNode[n] += corner[c]( L/3, L%3 );
        }
      }
    }
    sharpSolidFraction( patch, rNode, solidFrac, interior );
  }  // patches
}

namespace {
  //______________________________________________________________________
  //  Fraction of the box prod_i [-L_i/2, L_i/2] where sum_i a_i u_i < d
  //  (Scardovelli & Zaleski, J. Comput. Phys. 164, 2000)
  double boxFractionBelow( const double a[3], const double L[3], const double d )
  {
    double m[3];
    double mMax = 0.0;
    for( int i = 0; i < 3; i++ ){
      m[i] = std::fabs( a[i] )*L[i];
      mMax = std::max( mMax, m[i] );
    }
    if( !( mMax > 0.0 ) ){
      return ( d > 0.0 ) ? 1.0 : 0.0;
    }
    double mk[3] = { 0.0, 0.0, 0.0 };
    int    nm = 0;
    double alpha = d;
    for( int i = 0; i < 3; i++ ){
      if( m[i] > 1.0e-12*mMax ){
        mk[nm++] = m[i];
        alpha   += 0.5*m[i];
      }
    }
    double S = 0.0;
    for( int i = 0; i < nm; i++ ){
      S += mk[i];
    }
    if( !( alpha > 0.0 ) ){
      return 0.0;
    }
    if( !( alpha < S ) ){
      return 1.0;
    }
    auto pos = []( double v, int p ) -> double {
      return ( v > 0.0 ) ? std::pow( v, p ) : 0.0;
    };
    double f = 0.0;
    if( nm == 1 ){
      f = alpha/mk[0];
    } else if( nm == 2 ){
      f = ( pos( alpha, 2 ) - pos( alpha - mk[0], 2 ) - pos( alpha - mk[1], 2 )
            + pos( alpha - mk[0] - mk[1], 2 ) )/( 2.0*mk[0]*mk[1] );
    } else {
      f = ( pos( alpha, 3 ) - pos( alpha - mk[0], 3 ) - pos( alpha - mk[1], 3 ) - pos( alpha - mk[2], 3 )
            + pos( alpha - mk[0] - mk[1], 3 ) + pos( alpha - mk[0] - mk[2], 3 ) + pos( alpha - mk[1] - mk[2], 3 )
            - pos( alpha - S, 3 ) )/( 6.0*mk[0]*mk[1]*mk[2] );
    }
    return std::min( 1.0, std::max( 0.0, f ) );
  }

  //  PLIC: offset c of the plane n.u = c that leaves gasFrac of the box on its n.u < c side
  double plicOffset( const double n[3], const double L[3], const double gasFrac )
  {
    double R = 0.0;
    for( int i = 0; i < 3; i++ ){
      R += 0.5*std::fabs( n[i] )*L[i];
    }
    double lo = -R, hi = R;
    for( int it = 0; it < 64; it++ ){
      const double mid = 0.5*( lo + hi );
      if( boxFractionBelow( n, L, mid ) < gasFrac ){
        lo = mid;
      } else {
        hi = mid;
      }
    }
    return 0.5*( lo + hi );
  }

  //  Centroid of the part of face k where sum_i a_i u_i < d, relative to the face centre.
  //  Returns the open fraction
  double faceOpenCentroid( const double a[3], const double L[3], const int k,
                           const double d, double cen[3] )
  {
    cen[0] = cen[1] = cen[2] = 0.0;
    const int t1 = ( k + 1 )%3;
    const int t2 = ( k + 2 )%3;
    //  rectangle corners, counter-clockwise
    double px[8], py[8];
    int    np = 4;
    px[0] = -0.5*L[t1];  py[0] = -0.5*L[t2];
    px[1] =  0.5*L[t1];  py[1] = -0.5*L[t2];
    px[2] =  0.5*L[t1];  py[2] =  0.5*L[t2];
    px[3] = -0.5*L[t1];  py[3] =  0.5*L[t2];
    //  Sutherland-Hodgman clipping
    double qx[8], qy[8];
    int    nq = 0;
    for( int i = 0; i < np; i++ ){
      const int    j  = ( i + 1 )%np;
      const double fi = a[t1]*px[i] + a[t2]*py[i] - d;
      const double fj = a[t1]*px[j] + a[t2]*py[j] - d;
      if( fi < 0.0 ){
        qx[nq] = px[i];  qy[nq] = py[i];  nq++;
      }
      if( ( fi < 0.0 && fj >= 0.0 ) || ( fi >= 0.0 && fj < 0.0 ) ){
        const double r = fi/( fi - fj );
        qx[nq] = px[i] + r*( px[j] - px[i] );
        qy[nq] = py[i] + r*( py[j] - py[i] );
        nq++;
      }
    }
    if( nq < 3 ){
      return 0.0;
    }
    double A = 0.0, cx = 0.0, cy = 0.0;
    for( int i = 0; i < nq; i++ ){
      const int    j = ( i + 1 )%nq;
      const double w = qx[i]*qy[j] - qx[j]*qy[i];
      A  += w;
      cx += ( qx[i] + qx[j] )*w;
      cy += ( qy[i] + qy[j] )*w;
    }
    A *= 0.5;
    const double full = L[t1]*L[t2];
    if( !( std::fabs( A ) > 1.0e-14*full ) ){
      return 0.0;
    }
    cen[t1] = cx/( 6.0*A );
    cen[t2] = cy/( 6.0*A );
    return std::min( 1.0, std::max( 0.0, A/full ) );
  }
}

//______________________________________________________________________
//  Cut-cell surface geometry from the solid fraction.
//  The normal is ELVIRA's (Pilliod & Puckett, J. Comput. Phys. 199, 2004), the plane PLIC's.
//  Where one plane does not describe the 3x3x3 block, a layer between two parallel planes
//  is tried too.
//    gasAperture_FC*        gas fraction of each face
//    surfaceAreaN_CC        area times normal (into the solid), closure of the apertures
//    surfacePlane_CC        plane constant along that normal
//    gas/solidCentroid_CC   minus the cell centre
//  Directions with a single interior cell are inactive.
void FSPICE::scheduleComputeSurfaceGeometry( SchedulerP           & sched,
                                             const PatchSet       * patches,
                                             const MaterialSubset * ice_matls,
                                             const MaterialSet    * all_matls )
{
  printSchedule(patches, cout_doing, "FSPICE::scheduleComputeSurfaceGeometry");

  Task* t = scinew Task("FSPICE::computeSurfaceGeometry",
                        this, &FSPICE::computeSurfaceGeometry);

  t->requiresVar( Task::NewDW, Slb->solidVolFracP_CCLabel, ice_matls, Ghost::AroundCells, 2 );

  t->computesVar( Slb->gasAperture_FCXLabel,   ice_matls );
  t->computesVar( Slb->gasAperture_FCYLabel,   ice_matls );
  t->computesVar( Slb->gasAperture_FCZLabel,   ice_matls );
  t->computesVar( Slb->gasFaceCentroid_FCXLabel, ice_matls );
  t->computesVar( Slb->gasFaceCentroid_FCYLabel, ice_matls );
  t->computesVar( Slb->gasFaceCentroid_FCZLabel, ice_matls );
  t->computesVar( Slb->surfaceAreaN_CCLabel,   ice_matls );
  t->computesVar( Slb->surfacePlane_CCLabel,   ice_matls );
  t->computesVar( Slb->gasCentroid_CCLabel,    ice_matls );
  t->computesVar( Slb->solidCentroid_CCLabel,  ice_matls );

  sched->addTask(t, patches, all_matls);
}

//______________________________________________________________________
//
void FSPICE::computeSurfaceGeometry( const ProcessorGroup *,
                                     const PatchSubset    * patches,
                                     const MaterialSubset *,
                                     DataWarehouse        *,
                                     DataWarehouse        * new_dw )
{
  const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
  const IntVector unit[3] = { IntVector(1,0,0), IntVector(0,1,0), IntVector(0,0,1) };

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing computeSurfaceGeometry");

    const Vector dx = patch->dCell();
    const double L[3]     = { dx.x(), dx.y(), dx.z() };
    const double faceA[3] = { dx.y()*dx.z(), dx.x()*dx.z(), dx.x()*dx.y() };

    constCCVariable<double> s;
    new_dw->get( s, Slb->solidVolFracP_CCLabel, iceIndx, patch, Ghost::AroundCells, 2 );
    const IntVector sLo = s.getLowIndex();
    const IntVector sHi = s.getHighIndex();
    //  extra cells take the solid fraction of the interior cell next to them
    IntVector loI, hiI;
    patch->getLevel()->findInteriorCellIndexRange( loI, hiI );
    const IntVector periodic = patch->getLevel()->getPeriodicBoundaries();
    auto sAt = [&]( const IntVector & c ) -> double {
      IntVector q = c;
      for( int k = 0; k < 3; k++ ){
        if( periodic[k] == 0 ){
          q[k] = std::min( hiI[k] - 1, std::max( loI[k], q[k] ) );
        }
        q[k] = std::min( sHi[k] - 1, std::max( sLo[k], q[k] ) );
      }
      return s[q];
    };
    //  outside the domain, along a non-periodic direction
    auto outside = [&]( const IntVector & c ) -> bool {
      for( int k = 0; k < 3; k++ ){
        if( periodic[k] == 0 && ( c[k] < loI[k] || c[k] >= hiI[k] ) ){
          return true;
        }
      }
      return false;
    };
    auto isCut = [&]( const IntVector & c ) -> bool {
      const double v = sAt( c );
      return v > 0.0 && v < 1.0;
    };

    //  active directions: more than one interior cell
    bool active[3];
    for( int k = 0; k < 3; k++ ){
      active[k] = ( hiI[k] - loI[k] ) > 1;
    }
    //  offsets of the block in the active directions
    std::vector<IntVector> block;
    for( int i = ( active[0] ? -1 : 0 ); i <= ( active[0] ? 1 : 0 ); i++ ){
      for( int j = ( active[1] ? -1 : 0 ); j <= ( active[1] ? 1 : 0 ); j++ ){
        for( int k = ( active[2] ? -1 : 0 ); k <= ( active[2] ? 1 : 0 ); k++ ){
          block.push_back( IntVector( i, j, k ) );
        }
      }
    }

    //__________________________________
    //  planes of the cut cells of the patch plus one layer
    CCVariable<Vector> nrm;
    CCVariable<double> pln, pln2;
    CCVariable<int>    kind;             // plane: gas below pln; gapLayer: gas, sheetLayer: solid, between pln and pln2
    enum { plane = 0, gapLayer = 1, sheetLayer = 2 };
    new_dw->allocateTemporary( nrm,  patch, Ghost::AroundCells, 1 );
    new_dw->allocateTemporary( pln,  patch, Ghost::AroundCells, 1 );
    new_dw->allocateTemporary( pln2, patch, Ghost::AroundCells, 1 );
    new_dw->allocateTemporary( kind, patch, Ghost::AroundCells, 1 );
    nrm.initialize( Vector( 0.0, 0.0, 0.0 ) );
    pln.initialize( 0.0 );
    pln2.initialize( 0.0 );
    kind.initialize( plane );

    auto blockError = [&]( const IntVector & c, const double n[3], double & cOut ) -> double {
      const double cc = plicOffset( n, L, 1.0 - sAt( c ) );
      cOut = cc;
      double err = 0.0;
      for( const IntVector & o : block ){
        if( outside( c + o ) && !outside( c ) ){
          continue;
        }
        const double shift = n[0]*o.x()*L[0] + n[1]*o.y()*L[1] + n[2]*o.z()*L[2];
        const double sPred = 1.0 - boxFractionBelow( n, L, cc - shift );
        const double e     = sPred - sAt( c + o );
        err += e*e;
      }
      return err;
    };

    auto len2 = []( const double n[3] ) -> double { return n[0]*n[0] + n[1]*n[1] + n[2]*n[2]; };

    //  Fit a layer of gas (or solid) between the planes n.u = c1 and n.u = c2 to the block.
    //  It holds the cell's own gas (solid) exactly.
    //  Parameter t: 0..1 enters from below, 1..2 both planes cut the cell, 2..3 leaves above
    auto fitLayer = [&]( const IntVector & c, const double n[3], const bool gas, const bool coarse,
                         double & c1, double & c2 ) -> double {
      double R = 0.0;
      for( int k = 0; k < 3; k++ ){
        R += 0.5*std::fabs( n[k] )*L[k];
      }
      const double part = gas ? 1.0 - sAt( c ) : sAt( c );
      const double top  = plicOffset( n, L, part );          // upper plane of a layer from below
      const double low  = plicOffset( n, L, 1.0 - part );    // lower plane of a layer that leaves above
      auto planes = [&]( const double t, double & a, double & b ){
        if( t <= 1.0 ){
          a = -R - 2.0*R*( 1.0 - t );
          b = top;
        } else if( t < 2.0 ){
          a = -R + ( t - 1.0 )*( low + R );
          b = plicOffset( n, L, std::min( 1.0, boxFractionBelow( n, L, a ) + part ) );
        } else {
          a = low;
          b = R + 2.0*R*( t - 2.0 );
        }
      };
      auto error = [&]( const double t ) -> double {
        double a, b;
        planes( t, a, b );
        double err = 0.0;
        for( const IntVector & o : block ){
          if( outside( c + o ) && !outside( c ) ){
            continue;
          }
          const double shift  = n[0]*o.x()*L[0] + n[1]*o.y()*L[1] + n[2]*o.z()*L[2];
          const double inside = boxFractionBelow( n, L, b - shift ) - boxFractionBelow( n, L, a - shift );
          const double e      = ( gas ? 1.0 - inside : inside ) - sAt( c + o );
          err += e*e;
        }
        return err;
      };
      const int nT = coarse ? 9 : 24;
      int    tBest = 0;
      double least = 1.0e300;
      for( int i = 0; i <= nT; i++ ){
        const double e = error( 3.0*i/nT );
        if( e < least ){
          least = e;
          tBest = i;
        }
      }
      if( coarse ){
        return least;
      }
      double a = 3.0*std::max( 0, tBest - 1 )/nT, b = 3.0*std::min( nT, tBest + 1 )/nT;
      const double gr = 0.5*( std::sqrt( 5.0 ) - 1.0 );
      double p = b - gr*( b - a ), q = a + gr*( b - a );
      double fp = error( p ), fq = error( q );
      for( int i = 0; i < 40; i++ ){
        if( fp < fq ){
          b = q; q = p; fq = fp;
          p = b - gr*( b - a ); fp = error( p );
        } else {
          a = p; p = q; fp = fq;
          q = a + gr*( b - a ); fq = error( q );
        }
      }
      const double t = ( error( 0.5*( a + b ) ) < least ) ? 0.5*( a + b ) : 3.0*tBest/nT;
      planes( t, c1, c2 );
      return error( t );
    };
    //  direction across a layer: smallest axis of inertia of the block's gas (solid)
    auto layerNormal = [&]( const IntVector & c, const bool gas ) -> std::array<double,3> {
      double sum = 0.0, mean[3] = { 0.0, 0.0, 0.0 };
      for( const IntVector & o : block ){
        const double w = gas ? 1.0 - sAt( c + o ) : sAt( c + o );
        sum += w;
        for( int k = 0; k < 3; k++ ){
          mean[k] += w*o[k]*L[k];
        }
      }
      std::array<double,3> none = { { 0.0, 0.0, 0.0 } };
      if( !( sum > 0.0 ) ){
        return none;
      }
      double M[3][3] = { { 0.0 } }, V[3][3] = { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } };
      for( const IntVector & o : block ){
        const double w = gas ? 1.0 - sAt( c + o ) : sAt( c + o );
        for( int i = 0; i < 3; i++ ){
          for( int j = 0; j < 3; j++ ){
            M[i][j] += w*( o[i]*L[i] - mean[i]/sum )*( o[j]*L[j] - mean[j]/sum )/sum;
          }
        }
      }
      for( int sweep = 0; sweep < 8; sweep++ ){
        for( int i = 0; i < 2; i++ ){
          for( int j = i + 1; j < 3; j++ ){
            if( M[i][j] == 0.0 ){
              continue;
            }
            const double th = 0.5*std::atan2( 2.0*M[i][j], M[j][j] - M[i][i] );
            const double co = std::cos( th ), si = std::sin( th );
            for( int k = 0; k < 3; k++ ){
              const double a = M[k][i], b = M[k][j];
              M[k][i] = co*a - si*b;
              M[k][j] = si*a + co*b;
            }
            for( int k = 0; k < 3; k++ ){
              const double a = M[i][k], b = M[j][k];
              M[i][k] = co*a - si*b;
              M[j][k] = si*a + co*b;
            }
            for( int k = 0; k < 3; k++ ){
              const double a = V[k][i], b = V[k][j];
              V[k][i] = co*a - si*b;
              V[k][j] = si*a + co*b;
            }
          }
        }
      }
      int kMin = -1;
      for( int k = 0; k < 3; k++ ){
        if( active[k] && ( kMin < 0 || M[k][k] < M[kMin][kMin] ) ){
          kMin = k;                      // (an inactive direction stays its own axis)
        }
      }
      std::array<double,3> n = { { V[0][kMin], V[1][kMin], V[2][kMin] } };
      return n;
    };

    for( CellIterator it( nrm.getLowIndex(), nrm.getHighIndex() ); !it.done(); it++ ){
      const IntVector c = *it;
      if( !isCut( c ) ){
        continue;
      }
      std::vector< std::array<double,3> > cand;

      //  Youngs: the gradient of s, weights 1-2-1 across
      double gY[3] = { 0.0, 0.0, 0.0 };
      for( const IntVector & o : block ){
        double w = 1.0;
        for( int k = 0; k < 3; k++ ){
          if( active[k] && o[k] == 0 ){
            w *= 2.0;
          }
        }
        for( int k = 0; k < 3; k++ ){
          if( active[k] && o[k] != 0 ){
            gY[k] += o[k]*w*sAt( c + o )/L[k];
          }
        }
      }
      cand.push_back( { gY[0], gY[1], gY[2] } );

      //  column heights along each active axis k
      for( int k = 0; k < 3; k++ ){
        if( !active[k] ){
          continue;
        }
        double side = sAt( c + unit[k] ) - sAt( c - unit[k] );
        if( side == 0.0 ){
          side = gY[k];
        }
        if( side == 0.0 ){
          continue;
        }
        const double sg = ( side > 0.0 ) ? 1.0 : -1.0;
        int t[2];
        int nt = 0;
        for( int q = 0; q < 3; q++ ){
          if( q != k && active[q] ){
            t[nt++] = q;
          }
        }
        //  solid height of the column through c + a e_t1 + b e_t2
        auto height = [&]( int a, int b ) -> double {
          IntVector base = c;
          if( nt > 0 ){ base = base + unit[t[0]]*a; }
          if( nt > 1 ){ base = base + unit[t[1]]*b; }
          double sum = sAt( base );
          if( outside( c ) || !outside( base - unit[k] ) ){ sum += sAt( base - unit[k] ); }
          if( outside( c ) || !outside( base + unit[k] ) ){ sum += sAt( base + unit[k] ); }
          return L[k]*sum;
        };
        //  slopes dH/dt: backward, central, forward
        auto slopes = [&]( int which, double out[3] ){
          const double h0 = height( 0, 0 );      // centre column
          const double hm = ( which == 0 ) ? height( -1, 0 ) : height( 0, -1 );
          const double hp = ( which == 0 ) ? height(  1, 0 ) : height( 0,  1 );
          const double Lt = L[t[which]];
          out[0] = ( h0 - hm )/Lt;
          out[1] = 0.5*( hp - hm )/Lt;
          out[2] = ( hp - h0 )/Lt;
          if( !outside( c ) && outside( c - unit[t[which]] ) ){
            out[0] = out[1] = out[2];
          } else if( !outside( c ) && outside( c + unit[t[which]] ) ){
            out[1] = out[2] = out[0];
          }
        };
        if( nt == 0 ){
          double n[3] = { 0.0, 0.0, 0.0 };
          n[k] = sg;
          cand.push_back( { n[0], n[1], n[2] } );
        } else if( nt == 1 ){
          double sl[3];
          slopes( 0, sl );
          for( int a = 0; a < 3; a++ ){
            double n[3] = { 0.0, 0.0, 0.0 };
            n[k]    = sg;
            n[t[0]] = sl[a];
            cand.push_back( { n[0], n[1], n[2] } );
          }
        } else {
          double sl1[3], sl2[3];
          slopes( 0, sl1 );
          slopes( 1, sl2 );
          for( int a = 0; a < 3; a++ ){
            for( int b = 0; b < 3; b++ ){
              double n[3] = { 0.0, 0.0, 0.0 };
              n[k]    = sg;
              n[t[0]] = sl1[a];
              n[t[1]] = sl2[b];
              cand.push_back( { n[0], n[1], n[2] } );
            }
          }
        }
      }

      double best = 1e300;
      double bestN[3] = { 0.0, 0.0, 0.0 };
      double bestC = 0.0;
      for( auto & v : cand ){
        const double len = std::sqrt( v[0]*v[0] + v[1]*v[1] + v[2]*v[2] );
        if( !( len > 0.0 ) ){
          continue;
        }
        const double n[3] = { v[0]/len, v[1]/len, v[2]/len };
        double cc;
        const double e = blockError( c, n, cc );
        if( e < best ){
          best = e;
          bestC = cc;
          for( int k = 0; k < 3; k++ ){
            bestN[k] = n[k];
          }
        }
      }
      //  The plane that sets the apertures is fitted to the whole block, so the pieces of a flat
      //  wall line up across cells.  The wall-flux plane and the centroids use PLIC.
      auto fitError = [&]( double cc ) -> double {
        double err = 0.0;
        for( const IntVector & o : block ){
          if( outside( c + o ) && !outside( c ) ){
            continue;
          }
          const double shift = bestN[0]*o.x()*L[0] + bestN[1]*o.y()*L[1] + bestN[2]*o.z()*L[2];
          const double e = ( 1.0 - boxFractionBelow( bestN, L, cc - shift ) ) - sAt( c + o );
          err += e*e;
        }
        return err;
      };
      const double hMin = std::min( L[0], std::min( L[1], L[2] ) );
      double ga = bestC - 0.5*hMin, gb = bestC + 0.5*hMin;
      const double gr = 0.5*( std::sqrt( 5.0 ) - 1.0 );
      double gc = gb - gr*( gb - ga ), gd = ga + gr*( gb - ga );
      double fc = fitError( gc ), fd = fitError( gd );
      for( int it = 0; it < 60; it++ ){
        if( fc < fd ){
          gb = gd; gd = gc; fd = fc;
          gc = gb - gr*( gb - ga ); fc = fitError( gc );
        } else {
          ga = gc; gc = gd; fc = fd;
          gd = ga + gr*( gb - ga ); fd = fitError( gd );
        }
      }
      const double cFit = 0.5*( ga + gb );
      nrm[c] = Vector( bestN[0], bestN[1], bestN[2] );
      //  the fit moves the plane by at most half the cell's own gas, or solid, part
      const double gasPart = 1.0 - sAt( c );
      const double cLow    = plicOffset( bestN, L, 0.5*gasPart );
      const double cHigh   = plicOffset( bestN, L, 0.5*( 1.0 + gasPart ) );
      pln[c] = ( fitError( cFit ) <= fitError( bestC ) ) ? std::min( cHigh, std::max( cLow, cFit ) ) : bestC;

      //  Does the plane describe the block?  The copies beyond the domain's edge count, but only
      //  together with an error in the domain's own cells.
      double worst = 0.0;
      double own   = 0.0;                              // the domain's own cells only
      for( const IntVector & o : block ){
        const double shift = bestN[0]*o.x()*L[0] + bestN[1]*o.y()*L[1] + bestN[2]*o.z()*L[2];
        worst = std::max( worst, std::fabs( 1.0 - boxFractionBelow( bestN, L, pln[c] - shift ) - sAt( c + o ) ) );
        own  += ( outside( c + o ) && !outside( c ) ) ? 0.0 : 1.0;
      }
      if( len2( bestN ) > 0.0 && worst > 0.5 && fitError( pln[c] )*block.size() > 0.25*own ){
        double first = 1.0e300;
        int    typeL = gapLayer;
        double nL[3] = { 0.0, 0.0, 0.0 };
        double c1, c2;
        for( int type = gapLayer; type <= sheetLayer; type++ ){
          std::vector< std::array<double,3> > dirs( cand );
          dirs.push_back( layerNormal( c, type == gapLayer ) );
          for( auto & v : dirs ){
            const double len = std::sqrt( v[0]*v[0] + v[1]*v[1] + v[2]*v[2] );
            if( !( len > 0.0 ) ){
              continue;
            }
            const double n[3] = { v[0]/len, v[1]/len, v[2]/len };
            const double e    = fitLayer( c, n, type == gapLayer, true, c1, c2 );
            if( e < first ){
              first = e;
              typeL = type;
              for( int k = 0; k < 3; k++ ){
                nL[k] = n[k];
              }
            }
          }
        }
        if( first < 1.0e300 && fitLayer( c, nL, typeL == gapLayer, false, c1, c2 ) < fitError( pln[c] ) ){
          nrm[c]  = Vector( nL[0], nL[1], nL[2] );
          pln[c]  = c1;
          pln2[c] = c2;
          kind[c] = typeL;
        }
      }
    }

    //__________________________________
    //  face apertures from the planes
    const IntVector nLo = nrm.getLowIndex();
    const IntVector nHi = nrm.getHighIndex();
    auto havePlane = [&]( const IntVector & c ) -> bool {
      for( int k = 0; k < 3; k++ ){
        if( c[k] < nLo[k] || c[k] >= nHi[k] ){
          return false;
        }
      }
      return isCut( c ) && nrm[c].length2() > 0.0;
    };
    //  gas fraction of face (k, side) of cut cell c, side +1: high face
    auto planeFaceGas = [&]( const IntVector & c, int k, int side ) -> double {
      const Vector nv = nrm[c];
      double a[3] = { nv.x(), nv.y(), nv.z() };
      const double d  = pln[c]  - a[k]*side*0.5*L[k];
      const double d2 = pln2[c] - a[k]*side*0.5*L[k];
      a[k] = 0.0;
      if( kind[c] == plane ){
        return boxFractionBelow( a, L, d );
      }
      const double inside = boxFractionBelow( a, L, d2 ) - boxFractionBelow( a, L, d );
      return ( kind[c] == gapLayer ) ? inside : 1.0 - inside;
    };
    //  face k with index f: between cells f - e_k (low) and f (high)
    auto faceAperture = [&]( int k, const IntVector & f ) -> double {
      const IntVector lc = f - unit[k];
      const IntVector hc = f;
      if( !active[k] ){
        //  the interior cell's fraction
        const IntVector ic = ( lc[k] >= loI[k] && lc[k] < hiI[k] ) ? lc : hc;
        if( havePlane( ic ) ){
          return planeFaceGas( ic, k, ( ic == lc ) ? 1 : -1 );
        }
        return ( sAt( ic ) >= 1.0 ) ? 0.0 : 1.0;
      }
      const bool cl = havePlane( lc );
      const bool ch = havePlane( hc );
      if( !cl && !ch ){
        return ( sAt( lc ) >= 1.0 && sAt( hc ) >= 1.0 ) ? 0.0 : 1.0;
      }
      double sum = 0.0;
      int    nn  = 0;
      if( cl ){
        sum += planeFaceGas( lc, k,  1 );
        nn++;
      }
      if( ch ){
        sum += planeFaceGas( hc, k, -1 );
        nn++;
      }
      return sum/nn;
    };

    SFCXVariable<double> aperX;
    SFCYVariable<double> aperY;
    SFCZVariable<double> aperZ;
    new_dw->allocateAndPut( aperX, Slb->gasAperture_FCXLabel, iceIndx, patch );
    new_dw->allocateAndPut( aperY, Slb->gasAperture_FCYLabel, iceIndx, patch );
    new_dw->allocateAndPut( aperZ, Slb->gasAperture_FCZLabel, iceIndx, patch );
    for( CellIterator it( aperX.getLowIndex(), aperX.getHighIndex() ); !it.done(); it++ ){
      aperX[*it] = faceAperture( 0, *it );
    }
    for( CellIterator it( aperY.getLowIndex(), aperY.getHighIndex() ); !it.done(); it++ ){
      aperY[*it] = faceAperture( 1, *it );
    }
    for( CellIterator it( aperZ.getLowIndex(), aperZ.getHighIndex() ); !it.done(); it++ ){
      aperZ[*it] = faceAperture( 2, *it );
    }

    //  centroid of each face's open part, minus the face centre
    auto planeFaceCentroid = [&]( const IntVector & c, int k, int side, double cen[3] ) -> double {
      const Vector nv = nrm[c];
      double a[3] = { nv.x(), nv.y(), nv.z() };
      const double d  = pln[c]  - a[k]*side*0.5*L[k];
      const double d2 = pln2[c] - a[k]*side*0.5*L[k];
      a[k] = 0.0;
      if( kind[c] == plane ){
        return faceOpenCentroid( a, L, k, d, cen );
      }
      //  between the two planes: the part below the upper minus the part below the lower
      double cen1[3], cen2[3];
      const double w1     = faceOpenCentroid( a, L, k, d,  cen1 );
      const double w2     = faceOpenCentroid( a, L, k, d2, cen2 );
      const double sign   = ( kind[c] == gapLayer ) ? 1.0 : -1.0;
      const double open   = ( kind[c] == gapLayer ) ? w2 - w1 : 1.0 - ( w2 - w1 );
      for( int i = 0; i < 3; i++ ){
        cen[i] = ( open > 1.0e-12 ) ? sign*( w2*cen2[i] - w1*cen1[i] )/open : 0.0;
      }
      return std::max( 0.0, open );
    };
    auto faceCentroid = [&]( int k, const IntVector & f ) -> Vector {
      const IntVector lc = f - unit[k];
      const IntVector hc = f;
      double cen[3] = { 0.0, 0.0, 0.0 };
      if( !active[k] ){
        const IntVector ic = ( lc[k] >= loI[k] && lc[k] < hiI[k] ) ? lc : hc;
        if( havePlane( ic ) ){
          planeFaceCentroid( ic, k, ( ic == lc ) ? 1 : -1, cen );
        }
        return Vector( cen[0], cen[1], cen[2] );
      }
      double wSum = 0.0, acc[3] = { 0.0, 0.0, 0.0 };
      if( havePlane( lc ) ){
        const double w = planeFaceCentroid( lc, k,  1, cen );
        for( int i = 0; i < 3; i++ ){ acc[i] += w*cen[i]; }
        wSum += w;
      }
      if( havePlane( hc ) ){
        const double w = planeFaceCentroid( hc, k, -1, cen );
        for( int i = 0; i < 3; i++ ){ acc[i] += w*cen[i]; }
        wSum += w;
      }
      if( !( wSum > 0.0 ) ){
        return Vector( 0.0, 0.0, 0.0 );
      }
      return Vector( acc[0]/wSum, acc[1]/wSum, acc[2]/wSum );
    };
    SFCXVariable<Vector> cenX;
    SFCYVariable<Vector> cenY;
    SFCZVariable<Vector> cenZ;
    new_dw->allocateAndPut( cenX, Slb->gasFaceCentroid_FCXLabel, iceIndx, patch );
    new_dw->allocateAndPut( cenY, Slb->gasFaceCentroid_FCYLabel, iceIndx, patch );
    new_dw->allocateAndPut( cenZ, Slb->gasFaceCentroid_FCZLabel, iceIndx, patch );
    for( CellIterator it( cenX.getLowIndex(), cenX.getHighIndex() ); !it.done(); it++ ){
      const double a = aperX[*it];
      cenX[*it] = ( a > 0.0 && a < 1.0 ) ? faceCentroid( 0, *it ) : Vector( 0.0, 0.0, 0.0 );
    }
    for( CellIterator it( cenY.getLowIndex(), cenY.getHighIndex() ); !it.done(); it++ ){
      const double a = aperY[*it];
      cenY[*it] = ( a > 0.0 && a < 1.0 ) ? faceCentroid( 1, *it ) : Vector( 0.0, 0.0, 0.0 );
    }
    for( CellIterator it( cenZ.getLowIndex(), cenZ.getHighIndex() ); !it.done(); it++ ){
      const double a = aperZ[*it];
      cenZ[*it] = ( a > 0.0 && a < 1.0 ) ? faceCentroid( 2, *it ) : Vector( 0.0, 0.0, 0.0 );
    }

    //__________________________________
    //  surface piece, plane and centroids of each cell
    CCVariable<Vector> surfAreaN, gasCentroid, solidCentroid;
    CCVariable<double> surfPlane;
    new_dw->allocateAndPut( surfAreaN,     Slb->surfaceAreaN_CCLabel,  iceIndx, patch );
    new_dw->allocateAndPut( surfPlane,     Slb->surfacePlane_CCLabel,  iceIndx, patch );
    new_dw->allocateAndPut( gasCentroid,   Slb->gasCentroid_CCLabel,   iceIndx, patch );
    new_dw->allocateAndPut( solidCentroid, Slb->solidCentroid_CCLabel, iceIndx, patch );
    surfAreaN.initialize( Vector( 0.0, 0.0, 0.0 ) );
    surfPlane.initialize( 0.0 );
    gasCentroid.initialize( Vector( 0.0, 0.0, 0.0 ) );
    solidCentroid.initialize( Vector( 0.0, 0.0, 0.0 ) );

    const double tinyA = 1.0e-9*std::min( faceA[0], std::min( faceA[1], faceA[2] ) );
    const int    nSmp  = ( active[0] + active[1] + active[2] >= 3 ) ? 16 : 32;
    for( CellIterator it = patch->getExtraCellIterator(); !it.done(); it++ ){
      const IntVector c = *it;
      Vector aN( 0.0, 0.0, 0.0 );
      for( int k = 0; k < 3; k++ ){
        aN[k] = faceA[k]*( faceAperture( k, c ) - faceAperture( k, c + unit[k] ) );
      }
      const double aLen = aN.length();
      if( !( aLen > tinyA ) ){
        continue;
      }
      surfAreaN[c] = aN;
      const double n[3] = { aN.x()/aLen, aN.y()/aLen, aN.z()/aLen };
      const double sc = sAt( c );
      if( !( sc > 0.0 && sc < 1.0 ) ){
        //  no plane: the cell's extreme projection on the gas side
        double R = 0.0;
        for( int k = 0; k < 3; k++ ){
          R += 0.5*std::fabs( n[k] )*L[k];
        }
        surfPlane[c] = ( sc >= 1.0 ) ? -R : R;
        continue;
      }
      const double cc = plicOffset( n, L, 1.0 - sc );
      surfPlane[c] = cc;
      //  centroids of the two sides of the plane, sampled
      Vector sumG( 0.0, 0.0, 0.0 ), sumS( 0.0, 0.0, 0.0 );
      int nG = 0, nS = 0;
      const int ka = active[0] ? nSmp : 1;
      const int kb = active[1] ? nSmp : 1;
      const int kc = active[2] ? nSmp : 1;
      for( int a = 0; a < ka; a++ ){
        for( int b = 0; b < kb; b++ ){
          for( int e = 0; e < kc; e++ ){
            const Vector off( ( (a + 0.5)/ka - 0.5 )*L[0], ( (b + 0.5)/kb - 0.5 )*L[1], ( (e + 0.5)/kc - 0.5 )*L[2] );
            if( n[0]*off.x() + n[1]*off.y() + n[2]*off.z() < cc ){
              sumG += off;
              nG++;
            } else {
              sumS += off;
              nS++;
            }
          }
        }
      }
      if( nG > 0 ){
        gasCentroid[c] = sumG/(double)nG;
      }
      if( nS > 0 ){
        solidCentroid[c] = sumS/(double)nS;
      }
    }
  }  // patches
}

//______________________________________________________________________
//  Sub-graph: the solid fraction is fixed at its time-n value
void FSPICE::schedulePitchCopySolidVolFracP( SchedulerP        & sched,
                                              const PatchSet    * patches,
                                              const MaterialSet * ice_matls )
{
  printSchedule(patches, cout_doing, "FSPICE::schedulePitchCopySolidVolFracP");

  Task* t = scinew Task("FSPICE::pitchCopySolidVolFracP",
                        this, &FSPICE::pitchCopySolidVolFracP);

  t->requiresVar( Task::ParentNewDW, Slb->solidVolFracP_CCLabel,  Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->solidInteriorP_CCLabel, Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->heldGas_CCLabel,        Ghost::None, 0 );
  if( d_spice->cutRedistributeOn() ){
    t->requiresVar( Task::ParentNewDW, Slb->solidVolFracNext_CCLabel, Ghost::None, 0 );
    t->computesVar( Slb->solidVolFracNext_CCLabel );
  }
  t->requiresVar( Task::ParentNewDW, Slb->gasAperture_FCXLabel,   Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->gasAperture_FCYLabel,   Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->gasAperture_FCZLabel,   Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->gasFaceCentroid_FCXLabel, Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->gasFaceCentroid_FCYLabel, Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->gasFaceCentroid_FCZLabel, Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->surfaceAreaN_CCLabel,   Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->surfacePlane_CCLabel,   Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->gasCentroid_CCLabel,    Ghost::None, 0 );
  t->requiresVar( Task::ParentNewDW, Slb->solidCentroid_CCLabel,  Ghost::None, 0 );
  t->computesVar( Slb->solidVolFracP_CCLabel );
  t->computesVar( Slb->solidInteriorP_CCLabel );
  t->computesVar( Slb->heldGas_CCLabel );
  t->computesVar( Slb->gasAperture_FCXLabel );
  t->computesVar( Slb->gasAperture_FCYLabel );
  t->computesVar( Slb->gasAperture_FCZLabel );
  t->computesVar( Slb->gasFaceCentroid_FCXLabel );
  t->computesVar( Slb->gasFaceCentroid_FCYLabel );
  t->computesVar( Slb->gasFaceCentroid_FCZLabel );
  t->computesVar( Slb->surfaceAreaN_CCLabel );
  t->computesVar( Slb->surfacePlane_CCLabel );
  t->computesVar( Slb->gasCentroid_CCLabel );
  t->computesVar( Slb->solidCentroid_CCLabel );

  sched->addTask(t, patches, ice_matls);
}

//______________________________________________________________________
//
void FSPICE::pitchCopySolidVolFracP( const ProcessorGroup *,
                                      const PatchSubset    * patches,
                                      const MaterialSubset * matls,
                                      DataWarehouse        *,
                                      DataWarehouse        * new_dw )
{
  DataWarehouse* pNewDW = new_dw->getOtherDataWarehouse(Task::ParentNewDW);

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    for(int m=0;m<matls->size();m++){
      const int indx = matls->get(m);
      const VarLabel* labels[5] = { Slb->solidVolFracP_CCLabel, Slb->solidInteriorP_CCLabel,
                                    Slb->surfacePlane_CCLabel, Slb->heldGas_CCLabel,
                                    Slb->solidVolFracNext_CCLabel };
      const int nLabels = d_spice->cutRedistributeOn() ? 5 : 4;
      for( int l = 0; l < nLabels; l++ ){
        constCCVariable<double> src;
        CCVariable<double>      dst;
        pNewDW->get( src, labels[l], indx, patch, Ghost::None, 0 );
        new_dw->allocateAndPut( dst, labels[l], indx, patch );
        dst.copyData( src );
      }
      constSFCXVariable<double> ax;  SFCXVariable<double> axN;
      constSFCYVariable<double> ay;  SFCYVariable<double> ayN;
      constSFCZVariable<double> az;  SFCZVariable<double> azN;
      pNewDW->get( ax, Slb->gasAperture_FCXLabel, indx, patch, Ghost::None, 0 );
      pNewDW->get( ay, Slb->gasAperture_FCYLabel, indx, patch, Ghost::None, 0 );
      pNewDW->get( az, Slb->gasAperture_FCZLabel, indx, patch, Ghost::None, 0 );
      new_dw->allocateAndPut( axN, Slb->gasAperture_FCXLabel, indx, patch );
      new_dw->allocateAndPut( ayN, Slb->gasAperture_FCYLabel, indx, patch );
      new_dw->allocateAndPut( azN, Slb->gasAperture_FCZLabel, indx, patch );
      axN.copyData( ax );
      ayN.copyData( ay );
      azN.copyData( az );
      constSFCXVariable<Vector> cx;  SFCXVariable<Vector> cxN;
      constSFCYVariable<Vector> cy;  SFCYVariable<Vector> cyN;
      constSFCZVariable<Vector> cz;  SFCZVariable<Vector> czN;
      pNewDW->get( cx, Slb->gasFaceCentroid_FCXLabel, indx, patch, Ghost::None, 0 );
      pNewDW->get( cy, Slb->gasFaceCentroid_FCYLabel, indx, patch, Ghost::None, 0 );
      pNewDW->get( cz, Slb->gasFaceCentroid_FCZLabel, indx, patch, Ghost::None, 0 );
      new_dw->allocateAndPut( cxN, Slb->gasFaceCentroid_FCXLabel, indx, patch );
      new_dw->allocateAndPut( cyN, Slb->gasFaceCentroid_FCYLabel, indx, patch );
      new_dw->allocateAndPut( czN, Slb->gasFaceCentroid_FCZLabel, indx, patch );
      cxN.copyData( cx );
      cyN.copyData( cy );
      czN.copyData( cz );
      const VarLabel* vLabels[3] = { Slb->surfaceAreaN_CCLabel, Slb->gasCentroid_CCLabel,
                                     Slb->solidCentroid_CCLabel };
      for( int l = 0; l < 3; l++ ){
        constCCVariable<Vector> src;
        CCVariable<Vector>      dst;
        pNewDW->get( src, vLabels[l], indx, patch, Ghost::None, 0 );
        new_dw->allocateAndPut( dst, vLabels[l], indx, patch );
        dst.copyData( src );
      }
    }
  }
}

//______________________________________________________________________
//
void FSPICE::scheduleGasChainForPitch( SchedulerP   & sched,
                                        const LevelP & level )
{
  const MaterialSet* ice_matls = m_materialManager->allMaterials( "ICE" );
  const MaterialSet* mpm_matls = m_materialManager->allMaterials( "MPM" );
  const MaterialSet* all_matls = m_materialManager->allMaterials();
  MaterialSubset* press_matl   = d_ice->d_press_matl;

  const MaterialSubset* ice_mss = ice_matls->getUnion();
  const MaterialSubset* mpm_mss = mpm_matls->getUnion();

  const PatchSet* ice_patches = level->eachPatch();

  schedulePitchCopyFrozenSolid(              sched, ice_patches, mpm_matls);

  schedulePitchCopySolidVolFracP(            sched, ice_patches, ice_matls);

  d_ice->scheduleComputeThermoTransportProperties(sched, level,  ice_matls);

  scheduleComputePressure(                    sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  press_matl,
                                                                  all_matls);

  d_spice->scheduleComputeCentralWeights(       sched, ice_patches, ice_matls);

  d_ice->scheduleComputeTempFC(               sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  all_matls);
  // model sources from the first pass
  d_spice->schedulePitchCopyModelSources(      sched, level,       all_matls);

  d_ice->scheduleUpdateVolumeFraction(        sched, level,       press_matl,
                                                                  all_matls);

  d_spice->scheduleCutWallPlanes( sched, ice_patches, ice_mss, mpm_mss, all_matls );      // planes for the wall fit

  d_spice->scheduleComputeVel_FC(               sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  press_matl,
                                                                  all_matls);

  // no sched_PreExchangeTasks: it needs MPM nodal data

  d_ice->d_exchModel->sched_AddExch_VelFC(    sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  all_matls,
                                                                  d_ice->d_BC_globalVars,
                                                                  false);

  d_spice->scheduleComputeCentralFluxes(        sched, ice_patches, ice_matls);

  d_spice->scheduleComputeDelPressAndUpdatePressCC(
                                              sched, ice_patches, press_matl,
                                                                  ice_mss,
                                                                  mpm_mss,
                                                                  all_matls);

  d_spice->scheduleComputePressFC(              sched, ice_patches, press_matl,
                                                                  all_matls);

  d_ice->scheduleVelTau_CC(                   sched, ice_patches, ice_matls);

  d_spice->scheduleViscousShearStress(        sched, ice_patches, ice_matls);

  d_spice->scheduleAccumulateMomentumSourceSinks(
                                              sched, ice_patches, press_matl,
                                                                  ice_mss,
                                                                  mpm_mss,
                                                                  all_matls);

  d_spice->scheduleAccumulateEnergySourceSinks( sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  press_matl,
                                                                  all_matls);

  d_ice->scheduleComputeLagrangianValues(     sched, ice_patches, ice_matls);

  d_ice->scheduleComputeLagrangian_Transported_Vars(
                                              sched, ice_patches, ice_matls);

  d_ice->d_exchModel->sched_AddExch_Vel_Temp_CC(
                                              sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  all_matls,
                                                                  d_ice->d_BC_globalVars);

  d_spice->scheduleComputeLagrangianSpecificVolume(
                                              sched, ice_patches, ice_mss,
                                                                  mpm_mss,
                                                                  press_matl,
                                                                  all_matls);

  d_spice->scheduleAdvectAndAdvanceInTime(      sched, ice_patches, ice_mss,
                                                                  ice_matls);
  d_spice->scheduleRedistributeCutCells(        sched, ice_patches, ice_mss, mpm_mss, ice_matls);
}


//______________________________________________________________________
//  Purpose:  If needed update the labels and materialSubsets that are passed
//             to Relocate and schedule particle relocate
void
FSPICE::scheduleParticleRelocation( SchedulerP        & sched,
                                    const LevelP      & level,
                                    const MaterialSet * mpm_matls)
{
  //__________________________________
  //  Unmodified labels and matls subset
  std::vector<std::vector<const VarLabel* > > old_labels;
  std::vector<std::vector<const VarLabel* > > new_labels;

  old_labels = d_mpm->d_particleState_preReloc;
  new_labels = d_mpm->d_particleState;

  const MaterialSubset*  old_mss = mpm_matls->getSubset(0);
  MaterialSubset*        new_mss = scinew MaterialSubset();
  new_mss->addReference();

  new_mss->addSubset( old_mss );

  //__________________________________
  // Update VarLabels and matl Subsets
  if(d_ice->d_models.size() ){
    for(vector<ModelInterface*>::iterator m_iter  = d_ice->d_models.begin();
                                          m_iter != d_ice->d_models.end(); m_iter++){
      ParticleModel* pModel = dynamic_cast<ParticleModel*>( *m_iter );
      if( pModel ) {
        old_labels.push_back( pModel->d_oldLabels );
        new_labels.push_back( pModel->d_newLabels );
        new_mss->addSubset(   pModel->d_matl_mss );
      }
    }
  }

  //__________________________________
  //  create a new material set containing the
  //  the updated matlSubset.
  MaterialSet* newMatlSet = scinew MaterialSet();
  newMatlSet->addSubset( new_mss );
  newMatlSet->addReference();

  sched->scheduleParticleRelocation(level,
                                    Mlb->pXLabel_preReloc,
                                    old_labels,
                                    Mlb->pXLabel,
                                    new_labels,
                                    Mlb->pParticleIDLabel,
                                    newMatlSet );

  if(newMatlSet && newMatlSet->removeReference()) {
    delete newMatlSet;
  }

}

/* _____________________________________________________________________
FSPICE::scheduleFinalizeTimestep--
This task called at the very bottom of the timestep,
after scheduleTimeAdvance and the scheduleCoarsen.

This is scheduled on every level.
_____________________________________________________________________*/
void
FSPICE::scheduleFinalizeTimestep( const LevelP& level, SchedulerP& sched)
{
  if( d_gasOnly ){
    d_spice->scheduleFinalizeTimestep( level, sched );
    return;
  }

  cout_doing << "----------------------------"<<endl;
  cout_doing << d_myworld->myRank() << " FSPICE::scheduleFinalizeTimestep\t\t\t\tL-" <<level->getIndex()<< endl;

  const PatchSet* patches = level->eachPatch();
  const MaterialSet* ice_matls = m_materialManager->allMaterials( "ICE" );
  const MaterialSet* all_matls = m_materialManager->allMaterials();
  const MaterialSet* mpm_matls = m_materialManager->allMaterials( "MPM" );
  const MaterialSubset* ice_mss = ice_matls->getUnion();

  // subset used by the MPM reduction variables
  MaterialSubset* reduction_mss = m_materialManager->createReductionSubset( "MPM" );

  //__________________________________
  //
  d_ice->scheduleConservedtoPrimitive_Vars(sched, patches,ice_mss,
                                                          ice_matls,
                                                          "finalizeTimestep");

  d_ice->scheduleTestConservation(        sched, patches, ice_mss,
                                                          all_matls);

  if(d_analysisModules.size() != 0){
    vector<AnalysisModule*>::iterator iter;
    for( iter  = d_analysisModules.begin();
         iter != d_analysisModules.end(); iter++){
      AnalysisModule* am = *iter;
      am->scheduleDoAnalysis_preReloc( sched, level);
    }
  }

  // only do on finest level until we get AMR MPM
  if (level->getIndex() == level->getGrid()->numLevels()-1) {
  
    FSPICE::scheduleParticleRelocation( sched, level,mpm_matls);
    
    d_mpm->scheduleConservedQtys( sched, patches, mpm_matls,
                                                  reduction_mss );
  }

  //__________________________________
  //  on the fly analysis
  if(d_analysisModules.size() != 0){
    vector<AnalysisModule*>::iterator iter;
    for( iter  = d_analysisModules.begin();
         iter != d_analysisModules.end(); iter++){
      AnalysisModule* am = *iter;
      am->scheduleDoAnalysis( sched, level);
    }
  }
  if (reduction_mss->removeReference()){
    delete reduction_mss;
  }
  cout_doing << "---------------------------------------------------------"<<endl;
}

//______________________________________________________________________
//

//______________________________________________________________________
//
void FSPICE::scheduleInterpolatePressCCToPressNC(SchedulerP& sched,
                                           const PatchSet* patches,
                                           const MaterialSubset* press_matl,
                                           const MaterialSet* matls)
{
  const Level* level = getLevel(patches);
  int L_indx = level->getIndex();
  if(!d_mpm->flags->doMPMOnLevel(L_indx,level->getGrid()->numLevels()))
    return;

  printSchedule(patches,cout_doing, "FSPICE::scheduleInterpolatePressCCToPressNC");

  Task* t=scinew Task("FSPICE::interpolatePressCCToPressNC",
                    this, &FSPICE::interpolatePressCCToPressNC);

  Ghost::GhostType  gac = Ghost::AroundCells;
  t->requiresVar(Task::NewDW,Ilb->press_CCLabel, press_matl, gac, 1);
  t->computesVar(MIlb->press_NCLabel, press_matl);

  sched->addTask(t, patches, matls);
}

//______________________________________________________________________
//
void FSPICE::scheduleInterpolatePAndGradP(SchedulerP& sched,
                                     const PatchSet* patches,
                                     const MaterialSubset* press_matl,
                                     const MaterialSubset* /*one_matl*/,
                                     const MaterialSubset* mpm_matl,
                                     const MaterialSet* all_matls)
{
  if(!d_mpm->flags->doMPMOnLevel(getLevel(patches)->getIndex(),
                                 getLevel(patches)->getGrid()->numLevels()))
    return;

  printSchedule(patches,cout_doing,"FSPICE::scheduleInterpolatePAndGradP");

  Task* t=scinew Task("FSPICE::interpolatePAndGradP",
                      this, &FSPICE::interpolatePAndGradP);
  Ghost::GhostType  gac = Ghost::AroundCells;

  t->requiresVar(Task::NewDW, MIlb->press_NCLabel,       press_matl,gac, NGN);
  t->requiresVar(Task::NewDW, MIlb->cMassLabel,          mpm_matl,  gac, 1);
  t->requiresVar(Task::OldDW, Mlb->pXLabel,              mpm_matl,  Ghost::None);
  t->requiresVar(Task::NewDW, Mlb->pCurSizeLabel,        mpm_matl,  Ghost::None);

  t->computesVar(Mlb->pPressureLabel,   mpm_matl);
  sched->addTask(t, patches, all_matls);
}



//______________________________________________________________________
//
void FSPICE::scheduleInterpolateNCToCC_0(SchedulerP& sched,
                                    const PatchSet* patches,
                                    const MaterialSubset* one_matl,
                                    const MaterialSet* mpm_matls)
{
  if(d_mpm->flags->doMPMOnLevel(getLevel(patches)->getIndex(),
                                getLevel(patches)->getGrid()->numLevels())){

    printSchedule(patches,cout_doing, "FSPICE::scheduleInterpolateNCToCC_0");

    /* interpolateNCToCC */
    Task* t=scinew Task("FSPICE::interpolateNCToCC_0",
                        this, &FSPICE::interpolateNCToCC_0);
    const MaterialSubset* mss = mpm_matls->getUnion();
    t->requiresVar(Task::NewDW, Mlb->gMassLabel,       Ghost::AroundCells, 1);
    t->requiresVar(Task::NewDW, Mlb->gVelocityBCLabel, Ghost::AroundCells, 1);
    t->requiresVar(Task::NewDW, Mlb->gTemperatureLabel,Ghost::AroundCells, 1);
    t->requiresVar(Task::NewDW, Mlb->gSp_volLabel,     Ghost::AroundCells, 1);
    t->requiresVar(Task::OldDW, Mlb->NC_CCweightLabel,one_matl,
                                                    Ghost::AroundCells, 1);
    t->requiresVar(Task::OldDW, Ilb->sp_vol_CCLabel,   Ghost::None, 0);
    t->requiresVar(Task::OldDW, MIlb->temp_CCLabel,    Ghost::None, 0);
    // solid volume fraction from the particles
    const MaterialSubset* ice_mss = m_materialManager->allMaterials("ICE")->getUnion();
    t->requiresVar(Task::NewDW, Slb->solidVolFracP_CCLabel, ice_mss, Task::OutOfDomain, Ghost::None, 0);

    t->requiresVar(Task::OldDW, Ilb->timeStepLabel);

    t->computesVar(MIlb->cMassLabel);
    t->computesVar(MIlb->vel_CCLabel);
    t->computesVar(MIlb->temp_CCLabel);
    t->computesVar(Ilb->sp_vol_CCLabel, mss);
    t->computesVar(Ilb->rho_CCLabel, mss);

    sched->addTask(t, patches, mpm_matls);
  }
}

//______________________________________________________________________
//

//______________________________________________________________________
//

//______________________________________________________________________
//  gVelocityStar with the grid velocity BCs applied, for the solid's CC momentum.
//  Without it the reaction at a constrained node is passed to the gas as momentum.
void FSPICE::scheduleComputeGridVelocityStarBC(SchedulerP& sched,
                                               const PatchSet* patches,
                                               const MaterialSet* mpm_matls)
{
  if(d_mpm->flags->doMPMOnLevel(getLevel(patches)->getIndex(),
                                getLevel(patches)->getGrid()->numLevels())){

    printSchedule(patches,cout_doing, "FSPICE::scheduleComputeGridVelocityStarBC");

    Task* t=scinew Task("FSPICE::computeGridVelocityStarBC",
                        this, &FSPICE::computeGridVelocityStarBC);

    t->requiresVar(Task::NewDW, Mlb->gVelocityStarLabel, Ghost::None, 0);
    t->computesVar(FSlb->gVelocityStarBCLabel);

    sched->addTask(t, patches, mpm_matls);
  }
}

//______________________________________________________________________
//
void FSPICE::computeGridVelocityStarBC(const ProcessorGroup*,
                                       const PatchSubset* patches,
                                       const MaterialSubset* ,
                                       DataWarehouse* ,
                                       DataWarehouse* new_dw)
{
  const string interpType = d_mpm->flags->d_interpolator_type;

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing computeGridVelocityStarBC");

    unsigned int numMatls = m_materialManager->getNumMatls( "MPM" );
    for(unsigned int m = 0; m < numMatls; m++){
      MPMMaterial* mpm_matl = (MPMMaterial*) m_materialManager->getMaterial( "MPM",  m );
      int indx = mpm_matl->getDWIndex();

      constNCVariable<Vector> gvelocityStar;
      NCVariable<Vector>      gvelocityStarBC;
      new_dw->get(gvelocityStar, Mlb->gVelocityStarLabel, indx, patch, Ghost::None, 0);
      new_dw->allocateAndPut(gvelocityStarBC, FSlb->gVelocityStarBCLabel, indx, patch);
      gvelocityStarBC.copyData(gvelocityStar);

      MPMBoundCond bc;
      bc.setBoundaryCondition(patch, indx, "Velocity",  gvelocityStarBC, interpType);
      bc.setBoundaryCondition(patch, indx, "Symmetric", gvelocityStarBC, interpType);
    }
  }
}

//______________________________________________________________________
//
void FSPICE::scheduleComputeLagrangianValuesMPM(SchedulerP& sched,
                                   const PatchSet* patches,
                                   const MaterialSubset* one_matl,
                                   const MaterialSet* mpm_matls)
{
  if(d_mpm->flags->doMPMOnLevel(getLevel(patches)->getIndex(),
                                getLevel(patches)->getGrid()->numLevels())){

    printSchedule(patches,cout_doing, "FSPICE::scheduleComputeLagrangianValuesMPM");

    Task* t=scinew Task("FSPICE::computeLagrangianValuesMPM",
                        this, &FSPICE::computeLagrangianValuesMPM);

    const MaterialSubset* mss = mpm_matls->getUnion();
    Ghost::GhostType  gac = Ghost::AroundCells;
    Ghost::GhostType  gn  = Ghost::None;
    //  gVelocityStar with the velocity BCs
    t->requiresVar(Task::NewDW, FSlb->gVelocityStarBCLabel, mss, gac,1);
    t->requiresVar(Task::NewDW, Mlb->gMassLabel,              gac,1);
    t->requiresVar(Task::NewDW, Mlb->gTemperatureStarLabel,   gac,1);
    t->requiresVar(Task::OldDW, Mlb->NC_CCweightLabel,       one_matl, gac,1);
    t->requiresVar(Task::NewDW, MIlb->cMassLabel,             gn);
    t->requiresVar(Task::NewDW, Ilb->int_eng_source_CCLabel,  gn);
    t->requiresVar(Task::NewDW, Ilb->mom_source_CCLabel,      gn);

    t->requiresVar(Task::NewDW, MIlb->temp_CCLabel,           gn);
    t->requiresVar(Task::NewDW, MIlb->vel_CCLabel,            gn);

    t->requiresVar(Task::OldDW, Ilb->timeStepLabel);

    if(d_ice->d_models.size() > 0){
      t->requiresVar(Task::NewDW, Ilb->modelMass_srcLabel,   gn);
      t->requiresVar(Task::NewDW, Ilb->modelMom_srcLabel,    gn);
      t->requiresVar(Task::NewDW, Ilb->modelEng_srcLabel,    gn);
    }

    t->computesVar( Ilb->mass_L_CCLabel);
    t->computesVar( Ilb->mom_L_CCLabel);
    t->computesVar( Ilb->int_eng_L_CCLabel);

    sched->addTask(t, patches, mpm_matls);
  }
}


//______________________________________________________________________
//

//______________________________________________________________________
//
void FSPICE::scheduleComputeCCVelAndTempRates(SchedulerP& sched,
                                              const PatchSet* patches,
                                              const MaterialSet* mpm_matls)
{
  printSchedule(patches, cout_doing, "FSPICE::scheduleComputeCCVelAndTempRates");

  Task* t=scinew Task("FSPICE::computeCCVelAndTempRates",
                      this, &FSPICE::computeCCVelAndTempRates);

  Ghost::GhostType  gn = Ghost::None;

  t->requiresVar(Task::OldDW, Ilb->timeStepLabel);
  t->requiresVar(Task::OldDW, Ilb->delTLabel,getLevel(patches));
  t->requiresVar(Task::NewDW, Ilb->mass_L_CCLabel,         gn);
  t->requiresVar(Task::NewDW, Ilb->mom_L_CCLabel,          gn);
  t->requiresVar(Task::NewDW, Ilb->int_eng_L_CCLabel,      gn);
  t->requiresVar(Task::NewDW, Ilb->mom_L_ME_CCLabel,       gn);
  t->requiresVar(Task::NewDW, Ilb->eng_L_ME_CCLabel,       gn);
  t->requiresVar(Task::NewDW, Ilb->int_eng_source_CCLabel, gn);
  t->requiresVar(Task::NewDW, Ilb->mom_source_CCLabel,     gn);
  t->requiresVar(Task::OldDW, Mlb->heatRate_CCLabel,       gn);

  t->computesVar(Ilb->dTdt_CCLabel);
  t->computesVar(Ilb->dVdt_CCLabel);
  t->computesVar(Mlb->heatRate_CCLabel);

  sched->addTask(t, patches, mpm_matls);
}

//______________________________________________________________________
//

//______________________________________________________________________
//
void FSPICE::scheduleInterpolateCCToNC(SchedulerP& sched,
                                       const PatchSet* patches,
                                       const MaterialSet* mpm_matls)
{
  if(!d_mpm->flags->doMPMOnLevel(getLevel(patches)->getIndex(),
                                 getLevel(patches)->getGrid()->numLevels()))
    return;

  printSchedule(patches, cout_doing, "FSPICE::scheduleInterpolateCCToNC");

  Task* t=scinew Task("FSPICE::interpolateCCToNC",
                      this, &FSPICE::interpolateCCToNC);
  const MaterialSubset* mss = mpm_matls->getUnion();
  Ghost::GhostType  gan = Ghost::AroundNodes;
  Ghost::GhostType  gac = Ghost::AroundCells;

  t->requiresVar(Task::OldDW, Ilb->delTLabel,getLevel(patches));
  t->requiresVar(Task::NewDW, Ilb->dVdt_CCLabel,       gan,1);
  t->requiresVar(Task::NewDW, Ilb->dTdt_CCLabel,       gan,1);

  if(d_ice->d_models.size() > 0){
    t->requiresVar(Task::NewDW, MIlb->cMassLabel,       gac,1);
    t->requiresVar(Task::NewDW,Ilb->modelMass_srcLabel, gac,1);
  }

  t->modifiesVar(Mlb->gVelocityStarLabel, mss);
  t->modifiesVar(Mlb->gAccelerationLabel, mss);
  t->computesVar(Mlb->massBurnFractionLabel,mss);
  t->computesVar(Mlb->dTdt_NCLabel);

  sched->addTask(t, patches, mpm_matls);
}

/*_____________________________________________________________________
 Function~  FSPICE::scheduleComputePressure--
 Note:  Handles both Rate and Equilibration form of solution technique
_____________________________________________________________________*/
void FSPICE::scheduleComputePressure(SchedulerP& sched,
                                     const PatchSet* patches,
                                     const MaterialSubset* ice_matls,
                                     const MaterialSubset* mpm_matls,
                                     const MaterialSubset* press_matl,
                                     const MaterialSet* all_matls)
{
  Task* t = nullptr;

  printSchedule(patches, cout_doing,"FSPICE::scheduleComputeEquilibrationPressure");

  t = scinew Task("FSPICE::computeEquilibrationPressure",
            this, &FSPICE::computeEquilibrationPressure, press_matl);

  t->requiresVar(Task::OldDW, Ilb->timeStepLabel);
  t->requiresVar(Task::OldDW, Ilb->delTLabel,getLevel(patches));

                              // I C E
  Ghost::GhostType  gn  = Ghost::None;

  t->requiresVar(Task::OldDW,Ilb->temp_CCLabel,       ice_matls, Ghost::AroundCells, 1);
  t->requiresVar(Task::OldDW,Ilb->rho_CCLabel,        ice_matls, Ghost::AroundCells, 1);
  t->requiresVar(Task::OldDW,Ilb->sp_vol_CCLabel,     ice_matls, gn);
  t->requiresVar(Task::NewDW,Ilb->specific_heatLabel, ice_matls, gn);
  t->requiresVar(Task::NewDW,Ilb->gammaLabel,         ice_matls, gn);

                              // M P M
  t->requiresVar(Task::NewDW,MIlb->temp_CCLabel,      mpm_matls, gn);
  t->requiresVar(Task::NewDW,Ilb->rho_CCLabel,        mpm_matls, gn);
  t->requiresVar(Task::NewDW,Ilb->sp_vol_CCLabel,     mpm_matls, gn);

  t->requiresVar(Task::OldDW,Ilb->press_CCLabel,      press_matl, Ghost::AroundCells, 1);

  // for the enclosed trace gas test, upwind transport only
  if( !d_spice->d_ktInterfaceDA ){
    t->requiresVar(Task::OldDW,Ilb->vol_frac_CCLabel,   ice_matls,  Ghost::AroundCells, 1);
  }

  t->requiresVar(Task::NewDW,Slb->solidVolFracP_CCLabel,  ice_matls, Ghost::AroundCells, 1);
  t->requiresVar(Task::NewDW,Slb->heldGas_CCLabel,        ice_matls, Ghost::AroundCells, 1);

  // cells covered by the particles
  if( d_spice->d_ktInterfaceDA ){
    t->requiresVar(Task::NewDW,Slb->solidInteriorP_CCLabel, ice_matls, gn);
  }


  computesRequires_CustomBCs(t, TaskName::EqPress, Ilb, ice_matls,
                            d_ice->d_BC_globalVars);

                              //  A L L _ M A T L S
  t->computesVar(Ilb->f_theta_CCLabel);
  t->computesVar(Ilb->compressibilityLabel, ice_matls);
  t->computesVar(Ilb->compressibilityLabel, mpm_matls);

  t->computesVar(Ilb->speedSound_CCLabel);
  t->computesVar(Ilb->vol_frac_CCLabel);
  t->computesVar(Ilb->sumKappaLabel,       press_matl);
  t->computesVar(Ilb->TMV_CCLabel,         press_matl);
  t->computesVar(Ilb->press_equil_CCLabel, press_matl);
  t->computesVar(Ilb->sum_imp_delPLabel,   press_matl);  // needed by implicit ICE
  t->computesVar(Ilb->eq_press_itersLabel, press_matl);

  t->modifiesVar(Ilb->sp_vol_CCLabel,      mpm_matls);
  t->computesVar(Ilb->sp_vol_CCLabel,      ice_matls);
  t->computesVar(Ilb->rho_CCLabel,         ice_matls);

  sched->addTask(t, patches, all_matls);
}

void FSPICE::scheduleSwitchTest(const LevelP& level, SchedulerP& sched)
{
  if (d_switchCriteria) {
    d_switchCriteria->scheduleSwitchTest(level,sched);
  }
}

//______________________________________________________________________
//       A C T U A L   S T E P S :
//______________________________________________________________________
void FSPICE::actuallyInitialize(const ProcessorGroup*,
                            const PatchSubset* patches,
                            const MaterialSubset* ,
                            DataWarehouse*,
                            DataWarehouse* new_dw)
{
  timeStep_vartype timeStep;
  new_dw->get(timeStep, VarLabel::find( timeStep_name) );

  bool isNotInitialTimeStep = (timeStep > 0);

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches, patch, cout_doing,"Doing actuallyInitialize ");
    //__________________________________
    //output material indices
    if(patch->getID() == 0){
      cout << "Materials Indicies:   MPM ["<< *(m_materialManager->allMaterials( "MPM" ))  << "] "
           << "ICE["<< *(m_materialManager->allMaterials( "ICE" )) << "]" << endl;

      cout << "Material Names:";
      unsigned int numAllMatls = m_materialManager->getNumMatls();
      for (unsigned int m = 0; m < numAllMatls; m++) {
        Material* matl = m_materialManager->getMaterial( m );
        cout <<" " << matl->getDWIndex() << ") " << matl->getName();
      }
      cout << "\n";
    }

    // Sum variable for testing that the volume fractions sum to 1
    CCVariable<double> vol_frac_sum;
    new_dw->allocateTemporary(vol_frac_sum, patch);
    vol_frac_sum.initialize(0.0);

    //__________________________________
    //  Initialize CCVaribles for MPM Materials
    //  Even if mass = 0 in a cell you still need
    //  CC Variables defined.
    double junk=-9, tmp;
    unsigned int numMPM_matls = m_materialManager->getNumMatls( "MPM" );
    double p_ref = d_ice->getRefPress();
    for (unsigned int m = 0; m < numMPM_matls; m++ ) {
      CCVariable<double> rho_micro, sp_vol_CC, rho_CC, Temp_CC, speedSound, vol_frac_CC;
      CCVariable<Vector> vel_CC;
      MPMMaterial* mpm_matl = (MPMMaterial*) m_materialManager->getMaterial( "MPM", m);
      int indx= mpm_matl->getDWIndex();
      new_dw->allocateTemporary(rho_micro, patch);
      // Allocate volume fraction for use in intializeCCVariables
      new_dw->allocateTemporary(vol_frac_CC,patch);
      new_dw->allocateAndPut(sp_vol_CC,   Ilb->sp_vol_CCLabel,    indx,patch);
      new_dw->allocateAndPut(rho_CC,      Ilb->rho_CCLabel,       indx,patch);
      new_dw->allocateAndPut(speedSound,  Ilb->speedSound_CCLabel,indx,patch);
      new_dw->allocateAndPut(Temp_CC,    MIlb->temp_CCLabel,      indx,patch);
      new_dw->allocateAndPut(vel_CC,     MIlb->vel_CCLabel,       indx,patch);


      CCVariable<double> heatFlux;
      new_dw->allocateAndPut(heatFlux, Mlb->heatRate_CCLabel,    indx, patch);
      heatFlux.initialize(0.0);

      mpm_matl->initializeCCVariables(rho_micro,   rho_CC,
                                      Temp_CC,     vel_CC,
                                      vol_frac_CC, patch);

      setBC(rho_CC,    "Density",      patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
      setBC(rho_micro, "Density",      patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
      setBC(Temp_CC,   "Temperature",  patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
      setBC(vel_CC,    "Velocity",     patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
      for (CellIterator iter = patch->getExtraCellIterator();
                                                        !iter.done();iter++){
        IntVector c = *iter;
        sp_vol_CC[c] = 1.0/rho_micro[c];

        mpm_matl->getConstitutiveModel()->
            computePressEOSCM(rho_micro[c],junk, p_ref, junk, tmp,mpm_matl,Temp_CC[c]);
        speedSound[c] = sqrt(tmp);

        // sum volume fraction
        vol_frac_sum[c] += vol_frac_CC[c];
      }

      //__________________________________
      //    B U L L E T   P R O O F I N G
      IntVector neg_cell;
      ostringstream warn;
      if( !areAllValuesPositive(rho_CC, neg_cell) ) {
        Point pt = patch->getCellPosition(neg_cell);
        warn<<"ERROR FSPICE::actuallyInitialize, mat "<<indx<< " cell "
            <<neg_cell << " position " << pt << " rho_CC is negative\n";
        throw ProblemSetupException(warn.str(), __FILE__, __LINE__ );
      }
      if( !areAllValuesPositive(Temp_CC, neg_cell) ) {
        Point pt = patch->getCellPosition(neg_cell);

        warn<<"ERROR FSPICE::actuallyInitialize, mat "<<indx<< " cell "
            <<neg_cell << " position " << pt << " Temp_CC is negative\n";
        throw ProblemSetupException(warn.str(), __FILE__, __LINE__ );
      }
      if( !areAllValuesPositive(sp_vol_CC, neg_cell) ) {
        Point pt = patch->getCellPosition(neg_cell);

        warn<<"ERROR FSPICE::actuallyInitialize, mat "<<indx<< " cell "
            <<neg_cell << " position " << pt << " sp_vol_CC is negative\n";
        throw ProblemSetupException(warn.str(), __FILE__, __LINE__ );
      }
      if( is_NanInf(speedSound, neg_cell) ) {
        Point pt = patch->getCellPosition(neg_cell);

        warn<<"ERROR FSPICE::actuallyInitialize, mat "<<indx<< " cell "
            <<neg_cell << " position " << pt << " speedSound is nan\n";
        warn << "speedSound = " << speedSound[neg_cell] << " sp_vol_CC = " << sp_vol_CC[neg_cell]
             << " rho_micro = " << rho_micro[neg_cell] << " Temp_CC = " << Temp_CC[neg_cell] << endl;
        throw ProblemSetupException(warn.str(), __FILE__, __LINE__ );
      }
    }  // num_MPM_matls loop

    //___________________________________
    //   B U L L E T  P R O O F I N G
    // Verify volume fractions sum to 1.0
    // Loop through ICE materials to get their contribution to volume fraction
    unsigned int numICE_matls = m_materialManager->getNumMatls( "ICE" );
    for (unsigned int m = 0; m < numICE_matls; m++ ) {
      constCCVariable<double> vol_frac;
      ICEMaterial* ice_matl = (ICEMaterial*) m_materialManager->getMaterial( "ICE", m);
      int indx= ice_matl->getDWIndex();

      // Get the Volume Fraction computed in ICE's actuallyInitialize(...)
      new_dw->get(vol_frac, Ilb->vol_frac_CCLabel, indx, patch, Ghost::None, 0);

      for (CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
        IntVector c = *iter;
        vol_frac_sum[c] += vol_frac[c];
      }
    }  // num_ICE_matls loop

    double errorThresholdTop    = 1.0e0 + 1.0e-10;
    double errorThresholdBottom = 1.0e0 - 1.0e-10;

    for (CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
      IntVector c = *iter;
      Point pt = patch->getCellPosition(c);

      if(!(vol_frac_sum[c] <= errorThresholdTop && vol_frac_sum[c] >= errorThresholdBottom)){\
        ostringstream warn;
        warn << "ERROR FSPICE::actuallyInitialize cell " << *iter << " position" << pt << "\n\n"
             << "volume fraction ("<< std::setprecision(13)<< vol_frac_sum[*iter] << ") does not sum to 1.0 +- 1e-10.\n"
             << "Verify that this region of the domain contains at least 1 geometry object.  If you're using the optional\n"
             << "'volumeFraction' tags verify that they're correctly specified.\n";
        throw ProblemSetupException(warn.str(), __FILE__, __LINE__ );
      }
    } // cell iterator for volume fraction
  } // Patch loop
}

//______________________________________________________________________
//  Tasks:  FSPICE::initCornerVolumes, FSPICE::initializeCutCellGas   (initialization only)
//  Refill the cut cells' gas to the room 1 - s at its initial micro density, so it starts
//  at the specified pressure.
//  There is no old DataWarehouse yet, so neighbor particles can't be required: each cell
//  stores what its particles give its 8 corner nodes, and the nodes sum the cells around them.
void FSPICE::scheduleInitializeCutCellGas( const LevelP & level,
                                           SchedulerP   & sched )
{
  printSchedule( level, cout_doing, "FSPICE::scheduleInitializeCutCellGas" );
  const MaterialSubset* ice_matls = m_materialManager->allMaterials( "ICE" )->getUnion();
  const MaterialSubset* mpm_matls = m_materialManager->allMaterials( "MPM" )->getUnion();

  Task* t = scinew Task( "FSPICE::initCornerVolumes", this, &FSPICE::initCornerVolumes );
  t->requiresVar( Task::NewDW, Mlb->pXLabel,      mpm_matls, Ghost::None );
  t->requiresVar( Task::NewDW, Mlb->pVolumeLabel, mpm_matls, Ghost::None );
  t->requiresVar( Task::NewDW, Mlb->pSizeLabel,   mpm_matls, Ghost::None );
  t->computesVar( Slb->initCornerVolume_CCLabel,  ice_matls );
  sched->addTask( t, level->eachPatch(), m_materialManager->allMaterials() );

  t = scinew Task( "FSPICE::initializeCutCellGas", this, &FSPICE::initializeCutCellGas );
  //  a node one layer beyond the patch needs cells up to 2 out
  t->requiresVar( Task::NewDW, Slb->initCornerVolume_CCLabel, ice_matls, Ghost::AroundCells, 2 );
  t->modifiesVar( Ilb->rho_CCLabel,      ice_matls );
  t->modifiesVar( Ilb->vol_frac_CCLabel, ice_matls );
  sched->addTask( t, level->eachPatch(), m_materialManager->allMaterials() );
}

void FSPICE::initCornerVolumes( const ProcessorGroup *,
                                const PatchSubset    * patches,
                                const MaterialSubset *,
                                DataWarehouse        *,
                                DataWarehouse        * new_dw )
{
  const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
  const unsigned int numMPM = m_materialManager->getNumMatls( "MPM" );

  for( int p = 0; p < patches->size(); p++ ){
    const Patch* patch = patches->get( p );
    printTask( patches, patch, cout_doing, "Doing FSPICE::initCornerVolumes" );
    const Level* level = patch->getLevel();

    CCVariable<Matrix3> corner;
    new_dw->allocateAndPut( corner, Slb->initCornerVolume_CCLabel, iceIndx, patch );
    corner.initialize( Matrix3( 0.0 ) );

    ParticleInterpolator* interpolator = d_mpm->flags->d_interpolator->clone( patch );
    std::vector<IntVector> ni( interpolator->size() );
    std::vector<double>    S( interpolator->size() );
    double lost = 0.0, total = 0.0;          // weight a particle gives nodes outside its cell
    for( unsigned int m = 0; m < numMPM; m++ ){
      const int indx = m_materialManager->getMaterial( "MPM", m )->getDWIndex();
      ParticleSubset* pset = new_dw->getParticleSubset( indx, patch );
      constParticleVariable<Point>   px;
      constParticleVariable<double>  pVolume;
      constParticleVariable<Matrix3> pSize;
      new_dw->get( px,      Mlb->pXLabel,      pset );
      new_dw->get( pVolume, Mlb->pVolumeLabel, pset );
      new_dw->get( pSize,   Mlb->pSizeLabel,   pset );
      for( ParticleSubset::iterator it = pset->begin(); it != pset->end(); it++ ){
        const particleIndex idx = *it;
        const IntVector c  = level->getCellIndex( px[idx] );
        const int       nn = interpolator->findCellAndWeights( px[idx], ni, S, pSize[idx] );
        for( int k = 0; k < nn; k++ ){
          const IntVector o = ni[k] - c;
          total += std::fabs( S[k] );
          if( o.x() < 0 || o.y() < 0 || o.z() < 0 || o.x() > 1 || o.y() > 1 || o.z() > 1 ||
              !patch->containsCell( c ) ){
            lost += std::fabs( S[k] );
            continue;
          }
          const int L = 4*o.x() + 2*o.y() + o.z();
          corner[c]( L/3, L%3 ) += pVolume[idx]*S[k];
        }
      }
    }
    delete interpolator;
    if( lost > 1.0e-12*std::max( total, 1.0 ) ){
      std::cout << "WARNING FSPICE::initCornerVolumes: particles weight nodes outside their cell "
                << "(fraction " << lost/total << " of the weight on patch " << patch->getID()
                << "); the t = 0 cut-cell gas fill misses it\n";
    }
  }
}

void FSPICE::initializeCutCellGas( const ProcessorGroup *,
                                   const PatchSubset    * patches,
                                   const MaterialSubset *,
                                   DataWarehouse        *,
                                   DataWarehouse        * new_dw )
{
  const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
  const unsigned int numICE = m_materialManager->getNumMatls( "ICE" );
  const double realGas = 10.0*1.0e-3;     // 10 traceVolFrac

  for( int p = 0; p < patches->size(); p++ ){
    const Patch* patch = patches->get( p );
    printTask( patches, patch, cout_doing, "Doing FSPICE::initializeCutCellGas" );

    constCCVariable<Matrix3> corner;
    new_dw->get( corner, Slb->initCornerVolume_CCLabel, iceIndx, patch, Ghost::AroundCells, 2 );
    const IntVector cLo = corner.getLowIndex();
    const IntVector cHi = corner.getHighIndex();

    //  particle volume at the patch's nodes and one layer beyond
    NCVariable<double> rNode;
    new_dw->allocateTemporary( rNode, patch, Ghost::AroundCells, 1 );
    rNode.initialize( 0.0 );
    for( NodeIterator it( rNode.getLowIndex(), rNode.getHighIndex() ); !it.done(); it++ ){
      const IntVector n = *it;
      for( int L = 0; L < 8; L++ ){
        const IntVector o( L/4, ( L/2 )%2, L%2 );
        const IntVector c = n - o;
        if( c.x() >= cLo.x() && c.y() >= cLo.y() && c.z() >= cLo.z() &&
            c.x() <  cHi.x() && c.y() <  cHi.y() && c.z() <  cHi.z() ){
          rNode[n] += corner[c]( L/3, L%3 );
        }
      }
    }

    CCVariable<double> solidFrac, interior;
    new_dw->allocateTemporary( solidFrac, patch );
    new_dw->allocateTemporary( interior,  patch );
    sharpSolidFraction( patch, rNode, solidFrac, interior );

    std::vector<CCVariable<double> > rho_CC( numICE ), vol_frac( numICE );
    for( unsigned int m = 0; m < numICE; m++ ){
      const int indx = m_materialManager->getMaterial( "ICE", m )->getDWIndex();
      new_dw->getModifiable( rho_CC[m],   Ilb->rho_CCLabel,      indx, patch );
      new_dw->getModifiable( vol_frac[m], Ilb->vol_frac_CCLabel, indx, patch );
    }
    for( CellIterator it = patch->getCellIterator(); !it.done(); it++ ){
      const IntVector c = *it;
      double gasVF = 0.0;
      for( unsigned int m = 0; m < numICE; m++ ){
        gasVF += vol_frac[m][c];
      }
      const double room = 1.0 - solidFrac[c];
      //  leave round-off mismatches alone, aligned walls stay bit-identical
      if( !( gasVF >= realGas ) || !( room >= realGas ) || std::fabs( room - gasVF ) <= 1.0e-9 ){
        continue;
      }
      const double scale = room/gasVF;
      for( unsigned int m = 0; m < numICE; m++ ){
        rho_CC[m][c]   *= scale;
        vol_frac[m][c] *= scale;
      }
    }
  }  // patches
}

//______________________________________________________________________
//
void FSPICE::interpolatePressCCToPressNC(const ProcessorGroup*,
                                    const PatchSubset* patches,
                                    const MaterialSubset* ,
                                    DataWarehouse*,
                                    DataWarehouse* new_dw)
{
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing interpolatePressCCToPressNC");

    constCCVariable<double> pressCC;
    NCVariable<double> pressNC;

    Ghost::GhostType  gac = Ghost::AroundCells;
    new_dw->get(pressCC, Ilb->press_CCLabel, 0, patch, gac, 1);
    new_dw->allocateAndPut(pressNC, MIlb->press_NCLabel, 0, patch);
    pressNC.initialize(0.0);

    IntVector cIdx[8];
    // Interpolate CC pressure to nodes
    for(NodeIterator iter = patch->getNodeIterator(); !iter.done(); iter++){
       patch->findCellsFromNode(*iter,cIdx);
      for (int in=0;in<8;in++){
        pressNC[*iter]  += .125*pressCC[cIdx[in]];
      }
    }

    // Apply grid boundary conditions to the pressure before storing the data
    string inter_type = d_mpm->flags->d_interpolator_type;
    MPMBoundCond bc;
    bc.setBoundaryCondition(patch,0,"Pressure",   pressNC,   inter_type);
  }
}

//______________________________________________________________________
//
void FSPICE::interpolatePAndGradP(const ProcessorGroup*,
                                  const PatchSubset* patches,
                                  const MaterialSubset* ,
                                  DataWarehouse* old_dw,
                                  DataWarehouse* new_dw)
{
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing interpolatePressureToParticles");

    ParticleInterpolator* interpolator = d_mpm->flags->d_interpolator->clone(patch);
    vector<IntVector> ni(interpolator->size());
    vector<double> S(interpolator->size());

    double p_ref = d_ice->getRefPress();
    constNCVariable<double>   pressNC;
    Ghost::GhostType  gac = Ghost::AroundCells;
    new_dw->get(pressNC, MIlb->press_NCLabel,  0, patch, gac, NGN);
    const IntVector nodeLow  = pressNC.getLowIndex();
    const IntVector nodeHigh = pressNC.getHighIndex() - IntVector( 1, 1, 1 );

    for(unsigned int m = 0; m < m_materialManager->getNumMatls( "MPM" ); m++){
      MPMMaterial* mpm_matl = (MPMMaterial*) m_materialManager->getMaterial( "MPM",  m );
      int indx = mpm_matl->getDWIndex();

      ParticleSubset* pset = old_dw->getParticleSubset(indx, patch);
      ParticleVariable<double> pPressure;
      constParticleVariable<Point> px;
      constParticleVariable<Matrix3> psize;
      constParticleVariable<Matrix3> deformationGradient;
      new_dw->get(psize,                Mlb->pCurSizeLabel,  pset);
      old_dw->get(px,                   Mlb->pXLabel,        pset);
      new_dw->allocateAndPut(pPressure, Mlb->pPressureLabel, pset);

     //__________________________________
     // Interpolate NC pressure to particles
      for(ParticleSubset::iterator iter = pset->begin();
         iter != pset->end(); iter++){
        particleIndex idx = *iter;
        double press = 0.;

        // Get the node indices that surround the cell
        int NN = interpolator->findCellAndWeights(px[idx], ni, S,psize[idx]);

        //  a corner of a stretched CPDI particle can be outside the domain: use the nearest node
        for (int k = 0; k < NN; k++) {
          const IntVector node = Min( Max( ni[k], nodeLow ), nodeHigh );
          press += pressNC[node] * S[k];
        }
        pPressure[idx] = press-p_ref;
      }
    }  // numMPMMatls
    delete interpolator;
  } //patches
}

//______________________________________________________________________
//
void FSPICE::interpolateNCToCC_0(const ProcessorGroup*,
                                 const PatchSubset* patches,
                                 const MaterialSubset* ,
                                 DataWarehouse* old_dw,
                                 DataWarehouse* new_dw)
{
  timeStep_vartype timeStep;
  old_dw->get(timeStep, VarLabel::find( timeStep_name) );

  bool isNotInitialTimeStep = (timeStep > 0);

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing interpolateNCToCC_0");

    unsigned int numMatls = m_materialManager->getNumMatls( "MPM" );
    Vector dx = patch->dCell();
    double cell_vol = dx.x()*dx.y()*dx.z();
    Ghost::GhostType  gac = Ghost::AroundCells;
    Ghost::GhostType  gn = Ghost::None;

    constNCVariable<double> NC_CCweight;
    old_dw->get(NC_CCweight, Mlb->NC_CCweightLabel,  0, patch, gac, 1);

    //__________________________________
    //  The solid's volume fraction comes from its particles, not from the node average.
    //  cMass, vel_CC, Temp_CC and sp_vol_CC stay node averages.
    const int iceIndx = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
    constCCVariable<double> solidFrac;
    new_dw->get( solidFrac, Slb->solidVolFracP_CCLabel, iceIndx, patch, Ghost::None, 0 );

    //  each MPM material's share of the solid
    std::vector< CCVariable<double> > nodeVolFrac( numMatls );
    CCVariable<double> nodeVolFracSum;
    new_dw->allocateTemporary( nodeVolFracSum, patch );
    nodeVolFracSum.initialize( 0.0 );
    {
      IntVector nodeIdx[8];
      for(unsigned int m = 0; m < numMatls; m++){
        const int indx = m_materialManager->getMaterial( "MPM", m )->getDWIndex();
        constNCVariable<double> gmass, gSp_vol;
        new_dw->get( gmass,   Mlb->gMassLabel,   indx, patch, gac, 1 );
        new_dw->get( gSp_vol, Mlb->gSp_volLabel, indx, patch, gac, 1 );
        new_dw->allocateTemporary( nodeVolFrac[m], patch );
        for(CellIterator iter = patch->getExtraCellIterator(); !iter.done(); iter++){
          const IntVector c = *iter;
          patch->findNodesFromCell( c, nodeIdx );
          double v = 0.0;
          for (int in = 0; in < 8; in++){
            v += NC_CCweight[nodeIdx[in]] * gmass[nodeIdx[in]] * gSp_vol[nodeIdx[in]];
          }
          nodeVolFrac[m][c]  = v/cell_vol;
          nodeVolFracSum[c] += v/cell_vol;
        }
      }
    }

    for(unsigned int m = 0; m < numMatls; m++){
      MPMMaterial* mpm_matl = (MPMMaterial*) m_materialManager->getMaterial( "MPM",  m );
      int indx = mpm_matl->getDWIndex();
      // Create arrays for the grid data
      constNCVariable<double> gmass, gtemperature, gSp_vol;
      constNCVariable<Vector> gvelocity;
      CCVariable<double> cmass,Temp_CC, sp_vol_CC, rho_CC;
      CCVariable<Vector> vel_CC;
      constCCVariable<double> Temp_CC_ice, sp_vol_CC_ice;

      new_dw->allocateAndPut(cmass,    MIlb->cMassLabel,     indx, patch);
      new_dw->allocateAndPut(vel_CC,   MIlb->vel_CCLabel,    indx, patch);
      new_dw->allocateAndPut(Temp_CC,  MIlb->temp_CCLabel,   indx, patch);
      new_dw->allocateAndPut(sp_vol_CC, Ilb->sp_vol_CCLabel, indx, patch);
      new_dw->allocateAndPut(rho_CC,    Ilb->rho_CCLabel,    indx, patch);

      double very_small_mass = d_TINY_RHO * cell_vol;
      cmass.initialize(very_small_mass);

      new_dw->get(gmass,        Mlb->gMassLabel,        indx, patch,gac, 1);
      new_dw->get(gvelocity,    Mlb->gVelocityBCLabel,  indx, patch,gac, 1);
      new_dw->get(gtemperature, Mlb->gTemperatureLabel, indx, patch,gac, 1);
      new_dw->get(gSp_vol,      Mlb->gSp_volLabel,      indx, patch,gac, 1);
      old_dw->get(sp_vol_CC_ice,Ilb->sp_vol_CCLabel,    indx, patch,gn, 0);
      old_dw->get(Temp_CC_ice,  MIlb->temp_CCLabel,     indx, patch,gn, 0);
      IntVector nodeIdx[8];

//      double sp_vol_orig = 1.0/(mpm_matl->getInitialDensity());

      //__________________________________
      //  compute CC Variables
      for(CellIterator iter =patch->getExtraCellIterator();!iter.done();iter++){
        IntVector c = *iter;
        patch->findNodesFromCell(*iter,nodeIdx);

        double Temp_CC_mpm = 0.0;
        double sp_vol_mpm = 0.0;
        Vector vel_CC_mpm  = Vector(0.0, 0.0, 0.0);

        for (int in=0;in<8;in++){
          double NC_CCw_mass = NC_CCweight[nodeIdx[in]] * gmass[nodeIdx[in]];
          cmass[c]    += NC_CCw_mass;
          sp_vol_mpm  += gSp_vol[nodeIdx[in]]      * NC_CCw_mass;
          vel_CC_mpm  += gvelocity[nodeIdx[in]]    * NC_CCw_mass;
          Temp_CC_mpm += gtemperature[nodeIdx[in]] * NC_CCw_mass;
        }
        double inv_cmass = 1.0/cmass[c];
        vel_CC_mpm  *= inv_cmass;
        Temp_CC_mpm *= inv_cmass;
        sp_vol_mpm  *= inv_cmass;

        //__________________________________
        // set *_CC = to either vel/Temp_CC_mpm or some safe values
        // depending upon if there is cmass.  You need
        // a well defined vel/temp_CC even if there isn't any mass
        // If you change this you must also change
        // FSPICE::computeLagrangianValuesMPM
        double one_or_zero = (cmass[c] - very_small_mass)/cmass[c];

//        Temp_CC[c]  =(1.0-one_or_zero)*999.        + one_or_zero*Temp_CC_mpm;
//        sp_vol_CC[c]=(1.0-one_or_zero)*sp_vol_orig + one_or_zero*sp_vol_mpm;

        Temp_CC[c]  =(1.0-one_or_zero)*Temp_CC_ice[c]  +one_or_zero*Temp_CC_mpm;
        sp_vol_CC[c]=(1.0-one_or_zero)*sp_vol_CC_ice[c]+one_or_zero*sp_vol_mpm;

        vel_CC[c]   =vel_CC_mpm;

        //  volume fraction from the particles
        const double share = ( nodeVolFracSum[c] > 0.0 ) ? nodeVolFrac[m][c]/nodeVolFracSum[c] : 0.0;
        const double theta = solidFrac[c]*share;
        rho_CC[c]   = std::max( theta/sp_vol_CC[c], very_small_mass/cell_vol );
      }

      //  Set BC's
      setBC(Temp_CC, "Temperature",patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
      setBC(rho_CC,  "Density",    patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
      setBC(vel_CC,  "Velocity",   patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
      //  Set if symmetric Boundary conditions
      setBC(cmass,    "set_if_sym_BC",patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
      setBC(sp_vol_CC,"set_if_sym_BC",patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);

      //---- B U L L E T   P R O O F I N G------
      // ignore BP if recompute time step has already been requested
      IntVector neg_cell;
      ostringstream warn;
      bool rts = new_dw->recomputeTimeStep();

      int L = getLevel(patches)->getIndex();
      if(d_testForNegTemps_mpm){
        if (!areAllValuesPositive(Temp_CC, neg_cell) && !rts) {
          warn <<"ERROR FSPICE:("<< L<<"):interpolateNCToCC_0, mat "<< indx
               <<" cell "
               << neg_cell << " Temp_CC " << Temp_CC[neg_cell] << "\n ";
          throw InvalidValue(warn.str(), __FILE__, __LINE__);
        }
      }
      if (!areAllValuesPositive(rho_CC, neg_cell) && !rts) {
        warn <<"ERROR FSPICE:("<< L<<"):interpolateNCToCC_0, mat "<< indx
             <<" cell " << neg_cell << " rho_CC " << rho_CC[neg_cell]<< "\n ";
        throw InvalidValue(warn.str(), __FILE__, __LINE__);
      }
      if (!areAllValuesPositive(sp_vol_CC, neg_cell) && !rts) {
        warn <<"ERROR FSPICE:("<< L<<"):interpolateNCToCC_0, mat "<< indx
             <<" cell "
             << neg_cell << " sp_vol_CC " << sp_vol_CC[neg_cell]<<"\n ";
        throw InvalidValue(warn.str(), __FILE__, __LINE__);
      }
    }
  }  //patches
}

//______________________________________________________________________
//
void FSPICE::computeLagrangianValuesMPM(const ProcessorGroup*,
                               const PatchSubset* patches,
                               const MaterialSubset* ,
                               DataWarehouse* old_dw,
                               DataWarehouse* new_dw)
{
  timeStep_vartype timeStep;
  old_dw->get(timeStep, VarLabel::find( timeStep_name) );

  bool isNotInitialTimeStep = (timeStep > 0);

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing computeLagrangianValuesMPM");

    unsigned int numMatls = m_materialManager->getNumMatls( "MPM" );
    Vector dx = patch->dCell();
    double cellVol = dx.x()*dx.y()*dx.z();
    double very_small_mass = d_TINY_RHO * cellVol;
    Ghost::GhostType  gn = Ghost::None;
    Ghost::GhostType  gac = Ghost::AroundCells;

    constNCVariable<double> NC_CCweight;
    old_dw->get(NC_CCweight,       Mlb->NC_CCweightLabel, 0,patch, gac, 1);
    for(unsigned int m = 0; m < numMatls; m++){
      MPMMaterial* mpm_matl = (MPMMaterial*) m_materialManager->getMaterial( "MPM",  m );
      int indx = mpm_matl->getDWIndex();

      // Create arrays for the grid data
      constNCVariable<double> gmass, gvolume,gtempstar;
      constNCVariable<Vector> gvelocity;
      CCVariable<Vector> cmomentum;
      CCVariable<double> int_eng_L, mass_L;
      constCCVariable<double> cmass, Temp_CC_sur, int_eng_src;
      constCCVariable<Vector> vel_CC_sur, mom_source;
      new_dw->get(gmass,       Mlb->gMassLabel,             indx,patch,gac,1);
      new_dw->get(gvelocity,   FSlb->gVelocityStarBCLabel,  indx,patch,gac,1);
      new_dw->get(gtempstar,   Mlb->gTemperatureStarLabel,  indx,patch,gac,1);
      new_dw->get(cmass,       MIlb->cMassLabel,            indx,patch,gn, 0);
      new_dw->get(Temp_CC_sur, MIlb->temp_CCLabel,          indx,patch,gn, 0);
      new_dw->get(vel_CC_sur,  MIlb->vel_CCLabel,           indx,patch,gn, 0);
      new_dw->get(mom_source,   Ilb->mom_source_CCLabel,    indx,patch,gn, 0);
      new_dw->get(int_eng_src,  Ilb->int_eng_source_CCLabel,indx,patch,gn, 0);

      new_dw->allocateAndPut(mass_L,    Ilb->mass_L_CCLabel,   indx,patch);
      new_dw->allocateAndPut(cmomentum, Ilb->mom_L_CCLabel,    indx,patch);
      new_dw->allocateAndPut(int_eng_L, Ilb->int_eng_L_CCLabel,indx,patch);

      cmomentum.initialize(Vector(0.0, 0.0, 0.0));
      int_eng_L.initialize(0.);
      mass_L.initialize(0.);
      double cv = mpm_matl->getSpecificHeat();

      IntVector nodeIdx[8];

      for(CellIterator iter = patch->getExtraCellIterator();!iter.done();
                                                          iter++){
        IntVector c = *iter;
        patch->findNodesFromCell(c,nodeIdx);
        double int_eng_L_mpm = 0.0;
        double int_eng_L_sur = cmass[c] * Temp_CC_sur[c] * cv;
        Vector cmomentum_mpm = Vector(0.0, 0.0, 0.0);
        Vector cmomentum_sur = vel_CC_sur[c] * cmass[c];

        for (int in=0;in<8;in++){
          double NC_CCw_mass = NC_CCweight[nodeIdx[in]] * gmass[nodeIdx[in]];
          cmomentum_mpm +=gvelocity[nodeIdx[in]]      * NC_CCw_mass;
          int_eng_L_mpm +=gtempstar[nodeIdx[in]] * cv * NC_CCw_mass;
        }
        int_eng_L_mpm += int_eng_src[c];
        if(!d_rigidMPM){
          cmomentum_mpm += mom_source[c];
        }
        //__________________________________
        // set cmomentum/int_eng_L to either
        // what's calculated from mpm or
        // the surrounding value.
        // If you change this you must also change FSPICE::interpolateNCToCC_0
        double one_or_zero = (cmass[c] - very_small_mass)/cmass[c];
        cmomentum[c] = (1.0 - one_or_zero)* cmomentum_sur +
                              one_or_zero * cmomentum_mpm;
        int_eng_L[c] = (1.0 - one_or_zero)* int_eng_L_sur +
                              one_or_zero * int_eng_L_mpm;
      }
      //__________________________________
      //  NO REACTION
      if(d_ice->d_models.size() == 0)  {
        for(CellIterator iter = patch->getExtraCellIterator();!iter.done();
                                                    iter++){
         IntVector c = *iter;
         mass_L[c]    = cmass[c];
        }
      }
      //__________________________________
      //   M O D E L   B A S E D   E X C H A N G E
      // The reaction can't completely eliminate
      //  all the mass, momentum and internal E.
      // If it does then we'll get erroneous vel,
      // and temps in CCMomExchange.  If the mass
      // goes to min_mass then cmomentum and int_eng_L
      // need to be scaled by min_mass to avoid inf temp and vel_CC
      // in
      if(d_ice->d_models.size() > 0){
        constCCVariable<double> modelMass_src;
        constCCVariable<double> modelEng_src;
        constCCVariable<Vector> modelMom_src;
        new_dw->get(modelMass_src,Ilb->modelMass_srcLabel,indx, patch, gn, 0);
        new_dw->get(modelMom_src, Ilb->modelMom_srcLabel, indx, patch, gn, 0);
        new_dw->get(modelEng_src, Ilb->modelEng_srcLabel, indx, patch, gn, 0);

        for(CellIterator iter = patch->getExtraCellIterator();!iter.done();
                                                    iter++){
          IntVector c = *iter;
          //  must have a minimum mass
          double min_mass = very_small_mass;
          double inv_cmass = 1.0/cmass[c];
          mass_L[c] = std::max( (cmass[c] + modelMass_src[c] ), min_mass);

          //  must have a minimum momentum
          for (int dir = 0; dir <3; dir++) {  //loop over all three directons
            double min_mom_L = min_mass * cmomentum[c][dir] * inv_cmass;
            double mom_L_tmp = cmomentum[c][dir] + modelMom_src[c][dir];

            // Preserve the original sign on momemtum
            // Use d_SMALL_NUMs to avoid nans when mom_L_temp = 0.0
            double plus_minus_one = (mom_L_tmp+d_SMALL_NUM)/
                                    (fabs(mom_L_tmp+d_SMALL_NUM));

            mom_L_tmp = (mom_L_tmp/mass_L[c] ) * (cmass[c] + modelMass_src[c] );

            cmomentum[c][dir] = plus_minus_one *
                                std::max( fabs(mom_L_tmp), fabs(min_mom_L) );
          }
          // must have a minimum int_eng
          double min_int_eng = min_mass * int_eng_L[c] * inv_cmass;
          int_eng_L[c] = (int_eng_L[c]/mass_L[c]) * (cmass[c]+modelMass_src[c]);
          int_eng_L[c] = std::max((int_eng_L[c] + modelEng_src[c]),min_int_eng);
        }
      }  // if(model.size() >0)

       //__________________________________
       //  Set Boundary conditions
       setBC(cmomentum, "set_if_sym_BC",patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
       setBC(int_eng_L, "set_if_sym_BC",patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);

      //---- B U L L E T   P R O O F I N G------
      // ignore BP if recompute time step has already been requested
      IntVector neg_cell;
      ostringstream warn;
      bool rts = new_dw->recomputeTimeStep();

      if(d_testForNegTemps_mpm){
        if (!areAllValuesPositive(int_eng_L, neg_cell) && !rts) {
          int L = getLevel(patches)->getIndex();
          warn <<"ERROR FSPICE:("<< L<<"):computeLagrangianValuesMPM, mat "
               << indx<<" cell "
               << neg_cell << " int_eng_L_CC " << int_eng_L[neg_cell] << "\n ";
          throw InvalidValue(warn.str(), __FILE__, __LINE__);
        }
      }
    }  //numMatls
  }  //patches
}

//______________________________________________________________________
//
void FSPICE::computeCCVelAndTempRates(const ProcessorGroup*,
                            const PatchSubset* patches,
                            const MaterialSubset* ,
                            DataWarehouse* old_dw,
                            DataWarehouse* new_dw)
{
  timeStep_vartype timeStep;
  old_dw->get(timeStep, VarLabel::find( timeStep_name) );

  bool isNotInitialTimeStep = (timeStep > 0);

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing computeCCVelAndTempRates");

    //__________________________________
    // This is where I interpolate the CC
    // changes to NCs for the MPMMatls
    unsigned int numMPMMatls = m_materialManager->getNumMatls( "MPM" );

    delt_vartype delT;
    old_dw->get(delT, Ilb->delTLabel);

    for (unsigned int m = 0; m < numMPMMatls; m++) {
      MPMMaterial* mpm_matl = (MPMMaterial*) m_materialManager->getMaterial( "MPM",  m );
      int indx = mpm_matl->getDWIndex();
      CCVariable<double> dTdt_CC,heatRate;
      CCVariable<Vector> dVdt_CC;

      constCCVariable<double> mass_L_CC, old_heatRate;
      constCCVariable<Vector> mom_L_ME_CC, old_mom_L_CC, mom_source;
      constCCVariable<double> eng_L_ME_CC, old_int_eng_L_CC, int_eng_src;

      double cv = mpm_matl->getSpecificHeat();

      Ghost::GhostType  gn = Ghost::None;
      new_dw->get(old_mom_L_CC,    Ilb->mom_L_CCLabel,       indx,patch,gn, 0);
      new_dw->get(old_int_eng_L_CC,Ilb->int_eng_L_CCLabel,   indx,patch,gn, 0);
      new_dw->get(mass_L_CC,       Ilb->mass_L_CCLabel,      indx,patch,gn, 0);
      new_dw->get(mom_L_ME_CC,     Ilb->mom_L_ME_CCLabel,    indx,patch,gn, 0);
      new_dw->get(eng_L_ME_CC,     Ilb->eng_L_ME_CCLabel,    indx,patch,gn, 0);
      old_dw->get(old_heatRate,    Mlb->heatRate_CCLabel,    indx,patch,gn, 0);
      new_dw->get(mom_source,      Ilb->mom_source_CCLabel,  indx,patch,gn, 0);
      new_dw->get(int_eng_src,   Ilb->int_eng_source_CCLabel,indx,patch,gn, 0);

      new_dw->allocateAndPut(dTdt_CC,     Ilb->dTdt_CCLabel,    indx, patch);
      new_dw->allocateAndPut(dVdt_CC,     Ilb->dVdt_CCLabel,    indx, patch);
      new_dw->allocateAndPut(heatRate,    Mlb->heatRate_CCLabel,indx, patch);

      dTdt_CC.initialize(0.0);
      dVdt_CC.initialize(Vector(0.0));
      //__________________________________
      for(CellIterator iter =patch->getExtraCellIterator();!iter.done();iter++){
         IntVector c = *iter;
         if(!d_rigidMPM){
           dVdt_CC[c] = (mom_L_ME_CC[c] - (old_mom_L_CC[c]-mom_source[c]))
                                                      /(mass_L_CC[c]*delT);
         }
         dTdt_CC[c]   = (eng_L_ME_CC[c] - (old_int_eng_L_CC[c]-int_eng_src[c]))
                           /(mass_L_CC[c] * cv * delT);
         double heatRte  = (eng_L_ME_CC[c] - old_int_eng_L_CC[c])/delT;
         heatRate[c] = .05*heatRte + .95*old_heatRate[c];
      }
      setBC(dTdt_CC,    "set_if_sym_BC",patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
      setBC(dVdt_CC,    "set_if_sym_BC",patch, m_materialManager, indx, new_dw, isNotInitialTimeStep);
    }
  }  //patches
}

//______________________________________________________________________
//
void FSPICE::interpolateCCToNC(const ProcessorGroup*,
                               const PatchSubset* patches,
                               const MaterialSubset* ,
                               DataWarehouse* old_dw,
                               DataWarehouse* new_dw)
{
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing interpolateCCToNC");

    //__________________________________
    // This is where I interpolate the CC
    // changes to NCs for the MPMMatls
    unsigned int numMPMMatls = m_materialManager->getNumMatls( "MPM" );

    delt_vartype delT;
    old_dw->get(delT, Ilb->delTLabel);

    for (unsigned int m = 0; m < numMPMMatls; m++) {
      MPMMaterial* mpm_matl = (MPMMaterial*) m_materialManager->getMaterial( "MPM",  m );
      int indx = mpm_matl->getDWIndex();
      NCVariable<Vector> gacceleration, gvelocity;
      NCVariable<double> dTdt_NC,massBurnFraction;

      constCCVariable<double> dTdt_CC;
      constCCVariable<Vector> dVdt_CC;

      new_dw->getModifiable(gvelocity,    Mlb->gVelocityStarLabel,indx,patch);
      new_dw->getModifiable(gacceleration,Mlb->gAccelerationLabel,indx,patch);

      Ghost::GhostType  gan = Ghost::AroundNodes;
      new_dw->get(dTdt_CC,    Ilb->dTdt_CCLabel,   indx,patch,gan,1);
      new_dw->get(dVdt_CC,    Ilb->dVdt_CCLabel,   indx,patch,gan,1);

      new_dw->allocateAndPut(massBurnFraction,
                                      Mlb->massBurnFractionLabel,indx,patch);
      new_dw->allocateAndPut(dTdt_NC, Mlb->dTdt_NCLabel,    indx, patch);

      dTdt_NC.initialize(0.0);
      massBurnFraction.initialize(0.);
      IntVector cIdx[8];
      //__________________________________
      //
      for(NodeIterator iter = patch->getNodeIterator(); !iter.done();iter++){
        patch->findCellsFromNode(*iter,cIdx);
        for(int in=0;in<8;in++){
          gvelocity[*iter]     +=  dVdt_CC[cIdx[in]]*delT*.125;
          gacceleration[*iter] +=  dVdt_CC[cIdx[in]]*.125;
          dTdt_NC[*iter]       +=  dTdt_CC[cIdx[in]]*.125;
        }
      }
      //__________________________________
      //  inter-material phase transformation
      if(d_ice->d_models.size() > 0)  {
        constCCVariable<double> modelMass_src, mass_CC;
        Ghost::GhostType  gac = Ghost::AroundCells;
        new_dw->get(modelMass_src,Ilb->modelMass_srcLabel,indx,patch, gac,1);
        new_dw->get(mass_CC,      MIlb->cMassLabel,       indx,patch, gac,1);

        for(NodeIterator iter = patch->getNodeIterator();!iter.done();iter++){
          patch->findCellsFromNode(*iter,cIdx);
          for (int in=0;in<8;in++){
            massBurnFraction[*iter] +=
                     (fabs(modelMass_src[cIdx[in]])/mass_CC[cIdx[in]])*.125;

          }
        }
      }  // if(models >0 )
    }  // mpmMatls
  }  //patches
}


/* ---------------------------------------------------------------------
 Function~  FSPICE::computeEquilibrationPressure--
 Reference: Flow of Interpenetrating Material Phases, J. Comp, Phys
               18, 440-464, 1975, see the equilibration section

 Steps
 ----------------
    - Compute rho_micro_CC, SpeedSound, vol_frac for ALL matls

    For each cell
    _ WHILE LOOP(convergence, max_iterations)
        - compute the pressure and dp_drho from the EOS of each material.
        - Compute delta Pressure
        - Compute delta volume fraction and update the
          volume fraction and the celldensity.
        - Test for convergence of delta pressure and delta volume fraction
    - END WHILE LOOP
    - bulletproofing
    end

Note:  The nomenclature follows the reference.
        Cut cells:      the solid's volume is held, the gas fills the room it leaves.
        Trace gas:      a placeholder that does not take part.
        Inside a solid: MPMICE's form.
        See "Equilibration pressure" in FSPICE/CLAUDE.md.
_____________________________________________________________________*/
void FSPICE::computeEquilibrationPressure(const ProcessorGroup*,
                                     const PatchSubset* patches,
                                     const MaterialSubset*,
                                     DataWarehouse* old_dw,
                                     DataWarehouse* new_dw,
                                     const MaterialSubset* press_matl)
{
  timeStep_vartype timeStep;
  old_dw->get(timeStep, Ilb->timeStepLabel );

  bool isNotInitialTimeStep = (timeStep > 0);

  const Level* level = getLevel(patches);
  int L_indx = level->getIndex();

  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    printTask(patches,patch,cout_doing,"Doing computeEquilibrationPressure");

    double    converg_coeff = 100.;
    double    convergence_crit = converg_coeff * DBL_EPSILON;
    double    c_2;
    double press_ref= d_ice->getRefPress();
    unsigned int numICEMatls = m_materialManager->getNumMatls( "ICE" );
    unsigned int numMPMMatls = m_materialManager->getNumMatls( "MPM" );
    unsigned int numALLMatls = numICEMatls + numMPMMatls;

    Vector dx       = patch->dCell();
    double cell_vol = dx.x()*dx.y()*dx.z();

    std::vector<double> press_eos(numALLMatls);
    std::vector<double> dp_drho(numALLMatls),dp_de(numALLMatls);
    std::vector<double> mat_volume(numALLMatls);

    std::vector<CCVariable<double> > vol_frac(numALLMatls);
    std::vector<CCVariable<double> > rho_micro(numALLMatls);
    std::vector<CCVariable<double> > rho_CC_new(numALLMatls);
    std::vector<CCVariable<double> > speedSound(numALLMatls);
    std::vector<CCVariable<double> > sp_vol_new(numALLMatls);
    std::vector<CCVariable<double> > f_theta(numALLMatls);
    std::vector<CCVariable<double> > kappa(numALLMatls);

    std::vector<constCCVariable<double> > placeHolder(0);
    std::vector<constCCVariable<double> > cv(numALLMatls);
    std::vector<constCCVariable<double> > gamma(numALLMatls);
    std::vector<constCCVariable<double> > sp_vol_CC(numALLMatls);
    std::vector<constCCVariable<double> > Temp(numALLMatls);
    std::vector<constCCVariable<double> > rho_CC_old(numALLMatls);
    std::vector<constCCVariable<double> > mass_CC(numALLMatls);
    std::vector<constCCVariable<double> > vol_frac_old(numALLMatls);   // ICE matls, previous step
    std::vector<constCCVariable<double> > tempAround(numALLMatls), rhoAround(numALLMatls);   // ICE matls, one layer more

    constCCVariable<double> press;
    CCVariable<double> press_new, sumKappa, TMV_CC;
    CCVariable<double> sum_imp_delP;
    CCVariable<int>  nIterations;

    Ghost::GhostType  gn = Ghost::None;
    //__________________________________
    old_dw->get( press,                  Ilb->press_CCLabel,       0,patch,gn, 0);
    new_dw->allocateAndPut( press_new,   Ilb->press_equil_CCLabel, 0,patch );
    new_dw->allocateAndPut( TMV_CC,      Ilb->TMV_CCLabel,         0,patch );
    new_dw->allocateAndPut( sumKappa,    Ilb->sumKappaLabel,       0,patch );
    new_dw->allocateAndPut( sum_imp_delP,Ilb->sum_imp_delPLabel,   0,patch );
    new_dw->allocateAndPut( nIterations, Ilb->eq_press_itersLabel, 0,patch );

    sum_imp_delP.initialize(0.0);
    nIterations.initialize(0);

    std::vector<MPMMaterial*> mpm_matl(numALLMatls);
    std::vector<ICEMaterial*> ice_matl(numALLMatls);
    for (unsigned int m = 0; m < numALLMatls; m++) {
      Material* matl = m_materialManager->getMaterial( m );
      ice_matl[m] = dynamic_cast<ICEMaterial*>(matl);
      mpm_matl[m] = dynamic_cast<MPMMaterial*>(matl);
    }

    for (unsigned int m = 0; m < numALLMatls; m++) {
      Material* matl = m_materialManager->getMaterial( m );
      int indx = matl->getDWIndex();
      if(ice_matl[m]){                    // I C E
        old_dw->get( Temp[m],      Ilb->temp_CCLabel,      indx, patch, gn,0 );
        old_dw->get( rho_CC_old[m],Ilb->rho_CCLabel,       indx, patch, gn,0 );
        old_dw->get( tempAround[m],Ilb->temp_CCLabel,      indx, patch, Ghost::AroundCells,1 );
        old_dw->get( rhoAround[m], Ilb->rho_CCLabel,       indx, patch, Ghost::AroundCells,1 );
        old_dw->get( sp_vol_CC[m], Ilb->sp_vol_CCLabel,    indx, patch, gn,0 );
        if( !d_spice->d_ktInterfaceDA ){        // upwind transport only
          old_dw->get( vol_frac_old[m], Ilb->vol_frac_CCLabel, indx, patch, Ghost::AroundCells,1 );
        }
        new_dw->get( cv[m],        Ilb->specific_heatLabel,indx, patch, gn,0 );
        new_dw->get( gamma[m],     Ilb->gammaLabel,        indx, patch, gn,0 );
        new_dw->allocateAndPut(rho_CC_new[m], Ilb->rho_CCLabel,  indx,patch);
      }
      if(mpm_matl[m]){                    // M P M
        new_dw->get( Temp[m],     MIlb->temp_CCLabel, indx, patch, gn,0 );
        new_dw->get( sp_vol_CC[m],Ilb->sp_vol_CCLabel,indx, patch, gn,0 );
        new_dw->get( rho_CC_old[m],Ilb->rho_CCLabel,  indx, patch, gn,0 );
        new_dw->allocateTemporary(rho_CC_new[m],  patch);
      }
      new_dw->allocateTemporary(rho_micro[m],  patch);
      new_dw->allocateAndPut( vol_frac[m],   Ilb->vol_frac_CCLabel,   indx, patch);
      new_dw->allocateAndPut( f_theta[m],    Ilb->f_theta_CCLabel,    indx, patch);
      new_dw->allocateAndPut( speedSound[m], Ilb->speedSound_CCLabel, indx, patch);
      new_dw->allocateAndPut( sp_vol_new[m], Ilb->sp_vol_CCLabel,     indx, patch);
      new_dw->allocateAndPut( kappa[m],    Ilb->compressibilityLabel, indx, patch);
    }

    press_new.copyData(press);

    //__________________________________
    //  donorAcceptor: trace gas in a covered cell is a placeholder
    const bool usePlaceholder = d_spice->d_ktInterfaceDA;
    const double traceVolFrac = 1.0e-3;    // same threshold as LODI2.cc and gasCombustion
    const int iceIndx0 = m_materialManager->getMaterial( "ICE", 0 )->getDWIndex();
    constCCVariable<double> solidInterior;
    constCCVariable<double> solidFracP;
    new_dw->get( solidFracP, Slb->solidVolFracP_CCLabel, iceIndx0, patch, gn, 0 );
    constCCVariable<double> pressAround, solidAround, heldGas;
    old_dw->get( pressAround, Ilb->press_CCLabel,          0,        patch, Ghost::AroundCells, 1 );
    new_dw->get( solidAround, Slb->solidVolFracP_CCLabel, iceIndx0, patch, Ghost::AroundCells, 1 );
    new_dw->get( heldGas,     Slb->heldGas_CCLabel,       iceIndx0, patch, Ghost::AroundCells, 1 );
    if( usePlaceholder ){
      new_dw->get( solidInterior, Slb->solidInteriorP_CCLabel, iceIndx0, patch, gn, 0 );
    }

    //  wICE: 1 in cells with real gas (vol_frac = rho_CC sp_vol), 0: MPMICE's form
    const double phiMin = 1.0 - d_spice->d_ktCoveredSolid;   // a cut cell's smallest room
    std::vector<double> placeholder(numALLMatls, 0.0);   // placeholder weight, 0..1
    std::vector<double> rhoFrozen(numALLMatls, 0.0);     // start-of-step micro density
    std::vector<double> rhoShare(numALLMatls, 0.0);      // micro density of the EOS share of a partly held material

    //  1 at f <= traceVolFrac, 0 at f >= 10*traceVolFrac, linear between
    auto placeholderWeight = [&]( double f ) -> double {
      return std::min( 1.0, std::max( 0.0, ( 10.0*traceVolFrac - f )/( 9.0*traceVolFrac ) ) );
    };

    //  where wICE > 0 the solids' volume is held through the pressure iteration
    CCVariable<double> wICE_CC;
    CCVariable<double> wReal_CC;                   // 1: real gas, 0: trace
    new_dw->allocateTemporary( wICE_CC, patch );
    new_dw->allocateTemporary( wReal_CC, patch );
    wICE_CC.initialize( 0.0 );
    wReal_CC.initialize( 0.0 );
    CCVariable<int> emptyCell;                     // 1: neither gas nor solid fills the cell
    new_dw->allocateTemporary( emptyCell, patch );
    emptyCell.initialize( 0 );

    //  extra cells: the solid's density there is a boundary copy
    IntVector loI, hiI;
    patch->getLevel()->findInteriorCellIndexRange( loI, hiI );
    const IntVector periodicBC = patch->getLevel()->getPeriodicBoundaries();
    auto interiorCell = [&]( const IntVector & c ) -> bool {
      for( int k = 0; k < 3; k++ ){
        if( periodicBC[k] == 0 && ( c[k] < loI[k] || c[k] >= hiI[k] ) ){
          return false;
        }
      }
      return true;
    };

    //__________________________________
    // Compute rho_micro, speedSound, volfrac, rho_CC
    // see Docs/MPMICE.txt for explaination of why we ONlY
    // use eos evaulations for rho_micro_mpm

    for (CellIterator iter = patch->getExtraCellIterator();!iter.done();iter++){

      const IntVector& c = *iter;
      double total_mat_vol = 0.0;
      for (unsigned int m = 0; m < numALLMatls; m++) {
        if(ice_matl[m]){                // I C E
         rho_micro[m][c] = 1.0/sp_vol_CC[m][c];
        } else if(mpm_matl[m]){                //  M P M
          rho_micro[m][c] =  mpm_matl[m]->getConstitutiveModel()->
            computeRhoMicroCM(press_new[c],press_ref, mpm_matl[m],Temp[m][c],1.0/sp_vol_CC[m][c]);
        }
        mat_volume[m] = ( rho_CC_old[m][c]*cell_vol )/rho_micro[m][c];
        total_mat_vol += mat_volume[m];
      }  // numAllMatls loop

      TMV_CC[c] = total_mat_vol;

      //  the gas's volume by its EOS, not its advected specific volume
      const double pTrace = std::max( press_new[c], press_ref );
      const bool   inner = interiorCell( c );
      //  pressure of the gas around: mean over the cells of the block that are at least half gas,
      //  else over all that held real gas
      double pAround = 0.0;
      int    nAround = 0;
      const bool heldNone = inner && heldGas[c] < 10.0*traceVolFrac;
      auto gasVolAt = [&]( const double p ) -> double {              // the gases' volume at pressure p
        double v = 0.0;
        for (unsigned int m = 0; m < numALLMatls; m++) {
          if( ice_matl[m] ){
            v += rho_CC_old[m][c]*cell_vol/ice_matl[m]->getEOS()->computeRhoMicro( p, gamma[m][c], cv[m][c],
                                                                                  Temp[m][c], rho_micro[m][c] );
          }
        }
        return v;
      };
      //  an open cell next to a solid with almost no gas left
      bool thin = inner && !( solidFracP[c] > 0.0 ) && gasVolAt( pTrace ) < 10.0*traceVolFrac*cell_vol;
      if( thin ){
        bool besideSolid = false;
        for( CellIterator it( c - IntVector(1,1,1), c + IntVector(2,2,2) ); !it.done(); it++ ){
          besideSolid = besideSolid || ( interiorCell( *it ) && solidAround[*it] > 0.0 );
        }
        thin = besideSolid;
      }
      if( inner && ( solidFracP[c] > 0.0 || heldNone || thin ) ){
        for( CellIterator it( c - IntVector(1,1,1), c + IntVector(2,2,2) ); !it.done(); it++ ){
          const IntVector k = *it;
          if( k != c && interiorCell( k ) && solidAround[k] <= 0.5 && heldGas[k] >= 10.0*traceVolFrac ){
            pAround += pressAround[k];
            nAround++;
          }
        }
        if( nAround == 0 ){
          for( CellIterator it( c - IntVector(1,1,1), c + IntVector(2,2,2) ); !it.done(); it++ ){
            const IntVector k = *it;
            //  the larger of the old pressure and the one its gas makes now.
            //  Not where the solid leaves no room.
            if( k != c && interiorCell( k ) && heldGas[k] >= 10.0*traceVolFrac && 1.0 - solidAround[k] > 0.25*phiMin ){
              double pNow = 0.0;
              for (unsigned int m = 0; m < numALLMatls; m++) {
                if( ice_matl[m] ){
                  double pEOS, dpdrho, dpde;
                  ice_matl[m]->getEOS()->computePressEOS( rhoAround[m][k]/( 1.0 - solidAround[k] ), gamma[m][c], cv[m][c],
                                                          tempAround[m][k], pEOS, dpdrho, dpde );
                  pNow += pEOS;
                }
              }
              pAround += std::max( pressAround[k], pNow );
              nAround++;
            }
          }
        }
      }
      const double pGas = ( nAround > 0 && pAround > 0.0 ) ? pAround/nAround : pTrace;
      const double gasVolRef = gasVolAt( pGas );
      //  interior cells: MPMICE's form below a room of phiMin/2, linear between phiMin/4 and phiMin/2
      const double room  = 1.0 - solidFracP[c];
      const double wCut  = inner ? std::min( 1.0, std::max( 0.0, ( room - 0.25*phiMin )/( 0.25*phiMin ) ) )
                                 : std::min( 1.0, std::max( 0.0, ( 0.05 - solidFracP[c] )/0.05 ) );
      //  real gas or trace: the share of its room the gas fills at the pressure of the gas around it
      const double fGas  = gasVolRef/( cell_vol*std::max( 1.0 - solidFracP[c], 0.05 ) );
      //  none where the solid leaves no room.  A cell that held none needs the full mark.
      const double fills = heldNone ? ( ( fGas >= 10.0*traceVolFrac ) ? 1.0 : 0.0 ) :
                           std::min( 1.0, std::max( 0.0, ( fGas - traceVolFrac )/( 9.0*traceVolFrac ) ) );
      const double wReal = inner ? fills*wCut : fills;

      //  trace gas in a cell holding solid keeps its EOS volume
      if( solidFracP[c] > 0.0 && wReal < 1.0 ){
        total_mat_vol = 0.0;
        for (unsigned int m = 0; m < numALLMatls; m++) {
          if( ice_matl[m] ){
            const double rhoEOS = ice_matl[m]->getEOS()->computeRhoMicro( pTrace, gamma[m][c], cv[m][c],
                                                                          Temp[m][c], rho_micro[m][c] );
            rho_micro[m][c] = wReal*rho_micro[m][c] + ( 1.0 - wReal )*rhoEOS;
            mat_volume[m]   = rho_CC_old[m][c]*cell_vol/rho_micro[m][c];
          }
          total_mat_vol += mat_volume[m];
        }
        TMV_CC[c] = total_mat_vol;
      }
      //  An empty cell: no real gas has reached it and the solid fills less than half.
      //  There is no pressure to solve for, SPICE::computeCentralFluxes fills it.
      if( ( heldNone || thin ) && !( fills > 0.0 ) ){
        double solidVol = 0.0;
        for (unsigned int m = 0; m < numALLMatls; m++) {
          //  the particles' volume, the EOS is not valid at zero pressure
          solidVol += mpm_matl[m] ? rho_CC_old[m][c]*sp_vol_CC[m][c]*cell_vol : 0.0;
        }
        if( solidVol < 0.5*cell_vol ){
          emptyCell[c] = 1;
          press_new[c] = convergence_crit;                 // the smallest pressure the solve returns
          TMV_CC[c]    = cell_vol;
          for (unsigned int m = 0; m < numALLMatls; m++) {
            double pEOS, dpdrho, dpde, c2;
            if( ice_matl[m] ){
              rho_micro[m][c] = ice_matl[m]->getEOS()->computeRhoMicro( pTrace, gamma[m][c], cv[m][c],
                                                                        Temp[m][c], rho_micro[m][c] );
              ice_matl[m]->getEOS()->computePressEOS( rho_micro[m][c], gamma[m][c], cv[m][c], Temp[m][c],
                                                      pEOS, dpdrho, dpde );
              c2 = dpdrho + dpde*pEOS/( rho_micro[m][c]*rho_micro[m][c] );
            } else {
              rho_micro[m][c] = ( sp_vol_CC[m][c] > 0.0 ) ? 1.0/sp_vol_CC[m][c] : rho_micro[m][c];
              mpm_matl[m]->getConstitutiveModel()->computePressEOSCM( rho_micro[m][c], pEOS, press_ref,
                                                                      dpdrho, c2, mpm_matl[m], Temp[m][c] );
            }
            speedSound[m][c] = std::sqrt( c2 );
            vol_frac[m][c]   = rho_CC_old[m][c]/rho_micro[m][c];
            rho_CC_new[m][c] = rho_CC_old[m][c];
          }
          continue;
        }
      }
      const double wICE  = inner ? wReal : wReal*wCut;
      wReal_CC[c] = ( inner && solidFracP[c] > 0.0 ) ? wReal : 0.0;
      //  held weight of the solids
      wICE_CC[c] = ( inner && solidFracP[c] > 0.0 ) ? wICE : 0.0;

      //  a held solid's micro density is 1/sp_vol_CC
      if( wICE_CC[c] > 0.0 ){
        total_mat_vol = 0.0;
        for (unsigned int m = 0; m < numALLMatls; m++) {
          if( mpm_matl[m] && sp_vol_CC[m][c] > 0.0 ){
            rho_micro[m][c] = wICE_CC[c]/sp_vol_CC[m][c] + ( 1.0 - wICE_CC[c] )*rho_micro[m][c];
            mat_volume[m]   = ( rho_CC_old[m][c]*cell_vol )/rho_micro[m][c];
          }
          total_mat_vol += mat_volume[m];
        }
      }
      const double normV = wICE*cell_vol + ( 1.0 - wICE )*total_mat_vol;
      for (unsigned int m = 0; m < numALLMatls; m++) {
        vol_frac[m][c]   = mat_volume[m]/normV;
        rho_CC_new[m][c] = vol_frac[m][c]*rho_micro[m][c];
      }

      //  Cut cell: start at the gas pressure that fills the room
      if( wICE > 0.0 ){
        //  the gas's volume at this pressure by its EOS
        double solidFrac = 0.0, gasFrac = 0.0;
        for (unsigned int m = 0; m < numALLMatls; m++) {
          if( mpm_matl[m] ){
            solidFrac += vol_frac[m][c];
          } else {
            const double rhoEOS = ice_matl[m]->getEOS()->computeRhoMicro( press_new[c], gamma[m][c], cv[m][c],
                                                                          Temp[m][c], rho_micro[m][c] );
            gasFrac += rho_CC_new[m][c]/rhoEOS;
          }
        }
        const double room = std::max( 1.0 - solidFrac, 10.0*traceVolFrac );
        if( gasFrac > 0.0 ){
          press_new[c] *= 1.0 + wICE*( gasFrac/room - 1.0 );
          for (unsigned int m = 0; m < numALLMatls; m++) {
            if( ice_matl[m] ){
              rho_micro[m][c] = ice_matl[m]->getEOS()->computeRhoMicro( press_new[c], gamma[m][c], cv[m][c],
                                                                        Temp[m][c], rho_micro[m][c] );
              vol_frac[m][c]  = rho_CC_new[m][c]/rho_micro[m][c];
            }
          }
        }
      }
    }  // cell iterator

    //______________________________________________________________________
    // Done with preliminary calcs, now loop over every cell
    int count, test_max_iter = 0;

    for (CellIterator iter = patch->getExtraCellIterator();!iter.done();iter++){
      const IntVector& c = *iter;
      double delPress = 0.;
      bool converged  = false;
      double sum;
      count           = 0;
      vector<EqPress_dbg> dbgEqPress;
      if( emptyCell[c] == 1 ){
        nIterations[c] = 0;
        continue;
      }

      //__________________________________
      //  Placeholder trace gas: inside the solid, or in a cut cell the gas has not reached yet.
      //  Its micro density is frozen and it has no part in the pressure.  With weight w its
      //  volume is w*frozen + (1-w)*EOS.
      for (unsigned int m = 0; m < numALLMatls; m++) {
        placeholder[m] = ( usePlaceholder && ice_matl[m] &&
                           ( solidInterior[c] > 0.5 || ( solidFracP[c] > 0.0 && interiorCell( c ) ) ) ) ?
                         placeholderWeight( vol_frac[m][c] )*( 1.0 - wReal_CC[c] ) : 0.0;
        rhoFrozen[m]   = rho_micro[m][c];
      }
      //  micro density of a volume that is w*frozen + (1 - w)*EOS
      auto heldRho = []( const double w, const double frozen, const double rhoEOS ) -> double {
        return 1.0/( w/frozen + ( 1.0 - w )/rhoEOS );
      };

      while ( count < d_ice->d_max_iter_equilibration && converged == false) {
        count++;
        //__________________________________
        // evaluate press_eos at cell i,j,k
        for (unsigned int m = 0; m < numALLMatls; m++)  {
          const double w = mpm_matl[m] ? wICE_CC[c] : placeholder[m];
          rhoShare[m] = rho_micro[m][c];
          if( w > 0.0 && w < 1.0 ){
            rhoShare[m] = ice_matl[m] ?
              ice_matl[m]->getEOS()->computeRhoMicro( press_new[c], gamma[m][c], cv[m][c], Temp[m][c], rho_micro[m][c] ) :
              mpm_matl[m]->getConstitutiveModel()->computeRhoMicroCM( press_new[c], press_ref, mpm_matl[m], Temp[m][c], rho_micro[m][c] );
          }
          if(ice_matl[m]){    // ICE
            ice_matl[m]->getEOS()->computePressEOS( rhoShare[m], gamma[m][c],
                                                   cv[m][c], Temp[m][c],
                                                   press_eos[m],
                                                   dp_drho[m], dp_de[m] );
          } else if(mpm_matl[m]){    // MPM
            mpm_matl[m]->getConstitutiveModel()->
              computePressEOSCM( rhoShare[m], press_eos[m], press_ref,
                                dp_drho[m], c_2,mpm_matl[m],Temp[m][c] );
          }
        }

        //__________________________________
        // - compute delPress
        // - update press_CC
        double A = 0., B = 0., C = 0.;

        for (unsigned int m = 0; m < numALLMatls; m++)   {
          A   +=  vol_frac[m][c];
          const double part = mpm_matl[m] ? 1.0 - wICE_CC[c] : 1.0 - placeholder[m];
          if( part <= 0.0 ){
            continue;
          }
          //  the EOS share of a partly held material is already at the cell's pressure
          double Q = ( part < 1.0 ) ? 0.0 : press_new[c] - press_eos[m];
          const double vf = ( part < 1.0 ) ? rho_CC_new[m][c]/rhoShare[m] : vol_frac[m][c];
          double inv_y =  (vf * vf)
                        / (dp_drho[m] * rho_CC_new[m][c] + d_SMALL_NUM);

          B   +=  part * Q * inv_y;
          C   +=  part * inv_y;
        }
        double vol_frac_not_close_packed = 1.;
        //  every material held: the pressure stays
        delPress = ( C > 0.0 ) ? (A - vol_frac_not_close_packed - B)/C : 0.0;

        const double pPrev = press_new[c];
        press_new[c] += delPress;

        //  a Newton step past zero halves the pressure
        if(press_new[c] < convergence_crit ){
          press_new[c] = ( pPrev > convergence_crit ) ? 0.5*pPrev : fabs(delPress);
        }

       //__________________________________
       // backout rho_micro_CC at this new pressure
       // - compute the updated volume fractions
       sum = 0;
       for (unsigned int m = 0; m < numALLMatls; m++) {
         if( placeholder[m] >= 1.0 ){
           // micro density frozen; vol_frac from it
         }
         else if(ice_matl[m]){
           const double rhoEOS =
             ice_matl[m]->getEOS()->computeRhoMicro(press_new[c],gamma[m][c],
                                           cv[m][c],Temp[m][c],rho_micro[m][c]);
           rho_micro[m][c] = ( placeholder[m] > 0.0 ) ?
                             heldRho( placeholder[m], rhoFrozen[m], rhoEOS ) : rhoEOS;
         } else if(mpm_matl[m]){
           if( wICE_CC[c] >= 1.0 ){
             // cut cell: the solid's volume is held
           } else {
             const double rhoEOS =
               mpm_matl[m]->getConstitutiveModel()->computeRhoMicroCM(
                                          press_new[c],press_ref,mpm_matl[m],Temp[m][c],rho_micro[m][c]);
             rho_micro[m][c] = heldRho( wICE_CC[c], rhoFrozen[m], rhoEOS );
           }
         }
         vol_frac[m][c]   = rho_CC_new[m][c]/rho_micro[m][c];
         sum += vol_frac[m][c];
       }

       //__________________________________
       // - Test for convergence
       //  If sum of vol_frac_CC ~= 1.0 then converged
       if (fabs(sum-vol_frac_not_close_packed) < convergence_crit){
         converged = true;

         //__________________________________
         // Find the speed of sound based on the converged solution
         //feclearexcept(FE_ALL_EXCEPT);
         for (unsigned int m = 0; m < numALLMatls; m++)  {
           if(ice_matl[m]){
             ice_matl[m]->getEOS()->computePressEOS(rho_micro[m][c],gamma[m][c],
                                              cv[m][c],Temp[m][c],press_eos[m],
                                              dp_drho[m],dp_de[m]);

             c_2 = dp_drho[m] + dp_de[m] *
                        (press_eos[m]/(rho_micro[m][c]*rho_micro[m][c]));
           } else if(mpm_matl[m]){
              mpm_matl[m]->getConstitutiveModel()->
                   computePressEOSCM(rho_micro[m][c],press_eos[m],press_ref,
                                     dp_drho[m],c_2,mpm_matl[m],Temp[m][c]);
           }
           speedSound[m][c] = sqrt(c_2);         // Isentropic speed of sound

           //____ BB : B U L L E T   P R O O F I N G----
           // catch inf and nan speed sound values
           //if (fetestexcept(FE_INVALID) != 0 || c_2 == 0.0) {
           //  ostringstream warn;
           //  warn<<"ERROR FSPICE::computeEquilPressure, mat= "<< m << " cell= "
           //      << c << " sound speed is imaginary.\n";
           //  warn << "speedSound = " << speedSound[m][c] << " c_2 = " << c_2
           //       << " press_eos = " << press_eos[m]
           //       << " dp_drho = " << dp_drho[m]
           //       << " dp_de = " << dp_de[m]
           //       << " rho_micro = " << rho_micro[m][c] << " Temp = " << Temp[m][c] << endl;
           //  throw ProblemSetupException(warn.str(), __FILE__, __LINE__ );
           //}
         }
       }

       // Save iteration data for output in case of crash
       if(ds_EqPress.active()){
         EqPress_dbg dbg;
         dbg.delPress     = delPress;
         dbg.press_new    = press_new[c];
         dbg.sumVolFrac   = sum;
         dbg.count        = count;

         for (unsigned int m = 0; m < numALLMatls; m++) {
           EqPress_dbgMatl dmatl;
           dmatl.press_eos   = press_eos[m];
           dmatl.volFrac     = vol_frac[m][c];
           dmatl.rhoMicro    = rho_micro[m][c];
           dmatl.rho_CC      = rho_CC_new[m][c];
           dmatl.temp_CC     = Temp[m][c];
           dmatl.mat         = m;
           dbg.matl.push_back(dmatl);
         }
         dbgEqPress.push_back(dbg);
       }

     }   // end of converged


     //__________________________________
     // If the pressure solution has stalled out
     //  then try a binary search.  Keep track ofthe number
     // of iterations inside of the search.
     int binaryPressCount = 0;

     if(count >= d_ice->d_max_iter_equilibration) {
        //int lev = patch->getLevel()->getIndex();
        //cout << "WARNING:MPMICE:ComputeEquilibrationPressure "
        //     << " Cell : " << c << " on level " << lev << " having a difficult time converging. \n"
        //    << " Now performing a binary pressure search " << endl;

        //int binaryPressCount;
        //  the held weights used by the Newton iteration
        std::vector<double> holdW( numALLMatls, 0.0 );
        for( unsigned int m = 0; m < numALLMatls; m++ ){
          holdW[m] = mpm_matl[m] ? wICE_CC[c] : placeholder[m];
        }
        binaryPressureSearch( Temp, rho_micro, vol_frac, rho_CC_new,
                              speedSound,  dp_drho,  dp_de,
                              press_eos, press, press_new, press_ref,
                              cv, gamma, convergence_crit,
                              numALLMatls, count, sum, holdW, rhoFrozen, c);
        binaryPressCount = count;
     }

     nIterations[c] = count + binaryPressCount;
     test_max_iter = std::max(test_max_iter, count);

      //__________________________________
      //      BULLET PROOFING
      // ignore BP if time step recompute has already been requested
      bool rts = new_dw->recomputeTimeStep();

      string message;
      bool allTestsPassed = true;
      if(test_max_iter == d_ice->d_max_iter_equilibration && !rts){
        allTestsPassed = false;
        message += "Max. iterations reached ";
      }

      if ( fabs(sum - 1.0) > convergence_crit && !rts) {
        allTestsPassed = false;
        message += " sum (volumeFractions) != 1 ";
      }

      if ( press_new[c] < 0.0 && !rts) {
        allTestsPassed = false;
        message += " Computed pressure is < 0 ";
      }

      for (unsigned int m = 0; m < numALLMatls; m++){
        if ((rho_micro[m][c] < 0.0 || vol_frac[m][c] < 0.0) && !rts) {
          allTestsPassed = false;
          message += " rho_micro < 0 || vol_frac < 0";
        }
      }
      if(allTestsPassed != true){  // throw an exception of there's a problem
        Point pt = patch->getCellPosition(c);

        ostringstream warn;
        warn << "\nFSPICE::ComputeEquilibrationPressure: Cell: "<< c << ", position: " << pt << ", L-"<<L_indx <<"\n"
             << message
             <<"\nThis usually means that something much deeper has gone wrong with the simulation. "
             <<"\nCompute equilibration pressure task is rarely the problem. "
             << "For more debugging information set the environmental variable:  \n"
             << "   SCI_DEBUG DBG_EqPress:+\n\n";

        warn << "INPUTS: \n";
        for (unsigned int m = 0; m < numALLMatls; m++){
          warn<< "\n matl: " << m << "\n"
               << "   rho_CC:     " << rho_CC_new[m][c] << "\n"
               << "   Temperature:   "<< Temp[m][c] << "\n";
        }
        if(ds_EqPress.active()){
          warn << "\nDetails on iterations " << endl;
          vector<EqPress_dbg>::iterator dbg_iter;
          for( dbg_iter  = dbgEqPress.begin(); dbg_iter != dbgEqPress.end(); dbg_iter++){
            EqPress_dbg & d = *dbg_iter;
            warn << "Iteration:   " << d.count
                 << "  press_new:   " << d.press_new
                 << "  sumVolFrac:  " << d.sumVolFrac
                 << "  delPress:    " << d.delPress << "\n";
            for (unsigned int m = 0; m < numALLMatls; m++){
              warn << "  matl: " << d.matl[m].mat
                   << "  press_eos:  " << d.matl[m].press_eos
                   << "  volFrac:    " << d.matl[m].volFrac
                   << "  rhoMicro:   " << d.matl[m].rhoMicro
                   << "  rho_CC:     " << d.matl[m].rho_CC
                   << "  Temp:       " << d.matl[m].temp_CC << "\n";
            }
          }
        }
        throw InvalidValue(warn.str(), __FILE__, __LINE__);
      }  // all testsPassed
    }  // end of cell interator
    if (cout_norm.active())
      cout_norm<<"max number of iterations in any cell \t"<<test_max_iter<<endl;

    //__________________________________
    // Now change how rho_CC is defined to
    // rho_CC = mass/cell_volume  NOT mass/mat_volume
    for (unsigned int m = 0; m < numALLMatls; m++) {
      if(ice_matl[m]){
        rho_CC_new[m].copyData(rho_CC_old[m]);
      }
    }

    //__________________________________
    // - update Boundary conditions
    //   Don't set Lodi bcs, we already compute Press
    //   in all the extra cells.
    // - make copy of press for implicit calc.
    customBC_localVars* BC_localVars = scinew customBC_localVars();
    preprocess_CustomBCs(TaskName::EqPress,old_dw, new_dw, Ilb, patch, 999,
                          d_ice->d_BC_globalVars, BC_localVars);

    setBC(press_new,   rho_micro, placeHolder,d_ice->d_surroundingMatl_indx,
          "rho_micro", "Pressure", patch , m_materialManager, 0, new_dw,
          d_ice->d_BC_globalVars, BC_localVars, isNotInitialTimeStep);

    delete_CustomBCs( d_ice->d_BC_globalVars, BC_localVars );


    //__________________________________
    // compute sp_vol_CC
    for (unsigned int m = 0; m < numALLMatls; m++)   {
      for (CellIterator iter=patch->getExtraCellIterator();!iter.done();iter++){
        const IntVector& c = *iter;
        sp_vol_new[m][c] = 1.0/rho_micro[m][c];
      }

      Material* matl = m_materialManager->getMaterial( m );
      int indx = matl->getDWIndex();
      setSpecificVolBC(sp_vol_new[m], "SpecificVol", false,rho_CC_new[m],vol_frac[m],
                       patch,m_materialManager, indx);
    }
    //__________________________________
    //  compute f_theta
    //  Trace gas enclosed by a solid deforms with its host: it gets the compressibility of the
    //  cell's other matls.  Cells with a face open to real gas keep the gas's own.
    const IntVector nbr[6] = { IntVector(1,0,0), IntVector(-1,0,0), IntVector(0,1,0),
                               IntVector(0,-1,0), IntVector(0,0,1), IntVector(0,0,-1) };

    //  ICE matl m was a trace at the previous step in c and its face neighbors
    auto enclosedTrace = [&]( unsigned int m, const IntVector& c ){
      const constCCVariable<double>& vf = vol_frac_old[m];
      const IntVector lo = vf.getLowIndex();
      const IntVector hi = vf.getHighIndex();
      if( vf[c] >= traceVolFrac ){
        return false;
      }
      for( int f = 0; f < 6; f++ ){
        const IntVector n = c + nbr[f];
        if( n.x() < lo.x() || n.y() < lo.y() || n.z() < lo.z() ||
            n.x() >= hi.x() || n.y() >= hi.y() || n.z() >= hi.z() ){
          continue;                 // beyond the ghost layer
        }
        if( vf[n] >= traceVolFrac ){
          return false;
        }
      }
      return true;
    };

    std::vector<double> isEnclosed(numALLMatls);   // enclosed weight, 0..1

    for (CellIterator iter=patch->getExtraCellIterator();!iter.done();iter++){
      const IntVector& c = *iter;

      double sumKappaHost   = 0.0;    // sum of vol_frac*kappa over the host matls
      double sumVolFracHost = 0.0;
      bool   hasEnclosed    = false;

      for (unsigned int m = 0; m < numALLMatls; m++) {
        kappa[m][c] = sp_vol_new[m][c]/(speedSound[m][c]*speedSound[m][c]);

        //  donorAcceptor: the placeholder's weight, otherwise the neighbor test
        if( usePlaceholder ){
          isEnclosed[m] = ( ice_matl[m] && solidInterior[c] > 0.5 ) ?
                          placeholderWeight( vol_frac[m][c] )*( 1.0 - wReal_CC[c] ) : 0.0;
        } else {
          isEnclosed[m] = ( ice_matl[m] && vol_frac[m][c] < traceVolFrac &&
                            enclosedTrace( m, c ) ) ? 1.0 : 0.0;
        }
        if( isEnclosed[m] > 0.0 ){
          hasEnclosed = true;
        } else {
          sumKappaHost   += vol_frac[m][c]*kappa[m][c];
          sumVolFracHost += vol_frac[m][c];
        }
      }

      if( hasEnclosed && sumVolFracHost > 0.0 ){
        const double kappaHost = sumKappaHost/sumVolFracHost;
        for (unsigned int m = 0; m < numALLMatls; m++) {
          if( isEnclosed[m] >= 1.0 ){
            kappa[m][c] = kappaHost;
          } else if( isEnclosed[m] > 0.0 ){
            kappa[m][c] = isEnclosed[m]*kappaHost + ( 1.0 - isEnclosed[m] )*kappa[m][c];
          }
        }
      }

      sumKappa[c] = 0.0;
      for (unsigned int m = 0; m < numALLMatls; m++) {
        sumKappa[c] += vol_frac[m][c]*kappa[m][c];
      }
      //  the empty part of an empty cell yields to whatever flows in
      if( emptyCell[c] == 1 ){
        double filled = 0.0;
        for (unsigned int m = 0; m < numALLMatls; m++) {
          filled += vol_frac[m][c];
        }
        sumKappa[c] += ( 1.0 - filled )/press_new[c];
      }
      for (unsigned int m = 0; m < numALLMatls; m++) {
        f_theta[m][c] = vol_frac[m][c]*kappa[m][c]/sumKappa[c];
      }
    }

    //____ BB : B U L L E T   P R O O F I N G----
    //for (unsigned int m = 0; m < numALLMatls; m++) {
    //  Material* matl = m_materialManager->getMaterial( m );
    //  int indx = matl->getDWIndex();
    //  for(CellIterator iter = patch->getCellIterator(); !iter.done(); iter++){
    //    if (isnan(kappa[m][*iter]) || isinf(kappa[m][*iter])) {
    //      ostringstream warn;
    //      warn<<"MPMICE:(L-"<<m<<"):computeEquilibrationPressure, mat "<<indx<<" cell "
    //             << *iter << " kappa = " << kappa[m][*iter]
    //             << " vol_frac = " << vol_frac[m][*iter]
    //             << " sp_vol_new = " << sp_vol_new[m][*iter]
    //             << " speedSound = " << speedSound[m][*iter] << endl;
    //      throw InvalidValue(warn.str(), __FILE__, __LINE__);
    //    }
    //  }
    //}


  }  //patches
}

/* ---------------------------------------------------------------------
 Function~  FSPICE::binaryPressureSearch--
 Purpose:   When the technique for find the equilibration pressure
            craps out then try this method.
 Reference:  Se Numerical Methods by Robert W. Hornbeck.
_____________________________________________________________________*/
void FSPICE::binaryPressureSearch( std::vector<constCCVariable<double> >& Temp,
                                   std::vector<CCVariable<double> >& rho_micro,
                                   std::vector<CCVariable<double> >& vol_frac,
                                   std::vector<CCVariable<double> >& rho_CC_new,
                                   std::vector<CCVariable<double> >& speedSound,
                                   std::vector<double> & dp_drho,
                                   std::vector<double> & dp_de,
                                   std::vector<double> & press_eos,
                                   constCCVariable<double> & press,
                                   CCVariable<double> & press_new,
                                   double press_ref,
                                   std::vector<constCCVariable<double> > & cv,
                                   std::vector<constCCVariable<double> > & gamma,
                                   double convergence_crit,
                                   unsigned int numALLMatls,
                                   int & count,
                                   double & sum,
                                   const std::vector<double> & holdW,
                                   const std::vector<double> & rhoFrozen,
                                   IntVector c )
{
  //  micro density at a trial pressure, held as in the Newton iteration
  auto held = [&]( unsigned int m, double rhoEOS ) -> double {
    const double w = holdW[m];
    if( w >= 1.0 ){
      return rhoFrozen[m];
    }
    return ( w > 0.0 ) ? 1.0/( w/rhoFrozen[m] + ( 1.0 - w )/rhoEOS ) : rhoEOS;
  };
  // Start over for this cell using a binary search
//  cout << " cell " << c << " Starting binary pressure search "<< endl;
  count = 0;
  bool converged = false;
  double c_2;
  double Pleft=0., Pright=0., Ptemp=0., Pm=0.;
  double rhoMicroR=0., rhoMicroL=0.;
  std::vector<double> vfR(numALLMatls);
  std::vector<double> vfL(numALLMatls);
  Pm = press[c];
  double residual = 1.0;

  while ( count < d_ice->d_max_iter_equilibration && converged == false) {
    count++;
    sum = 0.;
    for (unsigned int m = 0; m < numALLMatls; m++) {
      Material* matl = m_materialManager->getMaterial( m );
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
      MPMMaterial* mpm_matl = dynamic_cast<MPMMaterial*>(matl);
      if(ice_matl){        // ICE
        rho_micro[m][c] = held( m,
          ice_matl->getEOS()->computeRhoMicro(Pm,gamma[m][c],
                                            cv[m][c],Temp[m][c],rho_micro[m][c]) );
      }
      if(mpm_matl){        // MPM
        rho_micro[m][c] = held( m,
          mpm_matl->getConstitutiveModel()->computeRhoMicroCM(
                                       Pm,press_ref,mpm_matl,Temp[m][c],rho_micro[m][c]) );
      }
      vol_frac[m][c] = rho_CC_new[m][c]/rho_micro[m][c];
      sum += vol_frac[m][c];
    }  // loop over matls

    residual = 1. - sum;

    if(fabs(residual) <= convergence_crit){
      converged = true;
      press_new[c] = Pm;
      //__________________________________
      // Find the speed of sound at ijk
      // needed by eos and the the explicit
      // del pressure function
      //feclearexcept(FE_ALL_EXCEPT);
      for (unsigned int m = 0; m < numALLMatls; m++)  {
        Material* matl = m_materialManager->getMaterial( m );
        ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
        MPMMaterial* mpm_matl = dynamic_cast<MPMMaterial*>(matl);
        if(ice_matl){       // ICE
          ice_matl->getEOS()->computePressEOS(rho_micro[m][c],gamma[m][c],
                                              cv[m][c],Temp[m][c],press_eos[m],
                                              dp_drho[m],dp_de[m]);
          c_2 = dp_drho[m] + dp_de[m] *
                     (press_eos[m]/(rho_micro[m][c]*rho_micro[m][c]));
        }
        if(mpm_matl){       // MPM
           mpm_matl->getConstitutiveModel()->
                computePressEOSCM(rho_micro[m][c],press_eos[m],press_ref,
                                  dp_drho[m],c_2,mpm_matl,Temp[m][c]);
        }
        speedSound[m][c] = sqrt(c_2);     // Isentropic speed of sound

        //____ BB : B U L L E T   P R O O F I N G----
        // catch inf and nan speed sound values
        //if (fetestexcept(FE_INVALID) != 0 || c_2 == 0.0) {
        //  ostringstream warn;
        //  warn<<"ERROR FSPICE::binaryPressSearch, mat= "<< m << " cell= "
        //      << c << " sound speed is imaginary.\n";
        //  warn << "speedSound = " << speedSound[m][c] << " c_2 = " << c_2
        //       << " press_eos = " << press_eos[m]
        //       << " dp_drho = " << dp_drho[m]
        //       << " dp_de = " << dp_de[m]
        //       << " rho_micro = " << rho_micro[m][c] << " Temp = " << Temp[m][c] << endl;
        //  throw ProblemSetupException(warn.str(), __FILE__, __LINE__ );
        //}
      }
    }
    // Initial guess
    if(count == 1){
      Pleft = DBL_EPSILON;
      Pright=1.0/DBL_EPSILON;
      Ptemp = .5*(Pleft + Pright);
    }

    double sumR=0., sumL=0.;
    for (unsigned int m = 0; m < numALLMatls; m++) {
      Material* matl = m_materialManager->getMaterial( m );
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
      MPMMaterial* mpm_matl = dynamic_cast<MPMMaterial*>(matl);

      if(ice_matl){        //  ICE
        rhoMicroR = held( m, ice_matl->getEOS()->
         computeRhoMicro(Pright,gamma[m][c],cv[m][c],Temp[m][c],rho_micro[m][c]) );
        rhoMicroL = held( m, ice_matl->getEOS()->
         computeRhoMicro(Pleft, gamma[m][c],cv[m][c],Temp[m][c],rho_micro[m][c]) );
      }
      if(mpm_matl){        //  MPM
        rhoMicroR = held( m,
          mpm_matl->getConstitutiveModel()->computeRhoMicroCM(
                                       Pright,press_ref,mpm_matl,Temp[m][c],rho_micro[m][c]) );
        rhoMicroL = held( m,
          mpm_matl->getConstitutiveModel()->computeRhoMicroCM(
                                       Pleft, press_ref,mpm_matl,Temp[m][c],rho_micro[m][c]) );
      }
      vfR[m] = rho_CC_new[m][c]/rhoMicroR;
      vfL[m] = rho_CC_new[m][c]/rhoMicroL;
      sumR += vfR[m];
      sumL += vfL[m];

//      cout << "matl: " << m << " vol_frac_L: " << vfL[m] << " vol_frac_R: " << vfR[m]
//           << " rho_CC: " << rho_CC_new[m][c] << " rho_micro_L: " << rhoMicroL << " rhoMicroR: " << rhoMicroR << endl;
    }  // all matls


//    cout << "Pm = " << Pm << "\t P_L: " << Pleft << "\t P_R: " << Pright << "\t 1.-sum " << residual << " \t sumR: " << sumR << " \t sumL " << sumL << endl;

    //__________________________________
    //  come up with a new guess
    double prod = (1.- sumR)*(1. - sumL);
    if(prod < 0.){
      Ptemp = Pleft;
      Pleft = .5*(Pleft + Pright);
    }else{
      Pright = Pleft;
      Pleft  = Ptemp;
      Pleft  = 0.5 * (Pleft + Pright);
    }
    Pm = .5*(Pleft + Pright);
 //   cout << setprecision(15);

  }   // end of converged

#ifdef D_STRICT
  if (count >= d_ice->d_max_iter_equilibration) {
    ostringstream desc;
    desc << "**ERROR** Binary pressure search failed to converge in cell" << c << endl;
    throw ConvergenceFailure(desc.str(), d_ice->d_max_iter_equilibration,
                             fabs(residual), convergence_crit, __FILE__, __LINE__);
  }
#else
  if (count >= d_ice->d_max_iter_equilibration) {
    cout << "**WARNING** Binary pressure search failed to converge in cell " << c << " after "
         << d_ice->d_max_iter_equilibration << " iterations.  Final residual is "
         << fabs(residual) << " and convergence tolerance is " << convergence_crit << endl;
    cout << "  Continuing with unconverged value of pressure = " << Pm << endl;
    press_new[c] = Pm;
    //__________________________________
    // Find the speed of sound at ijk
    // needed by eos and the the explicit
    // del pressure function
    for (unsigned int m = 0; m < numALLMatls; m++)  {
      Material* matl = m_materialManager->getMaterial( m );
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
      MPMMaterial* mpm_matl = dynamic_cast<MPMMaterial*>(matl);
      if(ice_matl){       // ICE
        ice_matl->getEOS()->computePressEOS(rho_micro[m][c],gamma[m][c],
                                            cv[m][c],Temp[m][c],press_eos[m],
                                            dp_drho[m],dp_de[m]);
        c_2 = dp_drho[m] + dp_de[m] *
                     (press_eos[m]/(rho_micro[m][c]*rho_micro[m][c]));
      }
      if(mpm_matl){       // MPM
        mpm_matl->getConstitutiveModel()->
                computePressEOSCM(rho_micro[m][c],press_eos[m],press_ref,
                                  dp_drho[m],c_2,mpm_matl,Temp[m][c]);
      }
      speedSound[m][c] = sqrt(c_2);     // Isentropic speed of sound
      cout << "    Material " << m << " vol. frac = " << vol_frac[m][c]
           << " rho = " << rho_micro[m][c] << " press = " << press_eos[m]
           << " dp_drho = " << dp_drho[m] << " c^2 = " << c_2 << endl;
    }
  }
#endif
}
