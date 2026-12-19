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

#include <CCA/Components/ICE/BoundaryConditions/sine.h>
#include <CCA/Components/ICE/EOS/EquationOfState.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/Parallel/Parallel.h>
#include <Core/ProblemSpec/ProblemSpec.h>
#include <Core/Util/DebugStream.h>

#include <algorithm>
#include <cmath>

using namespace std;

namespace Uintah {
//__________________________________
//  To turn on couts
//  setenv SCI_DEBUG "ICE_BC_CC:+"
static Uintah::DebugStream cout_doing("ICE_BC_CC", false);

//______________________________________________________________________
//  What the Sine BC fetches and computes in one task
class SineState : public CustomBC_TaskState {
public:
  bool   setCC   = false;         // set the CC variables in this task
  bool   setTemp = false;         // set the temperature in this task
  double change  = 0.0;           // A sin( omega t )
  constCCVariable<double> press_CC;
  constCCVariable<double> rho_CC;
};

/* ______________________________________________________________________
 Function~  SineBC--
 Purpose~   read the SINE_BC block.  The factory makes a SineBC only when
            a face uses BCType var = "Sine".
 ______________________________________________________________________  */
SineBC::SineBC( const ProblemSpecP & prob_spec,
                MaterialManagerP   & materialManager ) :
  CustomBC( "Sine", materialManager )
{
  ProblemSpecP grid_ps = prob_spec->findBlock( "Grid" );
  ProblemSpecP bc_ps   = grid_ps->findBlock( "BoundaryConditions" );
  ProblemSpecP sine    = bc_ps->findBlock( "SINE_BC" );

  if( !sine ){
    string warn = "ERROR:\n Inputs:Boundary Conditions: Cannot find SINE_BC block";
    throw ProblemSetupException( warn, __FILE__, __LINE__ );
  }
  sine->require( "omega",              d_omega );
  sine->require( "A",                  d_A );
  sine->require( "reference_pressure", d_p_ref );
  sine->require( "reference_velocity", d_vel_ref );

  //__________________________________
  //  the ICE material of the BC: <material>, or the first ICE material.
  //  Its properties come from the ICEMaterial, not <MaterialProperties>:
  //  on a restart that block is in the checkpoint's timestep.xml, not in
  //  prob_spec.
  //  getMaterialByName(), not parseAndLookupMaterial(): that ignores the
  //  name when there is only one material, so a misspelled name would pass.
  if( sine->findBlock( "material" ) ){
    string matlName;
    sine->get( "material", matlName );
    matlName.erase( remove( matlName.begin(), matlName.end(), '\"' ), matlName.end() );

    Material* matl = materialManager->getMaterialByName( matlName );

    if( !matl ){
      string warn = "ERROR:\n Inputs:Boundary Conditions: <SINE_BC><material>: there is no material named (" + matlName + ")";
      throw ProblemSetupException( warn, __FILE__, __LINE__ );
    }

    d_ice_matl = dynamic_cast<ICEMaterial*>( matl );

    if( !d_ice_matl ){
      string warn = "ERROR:\n Inputs:Boundary Conditions: <SINE_BC><material> " + matlName + " is not an ICE material";
      throw ProblemSetupException( warn, __FILE__, __LINE__ );
    }
  }
  else {
    d_ice_matl = (ICEMaterial*) materialManager->getMaterial( "ICE", 0 );
    proc0cout << "WARNING: <SINE_BC> has no <material>: the Sine BC uses the first ICE material, "
              << d_ice_matl->getName() << endl;
  }
  d_matl_indx = d_ice_matl->getDWIndex();
  d_gamma     = d_ice_matl->getGamma();
  d_cv        = d_ice_matl->getSpecificHeat();

  bulletproofing( bc_ps, d_ice_matl );

  d_press_matl = scinew MaterialSubset();
  d_press_matl->add( 0 );
  d_press_matl->addReference();
}

//______________________________________________________________________
//
SineBC::~SineBC()
{
  if( d_press_matl && d_press_matl->removeReference() ){
    delete d_press_matl;
  }
}

//______________________________________________________________________
//
bool SineBC::handles( const string & bcKind ) const
{
  return ( bcKind == "Sine" );
}

/* ______________________________________________________________________
 Function~  addRequires--
 Purpose~   the temperature BC needs the pressure
 ______________________________________________________________________  */
void SineBC::addRequires( Task                 * t,
                          const TaskName         where,
                          ICELabel             * lb,
                          const MaterialSubset * /* ice_matls */,
                          const bool             /* recursiveTask */ ) const
{
  cout_doing << "Doing SineBC::addRequires: \t\t" << t->getName() << " " << where << endl;

  Ghost::GhostType  gn  = Ghost::None;
  Task::MaterialDomainSpec oims = Task::OutOfDomain;  // outside of ice matlSet.

  if( where == TaskName::CC_Exchange || where == TaskName::Advection ){
    t->requiresVar( Task::NewDW, lb->press_CCLabel, d_press_matl, oims, gn, 0 );
  }
}

/*______________________________________________________________________
 Function~  getVars--
 Purpose~   fetch the pressure and density for the temperature BC.  Always
            returns a state: the FC velocities are set in every task.
______________________________________________________________________ */
unique_ptr<CustomBC_TaskState> SineBC::getVars( const CustomBC_TaskInfo & info ) const
{
  unique_ptr<SineState> state = make_unique<SineState>();

  Ghost::GhostType  gn  = Ghost::None;
  const TaskName    where = info.where;

  if( where == TaskName::EqPress               || where == TaskName::update_press_CC     ||
      where == TaskName::implicitPressureSolve || where == TaskName::imp_update_press_CC ){
    state->setCC = true;
  }
  else if( where == TaskName::CC_Exchange || where == TaskName::Advection ){
    state->setCC   = true;
    state->setTemp = true;
    info.new_dw->get( state->press_CC, info.lb->press_CCLabel, 0, info.patch, gn, 0 );
    info.new_dw->get( state->rho_CC,   info.lb->rho_CCLabel,   d_matl_indx, info.patch, gn, 0 );
  }
  return state;
}

/*______________________________________________________________________
 Function~  preprocess--
 Purpose~   A sin( omega t ), t = simulation time at the start of the timestep
______________________________________________________________________ */
void SineBC::preprocess( const CustomBC_TaskInfo & info,
                         CustomBC_TaskState      * state ) const
{
  SineState* s = static_cast<SineState*>( state );
  const double t = info.simTime;
  s->change = d_A * sin( d_omega * t );
}

/*_________________________________________________________________
 Function~ setVelocity_CC--
 Purpose~  only alter the velocity in the directions that the
           reference velocity is non-zero
___________________________________________________________________*/
int SineBC::setVelocity_CC( const Patch          * patch,
                            const Patch::FaceType  face,
                            CCVariable<Vector>   & vel_CC,
                            const string         & desc,
                            Iterator             & bound_ptr,
                            const string         & /* bcKind */,
                            const Vector         & /* bcValue */,
                            CustomBC_TaskState   * state ) const
{
  const SineState* s = static_cast<SineState*>( state );

  if( !s->setCC || desc != "Velocity" ){
    return 0;
  }
  cout_doing << "    Vel_CC (Sine) \t\t" << patch->getFaceName( face ) << endl;

  const double change = s->change;
  Vector smallNum( 1e-100 );
  Vector one_or_zero = d_vel_ref/( d_vel_ref + smallNum );

  for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
    IntVector c = *bound_ptr;
    vel_CC[c].x( d_vel_ref.x() + one_or_zero.x() * change );
    vel_CC[c].y( d_vel_ref.y() + one_or_zero.y() * change );
    vel_CC[c].z( d_vel_ref.z() + one_or_zero.z() * change );
  }
  return bound_ptr.size();
}

/*_________________________________________________________________
 Function~ setTemperature_CC--
 Purpose~  temperature from press_CC and rho_CC with the material's EOS.
           It is computed here, not in preprocess(): in the Advection task
           rho_CC is the task's own density, whose BCs are set after
           preprocess() and before the temperature BCs.
___________________________________________________________________*/
int SineBC::setTemperature_CC( const Patch          * patch,
                               const Patch::FaceType  face,
                               CCVariable<double>   & temp_CC,
                               Iterator             & bound_ptr,
                               const string         & /* bcKind */,
                               const double           /* bcValue */,
                               CustomBC_TaskState   * state ) const
{
  const SineState* s = static_cast<SineState*>( state );

  if( !s->setTemp ){
    return 0;
  }
  cout_doing << "    Temp_CC (Sine) \t\t" << patch->getFaceName( face ) << endl;

  EquationOfState* eos = d_ice_matl->getEOS();

  const constCCVariable<double> & press_CC = s->press_CC;
  const constCCVariable<double> & rho_CC   = s->rho_CC;

  for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
    IntVector c = *bound_ptr;
    temp_CC[c] = eos->computeTemp( press_CC[c], d_gamma, d_cv, rho_CC[c] );
  }
  return bound_ptr.size();
}

/*_________________________________________________________________
 Function~ setPressure_CC--
___________________________________________________________________*/
int SineBC::setPressure_CC( const Patch          * patch,
                            const Patch::FaceType  face,
                            CCVariable<double>   & press_CC,
                            Iterator             & bound_ptr,
                            const string         & /* bcKind */,
                            const double           /* bcValue */,
                            CustomBC_TaskState   * state ) const
{
  const SineState* s = static_cast<SineState*>( state );

  if( !s->setCC ){
    return 0;
  }
  cout_doing << "    press_CC (Sine) \t\t" << patch->getFaceName( face ) << endl;

  const double change = s->change;

  for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
    IntVector c = *bound_ptr;
    press_CC[c] = d_p_ref + change;
  }
  return bound_ptr.size();
}

/*______________________________________________________________________
 Function~  setVelocity_FC_T--
 Purpose~   the face-centered velocity normal to the face
 ______________________________________________________________________*/
template<class T>
int SineBC::setVelocity_FC_T( const Patch          * patch,
                              const Patch::FaceType  face,
                              T                    & vel_FC,
                              Iterator             & bound_ptr,
                              CustomBC_TaskState   * state ) const
{
  const SineState* s = static_cast<SineState*>( state );

  //__________________________________
  // on (x,y,z)minus faces move in one cell
  IntVector oneCell( 0,0,0 );

  if( (face == Patch::xminus) ||
      (face == Patch::yminus) ||
      (face == Patch::zminus) ){
    oneCell = patch->faceDirection( face );
  }
  Vector one_or_zero = oneCell.asVector();

  //__________________________________
  //  set one or zero flags
  double x_one_zero = fabs( one_or_zero.x() );
  double y_one_zero = fabs( one_or_zero.y() );
  double z_one_zero = fabs( one_or_zero.z() );

  const double change = s->change;

  for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
    IntVector c = *bound_ptr - oneCell;

    Vector vel( 0.0,0.0,0.0 );
    vel.x( d_vel_ref.x() + change );
    vel.y( d_vel_ref.y() + change );
    vel.z( d_vel_ref.z() + change );

    vel_FC[c] = x_one_zero * vel.x()
              + y_one_zero * vel.y()
              + z_one_zero * vel.z();
  }
  return bound_ptr.size();
}

//______________________________________________________________________
//
int SineBC::setVelocity_FC( const Patch          * patch,
                            const Patch::FaceType  face,
                            SFCXVariable<double> & vel_FC,
                            Iterator             & bound_ptr,
                            const string         & /* bcKind */,
                            const double           /* bcValue */,
                            CustomBC_TaskState   * state ) const
{
  return setVelocity_FC_T( patch, face, vel_FC, bound_ptr, state );
}

//______________________________________________________________________
//
int SineBC::setVelocity_FC( const Patch          * patch,
                            const Patch::FaceType  face,
                            SFCYVariable<double> & vel_FC,
                            Iterator             & bound_ptr,
                            const string         & /* bcKind */,
                            const double           /* bcValue */,
                            CustomBC_TaskState   * state ) const
{
  return setVelocity_FC_T( patch, face, vel_FC, bound_ptr, state );
}

//______________________________________________________________________
//
int SineBC::setVelocity_FC( const Patch          * patch,
                            const Patch::FaceType  face,
                            SFCZVariable<double> & vel_FC,
                            Iterator             & bound_ptr,
                            const string         & /* bcKind */,
                            const double           /* bcValue */,
                            CustomBC_TaskState   * state ) const
{
  return setVelocity_FC_T( patch, face, vel_FC, bound_ptr, state );
}

//______________________________________________________________________
//
bool SineBC::isPressureDirichlet() const
{
  return true;
}

}  // using namespace Uintah
