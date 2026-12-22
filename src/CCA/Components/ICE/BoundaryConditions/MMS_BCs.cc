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

#include <CCA/Components/ICE/BoundaryConditions/MMS_BCs.h>
#include <CCA/Components/ICE/EOS/EquationOfState.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/ProblemSpec/ProblemSpec.h>
#include <Core/Util/DebugStream.h>

#include <cmath>

using namespace std;

namespace Uintah {
//__________________________________
//  To turn on couts
//  setenv SCI_DEBUG "MMS_DOING_COUT:+"
static DebugStream cout_doing( "MMS_DOING_COUT", false );

//______________________________________________________________________
//  What the MMS_1 BC fetches and computes in one task
class MMS_State : public CustomBC_TaskState {
public:
  bool   setCC   = false;         // set the CC variables in this task
  bool   setTemp = false;         // set the temperature in this task
  double t       = 0.0;           // simTime + delT
  constCCVariable<double> press_CC;
  constCCVariable<double> rho_CC;
};

/* ______________________________________________________________________
 Function~  MMS_BC--
 Purpose~   read A from the manufactured solution.  The factory makes an
            MMS_BC only when a face uses BCType var = "MMS_1".
 ______________________________________________________________________  */
MMS_BC::MMS_BC( const ProblemSpecP & prob_spec,
                MaterialManagerP   & materialManager ) :
  CustomBC( "MMS_1", materialManager )
{
  //__________________________________
  //  A, from <CFD><ICE><customInitialization><manufacturedSolution>;
  //  SPICE reads the ICE options from <CFD><SPICE>
  ProblemSpecP cfd_ps = prob_spec->findBlock( "CFD" );
  ProblemSpecP ice_ps = nullptr;

  if( cfd_ps ){
    ice_ps = cfd_ps->findBlock( "ICE" );

    if( !ice_ps ){
      ice_ps = cfd_ps->findBlock( "SPICE" );
    }
  }

  ProblemSpecP mms_ps = nullptr;

  if( ice_ps && ice_ps->findBlock( "customInitialization" ) ){
    mms_ps = ice_ps->findBlock( "customInitialization" )->findBlock( "manufacturedSolution" );
  }

  if( !mms_ps ){
    string warn = "ERROR:\n Inputs:Boundary Conditions: the MMS_1 BC needs "
                  "<CFD><ICE><customInitialization><manufacturedSolution>";
    throw ProblemSetupException( warn, __FILE__, __LINE__ );
  }
  mms_ps->require( "A", d_A );

  //__________________________________
  //  the first ICE material.  Its properties come from the ICEMaterial,
  //  not <MaterialProperties>: on a restart that block is in the
  //  checkpoint's timestep.xml, not in prob_spec.
  d_ice_matl  = (ICEMaterial*) materialManager->getMaterial( "ICE", 0 );
  d_matl_indx = d_ice_matl->getDWIndex();
  d_gamma     = d_ice_matl->getGamma();
  d_viscosity = d_ice_matl->getDynViscosity();
  d_cv        = d_ice_matl->getSpecificHeat();

  ProblemSpecP grid_ps = prob_spec->findBlock( "Grid" );
  ProblemSpecP bc_ps   = grid_ps->findBlock( "BoundaryConditions" );

  bulletproofing( bc_ps, d_ice_matl );

  d_press_matl = scinew MaterialSubset();
  d_press_matl->add( 0 );
  d_press_matl->addReference();
}

//______________________________________________________________________
//
MMS_BC::~MMS_BC()
{
  if( d_press_matl && d_press_matl->removeReference() ){
    delete d_press_matl;
  }
}

//______________________________________________________________________
//
bool MMS_BC::handles( const string & bcKind ) const
{
  return ( bcKind == "MMS_1" );
}

/* ______________________________________________________________________
 Function~  addRequires--
 Purpose~   the temperature BC needs the pressure
 ______________________________________________________________________  */
void MMS_BC::addRequires( Task                 * t,
                          const TaskName         where,
                          ICELabel             * lb,
                          const MaterialSubset * /* ice_matls */,
                          const bool             /* recursiveTask */ ) const
{
  cout_doing << "Doing MMS_BC::addRequires: \t\t" << t->getName() << " " << where << endl;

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
unique_ptr<CustomBC_TaskState>
MMS_BC::getVars( const CustomBC_TaskInfo & info ) const
{
  unique_ptr<MMS_State> state = make_unique<MMS_State>();

  Ghost::GhostType  gn  = Ghost::None;
  const TaskName    where = info.where;

  if( where == TaskName::EqPress || where == TaskName::update_press_CC ){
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
 Purpose~   t = simulation time at the end of the timestep
______________________________________________________________________ */
void MMS_BC::preprocess( const CustomBC_TaskInfo & info,
                         CustomBC_TaskState      * state ) const
{
  MMS_State* s = static_cast<MMS_State*>( state );
  s->t = info.simTime + info.delT;
}

/*_________________________________________________________________
 Function~ setVelocity_CC--
___________________________________________________________________*/
int MMS_BC::setVelocity_CC( const Patch          * patch,
                            const Patch::FaceType  face,
                            CCVariable<Vector>   & vel_CC,
                            const string         & desc,
                            Iterator             & bound_ptr,
                            const string         & /* bcKind */,
                            const Vector         & /* bcValue */,
                            CustomBC_TaskState   * state ) const
{
  const MMS_State* s = static_cast<MMS_State*>( state );

  if( !s->setCC || desc != "Velocity" ){
    return 0;
  }
  cout_doing << "Setting Vel_MMS on face " << face << endl;

  const double nu = d_viscosity;
  const double A  = d_A;
  const double t  = s->t;

  for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
    IntVector c = *bound_ptr;
    Point pt = patch->cellPosition( c );
    double x = pt.x();
    double y = pt.y();

    vel_CC[c].x( 1.0 - A * cos(x-t) * sin(y -t) * exp(-2.0*nu*t) );
    vel_CC[c].y( 1.0 + A * sin(x-t) * cos(y -t) * exp(-2.0*nu*t) );
    vel_CC[c].z( 0.0 );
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
int MMS_BC::setTemperature_CC( const Patch          * /* patch */,
                               const Patch::FaceType  face,
                               CCVariable<double>   & temp_CC,
                               Iterator             & bound_ptr,
                               const string         & /* bcKind */,
                               const double           /* bcValue */,
                               CustomBC_TaskState   * state ) const
{
  const MMS_State* s = static_cast<MMS_State*>( state );

  if( !s->setTemp ){
    return 0;
  }
  cout_doing << "Setting Temp_MMS on face " << face << endl;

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
int MMS_BC::setPressure_CC( const Patch          * patch,
                            const Patch::FaceType  face,
                            CCVariable<double>   & press_CC,
                            Iterator             & bound_ptr,
                            const string         & /* bcKind */,
                            const double           /* bcValue */,
                            CustomBC_TaskState   * state ) const
{
  const MMS_State* s = static_cast<MMS_State*>( state );

  if( !s->setCC ){
    return 0;
  }
  cout_doing << "Setting press_MMS_BC on face " << face << endl;

  const double nu    = d_viscosity;
  const double A     = d_A;
  const double t     = s->t;
  const double p_ref = 101325;

  for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
    IntVector c = *bound_ptr;
    Point pt = patch->cellPosition( c );
    double x = pt.x();
    double y = pt.y();

    press_CC[c] = p_ref - A*A/4.0 * exp(-4.0*nu*t)
               *( cos(2.0*(x-t)) + cos(2.0*(y-t)) );
  }
  return bound_ptr.size();
}

/*______________________________________________________________________
 Function~  setVelocity_FC_T--
 Purpose~   the face-centered velocity normal to the face
 ______________________________________________________________________*/
template<class T>
int MMS_BC::setVelocity_FC_T( const Patch          * patch,
                              const Patch::FaceType  face,
                              T                    & vel_FC,
                              Iterator             & bound_ptr,
                              CustomBC_TaskState   * state ) const
{
  const MMS_State* s = static_cast<MMS_State*>( state );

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

  const Vector dx = patch->dCell();
  const double nu = d_viscosity;
  const double A  = d_A;
  const double t  = s->t;

  for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
    IntVector c = *bound_ptr - oneCell;
    Point pt = patch->cellPosition( c );
    double x_CC = pt.x();
    double y_CC = pt.y();

    double x_FC = x_CC - (dx.x()/2) * x_one_zero;
    double y_FC = y_CC - (dx.y()/2) * y_one_zero;

    Vector vel( 0.0,0.0,0.0 );
    vel.x( 1.0 - A * cos(x_FC -t) * sin(y_FC -t) * exp(-2.0*nu*t) );
    vel.y( 1.0 + A * sin(x_FC -t) * cos(y_FC -t) * exp(-2.0*nu*t) );

    vel_FC[c] = x_one_zero * vel.x()
              + y_one_zero * vel.y()
              + z_one_zero * vel.z();
  }
  return bound_ptr.size();
}

//______________________________________________________________________
//
int MMS_BC::setVelocity_FC( const Patch          * patch,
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
int MMS_BC::setVelocity_FC( const Patch          * patch,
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
int MMS_BC::setVelocity_FC( const Patch          * patch,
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
bool MMS_BC::isPressureDirichlet() const
{
  return false;
}

}  // using namespace Uintah
