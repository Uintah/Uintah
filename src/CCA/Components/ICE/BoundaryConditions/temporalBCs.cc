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

#include <CCA/Components/ICE/BoundaryConditions/temporalBCs.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/ProblemSpec/ProblemSpec.h>
#include <Core/Util/DebugStream.h>

#include <algorithm>

using namespace std;

namespace Uintah {
//__________________________________
//  To turn on couts
//  setenv SCI_DEBUG "ICE_BC_CC:+"
static DebugStream cout_doing( "ICE_BC_CC", false );

//______________________________________________________________________
//  What the temporal BC computes in one task
class TemporalState : public CustomBC_TaskState {
public:
  bool   setCC = false;           // set the CC variables in this task
  double t     = 0.0;             // simTime + delT; simTime in EqPress
};

/* ______________________________________________________________________
 Function~  TemporalBC--
 Purpose~   read the TEMPORAL_BC block.  The factory makes a TemporalBC
            only when a face uses BCType var = "TemporalBC".
 ______________________________________________________________________  */
TemporalBC::TemporalBC( const ProblemSpecP & prob_spec,
                        MaterialManagerP   & materialManager ) :
  CustomBC( "TemporalBC", materialManager )
{
  ProblemSpecP grid_ps     = prob_spec->findBlock( "Grid" );
  ProblemSpecP bc_ps       = grid_ps->findBlock( "BoundaryConditions" );
  ProblemSpecP temporal_ps = bc_ps->findBlock( "TEMPORAL_BC" );

  if( !temporal_ps ){
    string warn = "ERROR:\n Inputs:Boundary Conditions: Cannot find TEMPORAL_BC block";
    throw ProblemSetupException( warn, __FILE__, __LINE__ );
  }

  //__________________________________
  //  the ICE material of the BC: <material>, or the first ICE material
  if( temporal_ps->findBlock( "material" ) ){
    string matlName;
    temporal_ps->get( "material", matlName );
    matlName.erase( remove( matlName.begin(), matlName.end(), '\"' ), matlName.end() );

    Material* matl = materialManager->getMaterialByName( matlName );

    if( !matl ){
      string warn = "ERROR:\n Inputs:Boundary Conditions: <TEMPORAL_BC><material>: there is no material named (" + matlName + ")";
      throw ProblemSetupException( warn, __FILE__, __LINE__ );
    }

    d_ice_matl = dynamic_cast<ICEMaterial*>( matl );

    if( !d_ice_matl ){
      string warn = "ERROR:\n Inputs:Boundary Conditions: <TEMPORAL_BC><material> " + matlName + " is not an ICE material";
      throw ProblemSetupException( warn, __FILE__, __LINE__ );
    }
  }
  else {
    d_ice_matl = (ICEMaterial*) materialManager->getMaterial( "ICE", 0 );
  }
  d_matl_indx = d_ice_matl->getDWIndex();

  bulletproofing( bc_ps, d_ice_matl );

  //__________________________________
  //  remove when the set functions are implemented
  string warn = "ERROR:\n Inputs:Boundary Conditions: TemporalBC is not implemented yet";
  throw ProblemSetupException( warn, __FILE__, __LINE__ );
}

//______________________________________________________________________
//
TemporalBC::~TemporalBC()
{
}

//______________________________________________________________________
//
bool TemporalBC::handles( const string & bcKind ) const
{
  return ( bcKind == "TemporalBC" );
}

/* ______________________________________________________________________
 Function~  addRequires--
 Purpose~   nothing yet: add the variables the profile needs
 ______________________________________________________________________  */
void TemporalBC::addRequires( Task                 * t,
                              const TaskName         where,
                              ICELabel             * /* lb */,
                              const MaterialSubset * /* ice_matls */,
                              const bool             /* recursiveTask */ ) const
{
  cout_doing << "Doing TemporalBC::addRequires: \t\t" << t->getName() << " " << where << endl;
}

/*______________________________________________________________________
 Function~  getVars--
 Purpose~   which tasks set the CC variables.  Always returns a state:
            the FC velocities are set in every task.
______________________________________________________________________ */
unique_ptr<CustomBC_TaskState>
TemporalBC::getVars( const CustomBC_TaskInfo & info ) const
{
  unique_ptr<TemporalState> state = make_unique<TemporalState>();

  const TaskName where = info.where;

  if( where == TaskName::EqPress               || where == TaskName::update_press_CC     ||
      where == TaskName::implicitPressureSolve || where == TaskName::imp_update_press_CC ||
      where == TaskName::CC_Exchange           || where == TaskName::Advection ){
    state->setCC = true;
  }
  return state;
}

/*______________________________________________________________________
 Function~  preprocess--
 Purpose~   t = simTime + delT; EqPress doesn't include delT
______________________________________________________________________ */
void TemporalBC::preprocess( const CustomBC_TaskInfo & info,
                             CustomBC_TaskState      * state ) const
{
  TemporalState* s = static_cast<TemporalState*>( state );

  if( info.where == TaskName::EqPress ){
    s->t = info.simTime;
  }
  else{
    s->t = info.simTime + info.delT;
  }
}

/*_________________________________________________________________
 Function~ setVelocity_CC--
 Purpose~  not implemented: sets nothing
___________________________________________________________________*/
int TemporalBC::setVelocity_CC( const Patch          * patch,
                                const Patch::FaceType  face,
                                CCVariable<Vector>   & /* vel_CC */,
                                const string         & desc,
                                Iterator             & /* bound_ptr */,
                                const string         & /* bcKind */,
                                const Vector         & /* bcValue */,
                                CustomBC_TaskState   * state ) const
{
  const TemporalState* s = static_cast<TemporalState*>( state );

  if( !s->setCC || desc != "Velocity" ){
    return 0;
  }
  cout_doing << "    Vel_CC (TemporalBC) \t\t" << patch->getFaceName( face ) << endl;
  return 0;
}

/*_________________________________________________________________
 Function~ setTemperature_CC--
 Purpose~  not implemented: sets nothing
___________________________________________________________________*/
int TemporalBC::setTemperature_CC( const Patch          * patch,
                                   const Patch::FaceType  face,
                                   CCVariable<double>   & /* temp_CC */,
                                   Iterator             & /* bound_ptr */,
                                   const string         & /* bcKind */,
                                   const double           /* bcValue */,
                                   CustomBC_TaskState   * state ) const
{
  const TemporalState* s = static_cast<TemporalState*>( state );

  if( !s->setCC ){
    return 0;
  }
  cout_doing << "    Temp_CC (TemporalBC) \t\t" << patch->getFaceName( face ) << endl;
  return 0;
}

/*_________________________________________________________________
 Function~ setPressure_CC--
 Purpose~  not implemented: sets nothing
___________________________________________________________________*/
int TemporalBC::setPressure_CC( const Patch          * patch,
                                const Patch::FaceType  face,
                                CCVariable<double>   & /* press_CC */,
                                Iterator             & /* bound_ptr */,
                                const string         & /* bcKind */,
                                const double           /* bcValue */,
                                CustomBC_TaskState   * state ) const
{
  const TemporalState* s = static_cast<TemporalState*>( state );

  if( !s->setCC ){
    return 0;
  }
  cout_doing << "    press_CC (TemporalBC) \t\t" << patch->getFaceName( face ) << endl;
  return 0;
}

/*______________________________________________________________________
 Function~  setVelocity_FC--
 Purpose~   not implemented: sets nothing.  On the x-, y- and z- faces
            the FC velocity of a boundary cell c is at c - faceDirection.
 ______________________________________________________________________*/
int TemporalBC::setVelocity_FC( const Patch          * /* patch */,
                                const Patch::FaceType  /* face */,
                                SFCXVariable<double> & /* vel_FC */,
                                Iterator             & /* bound_ptr */,
                                const string         & /* bcKind */,
                                const double           /* bcValue */,
                                CustomBC_TaskState   * /* state */ ) const
{
  return 0;
}

//______________________________________________________________________
//
int TemporalBC::setVelocity_FC( const Patch          * /* patch */,
                                const Patch::FaceType  /* face */,
                                SFCYVariable<double> & /* vel_FC */,
                                Iterator             & /* bound_ptr */,
                                const string         & /* bcKind */,
                                const double           /* bcValue */,
                                CustomBC_TaskState   * /* state */ ) const
{
  return 0;
}

//______________________________________________________________________
//
int TemporalBC::setVelocity_FC( const Patch          * /* patch */,
                                const Patch::FaceType  /* face */,
                                SFCZVariable<double> & /* vel_FC */,
                                Iterator             & /* bound_ptr */,
                                const string         & /* bcKind */,
                                const double           /* bcValue */,
                                CustomBC_TaskState   * /* state */ ) const
{
  return 0;
}

//______________________________________________________________________
//
bool TemporalBC::isPressureDirichlet() const
{
  return true;
}

}  // using namespace Uintah
