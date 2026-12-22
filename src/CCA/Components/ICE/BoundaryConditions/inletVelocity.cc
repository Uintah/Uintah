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

#include <CCA/Components/ICE/BoundaryConditions/inletVelocity.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/Grid/Grid.h>
#include <Core/Grid/Level.h>
#include <Core/Math/MiscMath.h>
#include <Core/ProblemSpec/ProblemSpec.h>
#include <Core/Util/DebugStream.h>

#include <algorithm>
#include <cmath>
#include <map>

using namespace std;

namespace Uintah {
//__________________________________
//  To turn on couts
//  setenv SCI_DEBUG "ICE_BC_CC:+,ICE_BC_FC:+"
static DebugStream cout_BC_CC( "ICE_BC_CC", false );
static DebugStream coutBC_FC(  "ICE_BC_FC", false );

//______________________________________________________________________
//  What the inlet velocity BC fetches in one task
class InletVelState : public CustomBC_TaskState {
public:
  bool setCC = false;             // set the CC velocity in this task
  constCCVariable<Vector> vel_CC; // fetched in velFC_Exchange; not used by the set functions
};

/* ______________________________________________________________________
 Function~  InletVelocityBC--
 Purpose~   read the inletVelocity block.  The factory makes an
            InletVelocityBC only when a face uses BCType var =
            "powerLawProfile" or "logLawProfile".
 ______________________________________________________________________  */
InletVelocityBC::InletVelocityBC( const ProblemSpecP & prob_spec,
                                  MaterialManagerP   & materialManager,
                                  const GridP        & grid ) :
  CustomBC( "inletVelocity", materialManager )
{
  ProblemSpecP grid_ps  = prob_spec->findBlock( "Grid" );
  ProblemSpecP bc_ps    = grid_ps->findBlock( "BoundaryConditions" );
  ProblemSpecP inlet_ps = bc_ps->findBlock( "inletVelocity" );

  if( !inlet_ps ){
    string warn = "ERROR:\n Inputs:Boundary Conditions: Cannot find inletVelocity block";
    throw ProblemSetupException( warn, __FILE__, __LINE__ );
  }

  //__________________________________
  //  the BC's kinds and labels
  bool usingPowerLaw = false;
  bool usingLogLaw   = false;

  ProblemSpecP face_ps = bc_ps->findBlock( "Face" );
  for( ; face_ps != nullptr; face_ps = face_ps->findNextBlock( "Face" ) ) {

    ProblemSpecP bc_iter = face_ps->findBlock( "BCType" );
    for( ; bc_iter != nullptr; bc_iter = bc_iter->findNextBlock( "BCType" ) ) {
      map<string,string> bcType;
      bc_iter->getAttributes( bcType );

      if( !handles( bcType["var"] ) ){
        continue;
      }
      if( bcType["label"] != "Velocity" ){
        string warn = "ERROR:\n Inputs:Boundary Conditions: <BCType label = \"" + bcType["label"]
                    + "\" var = \"" + bcType["var"] + "\">: " + bcType["var"] + " is a Velocity BC";
        throw ProblemSetupException( warn, __FILE__, __LINE__ );
      }
      if( bcType["var"] == "powerLawProfile" ){
        usingPowerLaw = true;
      }
      else{
        usingLogLaw = true;
      }
    }
  }

  //__________________________________
  //  the ICE material.  getMaterialByName(), not parseAndLookupMaterial():
  //  that ignores the name when there is only one material, so a
  //  misspelled name would pass.
  string matlName;
  if( !inlet_ps->get( "material", matlName ) ){
    string warn = "ERROR:\n Inputs:Boundary Conditions: <inletVelocity> needs a <material>";
    throw ProblemSetupException( warn, __FILE__, __LINE__ );
  }
  matlName.erase( remove( matlName.begin(), matlName.end(), '\"' ), matlName.end() );

  Material* matl = materialManager->getMaterialByName( matlName );

  if( !matl ){
    string warn = "ERROR:\n Inputs:Boundary Conditions: <inletVelocity><material>: there is no material named (" + matlName + ")";
    throw ProblemSetupException( warn, __FILE__, __LINE__ );
  }

  ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>( matl );

  if( !ice_matl ){
    string warn = "ERROR:\n Inputs:Boundary Conditions: <inletVelocity><material> " + matlName + " is not an ICE material";
    throw ProblemSetupException( warn, __FILE__, __LINE__ );
  }
  d_matl_indx = ice_matl->getDWIndex();

  bulletproofing( bc_ps, ice_matl );

  //__________________________________
  //  computational domain
  BBox b;
  grid->getInteriorSpatialRange( b );
  d_gridMin = b.min();
  d_gridMax = b.max();

  //__________________________________
  //  profile parameters
  d_vonKarman = 0.4;
  d_roughness = 0.0;
  d_exponent  = 0.0;

  inlet_ps->require( "verticalDirection", d_verticalDir );

  if( usingLogLaw ){
    inlet_ps->require( "roughness",         d_roughness );
    inlet_ps->get(     "vonKarmanConstant", d_vonKarman );
  }
  if( usingPowerLaw ){
    inlet_ps->require( "exponent", d_exponent );
  }

  Vector tmp = b.max() - b.min();
  double maxHeight = tmp[ d_verticalDir ];          // default value

  inlet_ps->get( "maxHeight", maxHeight );
  Vector lo   = b.min().asVector();
  d_maxHeight = maxHeight - lo[ d_verticalDir ];
}

//______________________________________________________________________
//
InletVelocityBC::~InletVelocityBC()
{
}

//______________________________________________________________________
//
bool InletVelocityBC::handles( const string & bcKind ) const
{
  return ( bcKind == "powerLawProfile" || bcKind == "logLawProfile" );
}

/* ______________________________________________________________________
 Function~  addRequires--
 Purpose~   vel_CC from the old DataWarehouse, as before; the set
            functions don't use it.
 ______________________________________________________________________  */
void InletVelocityBC::addRequires( Task                 * t,
                                   const TaskName         where,
                                   ICELabel             * lb,
                                   const MaterialSubset * ice_matls,
                                   const bool             recursiveTask ) const
{
  cout_BC_CC << "Doing InletVelocityBC::addRequires: \t\t" << t->getName() << " " << where << endl;

  Ghost::GhostType  gn  = Ghost::None;

  if( where == TaskName::implicitPressureSolve ){
    t->requiresVar( Task::OldDW, lb->vel_CCLabel, ice_matls, gn );
  }
  else if( where == TaskName::velFC_Exchange ){
    Task::WhichDW pOldDW = Task::OldDW;

    if( recursiveTask ){                                      // implicit: the parent's old DW
      pOldDW = Task::ParentOldDW;
    }
    t->requiresVar( pOldDW, lb->vel_CCLabel, ice_matls, gn );
  }
}

/*______________________________________________________________________
 Function~  getVars--
 Purpose~   the CC velocity is set for the BC's material only.  Always
            returns a state: the FC velocities are set in every task.
______________________________________________________________________ */
unique_ptr<CustomBC_TaskState>
InletVelocityBC::getVars( const CustomBC_TaskInfo & info ) const
{
  unique_ptr<InletVelState> state = make_unique<InletVelState>();

  if( info.indx != d_matl_indx ){
    return state;
  }

  const TaskName where = info.where;

  if( where == TaskName::velFC_Exchange ){
    state->setCC = true;

    DataWarehouse* pOldDW = info.old_dw;

    if( info.recursiveTask ){                                 // implicit: the parent's old DW
      pOldDW = info.old_dw->getOtherDataWarehouse( Task::ParentOldDW );
    }
    pOldDW->get( state->vel_CC, info.lb->vel_CCLabel, info.indx, info.patch, Ghost::None, 0 );
  }
  else if( where == TaskName::CC_Exchange || where == TaskName::Advection ){
    state->setCC = true;
  }
  return state;
}

/*_________________________________________________________________
 Function~ setVelocity_CC--
 Purpose~  the component normal to the face follows the profile; the
           other components are bcValue's
___________________________________________________________________*/
int InletVelocityBC::setVelocity_CC( const Patch          * patch,
                                     const Patch::FaceType  face,
                                     CCVariable<Vector>   & vel_CC,
                                     const string         & desc,
                                     Iterator             & bound_ptr,
                                     const string         & bcKind,
                                     const Vector         & bcValue,
                                     CustomBC_TaskState   * state ) const
{
  const InletVelState* s = static_cast<InletVelState*>( state );

  if( !s->setCC || desc != "Velocity" ){
    return 0;
  }
  cout_BC_CC << "    Vel_CC (" << bcKind << ") \t\t" << patch->getFaceName( face ) << endl;

  const Level* level = patch->getLevel();

  int nDir = patch->getFaceAxes( face )[0];    // normal velocity direction
  int vDir = d_verticalDir;                    // vertical direction

  //__________________________________
  //  u = U_infinity * pow( h/height )^n
  if( bcKind == "powerLawProfile" ){
    double d          = d_gridMin( vDir );
    double gridHeight = d_gridMax( vDir );
    double height     = d_maxHeight;
    Vector U_infinity = bcValue;
    double n          = d_exponent;

    for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
      IntVector c = *bound_ptr;

      Point here   = level->getCellPosition( c );
      double h     = here.asVector()[vDir];

      vel_CC[c]    = U_infinity;               // set the components that are not normal to the face
      double ratio = (h - d)/height;
      ratio = Clamp( ratio, 0.0, 1.0 );

      if( h > d && h < height ){
        vel_CC[c][nDir] = U_infinity[nDir] * pow( ratio, n );
      }
      else{                                    // height < h < gridHeight
        vel_CC[c][nDir] = U_infinity[nDir];
      }

      if( h < d || h > gridHeight ){           // edge and corner cells
        vel_CC[c] = Vector( 0,0,0 );
      }
    }
  }
  //__________________________________
  //  u = U_star * (1/vonKarman) * log( (z-d)/roughness )
  else{
    double inv_K       = 1.0/d_vonKarman;
    double d           = d_gridMin( vDir );   // origin
    double gridMax     = d_gridMax( vDir );
    Vector frictionVel = bcValue;
    double roughness   = d_roughness;

    for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
      IntVector c = *bound_ptr;

      Point here = level->getCellPosition( c );
      double z   = here.asVector()[vDir];

      vel_CC[c]    = frictionVel;              // set the components that are not normal to the face
      double ratio = (z - d)/roughness;

      vel_CC[c][nDir] = frictionVel[nDir] * inv_K * log( ratio );

      if( z < d || z > gridMax ){              // edge and corner cells
        vel_CC[c] = Vector( 0,0,0 );
      }
    }
  }
  return bound_ptr.size();
}

/*______________________________________________________________________
 Function~  setVelocity_FC_T--
 Purpose~   the face-centered velocity normal to the face
 ______________________________________________________________________*/
template<class T>
int InletVelocityBC::setVelocity_FC_T( const Patch          * patch,
                                       const Patch::FaceType  face,
                                       T                    & vel_FC,
                                       Iterator             & bound_ptr,
                                       const string         & bcKind,
                                       const double           bcValue ) const
{
  coutBC_FC << "Doing InletVelocityBC::setVelocity_FC: \t\t"
            << "(" << bcKind << ") \t\t" << patch->getFaceName( face ) << endl;

  //__________________________________
  // on (x,y,z)minus faces move in one cell
  IntVector oneCell( 0,0,0 );

  if( (face == Patch::xminus) ||
      (face == Patch::yminus) ||
      (face == Patch::zminus) ){
    oneCell = patch->faceDirection( face );
  }

  const Level* level = patch->getLevel();
  int vDir          = d_verticalDir;          // vertical direction
  double d          = d_gridMin( vDir );
  double gridHeight = d_gridMax( vDir );

  //__________________________________
  //
  if( bcKind == "powerLawProfile" ){
    double height     = d_maxHeight;
    double U_infinity = bcValue;
    double n          = d_exponent;

    for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
      IntVector c = *bound_ptr - oneCell;

      Point here   = level->getCellPosition( c );
      double h     = here.asVector()[vDir];
      double ratio = (h - d)/height;
      ratio = Clamp( ratio, 0.0, 1.0 );        // 0 < h/height < 1 in the edge cells

      if( h > d && h < height ){
        vel_FC[c] = U_infinity * pow( ratio, n );
      }
      else{                                    // height < h < gridHeight
        vel_FC[c] = U_infinity;
      }

      if( h < d || h > gridHeight ){           // edge and corner cells
        vel_FC[c] = 0;
      }
    }
  }
  //__________________________________
  //
  else{
    double inv_K       = 1.0/d_vonKarman;
    double frictionVel = bcValue;
    double roughness   = d_roughness;

    for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
      IntVector c = *bound_ptr - oneCell;

      Point here   = level->getCellPosition( c );
      double z     = here.asVector()[vDir];
      double ratio = (z - d)/roughness;

      vel_FC[c]    = frictionVel * inv_K * log( ratio );

      if( z < d || z > gridHeight ){           // edge and corner cells
        vel_FC[c] = 0;
      }
    }
  }
  return bound_ptr.size();
}

//______________________________________________________________________
//
int InletVelocityBC::setVelocity_FC( const Patch          * patch,
                                     const Patch::FaceType  face,
                                     SFCXVariable<double> & vel_FC,
                                     Iterator             & bound_ptr,
                                     const string         & bcKind,
                                     const double           bcValue,
                                     CustomBC_TaskState   * /* state */ ) const
{
  return setVelocity_FC_T( patch, face, vel_FC, bound_ptr, bcKind, bcValue );
}

//______________________________________________________________________
//
int InletVelocityBC::setVelocity_FC( const Patch          * patch,
                                     const Patch::FaceType  face,
                                     SFCYVariable<double> & vel_FC,
                                     Iterator             & bound_ptr,
                                     const string         & bcKind,
                                     const double           bcValue,
                                     CustomBC_TaskState   * /* state */ ) const
{
  return setVelocity_FC_T( patch, face, vel_FC, bound_ptr, bcKind, bcValue );
}

//______________________________________________________________________
//
int InletVelocityBC::setVelocity_FC( const Patch          * patch,
                                     const Patch::FaceType  face,
                                     SFCZVariable<double> & vel_FC,
                                     Iterator             & bound_ptr,
                                     const string         & bcKind,
                                     const double           bcValue,
                                     CustomBC_TaskState   * /* state */ ) const
{
  return setVelocity_FC_T( patch, face, vel_FC, bound_ptr, bcKind, bcValue );
}

//______________________________________________________________________
//  never asked: the constructor allows only Velocity BCTypes
bool InletVelocityBC::isPressureDirichlet() const
{
  return false;
}

}  // using namespace Uintah
