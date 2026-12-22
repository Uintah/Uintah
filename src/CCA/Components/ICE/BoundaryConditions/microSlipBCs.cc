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

#include <CCA/Components/ICE/BoundaryConditions/microSlipBCs.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/Grid/MaterialManager.h>
#include <Core/Grid/Variables/CellIterator.h>
#include <Core/Parallel/Parallel.h>
#include <Core/ProblemSpec/ProblemSpec.h>
#include <Core/Util/DebugStream.h>

#include <cmath>

using namespace std;

namespace Uintah {
//__________________________________
//  To turn on couts
//  setenv SCI_DEBUG "SLIP_DOING_COUT:+, SLIP_DBG_COUT:+"
static DebugStream cout_doing("SLIP_DOING_COUT", false);
static DebugStream cout_dbg("SLIP_DBG_COUT", false);

//______________________________________________________________________
//  What the slip BCs fetch and compute in one task
class MicroSlipState : public CustomBC_TaskState {
public:
  bool setCC = false;                       // set the CC variables in this task
  constCCVariable<double> rho_CC;
  constCCVariable<Vector> vel_CC;
  constCCVariable<double> temp_CC;
  constCCVariable<double> gamma;
  constCCVariable<double> specific_heat;
  constCCVariable<double> thermalCond;
  constCCVariable<double> viscosity;
  CCVariable<double>      lamda;            // mean free path
};

/* ______________________________________________________________________
 Function~  MicroSlipBC--
 Purpose~   read the microSlip block.  The factory makes a MicroSlipBC
            only when a face uses BCType var = "slip".
 ______________________________________________________________________  */
MicroSlipBC::MicroSlipBC( const ProblemSpecP & prob_spec,
                          MaterialManagerP   & materialManager ) :
  CustomBC( "microSlip", materialManager )
{
  ProblemSpecP grid_ps = prob_spec->findBlock( "Grid" );
  ProblemSpecP bc_ps   = grid_ps->findBlock( "BoundaryConditions" );
  ProblemSpecP slip    = bc_ps->findBlock( "microSlip" );

  if( !slip ){
    string warn = "ERROR:\n Inputs:Boundary Conditions: Cannot find microSlip block";
    throw ProblemSetupException( warn, __FILE__, __LINE__ );
  }
  slip->require( "alpha_momentum",    d_alpha_momentum );
  slip->require( "alpha_temperature", d_alpha_temperature );
  slip->require( "CreepFlow",         d_creepFlow );

  //__________________________________
  // slip model type
  ProblemSpecP slipModel = slip->findBlock( "SlipModel" );

  if( !slipModel ){
    string warn = "ERROR:\n Inputs:Boundary Conditions: <microSlip> needs a <SlipModel type = \"...\"/>";
    throw ProblemSetupException( warn, __FILE__, __LINE__ );
  }
  map<string,string> model;
  slipModel->getAttributes( model );
  string model_type = model["type"];

  if( model_type == "FirstOrder" ) {
    d_slipModel = FIRST_ORDER;
  }
  else if( model_type == "SecondOrder_Deissler" ){
    d_slipModel = SECOND_ORDER_DEISSLER;
  }
  else if( model_type == "SecondOrder_Karniadakis-Beskok" ){
    d_slipModel = SECOND_ORDER_KARNIADAKIS_BESKOK;
  }
  else {
    string warn = "ERROR:\n Inputs:Boundary Conditions: <microSlip><SlipModel type = \"" + model_type
                + "\">: the type must be FirstOrder, SecondOrder_Deissler or SecondOrder_Karniadakis-Beskok";
    throw ProblemSetupException( warn, __FILE__, __LINE__ );
  }

  //__________________________________
  //  slip sets the Velocity and the Temperature, nothing else
  ProblemSpecP face_ps = bc_ps->findBlock( "Face" );
  for( ; face_ps != nullptr; face_ps = face_ps->findNextBlock( "Face" ) ) {

    ProblemSpecP bc_iter = face_ps->findBlock( "BCType" );
    for( ; bc_iter != nullptr; bc_iter = bc_iter->findNextBlock( "BCType" ) ) {
      map<string,string> bcType;
      bc_iter->getAttributes( bcType );

      if( handles( bcType["var"] ) && bcType["label"] != "Velocity" && bcType["label"] != "Temperature" ){
        string warn = "ERROR:\n Inputs:Boundary Conditions: <BCType label = \"" + bcType["label"]
                    + "\" var = \"slip\">: slip sets only the Velocity and the Temperature";
        throw ProblemSetupException( warn, __FILE__, __LINE__ );
      }
    }
  }

  //__________________________________
  //  the ICE material of the BC: the first ICE material
  d_ice_matl  = (ICEMaterial*) materialManager->getMaterial( "ICE", 0 );
  d_matl_indx = d_ice_matl->getDWIndex();

  bulletproofing( bc_ps, d_ice_matl );

  proc0cout << "______________________________________________________________________\n"
            << "                 MICROSLIP  BOUNDARY CONDITIONS\n\n"
            << "     model: " << model_type << "\n"
            << "     WARNING:  Slip boundary conditions are NOT set during the problem initialization \n "
            << "     THESE BOUNDARY CONDITIONS ONLY WORK FOR 1 MATL ICE PROBLEMS \n"
            << "     (They use the first ICE material, " << d_ice_matl->getName() << ")\n"
            << "______________________________________________________________________\n";
}

//______________________________________________________________________
//
MicroSlipBC::~MicroSlipBC()
{
}

//______________________________________________________________________
//
bool MicroSlipBC::handles( const string & bcKind ) const
{
  return ( bcKind == "slip" );
}

/* ______________________________________________________________________
 Function~  addRequires--
 Purpose~   the variables for the mean free path and the slip.  In the CC
            exchange the velocity and temperature are vel_CC_Xchange and
            temp_CC_Xchange: computesRequires_CustomBCs adds their computes.
 ______________________________________________________________________  */
void MicroSlipBC::addRequires( Task                 * t,
                               const TaskName         where,
                               ICELabel             * lb,
                               const MaterialSubset * ice_matls,
                               const bool             /* recursiveTask */ ) const
{
  cout_doing << "Doing MicroSlipBC::addRequires: \t\t" << t->getName() << " " << where << endl;

  Ghost::GhostType  gn  = Ghost::None;

  if( where == TaskName::CC_Exchange ){
    t->requiresVar( Task::NewDW, lb->rho_CCLabel,        ice_matls, gn );
    t->requiresVar( Task::NewDW, lb->gammaLabel,         ice_matls, gn );
    t->requiresVar( Task::NewDW, lb->specific_heatLabel, ice_matls, gn );
    t->requiresVar( Task::NewDW, lb->thermalCondLabel,   ice_matls, gn );
    t->requiresVar( Task::NewDW, lb->viscosityLabel,     ice_matls, gn );
  }
  else if( where == TaskName::Advection ){
    t->requiresVar( Task::NewDW, lb->gammaLabel,         ice_matls, gn );
    t->requiresVar( Task::NewDW, lb->specific_heatLabel, ice_matls, gn );
    t->requiresVar( Task::NewDW, lb->thermalCondLabel,   ice_matls, gn );
    t->requiresVar( Task::NewDW, lb->viscosityLabel,     ice_matls, gn );
  }
}

/*______________________________________________________________________
 Function~  getVars--
 Purpose~   fetch the variables of the CC BCs.  Always returns a state:
            the FC velocities are set in every task.
______________________________________________________________________ */
unique_ptr<CustomBC_TaskState>
MicroSlipBC::getVars( const CustomBC_TaskInfo & info ) const
{
  unique_ptr<MicroSlipState> state = make_unique<MicroSlipState>();

  Ghost::GhostType  gn     = Ghost::None;
  const TaskName    where  = info.where;
  DataWarehouse   * new_dw = info.new_dw;
  ICELabel        * lb     = info.lb;
  const Patch     * patch  = info.patch;
  const int         indx   = d_matl_indx;

  if( where == TaskName::CC_Exchange ){
    state->setCC = true;
    new_dw->get( state->rho_CC,        lb->rho_CCLabel,          indx, patch, gn, 0 );
    new_dw->get( state->vel_CC,        lb->vel_CC_XchangeLabel,  indx, patch, gn, 0 );
    new_dw->get( state->temp_CC,       lb->temp_CC_XchangeLabel, indx, patch, gn, 0 );
    new_dw->get( state->gamma,         lb->gammaLabel,           indx, patch, gn, 0 );
    new_dw->get( state->specific_heat, lb->specific_heatLabel,   indx, patch, gn, 0 );
    new_dw->get( state->thermalCond,   lb->thermalCondLabel,     indx, patch, gn, 0 );
    new_dw->get( state->viscosity,     lb->viscosityLabel,       indx, patch, gn, 0 );
  }
  else if( where == TaskName::Advection ){
    state->setCC = true;
    new_dw->get( state->rho_CC,        lb->rho_CCLabel,          indx, patch, gn, 0 );
    new_dw->get( state->vel_CC,        lb->vel_CCLabel,          indx, patch, gn, 0 );
    new_dw->get( state->temp_CC,       lb->temp_CCLabel,         indx, patch, gn, 0 );
    new_dw->get( state->gamma,         lb->gammaLabel,           indx, patch, gn, 0 );
    new_dw->get( state->specific_heat, lb->specific_heatLabel,   indx, patch, gn, 0 );
    new_dw->get( state->thermalCond,   lb->thermalCondLabel,     indx, patch, gn, 0 );
    new_dw->get( state->viscosity,     lb->viscosityLabel,       indx, patch, gn, 0 );
  }
  return state;
}

/*__________________________________________________________________
 Function~  preprocess--
 Purpose~   compute the mean free path in the cells next to the slip faces
____________________________________________________________________*/
void MicroSlipBC::preprocess( const CustomBC_TaskInfo & info,
                              CustomBC_TaskState      * state ) const
{
  MicroSlipState* s = static_cast<MicroSlipState*>( state );

  if( !s->setCC ){
    return;
  }

  const Patch* patch = info.patch;
  cout_doing << "MicroSlipBC::preprocess (meanFreePath) on patch " << patch->getID() << endl;

  // for readability
  CCVariable<double>      & lamda         = s->lamda;
  constCCVariable<double> & gamma         = s->gamma;
  constCCVariable<double> & specific_heat = s->specific_heat;
  constCCVariable<double> & viscosity     = s->viscosity;
  constCCVariable<double> & rho_CC        = s->rho_CC;
  constCCVariable<double> & temp_CC       = s->temp_CC;

  info.new_dw->allocateTemporary( lamda, patch );
  lamda.initialize( -9e99 );

  //__________________________________
  // Iterate over the faces encompassing the domain
  vector<Patch::FaceType> bf;
  patch->getBoundaryFaces( bf );

  for( vector<Patch::FaceType>::const_iterator iter = bf.begin(); iter != bf.end(); ++iter ){
    Patch::FaceType face = *iter;

    if( !isMicroSlipFace( patch, face ) ){
      continue;
    }

    // hit the cells in one cell from the face direction
    IntVector offset    = patch->faceDirection( face );
    IntVector axes      = patch->getFaceAxes( face );
    IntVector patchLoEC = patch->getExtraCellLowIndex();
    IntVector patchHiEC = patch->getExtraCellHighIndex();
    Patch::FaceIteratorType PEC = Patch::ExtraPlusEdgeCells;

    // Investigate using patch::InteriorFaceCells instead of ExtraPlusEdgeCells  -Todd

    for( CellIterator cIter = patch->getFaceIterator( face, PEC ); !cIter.done(); cIter++ ) {

      IntVector c = *cIter - offset;
      IntVector b = c;

      //  find the interior
      for( int i = 0; i < 3; i++ ) {
        int dir = axes[i];

        if( c[dir] == patchLoEC[dir] ) {
          b[dir] += 1;
        }
        if( c[dir] == (patchHiEC[dir]-1) ) {
          b[dir] -= 1;
        }
      }

      double R = specific_heat[b] * (gamma[b]-1);
      lamda[c] = viscosity[b]/(rho_CC[b] * sqrt( 2 * R * temp_CC[b]/M_PI) );
    }  // faceCelliterator
  }  // loop over faces
}

/* ______________________________________________________________________
 Function~  isMicroSlipFace--
 Purpose~   returns true if this face on this patch uses the slip BCs
 ______________________________________________________________________  */
bool MicroSlipBC::isMicroSlipFace( const Patch           * patch,
                                   const Patch::FaceType   face ) const
{
  bool isSlipFace = false;
  int numMatls = d_materialManager->getNumMatls( "ICE" );

  for( int m = 0; m < numMatls; m++ ) {
    ICEMaterial* ice_matl = (ICEMaterial*) d_materialManager->getMaterial( "ICE", m );
    int indx              = ice_matl->getDWIndex();
    bool slip_temperature = patch->haveBC( face, indx, "slip", "Temperature" );
    bool slip_velocity    = patch->haveBC( face, indx, "slip", "Velocity" );

    if( slip_temperature || slip_velocity ) {
      isSlipFace = true;
    }
  }
  return isSlipFace;
}

/*_________________________________________________________________
 Function~ setVelocity_CC--
 Purpose~  the tangential velocity: the wall velocity + slip (+ creep).
           The normal velocity is the wall's.
___________________________________________________________________*/
int MicroSlipBC::setVelocity_CC( const Patch          * patch,
                                 const Patch::FaceType  face,
                                 CCVariable<Vector>   & vel_CC,
                                 const string         & desc,
                                 Iterator             & bound_ptr,
                                 const string         & /* bcKind */,
                                 const Vector         & wall_vel,
                                 CustomBC_TaskState   * state ) const
{
  const MicroSlipState* s = static_cast<MicroSlipState*>( state );

  if( !s->setCC || desc != "Velocity" ){
    return 0;
  }
  cout_doing << "Setting Vel_CC (microSlip) on face " << patch->getFaceName( face )
             << " wall Velocity " << wall_vel << endl;

  // define shortcuts
  const CCVariable<double>      & lamda     = s->lamda;
  const constCCVariable<double> & viscosity = s->viscosity;
  const constCCVariable<double> & rho_CC    = s->rho_CC;
  const constCCVariable<double> & temp_CC   = s->temp_CC;

  IntVector patchLoEC = patch->getExtraCellLowIndex();
  IntVector patchHiEC = patch->getExtraCellHighIndex();
  IntVector offset    = patch->faceDirection( face );
  IntVector axes      = patch->getFaceAxes( face );

  int pDir  = axes[0];                       // principal direction
  Vector DX = patch->dCell();

  cout_dbg << "____________________velocity SLIP" << endl;

  for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
    IntVector c = *bound_ptr;
    IntVector b = c;

    for( int i = 0; i < 3; i++ ){
      int dir = axes[i];

      if( c[dir] == patchLoEC[dir] ) {
        b[dir] += 1;
      }
      if( c[dir] == (patchHiEC[dir]-1) ) {
        b[dir] -= 1;
      }
    }

    Vector V1 = vel_CC[b];
    Vector V2 = vel_CC[b-offset];
    Vector V3 = vel_CC[b-offset-offset];
    Vector V4 = vel_CC[b-offset-offset-offset];

    double velgrad1[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    double velgrad2[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    double tempgrad[3]    = {0,0,0};

    //__________________________________
    // normal velocity gradients
    for( int j = 0; j < 3; j++ ){
      double dx = DX[pDir];       // dx in normal dir
      velgrad1[pDir][j] = ( -5*V1[j] + 8*V2[j] - 3*V3[j])/(2*dx);
      velgrad2[pDir][j] = (  3*V1[j] - 8*V2[j] + 7*V3[j] - 2*V4[j])/( dx * dx );
    }

    //__________________________________
    //transverse derivatives
    for( int i = 1; i < 3; i++ ){
      int dir = axes[i];
      double dx = DX[dir];

      if( (patchHiEC[dir] - patchLoEC[dir]) > 4 ){
        IntVector a = b;

        if( b[dir] == (patchLoEC[dir] + 1) ) {
          a[dir] += 1;
        }
        if( b[dir] == (patchHiEC[dir] - 2) ) {
          a[dir] -= 1;
        }

        IntVector R = a;
        IntVector L = a;
        R[dir] += 1;
        L[dir] -= 1;

        tempgrad[dir] = ( temp_CC[R] - temp_CC[L] )/( 2*dx );

        for( int j = 0; j < 3; j++ ){
          velgrad1[dir][j] = ( vel_CC[R][j] -  vel_CC[L][j])/( 2*dx );
          velgrad2[dir][j] = ( vel_CC[R][j] - 2*vel_CC[a][j] + vel_CC[L][j] )/( dx * dx );
        }
      }  // hi - lo > 4 loop
    }  // i loop

    //__________________________________
    //  update the velocity
    double Bv1 = lamda[b] * (2 - d_alpha_momentum)/d_alpha_momentum;
    vel_CC[c] = wall_vel;

    for( int i = 1; i < 3; i++ ){
      int dir = axes[i];
      vel_CC[c][dir] += Bv1 * ( velgrad1[pDir][dir] + velgrad1[dir][pDir] );

      // add creep contribution
      if( d_creepFlow ){
        vel_CC[c][dir] += 0.75 * viscosity[b] * tempgrad[dir]/( rho_CC[b] * temp_CC[b] );
      }

      if( d_slipModel == SECOND_ORDER_DEISSLER ){
        double Bv2 = (9.0/8.0) * lamda[b] * lamda[b];
        vel_CC[c][dir] -= Bv2 * velgrad2[pDir][dir];
        vel_CC[c][dir] -= 0.5 * Bv2 * ( velgrad2[axes[1]][dir] + velgrad2[axes[2]][dir] );
      }

      if( d_slipModel == SECOND_ORDER_KARNIADAKIS_BESKOK ){
        double Bv2 = -0.5 * Bv1 * lamda[b];
        vel_CC[c][dir] -= Bv2 * velgrad2[pDir][dir];
      }
    }
  }
  return bound_ptr.size();
}

/*_________________________________________________________________
 Function~ setTemperature_CC--
 Purpose~  the wall temperature + the temperature jump
___________________________________________________________________*/
int MicroSlipBC::setTemperature_CC( const Patch          * patch,
                                    const Patch::FaceType  face,
                                    CCVariable<double>   & temp_CC,
                                    Iterator             & bound_ptr,
                                    const string         & /* bcKind */,
                                    const double           wall_temp,
                                    CustomBC_TaskState   * state ) const
{
  const MicroSlipState* s = static_cast<MicroSlipState*>( state );

  if( !s->setCC ){
    return 0;
  }
  cout_doing << "Setting Temp_CC (microSlip) on face " << patch->getFaceName( face )
             << " wall Temperature " << wall_temp << endl;

  const constCCVariable<double> & gamma         = s->gamma;
  const constCCVariable<double> & specific_heat = s->specific_heat;
  const constCCVariable<double> & thermalCond   = s->thermalCond;
  const constCCVariable<double> & viscosity     = s->viscosity;
  const CCVariable<double>      & lamda         = s->lamda;

  IntVector axes      = patch->getFaceAxes( face );
  IntVector offset    = patch->faceDirection( face );
  IntVector patchLoEC = patch->getExtraCellLowIndex();        // Aimie double check this -Todd
  IntVector patchHiEC = patch->getExtraCellHighIndex();

  Vector DX = patch->dCell(); //axes[0], normal direction
  int pDir  = axes[0];

  cout_dbg << "\n____________________Temp" << endl;

  //__________________________________
  //
  for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
    IntVector c = *bound_ptr;
    IntVector b = c;

    //__________________________________
    // compute the gradients
    double tempgrad1[3] = {0,0,0};                // consider using a Uintah::Vector.
    double tempgrad2[3] = {0,0,0};

    for( int i = 0; i < 3; i++ ){
      int dir = axes[i];

      if( c[dir] == patchLoEC[dir] ) {
        b[dir] += 1;
      }
      if( c[dir] == (patchHiEC[dir]-1) ) {
        b[dir] -= 1;
      }
    }

    double T1 = temp_CC[b];
    double T2 = temp_CC[b-offset];
    double T3 = temp_CC[b-offset-offset];
    double T4 = temp_CC[b-offset-offset-offset];

    tempgrad1[pDir] = ( -5*T1 + 8*T2 - 3*T3 )/( 2*DX[pDir] ); //normal derivatives
    tempgrad2[pDir] = (  3*T1 - 8*T2 + 7*T3 - 2*T4 )/( DX[pDir]*DX[pDir] );

    //__________________________________
    // compute the transverse gradients
    for( int i = 1; i < 3; i++ ){
      int dir   = axes[i];
      double dx = DX[dir];

      if( (patchHiEC[dir] - patchLoEC[dir] ) > 4 ){
        IntVector a = b;

        if( b[dir] == (patchLoEC[dir]+1) ) {
          a[dir] += 1;
        }
        if( b[dir] == (patchHiEC[dir]-2) ) {
          a[dir] -= 1;
        }

        IntVector R = a;
        IntVector L = a;

        R[dir] += 1;
        L[dir] -= 1;

        tempgrad1[dir] = ( temp_CC[R] - temp_CC[L] )/( 2*dx );
        tempgrad2[dir] = ( temp_CC[R] - 2*temp_CC[a] + temp_CC[L] )/( dx*dx );
      }
    }
    double Bt1 = lamda[b] * ( 2 - d_alpha_temperature)/d_alpha_temperature;
    Bt1        = Bt1 * 2 * thermalCond[b]/( (gamma[b] + 1) * specific_heat[b] * viscosity[b]);

    temp_CC[c] = wall_temp + Bt1 * tempgrad1[pDir];

    if( d_slipModel == SECOND_ORDER_DEISSLER ){
      double Bt2 = lamda[b] * lamda[b] * (9.0/128.0) * (177.0 * gamma[b] - 145.0)/(gamma[b] + 1.0);
      temp_CC[c] -= Bt2 * ( tempgrad2[pDir] + 0.5*( tempgrad2[axes[1]] + tempgrad2[axes[2]] ) );
    }
    if( d_slipModel == SECOND_ORDER_KARNIADAKIS_BESKOK ){
      double Bt2 = -(Bt1/2) * lamda[b];
      temp_CC[c] -= Bt2 * tempgrad2[pDir];
    }
  }
  return bound_ptr.size();
}

/*______________________________________________________________________
 Function~  setVelocity_FC_T--
 Purpose~   the face-centered velocity normal to the wall: the normal
            component of the BC value, the wall's velocity.  Slip is
            tangential (van Rij et al.): the wall is impermeable.
 ______________________________________________________________________*/
template<class T>
int MicroSlipBC::setVelocity_FC_T( const Patch          * patch,
                                   const Patch::FaceType  face,
                                   T                    & vel_FC,
                                   Iterator             & bound_ptr,
                                   const double           bcValue ) const
{
  //__________________________________
  // on (x,y,z)minus faces move in one cell
  IntVector oneCell( 0,0,0 );

  if( (face == Patch::xminus) ||
      (face == Patch::yminus) ||
      (face == Patch::zminus) ){
    oneCell = patch->faceDirection( face );
  }

  for( bound_ptr.reset(); !bound_ptr.done(); bound_ptr++ ) {
    IntVector c = *bound_ptr - oneCell;
    vel_FC[c] = bcValue;
  }
  return bound_ptr.size();
}

//______________________________________________________________________
//
int MicroSlipBC::setVelocity_FC( const Patch          * patch,
                                 const Patch::FaceType  face,
                                 SFCXVariable<double> & vel_FC,
                                 Iterator             & bound_ptr,
                                 const string         & /* bcKind */,
                                 const double           bcValue,
                                 CustomBC_TaskState   * /* state */ ) const
{
  return setVelocity_FC_T( patch, face, vel_FC, bound_ptr, bcValue );
}

//______________________________________________________________________
//
int MicroSlipBC::setVelocity_FC( const Patch          * patch,
                                 const Patch::FaceType  face,
                                 SFCYVariable<double> & vel_FC,
                                 Iterator             & bound_ptr,
                                 const string         & /* bcKind */,
                                 const double           bcValue,
                                 CustomBC_TaskState   * /* state */ ) const
{
  return setVelocity_FC_T( patch, face, vel_FC, bound_ptr, bcValue );
}

//______________________________________________________________________
//
int MicroSlipBC::setVelocity_FC( const Patch          * patch,
                                 const Patch::FaceType  face,
                                 SFCZVariable<double> & vel_FC,
                                 Iterator             & bound_ptr,
                                 const string         & /* bcKind */,
                                 const double           bcValue,
                                 CustomBC_TaskState   * /* state */ ) const
{
  return setVelocity_FC_T( patch, face, vel_FC, bound_ptr, bcValue );
}

//______________________________________________________________________
//
bool MicroSlipBC::isPressureDirichlet() const
{
  return false;
}

//______________________________________________________________________
//
bool MicroSlipBC::needsXchangeVars() const
{
  return true;
}

}  // using namespace Uintah
