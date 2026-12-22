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


#include <CCA/Components/ICE/BoundaryConditions/C_BC_driver.h>

#include <Core/Grid/Level.h>
#include <Core/Grid/Patch.h>
#include <Core/Grid/Variables/VarTypes.h>

#include <utility>

using Uintah::ICE_Tasks::TaskName;

using namespace std;

namespace Uintah {
//__________________________________
// Function~  add the computes and requires for each of the custom BC
//______________________________________________________________________
void computesRequires_CustomBCs(Task          * t, 
                                const TaskName  where,
                                ICELabel      * lb,
                                const MaterialSubset  * ice_matls,
                                customBC_globalVars   * gv,
                                const bool recursiveTask)
{
  //__________________________________
  //  custom BCs made by the CustomBCFactory
  for( const auto & bc : gv->customBCs ){
    bc->addRequires( t, where, lb, ice_matls, recursiveTask );
  }

  //__________________________________
  //  the exchange model puts vel_CC_Xchange and temp_CC_Xchange for the
  //  BCs that read them.  Declared here, once, not by each BC.
  if( where == TaskName::CC_Exchange && needsXchangeVars( gv ) ){
    t->computesVar( lb->vel_CC_XchangeLabel );
    t->computesVar( lb->temp_CC_XchangeLabel );
  }
}
//______________________________________________________________________
// Function:  scheduleTasks_CustomBCs
// Purpose:   schedule the tasks of the custom BCs
//______________________________________________________________________
void scheduleTasks_CustomBCs( SchedulerP          & sched,
                              const LevelP        & level,
                              const MaterialSet   * ice_matls,
                              ICELabel            * lb,
                              customBC_globalVars * gv )
{
  for( const auto & bc : gv->customBCs ){
    bc->scheduleTasks( sched, level, ice_matls, lb );
  }
}

//______________________________________________________________________
// Function:  needsXchangeVars
// Purpose:   true if a BC reads vel_CC_Xchange and temp_CC_Xchange
//______________________________________________________________________
bool needsXchangeVars( const customBC_globalVars * gv )
{
  bool needs = false;

  for( const auto & bc : gv->customBCs ){
    if( bc->needsXchangeVars() ){
      needs = true;
    }
  }
  return needs;
}

//______________________________________________________________________
// Function:  preprocess_CustomBCs
// Purpose:   Get variables and precompute any data before setting the Bcs.
//______________________________________________________________________
void preprocess_CustomBCs(const TaskName  where,
                          DataWarehouse * old_dw, 
                          DataWarehouse * new_dw,
                          ICELabel      * lb,
                          const Patch   * patch,
                          const int indx,
                          customBC_globalVars * gv,
                          customBC_localVars  * lv)
{
  simTime_vartype simTime;
  old_dw->get(simTime, lb->simulationTimeLabel);

  delt_vartype delT;
  const Level* level = patch->getLevel();
  old_dw->get(delT, lb->delTLabel, level);
   
  //__________________________________
  //  custom BCs made by the CustomBCFactory
  CustomBC_TaskInfo info;
  info.where         = where;
  info.old_dw        = old_dw;
  info.new_dw        = new_dw;
  info.lb            = lb;
  info.patch         = patch;
  info.indx          = indx;
  info.simTime       = (double)simTime;
  info.delT          = (double)delT;
  info.recursiveTask = lv->recursiveTask;

  lv->customStates.clear();
  for( const auto & bc : gv->customBCs ){
    std::unique_ptr<CustomBC_TaskState> state = bc->getVars( info );

    if( state ){                        // the BC is set in this task
      bc->preprocess( info, state.get() );
    }
    lv->customStates.push_back( std::move( state ) );
  }
}

//______________________________________________________________________
// Function:   delete_CustomBCs
//______________________________________________________________________
void delete_CustomBCs(customBC_globalVars* gv,
                      customBC_localVars* lv)
{
  delete lv;                // also deletes the custom BCs' task states
}

//______________________________________________________________________
// Function:   findCustomBC
//  the position in gv->customBCs of the BC that handles bcKind; -1 if none
//______________________________________________________________________
static int customBC_index( const customBC_globalVars * gv,
                           const string              & bcKind )
{
  for( size_t i = 0; i < gv->customBCs.size(); i++ ){
    if( gv->customBCs[i]->handles( bcKind ) ){
      return (int) i;
    }
  }
  return -1;
}

//______________________________________________________________________
//
const CustomBC * findCustomBC( const customBC_globalVars * gv,
                               const string              & bcKind )
{
  const int i = customBC_index( gv, bcKind );

  if( i < 0 ){
    return nullptr;
  }
  return gv->customBCs[i].get();
}

//______________________________________________________________________
//
const CustomBC * findCustomBC( const customBC_globalVars * gv,
                               const customBC_localVars  * lv,
                               const string              & bcKind,
                               CustomBC_TaskState       *& state )
{
  state = nullptr;

  const int i = customBC_index( gv, bcKind );

  if( i < 0 ){                                                  // no custom BC handles bcKind
    return nullptr;
  }
  else if( i >= (int) lv->customStates.size() || !lv->customStates[i] ){  // the BC isn't set in this task
    return nullptr;
  }
  state = lv->customStates[i].get();
  return gv->customBCs[i].get();
}

//______________________________________________________________________
// Function:  setCustomBC_CC
// Purpose:   call the setter of a custom BC made by the CustomBCFactory:
//            pressure, temperature or another scalar, chosen by desc
//______________________________________________________________________
int setCustomBC_CC( const CustomBC        * customBC,
                    const Patch           * patch,
                    const Patch::FaceType   face,
                    CCVariable<double>    & var_CC,
                    const string          & desc,
                    Iterator              & bound_ptr,
                    const string          & bc_kind,
                    const double            bc_value,
                    CustomBC_TaskState    * state )
{
  int nCells = 0;

  if( desc == "Pressure" ){
    nCells = customBC->setPressure_CC( patch, face, var_CC, bound_ptr, bc_kind, bc_value, state );
  }
  else if( desc == "Temperature" ){
    nCells = customBC->setTemperature_CC( patch, face, var_CC, bound_ptr, bc_kind, bc_value, state );
  }
  else{
    nCells = customBC->setScalar_CC( patch, face, var_CC, desc, bound_ptr, bc_kind, bc_value, state );
  }
  return nCells;
}

//______________________________________________________________________
//  velocity
int setCustomBC_CC( const CustomBC        * customBC,
                    const Patch           * patch,
                    const Patch::FaceType   face,
                    CCVariable<Vector>    & var_CC,
                    const string          & desc,
                    Iterator              & bound_ptr,
                    const string          & bc_kind,
                    const Vector          & bc_value,
                    CustomBC_TaskState    * state )
{
  int nCells = customBC->setVelocity_CC( patch, face, var_CC, desc, bound_ptr, bc_kind, bc_value, state );
  return nCells;
}

}  // using namespace Uintah
