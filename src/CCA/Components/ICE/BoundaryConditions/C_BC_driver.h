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

#ifndef ICE_BOUNDARYCONDITIONS_C_BC_DRIVER_H
#define ICE_BOUNDARYCONDITIONS_C_BC_DRIVER_H

#include <CCA/Components/ICE/BoundaryConditions/CustomBC.h>
#include <CCA/Components/ICE/BoundaryConditions/microSlipBCs.h>

#include <Core/Grid/MaterialManagerP.h>

#include <memory>
#include <vector>

namespace Uintah {
  class DataWarehouse;
 
  //_____________________________________________________________
  // This struct contains misc. variables that are needed by the 
  // the different custom boundary conditions and are considered global
  //  Don't put anything in here that is local to a task.cu
  struct customBC_globalVars {

    customBC_globalVars() {
      slip              = nullptr;

      usingMicroSlipBCs   = false;
      applyHydrostaticPress = true;
      d_gravity         = Vector(0,0,0);

    };
    
    ~customBC_globalVars() {};
    
    // Micro slip boundary conditions
    bool usingMicroSlipBCs;
    slip_globalVars* slip;
    

    
    MaterialManagerP materialManager;
    Vector d_gravity;
    bool applyHydrostaticPress;

    // custom BCs made by the CustomBCFactory
    std::vector< std::unique_ptr<CustomBC> > customBCs;
  };
  
  //_____________________________________________________________
  // This struct contains variables that are local to a task or function
  struct customBC_localVars {

    customBC_localVars() {
      
      slip        = nullptr;
      
      setMicroSlipBcs   = false;
      recursiveTask     = false;
    };
    
    ~customBC_localVars() {};
    
    // are tasks recursive
    bool recursiveTask;
    
    // Micro slip boundary conditions
    bool setMicroSlipBcs;
    slip_localVars* slip;
    
    

    // per-task data of the custom BCs made by the CustomBCFactory:
    // customStates[i] belongs to customBC_globalVars::customBCs[i] and is
    // nullptr if that BC is not set in this task
    std::vector< std::unique_ptr<CustomBC_TaskState> > customStates;
  };  

  //______________________________________________________________________
  //
  
   void computesRequires_CustomBCs(Task* t, 
                                   const ICE_Tasks::TaskName where,
                                   ICELabel * lb,                             
                                   const MaterialSubset * ice_matls,          
                                   customBC_globalVars  * global,
                                   const bool recursiveTask = false);        
 
   void preprocess_CustomBCs(const ICE_Tasks::TaskName where,
                             DataWarehouse      * old_dw,                    
                             DataWarehouse      * new_dw,                    
                             ICELabel           * lb,                             
                             const Patch        * patch,                       
                             const int indx,                           
                             customBC_globalVars  * global,
                             customBC_localVars   * localVars);        
                            
   void delete_CustomBCs( customBC_globalVars * global,
                          customBC_localVars  * local );

   // the custom BC that sets faces with this bc_kind; nullptr if there is none
   const CustomBC * findCustomBC( const customBC_globalVars * global,
                                  const std::string         & bcKind );

   // the custom BC that sets faces with this bc_kind in this task, and its
   // task state; nullptr if there is none
   const CustomBC * findCustomBC( const customBC_globalVars * global,
                                  const customBC_localVars  * local,
                                  const std::string         & bcKind,
                                  CustomBC_TaskState       *& state );

   // schedule the tasks of the custom BCs made by the CustomBCFactory
   void scheduleTasks_CustomBCs( SchedulerP          & sched,
                                 const LevelP        & level,
                                 const MaterialSet   * ice_matls,
                                 ICELabel            * lb,
                                 customBC_globalVars * global );

   // true if a BC reads vel_CC_Xchange and temp_CC_Xchange, so the
   // exchange model must put them
   bool needsXchangeVars( const customBC_globalVars * global );

   // call the setter of a custom BC: pressure, temperature or another
   // scalar, chosen by desc
   int setCustomBC_CC( const CustomBC        * customBC,
                       const Patch           * patch,
                       const Patch::FaceType   face,
                       CCVariable<double>    & var_CC,
                       const std::string     & desc,
                       Iterator              & bound_ptr,
                       const std::string     & bc_kind,
                       const double            bc_value,
                       CustomBC_TaskState    * state );

   // velocity
   int setCustomBC_CC( const CustomBC        * customBC,
                       const Patch           * patch,
                       const Patch::FaceType   face,
                       CCVariable<Vector>    & var_CC,
                       const std::string     & desc,
                       Iterator              & bound_ptr,
                       const std::string     & bc_kind,
                       const Vector          & bc_value,
                       CustomBC_TaskState    * state );
  
} // End namespace Uintah  
#endif
