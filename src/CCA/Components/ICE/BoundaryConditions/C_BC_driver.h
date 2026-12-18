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
#include <CCA/Components/ICE/BoundaryConditions/inletVelocity.h>
#include <CCA/Components/ICE/BoundaryConditions/LODI2.h>
#include <CCA/Components/ICE/BoundaryConditions/microSlipBCs.h>
#include <CCA/Components/ICE/BoundaryConditions/MMS_BCs.h>
#include <CCA/Components/ICE/BoundaryConditions/sine.h>
#include <CCA/Components/ICE/BoundaryConditions/temporalBCs.h>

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
      lodi              = nullptr;
      slip              = nullptr;
      mms               = nullptr;
      sine              = nullptr;
      temporal          = nullptr;
      inletVel          = nullptr;

      usingLodi           = false;
      usingMicroSlipBCs   = false;
      using_MMS_BCs       = false;
      using_Sine_BCs      = false;
      using_Temporal_BCs  = false;
      using_inletVel_BCs  = false;
      applyHydrostaticPress = true;
      d_gravity         = Vector(0,0,0);

    };
    
    ~customBC_globalVars() {};
    
    // LODI boundary condtions
    bool usingLodi;
    Lodi_globalVars* lodi;
    
    // Micro slip boundary conditions
    bool usingMicroSlipBCs;
    slip_globalVars* slip;
    
    // method of manufactured Solution BCs
    bool using_MMS_BCs;
    mms_globalVars* mms;
    
    // Sine boundary conditions
    bool using_Sine_BCs;
    sine_globalVars* sine;
    
    // temporal boundary conditions
    bool using_Temporal_BCs;
    temporal_globalVars* temporal;

    // powerLawProfile or logLawProfile inlet velocity profile
    bool using_inletVel_BCs;
    inletVel_globalVars* inletVel;
    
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
      
      lodi        = nullptr;
      slip        = nullptr;
      mms         = nullptr;
      sine        = nullptr;
      inletVel    = nullptr;
      
      setLodiBcs        = false;
      setMicroSlipBcs   = false;
      set_MMS_BCs       = false;
      set_Sine_BCs      = false;
      set_Temporal_BCs  = false;
      set_inletVel_BCs  = false;
      recursiveTask     = false;
    };
    
    ~customBC_localVars() {};
    
    // are tasks recursive
    bool recursiveTask;
    
    // LODI boundary condtions
    bool setLodiBcs;
    Lodi_localVars* lodi;
    
    // Micro slip boundary conditions
    bool setMicroSlipBcs;
    slip_localVars* slip;
    
    // method of manufactured Solution BCs
    bool set_MMS_BCs;
    mms_localVars* mms;
    
    // Sine boundary conditions
    bool set_Sine_BCs;
    sine_localVars* sine;
    
    // temporal boundary conditions
    bool set_Temporal_BCs;
    temporal_localVars* temporal;
    
    // powerLawProfile or logLawProfile inlet velocity profile
    bool set_inletVel_BCs;
    inletVel_localVars* inletVel;

    // per-task data of the custom BCs made by the CustomBCFactory:
    // customStates[i] belongs to customBC_globalVars::customBCs[i] and is
    // nullptr if that BC is not set in this task
    std::vector< std::unique_ptr<CustomBC_TaskState> > customStates;
  };  

  //______________________________________________________________________
  //
  
   void computesRequires_CustomBCs(Task* t, 
                                   const std::string& where,
                                   ICELabel * lb,                             
                                   const MaterialSubset * ice_matls,          
                                   customBC_globalVars  * global,
                                   const bool recursiveTask = false);        
 
   void preprocess_CustomBCs(const std::string  & where,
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
  
} // End namespace Uintah  
#endif
