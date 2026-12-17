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

#ifndef ICE_BOUNDARYCONDITIONS_SINE_H
#define ICE_BOUNDARYCONDITIONS_SINE_H

#include <CCA/Ports/DataWarehouse.h>
#include <CCA/Components/ICE/Core/ICELabel.h>
#include <Core/Grid/Patch.h>
#include <Core/Grid/Level.h>
#include <Core/Grid/MaterialManagerP.h>
#include <Core/Grid/MaterialManager.h>
#include <Core/Grid/Variables/VarTypes.h>
#include <Core/Grid/Variables/CCVariable.h>
#include <typeinfo>

namespace Uintah {

  //_____________________________________________________________
  // This struct contains misc. global variables that are needed
  // by most setBC routines.
  struct sine_globalVars{
    double omega;
    double A;
    double gamma;
    double cv;
    double delT;
    double p_ref;
    Vector vel_ref;
  };    
  //____________________________________________________________
  // This struct contains all of the additional variables needed by setBC.
  struct sine_localVars{
    constCCVariable<double> press_CC;
    constCCVariable<double> rho_CC;
    std::string where;
    double simTime;
    double delT;
  };
  //____________________________________________________________
  bool read_Sine_BC_inputs(const ProblemSpecP&,
                           MaterialManagerP& materialManager,
                          sine_globalVars* sine_vb);
                  
  void addRequires_Sine(Task* t, 
                        const std::string& where,
                        ICELabel* lb,
                        const MaterialSubset* ice_matls);
                       
  void  preprocess_Sine_BCs(DataWarehouse* new_dw,
                            DataWarehouse* old_dw,
                            ICELabel* lb,
                            const int indx,
                            const Patch* patch,
                            const std::string& where,
                            bool& setSine_BCs,
                            sine_localVars* lv);
                           
  int set_Sine_Velocity_BC(const Patch* patch,
                            const Patch::FaceType face,
                            CCVariable<Vector>& vel_CC,
                            const std::string& var_desc,
                            Iterator& bound_ptr,
                            const std::string& bc_kind,
                            MaterialManagerP& materialManager,
                            sine_globalVars* gv,
                            sine_localVars* lv);
                           
  int  set_Sine_Temperature_BC(const Patch* patch,
                               const Patch::FaceType face,
                               CCVariable<double>& temp_CC,
                               Iterator& bound_ptr,
                               const std::string& bc_kind,
                               sine_globalVars* gv,
                               sine_localVars* lv);
                              
  int  set_Sine_press_BC(const Patch* patch,
                         const Patch::FaceType face,
                         CCVariable<double>& press_CC,
                         Iterator& bound_ptr,
                         const std::string& bc_kind,
                         MaterialManagerP& materialManager,
                         sine_globalVars* gv,
                         sine_localVars* lv);  
                        
                        
/*______________________________________________________________________ 
 Function~  set_Sine_BCs_FC--
 Purpose~   Sets the face center velocity boundary conditions
 ______________________________________________________________________*/
 template<class T>
 int set_Sine_BCs_FC( const Patch* patch,
                       const Patch::FaceType face,
                       T& vel_FC,
                       Iterator& bound_ptr,
                       MaterialManagerP& materialManager,
                       sine_globalVars* gv,
                       sine_localVars* lv)
{
//  cout<< "Doing set_sine_BCs_FC: \t\t" << whichVel   << " face " << face << endl;
  
  //__________________________________
  // on (x,y,z)minus faces move in one cell
  IntVector oneCell(0,0,0);
  if ( (face == Patch::xminus) || 
       (face == Patch::yminus) || 
       (face == Patch::zminus)){
    oneCell = patch->faceDirection(face);
  } 
  Vector one_or_zero = oneCell.asVector();
  
  //__________________________________
  //  set one or zero flags
  double x_one_zero = fabs(one_or_zero.x());
  double y_one_zero = fabs(one_or_zero.y());
  double z_one_zero = fabs(one_or_zero.z());

  //__________________________________
  //                            
  double A     = gv->A;
  double omega = gv->omega;
  Vector vel_ref=gv->vel_ref;                                
  double t     = lv->simTime + lv->delT;
  // double t       = materialManager->getElapsedSimTime(); 
  // t += lv->delT;     
  double change =   A * sin(omega*t);
                                             
  for (bound_ptr.reset(); !bound_ptr.done(); bound_ptr++) {  
    IntVector c = *bound_ptr - oneCell;                  
      
    Vector vel(0.0,0.0,0.0);                                         
    vel.x(vel_ref.x() +  change); 
    vel.y(vel_ref.y() +  change );
    vel.z(vel_ref.z() +  change );  
                                                                     
    vel_FC[c] = x_one_zero * vel.x()                                 
              + y_one_zero * vel.y()                                 
              + z_one_zero * vel.z();                                
  } 
  return bound_ptr.size(); 
}                        
                                                
} // End namespace Uintah
#endif
