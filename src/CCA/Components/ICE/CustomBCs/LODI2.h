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

#ifndef ICE_CUSTOMBCS_LODI2_H
#define ICE_CUSTOMBCS_LODI2_H

#include <CCA/Ports/DataWarehouse.h>
#include <CCA/Components/ICE/Core/ICELabel.h>
#include <Core/Grid/Variables/CCVariable.h>
#include <Core/Grid/Variables/Iterator.h>
#include <Core/Grid/Patch.h>
#include <Core/Grid/Level.h>
#include <Core/Grid/MaterialManagerP.h>
#include <Core/Grid/Variables/VarTypes.h>
#include <Core/Grid/Variables/CCVariable.h>

#include <map>
#include <string>
#include <typeinfo>

namespace Uintah {

  //____________________________________________________________
  // Far-field values (press/vel/rho_infinity) of one LODI boundary cell
  // (see getRegionFarFieldValues).
  struct LodiFarFieldValues{
    double press;                 // press_infinity
    bool   hasInflowFarField;     // vel and rho both resolved
    Vector vel;                   // vel_infinity
    double rho;                   // rho_infinity
  };

  //_____________________________________________________________
  // This struct contains misc. global variables that are carried around
  // press_infinity:  user input
  // sigma:           user input constant
  // iceMatl_indx:    user input, ice material index.
  
  struct Lodi_globalVars{
    double press_infinity;        // pressure at infinity
    double sigma;
    int iceMatl_indx;
    std::vector<Patch::FaceType> LodiFaces;
    bool saveLiTerms;
    Vector d_gravity;
    double Li_scale;
    bool   press_infinity_default; // a <press_infinity> with no attribute was given

    // Per-face press_infinity/vel_infinity/rho_infinity.  A face without a
    // press_infinity falls back to the default above; vel/rho have no default.
    bool   press_infinity_faceSet[ Patch::numFaces];
    double press_infinity_face[    Patch::numFaces];
    
    bool   vel_infinity_faceSet[ Patch::numFaces];
    Vector vel_infinity_face[    Patch::numFaces];
    
    bool   rho_infinity_faceSet[ Patch::numFaces];
    double rho_infinity_face[    Patch::numFaces];

    // Per-region values: <vel_infinity name="inletA"> applies to the
    // LODI <Face ... name="inletA"> block only, overriding its face value.
    std::map<std::string, double> press_infinity_region;
    std::map<std::string, Vector> vel_infinity_region;
    std::map<std::string, double> rho_infinity_region;
    
    //__________________________________
    // Far-field values for the LODI region 'regionName' on 'face'.
    // Each of press/vel/rho resolves independently: region (name) -> face,
    // and press also -> default.
    // press_infinity always resolves (enforced when the inputs are read).
    // The inflow far field (vel and rho) is used only when both resolve;
    // otherwise the inflow Li terms are purely non-reflecting.
    void getRegionFarFieldValues( Patch::FaceType face,
                                  const std::string& regionName,
                                  LodiFarFieldValues& farField ) const;

  };

  //____________________________________________________________
  // This struct contains the additional (local) variables required to 
  // apply the Lodi Temperature, density and velocity BC.
  struct Lodi_localVars{                
    Lodi_localVars() : Li(6) {}  
    constCCVariable<double> speedSound;
    constCCVariable<double> gamma;   
    constCCVariable<double> rho_CC;
    constCCVariable<Vector> vel_CC;
    constCCVariable<double> press_CC;        
    constCCVariable<double> temp_CC;            
    constCCVariable<double> vol_frac; 
    std::vector<CCVariable<Vector> > Li;
/*`==========TESTING==========*/
    double delT; 
    constCCVariable<double> rho_old;
    constCCVariable<double> temp_old;
    constCCVariable<Vector> vel_old;
    constCCVariable<double> press_old;
/*===========TESTING==========`*/        
  };
  
  void addRequires_Lodi(Task* t, 
                      const std::string& where,
                      ICELabel* lb,
                      const MaterialSubset* ice_matls,
                      Lodi_globalVars* lv);
                      
  void preprocess_Lodi_BCs(DataWarehouse* old_dw,
                          DataWarehouse* new_dw,
                          ICELabel* lb,
                          const Patch* patch,
                          const std::string& where,
                          const int indx,
                          MaterialManagerP& materialManager,
                          bool& setLodiBcs,
                          Lodi_localVars* lv,
                          Lodi_globalVars* lvb);
                           

  bool read_LODI_BC_inputs(const ProblemSpecP&,
                           MaterialManagerP& materialManager,
                           Lodi_globalVars*);
                                               
  VarLabel* getMaxMach_face_VarLabel( Patch::FaceType face);                                           
                                                             
  void Lodi_maxMach_patchSubset(const LevelP& level,
                                 MaterialManagerP& materialManager,
                                 std::vector<PatchSubset*> &);
                                  
  bool is_LODI_face(const Patch* patch,
                    Patch::FaceType face,
                    MaterialManagerP& materialManager);

  bool isLodiChild(const Patch* patch,
                   const Patch::FaceType face,
                   const int child,
                   const int matl);

  // When gv and farField are given, farField[i] holds the far-field values of
  // cells[i], resolved from the name of the LODI <Face> block it belongs to.
  void getLodiFaceCells(const Patch* patch,
                        const Patch::FaceType face,
                        const int iceMatl,
                        std::vector<IntVector>& cells,
                        const Lodi_globalVars* gv = nullptr,
                        std::vector<LodiFarFieldValues>* farField = nullptr);


  void computeLi(std::vector<CCVariable<Vector> >& L,
                 const CCVariable<double>& rho,              
                 const CCVariable<double>& press,                   
                 const CCVariable<Vector>& vel,                  
                 const CCVariable<double>& speedSound,              
                 const Patch* patch,
                 DataWarehouse* new_dw,
                 MaterialManagerP& materialManager,
                 const int indx,
                 const Lodi_globalVars* user_inputs, 
                 const bool recursiveTasks);

  void getBoundaryEdges(const Patch* patch,
                        const Patch::FaceType face,
                        std::vector<Patch::FaceType>& face0);
                                 
  int remainingVectorComponent(int dir1, int dir2);
  
  int FaceDensity_LODI(const Patch* patch,
                       const Patch::FaceType face,
                       Iterator& boundPtr,
                       CCVariable<double>& rho_CC,
                       Lodi_localVars* lv,
                       const Vector& dx);
                  
  int FaceVel_LODI(const Patch* patch,
                   Patch::FaceType face,
                   Iterator& boundPtr,
                   CCVariable<Vector>& vel_CC,           
                   Lodi_localVars* lv,
                   const Vector& dx,
                   MaterialManagerP& materialManager);
                    
  int FaceTemp_LODI(const Patch* patch,
                    const Patch::FaceType face,
                    Iterator& boundPtr,
                    CCVariable<double>& temp_CC,
                    Lodi_localVars* lv, 
                    const Vector& dx,
                    MaterialManagerP& materialManager);
               
  int  FacePress_LODI(const Patch* patch,
                      CCVariable<double>& press_CC,
                      std::vector<CCVariable<double> >& rho_micro,
                      MaterialManagerP& materialManager, 
                      Patch::FaceType face,
                      Iterator& boundPtr,
                      Lodi_localVars* lv);

                          
} // End namespace Uintah
#endif
