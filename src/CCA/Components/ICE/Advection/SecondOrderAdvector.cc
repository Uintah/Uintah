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

#include <CCA/Components/ICE/Advection/SecondOrderAdvector.h>
#include <CCA/Ports/DataWarehouse.h>
#include <Core/Grid/Variables/VarLabel.h>
#include <Core/Grid/Variables/VarTypes.h>
#include <Core/Grid/Patch.h>
#include <Core/Grid/Level.h>

#include <Core/Geometry/IntVector.h>
#include <Core/Malloc/Allocator.h>
#include <iostream>

//#define REFLUX_DBG
#undef REFLUX_DBG
#define is_rightFace_variable(face,var) ( ((face == "xminus" || face == "xplus") && var == "scalar-f") ?1:0  )

using namespace Uintah;
using namespace std;

/*_____________________________________________________________________
 Function~  slabCentroid--
 Purpose~   Offset of the centroid of each of the six outflux slabs from the
            cell center, computed from the slab thicknesses,
            thick[TOP,BOTTOM,RIGHT,LEFT,FRONT,BACK], and the cell size dx.
            rx[face], ry[face], rz[face] are the offsets for each slab.
_____________________________________________________________________*/
static inline void slabCentroid( const fflux& thick,
                                 const Vector& dx,
                                 double rx[6],
                                 double ry[6],
                                 double rz[6] )
{
  double delX = dx.x(), delY = dx.y(), delZ = dx.z();
  double delY_top    = thick.fflux[TOP];
  double delY_bottom = thick.fflux[BOTTOM];
  double delX_right  = thick.fflux[RIGHT];
  double delX_left   = thick.fflux[LEFT];
  double delZ_front  = thick.fflux[FRONT];
  double delZ_back   = thick.fflux[BACK];

  double r_x = delX_left/2.0   - delX_right/2.0;
  double r_y = delY_bottom/2.0 - delY_top/2.0;
  double r_z = delZ_back/2.0   - delZ_front/2.0;

  rx[RIGHT] = delX/2.0 - delX_right/2.0;
  ry[RIGHT] = r_y;
  rz[RIGHT] = r_z;

  rx[LEFT] = delX_left/2.0 - delX/2.0;
  ry[LEFT] = r_y;
  rz[LEFT] = r_z;

  rx[TOP] = r_x;
  ry[TOP] = delY/2.0 - delY_top/2.0;
  rz[TOP] = r_z;

  rx[BOTTOM] = r_x;
  ry[BOTTOM] = delY_bottom/2.0 - delY/2.0;
  rz[BOTTOM] = r_z;

  rx[FRONT] = r_x;
  ry[FRONT] = r_y;
  rz[FRONT] = delZ/2.0 - delZ_front/2.0;

  rx[BACK] = r_x;
  ry[BACK] = r_y;
  rz[BACK] = delZ_back/2.0 - delZ/2.0;
}

SecondOrderAdvector::SecondOrderAdvector()
{
}


SecondOrderAdvector::SecondOrderAdvector(DataWarehouse* new_dw, 
                                         const Patch*  patch,
                                         const bool isNewGrid) 
{
  Ghost::GhostType  gac = Ghost::AroundCells;
  new_dw->allocateTemporary( d_slabThickness,   patch, gac, 1);
  new_dw->allocateTemporary( d_mass_massVertex, patch, gac, 1);
  new_dw->allocateTemporary( d_mass_slabs,      patch, gac, 1);
  
  // Initialize temporary variables when the grid changes
  if(isNewGrid){   
    double EVILNUM = -9.99666999e30;  
    
    int NGC =1;  // number of ghostCells
    for(CellIterator iter = patch->getCellIterator(NGC); !iter.done(); iter++) {
      const IntVector& c = *iter;

      for(int face = TOP; face <= BACK; face++ )  {
        d_slabThickness[c].fflux[face] = EVILNUM;
        d_mass_slabs[c].fdata[face] = EVILNUM;
      }
      for(int i = 0; i< 8; i++){
        d_mass_massVertex[c].d_vrtx[i] = EVILNUM;
      }
    }
  }
}


SecondOrderAdvector::~SecondOrderAdvector()
{
}
SecondOrderAdvector* SecondOrderAdvector::clone(DataWarehouse* new_dw,
                                                const Patch* patch,
                                                const bool isNewGrid)
{
  SecondOrderAdvector* advector = scinew SecondOrderAdvector(new_dw,patch, isNewGrid);
  advector->d_limiter = d_limiter;
  return advector;
}

/* ---------------------------------------------------------------------
 Function~  influxOutfluxVolume--
 Purpose~   calculate the individual outfluxes for each cell.
            This includes the only the slabs.
            
 Steps for each cell:  
 1) calculate the volume for each outflux
 3) set the influx_volume for the appropriate cell = to the q_outflux of the 
    adjacent cell. 

Implementation notes:
The outflux of volume is calculated in each cell in the computational domain
+ one layer of extra cells  surrounding the domain.The face-centered velocity 
needs to be defined on all faces for these cells 

See schematic diagram at bottom of ice.cc for del* definitions
 ---------------------------------------------------------------------  */

void
SecondOrderAdvector::inFluxOutFluxVolume( const SFCXVariable<double>& uvel_FC,
                                          const SFCYVariable<double>& vvel_FC,
                                          const SFCZVariable<double>& wvel_FC,
                                          const double& delT, 
                                          const Patch* patch,
                                          const int& indx,
                                          const bool& bulletProof_test,
                                          DataWarehouse* new_dw,
                                          advectVarBasket* VB)

{

  Vector dx = patch->dCell();

  double vol = dx.x()*dx.y()*dx.z();
  double delX = dx.x(), delY = dx.y(), delZ = dx.z();
  
  new_dw->allocateTemporary(VB->OFS, patch, Ghost::AroundCells, 1);
  // Compute outfluxes 

  //__________________________________
  //  At patch boundaries you need to extend
  // the computational footprint by one cell in ghostCells
  bool error = false;  
  int NGC =1;  // number of ghostCells

  ArrayView<const double> uvel( uvel_FC );
  ArrayView<const double> vvel( vvel_FC );
  ArrayView<const double> wvel( wvel_FC );
  ArrayView<fflux> outflux( VB->OFS );
  ArrayView<fflux> thickness( d_slabThickness );

  forEachCell( patch->getExtraCellIterator(NGC), [&](int i, int j, int k) {

    double delY_top    = std::max(0.0, (vvel(i,j+1,k) * delT));
    double delY_bottom = std::max(0.0,-(vvel(i,j,  k) * delT));
    double delX_right  = std::max(0.0, (uvel(i+1,j,k) * delT));
    double delX_left   = std::max(0.0,-(uvel(i,  j,k) * delT));
    double delZ_front  = std::max(0.0, (wvel(i,j,k+1) * delT));
    double delZ_back   = std::max(0.0,-(wvel(i,j,k  ) * delT));
    
    //__________________________________
    //   SLAB outfluxes
    double delX_Z = delX * delZ;
    double delX_Y = delX * delY;
    double delY_Z = delY * delZ;
    fflux& ofs = outflux(i,j,k);
    ofs.fflux[TOP]   = delY_top   * delX_Z;
    ofs.fflux[BOTTOM]= delY_bottom* delX_Z;
    ofs.fflux[RIGHT] = delX_right * delY_Z;
    ofs.fflux[LEFT]  = delX_left  * delY_Z;
    ofs.fflux[FRONT] = delZ_front * delX_Y;
    ofs.fflux[BACK]  = delZ_back  * delX_Y; 
    
    //__________________________________
    //  Bullet proofing
    double total_fluxout = 0.0;
    for(int face = TOP; face <= BACK; face++ )  {
      total_fluxout  += ofs.fflux[face];
    }
    if(total_fluxout > vol){
      error = true;
    }
        
    //__________________________________
    //  slab thicknesses.  The slab centroid offsets are computed
    //  from them in qAverageFlux, see slabCentroid().
    fflux& thick = thickness(i,j,k);
    thick.fflux[TOP]    = delY_top;
    thick.fflux[BOTTOM] = delY_bottom;
    thick.fflux[RIGHT]  = delX_right;
    thick.fflux[LEFT]   = delX_left;
    thick.fflux[FRONT]  = delZ_front;
    thick.fflux[BACK]   = delZ_back;
  });
  
  //__________________________________
  // if total_fluxout > vol then 
  // -find the cell, 
  // -set the outflux slab vol in all cells = 0.0,
  // -request that the time step be recomputed. 
  // -ignore if a recompute time step has already been requested
  bool rts = new_dw->recomputeTimeStep();

  if (error && bulletProof_test && !rts) {
    vector<IntVector> badCells;
    vector<fflux>  badOutflux;
  
    for(CellIterator iter = patch->getExtraCellIterator(NGC); !iter.done(); iter++) {
      const IntVector& c = *iter; 
      double total_fluxout = 0.0;
      fflux ofs = VB->OFS[c];
      
      for(int face = TOP; face <= BACK; face++ )  {
        total_fluxout  += VB->OFS[c].fflux[face];
        VB->OFS[c].fflux[face] = 0.0;
      }
      
      // keep track of which cells are bad
      if (vol - total_fluxout < 0.0) {
        badCells.push_back(c);
        badOutflux.push_back(ofs);
      }
    }  // cell iter
    warning_recomputeTimeStep( badCells,badOutflux, vol, indx, patch);
    cout << "\nA time step recompute has been requested \n " << endl;
    
  }  // if total_fluxout > vol  

  if (error && bulletProof_test) {
    new_dw->put( bool_or_vartype(true), VarLabel::find(abortTimeStep_name));
    new_dw->put( bool_or_vartype(true), VarLabel::find(recomputeTimeStep_name));
  }
  
  if (error && !bulletProof_test) {
    ostringstream mesg;
    cout << " WARNING: ICE Advection operator Influx/Outflux volume error:"
         << " Patch " << patch->getID()
         << ", Level " << patch->getLevel()->getIndex()<< endl;
  }
}
/*_____________________________________________________________________
 Function~ allocateWorkArrays
 Purpose   Allocate the arrays advectQ works in, unless an earlier quantity
           already did.  They hold values left by that quantity.
_____________________________________________________________________*/
template<class T>
void SecondOrderAdvector::allocateWorkArrays( DataWarehouse* new_dw,
                                              const Patch* patch,
                                              WorkArrays<T>& work )
{
  if (work.isAllocated) {
    return;
  }

  Ghost::GhostType  gac = Ghost::AroundCells;
  new_dw->allocateTemporary(work.q_CC,   patch,gac,2);
  new_dw->allocateTemporary(work.q_OAFS, patch,gac,1);
  new_dw->allocateTemporary(work.grad_x, patch,gac,1);
  new_dw->allocateTemporary(work.grad_y, patch,gac,1);
  new_dw->allocateTemporary(work.grad_z, patch,gac,1);
  work.isAllocated = true;
}

/*_____________________________________________________________________
 Function~ advectQ
_____________________________________________________________________*/
//       M A S S   ( non-compatible)
void SecondOrderAdvector::advectMass( const CCVariable<double>& mass,
                                      CCVariable<double>& mass_advected,
                                      advectVarBasket* varBasket)
{
  const Patch* patch = varBasket->patch;
  DataWarehouse* new_dw = varBasket->new_dw;
  
  allocateWorkArrays<double>(new_dw, patch, d_workD);
  CCVariable<double>& mass_grad_x = d_workD.grad_x;
  CCVariable<double>& mass_grad_y = d_workD.grad_y;
  CCVariable<double>& mass_grad_z = d_workD.grad_z;

  bool compatible = false;
  d_smokeOnOff = false;
  
  // compute the limited gradients of mass 
  gradQ<double>(mass, patch, mass_grad_x, mass_grad_y, mass_grad_z);
  
  limitedGradient<double>(compatible, mass, patch,
                          mass_grad_x, mass_grad_y, mass_grad_z);
                          
  // compute the value of q at the slab d_mass_slabs 
  // The other versions of advectQ need d_mass_slabs if compatible                                                
  qAverageFlux<double>( compatible, mass, d_notUsed_D, patch, d_mass_slabs, 
                        mass_grad_x, mass_grad_y, mass_grad_z);

  advectSlabs<double>(d_mass_slabs, patch,mass, mass_advected, 
                        d_notUsedX, d_notUsedY, d_notUsedZ, 
                        ignore_q_FC_calc_D(), varBasket);
                      
  // compute mass_CC/mass_vertex for each cell node                    
  mass_massVertex_ratio(mass, patch, mass_grad_x, mass_grad_y, mass_grad_z);
  
  q_FC_fluxes<double>(mass, d_mass_slabs,"mass", varBasket);
}


//__________________________________
//     D O U B L E
void SecondOrderAdvector::advectQ( const CCVariable<double>& A_CC,
                                   const CCVariable<double>& mass,
                                   CCVariable<double>& q_advected,
                                   advectVarBasket* varBasket)
{
  // pull variables out of the basket
  const Patch* patch       = varBasket->patch;
  DataWarehouse* new_dw    = varBasket->new_dw;
  bool useCompatibleFluxes = varBasket->useCompatibleFluxes;
  bool is_Q_massSpecific   = varBasket ->is_Q_massSpecific;
  
  d_smokeOnOff = false;
#if 0
  if(varBasket->desc == "scalar-f"){
    cout << " SCALAR-F--------------------------------- L-" <<patch->getLevel()->getIndex()<< endl;
    d_smokeOnOff = true;
  }
#endif

  allocateWorkArrays<double>(new_dw, patch, d_workD);
  CCVariable<double>& q_CC     = d_workD.q_CC;
  CCVariable<double>& q_grad_x = d_workD.grad_x;
  CCVariable<double>& q_grad_y = d_workD.grad_y;
  CCVariable<double>& q_grad_z = d_workD.grad_z;
  CCVariable<facedata<double> >& q_OAFS = d_workD.q_OAFS;

  // convert from flux to primitive var. if using compatible fluxes
  bool compatible = 
   flux_to_primitive<double>(useCompatibleFluxes,is_Q_massSpecific,
                             patch, A_CC, mass, q_CC); 
  
  // compute the limited gradients of q_CC
  // q_CC: (cv * T), sp_vol, scalar-f 
  gradQ<double>(q_CC, patch, q_grad_x, q_grad_y, q_grad_z); 
  

  limitedGradient<double>(compatible, q_CC, patch,
                          q_grad_x, q_grad_y,  q_grad_z);
                            
  // compute the value of q at the slab q_OAFS
  qAverageFlux<double>( compatible, q_CC, mass, patch, q_OAFS, 
                        q_grad_x, q_grad_y, q_grad_z);
        
  advectSlabs<double>(q_OAFS,patch,q_CC, q_advected, 
                        d_notUsedX, d_notUsedY, d_notUsedZ, 
                        ignore_q_FC_calc_D(), varBasket);
                      
  q_FC_fluxes<double>(q_CC, q_OAFS, varBasket->desc, varBasket);  
}
//__________________________________
//  S P E C I A L I Z E D   D O U B L E 
//  needed by implicit solve  ( Non-compatible)
void SecondOrderAdvector::advectQ( const CCVariable<double>& q_CC,
                                   const Patch* patch,
                                   CCVariable<double>& q_advected,
                                   advectVarBasket* varBasket,
                                   SFCXVariable<double>& q_XFC,
                                   SFCYVariable<double>& q_YFC,
                                   SFCZVariable<double>& q_ZFC,
                                   DataWarehouse* new_dw)
{
  d_smokeOnOff = false;

  allocateWorkArrays<double>(new_dw, patch, d_workD);
  CCVariable<double>& q_grad_x = d_workD.grad_x;
  CCVariable<double>& q_grad_y = d_workD.grad_y;
  CCVariable<double>& q_grad_z = d_workD.grad_z;
  CCVariable<facedata<double> >& q_OAFS = d_workD.q_OAFS;

  bool compatible = false;
  
  // compute the limited gradients    
  gradQ<double>(q_CC, patch, 
                q_grad_x, q_grad_y, q_grad_z); 
  
  limitedGradient<double>(compatible, q_CC, patch,
                          q_grad_x,q_grad_y, q_grad_z);

  // compute the value of q_CC at the slab q_OAFS 
  qAverageFlux<double>( compatible, q_CC, d_notUsed_D, patch, q_OAFS, 
                        q_grad_x, q_grad_y, q_grad_z);

  // let a derived advector adjust the slab values (default: no-op)
  adjustSlabs( q_OAFS, patch );
        
  advectSlabs<double>(q_OAFS,patch, q_CC, q_advected, 
                      q_XFC, q_YFC, q_ZFC, save_q_FC(), varBasket);
                      
  q_FC_PlusFaces( q_OAFS, q_CC, patch, q_XFC, q_YFC, q_ZFC, varBasket);
  
  // fluxes on faces at the coarse fine interfaces                    
  q_FC_fluxes<double>(q_CC, q_OAFS, "vol_frac", varBasket);
}
//__________________________________
//     V E C T O R
void SecondOrderAdvector::advectQ(const CCVariable<Vector>& A_CC,
                                  const CCVariable<double>& mass,
                                  CCVariable<Vector>& q_advected,
                                  advectVarBasket* varBasket)
{

  // pull variables out of the basket
  const Patch* patch       = varBasket->patch;
  DataWarehouse* new_dw    = varBasket->new_dw;
  bool useCompatibleFluxes = varBasket->useCompatibleFluxes;
  bool is_Q_massSpecific   = varBasket->is_Q_massSpecific;
  d_smokeOnOff = false;

  allocateWorkArrays<Vector>(new_dw, patch, d_workV);
  CCVariable<Vector>& q_CC     = d_workV.q_CC;
  CCVariable<Vector>& q_grad_x = d_workV.grad_x;
  CCVariable<Vector>& q_grad_y = d_workV.grad_y;
  CCVariable<Vector>& q_grad_z = d_workV.grad_z;
  CCVariable<facedata<Vector> >& q_OAFS = d_workV.q_OAFS;

  // convert from flux to primitive var. if using compatible fluxes
  bool compatible = 
   flux_to_primitive<Vector>(useCompatibleFluxes,is_Q_massSpecific,
                             patch, A_CC, mass, q_CC); 

  // compute the limited gradients of q_CC   
  gradQ<Vector>(q_CC, patch, q_grad_x, q_grad_y, q_grad_z); 
  
  limitedGradient<Vector>(compatible, q_CC, patch,
                          q_grad_x,q_grad_y,q_grad_z);

  // compute the value of q_CC at the slab q_OAFS 
  qAverageFlux<Vector>( compatible, q_CC, mass, patch, q_OAFS, 
                        q_grad_x, q_grad_y, q_grad_z);

  advectSlabs<Vector>(q_OAFS,patch, q_CC, q_advected, 
                      d_notUsedX, d_notUsedY, d_notUsedZ, 
                      ignore_q_FC_calc_V(), varBasket);

  q_FC_fluxes<Vector>(q_CC, q_OAFS, varBasket->desc, varBasket);  
}

/*_____________________________________________________________________
 Function~  Advect--  driver program that does the advection  
_____________________________________________________________________*/
template < class T, typename F>
void SecondOrderAdvector::advectSlabs( CCVariable<facedata<T> >& q_OAFS,
                                       const Patch* patch,
                                       const CCVariable<T>& q_CC,              
                                       CCVariable<T>& q_advected,
                                       SFCXVariable<double>& q_XFC,
                                       SFCYVariable<double>& q_YFC,
                                       SFCZVariable<double>& q_ZFC,
                                       F save_q_FC,
                                       advectVarBasket* VB)  // function is passed in
  
{
                                 //  W A R N I N G
  Vector dx = patch->dCell();    // assumes equal cell spacing             
  double invVol = 1.0/(dx.x() * dx.y() * dx.z());     

  ArrayView<const fflux> outflux( VB->OFS );
  ArrayView<const facedata<T> > q_slab( q_OAFS );
  ArrayView<T> q_adv( q_advected );

  forEachCell( patch->getCellIterator(), [&](int i, int j, int k) {

    // this cell and the adjacent cells: TOP, BOTTOM, RIGHT, LEFT, FRONT, BACK
    const fflux& ofs       = outflux(i,j,k);
    const fflux* ofsAdj[6] = { &outflux(i,j+1,k), &outflux(i,j-1,k),
                               &outflux(i+1,j,k), &outflux(i-1,j,k),
                               &outflux(i,j,k+1), &outflux(i,j,k-1) };

    const facedata<T>& slab       = q_slab(i,j,k);
    const facedata<T>* slabAdj[6] = { &q_slab(i,j+1,k), &q_slab(i,j-1,k),
                                      &q_slab(i+1,j,k), &q_slab(i-1,j,k),
                                      &q_slab(i,j,k+1), &q_slab(i,j,k-1) };
    T q_face_flux[6];
    double faceVol[6];
         
    T sum_q_face_flux(0.0);
    for(int f = TOP; f <= BACK; f++ )  { 
      //__________________________________
      //   S L A B S
      double outfluxVol = ofs.fflux[OF_slab[f]];
      double influxVol  = ofsAdj[f]->fflux[IF_slab[f]];

      T q_faceFlux_tmp = slabAdj[f]->fdata[IF_slab[f]] * influxVol
                       - slab.fdata[OF_slab[f]] * outfluxVol;
                                
      faceVol[f]       = outfluxVol +  influxVol;
      q_face_flux[f]   = q_faceFlux_tmp; 
      sum_q_face_flux += q_faceFlux_tmp;
    }  
    q_adv(i,j,k) = sum_q_face_flux*invVol;
    

    //__________________________________
    //  inline function to compute q_FC 
    save_q_FC(IntVector(i,j,k), q_XFC, q_YFC, q_ZFC, faceVol, q_face_flux, q_CC);
  });
}
//______________________________________________________________________
template <class T>
void
SecondOrderAdvector::qAverageFlux( const bool useCompatibleFluxes,
                                   const CCVariable<T>& q_CC,
                                   const CCVariable<double>& mass_CC,
                                   const Patch* patch,
                                   CCVariable<facedata<T> >& q_OAFS,
                                   const CCVariable<T>& grad_x,
                                   const CCVariable<T>& grad_y,
                                   const CCVariable<T>& grad_z)
  
{
  //__________________________________
  // At inner patch boundaries you need to extend
  // the computational footprint by one cell in ghostCells
  // This operates over the extra cells
  int NGC =1;  // number of ghostCells
  Vector dx = patch->dCell();
  
  ArrayView<const T> q( q_CC );
  ArrayView<const T> gradX( grad_x );
  ArrayView<const T> gradY( grad_y );
  ArrayView<const T> gradZ( grad_z );
  ArrayView<const fflux> thickness( d_slabThickness );
  ArrayView<facedata<T> > q_slabs( q_OAFS );

  if (!useCompatibleFluxes) {  // non-compatible advection 
    forEachCell( patch->getExtraCellIterator(NGC), [&](int i, int j, int k) {

      T Q_CC = q(i,j,k);
      T q_grad_X = gradX(i,j,k);
      T q_grad_Y = gradY(i,j,k);
      T q_grad_Z = gradZ(i,j,k);
      facedata<T>& q_slab = q_slabs(i,j,k);
      double rx[6], ry[6], rz[6];
      slabCentroid( thickness(i,j,k), dx, rx, ry, rz );

      for (int face = TOP; face <= BACK; face ++){
        q_slab.fdata[face] = q_grad_X * rx[face] +         
                              q_grad_Y * ry[face] +               
                              q_grad_Z * rz[face] + Q_CC;   
      } 
    });
  }
  
  if (useCompatibleFluxes) {   // compatible fluxes  
    ArrayView<const double> m( mass_CC );
    ArrayView<const facedata<double> > mass_slabs( d_mass_slabs );

    forEachCell( patch->getExtraCellIterator(NGC), [&](int i, int j, int k) {

      T Q_CC = q(i,j,k);
      T q_grad_X = gradX(i,j,k);
      T q_grad_Y = gradY(i,j,k);
      T q_grad_Z = gradZ(i,j,k);
      
      facedata<T>& q_slab = q_slabs(i,j,k);
      double rx[6], ry[6], rz[6];
      slabCentroid( thickness(i,j,k), dx, rx, ry, rz );
      const facedata<double> mass_slab = mass_slabs(i,j,k);
      const double mass = m(i,j,k);
      
      for (int face = TOP; face <= BACK; face ++){
        q_slab.fdata[face] = mass_slab.fdata[face] * Q_CC 
            + mass * ( q_grad_X * rx[face] +         
                       q_grad_Y * ry[face] +               
                       q_grad_Z * rz[face]);
      } 
    });
  }
}
/*_____________________________________________________________________
 Function~ q_FC_operator
  Compute q at the face center of each cell
_____________________________________________________________________*/
template<class T>
void SecondOrderAdvector::q_FC_operator(CellIterator iter, 
                                        IntVector adj_offset,
                                        const int face,
                                        const CCVariable< fflux >& OFS,
                                        const CCVariable<facedata<double> >& q_OAFS,
                                        const CCVariable<double>& q_CC,
                                        T& q_FC)
{ 
  for(;!iter.done(); iter++){
    IntVector R = *iter;      
    IntVector L = R + adj_offset; 
     
     // face:           LEFT,   BOTTOM,   BACK  
     // IF_slab[face]:  RIGHT,  TOP,      FRONT
    double outfluxVol = OFS[R].fflux[face];
    double influxVol  = OFS[L].fflux[IF_slab[face]];
                       
    double q_faceFlux = q_OAFS[L].fdata[IF_slab[face]] * influxVol 
                      - q_OAFS[R].fdata[face] * outfluxVol;
                      
    double faceVol = outfluxVol + influxVol;
    
    double q_tmp_FC = fabs(q_faceFlux)/(faceVol + 1.0e-100);
    
    // if q_tmp_FC = 0.0 then set it equal to q_CC[c]
    q_FC[R] = equalZero(q_faceFlux, q_CC[R], q_tmp_FC);
  }
}

/*_____________________________________________________________________
 Function~  q_FC_PlusFaces
 Compute q_FC values on the faces between the extra cells
 and the interior domain only on the x+, y+, z+ patch faces 
_____________________________________________________________________*/
void SecondOrderAdvector::q_FC_PlusFaces( const CCVariable<facedata<double> >& q_OAFS,
                                          const CCVariable<double>& q_CC,
                                          const Patch* patch,
                                          SFCXVariable<double>& q_XFC,
                                          SFCYVariable<double>& q_YFC,
                                          SFCZVariable<double>& q_ZFC,
                                          advectVarBasket* vb)
{                                                  
  vector<IntVector> adj_offset(3);
  adj_offset[0] = IntVector(-1, 0, 0);    // X faces
  adj_offset[1] = IntVector(0, -1, 0);    // Y faces
  adj_offset[2] = IntVector(0,  0, -1);   // Z faces
  Patch::FaceIteratorType MEC = Patch::ExtraMinusEdgeCells;
  
  IntVector patchOnBoundary = patch->noNeighborsHigh();
  // only work on patches that are at the edge of the computational domain
  
  if (patchOnBoundary.x() == 1 ){  
    CellIterator Xiter=patch->getFaceIterator(Patch::xplus,MEC);
    q_FC_operator<SFCXVariable<double> >(Xiter, adj_offset[0],LEFT,  
                                        vb->OFS, q_OAFS,q_CC,q_XFC);  
  }
  if (patchOnBoundary.y() == 1){
    CellIterator Yiter=patch->getFaceIterator(Patch::yplus,MEC);
    q_FC_operator<SFCYVariable<double> >(Yiter, adj_offset[1],BOTTOM,
                                        vb->OFS, q_OAFS,q_CC,q_YFC);
  }
  if (patchOnBoundary.z() == 1){
    CellIterator Ziter=patch->getFaceIterator(Patch::zplus,MEC);
    q_FC_operator<SFCZVariable<double> >(Ziter, adj_offset[2],BACK,  
                                        vb->OFS, q_OAFS,q_CC,q_ZFC);   
  }
}

/*_____________________________________________________________________
 Function~ q_FC_flux_operator
 Compute the flux of q across a face.  The flux is need by the AMR 
 refluxing operation
_____________________________________________________________________*/
template<class T, class V>
void SecondOrderAdvector::q_FC_flux_operator(CellIterator iter, 
                                             IntVector adj_offset,
                                             const int face,
                                             const Patch* patch,
                                             const bool is_Q_massSpecific,
                                             const CCVariable< fflux >& OFS,
                                             const CCVariable<facedata<V> >& q_OAFS,
                                             T& q_FC_flux)
{ 
  Vector dx = patch->dCell();
  double invVol = 1.0;
  
  if(is_Q_massSpecific){
    invVol = 1.0/(dx.x() * dx.y() * dx.z());
  }

  int out_indx = OF_slab[face];
  int in_indx  = IF_slab[face];
  
  for(;!iter.done(); iter++){
    IntVector c = *iter;      
    IntVector ac = c + adj_offset; 
     
     // face:           LEFT,   BOTTOM,   BACK  
     // IF_slab[face]:  RIGHT,  TOP,      FRONT
    double outfluxVol = OFS[c].fflux[out_indx];
    double influxVol  = OFS[ac].fflux[in_indx];
                       
    //  if(is_Q_massSpecific) then
    //    q_OAFS = (mass, momentum, sp_vol*mass, transportedVars) 
    //  else
    //    q_OAFS = (vol_frac)
    //  be careful with the units.
    //
    q_FC_flux[c] += (q_OAFS[ac].fdata[in_indx] * influxVol 
                   - q_OAFS[c].fdata[out_indx] * outfluxVol) * invVol;
  }
}
/*_____________________________________________________________________
 Function~  q_FC_fluxes
 Computes the sum(flux of q at the face center) over all subcycle timesteps
 on the fine level.  We only need to hit the cell that are on a coarse-fine 
 interface, ignoring the extraCells.
_____________________________________________________________________*/
template<class T>
void SecondOrderAdvector::q_FC_fluxes(const CCVariable<T>& /*q_CC*/,
                                      const CCVariable<facedata<T> >& q_OAFS,
                                      const string& desc,
                                      advectVarBasket* vb)
{
  if(vb->doRefluxing){
    // pull variables from the basket
    const int indx = vb->indx;
    const Patch* patch = vb->patch;
    DataWarehouse* new_dw = vb->new_dw;
    DataWarehouse* old_dw = vb->old_dw;
    bool is_Q_massSpecific = vb->is_Q_massSpecific;
    const double AMR_subCycleProgressVar = vb->AMR_subCycleProgressVar;
    
    // form the label names
    string x_name = desc + "_X_FC_flux";
    string y_name = desc + "_Y_FC_flux";
    string z_name = desc + "_Z_FC_flux";

    // get the varLabels
    VarLabel* xlabel = VarLabel::find(x_name);
    VarLabel* ylabel = VarLabel::find(y_name);
    VarLabel* zlabel = VarLabel::find(z_name);  
    if (xlabel == nullptr || ylabel == nullptr || zlabel == nullptr){
      throw InternalError( "Advector: q_FC_fluxes: variable label not found: " 
                            + x_name + " or " + y_name + " or " + z_name, __FILE__, __LINE__);
    }
    Ghost::GhostType  gn  = Ghost::None;
    SFCXVariable<T> q_X_FC_flux;
    SFCYVariable<T> q_Y_FC_flux;
    SFCZVariable<T> q_Z_FC_flux;

    new_dw->allocateAndPut(q_X_FC_flux, xlabel,indx, patch);
    new_dw->allocateAndPut(q_Y_FC_flux, ylabel,indx, patch);
    new_dw->allocateAndPut(q_Z_FC_flux, zlabel,indx, patch); 

    if(AMR_subCycleProgressVar == 0){   // at the beginning of the cycle 
      q_X_FC_flux.initialize(T(0.0));   // initialize the fluxes
      q_Y_FC_flux.initialize(T(0.0));
      q_Z_FC_flux.initialize(T(0.0));
    }else{
      constSFCXVariable<T> q_X_FC_flux_old;
      constSFCYVariable<T> q_Y_FC_flux_old;
      constSFCZVariable<T> q_Z_FC_flux_old;
      old_dw->get(q_X_FC_flux_old, xlabel, indx, patch, gn,0);
      old_dw->get(q_Y_FC_flux_old, ylabel, indx, patch, gn,0);
      old_dw->get(q_Z_FC_flux_old, zlabel, indx, patch, gn,0);
      q_X_FC_flux.copyData(q_X_FC_flux_old);
      q_Y_FC_flux.copyData(q_Y_FC_flux_old);
      q_Z_FC_flux.copyData(q_Z_FC_flux_old);
    }
    vector<IntVector> adj_offset(3);
    adj_offset[0] = IntVector(-1, 0, 0);    // X faces
    adj_offset[1] = IntVector(0, -1, 0);    // Y faces
    adj_offset[2] = IntVector(0,  0, -1);   // Z faces
                       
    CellIterator XFC_iter = patch->getSFCXIterator();
    CellIterator YFC_iter = patch->getSFCYIterator();
    CellIterator ZFC_iter = patch->getSFCZIterator();
    
    q_FC_flux_operator<SFCXVariable<T>, T>(XFC_iter, adj_offset[0], LEFT, patch,
                                           is_Q_massSpecific, vb->OFS, q_OAFS, q_X_FC_flux); 

    q_FC_flux_operator<SFCYVariable<T>, T>(YFC_iter, adj_offset[1], BOTTOM, patch,
                                           is_Q_massSpecific, vb->OFS, q_OAFS, q_Y_FC_flux); 

    q_FC_flux_operator<SFCZVariable<T>, T>(ZFC_iter, adj_offset[2], BACK, patch,
                                           is_Q_massSpecific, vb->OFS, q_OAFS, q_Z_FC_flux);
                                           
 /*`==========TESTING==========*/    
#ifdef REFLUX_DBG                
                        
    vector<Patch::FaceType>::const_iterator itr;  
    for (itr  = patch->getCoarseFineInterfaceFaces()->begin(); 
         itr != patch->getCoarseFineInterfaceFaces()->end(); ++itr){
      Patch::FaceType patchFace = *itr;
      string name = patch->getFaceName(patchFace);


      if(is_rightFace_variable(name,desc)){
        cout << " ------------ SecondOrderAdvector::q_FC_fluxes " << desc<< endl;
        cout << "AMR_subCycleProgressVar " << AMR_subCycleProgressVar << " Level " << patch->getLevel()->getIndex()
              << " Patch " << patch->getGridIndex()<< endl;
        cout <<" patchFace " << name << " " ;

        IntVector shift = patch->faceDirection(patchFace);
        shift = Uintah::Max(IntVector(0,0,0), shift);  // set -1 values to 0
        
        Patch::FaceIteratorType IFC = Patch::InteriorFaceCells;
        
        CellIterator iter =patch->getFaceIterator(patchFace, IFC);
        IntVector begin = iter.begin() + shift;
        IntVector end   = iter.end() + shift;

        IntVector half  = (end - begin)/IntVector(2,2,2) + begin;
        if(patchFace == Patch::xminus || patchFace == Patch::xplus){
          cout << half << " \t sum_q_flux " << q_X_FC_flux[half] <<  endl; 
        } 
        if(patchFace == Patch::yminus || patchFace == Patch::yplus){
          cout << half << " \t sum_q_flux " << q_Y_FC_flux[half] <<  endl;
        }
        if(patchFace == Patch::zminus || patchFace == Patch::zplus){
          cout << half << " \t sum_q_flux " << q_Z_FC_flux[half] <<  endl;
        }
      } 
    } 
#endif
  /*===========TESTING==========`*/
  }   
}
