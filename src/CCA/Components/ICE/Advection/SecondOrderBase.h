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

#ifndef UINTAH_SECOND_ORDER_BASE_H
#define UINTAH_SECOND_ORDER_BASE_H

#include <CCA/Components/ICE/Advection/Advector.h>
#include <CCA/Ports/DataWarehouse.h>
#include <Core/Disclosure/TypeDescription.h>
#include <Core/Exceptions/InternalError.h>
#include <Core/Grid/Variables/CellIterator.h>
#include <Core/Grid/Patch.h>
#include <Core/Grid/Variables/CCVariable.h>
#include <Core/Grid/Ghost.h>

#define d_SMALL_NUM 1e-100
//#define DUMP_LIMITER
namespace Uintah {

class SecondOrderBase {

public:
  SecondOrderBase();
  virtual ~SecondOrderBase();
  
  template<class T>
  void limitedGradient( const bool useCompatibleFluxes,
                        const CCVariable<T>& q_CC,
                        const Patch* patch,
                        CCVariable<T>& q_grad_x,
                        CCVariable<T>& q_grad_y,
                        CCVariable<T>& q_grad_z);

  template<class T>                                    
  void gradQ( const CCVariable<T>& q_CC,
              const Patch* patch,
              CCVariable<T>& q_grad_x,
              CCVariable<T>& q_grad_y,
              CCVariable<T>& q_grad_z);
 
  void mass_massVertex_ratio( const CCVariable<double>& mass_CC,
                              const Patch* patch,
                              const CCVariable<double>& q_grad_x,  
                              const CCVariable<double>& q_grad_y,  
                              const CCVariable<double>& q_grad_z); 

  template <class T>
  bool 
  flux_to_primitive( const bool useCompatibleFluxes,
                     const bool is_Q_mass_specific,
                     const Patch* patch,
                     const CCVariable<T>& A_CC,
                     const CCVariable<double>& mass,
                     CCVariable<T>& q_CC);
                       
  CCVariable<fflux> d_r_out_x;
  CCVariable<fflux> d_r_out_y; 
  CCVariable<fflux> d_r_out_z;
  CCVariable<vertex<double> > d_mass_massVertex;
  
  bool d_smokeOnOff; 
};

/*_____________________________________________________________________
 Function~ gradQ
 Purpose   Find the x, y, z gradients of q_CC, centered differencing 
_____________________________________________________________________*/
template <class T>
void
SecondOrderBase::gradQ( const CCVariable<T>& q_CC,
                        const Patch* patch,
                        CCVariable<T>& q_grad_x,
                        CCVariable<T>& q_grad_y,
                        CCVariable<T>& q_grad_z)
{
  T zero(0.0);
  q_grad_x.initialize(zero);
  q_grad_y.initialize(zero);
  q_grad_z.initialize(zero);

  Vector dx = patch->dCell();
  Vector inv_2del;
  inv_2del.x(1.0/(2.0 * dx.x()) );
  inv_2del.y(1.0/(2.0 * dx.y()) );
  inv_2del.z(1.0/(2.0 * dx.z()) );

  //__________________________________
  //  At patch boundaries you need to extend
  // the computational footprint by one cell in ghostCells

  int NGC =1;  // numer of ghostCells
  for(CellIterator iter = patch->getCellIterator(NGC); !iter.done(); iter++) {  
    const IntVector& c = *iter;
    
    IntVector r = c + IntVector( 1, 0, 0);
    IntVector l = c + IntVector(-1, 0, 0);
    IntVector t = c + IntVector( 0, 1, 0);
    IntVector b = c + IntVector( 0,-1, 0);
    IntVector f = c + IntVector( 0, 0, 1);    
    IntVector bk= c + IntVector( 0, 0,-1);

    q_grad_x[c] = (q_CC[r] - q_CC[l]) * inv_2del.x();
    q_grad_y[c] = (q_CC[t] - q_CC[b]) * inv_2del.y();
    q_grad_z[c] = (q_CC[f] - q_CC[bk])* inv_2del.z();
  }

  //__________________________________
  // Iterate over the coarsefine interface faces
  // use one-sided first order differencing to compute the gradient
 std::vector<Patch::FaceType>  faces;
 patch->getCoarseFaces(faces);
 
 std::vector<Patch::FaceType>::const_iterator f_iter;
 
  for (f_iter  = faces.begin(); f_iter != faces.end(); ++f_iter){
    Patch::FaceType face = *f_iter;
    IntVector axes = patch->getFaceAxes(face);
    int P_dir = axes[0]; // find the principal dir
    IntVector offset(0,0,0);
    offset[P_dir] = 1;
    
    Patch::FaceIteratorType PEC = Patch::ExtraPlusEdgeCells;
    CellIterator faceCells =patch->getFaceIterator(face, PEC);
    for (CellIterator itr=faceCells; !itr.done(); itr++) {
      const IntVector& c = *itr;
      q_grad_x[c] = 0.0;
      q_grad_y[c] = 0.0;
      q_grad_z[c] = 0.0;
    }
    
    switch (face) {
    case Patch::xplus:
      for (CellIterator itr=faceCells; !itr.done(); itr++) {
        const IntVector& c = *itr;
        q_grad_x[c] = (q_CC[c] - q_CC[c - offset])/dx.x();
      }
      break;
    case Patch::xminus:
      for (CellIterator itr=faceCells; !itr.done(); itr++) {  
        const IntVector& c = *itr;
        q_grad_x[c] = (q_CC[c + offset] - q_CC[c])/dx.x();
      }
      break;
    case Patch::yplus:
      for (CellIterator itr=faceCells; !itr.done(); itr++) { 
        const IntVector& c = *itr;
        q_grad_y[c] = (q_CC[c] - q_CC[c - offset])/dx.y();
      }
      break;
    case Patch::yminus:
      for (CellIterator itr=faceCells; !itr.done(); itr++) {
        const IntVector& c = *itr;
        q_grad_y[c] = (q_CC[c + offset] - q_CC[c])/dx.y();
      }
      break;
    case Patch::zplus:
      for (CellIterator itr=faceCells; !itr.done(); itr++) {
        const IntVector& c = *itr;
        q_grad_z[c] = (q_CC[c] - q_CC[c - offset])/dx.z();
      }
      break;
    case Patch::zminus:
      for (CellIterator itr=faceCells; !itr.done(); itr++) {
        const IntVector& c = *itr;
        q_grad_z[c] = (q_CC[c + offset] - q_CC[c])/dx.z();
      }
      break;
    case Patch::numFaces:
      break;
    case Patch::invalidFace:
      break; 
    }
  }
}
/*_____________________________________________________________________
 Function~ convertFlux_to_primitive.
 Purpose: - IF using compatible fluxes convert flux into primitive variable  
          - For compatible fluxes, q_CC MUST be a mass-specific quantity
            Test for it.
_____________________________________________________________________*/
template <class T>
bool 
SecondOrderBase::flux_to_primitive( const bool useCompatibleFluxes,
                                    const bool is_Q_mass_specific,
                                    const Patch* patch,
                                    const CCVariable<T>& A_CC,
                                    const CCVariable<double>& mass,
                                    CCVariable<T>& q_CC)
{


  // bulletproofing
  if(useCompatibleFluxes && !is_Q_mass_specific){
    throw InternalError("ICE:SecondOrderAdvection:\n"
    " For compatible fluxes, Q_CC must be a mass-specific quantity \n", __FILE__, __LINE__);
  }
                // compatible fluxes.
  if(useCompatibleFluxes && is_Q_mass_specific) { 
    int NGC =2;  // number of ghostCells
    for(CellIterator iter = patch->getExtraCellIterator(NGC); !iter.done(); iter++) {  
     
      const IntVector& c = *iter;
      q_CC[c] = A_CC[c]/mass[c];
    }
    return true;
  } else {      // non-compatible fluxes
    q_CC.copyData(A_CC);
    return false;
  }
}
/*_____________________________________________________________________
 Function~ limitedGradient
 Purpose   Limit the gradients of q_CC so that the values extrapolated to
           the 8 cell vertices stay within the max and min of the 6
           neighboring cell-centered values.  The vertex values,
           Equation 3.3.5 of reference, and the neighbor max/min are
           evaluated in local variables, so no temporary arrays are needed.
           There are 2 different equations for the vertex values depending on
           if q_CC is mass specific and we're using compatible fluxes.
           d_mass_massVertex must be set before calling this with compatible
           fluxes (see mass_massVertex_ratio).
_____________________________________________________________________*/
template <class T>
void SecondOrderBase::limitedGradient( const bool usingCompatibleFluxes,
                                       const CCVariable<T>& q_CC,
                                       const Patch* patch,
                                       CCVariable<T>& q_grad_x,
                                       CCVariable<T>& q_grad_y,
                                       CCVariable<T>& q_grad_z)
{
  T  frac,temp, zero(0.);
  T  gradLim_max, gradLim_min;
  T unit = T(1.0);
  T SN = T(d_SMALL_NUM);

  Vector dx = patch->dCell();
  double dx_2 = dx.x()/2.0;  // distance from cell center to vertex
  double dy_2 = dx.y()/2.0;
  double dz_2 = dx.z()/2.0;

  //__________________________________
  //  Cells on a coarse fine interface face use a one-sided stencil
  //  to find the max/min of the surrounding cells.  Save the cell range of
  //  each of those faces.
  std::vector<Patch::FaceType>  faces;
  patch->getCoarseFaces(faces);
  IntVector cl = patch->getExtraCellLowIndex();
  IntVector ch = patch->getExtraCellHighIndex() - IntVector(1,1,1);
  Patch::FaceIteratorType MEC = Patch::ExtraMinusEdgeCells;

  std::vector<IntVector> cfFaceLow;
  std::vector<IntVector> cfFaceHigh;                    // exclusive
  for (size_t i = 0; i < faces.size(); i++) {
    CellIterator faceCells = patch->getFaceIterator(faces[i], MEC);
    cfFaceLow.push_back(  faceCells.begin() );
    cfFaceHigh.push_back( faceCells.end() );
  }

#ifdef DUMP_LIMITER
  static int counter;
  FILE *fp;
  if(d_smokeOnOff){
    ostringstream fname;
    fname<<"limiter/"<<counter<< ".dat";
    std::string filename = fname.str();

    fp = fopen(filename.c_str(), "w");
    counter +=1;
  }
# endif

  //__________________________________
  //  At patch boundaries you need to extend
  // the computational footprint by one cell in ghostCells
  int NGC =1;  // number of ghostCells
  for(CellIterator iter = patch->getCellIterator(NGC); !iter.done(); iter++) {
    const IntVector& c = *iter;

    T q_vrtx_max, q_vrtx_min;
    T Q_CC = q_CC[c];

    //__________________________________
    // q_vertex: the cell value extrapolated to each of the 8 vertices
    T xterm = q_grad_x[c] * dx_2;
    T yterm = q_grad_y[c] * dy_2;
    T zterm = q_grad_z[c] * dz_2;
    vertex<T> q_vrtx;

    if(!usingCompatibleFluxes) {        // non-compatible advection
      q_vrtx.d_vrtx[0] = Q_CC + (-xterm - yterm - zterm);
      q_vrtx.d_vrtx[1] = Q_CC + (-xterm - yterm + zterm);
      q_vrtx.d_vrtx[2] = Q_CC + (-xterm + yterm - zterm);
      q_vrtx.d_vrtx[3] = Q_CC + (-xterm + yterm + zterm);
      q_vrtx.d_vrtx[4] = Q_CC + (xterm - yterm - zterm);
      q_vrtx.d_vrtx[5] = Q_CC + (xterm - yterm + zterm);
      q_vrtx.d_vrtx[6] = Q_CC + (xterm + yterm - zterm);
      q_vrtx.d_vrtx[7] = Q_CC + (xterm + yterm + zterm);
    } else {                            // compatible advection
      const vertex<double>& mass_ratio = d_mass_massVertex[c];

      q_vrtx.d_vrtx[0] = Q_CC + (-xterm - yterm - zterm) * mass_ratio.d_vrtx[0];
      q_vrtx.d_vrtx[1] = Q_CC + (-xterm - yterm + zterm) * mass_ratio.d_vrtx[1];
      q_vrtx.d_vrtx[2] = Q_CC + (-xterm + yterm - zterm) * mass_ratio.d_vrtx[2];
      q_vrtx.d_vrtx[3] = Q_CC + (-xterm + yterm + zterm) * mass_ratio.d_vrtx[3];
      q_vrtx.d_vrtx[4] = Q_CC + (xterm - yterm - zterm)  * mass_ratio.d_vrtx[4];
      q_vrtx.d_vrtx[5] = Q_CC + (xterm - yterm + zterm)  * mass_ratio.d_vrtx[5];
      q_vrtx.d_vrtx[6] = Q_CC + (xterm + yterm - zterm)  * mass_ratio.d_vrtx[6];
      q_vrtx.d_vrtx[7] = Q_CC + (xterm + yterm + zterm)  * mass_ratio.d_vrtx[7];
    }

    //__________________________________
    // q_vertex (max/min)
    q_vrtx_max = q_vrtx.d_vrtx[0];
    q_vrtx_min = q_vrtx.d_vrtx[0];

    for (int i=1;i<8;i++){
      q_vrtx_max = Max(q_vrtx_max,q_vrtx.d_vrtx[i]);
      q_vrtx_min = Min(q_vrtx_min,q_vrtx.d_vrtx[i]);
    }

    //__________________________________
    // max/min of the surrounding cell-centered values
    bool onCoarseFineFace = false;
    for (size_t i = 0; i < cfFaceLow.size(); i++) {
      const IntVector& lo = cfFaceLow[i];
      const IntVector& hi = cfFaceHigh[i];
      if ( c.x() >= lo.x() && c.x() < hi.x() &&
           c.y() >= lo.y() && c.y() < hi.y() &&
           c.z() >= lo.z() && c.z() < hi.z() ) {
        onCoarseFineFace = true;
      }
    }

    T q_CC_max, q_CC_min;

    if (onCoarseFineFace) {
      q_CC_max = T(-DBL_MAX);
      q_CC_min = T(DBL_MAX);

      for (int dir=0; dir<3; dir++ ) {
        IntVector R = c;
        IntVector L = c;
        R[dir] += 1;
        L[dir] -= 1;

        // intersection with the patch boundary
        L[dir] = Max(cl[dir], L[dir]);
        R[dir] = Min(ch[dir], R[dir]);

        q_CC_max = Max(q_CC_max, q_CC[R]);
        q_CC_min = Min(q_CC_min, q_CC[L]);
      }
    } else {
      IntVector r = c + IntVector( 1, 0, 0);
      IntVector l = c + IntVector(-1, 0, 0);
      IntVector t = c + IntVector( 0, 1, 0);
      IntVector b = c + IntVector( 0,-1, 0);
      IntVector f = c + IntVector( 0, 0, 1);
      IntVector bk= c + IntVector( 0, 0,-1);

      T q_R  = q_CC[r];
      T q_L  = q_CC[l];
      T q_T  = q_CC[t];
      T q_B  = q_CC[b];
      T q_F  = q_CC[f];
      T q_BK = q_CC[bk];

      q_CC_max = Max( q_R, q_L );
      q_CC_max = Max( q_CC_max, q_T );
      q_CC_max = Max( q_CC_max, q_B );
      q_CC_max = Max( q_CC_max, q_F );
      q_CC_max = Max( q_CC_max, q_BK );

      q_CC_min = Min( q_R, q_L );
      q_CC_min = Min( q_CC_min, q_T );
      q_CC_min = Min( q_CC_min, q_B );
      q_CC_min = Min( q_CC_min, q_F );
      q_CC_min = Min( q_CC_min, q_BK );
    }

    //__________________________________
    // gradient limiter
    frac = (q_CC_max - Q_CC + SN)/(q_vrtx_max - Q_CC + SN);
    gradLim_max = Max(zero, frac);

    frac = (q_CC_min - Q_CC + SN)/(q_vrtx_min - Q_CC + SN);
    gradLim_min = Max(zero, frac);

    temp = Min(unit, gradLim_max);
    temp = Min(temp, gradLim_min);
    T gradLim = temp;
#ifdef DUMP_LIMITER
    if(d_smokeOnOff && c.y() == 0 && c.z() == 0){
      fprintf(fp, "%i %16.15E\n",  c.x(),gradLim);
    }
#endif

    q_grad_x[c] = q_grad_x[c] * gradLim;
    q_grad_y[c] = q_grad_y[c] * gradLim;
    q_grad_z[c] = q_grad_z[c] * gradLim;
  }

#ifdef DUMP_LIMITER
  if(d_smokeOnOff){
    fclose(fp);
  }
#endif

}

} // end namespace Uintah

#endif
