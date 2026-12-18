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
#include <CCA/Components/ICE/Advection/ArrayView.h>
#include <CCA/Components/ICE/Advection/GradientLimiters.h>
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
                       
  // thickness of the slab leaving each face of a cell: TOP, BOTTOM, RIGHT, LEFT, FRONT, BACK
  CCVariable<fflux> d_slabThickness;
  CCVariable<vertex<double> > d_mass_massVertex;
  
  bool d_smokeOnOff; 

  GradientLimiter d_limiter = GradientLimiter::DukowiczKodis;

private:
  template<class T>
  void directionalGradient( const bool useCompatibleFluxes,
                        const CCVariable<T>& q_CC,
                        const Patch* patch,
                        CCVariable<T>& q_grad_x,
                        CCVariable<T>& q_grad_y,
                        CCVariable<T>& q_grad_z);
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
  ArrayView<const T> q( q_CC );
  ArrayView<T> gradX( q_grad_x );
  ArrayView<T> gradY( q_grad_y );
  ArrayView<T> gradZ( q_grad_z );

  const double inv_2delX = inv_2del.x();
  const double inv_2delY = inv_2del.y();
  const double inv_2delZ = inv_2del.z();

  forEachCell( patch->getCellIterator(NGC), [&](int i, int j, int k) {
    gradX(i,j,k) = (q(i+1,j,k) - q(i-1,j,k)) * inv_2delX;    // right - left
    gradY(i,j,k) = (q(i,j+1,k) - q(i,j-1,k)) * inv_2delY;    // top   - bottom
    gradZ(i,j,k) = (q(i,j,k+1) - q(i,j,k-1)) * inv_2delZ;    // front - back
  });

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
    ArrayView<const T> A( A_CC );
    ArrayView<const double> m( mass );
    ArrayView<T> q( q_CC );

    forEachCell( patch->getExtraCellIterator(NGC), [&](int i, int j, int k) {
      q(i,j,k) = A(i,j,k)/m(i,j,k);
    });
    return true;
  } else {      // non-compatible fluxes
    q_CC.copyData(A_CC);
    return false;
  }
}
/*_____________________________________________________________________
 Helpers for limitedGradient.  They are inline templates in their own
 namespace, so the compiler folds them back into the cell loop.
_____________________________________________________________________*/
namespace limiter {

// cell ranges (high is exclusive) of the coarse fine interface faces
struct CoarseFineBoxes {
  std::vector<IntVector> low;
  std::vector<IntVector> high;
};

/*_____________________________________________________________________
 Function~ coarseFineBoxes
 Purpose   Save the cell range of each coarse fine interface face of the patch
_____________________________________________________________________*/
inline CoarseFineBoxes coarseFineBoxes( const Patch* patch )
{
  std::vector<Patch::FaceType> faces;
  patch->getCoarseFaces(faces);

  CoarseFineBoxes boxes;
  for (size_t i = 0; i < faces.size(); i++) {
    CellIterator faceCells = patch->getFaceIterator(faces[i], Patch::ExtraMinusEdgeCells);
    boxes.low.push_back(  faceCells.begin() );
    boxes.high.push_back( faceCells.end() );
  }
  return boxes;
}

/*_____________________________________________________________________
 Function~ isOnCoarseFineFace
 Purpose   Is cell c inside one of the coarse fine interface face ranges
_____________________________________________________________________*/
inline bool isOnCoarseFineFace( const IntVector& c,
                                const CoarseFineBoxes& boxes )
{
  bool onFace = false;
  for (size_t i = 0; i < boxes.low.size(); i++) {
    const IntVector& lo = boxes.low[i];
    const IntVector& hi = boxes.high[i];
    if ( c.x() >= lo.x() && c.x() < hi.x() &&
         c.y() >= lo.y() && c.y() < hi.y() &&
         c.z() >= lo.z() && c.z() < hi.z() ) {
      onFace = true;
    }
  }
  return onFace;
}

/*_____________________________________________________________________
 Function~ vertexValues
 Purpose   Q_CC extrapolated to the 8 cell vertices, Equation 3.3.5 of reference
_____________________________________________________________________*/
template <class T>
inline void vertexValues( const T& Q_CC,
                          const T& xTerm,
                          const T& yTerm,
                          const T& zTerm,
                          vertex<T>& vertexVal )
{
  vertexVal.d_vrtx[0] = Q_CC + (-xTerm - yTerm - zTerm);
  vertexVal.d_vrtx[1] = Q_CC + (-xTerm - yTerm + zTerm);
  vertexVal.d_vrtx[2] = Q_CC + (-xTerm + yTerm - zTerm);
  vertexVal.d_vrtx[3] = Q_CC + (-xTerm + yTerm + zTerm);
  vertexVal.d_vrtx[4] = Q_CC + (xTerm - yTerm - zTerm);
  vertexVal.d_vrtx[5] = Q_CC + (xTerm - yTerm + zTerm);
  vertexVal.d_vrtx[6] = Q_CC + (xTerm + yTerm - zTerm);
  vertexVal.d_vrtx[7] = Q_CC + (xTerm + yTerm + zTerm);
}

/*_____________________________________________________________________
 Function~ vertexValuesCompatible
 Purpose   Same as vertexValues, for mass specific Q_CC with compatible fluxes
_____________________________________________________________________*/
template <class T>
inline void vertexValuesCompatible( const T& Q_CC,
                                    const T& xTerm,
                                    const T& yTerm,
                                    const T& zTerm,
                                    const vertex<double>& massRatio,
                                    vertex<T>& vertexVal )
{
  vertexVal.d_vrtx[0] = Q_CC + (-xTerm - yTerm - zTerm) * massRatio.d_vrtx[0];
  vertexVal.d_vrtx[1] = Q_CC + (-xTerm - yTerm + zTerm) * massRatio.d_vrtx[1];
  vertexVal.d_vrtx[2] = Q_CC + (-xTerm + yTerm - zTerm) * massRatio.d_vrtx[2];
  vertexVal.d_vrtx[3] = Q_CC + (-xTerm + yTerm + zTerm) * massRatio.d_vrtx[3];
  vertexVal.d_vrtx[4] = Q_CC + (xTerm - yTerm - zTerm)  * massRatio.d_vrtx[4];
  vertexVal.d_vrtx[5] = Q_CC + (xTerm - yTerm + zTerm)  * massRatio.d_vrtx[5];
  vertexVal.d_vrtx[6] = Q_CC + (xTerm + yTerm - zTerm)  * massRatio.d_vrtx[6];
  vertexVal.d_vrtx[7] = Q_CC + (xTerm + yTerm + zTerm)  * massRatio.d_vrtx[7];
}

/*_____________________________________________________________________
 Function~ vertexMaxMin
 Purpose   Max and min of the 8 vertex values
_____________________________________________________________________*/
template <class T>
inline void vertexMaxMin( const vertex<T>& vertexVal,
                          T& vertexMax,
                          T& vertexMin )
{
  vertexMax = vertexVal.d_vrtx[0];
  vertexMin = vertexVal.d_vrtx[0];
  for (int i=1;i<8;i++){
    vertexMax = Max(vertexMax, vertexVal.d_vrtx[i]);
    vertexMin = Min(vertexMin, vertexVal.d_vrtx[i]);
  }
}

/*_____________________________________________________________________
 Function~ neighborMaxMin
 Purpose   Max and min of the 6 neighboring cell-centered values
_____________________________________________________________________*/
template <class T>
inline void neighborMaxMin( const ArrayView<const T>& q,
                            const int i,
                            const int j,
                            const int k,
                            T& nbrMax,
                            T& nbrMin )
{
  T qRight  = q(i+1, j,   k  );
  T qLeft   = q(i-1, j,   k  );
  T qTop    = q(i,   j+1, k  );
  T qBottom = q(i,   j-1, k  );
  T qFront  = q(i,   j,   k+1);
  T qBack   = q(i,   j,   k-1);

  nbrMax = Max( qRight, qLeft );
  nbrMax = Max( nbrMax, qTop );
  nbrMax = Max( nbrMax, qBottom );
  nbrMax = Max( nbrMax, qFront );
  nbrMax = Max( nbrMax, qBack );

  nbrMin = Min( qRight, qLeft );
  nbrMin = Min( nbrMin, qTop );
  nbrMin = Min( nbrMin, qBottom );
  nbrMin = Min( nbrMin, qFront );
  nbrMin = Min( nbrMin, qBack );
}

/*_____________________________________________________________________
 Function~ coarseFineMaxMin
 Purpose   One-sided version of neighborMaxMin for cells on a coarse fine
           face.  The neighbors are clamped to the cell range [cl, ch] of
           the patch.
_____________________________________________________________________*/
template <class T>
inline void coarseFineMaxMin( const CCVariable<T>& q_CC,
                              const IntVector& c,
                              const IntVector& cl,
                              const IntVector& ch,
                              T& nbrMax,
                              T& nbrMin )
{
  nbrMax = T(-DBL_MAX);
  nbrMin = T(DBL_MAX);

  for (int dir=0; dir<3; dir++ ) {
    IntVector rightCell = c;
    IntVector leftCell  = c;
    rightCell[dir] += 1;
    leftCell[dir]  -= 1;

    leftCell[dir]  = Max(cl[dir], leftCell[dir]);
    rightCell[dir] = Min(ch[dir], rightCell[dir]);

    nbrMax = Max(nbrMax, q_CC[rightCell]);
    nbrMin = Min(nbrMin, q_CC[leftCell]);
  }
}

/*_____________________________________________________________________
 Function~ dukowiczKodisFactor
 Purpose   Fraction of the gradient that keeps the vertex values within the
           max and min of the neighboring cells
_____________________________________________________________________*/
template <class T>
inline T dukowiczKodisFactor( const T& Q_CC,
                          const T& vertexMax,
                          const T& vertexMin,
                          const T& nbrMax,
                          const T& nbrMin )
{
  T zero(0.);
  T unit = T(1.0);
  T smallNum = T(d_SMALL_NUM);

  T frac = (nbrMax - Q_CC + smallNum)/(vertexMax - Q_CC + smallNum);
  T gradLimMax = Max(zero, frac);

  frac = (nbrMin - Q_CC + smallNum)/(vertexMin - Q_CC + smallNum);
  T gradLimMin = Max(zero, frac);

  T temp = Min(unit, gradLimMax);
  temp = Min(temp, gradLimMin);
  return temp;
}
}  // end namespace limiter

/*_____________________________________________________________________
 Function~ directionalGradient
 Purpose   Replace the gradients of q_CC with limited gradients, computed
           one direction at a time, see GradientLimiters.h
           Cells on a coarse fine face use their own value in place of a
           neighbor outside the patch, which makes them first order there.
_____________________________________________________________________*/
template <class T>
void SecondOrderBase::directionalGradient( const bool usingCompatibleFluxes,
                                       const CCVariable<T>& q_CC,
                                       const Patch* patch,
                                       CCVariable<T>& q_grad_x,
                                       CCVariable<T>& q_grad_y,
                                       CCVariable<T>& q_grad_z)
{
  Vector dx = patch->dCell();
  CCVariable<T>* grad[3] = { &q_grad_x, &q_grad_y, &q_grad_z };

  limiter::CoarseFineBoxes cfBoxes = limiter::coarseFineBoxes( patch );
  IntVector cl = patch->getExtraCellLowIndex();
  IntVector ch = patch->getExtraCellHighIndex() - IntVector(1,1,1);

  int NGC =1;  // number of ghostCells
  for(CellIterator iter = patch->getCellIterator(NGC); !iter.done(); iter++) {
    const IntVector& c = *iter;

    limiter::FaceWeights w;
    if( usingCompatibleFluxes ) {
      w = limiter::faceWeights( d_mass_massVertex[c] );
    }
    bool onCoarseFineFace = limiter::isOnCoarseFineFace( c, cfBoxes );

    for (int dir = 0; dir < 3; dir++) {
      IntVector low  = c;
      IntVector high = c;
      low[dir]  -= 1;
      high[dir] += 1;
      if( onCoarseFineFace ) {
        low[dir]  = Max( cl[dir], low[dir] );
        high[dir] = Min( ch[dir], high[dir] );
      }

      T slope = limiter::limitedSlope( d_limiter, q_CC[low], q_CC[c], q_CC[high],
                                       w.low[dir], w.high[dir] );
      (*grad[dir])[c] = slope * (1.0/dx[dir]);
    }
  }
}

/*_____________________________________________________________________
 Function~ limitedGradient
 Purpose   Limit the gradients of q_CC so that the values extrapolated to
           the 8 cell vertices stay within the max and min of the 6
           neighboring cell-centered values.  The vertex values and the
           neighbor max/min are evaluated in local variables, so no
           temporary arrays are needed.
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
  if( d_limiter != GradientLimiter::DukowiczKodis ) {
    directionalGradient( usingCompatibleFluxes, q_CC, patch, q_grad_x, q_grad_y, q_grad_z );
    return;
  }

  Vector dx = patch->dCell();
  double halfDx = dx.x()/2.0;  // distance from cell center to vertex
  double halfDy = dx.y()/2.0;
  double halfDz = dx.z()/2.0;

  limiter::CoarseFineBoxes cfBoxes = limiter::coarseFineBoxes( patch );
  IntVector cl = patch->getExtraCellLowIndex();
  IntVector ch = patch->getExtraCellHighIndex() - IntVector(1,1,1);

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

  //  At patch boundaries you need to extend
  // the computational footprint by one cell in ghostCells
  int NGC =1;  // number of ghostCells
  ArrayView<const T> q( q_CC );
  ArrayView<const vertex<double> > massRatio( d_mass_massVertex );
  ArrayView<T> gradX( q_grad_x );
  ArrayView<T> gradY( q_grad_y );
  ArrayView<T> gradZ( q_grad_z );

  forEachCell( patch->getCellIterator(NGC), [&](int i, int j, int k) {

    T Q_CC  = q(i,j,k);
    T xTerm = gradX(i,j,k) * halfDx;
    T yTerm = gradY(i,j,k) * halfDy;
    T zTerm = gradZ(i,j,k) * halfDz;

    vertex<T> qVrtx;
    if(!usingCompatibleFluxes) {
      limiter::vertexValues( Q_CC, xTerm, yTerm, zTerm, qVrtx );
    } else {
      limiter::vertexValuesCompatible( Q_CC, xTerm, yTerm, zTerm, massRatio(i,j,k), qVrtx );
    }

    T qVrtxMax, qVrtxMin;
    limiter::vertexMaxMin( qVrtx, qVrtxMax, qVrtxMin );

    T nbrMax, nbrMin;
    const IntVector c(i, j, k);
    if ( limiter::isOnCoarseFineFace( c, cfBoxes ) ) {
      limiter::coarseFineMaxMin( q_CC, c, cl, ch, nbrMax, nbrMin );
    } else {
      limiter::neighborMaxMin( q, i, j, k, nbrMax, nbrMin );
    }

    T gradLim = limiter::dukowiczKodisFactor( Q_CC, qVrtxMax, qVrtxMin, nbrMax, nbrMin );
#ifdef DUMP_LIMITER
    if(d_smokeOnOff && j == 0 && k == 0){
      fprintf(fp, "%i %16.15E\n",  i,gradLim);
    }
#endif

    gradX(i,j,k) = gradX(i,j,k) * gradLim;
    gradY(i,j,k) = gradY(i,j,k) * gradLim;
    gradZ(i,j,k) = gradZ(i,j,k) * gradLim;
  });

#ifdef DUMP_LIMITER
  if(d_smokeOnOff){
    fclose(fp);
  }
#endif
}

} // end namespace Uintah

#endif
