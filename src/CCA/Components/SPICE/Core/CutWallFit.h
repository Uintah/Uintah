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

#ifndef Packages_Uintah_CCA_Components_SPICE_Core_CutWallFit_h
#define Packages_Uintah_CCA_Components_SPICE_Core_CutWallFit_h

//______________________________________________________________________
//  The gas's face values beside a solid surface that cuts the grid (FSPICE).
//
//  In a gas cell c next to a cut cell a quantity q is a quadratic in the distance n
//  to the wall,
//      q(n) = q_c + a ( n - n_c ) + b ( n^2 - n_c^2 ),
//  a and b by weighted least squares over the gas cells of c's 3x3x3 block and the
//  wall's own value at n = 0.  The face value is then limited.
//  See "Wall fit" in SPICE/CLAUDE.md.
//______________________________________________________________________

#include <Core/Geometry/IntVector.h>
#include <Core/Geometry/Vector.h>
#include <Core/Grid/Variables/CCVariable.h>
#include <Core/Grid/Variables/CellIterator.h>
#include <Core/Math/MiscMath.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <type_traits>

namespace Uintah {

  //  Limit the value qf that a cell sends out, so the gas left behind stays within [qMin, qMax].
  //  out: the share of the cell's gas that leaves
  inline void limitToRest( double & qf, const double q, const double qMin, const double qMax, const double out )
  {
    const double room = ( qf > q ) ? q - qMin : qMax - q;
    const double dev  = std::fabs( qf - q );
    if( out*dev > ( 1.0 - out )*room ){
      qf = q + ( qf - q )*( ( 1.0 - out )*room/( out*dev ) );
    }
  }
  inline void limitToRest( Vector & qf, const Vector & q, const Vector & qMin, const Vector & qMax, const double out )
  {
    for( int k = 0; k < 3; k++ ){
      limitToRest( qf[k], q[k], qMin[k], qMax[k], out );
    }
  }

  struct CutWallFit {
    const constCCVariable<double> & solidFrac;      // solidVolFracP_CC
    const constCCVariable<double> & gasFrac;        // the gas's vol_frac_CC
    const constCCVariable<Vector> & gasCentroid;    // minus the cell centre
    const constCCVariable<Vector> & wallNormal;     // unit, into the solid; 0: no surface near
    const constCCVariable<double> & wallPlane;      // n.(x - x_cell) = wallPlane at the wall
    Vector    dx;
    double    realGas;                              // smallest vol_frac of real gas
    IntVector loI, hiI, periodic;                   // the level's interior cells

    bool holdsGas( const IntVector & c ) const
    {
      for( int k = 0; k < 3; k++ ){
        if( periodic[k] == 0 && ( c[k] < loI[k] || c[k] >= hiI[k] ) ){
          return false;
        }
      }
      return solidFrac[c] < 1.0 && gasFrac[c] >= realGas;
    }

    //  weight of a block's cell, d steps from its middle
    static double share( const IntVector & d )
    {
      const int steps = std::abs( d.x() ) + std::abs( d.y() ) + std::abs( d.z() );
      return 2.0/(double)( 1 << steps );
    }

    //  sum of the weights of the part of c's block that lies in the grid
    double blockShare( const IntVector & c ) const
    {
      double S = 1.0;
      for( int k = 0; k < 3; k++ ){
        const bool lo = periodic[k] != 0 || c[k] - 1 >= loI[k];
        const bool hi = periodic[k] != 0 || c[k] + 1 < hiI[k];
        S *= 1.0 + ( lo ? 0.5 : 0.0 ) + ( hi ? 0.5 : 0.0 );
      }
      return S;
    }

    bool nearWall( const IntVector & c ) const { return wallNormal[c].length2() > 0.0; }

    //  does the fit apply at the face between lo and hi, open over alpha of its area
    bool applies( const IntVector & lo, const IntVector & hi, const double alpha ) const
    {
      return alpha > 0.0 && holdsGas( lo ) && holdsGas( hi ) && ( nearWall( lo ) || nearWall( hi ) );
    }

    //  the cell of the pair (c, other) whose wall plane c uses
    IntVector planeCell( const IntVector & c, const IntVector & other ) const
    {
      return nearWall( c ) ? c : other;
    }

    //  the range of q over c, the gas cells around it and the wall
    template< class Q, class T >
    void range( const Q & q, const T & qWall, const IntVector & c, T & qMin, T & qMax ) const
    {
      qMin = Min( q[c], qWall );
      qMax = Max( q[c], qWall );
      for( CellIterator it( c - IntVector( 1, 1, 1 ), c + IntVector( 2, 2, 2 ) ); !it.done(); it++ ){
        if( holdsGas( *it ) ){
          qMin = Min( qMin, q[*it] );
          qMax = Max( qMax, q[*it] );
        }
      }
    }

    //  limit the step to the face by the slope on the cell's other side
    static void limitStep( double & step, const double slopeStep )
    {
      if( step*slopeStep <= 0.0 ){
        step = 0.0;
      } else if( std::fabs( step ) > 2.0*std::fabs( slopeStep ) ){
        step = 2.0*slopeStep;
      }
    }
    static void limitStep( Vector & step, const Vector & slopeStep )
    {
      for( int k = 0; k < 3; k++ ){
        limitStep( step[k], slopeStep[k] );
      }
    }

    static void hold( double & q, const double a, const double b, const double w )
    {
      q = std::min( std::max( a, std::max( b, w ) ), std::max( std::min( a, std::min( b, w ) ), q ) );
    }
    static void hold( Vector & q, const Vector & a, const Vector & b, const Vector & w )
    {
      for( int k = 0; k < 3; k++ ){
        hold( q[k], a[k], b[k], w[k] );
      }
    }

    //  share a jump of total between the two sides of a face
    static void limitToJump( double & step, const double ask, const double total )
    {
      if( ask*total <= 0.0 ){
        step = 0.0;
      } else if( std::fabs( ask ) > std::fabs( total ) ){
        step *= total/ask;
      }
    }
    static void limitToJump( Vector & step, const Vector & ask, const Vector & total )
    {
      for( int k = 0; k < 3; k++ ){
        limitToJump( step[k], ask[k], total[k] );
      }
    }

    //  q[other] - q[c], averaged over this pair and the gas cell pairs beside it
    template< class Q >
    auto meanJump( const Q & q, const IntVector & c, const IntVector & other ) const -> std::decay_t< decltype( q[c] ) >
    {
      Vector n = wallNormal[planeCell( c, other )] + wallNormal[planeCell( other, c )];
      n = n*( 1.0/std::max( n.length(), 1.0e-100 ) );
      const double h = std::sqrt( n.x()*n.x()*dx.x()*dx.x() + n.y()*n.y()*dx.y()*dx.y() + n.z()*n.z()*dx.z()*dx.z() );
      std::decay_t< decltype( q[c] ) > sum = q[c]*0.0;
      double wSum = 0.0;
      for( int i = -1; i <= 1; i++ ){
        for( int j = -1; j <= 1; j++ ){
          for( int k = -1; k <= 1; k++ ){
            const IntVector d( i, j, k );
            const double off = std::fabs( n.x()*i*dx.x() + n.y()*j*dx.y() + n.z()*k*dx.z() )/std::max( h, 1.0e-100 );
            if( off < 1.0 && holdsGas( c + d ) && holdsGas( other + d ) ){
              const double w = share( d )*( 1.0 - off );
              sum  += ( q[other + d] - q[c + d] )*w;
              wSum += w;
            }
          }
        }
      }
      return sum*( 1.0/wSum );
    }

    //__________________________________
    //  q at the face, from cell c's side.
    //  other: the face's second cell,  wall: the wall's value of q,
    //  faceOff: centroid of the face's open part minus c's centre
    template< class Q, class W >
    auto faceValue( const Q & q, const W & wall, const IntVector & c, const IntVector & other,
                    const Vector & faceOff ) const -> std::decay_t< decltype( q[c] ) >
    {
      if( !holdsGas( c ) ){
        return q[c];
      }
      //  the other cell is a sliver: use c's own fit
      if( !holdsGas( other ) ){
        return oneSide( q, wall[planeCell( c, other )], c, c, planeCell( c, other ), faceOff );
      }
      const IntVector d = c - other;
      const Vector fromOther( faceOff.x() + d.x()*dx.x(), faceOff.y() + d.y()*dx.y(), faceOff.z() + d.z()*dx.z() );
      const auto qf = oneSide( q, wall[planeCell( c, other )], c, other, planeCell( c, other ), faceOff );
      const auto qo = oneSide( q, wall[planeCell( other, c )], other, c, planeCell( other, c ), fromOther );
      auto step = qf - q[c];
      limitToJump( step, step + ( q[other] - qo ), meanJump( q, c, other ) );
      return q[c] + step;
    }

    //  one side's fit at the face
    template< class Q, class T >
    T oneSide( const Q & q, const T & qWall, const IntVector & c, const IntVector & other,
               const IntVector & w, const Vector & faceOff ) const
    {
      const Vector & n = wallNormal[w];
      double h2 = 0.0;
      for( int k = 0; k < 3; k++ ){
        h2 += n[k]*n[k]*dx[k]*dx[k];
      }
      const double invH = 1.0/std::sqrt( h2 );
      auto dist = [&]( const IntVector & k, const Vector & off ) -> double {
        const Vector x( ( k.x() - w.x() )*dx.x() + off.x(),
                        ( k.y() - w.y() )*dx.y() + off.y(),
                        ( k.z() - w.z() )*dx.z() + off.z() );
        return ( wallPlane[w] - Dot( n, x ) )*invH;
      };
      const double nc = dist( c, gasCentroid[c] );
      const double nf = std::max( 0.0, dist( c, faceOff ) );
      const T      qc = q[c];

      double A11 = 0.0, A12 = 0.0, A22 = 0.0;
      T B1 = qc*0.0;
      T B2 = qc*0.0;
      const bool faceIn = nf < nc;
      double AS = 0.0;                             // slope over the points on c's other side
      T BS = qc*0.0;
      auto add = [&]( const double nk, const double wt, const T & dq ){
        const double x1 = nk - nc;
        const double x2 = nk*nk - nc*nc;
        A11 += wt*x1*x1;
        A12 += wt*x1*x2;
        A22 += wt*x2*x2;
        B1  += dq*( wt*x1 );
        B2  += dq*( wt*x2 );
        if( ( x1 > 0.0 ) == faceIn ){
          AS += wt*x1*x1;
          BS += dq*( wt*x1 );
        }
      };
      for( int i = -1; i <= 1; i++ ){
        for( int j = -1; j <= 1; j++ ){
          for( int k = -1; k <= 1; k++ ){
            const IntVector d( i, j, k );
            const IntVector m = c + d;
            if( ( i == 0 && j == 0 && k == 0 ) || !holdsGas( m ) ){
              continue;
            }
            add( dist( m, gasCentroid[m] ), ( 1.0 - solidFrac[m] )*share( d ), q[m] - qc );
          }
        }
      }
      const double nW = std::max( nc, 0.25 );
      add( 0.0, blockShare( c )/( nW*nW ), qWall - qc );

      T a = qc*0.0;
      T b = qc*0.0;
      const double det = A11*A22 - A12*A12;
      if( det > 1.0e-10*A11*A22 ){
        a = ( B1*A22 - B2*A12 )*( 1.0/det );
        b = ( B2*A11 - B1*A12 )*( 1.0/det );
      } else if( A11 > 0.0 ){                      // two distances only: linear
        a = B1*( 1.0/A11 );
      }
      T step = a*( nf - nc ) + b*( nf*nf - nc*nc );
      if( AS > 1.0e-10*A11 ){
        limitStep( step, BS*( ( nf - nc )/AS ) );
      }
      T qf = qc + step;
      const bool toWall = nf < std::min( nc, dist( other, gasCentroid[other] ) );
      hold( qf, qc, q[other], toWall ? qWall : qc );
      return qf;
    }
  };
}
#endif
