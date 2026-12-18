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

#ifndef UINTAH_ARRAY_VIEW_H
#define UINTAH_ARRAY_VIEW_H

#include <Core/Geometry/IntVector.h>
#include <Core/Grid/Variables/Array3.h>
#include <Core/Grid/Variables/CellIterator.h>

#include <cstddef>
#include <type_traits>

/*______________________________________________________________________
  ArrayView:  fast access to a grid variable inside a loop.

     ArrayView<const double> q( q_CC );      // read only
     ArrayView<double>       dqdx( q_grad_x );

     forEachCell( patch->getCellIterator(), [&](int i, int j, int k) {
       dqdx(i,j,k) = q(i+1,j,k) - q(i-1,j,k);
     });

  q(i,j,k) is the same element as q_CC[IntVector(i,j,k)].  The variable looks
  it up through two tables of pointers; the view computes the address from
  the array dimensions, which the compiler can simplify inside a loop.

  A view does not own the data.  Make it just before the loop, and don't keep
  it after the variable is gone or has been reallocated.  Indices are not
  checked, even in a debug build.
______________________________________________________________________*/
namespace Uintah {

  template <class T>
  class ArrayView {

  public:
    explicit ArrayView( const Array3<std::remove_const_t<T> >& var )
    {
      const IntVector low  = var.getLowIndex();
      const IntVector size = var.size();       // of the allocated memory

      strideY = size.x();
      strideZ = strideY * size.y();
      lowCell = low.x() + low.y() * strideY + low.z() * strideZ;
      data    = &var[low];
    }

    inline T& operator()( const int i,
                          const int j,
                          const int k ) const
    {
      const std::ptrdiff_t cell = i + j * strideY + k * strideZ - lowCell;
      return data[cell];
    }

  private:
    T*             data;       // the value in the low cell
    std::ptrdiff_t strideY;    // distance in memory to the next cell in y
    std::ptrdiff_t strideZ;    // distance in memory to the next cell in z
    std::ptrdiff_t lowCell;
  };

  //______________________________________________________________________
  //  Call function(i,j,k) for every cell the iterator covers, x fastest.
  //
  //  Uintah's parallel_for does the same, but it decodes the name of the
  //  function on every call, which is slow on the small patches of AMR runs.
  template <class Function>
  inline void forEachCell( const CellIterator& iter,
                           const Function& function )
  {
    const IntVector low  = iter.begin();
    const IntVector high = iter.end();

    for (int k = low.z(); k < high.z(); k++) {
      for (int j = low.y(); j < high.y(); j++) {
        for (int i = low.x(); i < high.x(); i++) {
          function(i, j, k);
        }
      }
    }
  }

}  // end namespace Uintah

#endif
