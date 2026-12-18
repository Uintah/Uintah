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

#ifndef ICE_BOUNDARYCONDITIONS_CUSTOMBCFACTORY_H
#define ICE_BOUNDARYCONDITIONS_CUSTOMBCFACTORY_H

#include <CCA/Components/ICE/BoundaryConditions/CustomBC.h>

#include <Core/Grid/GridP.h>
#include <Core/Grid/MaterialManagerP.h>
#include <Core/ProblemSpec/ProblemSpecP.h>

#include <memory>
#include <set>
#include <string>
#include <vector>

namespace Uintah {

  //______________________________________________________________________
  //  Creates the custom boundary conditions used in an input file.
  //
  //  To add a custom BC: derive a class from CustomBC and add an if block
  //  for its BCType var in CustomBCFactory::create().
  class CustomBCFactory {
  public:

    // one CustomBC for each custom BC the input uses; the list is empty if
    // there are none.  prob_spec is the input file (on a restart, the uda's
    // input.xml); use materialManager for the material properties.
    static std::vector< std::unique_ptr<CustomBC> > create( const ProblemSpecP & prob_spec,
                                                            MaterialManagerP   & materialManager,
                                                            const GridP        & grid );

    // the BCType var attributes in <Grid><BoundaryConditions>, e.g. "Dirichlet", "Sine"
    static std::set<std::string> getBCKinds( const ProblemSpecP & prob_spec );
  };

} // End namespace Uintah

#endif
