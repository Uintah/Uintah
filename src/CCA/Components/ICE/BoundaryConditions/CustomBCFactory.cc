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

#include <CCA/Components/ICE/BoundaryConditions/CustomBCFactory.h>
#include <CCA/Components/ICE/BoundaryConditions/inletVelocity.h>
#include <CCA/Components/ICE/BoundaryConditions/LODI2.h>
#include <CCA/Components/ICE/BoundaryConditions/microSlipBCs.h>
#include <CCA/Components/ICE/BoundaryConditions/MMS_BCs.h>
#include <CCA/Components/ICE/BoundaryConditions/sine.h>
#include <CCA/Components/ICE/BoundaryConditions/temporalBCs.h>

#include <Core/ProblemSpec/ProblemSpec.h>

#include <map>

using namespace std;

namespace Uintah {

//______________________________________________________________________
//
set<string>
CustomBCFactory::getBCKinds( const ProblemSpecP & prob_spec )
{
  set<string> bcKinds;

  ProblemSpecP grid_ps = prob_spec->findBlock( "Grid" );
  ProblemSpecP bc_ps   = nullptr;

  if( grid_ps ){
    bc_ps = grid_ps->findBlock( "BoundaryConditions" );
  }
  if( !bc_ps ){                                     // e.g. a periodic domain
    return bcKinds;
  }

  for( ProblemSpecP face_ps = bc_ps->findBlock( "Face" ); face_ps != nullptr; face_ps = face_ps->findNextBlock( "Face" ) ) {

    for( ProblemSpecP bcType_ps = face_ps->findBlock( "BCType" ); bcType_ps != nullptr; bcType_ps = bcType_ps->findNextBlock( "BCType" ) ) {
      map<string,string> bcAttr;
      bcType_ps->getAttributes( bcAttr );
      bcKinds.insert( bcAttr["var"] );
    }
  }
  return bcKinds;
}

//______________________________________________________________________
//
vector< unique_ptr<CustomBC> >
CustomBCFactory::create( const ProblemSpecP & prob_spec,
                         MaterialManagerP   & materialManager,
                         const GridP        & grid )
{
  vector< unique_ptr<CustomBC> > customBCs;

  const set<string> bcKinds = getBCKinds( prob_spec );

  // Add each custom BC here
  if( bcKinds.count( "Sine" ) ){
    customBCs.push_back( make_unique<SineBC>( prob_spec, materialManager ) );
  }
  if( bcKinds.count( "MMS_1" ) ){
    customBCs.push_back( make_unique<MMS_BC>( prob_spec, materialManager ) );
  }
  if( bcKinds.count( "powerLawProfile" ) || bcKinds.count( "logLawProfile" ) ){
    customBCs.push_back( make_unique<InletVelocityBC>( prob_spec, materialManager, grid ) );
  }
  if( bcKinds.count( "TemporalBC" ) ){
    customBCs.push_back( make_unique<TemporalBC>( prob_spec, materialManager ) );
  }
  if( bcKinds.count( "LODI" ) ){
    customBCs.push_back( make_unique<LodiBC>( prob_spec, materialManager ) );
  }
  if( bcKinds.count( "slip" ) ){
    customBCs.push_back( make_unique<MicroSlipBC>( prob_spec, materialManager ) );
  }

  return customBCs;
}

}  // namespace Uintah
