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

#include <CCA/Components/ICE/BoundaryConditions/CustomBC.h>

using namespace std;

namespace Uintah {

//______________________________________________________________________
//
CustomBC::CustomBC( const string     & name,
                    MaterialManagerP & materialManager ) :
  d_name( name ),
  d_materialManager( materialManager )
{
}

//______________________________________________________________________
//
CustomBC::~CustomBC()
{
}

//______________________________________________________________________
//
const string & CustomBC::getName() const
{
  return d_name;
}

//______________________________________________________________________
//  Default: nothing to compute
void CustomBC::preprocess( const CustomBC_TaskInfo &,
                           CustomBC_TaskState      * ) const
{
}

//______________________________________________________________________
//  Defaults: the BC does not set this variable
int CustomBC::setVelocity_CC( const Patch          *,
                              const Patch::FaceType,
                              CCVariable<Vector>   &,
                              const string         &,
                              Iterator             &,
                              const string         &,
                              const Vector         &,
                              CustomBC_TaskState   * ) const
{
  return 0;
}

//______________________________________________________________________
//
int CustomBC::setScalar_CC( const Patch          *,
                            const Patch::FaceType,
                            CCVariable<double>   &,
                            const string         &,
                            Iterator             &,
                            const string         &,
                            const double,
                            CustomBC_TaskState   * ) const
{
  return 0;
}

//______________________________________________________________________
//
int CustomBC::setPressure_CC( const Patch          *,
                              const Patch::FaceType,
                              CCVariable<double>   &,
                              Iterator             &,
                              const string         &,
                              const double,
                              CustomBC_TaskState   * ) const
{
  return 0;
}

//______________________________________________________________________
//
int CustomBC::setVelocity_FC( const Patch          *,
                              const Patch::FaceType,
                              SFCXVariable<double> &,
                              Iterator             &,
                              const string         &,
                              const double,
                              CustomBC_TaskState   * ) const
{
  return 0;
}

//______________________________________________________________________
//
int CustomBC::setVelocity_FC( const Patch          *,
                              const Patch::FaceType,
                              SFCYVariable<double> &,
                              Iterator             &,
                              const string         &,
                              const double,
                              CustomBC_TaskState   * ) const
{
  return 0;
}

//______________________________________________________________________
//
int CustomBC::setVelocity_FC( const Patch          *,
                              const Patch::FaceType,
                              SFCZVariable<double> &,
                              Iterator             &,
                              const string         &,
                              const double,
                              CustomBC_TaskState   * ) const
{
  return 0;
}

//______________________________________________________________________
//
bool CustomBC::isPressureDirichlet() const
{
  return true;
}

}  // namespace Uintah
