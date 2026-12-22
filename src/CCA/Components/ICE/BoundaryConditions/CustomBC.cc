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
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/ProblemSpec/ProblemSpec.h>

#include <map>
#include <sstream>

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
const string &
CustomBC::getName() const
{
  return d_name;
}

/* ______________________________________________________________________
 Function~  bulletproofing--
 Purpose~   the Pressure is on material 0; the other variables of this BC
            must be on its ICE material, or "all" when there is only one
            material.
 ______________________________________________________________________  */
void CustomBC::bulletproofing( const ProblemSpecP  & bc_ps,
                               const ICEMaterial   * ice_matl ) const
{
  const string matlIndx = to_string( ice_matl->getDWIndex() );
  const bool   oneMatl  = ( d_materialManager->getNumMatls() == 1 );

  ProblemSpecP face_ps = bc_ps->findBlock( "Face" );
  for( ; face_ps != nullptr; face_ps = face_ps->findNextBlock( "Face" ) ) {

    ProblemSpecP bc_iter = face_ps->findBlock( "BCType" );
    for( ; bc_iter != nullptr; bc_iter = bc_iter->findNextBlock( "BCType" ) ) {
      map<string,string> bcType;
      bc_iter->getAttributes( bcType );

      if( !handles( bcType["var"] ) ){
        continue;
      }
      const string & id    = bcType["id"];
      const string & label = bcType["label"];
      bool okay = false;

      if( label == "Pressure" ){                          // the pressure is material 0
        okay = ( id == "0" );
      }
      else if( id == "all" ){                             // "all" only if there is one material
        okay = oneMatl;
      }
      else{
        okay = ( id == matlIndx );
      }

      if( !okay ){
        ostringstream warn;
        warn << "ERROR:\n Inputs:Boundary Conditions: <BCType id = \"" << id << "\" label = \""
             << label << "\" var = \"" << bcType["var"] << "\">: the id must be ";
        if( label == "Pressure" ){
          warn << "0";
        }
        else{
          warn << matlIndx << ", the index of the " << d_name << " ICE material " << ice_matl->getName();
        }
        throw ProblemSetupException( warn.str(), __FILE__, __LINE__ );
      }
    }
  }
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
int CustomBC::setTemperature_CC( const Patch          *,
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
//  Default: the BC has no tasks of its own
void CustomBC::scheduleTasks( SchedulerP        &,
                              const LevelP      &,
                              const MaterialSet *,
                              ICELabel          * )
{
}

//______________________________________________________________________
//  Default: the BC doesn't read the exchanged variables
bool CustomBC::needsXchangeVars() const
{
  return false;
}

}  // namespace Uintah
