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

#ifndef ICE_BOUNDARYCONDITIONS_INLETVELOCITY_H
#define ICE_BOUNDARYCONDITIONS_INLETVELOCITY_H

#include <CCA/Components/ICE/BoundaryConditions/CustomBC.h>

#include <Core/Geometry/Point.h>
#include <Core/Grid/GridP.h>
#include <Core/ProblemSpec/ProblemSpecP.h>

namespace Uintah {

  //______________________________________________________________________
  //  Inlet velocity profiles, in the vertical direction h:
  //      powerLawProfile   u = U_infinity ((h - d)/maxHeight)^exponent,
  //                        U_infinity above maxHeight
  //      logLawProfile     u = U_star/vonKarman log( (h - d)/roughness )
  //  d is the bottom of the domain, U_infinity or U_star the BCType's
  //  <value>.  Only the component normal to the face follows the
  //  profile; the CC velocity's other components are <value>'s.  Cells
  //  below or above the domain (edges and corners) are 0.
  //  Input, in <Grid><BoundaryConditions>:
  //      <inletVelocity>
  //        <verticalDirection>   0, 1 or 2
  //        <material>            the ICE material
  //        <exponent>, <maxHeight>               powerLawProfile
  //        <roughness>, <vonKarmanConstant>      logLawProfile
  //      </inletVelocity>
  //  and <BCType var = "powerLawProfile"> or "logLawProfile" on the
  //  faces, with the material's id.
  //
  //  The CC velocity is set in the velFC_Exchange, CC_Exchange and
  //  Advection tasks for the material, the FC velocities in every task.
  class InletVelocityBC : public CustomBC {
  public:
    InletVelocityBC( const ProblemSpecP & prob_spec,
                     MaterialManagerP   & materialManager,
                     const GridP        & grid );

    virtual ~InletVelocityBC();

    virtual bool handles( const std::string & bcKind ) const;

    virtual void addRequires( Task                 * task,
                              const TaskName         where,
                              ICELabel             * lb,
                              const MaterialSubset * ice_matls,
                              const bool             recursiveTask ) const;

    virtual std::unique_ptr<CustomBC_TaskState> getVars( const CustomBC_TaskInfo & info ) const;

    virtual int setVelocity_CC( const Patch          * patch,
                                const Patch::FaceType  face,
                                CCVariable<Vector>   & vel_CC,
                                const std::string    & desc,
                                Iterator             & bound_ptr,
                                const std::string    & bcKind,
                                const Vector         & bcValue,
                                CustomBC_TaskState   * state ) const;

    virtual int setVelocity_FC( const Patch          * patch,
                                const Patch::FaceType  face,
                                SFCXVariable<double> & vel_FC,
                                Iterator             & bound_ptr,
                                const std::string    & bcKind,
                                const double           bcValue,
                                CustomBC_TaskState   * state ) const;

    virtual int setVelocity_FC( const Patch          * patch,
                                const Patch::FaceType  face,
                                SFCYVariable<double> & vel_FC,
                                Iterator             & bound_ptr,
                                const std::string    & bcKind,
                                const double           bcValue,
                                CustomBC_TaskState   * state ) const;

    virtual int setVelocity_FC( const Patch          * patch,
                                const Patch::FaceType  face,
                                SFCZVariable<double> & vel_FC,
                                Iterator             & bound_ptr,
                                const std::string    & bcKind,
                                const double           bcValue,
                                CustomBC_TaskState   * state ) const;

    // a velocity BC: the pressure is not set
    virtual bool isPressureDirichlet() const;

  private:
    template<class T>
    int setVelocity_FC_T( const Patch          * patch,
                          const Patch::FaceType  face,
                          T                    & vel_FC,
                          Iterator             & bound_ptr,
                          const std::string    & bcKind,
                          const double           bcValue ) const;

    int    d_verticalDir;         // which direction is vertical [0,1,2]
    int    d_matl_indx;           // DataWarehouse index of the ICE material

    double d_roughness;           // log law: aerodynamic roughness
    double d_vonKarman;           // log law: vonKarman constant

    double d_exponent;            // power law
    double d_maxHeight;           // power law: height above which u = U_infinity

    Point  d_gridMin;
    Point  d_gridMax;
  };

} // End namespace Uintah
#endif
