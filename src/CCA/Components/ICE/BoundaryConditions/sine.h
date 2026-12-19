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

#ifndef ICE_BOUNDARYCONDITIONS_SINE_H
#define ICE_BOUNDARYCONDITIONS_SINE_H

#include <CCA/Components/ICE/BoundaryConditions/CustomBC.h>

#include <Core/ProblemSpec/ProblemSpecP.h>

namespace Uintah {

  class ICEMaterial;

  //______________________________________________________________________
  //  Sine boundary condition:
  //      pressure      = reference_pressure + A sin( omega t )
  //      velocity      = reference_velocity + A sin( omega t ), in the
  //                      directions where reference_velocity is non-zero
  //      temperature   from press_CC and the material's rho_CC with the
  //                      material's EOS
  //  Input, in <Grid><BoundaryConditions>:
  //      <SINE_BC>
  //        <omega>, <A>, <reference_pressure>, <reference_velocity>
  //        <material>   the ICE material; optional, the default is the
  //                     first ICE material
  //      </SINE_BC>
  //  and <BCType var = "Sine"> on the faces: id = 0 for the Pressure, the
  //  material (or "all") for the other variables.  gamma, cv and the EOS
  //  are the material's.
  //
  //  t is the simulation time at the start of the timestep in every task.
  //  The CC variables are set in the EqPress, update_press_CC,
  //  implicitPressureSolve, imp_update_press_CC, CC_Exchange and Advection
  //  tasks, the FC velocities in every task.
  class SineBC : public CustomBC {
  public:
    SineBC( const ProblemSpecP & prob_spec,
            MaterialManagerP   & materialManager );

    virtual ~SineBC();

    virtual bool handles( const std::string & bcKind ) const;

    virtual void addRequires( Task                 * task,
                              const TaskName         where,
                              ICELabel             * lb,
                              const MaterialSubset * ice_matls,
                              const bool             recursiveTask ) const;

    virtual std::unique_ptr<CustomBC_TaskState> getVars( const CustomBC_TaskInfo & info ) const;

    virtual void preprocess( const CustomBC_TaskInfo & info,
                             CustomBC_TaskState      * state ) const;

    virtual int setVelocity_CC( const Patch          * patch,
                                const Patch::FaceType  face,
                                CCVariable<Vector>   & vel_CC,
                                const std::string    & desc,
                                Iterator             & bound_ptr,
                                const std::string    & bcKind,
                                const Vector         & bcValue,
                                CustomBC_TaskState   * state ) const;

    virtual int setTemperature_CC( const Patch          * patch,
                                   const Patch::FaceType  face,
                                   CCVariable<double>   & temp_CC,
                                   Iterator             & bound_ptr,
                                   const std::string    & bcKind,
                                   const double           bcValue,
                                   CustomBC_TaskState   * state ) const;

    virtual int setPressure_CC( const Patch          * patch,
                                const Patch::FaceType  face,
                                CCVariable<double>   & press_CC,
                                Iterator             & bound_ptr,
                                const std::string    & bcKind,
                                const double           bcValue,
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

    // the pressure is a Dirichlet condition
    virtual bool isPressureDirichlet() const;

  private:
    template<class T>
    int setVelocity_FC_T( const Patch          * patch,
                          const Patch::FaceType  face,
                          T                    & vel_FC,
                          Iterator             & bound_ptr,
                          CustomBC_TaskState   * state ) const;

    double           d_omega;
    double           d_A;
    double           d_p_ref;
    Vector           d_vel_ref;
    double           d_gamma;
    double           d_cv;
    ICEMaterial    * d_ice_matl;      // the material of the BC
    int              d_matl_indx;     // its DataWarehouse index
    MaterialSubset * d_press_matl;
  };

} // End namespace Uintah
#endif
