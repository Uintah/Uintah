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

#ifndef ICE_BOUNDARYCONDITIONS_MMS_BC_H
#define ICE_BOUNDARYCONDITIONS_MMS_BC_H

#include <CCA/Components/ICE/BoundaryConditions/CustomBC.h>

#include <Core/ProblemSpec/ProblemSpecP.h>

namespace Uintah {

  class ICEMaterial;

  //______________________________________________________________________
  //  MMS_1 boundary condition: the method of manufactured solutions
  //  (Taylor-Green vortex) of <customInitialization><manufacturedSolution>.
  //      velocity      u = 1 - A cos(x-t) sin(y-t) exp(-2 nu t)
  //                    v = 1 + A sin(x-t) cos(y-t) exp(-2 nu t)
  //      pressure      p = 101325 - A^2/4 exp(-4 nu t)( cos 2(x-t) + cos 2(y-t) )
  //      temperature   from press_CC and the material's rho_CC with the
  //                    material's EOS
  //  Input: <BCType var = "MMS_1"> on the faces, and <A> in
  //  <CFD><ICE or SPICE><customInitialization><manufacturedSolution>.
  //  The material is the first ICE material; nu, gamma, cv and the EOS
  //  are its.
  //
  //  t is the simulation time at the end of the timestep (simTime + delT)
  //  in every task.  The CC variables are set in the EqPress,
  //  update_press_CC, CC_Exchange and Advection tasks, the FC velocities
  //  in every task.
  class MMS_BC : public CustomBC {
  public:
    MMS_BC( const ProblemSpecP & prob_spec,
            MaterialManagerP   & materialManager );

    virtual ~MMS_BC();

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

    // the pressure is a Neumann condition
    virtual bool isPressureDirichlet() const;

  private:
    template<class T>
    int setVelocity_FC_T( const Patch          * patch,
                          const Patch::FaceType  face,
                          T                    & vel_FC,
                          Iterator             & bound_ptr,
                          CustomBC_TaskState   * state ) const;

    double           d_A;
    double           d_viscosity;
    double           d_gamma;
    double           d_cv;
    ICEMaterial    * d_ice_matl;      // the material of the BC
    int              d_matl_indx;     // its DataWarehouse index
    MaterialSubset * d_press_matl;
  };

} // End namespace Uintah
#endif
