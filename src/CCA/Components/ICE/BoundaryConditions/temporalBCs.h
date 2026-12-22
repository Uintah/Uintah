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

#ifndef ICE_BOUNDARYCONDITIONS_TEMPORALBCS_H
#define ICE_BOUNDARYCONDITIONS_TEMPORALBCS_H

#include <CCA/Components/ICE/BoundaryConditions/CustomBC.h>

#include <Core/ProblemSpec/ProblemSpecP.h>

namespace Uintah {

  class ICEMaterial;

  //______________________________________________________________________
  //  TemporalBC: a time-varying boundary condition.  NOT IMPLEMENTED YET:
  //  the constructor stops the run.  To implement it, read the profile
  //  from <TEMPORAL_BC> in the constructor, evaluate it at state->t in
  //  preprocess() or the set functions, set the cells, return their
  //  count, and remove the exception from the constructor.
  //
  //  Input, in <Grid><BoundaryConditions>:
  //      <TEMPORAL_BC>
  //        <material>   the ICE material; optional, the default is the
  //                     first ICE material
  //      </TEMPORAL_BC>
  //  and <BCType var = "TemporalBC"> on the faces.
  //
  //  t is simTime + delT, and simTime in EqPress.  The CC variables are
  //  set in the EqPress, update_press_CC, implicitPressureSolve,
  //  imp_update_press_CC, CC_Exchange and Advection tasks, the FC
  //  velocities in every task.
  class TemporalBC : public CustomBC {
  public:
    TemporalBC( const ProblemSpecP & prob_spec,
                MaterialManagerP   & materialManager );

    virtual ~TemporalBC();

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

    // a prescribed pressure is a Dirichlet condition
    virtual bool isPressureDirichlet() const;

  private:
    ICEMaterial    * d_ice_matl;      // the material of the BC
    int              d_matl_indx;     // its DataWarehouse index
  };

} // End namespace Uintah
#endif
