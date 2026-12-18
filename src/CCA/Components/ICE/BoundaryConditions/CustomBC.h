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

#ifndef ICE_BOUNDARYCONDITIONS_CUSTOMBC_H
#define ICE_BOUNDARYCONDITIONS_CUSTOMBC_H

#include <CCA/Ports/DataWarehouse.h>
#include <CCA/Components/ICE/Core/ICELabel.h>
#include <Core/Geometry/Vector.h>
#include <Core/Grid/MaterialManager.h>
#include <Core/Grid/MaterialManagerP.h>
#include <Core/Grid/Patch.h>
#include <Core/Grid/Task.h>
#include <Core/Grid/Variables/CCVariable.h>
#include <Core/Grid/Variables/Iterator.h>
#include <Core/Grid/Variables/SFCXVariable.h>
#include <Core/Grid/Variables/SFCYVariable.h>
#include <Core/Grid/Variables/SFCZVariable.h>

#include <memory>
#include <string>

namespace Uintah {

  //______________________________________________________________________
  //  Data a custom BC fetches or computes for one task, patch and material.
  //  A custom BC derives its own class from this.  CustomBC::getVars()
  //  creates it and fills it with DataWarehouse variables,
  //  CustomBC::preprocess() adds what is computed from them, and it is
  //  deleted with the task's customBC_localVars.
  class CustomBC_TaskState {
  public:
    virtual ~CustomBC_TaskState() {}
  };

  //______________________________________________________________________
  //  What preprocess_CustomBCs() passes to every custom BC
  struct CustomBC_TaskInfo {
    std::string     where;              // which task: "EqPress", "CC_Exchange", "Advection", ...
    DataWarehouse * old_dw;
    DataWarehouse * new_dw;
    ICELabel      * lb;
    const Patch   * patch;
    int             indx;               // material index
    double          simTime;            // simulation time at the start of the timestep
    double          delT;
    bool            recursiveTask;      // task runs in the implicit pressure subscheduler
  };

  //______________________________________________________________________
  //  Base class of the custom boundary conditions made by CustomBCFactory.
  //  One object is shared by every task and thread: keep per-task data in
  //  a CustomBC_TaskState, not in the CustomBC.
  //
  //  In each task that sets boundary conditions:
  //    addRequires()   when the task is scheduled: what the BC needs
  //    getVars()       when the task runs: fetch those variables
  //    preprocess()    then compute from them and the time (optional)
  //    set functions   then, from setBC(), set the boundary cells
  //  addRequires() and getVars() must agree on the variables and on the
  //  tasks (where) that the BC is set in.
  //
  //  The set functions return the number of boundary cells they set, so that
  //  setBC() can check that every cell on a face was set.  The defaults set
  //  nothing and return 0.
  class CustomBC {
  public:
    CustomBC( const std::string & name,
              MaterialManagerP  & materialManager );

    virtual ~CustomBC();

    const std::string & getName() const;

    // true if this BC sets faces with this BCType var, e.g. "Sine"
    virtual bool handles( const std::string & bcKind ) const = 0;

    // add the computes and requires this BC needs in a task
    virtual void addRequires( Task                 * task,
                              const std::string    & where,
                              ICELabel             * lb,
                              const MaterialSubset * ice_matls,
                              const bool             recursiveTask ) const = 0;

    // create this task's state and fetch the variables that addRequires()
    // asked for.  Return nullptr if the BC is not set in this task; a BC
    // that needs no variables returns an empty state.
    virtual std::unique_ptr<CustomBC_TaskState> getVars( const CustomBC_TaskInfo & info ) const = 0;

    // compute what the set functions need from the fetched variables and
    // the time, e.g. a time-varying value at info.simTime.  Called only
    // when getVars() returned a state.  The default does nothing.
    virtual void preprocess( const CustomBC_TaskInfo & info,
                             CustomBC_TaskState      * state ) const;

    //__________________________________
    //  cell-centered variables
    virtual int setVelocity_CC( const Patch          * patch,
                                const Patch::FaceType  face,
                                CCVariable<Vector>   & vel_CC,
                                const std::string    & desc,
                                Iterator             & bound_ptr,
                                const std::string    & bcKind,
                                const Vector         & bcValue,
                                CustomBC_TaskState   * state ) const;

    // any CCVariable<double> except the pressure: desc is the BCType label,
    // e.g. "Temperature" or "Density"
    virtual int setScalar_CC( const Patch          * patch,
                              const Patch::FaceType  face,
                              CCVariable<double>   & var_CC,
                              const std::string    & desc,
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

    //__________________________________
    //  face-centered velocities: bcValue is the component normal to the face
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

    //__________________________________
    //  implicit pressure solve: true if this BC's pressure is a Dirichlet
    //  condition (the change in pressure is 0 on the face), false if it is
    //  a Neumann condition.
    virtual bool isPressureDirichlet() const;

  protected:
    std::string      d_name;
    MaterialManagerP d_materialManager;
  };

} // End namespace Uintah

#endif
