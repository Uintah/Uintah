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

#include <CCA/Components/ICE/Core/ICE_Tasks.h>
#include <CCA/Ports/DataWarehouse.h>
#include <CCA/Ports/SchedulerP.h>
#include <CCA/Components/ICE/Core/ICELabel.h>
#include <Core/Geometry/Vector.h>
#include <Core/Grid/MaterialManager.h>
#include <Core/Grid/LevelP.h>
#include <Core/Grid/MaterialManagerP.h>
#include <Core/Grid/Patch.h>
#include <Core/Grid/Task.h>
#include <Core/Grid/Variables/CCVariable.h>
#include <Core/Grid/Variables/Iterator.h>
#include <Core/Grid/Variables/SFCXVariable.h>
#include <Core/Grid/Variables/SFCYVariable.h>
#include <Core/Grid/Variables/SFCZVariable.h>
#include <Core/ProblemSpec/ProblemSpecP.h>

#include <memory>
#include <string>

namespace Uintah {

  class ICEMaterial;

  //______________________________________________________________________
  //  Per-task data of a custom BC: a BC derives its own class from this.
  //  getVars() creates and fills it; preprocess() adds to it.
  class CustomBC_TaskState {
  public:
    virtual ~CustomBC_TaskState() {}
  };

  //______________________________________________________________________
  //  Task information passed to every custom BC
  struct CustomBC_TaskInfo {
    ICE_Tasks::TaskName   where;                  // which task
    DataWarehouse       * old_dw;
    DataWarehouse       * new_dw;
    ICELabel            * lb;
    const Patch         * patch;
    int                   indx;                   // material index
    double                simTime;                // simulation time at the start of the timestep
    double                delT;
    bool                  recursiveTask;          // task runs in the implicit pressure subscheduler
  };

  //______________________________________________________________________
  //  Base class of the custom BCs made by CustomBCFactory.  One object is
  //  shared by all tasks and threads: keep per-task data in the state.
  //
  //  Call order in each task:
  //    addRequires()   when scheduled
  //    getVars()       fetch the variables addRequires() asked for
  //    preprocess()    optional
  //    set functions   from setBC(); return the number of cells set
  //                    (the defaults set nothing and return 0)
  class CustomBC {
  public:
    using TaskName = ICE_Tasks::TaskName;     // the derived BCs inherit it

    CustomBC( const std::string & name,
              MaterialManagerP  & materialManager );

    virtual ~CustomBC();

    const std::string & getName() const;

    // true if this BC sets faces with this BCType var, e.g. "Sine"
    virtual bool handles( const std::string & bcKind ) const = 0;

    // add the computes and requires this BC needs in a task
    virtual void addRequires( Task                 * task,
                              const TaskName         where,
                              ICELabel             * lb,
                              const MaterialSubset * ice_matls,
                              const bool             recursiveTask ) const = 0;

    // create the task's state; nullptr if the BC isn't set in this task.
    // The task may still modify a fetched variable (e.g. rho_CC in
    // Advection): compute from those in the set functions.
    virtual std::unique_ptr<CustomBC_TaskState> getVars( const CustomBC_TaskInfo & info ) const = 0;

    // compute from the variables and the time, e.g. a value at simTime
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

    virtual int setTemperature_CC( const Patch          * patch,
                                   const Patch::FaceType  face,
                                   CCVariable<double>   & temp_CC,
                                   Iterator             & bound_ptr,
                                   const std::string    & bcKind,
                                   const double           bcValue,
                                   CustomBC_TaskState   * state ) const;

    // other CC scalars; desc is the BCType label, e.g. "Density"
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
    //  implicit pressure solve: true for Dirichlet, false for Neumann.
    //  No default: a wrong answer silently corrupts the solve.
    virtual bool isPressureDirichlet() const = 0;

    //__________________________________
    //  schedule the BC's own tasks, ahead of the tasks that set the BCs
    //  (LODI: the maxMach on its faces).  Default: none.
    virtual void scheduleTasks( SchedulerP        & sched,
                                const LevelP      & level,
                                const MaterialSet * ice_matls,
                                ICELabel          * lb );

    //__________________________________
    //  true: the BC reads vel_CC_Xchange and temp_CC_Xchange in the CC
    //  exchange, so the exchange model must put them.  Default: false.
    virtual bool needsXchangeVars() const;

  protected:
    // check this BC's BCType ids: Pressure on material 0, the rest on
    // ice_matl ("all" if one material).  Call from the constructor.
    void bulletproofing( const ProblemSpecP  & bc_ps,
                         const ICEMaterial   * ice_matl ) const;

    std::string      d_name;
    MaterialManagerP d_materialManager;
  };

} // End namespace Uintah

#endif
