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

#ifndef ICE_BOUNDARYCONDITIONS_MICROSLIP_H
#define ICE_BOUNDARYCONDITIONS_MICROSLIP_H

#include <CCA/Components/ICE/BoundaryConditions/CustomBC.h>
#include <Core/ProblemSpec/ProblemSpecP.h>

namespace Uintah {

  class ICEMaterial;

  enum SLIPMODEL {FIRST_ORDER, SECOND_ORDER_DEISSLER, SECOND_ORDER_KARNIADAKIS_BESKOK};

  //______________________________________________________________________
  //  Micro slip boundary conditions: the velocity slip and temperature
  //  jump of a rarefied gas at a wall, first or second order, with
  //  optional thermal creep.
  //      velocity      tangential: the wall velocity + slip (+ creep)
  //                    normal:     the wall velocity.  The wall is
  //                                impermeable: the CC and the FC normal
  //                                velocities are the normal component of
  //                                the BC value.
  //      temperature   the wall temperature + the temperature jump
  //  Input, in <Grid><BoundaryConditions>:
  //      <microSlip>
  //        <alpha_momentum>, <alpha_temperature>, <CreepFlow>
  //        <SlipModel type = "FirstOrder", "SecondOrder_Deissler" or
  //                          "SecondOrder_Karniadakis-Beskok"/>
  //      </microSlip>
  //  and <BCType var = "slip"> for the Velocity and Temperature on the
  //  walls.  For one-material ICE problems: the BC uses the first ICE
  //  material.
  //
  //  The CC variables are set in the CC_Exchange and Advection tasks, the
  //  FC velocities in every task.  Not set during the initialization.
  //
  //  Reference: J. van Rij, T. Harman, T. Ameel, "The effect of creep flow
  //  on two-dimensional isoflux microchannels", ICNMM2006-96150, 2006.
  class MicroSlipBC : public CustomBC {
  public:
    MicroSlipBC( const ProblemSpecP & prob_spec,
                 MaterialManagerP   & materialManager );

    virtual ~MicroSlipBC();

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

    // slip is never a pressure BC: the constructor rejects it
    virtual bool isPressureDirichlet() const;

    // the slip BCs read vel_CC_Xchange and temp_CC_Xchange in the CC exchange
    virtual bool needsXchangeVars() const;

  private:
    // true if this face of the patch uses the slip BCs
    bool isMicroSlipFace( const Patch           * patch,
                          const Patch::FaceType   face ) const;

    template<class T>
    int setVelocity_FC_T( const Patch          * patch,
                          const Patch::FaceType  face,
                          T                    & vel_FC,
                          Iterator             & bound_ptr,
                          const double           bcValue ) const;

    double        d_alpha_momentum;       // momentum accommodation coefficient
    double        d_alpha_temperature;    // thermal accommodation coefficient
    SLIPMODEL     d_slipModel;            // first order, Deissler, Karniadakis-Beskok
    bool          d_creepFlow;            // include creep flow in the velocity
    ICEMaterial * d_ice_matl;             // the material of the BC
    int           d_matl_indx;            // its DataWarehouse index
  };
} // End namespace Uintah

#endif
