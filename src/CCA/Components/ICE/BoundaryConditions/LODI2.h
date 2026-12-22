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

#ifndef ICE_BOUNDARYCONDITIONS_LODI2_H
#define ICE_BOUNDARYCONDITIONS_LODI2_H

//______________________________________________________________________
//  References (cited in the comments by author)
//  Sutherland & Kennedy:  J. C. Sutherland and C. A. Kennedy, "Improved boundary
//      conditions for viscous, reacting, compressible flows", Journal of
//      Computational Physics, 191(2), pp. 502-524, 2003.
//
//  Poinsot-Lele:  T. J. Poinsot and S. K. Lele, "Boundary conditions for direct
//      simulations of compressible viscous flows", Journal of Computational
//      Physics, 101(1), pp. 104-129, 1992.
//
//  Thompson II:  K. W. Thompson, "Time-dependent boundary conditions for
//      hyperbolic systems, II", Journal of Computational Physics, 89(2),
//      pp. 439-461, 1990.
//  Tests and usage:  ICE/Docs/LODI_reflectionCoeff_tests.tex
//______________________________________________________________________

#include <CCA/Components/ICE/BoundaryConditions/CustomBC.h>
#include <CCA/Components/ICE/Core/ICE_Tasks.h>
#include <CCA/Ports/DataWarehouse.h>
#include <CCA/Components/ICE/Core/ICELabel.h>
#include <Core/Grid/Variables/CCVariable.h>
#include <Core/Grid/Variables/Iterator.h>
#include <Core/Grid/Patch.h>
#include <Core/Grid/Level.h>
#include <Core/Grid/MaterialManagerP.h>

#include <map>
#include <string>

namespace Uintah {

  struct customBC_globalVars;           // C_BC_driver.h
  struct customBC_localVars;

  //____________________________________________________________
  // Far-field values (press/vel/rho_infinity) of one LODI boundary cell
  // (see getRegionFarFieldValues).
  struct LodiFarFieldValues{
    double press;                 // press_infinity
    bool   hasVelRhoFarField;     // vel and rho both resolved; used where the flow is inflow
    Vector vel;                   // vel_infinity
    double rho;                   // rho_infinity
  };

  //_____________________________________________________________
  // This struct contains misc. global variables that are carried around
  // press_infinity:  user input
  // sigma:           user input constant
  // iceMatl_indx:    user input, ice material index.

  struct Lodi_globalVars{
    double press_infinity;            // pressure at infinity
    double sigma;
    double Li_scale;

    int    iceMatl_indx;

    bool   saveLiTerms;
    bool   press_infinity_default;    // a <press_infinity> with no attribute was given

    Vector d_gravity;

    std::vector<Patch::FaceType> LodiFaces;

    // Per-face press_infinity/vel_infinity/rho_infinity.  A face without a
    // press_infinity falls back to the default above; vel/rho have no default.
    bool   press_infinity_faceSet[ Patch::numFaces];
    double press_infinity_face[    Patch::numFaces];

    bool   vel_infinity_faceSet[ Patch::numFaces];
    Vector vel_infinity_face[    Patch::numFaces];

    bool   rho_infinity_faceSet[ Patch::numFaces];
    double rho_infinity_face[    Patch::numFaces];

    // Per-region values: <vel_infinity name="inletA"> applies to the
    // LODI <Face ... name="inletA"> block only, overriding its face value.
    std::map<std::string, double> press_infinity_region;
    std::map<std::string, Vector> vel_infinity_region;
    std::map<std::string, double> rho_infinity_region;

    //__________________________________
    // Far-field values for the LODI region 'regionName' on 'face'.
    // Each of press/vel/rho resolves independently: region (name) -> face,
    // and press also -> default.
    // press_infinity always resolves (enforced when the inputs are read).
    // The vel/rho far field is used only when both resolve, and only at
    // cells where the flow is inflow; otherwise the inflow Li terms are
    // purely non-reflecting.  Outflow uses press_infinity only.
    void getRegionFarFieldValues( const Patch::FaceType face,
                                  const std::string&    regionName,
                                  LodiFarFieldValues&   farField ) const;

  };

  //____________________________________________________________
  // Li inputs that are the same for every cell on a LODI face
  struct LodiFaceVars{
    Patch::FaceType face;
    IntVector       dir;            // (normal, tangent1, tangent2) axes
    Vector          domainLength;
    double          maxMach;        // over the face
    const Lodi_globalVars* gv;
  };

  //____________________________________________________________
  // one cell's values and one-sided normal gradients for Li
  struct LodiCellVars{
    double press;
    double speedSound;
    double rho;
    Vector vel;
    double drho_dx;
    double dp_dx;
    Vector dVel_dx;
  };

  //____________________________________________________________
  // kind of boundary cell on a LODI face; see lodiCellType() in LODI2.cc
  enum LodiCellType { LODI_SIDE, LODI_EDGE, LODI_CORNER };

  //____________________________________________________________
  // This struct contains the additional (local) variables required to
  // apply the Lodi Temperature, density and velocity BC.
  struct Lodi_localVars{
    Lodi_localVars() : Li(6) {}
    constCCVariable<double> speedSound;
    constCCVariable<double> gamma;
    constCCVariable<double> rho_CC;
    constCCVariable<Vector> vel_CC;
    constCCVariable<double> press_CC;
    constCCVariable<double> temp_CC;
    constCCVariable<double> vol_frac;
    std::vector<CCVariable<Vector> > Li;
/*`==========TESTING==========*/
    double delT;
    constCCVariable<double> rho_old;
    constCCVariable<double> temp_old;
    constCCVariable<Vector> vel_old;
    constCCVariable<double> press_old;
/*===========TESTING==========`*/
  };

  const VarLabel* getMaxMach_face_VarLabel( const Patch::FaceType face,
                                            const ICELabel*       lb );

  bool isLodiFace( const Patch*           patch,
                   const Patch::FaceType  face,
                   const Lodi_globalVars* gv );

  bool isLodiChild( const Patch*          patch,
                    const Patch::FaceType face,
                    const int             child,
                    const int             matl );

  // with gv, farField[i] is the far field of cells[i]
  void getLodiFaceCells( const Patch*            patch,
                         const Patch::FaceType   face,
                         const int               iceMatl,
                         std::vector<IntVector>& cells,
                         const Lodi_globalVars*           gv = nullptr,
                         std::vector<LodiFarFieldValues>* farField = nullptr );

  void computeLi( Lodi_localVars*        lv,
                  const Patch*           patch,
                  DataWarehouse*         new_dw,
                  const ICELabel*        lb,
                  const int              indx,
                  const Lodi_globalVars* user_inputs,
                  const bool             recursion );

  //____________________________________________________________
  // geometry of a boundary face, shared by the LodiBC set functions
  struct LodiFaceGeom{
    IntVector dir;            // (normal, tangent1, tangent2) axes
    int       P_dir;          // dir[0], normal to the face
    IntVector offset;         // patch->faceDirection(face)
    double    plusMinusOne;   // offset[P_dir]: -1 minus face, +1 plus face
    double    dx;             // cell size normal to the face
  };

  LodiFaceGeom lodiFaceGeometry( const Patch*          patch,
                                 const Patch::FaceType face );

  //____________________________________________________________
  // set the LODI BCs before the other BCs, which then wipe out what
  // LODI set in the corners and edges.  Returns the number of cells set
  // on each face.  T is double or Vector.
  template<class T>
  std::vector<int>
  setLodiBCs( CCVariable<T>       & var_CC,
              const std::string   & desc,
              const Patch         * patch,
              const int             mat_id,
              customBC_globalVars * globalVars,
              customBC_localVars  * localVars,
              const bool            isNotInitialTimeStep );

  // true if bcKind is handled by the LodiBC made by the factory
  bool isLodiBC( const customBC_globalVars * globalVars,
                 const std::string         & bcKind );

  //______________________________________________________________________
  //  LodiBC: the LODI boundary conditions, <BCType var = "LODI">, made by
  //  the CustomBCFactory.  The constructor reads the <LODI> inputs, and the
  //  set functions use computeLi and the helpers above.
  //
  //  LODI is set before the other boundary conditions (see isLodiBC), which
  //  then overwrite the edges and corners.  It is not set during the
  //  initialization, nor on the face-centered velocities.
  class LodiBC : public CustomBC {
  public:
    LodiBC( const ProblemSpecP & prob_spec,
            MaterialManagerP   & materialManager );

    virtual ~LodiBC();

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

    // Density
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

    virtual bool isPressureDirichlet() const;

    // the maxMach on the LODI faces
    virtual void scheduleTasks( SchedulerP        & sched,
                                const LevelP      & level,
                                const MaterialSet * ice_matls,
                                ICELabel          * lb );

    // LODI reads vel_CC_Xchange in the CC exchange
    virtual bool needsXchangeVars() const;

    // true if this face of the patch is a domain boundary that uses LODI
    bool isLodiFace( const Patch          * patch,
                     const Patch::FaceType  face ) const;

  private:
    void maxMach( const ProcessorGroup *,
                  const PatchSubset    * patches,
                  const MaterialSubset * matls,
                  DataWarehouse        * old_dw,
                  DataWarehouse        * new_dw,
                  ICELabel             * lb );

    Lodi_globalVars d_lodi;               // the LODI inputs
  };

  // the LodiBC made by the factory; nullptr if no face uses LODI
  const LodiBC * findLodiBC( const customBC_globalVars * globalVars );

} // End namespace Uintah
#endif
