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

#ifndef UINTAH_SPICE_CENTRAL_UPWIND_ADVECTOR_H
#define UINTAH_SPICE_CENTRAL_UPWIND_ADVECTOR_H

#include <CCA/Components/ICE/Advection/Advector.h>
#include <CCA/Components/SPICE/Core/CutWallFit.h>
#include <CCA/Components/SPICE/Core/CentralUpwind.h>
#include <CCA/Ports/DataWarehouse.h>
#include <Core/Disclosure/TypeDescription.h>

namespace Uintah {

  //______________________________________________________________________
  //  Kurganov-Tadmor central-upwind advection operator.  The per-face
  //  weights (alphaOwn, aSf, kappa) and mass fluxes (phiOwn, phiNei) are
  //  precomputed once per timestep by SPICE::computeCentralWeights and
  //  SPICE::computeCentralFluxes.  SPICE::advectAndAdvanceInTime hands the
  //  six phiOwn/phiNei face fluxes to the per-patch clone through
  //  setCentralFluxes() before the first advectMass/advectQ call.
  //  Method: SPICE/Docs/PIMPLE_KT_method.pdf, Section 6.
  //  Math:   SPICE/Core/CentralUpwind.h.
  class CentralUpwindAdvector : public Advector {

  public:
    CentralUpwindAdvector();
    explicit CentralUpwindAdvector( centralUpwind::Limiter limiter );
    CentralUpwindAdvector( centralUpwind::Limiter limiter,
                           DataWarehouse* new_dw,
                           const Patch* patch,
                           const bool isNewGrid );

    virtual ~CentralUpwindAdvector();

    virtual CentralUpwindAdvector* clone( DataWarehouse* new_dw,
                                          const Patch* patch,
                                          const bool isNewGrid );

    virtual void inFluxOutFluxVolume(const SFCXVariable<double>& uvel_FC,
                                     const SFCYVariable<double>& vvel_FC,
                                     const SFCZVariable<double>& wvel_FC,
                                     const double& delT,
                                     const Patch* patch,
                                     const int&  indx,
                                     const bool& bulletProof_test,
                                     DataWarehouse* new_dw,
                                     advectVarBasket* vb);

    virtual void  advectQ(const CCVariable<double>& q_CC,
                          const Patch* patch,
                          CCVariable<double>& q_advected,
                          advectVarBasket* vb,
                          SFCXVariable<double>& q_XFC,
                          SFCYVariable<double>& q_YFC,
                          SFCZVariable<double>& q_ZFC,
                          DataWarehouse* new_dw);

    virtual void advectQ(const CCVariable<double>& q_CC,
                         const CCVariable<double>& mass,
                         CCVariable<double>& q_advected,
                         advectVarBasket* vb);

    virtual void advectQ(const CCVariable<Vector>& q_CC,
                         const CCVariable<double>& mass,
                         CCVariable<Vector>& q_advected,
                         advectVarBasket* vb);

    virtual void advectMass(const CCVariable<double>& mass,
                            CCVariable<double>& q_advected,
                            advectVarBasket* vb);

    //  The KT face mass fluxes from SPICE::computeCentralFluxes.  The
    //  pointers refer to the caller's DW-fetched face variables and are
    //  valid only for the task that set them.  advectMass and the
    //  mass-specific advectQ overloads throw if they were never set.
    void setCentralFluxes( const SFCXVariable<double>* phiOwnX,
                           const SFCYVariable<double>* phiOwnY,
                           const SFCZVariable<double>* phiOwnZ,
                           const SFCXVariable<double>* phiNeiX,
                           const SFCYVariable<double>* phiNeiY,
                           const SFCZVariable<double>* phiNeiZ );

    //  FSPICE + <interfaceTransport> donorAcceptor (MPM materials).  Same
    //  lifetime rules as setCentralFluxes; unset (the default) = stock KT.
    //  setFaceFractions: per-face override of the face value used by the
    //  intensive (vol_frac) advectQ; a value >= 0 replaces the advector's
    //  own face value, < 0 leaves it alone (SPICE::computeDelPressAndUpdatePressCC).
    //  setInterfaceFaces: gasFaceFrac_FC from SPICE::computeCentralFluxes,
    //  used as a marker by the mass-specific advectQ: a value >= 0 marks a
    //  no-penetration face, which transports the donor cell's own specific
    //  value (first order) unless setWallStencil's daReconFace marks it
    //  (SPICE::advectAndAdvanceInTime).
    void setFaceFractions( const SFCXVariable<double>* faceFracX,
                           const SFCYVariable<double>* faceFracY,
                           const SFCZVariable<double>* faceFracZ )
    {
      d_faceFracX = faceFracX;
      d_faceFracY = faceFracY;
      d_faceFracZ = faceFracZ;
    };

    void setInterfaceFaces( const SFCXVariable<double>* interfaceFaceX,
                            const SFCYVariable<double>* interfaceFaceY,
                            const SFCZVariable<double>* interfaceFaceZ )
    {
      d_interfaceFaceX = interfaceFaceX;
      d_interfaceFaceY = interfaceFaceY;
      d_interfaceFaceZ = interfaceFaceZ;
    };

    //  setWallStencil (cause F): daReconFace_FC from SPICE::computeCentralFluxes
    //  (1: an interface face between two regular gas cells, which keeps its
    //  reconstructed face values; 0: the donor's own value) and the sharp
    //  solid fraction solidVolFracP_CC, which marks the wall-side stencil cells
    //  (s > 1/2) that are replaced by the gas profile's linear continuation.
    void setWallStencil( const SFCXVariable<double>* reconFaceX,
                         const SFCYVariable<double>* reconFaceY,
                         const SFCZVariable<double>* reconFaceZ,
                         const CCVariable<double>*   solidFrac )
    {
      d_reconFaceX = reconFaceX;
      d_reconFaceY = reconFaceY;
      d_reconFaceZ = reconFaceZ;
      d_solidFrac  = solidFrac;
    };

    //  FSPICE: the following advectQ calls are for species: what a cell beside the
    //  surface keeps of them stays within the range of its neighbours
    void setKeepSpeciesInRange( const bool on ){ d_keepSpeciesInRange = on; };

    //  setWallFit: the quadratic wall fit (CutWallFit.h) of the gas's Lagrangian state
    //  on the faces daReconFace_FC marks 2 or 3, after setCentralFluxes, setWallStencil
    //  and inFluxOutFluxVolume.  setFitQuantity, before each advectQ: what it carries.
    //  'none' (the species) keeps the donor's own value on a face marked 2 and the
    //  reconstructed one on a 3.
    enum class FitQuantity { none, velocity, totalEnergy, scalar };
    void setWallFit( const CutWallFit*                fit,
                     const constSFCXVariable<Vector>* faceCentroidX,
                     const constSFCYVariable<Vector>* faceCentroidY,
                     const constSFCZVariable<Vector>* faceCentroidZ,
                     const CCVariable<double>       & int_eng,
                     const CCVariable<Vector>       & mom,
                     const CCVariable<double>       & mass,
                     const CCVariable<Vector>       * velWall,
                     const CCVariable<double>       * heatWall,
                     DataWarehouse                  * new_dw,
                     const Patch                    * patch );
    void setFitQuantity( const FitQuantity what, const CCVariable<double>* scalarWall = nullptr )
    {
      d_fitQuantity = what;
      d_scalarWall  = scalarWall;
    };

  private:

    centralUpwind::Limiter d_limiter{ centralUpwind::Limiter::vanAlbada };

    // Set by clone(): the patch this instance advects on, plus the level
    // cell-index range/periodicity used by the own/nei stencil-validity
    // test (ktStencilFlags in the .cc).  hi is exclusive; lo/hi already
    // include the extra-cell layer (Level::findCellIndexRange).
    const Patch* d_patch{ nullptr };
    IntVector    d_levelLo{ IntVector(0,0,0) };
    IntVector    d_levelHi{ IntVector(0,0,0) };
    IntVector    d_periodic{ IntVector(0,0,0) };

    // Set by inFluxOutFluxVolume().  The pointers refer to the caller's
    // face velocities and are valid only for the task that set them.
    double d_delT{ 0.0 };
    Vector d_dx{ Vector(0,0,0) };
    const SFCXVariable<double>* d_uvel_FC{ nullptr };
    const SFCYVariable<double>* d_vvel_FC{ nullptr };
    const SFCZVariable<double>* d_wvel_FC{ nullptr };

    // Set by setCentralFluxes()
    bool d_hasCentralFluxes{ false };
    const SFCXVariable<double>* d_phiOwnX{ nullptr };
    const SFCYVariable<double>* d_phiOwnY{ nullptr };
    const SFCZVariable<double>* d_phiOwnZ{ nullptr };
    const SFCXVariable<double>* d_phiNeiX{ nullptr };
    const SFCYVariable<double>* d_phiNeiY{ nullptr };
    const SFCZVariable<double>* d_phiNeiZ{ nullptr };

    // Set by setFaceFractions() / setInterfaceFaces()
    const SFCXVariable<double>* d_faceFracX{ nullptr };
    const SFCYVariable<double>* d_faceFracY{ nullptr };
    const SFCZVariable<double>* d_faceFracZ{ nullptr };
    const SFCXVariable<double>* d_interfaceFaceX{ nullptr };
    const SFCYVariable<double>* d_interfaceFaceY{ nullptr };
    const SFCZVariable<double>* d_interfaceFaceZ{ nullptr };

    // Set by setWallStencil()
    const SFCXVariable<double>* d_reconFaceX{ nullptr };
    const SFCYVariable<double>* d_reconFaceY{ nullptr };
    const SFCZVariable<double>* d_reconFaceZ{ nullptr };
    const CCVariable<double>*   d_solidFrac{ nullptr };
    bool                        d_keepSpeciesInRange{ false };

    // Set by setWallFit() / setFitQuantity()
    const CutWallFit*                d_wallFit{ nullptr };
    const constSFCXVariable<Vector>* d_faceCenX{ nullptr };
    const constSFCYVariable<Vector>* d_faceCenY{ nullptr };
    const constSFCZVariable<Vector>* d_faceCenZ{ nullptr };
    const CCVariable<Vector>*        d_velWall{ nullptr };
    const CCVariable<double>*        d_heatWall{ nullptr };
    const CCVariable<double>*        d_scalarWall{ nullptr };
    FitQuantity                      d_fitQuantity{ FitQuantity::none };
    CCVariable<Vector>               d_fitVel;       // the gas's velocity and heat per unit mass
    CCVariable<double>               d_fitHeat;
    CCVariable<double>               d_fitShare;     // the share of the fit a cell sends out

    template<class T>
      T fitSide( const CCVariable<T>& q, const CCVariable<T>& wall, const double out, const IntVector& c, const IntVector& other,
                 const int dir, const IntVector& f, const double side ) const;
    void fitFace( const CCVariable<double>& q, const CCVariable<double>& mass, const IntVector& P, const IntVector& N,
                  const int dir, double& qOwn, double& qNei ) const;
    void fitFace( const CCVariable<Vector>& q, const CCVariable<double>& mass, const IntVector& P, const IntVector& N,
                  const int dir, Vector& qOwn, Vector& qNei ) const;

    void checkNoRefluxing( const advectVarBasket* vb ) const;

    double shareLeaving( const CCVariable<double>& mass, const IntVector& c ) const;

    template<class T>
      void advectQ_massSpecific( const CCVariable<T>&   q_CC,
                                 const CCVariable<double>& mass,
                                 CCVariable<T>&          q_advected,
                                 advectVarBasket*        vb );
  };

} // Uintah namespace

#endif
