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
  //  Kurganov-Tadmor central-upwind advection operator.  The face weights
  //  and mass fluxes come from SPICE::computeCentralWeights and
  //  SPICE::computeCentralFluxes.
  //  Method: SPICE/Docs/PIMPLE_KT_method.pdf, Section 6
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

    //  Must be called before advectMass and the mass-specific advectQ.
    //  The pointers are only valid for the task that set them.
    void setCentralFluxes( const SFCXVariable<double>* phiOwnX,
                           const SFCYVariable<double>* phiOwnY,
                           const SFCZVariable<double>* phiOwnZ,
                           const SFCXVariable<double>* phiNeiX,
                           const SFCYVariable<double>* phiNeiY,
                           const SFCZVariable<double>* phiNeiZ );

    //  FSPICE interface faces.
    //  setFaceFractions:  face value used by the vol_frac advectQ, < 0: not set
    //  setInterfaceFaces: >= 0 marks a no-penetration face, which carries the donor's value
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

    //  reconFace: interface faces that keep their reconstructed values.
    //  The solid fraction marks the wall-side stencil cells.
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

    //  the following advectQ calls are for species: keep them within the range of the neighbours
    void setKeepSpeciesInRange( const bool on ){ d_keepSpeciesInRange = on; };

    //  setWallFit: wall fit of the Lagrangian state (CutWallFit.h), call it after the other set
    //  functions and inFluxOutFluxVolume.  setFitQuantity: what the next advectQ carries.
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

    // Set by clone().  hi is exclusive; lo/hi include the extra cells.
    const Patch* d_patch{ nullptr };
    IntVector    d_levelLo{ IntVector(0,0,0) };
    IntVector    d_levelHi{ IntVector(0,0,0) };
    IntVector    d_periodic{ IntVector(0,0,0) };

    // Set by inFluxOutFluxVolume()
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
    CCVariable<Vector>               d_fitVel;       // gas velocity and internal energy
    CCVariable<double>               d_fitHeat;
    CCVariable<double>               d_fitShare;     // share of the fit a cell sends out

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
