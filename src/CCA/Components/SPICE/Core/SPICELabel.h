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


#ifndef UINTAH_SPICE_CORE_SPICELABEL_H
#define UINTAH_SPICE_CORE_SPICELABEL_H

#include <vector>

namespace Uintah {

  class VarLabel;

  //______________________________________________________________________
  //  Labels owned by SPICE.  SPICE uses ICE's labels (ICELabel) for every
  //  variable the two components share; only the variables that ICE never
  //  computes live here.  The string names match the ones used when this
  //  code lived in ICE, so existing udas and post-processing scripts work.
  class SPICELabel {
  public:
    SPICELabel();
    ~SPICELabel();

    //__________________________________
    //  CentralUpwind (Kurganov-Tadmor) face variables
    const VarLabel* ktAlphaOwn_FCXLabel;    // KT own-side blend weight alpha_own
    const VarLabel* ktAlphaOwn_FCYLabel;
    const VarLabel* ktAlphaOwn_FCZLabel;
    const VarLabel* ktaSf_FCXLabel;    // KT wave-speed term a*Sf
    const VarLabel* ktaSf_FCYLabel;
    const VarLabel* ktaSf_FCZLabel;
    const VarLabel* ktKappa_FCXLabel;    // KT/upwind blending function kappa
    const VarLabel* ktKappa_FCYLabel;
    const VarLabel* ktKappa_FCZLabel;
    const VarLabel* ktPhiOwn_FCXLabel;    // KT own-side face mass flux
    const VarLabel* ktPhiOwn_FCYLabel;
    const VarLabel* ktPhiOwn_FCZLabel;
    const VarLabel* ktPhiNei_FCXLabel;    // KT nei-side face mass flux
    const VarLabel* ktPhiNei_FCYLabel;
    const VarLabel* ktPhiNei_FCZLabel;
    const VarLabel* ktUvol_FCXLabel;    // KT volumetric face velocity
    const VarLabel* ktUvol_FCYLabel;
    const VarLabel* ktUvol_FCZLabel;

    //__________________________________
    //  KT next to MPM solids (FSPICE; computed only with MPM materials)
    const VarLabel* ktOpen_FCXLabel;    // KT open-face weight: 1 between gas cells, 0 at a solid cell
    const VarLabel* ktOpen_FCYLabel;
    const VarLabel* ktOpen_FCZLabel;

    const VarLabel* volFlux_FCXLabel;   // the pressure equation's mixture face volume flux
    const VarLabel* volFlux_FCYLabel;   //   sum_m volFrac_FC*u_f [m/s] (PressureWorkFix.md)
    const VarLabel* volFlux_FCZLabel;
    // <interfaceTransport> donorAcceptor: gas share of each interface face's
    // volume flux (-1 where the face is not an interface face)
    const VarLabel* gasFaceFrac_FCXLabel;
    const VarLabel* gasFaceFrac_FCYLabel;
    const VarLabel* gasFaceFrac_FCZLabel;
    // donorAcceptor: 1 on an interface face between two regular gas cells
    // (open, room >= 1/2), which advects reconstructed face values; 0 on the
    // other interface faces (donor values) (SPICE::computeCentralFluxes)
    const VarLabel* daReconFace_FCXLabel;
    const VarLabel* daReconFace_FCYLabel;
    const VarLabel* daReconFace_FCZLabel;
    // donorAcceptor small-cell merging (cause H): on a face between a small cut
    // cell S (room < 1/2) and its target T, S's share of its open area toward
    // its targets; + when S is the face's low cell, - when S is the high cell,
    // 0 elsewhere (SPICE::computeCentralFluxes; SPICE::advectAndAdvanceInTime
    // merges S's specific momentum, energy, sp_vol and scalars with T's)
    const VarLabel* daMergeFace_FCXLabel;
    const VarLabel* daMergeFace_FCYLabel;
    const VarLabel* daMergeFace_FCZLabel;
    // the part of each cell where the nodal particle solid volume fraction
    // exceeds 1/2 (FSPICE::computeSolidVolFracP), stored with the ICE matl
    const VarLabel* solidVolFracP_CCLabel;
    // 1 where all 8 nodes of the cell carry MPM mass (inside the solid)
    const VarLabel* solidInteriorP_CCLabel;
    const VarLabel* heldGas_CCLabel;           // the gases' vol_frac_CC at time n, frozen in PITCH's outer loop
    // t = 0 only: the particle volume each cell's particles give its 8 corner
    // nodes (FSPICE::initializeCutCellGas); corner (i,j,k) has index
    // L = 4i + 2j + k, entry (L/3, L%3)
    const VarLabel* initCornerVolume_CCLabel;
    const VarLabel* gasAperture_FCXLabel;   // FSPICE: gas fraction of each face's area (the particles' level set)
    const VarLabel* gasAperture_FCYLabel;
    const VarLabel* gasAperture_FCZLabel;
    const VarLabel* gasFaceCentroid_FCXLabel;   // FSPICE: centroid of each face's open part minus the face centre [m]
    const VarLabel* gasFaceCentroid_FCYLabel;   //  (Colella et al. 2006 eq. 19; 0 on fully open or covered faces)
    const VarLabel* gasFaceCentroid_FCZLabel;
    // FSPICE cut cells: the gas pressure on the cell's surface piece, at its centroid x_B (step A,
    // Colella et al. 2006 eq. 49; SPICE::accumulateMomentumSourceSinks, read by the energy task)
    const VarLabel* cutWallPress_CCLabel;
    // FSPICE step D1: each cell's advected change of mass, momentum, total
    // energy and sp_vol*mass (SPICE::advectAndAdvanceInTime), redistributed in
    // cut cells by SPICE::redistributeCutCells
    const VarLabel* cutDeltaMass_CCLabel;
    const VarLabel* cutDeltaMom_CCLabel;
    const VarLabel* cutDeltaEng_CCLabel;
    const VarLabel* cutDeltaSpVol_CCLabel;
    // FSPICE step D: the cut-cell classes of SPICE::computeCentralFluxes, so the
    // redistribution uses the same ones: the room at the end of the step, and
    // 2 = redistributed (cut, real gas, not closing), 1 = takes part as a
    // neighbour (real gas, not closing), 0.5 = being filled and 0.25 = closing
    // (both count in the flux part's neighbourhood average only), 0 = none of these
    const VarLabel* cutRoomNext_CCLabel;
    // FSPICE: the room of each cell at the end of the step as the surface's motion
    // predicts it (SPICE::predictCutRoom)
    const VarLabel* cutRoomEnd_CCLabel;
    // FSPICE: the particles' positions at the end of the step, before they change patch
    // (pX_preReloc as a Vector; FSPICE::computeSolidVolumeNext)
    const VarLabel* pXNextLabel;
    const VarLabel* cutRedistClass_CCLabel;
    // FSPICE: which faces of a cell are open to gas: 1, 2 the low and high x face, 4, 8 y, 16, 32 z, added up.
    // A cell value, because redistributeCutCells needs it deeper into the ghost layers than face data reach
    // (a periodic domain 4 cells wide)
    const VarLabel* cutOpenFaces_CCLabel;
    // FSPICE: a sliver (SPICE::computeCentralFluxes, passes) hands the gas that flows
    // into it on: the shares of its low (0,k) and high (1,k) neighbours, by the gas
    // volume that flows out through its open faces; (2,0) = 1 in a sliver
    const VarLabel* sliverOut_CCLabel;
    // FSPICE: the solid fraction at the END of the step, from the particles where
    // MPM has moved them (FSPICE::computeSolidVolFracNext) = the next step's
    // solidVolFracP_CC, and the nodal particle volume it is sampled from
    const VarLabel* solidVolFracNext_CCLabel;
    const VarLabel* solidVolumeNext_NCLabel;
    const VarLabel* cornerVolumeNext_CCLabel;
    // FSPICE: the part of a nearly closed cut cell's momentum and heat sources that
    // redistributeCutCells applies to it and its neighbours together (SPICE::sharedPart)
    const VarLabel* cutDeferredMom_CCLabel;
    const VarLabel* cutDeferredHeat_CCLabel;
    // FSPICE cut-cell surface geometry (FSPICE::computeSolidVolFracP), used by
    // the surface shear and heat (SPICE::interfaceShear, interfaceConduction):
    //   surfaceAreaN_CC   [m^2] area times unit normal (into the solid) of the
    //                     surface piece in the cell, -sum_f alpha_f A_f n_f;
    //                     zero in cells that hold no surface
    //   surfacePlane_CC   [m]   its plane n.(x - x_cell) = c (c stored)
    //   gasCentroid_CC    [m]   centroid of the cell's gas part, minus the cell centre
    //   solidCentroid_CC  [m]   centroid of the cell's solid part, minus the cell centre
    const VarLabel* surfaceAreaN_CCLabel;
    const VarLabel* surfacePlane_CCLabel;
    const VarLabel* gasCentroid_CCLabel;
    const VarLabel* solidCentroid_CCLabel;
    // FSPICE: the wall a gas cell in or next to a cut cell sees (SPICE::cutWallPlanes),
    // for the face values of CutWallFit.h:
    //   cutWallNormal_CC   unit normal into the solid; 0 where no surface is near
    //   cutWallPlane_CC    [m] the wall's plane n.(x - x_cell) = c (c stored)
    //   cutWallVel_CC, cutWallTemp_CC   the solid's velocity and temperature there
    const VarLabel* cutWallNormal_CCLabel;
    const VarLabel* cutWallPlane_CCLabel;
    const VarLabel* cutWallVel_CCLabel;
    const VarLabel* cutWallTemp_CCLabel;
    //   cutWallHeat_CC, cutWallSpVol_CC   the internal energy per mass and the specific
    //                      volume of c's gas at the wall's temperature (SPICE::cutWallGas)
    const VarLabel* cutWallHeat_CCLabel;
    const VarLabel* cutWallSpVol_CCLabel;
    // gas/solid interface diagnostics (FSPICE), stored with the ICE matl in
    // the gas cell of each interface pair; the wall flux over a wall area A
    // is the sum over the gas cells that share A, divided by A:
    //   interfaceHeatRate_CC   [W] heat the gas gives the solids
    //                          (<interfaceExchange> conduction)
    //   interfaceShearForce_CC [N] force the gas exerts on the solids
    //                          (<interfaceShear> model)
    const VarLabel* interfaceHeatRate_CCLabel;
    const VarLabel* interfaceShearForce_CCLabel;
    // viscous dissipation inside the gas [W per cell] (SPICE::viscousShearStress):
    // the work of the face viscous stresses minus the kinetic energy their
    // momentum source adds, so total energy is conserved
    const VarLabel* viscousHeat_CCLabel;

    //__________________________________
    //  PITCH outer loop
    //  *_adv0: the k=0 (main graph) advected conserved state, captured so
    //          a later outer iteration can read it from ParentNewDW without
    //          also modifying the same label in the sub-graph's own NewDW.
    //  pitchResidual: max(|drho|/rho, |dT|/T) over interior cells, used
    //          for the optional <outerTolerance> early exit.
    const VarLabel* mass_adv0Label;
    const VarLabel* mom_adv0Label;
    const VarLabel* eng_adv0Label;
    const VarLabel* sp_vol_adv0Label;
    const VarLabel* pitchResidualLabel;
  };

} // end namespace Uintah

#endif
