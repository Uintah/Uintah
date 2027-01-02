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
  //  Labels owned by SPICE.  Variables shared with ICE are in ICELabel.
  class SPICELabel {
  public:
    SPICELabel();
    ~SPICELabel();

    //__________________________________
    //  Kurganov-Tadmor face variables
    const VarLabel* ktAlphaOwn_FCXLabel;    // own-side weight
    const VarLabel* ktAlphaOwn_FCYLabel;
    const VarLabel* ktAlphaOwn_FCZLabel;
    const VarLabel* ktaSf_FCXLabel;    // dissipation coefficient
    const VarLabel* ktaSf_FCYLabel;
    const VarLabel* ktaSf_FCZLabel;
    const VarLabel* ktKappa_FCXLabel;    // KT/upwind blending
    const VarLabel* ktKappa_FCYLabel;
    const VarLabel* ktKappa_FCZLabel;
    const VarLabel* ktPhiOwn_FCXLabel;    // own-side mass flux
    const VarLabel* ktPhiOwn_FCYLabel;
    const VarLabel* ktPhiOwn_FCZLabel;
    const VarLabel* ktPhiNei_FCXLabel;    // nei-side mass flux
    const VarLabel* ktPhiNei_FCYLabel;
    const VarLabel* ktPhiNei_FCZLabel;
    const VarLabel* ktUvol_FCXLabel;    // volumetric face velocity
    const VarLabel* ktUvol_FCYLabel;
    const VarLabel* ktUvol_FCZLabel;

    //__________________________________
    //  KT next to MPM solids (FSPICE)
    const VarLabel* ktOpen_FCXLabel;    // 1 between gas cells, 0 at a solid cell
    const VarLabel* ktOpen_FCYLabel;
    const VarLabel* ktOpen_FCZLabel;

    const VarLabel* volFlux_FCXLabel;   // mixture volume flux of the pressure equation
    const VarLabel* volFlux_FCYLabel;
    const VarLabel* volFlux_FCZLabel;
    // gas share of an interface face's volume flux, -1 on other faces
    const VarLabel* gasFaceFrac_FCXLabel;
    const VarLabel* gasFaceFrac_FCYLabel;
    const VarLabel* gasFaceFrac_FCZLabel;
    // 1: interface face that uses reconstructed values, 0: donor values
    const VarLabel* daReconFace_FCXLabel;
    const VarLabel* daReconFace_FCYLabel;
    const VarLabel* daReconFace_FCZLabel;
    // share of a small cut cell's open area toward its merging target.
    // > 0: the small cell is the face's low cell, < 0: the high cell
    const VarLabel* daMergeFace_FCXLabel;
    const VarLabel* daMergeFace_FCYLabel;
    const VarLabel* daMergeFace_FCZLabel;
    // solid fraction of each cell
    const VarLabel* solidVolFracP_CCLabel;
    // 1: all 8 nodes carry MPM mass
    const VarLabel* solidInteriorP_CCLabel;
    const VarLabel* heldGas_CCLabel;           // gas vol_frac_CC at time n, frozen in the outer loop
    // initialization only: particle volume on the 8 corner nodes.
    // Corner (i,j,k) is entry (L/3, L%3), L = 4i + 2j + k
    const VarLabel* initCornerVolume_CCLabel;
    const VarLabel* gasAperture_FCXLabel;   // open fraction of each face
    const VarLabel* gasAperture_FCYLabel;
    const VarLabel* gasAperture_FCZLabel;
    const VarLabel* gasFaceCentroid_FCXLabel;   // centroid of the face's open part minus the face centre [m]
    const VarLabel* gasFaceCentroid_FCYLabel;
    const VarLabel* gasFaceCentroid_FCZLabel;
    // gas pressure on the cell's surface piece
    const VarLabel* cutWallPress_CCLabel;
    // advected change of mass, momentum, total energy and sp_vol*mass
    const VarLabel* cutDeltaMass_CCLabel;
    const VarLabel* cutDeltaMom_CCLabel;
    const VarLabel* cutDeltaEng_CCLabel;
    const VarLabel* cutDeltaSpVol_CCLabel;
    // cut-cell classes: 2 redistributed, 1 neighbour, 0.5 being filled, 0.25 closing, 0 none
    const VarLabel* cutRoomNext_CCLabel;
    // room of each cell at the end of the step, predicted from the surface's motion
    const VarLabel* cutRoomEnd_CCLabel;
    // particle positions at the end of the step, before relocation
    const VarLabel* pXNextLabel;
    const VarLabel* cutRedistClass_CCLabel;
    // open faces of a cell, bit mask: 1,2 x-,x+  4,8 y-,y+  16,32 z-,z+
    const VarLabel* cutOpenFaces_CCLabel;
    // shares of a sliver's outflow to its low (0,k) and high (1,k) neighbours; (2,0) = 1 in a sliver
    const VarLabel* sliverOut_CCLabel;
    // solid fraction at the end of the step and the nodal volume it is sampled from
    const VarLabel* solidVolFracNext_CCLabel;
    const VarLabel* solidVolumeNext_NCLabel;
    const VarLabel* cornerVolumeNext_CCLabel;
    // momentum and heat sources left for redistributeCutCells
    const VarLabel* cutDeferredMom_CCLabel;
    const VarLabel* cutDeferredHeat_CCLabel;
    // cut-cell surface geometry:
    //   surfaceAreaN_CC    [m^2] area times unit normal (into the solid)
    //   surfacePlane_CC    [m]   plane constant c, n.(x - x_cell) = c
    //   gasCentroid_CC     [m]   minus the cell centre
    //   solidCentroid_CC   [m]   minus the cell centre
    const VarLabel* surfaceAreaN_CCLabel;
    const VarLabel* surfacePlane_CCLabel;
    const VarLabel* gasCentroid_CCLabel;
    const VarLabel* solidCentroid_CCLabel;
    // the wall seen by a gas cell in or next to a cut cell (CutWallFit.h):
    //   cutWallNormal_CC   unit normal into the solid, 0: no surface near
    //   cutWallPlane_CC    [m] plane constant
    //   cutWallVel_CC, cutWallTemp_CC   velocity and temperature of the solid
    const VarLabel* cutWallNormal_CCLabel;
    const VarLabel* cutWallPlane_CCLabel;
    const VarLabel* cutWallVel_CCLabel;
    const VarLabel* cutWallTemp_CCLabel;
    //   cutWallHeat_CC, cutWallSpVol_CC   specific internal energy and volume of the gas at the wall
    const VarLabel* cutWallHeat_CCLabel;
    const VarLabel* cutWallSpVol_CCLabel;
    // gas/solid interface diagnostics, in the gas cell of each pair:
    //   interfaceHeatRate_CC   [W] heat from the gas to the solids
    //   interfaceShearForce_CC [N] force of the gas on the solids
    const VarLabel* interfaceHeatRate_CCLabel;
    const VarLabel* interfaceShearForce_CCLabel;
    // viscous dissipation [W per cell]
    const VarLabel* viscousHeat_CCLabel;

    //__________________________________
    //  PITCH outer loop
    //  *_adv0: advected conserved state of the first iteration
    const VarLabel* mass_adv0Label;
    const VarLabel* mom_adv0Label;
    const VarLabel* eng_adv0Label;
    const VarLabel* sp_vol_adv0Label;
    const VarLabel* pitchResidualLabel;
  };

} // end namespace Uintah

#endif
