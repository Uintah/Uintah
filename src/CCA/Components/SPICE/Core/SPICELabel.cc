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


#include <Core/Grid/Variables/ParticleVariable.h>
#include <Core/Grid/Variables/NCVariable.h>
#include <CCA/Components/SPICE/Core/SPICELabel.h>

#include <Core/Grid/Variables/CCVariable.h>
#include <Core/Math/Matrix3.h>
#include <Core/Grid/Variables/SFCXVariable.h>
#include <Core/Grid/Variables/SFCYVariable.h>
#include <Core/Grid/Variables/SFCZVariable.h>
#include <Core/Grid/Variables/VarLabel.h>
#include <Core/Grid/Variables/VarTypes.h>

using namespace Uintah;

SPICELabel::SPICELabel()
{
  const TypeDescription* SFCX_double = SFCXVariable<double>::getTypeDescription();
  const TypeDescription* SFCY_double = SFCYVariable<double>::getTypeDescription();
  const TypeDescription* SFCZ_double = SFCZVariable<double>::getTypeDescription();
  const TypeDescription* CC_double   = CCVariable<double>::getTypeDescription();
  const TypeDescription* CC_Vector   = CCVariable<Vector>::getTypeDescription();
  const TypeDescription* SFCX_Vector = SFCXVariable<Vector>::getTypeDescription();
  const TypeDescription* SFCY_Vector = SFCYVariable<Vector>::getTypeDescription();
  const TypeDescription* SFCZ_Vector = SFCZVariable<Vector>::getTypeDescription();
  const TypeDescription* max_variable= max_vartype::getTypeDescription();

  //__________________________________
  //  CentralUpwind (Kurganov-Tadmor) face variables
  ktAlphaOwn_FCXLabel = VarLabel::create( "ktAlphaOwn_FCX", SFCX_double );
  ktAlphaOwn_FCYLabel = VarLabel::create( "ktAlphaOwn_FCY", SFCY_double );
  ktAlphaOwn_FCZLabel = VarLabel::create( "ktAlphaOwn_FCZ", SFCZ_double );
  ktaSf_FCXLabel = VarLabel::create( "ktaSf_FCX", SFCX_double );
  ktaSf_FCYLabel = VarLabel::create( "ktaSf_FCY", SFCY_double );
  ktaSf_FCZLabel = VarLabel::create( "ktaSf_FCZ", SFCZ_double );
  ktKappa_FCXLabel = VarLabel::create( "ktKappa_FCX", SFCX_double );
  ktKappa_FCYLabel = VarLabel::create( "ktKappa_FCY", SFCY_double );
  ktKappa_FCZLabel = VarLabel::create( "ktKappa_FCZ", SFCZ_double );
  ktPhiOwn_FCXLabel = VarLabel::create( "ktPhiOwn_FCX", SFCX_double );
  ktPhiOwn_FCYLabel = VarLabel::create( "ktPhiOwn_FCY", SFCY_double );
  ktPhiOwn_FCZLabel = VarLabel::create( "ktPhiOwn_FCZ", SFCZ_double );
  ktPhiNei_FCXLabel = VarLabel::create( "ktPhiNei_FCX", SFCX_double );
  ktPhiNei_FCYLabel = VarLabel::create( "ktPhiNei_FCY", SFCY_double );
  ktPhiNei_FCZLabel = VarLabel::create( "ktPhiNei_FCZ", SFCZ_double );
  ktUvol_FCXLabel = VarLabel::create( "ktUvol_FCX", SFCX_double );
  ktUvol_FCYLabel = VarLabel::create( "ktUvol_FCY", SFCY_double );
  ktUvol_FCZLabel = VarLabel::create( "ktUvol_FCZ", SFCZ_double );

  //__________________________________
  //  KT next to MPM solids (FSPICE)
  ktOpen_FCXLabel        = VarLabel::create( "ktOpen_FCX",        SFCX_double );
  ktOpen_FCYLabel        = VarLabel::create( "ktOpen_FCY",        SFCY_double );
  ktOpen_FCZLabel        = VarLabel::create( "ktOpen_FCZ",        SFCZ_double );

  volFlux_FCXLabel       = VarLabel::create( "volFlux_FCX",       SFCX_double );
  volFlux_FCYLabel       = VarLabel::create( "volFlux_FCY",       SFCY_double );
  volFlux_FCZLabel       = VarLabel::create( "volFlux_FCZ",       SFCZ_double );
  gasFaceFrac_FCXLabel   = VarLabel::create( "gasFaceFrac_FCX",   SFCX_double );
  gasFaceFrac_FCYLabel   = VarLabel::create( "gasFaceFrac_FCY",   SFCY_double );
  gasFaceFrac_FCZLabel   = VarLabel::create( "gasFaceFrac_FCZ",   SFCZ_double );
  daReconFace_FCXLabel   = VarLabel::create( "daReconFace_FCX",   SFCX_double );
  daReconFace_FCYLabel   = VarLabel::create( "daReconFace_FCY",   SFCY_double );
  daReconFace_FCZLabel   = VarLabel::create( "daReconFace_FCZ",   SFCZ_double );
  daMergeFace_FCXLabel   = VarLabel::create( "daMergeFace_FCX",   SFCX_double );
  daMergeFace_FCYLabel   = VarLabel::create( "daMergeFace_FCY",   SFCY_double );
  daMergeFace_FCZLabel   = VarLabel::create( "daMergeFace_FCZ",   SFCZ_double );
  solidVolFracP_CCLabel  = VarLabel::create( "solidVolFracP_CC",  CC_double );
  solidInteriorP_CCLabel = VarLabel::create( "solidInteriorP_CC", CC_double );
  heldGas_CCLabel        = VarLabel::create( "heldGas_CC",        CC_double );
  initCornerVolume_CCLabel = VarLabel::create( "initCornerVolume_CC", CCVariable<Matrix3>::getTypeDescription() );
  gasAperture_FCXLabel   = VarLabel::create( "gasAperture_FCX",   SFCX_double );
  gasAperture_FCYLabel   = VarLabel::create( "gasAperture_FCY",   SFCY_double );
  gasAperture_FCZLabel   = VarLabel::create( "gasAperture_FCZ",   SFCZ_double );
  gasFaceCentroid_FCXLabel = VarLabel::create( "gasFaceCentroid_FCX", SFCX_Vector );
  gasFaceCentroid_FCYLabel = VarLabel::create( "gasFaceCentroid_FCY", SFCY_Vector );
  gasFaceCentroid_FCZLabel = VarLabel::create( "gasFaceCentroid_FCZ", SFCZ_Vector );
  cutWallPress_CCLabel   = VarLabel::create( "cutWallPress_CC",   CC_double );
  cutDeltaMass_CCLabel   = VarLabel::create( "cutDeltaMass_CC",   CC_double );
  cutDeltaMom_CCLabel    = VarLabel::create( "cutDeltaMom_CC",    CC_Vector );
  cutDeltaEng_CCLabel    = VarLabel::create( "cutDeltaEng_CC",    CC_double );
  cutDeltaSpVol_CCLabel  = VarLabel::create( "cutDeltaSpVol_CC",  CC_double );
  cutRoomNext_CCLabel    = VarLabel::create( "cutRoomNext_CC",    CC_double );
  cutRoomEnd_CCLabel     = VarLabel::create( "cutRoomEnd_CC",     CC_double );
  pXNextLabel            = VarLabel::create( "p.xNext", ParticleVariable<Vector>::getTypeDescription() );
  cutRedistClass_CCLabel = VarLabel::create( "cutRedistClass_CC", CC_double );
  cutOpenFaces_CCLabel   = VarLabel::create( "cutOpenFaces_CC", CCVariable<int>::getTypeDescription() );
  sliverOut_CCLabel      = VarLabel::create( "sliverOut_CC", CCVariable<Matrix3>::getTypeDescription() );
  solidVolFracNext_CCLabel = VarLabel::create( "solidVolFracNext_CC", CC_double );
  solidVolumeNext_NCLabel  = VarLabel::create( "solidVolumeNext_NC",  NCVariable<double>::getTypeDescription() );
  cornerVolumeNext_CCLabel = VarLabel::create( "cornerVolumeNext_CC", CCVariable<Matrix3>::getTypeDescription() );
  cutDeferredMom_CCLabel  = VarLabel::create( "cutDeferredMom_CC",  CC_Vector );
  cutDeferredHeat_CCLabel = VarLabel::create( "cutDeferredHeat_CC", CC_double );
  surfaceAreaN_CCLabel   = VarLabel::create( "surfaceAreaN_CC",   CC_Vector );
  surfacePlane_CCLabel   = VarLabel::create( "surfacePlane_CC",   CC_double );
  gasCentroid_CCLabel    = VarLabel::create( "gasCentroid_CC",    CC_Vector );
  solidCentroid_CCLabel  = VarLabel::create( "solidCentroid_CC",  CC_Vector );
  cutWallNormal_CCLabel  = VarLabel::create( "cutWallNormal_CC", CC_Vector );
  cutWallPlane_CCLabel   = VarLabel::create( "cutWallPlane_CC",  CC_double );
  cutWallVel_CCLabel     = VarLabel::create( "cutWallVel_CC",    CC_Vector );
  cutWallTemp_CCLabel    = VarLabel::create( "cutWallTemp_CC",   CC_double );
  cutWallHeat_CCLabel    = VarLabel::create( "cutWallHeat_CC",   CC_double );
  cutWallSpVol_CCLabel   = VarLabel::create( "cutWallSpVol_CC",  CC_double );
  interfaceHeatRate_CCLabel   = VarLabel::create( "interfaceHeatRate_CC",   CC_double );
  interfaceShearForce_CCLabel = VarLabel::create( "interfaceShearForce_CC", CC_Vector );
  viscousHeat_CCLabel         = VarLabel::create( "viscousHeat_CC",         CC_double );

  //__________________________________
  //  PITCH outer loop
  mass_adv0Label      = VarLabel::create( "mass_adv0",      CC_double );
  mom_adv0Label       = VarLabel::create( "mom_adv0",       CC_Vector );
  eng_adv0Label       = VarLabel::create( "eng_adv0",       CC_double );
  sp_vol_adv0Label    = VarLabel::create( "sp_vol_adv0",    CC_double );
  pitchResidualLabel = VarLabel::create( "pitchResidual", max_variable );
}

SPICELabel::~SPICELabel()
{
  VarLabel::destroy( ktAlphaOwn_FCXLabel );
  VarLabel::destroy( ktAlphaOwn_FCYLabel );
  VarLabel::destroy( ktAlphaOwn_FCZLabel );
  VarLabel::destroy( ktaSf_FCXLabel );
  VarLabel::destroy( ktaSf_FCYLabel );
  VarLabel::destroy( ktaSf_FCZLabel );
  VarLabel::destroy( ktKappa_FCXLabel );
  VarLabel::destroy( ktKappa_FCYLabel );
  VarLabel::destroy( ktKappa_FCZLabel );
  VarLabel::destroy( ktPhiOwn_FCXLabel );
  VarLabel::destroy( ktPhiOwn_FCYLabel );
  VarLabel::destroy( ktPhiOwn_FCZLabel );
  VarLabel::destroy( ktPhiNei_FCXLabel );
  VarLabel::destroy( ktPhiNei_FCYLabel );
  VarLabel::destroy( ktPhiNei_FCZLabel );
  VarLabel::destroy( ktUvol_FCXLabel );
  VarLabel::destroy( ktUvol_FCYLabel );
  VarLabel::destroy( ktUvol_FCZLabel );

  VarLabel::destroy( ktOpen_FCXLabel );
  VarLabel::destroy( ktOpen_FCYLabel );
  VarLabel::destroy( ktOpen_FCZLabel );

  VarLabel::destroy( volFlux_FCXLabel );
  VarLabel::destroy( volFlux_FCYLabel );
  VarLabel::destroy( volFlux_FCZLabel );
  VarLabel::destroy( gasFaceFrac_FCXLabel );
  VarLabel::destroy( gasFaceFrac_FCYLabel );
  VarLabel::destroy( gasFaceFrac_FCZLabel );
  VarLabel::destroy( daReconFace_FCXLabel );
  VarLabel::destroy( daReconFace_FCYLabel );
  VarLabel::destroy( daReconFace_FCZLabel );
  VarLabel::destroy( daMergeFace_FCXLabel );
  VarLabel::destroy( daMergeFace_FCYLabel );
  VarLabel::destroy( daMergeFace_FCZLabel );
  VarLabel::destroy( solidVolFracP_CCLabel );
  VarLabel::destroy( solidInteriorP_CCLabel );
  VarLabel::destroy( heldGas_CCLabel );
  VarLabel::destroy( initCornerVolume_CCLabel );
  VarLabel::destroy( gasAperture_FCXLabel );
  VarLabel::destroy( gasFaceCentroid_FCXLabel );
  VarLabel::destroy( gasFaceCentroid_FCYLabel );
  VarLabel::destroy( gasFaceCentroid_FCZLabel );
  VarLabel::destroy( cutWallPress_CCLabel );
  VarLabel::destroy( cutDeltaMass_CCLabel );
  VarLabel::destroy( cutDeltaMom_CCLabel );
  VarLabel::destroy( cutDeltaEng_CCLabel );
  VarLabel::destroy( cutDeltaSpVol_CCLabel );
  VarLabel::destroy( cutRoomNext_CCLabel );
  VarLabel::destroy( cutRoomEnd_CCLabel );
  VarLabel::destroy( pXNextLabel );
  VarLabel::destroy( cutRedistClass_CCLabel );
  VarLabel::destroy( cutOpenFaces_CCLabel );
  VarLabel::destroy( sliverOut_CCLabel );
  VarLabel::destroy( solidVolFracNext_CCLabel );
  VarLabel::destroy( solidVolumeNext_NCLabel );
  VarLabel::destroy( cornerVolumeNext_CCLabel );
  VarLabel::destroy( cutDeferredMom_CCLabel );
  VarLabel::destroy( cutDeferredHeat_CCLabel );
  VarLabel::destroy( gasAperture_FCYLabel );
  VarLabel::destroy( gasAperture_FCZLabel );
  VarLabel::destroy( surfaceAreaN_CCLabel );
  VarLabel::destroy( surfacePlane_CCLabel );
  VarLabel::destroy( gasCentroid_CCLabel );
  VarLabel::destroy( solidCentroid_CCLabel );
  VarLabel::destroy( cutWallNormal_CCLabel );
  VarLabel::destroy( cutWallPlane_CCLabel );
  VarLabel::destroy( cutWallVel_CCLabel );
  VarLabel::destroy( cutWallTemp_CCLabel );
  VarLabel::destroy( cutWallHeat_CCLabel );
  VarLabel::destroy( cutWallSpVol_CCLabel );
  VarLabel::destroy( interfaceHeatRate_CCLabel );
  VarLabel::destroy( interfaceShearForce_CCLabel );
  VarLabel::destroy( viscousHeat_CCLabel );

  VarLabel::destroy( mass_adv0Label );
  VarLabel::destroy( mom_adv0Label );
  VarLabel::destroy( eng_adv0Label );
  VarLabel::destroy( sp_vol_adv0Label );
  VarLabel::destroy( pitchResidualLabel );
}
