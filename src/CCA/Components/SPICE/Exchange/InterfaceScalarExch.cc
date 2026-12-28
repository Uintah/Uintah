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

//______________________________________________________________________
//  InterfaceScalarExch: ScalarExch plus the gas-solid interface options of
//  FSPICE (SPICE + MPM).  See InterfaceScalarExch.h.
//
//  The four exchange tasks below are copied from ScalarExch (Scalar.cc) and
//  modified; keep them diffable against the originals so ScalarExch fixes
//  can be ported.  Everything else is ScalarExch's.

#include <CCA/Components/SPICE/Exchange/InterfaceScalarExch.h>

#include <CCA/Components/Models/MultiMatlExchange/ExchangeCoefficients.h>
#include <CCA/Components/Models/FluidsBased/FluidsBasedModel.h>

#include <CCA/Components/ICE/Core/ICELabel.h>
#include <CCA/Components/ICE/BoundaryConditions/BoundaryCond.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <CCA/Components/MPM/Materials/MPMMaterial.h>
#include <CCA/Ports/Scheduler.h>
#include <Core/Grid/Level.h>
#include <Core/Grid/Material.h>
#include <Core/Grid/MaterialManager.h>
#include <Core/Grid/MaterialManagerP.h>
#include <Core/Grid/Task.h>
#include <Core/Grid/Variables/ComputeSet.h>
#include <Core/Grid/Variables/SFCXVariable.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/Grid/Variables/SFCYVariable.h>
#include <Core/Grid/Variables/SFCZVariable.h>
#include <Core/Grid/Variables/VarTypes.h>
#include <Core/Util/DebugStream.h>

#include <cmath>
#include <sstream>
#include <vector>

using Uintah::ICE_Tasks::TaskName;

#define MAX_MATLS 8   // as in Scalar.cc

using namespace Uintah;
using namespace ExchangeModels;
using namespace std;
extern DebugStream dbgExch;

//______________________________________________________________________
//
InterfaceScalarExch::InterfaceScalarExch( const ProblemSpecP     & prob_spec,
                                          const MaterialManagerP & materialManager,
                                          const bool               with_mpm )
  : ScalarExch( prob_spec, materialManager, with_mpm )
{
  d_ifExchCoeff = scinew ExchangeCoefficients();
}

InterfaceScalarExch::~InterfaceScalarExch()
{
  delete d_ifExchCoeff;
}

//______________________________________________________________________
//  ScalarExch reads the coefficients into its own (private) object; this
//  class reads the same <exchange_properties> into one it can use.
void InterfaceScalarExch::problemSetup( const ProblemSpecP & prob_spec )
{
  ScalarExch::problemSetup( prob_spec );

  //  the exchange works in arrays of this size (ScalarExch's too): one material more
  //  wrote past their end and the gas left the first step at 1e100 m/s
  if( d_numMatls > MAX_MATLS ){
    std::ostringstream msg;
    msg << "FSPICE: " << d_numMatls << " materials, the exchange model handles at most "
        << MAX_MATLS << " (gas and solids together).";
    throw ProblemSetupException( msg.str(), __FILE__, __LINE__ );
  }

  ProblemSpecP notUsed;
  d_ifExchCoeff->problemSetup( prob_spec, d_numMatls, notUsed );
}

//______________________________________________________________________
//  ScalarExch's face exchange, then on the faces at a solid:
//   1) the mixture lock is released toward real gas: a face with no cell that
//      holds the solid with only trace gas (lockWeight, header) takes the
//      unlocked face velocities (the ICE materials exchange among themselves,
//      the MPM materials keep theirs), blended by the larger lock weight of its
//      two cells;
//   2) the kinematic condition at the surface: where exactly one side holds the
//      solid with only trace gas, every material takes the solid's own face
//      velocity (before the exchange; theta-weighted over the MPM materials),
//      weighted by |lockWeight_L - lockWeight_R|.  The solid's value is the
//      pre-exchange one because the face lock would otherwise pull it toward
//      the gas's pressure-driven face velocity, a volume flux into the pure
//      solid cell.
//  A face between two cells with no solid is ScalarExch's.
//  (review.md item 5, weighting 2) by the face's closed part 1 - alpha_f, was
//  tried 2026-12-08 and reverted: at near-aligned walls (9.5 and 5.7 deg) it let
//  gas into 95%-solid cells at full speed through their partly open faces, which
//  over-compressed them (V1b n4: 4993 K at step 16).  Retried 2026-12-09 on top
//  of the redistribution (review.md D), only between cells with room >= 1/2: no
//  measurable gain at n8, and with B a late crash of the C6 wedge; dropped.)
void InterfaceScalarExch::addExch_VelFC( const ProcessorGroup * pg,
                                         const PatchSubset    * patches,
                                         const MaterialSubset * matls,
                                         DataWarehouse        * old_dw,
                                         DataWarehouse        * new_dw,
                                         customBC_globalVars  * BC_globalVars,
                                         const bool             recursion )
{
  ScalarExch::addExch_VelFC( pg, patches, matls, old_dw, new_dw, BC_globalVars, recursion );

  FastMatrix K( d_numMatls, d_numMatls ), junk( d_numMatls, d_numMatls );
  K.zero();
  d_ifExchCoeff->getConstantExchangeCoeff( K, junk );

  const Level* level = getLevel( patches );
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);
    DataWarehouse* pNewDW = recursion ? new_dw->getOtherDataWarehouse(Task::ParentNewDW) : new_dw;
    DataWarehouse* pOldDW = recursion ? new_dw->getOtherDataWarehouse(Task::ParentOldDW) : old_dw;

    delt_vartype delT;
    pOldDW->get( delT, Ilb->delTLabel, level );

    std::vector< constCCVariable<double> > vol_frac(d_numMatls);
    std::vector< constCCVariable<double> > sp_vol(d_numMatls);
    std::vector< constSFCXVariable<double> > uvel0(d_numMatls);
    std::vector< constSFCYVariable<double> > vvel0(d_numMatls);
    std::vector< constSFCZVariable<double> > wvel0(d_numMatls);
    std::vector< SFCXVariable<double> > uvel(d_numMatls);
    std::vector< SFCYVariable<double> > vvel(d_numMatls);
    std::vector< SFCZVariable<double> > wvel(d_numMatls);
    std::vector<bool> isMPM(d_numMatls, false);
    std::vector<int>  iceM;                       // the ICE materials, in matl order
    for (int m = 0; m < d_numMatls; m++) {
      Material* matl = d_matlManager->getMaterial( m );
      const int indx = matl->getDWIndex();
      isMPM[m] = ( dynamic_cast<MPMMaterial*>( matl ) != nullptr );
      if( !isMPM[m] ){
        iceM.push_back( m );
      }
      pNewDW->get( vol_frac[m], Ilb->vol_frac_CCLabel, indx, patch, Ghost::AroundCells, 1 );
      pNewDW->get( sp_vol[m],   Ilb->sp_vol_CCLabel,   indx, patch, Ghost::AroundCells, 1 );
      new_dw->get( uvel0[m], Ilb->uvel_FCLabel, indx, patch, Ghost::AroundFacesX, 1 );
      new_dw->get( vvel0[m], Ilb->vvel_FCLabel, indx, patch, Ghost::AroundFacesY, 1 );
      new_dw->get( wvel0[m], Ilb->wvel_FCLabel, indx, patch, Ghost::AroundFacesZ, 1 );
      new_dw->getModifiable( uvel[m], Ilb->uvel_FCMELabel, indx, patch );
      new_dw->getModifiable( vvel[m], Ilb->vvel_FCMELabel, indx, patch );
      new_dw->getModifiable( wvel[m], Ilb->wvel_FCMELabel, indx, patch );
    }
    const int nICE = (int)iceM.size();

    IntVector loI, hiI;
    patch->getLevel()->findInteriorCellIndexRange( loI, hiI );
    const IntVector periodic = patch->getLevel()->getPeriodicBoundaries();
    auto interior = [&]( const IntVector & c ) -> bool {
      for( int k = 0; k < 3; k++ ){
        if( periodic[k] == 0 && ( c[k] < loI[k] || c[k] >= hiI[k] ) ){
          return false;
        }
      }
      return true;
    };
    auto solidFrac = [&]( const IntVector & c ) -> double {
      double f = 0.0;
      for (int m = 0; m < d_numMatls; m++) {
        if( isMPM[m] ){
          f += vol_frac[m][c];
        }
      }
      return f;
    };
    auto lockW = [&]( const IntVector & c ) -> double {
      double fg = 0.0;
      for (int m = 0; m < d_numMatls; m++) {
        if( !isMPM[m] ){
          fg += vol_frac[m][c];
        }
      }
      return lockWeight( fg, solidFrac( c ) );
    };

    //  the unlocked face velocities: ScalarExch::vel_FC_exchange among the ICE
    //  materials only; the MPM materials keep their face velocities
    auto freeFaceVel = [&]( const IntVector & L, const IntVector & R, const auto & vel0, double * out ){
      for (int m = 0; m < d_numMatls; m++) {
        out[m] = vel0[m][R];
      }
      if( nICE < 2 ){
        return;
      }
      FastMatrix a( nICE, nICE );
      double b[MAX_MATLS], bSpVol[MAX_MATLS], tmp[MAX_MATLS], vel[MAX_MATLS];
      for( int i = 0; i < nICE; i++ ){
        const int m = iceM[i];
        bSpVol[i] = 2.0*( sp_vol[m][L]*sp_vol[m][R] )/( sp_vol[m][L] + sp_vol[m][R] );
        tmp[i]    = -0.5*delT*( vol_frac[m][L] + vol_frac[m][R] );
        vel[i]    = vel0[m][R];
      }
      for( int i = 0; i < nICE; i++ ){
        double betasum = 1.0;
        double bsum    = 0.0;
        for( int j = 0; j < nICE; j++ ){
          const double bb = bSpVol[i]*tmp[j]*K( iceM[j], iceM[i] );
          a(i,j)   = bb;
          betasum -= bb;
          bsum    -= bb*( vel[j] - vel[i] );
        }
        a(i,i) = betasum;
        b[i]   = bsum;
      }
      a.destructiveSolve( b );
      for( int i = 0; i < nICE; i++ ){
        out[ iceM[i] ] = vel[i] + b[i];
      }
    };

    auto solidFaces = [&]( CellIterator iter, const IntVector & adj, const auto & vel0, auto & vel ){
      for( ; !iter.done(); iter++ ){
        const IntVector R = *iter;
        const IntVector L = R + adj;
        if( !interior( L ) || !interior( R ) ){
          continue;
        }
        const double sL = solidFrac( L );
        const double sR = solidFrac( R );
        if( !( sL > solidTiny || sR > solidTiny ) ){
          continue;                                  // no solid at this face
        }
        const double wL = lockW( L );
        const double wR = lockW( R );

        //  1) mixture lock released toward real gas
        const double w = std::max( wL, wR );
        if( w < 1.0 ){
          double vFree[MAX_MATLS];
          freeFaceVel( L, R, vel0, vFree );
          for (int m = 0; m < d_numMatls; m++) {
            vel[m][R] = w*vel[m][R] + ( 1.0 - w )*vFree[m];
          }
        }

        //  2) the kinematic condition at the surface
        const double k = std::fabs( wL - wR );
        if( !( k > 0.0 ) ){
          continue;
        }
        double num = 0.0, den = 0.0;
        for (int m = 0; m < d_numMatls; m++) {
          if( isMPM[m] ){
            const double wm = vol_frac[m][L] + vol_frac[m][R];
            num += wm*vel0[m][R];
            den += wm;
          }
        }
        if( !( den > 0.0 ) ){
          continue;
        }
        const double uSolid = num/den;
        for (int m = 0; m < d_numMatls; m++) {
          vel[m][R] = k*uSolid + ( 1.0 - k )*vel[m][R];
        }
      }
    };
    solidFaces( patch->getSFCXIterator(), IntVector(-1, 0, 0), uvel0, uvel );
    solidFaces( patch->getSFCYIterator(), IntVector( 0,-1, 0), vvel0, vvel );
    solidFaces( patch->getSFCZIterator(), IntVector( 0, 0,-1), wvel0, wvel );
  }
}

//______________________________________________________________________
//  ScalarExch::addExch_Vel_Temp_CC with the per-mass factor v_ex (header).
//  Copied from ScalarExch::addExch_Vel_Temp_CC; keep it diffable.
void InterfaceScalarExch::addExch_Vel_Temp_CC( const ProcessorGroup * pg,
                                      const PatchSubset    * patches,
                                      const MaterialSubset * matls,
                                      DataWarehouse        * old_dw,
                                      DataWarehouse        * new_dw,
                                      customBC_globalVars  * BC_globalVars)
{
  timeStep_vartype timeStep;
  old_dw->get(timeStep, Ilb->timeStepLabel);
  bool isNotInitialTimeStep = (timeStep > 0);


  const Level* level = getLevel(patches);
  for(int p=0;p<patches->size();p++){
    const Patch* patch = patches->get(p);

    printTask(patches, patch, dbgExch, "Doing ScalarExch::addExch_Vel_Temp_CC" );

    int numMPMMatls = d_matlManager->getNumMatls( "MPM" );
    int numICEMatls = d_matlManager->getNumMatls( "ICE" );
    int numALLMatls = numMPMMatls + numICEMatls;
    Ghost::GhostType  gn = Ghost::None;

    delt_vartype delT;
    old_dw->get(delT, Ilb->delTLabel, level);
    //Vector zero(0.,0.,0.);

    // Create arrays for the grid data
    std::vector<CCVariable<double> > cv(numALLMatls);
    std::vector<CCVariable<double> > Temp_CC(numALLMatls);
    std::vector<constCCVariable<double> > gamma(numALLMatls);
    std::vector<constCCVariable<double> > vol_frac_CC(numALLMatls);
    std::vector<constCCVariable<double> > sp_vol_CC(numALLMatls);
    std::vector<constCCVariable<Vector> > mom_L(numALLMatls);
    std::vector<constCCVariable<double> > int_eng_L(numALLMatls);

    // Create variables for the results
    std::vector<CCVariable<Vector> > mom_L_ME(numALLMatls);
    std::vector<CCVariable<Vector> > vel_CC(numALLMatls);
    std::vector<CCVariable<double> > int_eng_L_ME(numALLMatls);
    std::vector<CCVariable<double> > Tdot(numALLMatls);
    std::vector<constCCVariable<double> > mass_L(numALLMatls);
    std::vector<constCCVariable<double> > old_temp(numALLMatls);

    double b[MAX_MATLS];
    Vector bb[MAX_MATLS];
    vector<double> sp_vol(numALLMatls);

    std::vector<FluidsBasedModel*> eosOwner(numALLMatls, nullptr);
    std::vector<int>               dwIndx(numALLMatls, -9);

    double tmp;
    FastMatrix beta(numALLMatls, numALLMatls);
    FastMatrix acopy(numALLMatls, numALLMatls);
    FastMatrix K(numALLMatls, numALLMatls);
    FastMatrix H(numALLMatls, numALLMatls);
    FastMatrix a(numALLMatls, numALLMatls);

    beta.zero();
    acopy.zero();
    K.zero();
    H.zero();
    a.zero();

    d_ifExchCoeff->getConstantExchangeCoeff( K, H);

    for (int m = 0; m < numALLMatls; m++) {
      Material* matl = d_matlManager->getMaterial( m );
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>(matl);
      MPMMaterial* mpm_matl = dynamic_cast<MPMMaterial*>(matl);
      int indx = matl->getDWIndex();
      new_dw->allocateTemporary(cv[m], patch);

      dwIndx[m]   = indx;
      eosOwner[m] = caloricEOSOwner( indx );

      if(mpm_matl){                 // M P M
        CCVariable<double> oldTemp;
        new_dw->getCopy(oldTemp,          Ilb->temp_CCLabel,indx,patch,gn,0);
        new_dw->getModifiable(vel_CC[m],  Ilb->vel_CCLabel, indx,patch);
        new_dw->getModifiable(Temp_CC[m], Ilb->temp_CCLabel,indx,patch);
        old_temp[m] = oldTemp;
        cv[m].initialize(mpm_matl->getSpecificHeat());
      }
      if(ice_matl){                 // I C E
        constCCVariable<double> cv_ice;
        old_dw->get(old_temp[m],   Ilb->temp_CCLabel,      indx, patch,gn,0);
        new_dw->get(cv_ice,        Ilb->specific_heatLabel,indx, patch,gn,0);
        new_dw->get(gamma[m],      Ilb->gammaLabel,        indx, patch,gn,0);

        new_dw->allocateTemporary(vel_CC[m],  patch);
        new_dw->allocateTemporary(Temp_CC[m], patch);
        cv[m].copyData(cv_ice);
      }                             // A L L  M A T L S

      new_dw->get(mass_L[m],        Ilb->mass_L_CCLabel,   indx, patch,gn, 0);
      new_dw->get(sp_vol_CC[m],     Ilb->sp_vol_CCLabel,   indx, patch,gn, 0);
      new_dw->get(mom_L[m],         Ilb->mom_L_CCLabel,    indx, patch,gn, 0);
      new_dw->get(int_eng_L[m],     Ilb->int_eng_L_CCLabel,indx, patch,gn, 0);
      new_dw->get(vol_frac_CC[m],   Ilb->vol_frac_CCLabel, indx, patch,gn, 0);

      new_dw->allocateAndPut(Tdot[m],        Ilb->Tdot_CCLabel,    indx,patch);
      new_dw->allocateAndPut(mom_L_ME[m],    Ilb->mom_L_ME_CCLabel,indx,patch);
      new_dw->allocateAndPut(int_eng_L_ME[m],Ilb->eng_L_ME_CCLabel,indx,patch);
    }

    //__________________________________
    //  InterfaceScalarExch: each material's exchange specific volume (see the
    //  header), v_ex = theta V/M for MPM materials, sp_vol for ICE materials
    const Vector dxCell  = patch->dCell();
    const double cellVol = dxCell.x()*dxCell.y()*dxCell.z();
    std::vector<CCVariable<double> > spVolEx(numALLMatls);
    for (int m = 0; m < numALLMatls; m++) {
      new_dw->allocateTemporary( spVolEx[m], patch );
      const bool isMPM = ( dynamic_cast<MPMMaterial*>( d_matlManager->getMaterial( m ) ) != nullptr );
      for(CellIterator iter = patch->getExtraCellIterator(); !iter.done();iter++){
        const IntVector c = *iter;
        if( isMPM ){
          spVolEx[m][c] = ( mass_L[m][c] > 0.0 ) ? vol_frac_CC[m][c]*cellVol/mass_L[m][c] : 0.0;
        } else {
          spVolEx[m][c] = sp_vol_CC[m][c];
        }
      }
    }

    // Convert momenta to velocities and internal energy to Temp
    for (int m = 0; m < numALLMatls; m++) {
      if( eosOwner[m] ){    // carrier is e_s(T,Y): model inverts it
        CCVariable<double> es_spec;
        new_dw->allocateTemporary(es_spec, patch);

        for(CellIterator iter = patch->getExtraCellIterator(); !iter.done();iter++){
          IntVector c = *iter;
          es_spec[c]   = int_eng_L[m][c]/mass_L[m][c];
          vel_CC[m][c] = mom_L[m][c]/mass_L[m][c];
        }

        eosOwner[m]->computeTempFromSensibleEnergy( Temp_CC[m], es_spec,
                              patch->getExtraCellIterator(), patch, new_dw,
                              FluidsBasedModel::YForm::Lagrangian, dwIndx[m] );
      }
      else {                // carrier is cv*T
        for(CellIterator iter = patch->getExtraCellIterator(); !iter.done();iter++){
          IntVector c = *iter;
          Temp_CC[m][c] = int_eng_L[m][c]/(mass_L[m][c]*cv[m][c]);
          vel_CC[m][c]  = mom_L[m][c]/mass_L[m][c];
        }
      }
    }

    //__________________________________
    //  gas-solid coupling only where the solid holds trace gas (lockWeight)
    std::vector<bool> isMPMc( numALLMatls, false );
    for(int m = 0; m < numALLMatls; m++) {
      isMPMc[m] = ( dynamic_cast<MPMMaterial*>( d_matlManager->getMaterial( m ) ) != nullptr );
    }
    FastMatrix Kc( numALLMatls, numALLMatls );
    FastMatrix Hc( numALLMatls, numALLMatls );
    auto scaleGasSolid = [&]( const FastMatrix & X, FastMatrix & Xc, const double w ){
      for(int m = 0; m < numALLMatls; m++) {
        for(int n = 0; n < numALLMatls; n++) {
          Xc(m,n) = ( isMPMc[m] != isMPMc[n] ) ? w*X(m,n) : X(m,n);
        }
      }
    };

    //__________________________________
    //
    for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
      IntVector c = *iter;

      double gasFrac = 0.0, solidFrac = 0.0;
      for(int m = 0; m < numALLMatls; m++) {
        if( isMPMc[m] ){
          solidFrac += vol_frac_CC[m][c];
        } else {
          gasFrac   += vol_frac_CC[m][c];
        }
      }
      const double wLock = lockWeight( gasFrac, solidFrac );

      //---------- M O M E N T U M   E X C H A N G E
      //   Form BETA matrix (a), off diagonal terms

      if(d_ifExchCoeff->d_momExchCoeffModel == ExchangeCoefficients::linearVariation){
        d_ifExchCoeff->getVariableExchangeCoeff( K, c, mass_L);
      }
      scaleGasSolid( K, Kc, wLock );

      for(int m = 0; m < numALLMatls; m++)  {
        tmp = delT*spVolEx[m][c];
        for(int n = 0; n < numALLMatls; n++) {
          beta(m,n) = vol_frac_CC[n][c]  * Kc(n,m) * tmp;
          a(m,n) = -beta(m,n);
        }
      }
      //   Form matrix (a) diagonal terms
      for(int m = 0; m < numALLMatls; m++) {
        a(m,m) = 1.0;
        for(int n = 0; n < numALLMatls; n++) {
          a(m,m) +=  beta(m,n);
        }
      }

      for(int m = 0; m < numALLMatls; m++) {
        Vector sum(0,0,0);
        const Vector& vel_m = vel_CC[m][c];
        for(int n = 0; n < numALLMatls; n++) {
          sum += beta(m,n) *(vel_CC[n][c] - vel_m);
        }
        bb[m] = sum;
      }

      a.destructiveSolve(bb);

      for(int m = 0; m < numALLMatls; m++) {
        vel_CC[m][c] += bb[m];
      }

      //---------- E N E R G Y   E X C H A N G E
      if(d_ifExchCoeff->d_heatExchCoeffModel == ExchangeCoefficients::linearVariation){
        d_ifExchCoeff->getVariableExchangeCoeff( H, c, mass_L);
      }
      scaleGasSolid( H, Hc, wLock );

      for(int m = 0; m < numALLMatls; m++) {
        tmp = delT*spVolEx[m][c] / cv[m][c];
        for(int n = 0; n < numALLMatls; n++)  {
          beta(m,n) = vol_frac_CC[n][c] * Hc(n,m)*tmp;
          a(m,n) = -beta(m,n);
        }
      }

      //   Form matrix (a) diagonal terms
      for(int m = 0; m < numALLMatls; m++) {
        a(m,m) = 1.;
        for(int n = 0; n < numALLMatls; n++)   {
          a(m,m) +=  beta(m,n);
        }
      }
      // -  F O R M   R H S   (b)
      for(int m = 0; m < numALLMatls; m++)  {
        b[m] = 0.0;

       for(int n = 0; n < numALLMatls; n++) {
         b[m] += beta(m,n) * (Temp_CC[n][c] - Temp_CC[m][c]);
        }
      }

      //     S O L V E, Add exchange contribution to orig value
      a.destructiveSolve(b);

      for(int m = 0; m < numALLMatls; m++) {
        Temp_CC[m][c] = Temp_CC[m][c] + b[m];
      }
    } // end CellIterator loop

    //__________________________________
    //   C O N V E C T I V E   H E A T   T R A N S F E R
    if(d_ifExchCoeff->convective()){
      //  Loop over matls
      //    if (mpm_matl)
      //      Loop over cells
      //        find surface and surface normals
      //        choose adjacent cell
      //        find mass weighted average temp in adjacent cell (T_ave)
      //        compute a heat transfer to the container h(T-T_ave)
      //        compute Temp_CC = Temp_CC + h_trans/(mass*cv)
      //      end loop over cells
      //    endif (mpm_matl)
      //  endloop over matls
      FastMatrix cet(2,2), ac(2,2);
      double RHSc[2];
      cet.zero();
      int gm = d_ifExchCoeff->conv_fluid_matlindex();  // gas matl from which to get heat
      int sm = d_ifExchCoeff->conv_solid_matlindex();  // solid matl that heat goes to

      Ghost::GhostType  gn = Ghost::None;
      constNCVariable< int > isSurfaceCell;
      new_dw->get( isSurfaceCell, d_isSurfaceCellLabel, 0, patch, gn,0 );

      Vector dx    = patch->dCell();
      double dxLen = dx.length();

      const Level* level=patch->getLevel();

      for (int m = 0; m < numALLMatls; m++)  {

        Material* matl = d_matlManager->getMaterial( m );
        MPMMaterial* mpm_matl = dynamic_cast<MPMMaterial*>(matl);
        int dwindex = matl->getDWIndex();

        if(mpm_matl && dwindex==sm){

          constCCVariable<Vector> surfaceNorm;
          new_dw->get(surfaceNorm, d_surfaceNormLabel, dwindex,patch, gn, 0);

          for(CellIterator iter = patch->getCellIterator(); !iter.done();iter++){
            IntVector c = *iter;

            // surface
            if ( isSurfaceCell[c]){

              Point this_cell_pos = level->getCellPosition(c);
              Point adja_cell_pos = this_cell_pos + .6 * dxLen * surfaceNorm[c];

              IntVector q;
              if(patch->findCell(adja_cell_pos, q)){

                cet(0,0) = 0.;
                cet(0,1) = delT * vol_frac_CC[gm][q] * H(sm,gm) * spVolEx[sm][c]/cv[sm][c];
                cet(1,0) = delT * vol_frac_CC[sm][c] * H(gm,sm) * spVolEx[gm][q]/cv[gm][q];
                cet(1,1) = 0.;

                ac(0,1) = -cet(0,1);
                ac(1,0) = -cet(1,0);

                //   Form matrix (a) diagonal terms
                for(int m = 0; m < 2; m++) {
                  ac(m,m) = 1.;
                  for(int n = 0; n < 2; n++)   {
                    ac(m,m) +=  cet(m,n);
                  }
                }

                RHSc[0] = cet(0,1)*(Temp_CC[gm][q] - Temp_CC[sm][c]);
                RHSc[1] = cet(1,0)*(Temp_CC[sm][c] - Temp_CC[gm][q]);

                ac.destructiveSolve(RHSc);

                Temp_CC[sm][c] += RHSc[0];
                Temp_CC[gm][q] += RHSc[1];
              }
            }  // if a surface cell
          }  // cellIterator
        } // if mpm_matl
      } // for ALL matls
    } // convective heat transfer

    //__________________________________
    //
    if( needsXchangeVars( BC_globalVars ) ){

      std::vector<CCVariable<double> > temp_CC_Xchange(numALLMatls);
      std::vector<CCVariable<Vector> > vel_CC_Xchange(numALLMatls);

      for (int m = 0; m < numALLMatls; m++) {
        Material* matl = d_matlManager->getMaterial(m);
        int indx = matl->getDWIndex();

        new_dw->allocateAndPut(temp_CC_Xchange[m],Ilb->temp_CC_XchangeLabel,indx,patch);
        new_dw->allocateAndPut(vel_CC_Xchange[m], Ilb->vel_CC_XchangeLabel, indx,patch);
        vel_CC_Xchange[m].copy(vel_CC[m]);
        temp_CC_Xchange[m].copy(Temp_CC[m]);
      }
    }

    //__________________________________
    //  Set boundary conditions
    for (int m = 0; m < numALLMatls; m++)  {
      Material* matl = d_matlManager->getMaterial( m );
      int indx = matl->getDWIndex();

      customBC_localVars* BC_localVars   = scinew customBC_localVars();
      preprocess_CustomBCs(TaskName::CC_Exchange, old_dw, new_dw, Ilb, patch, indx, BC_globalVars, BC_localVars);

      setBC(vel_CC[m], "Velocity",   patch, d_matlManager, indx, new_dw,
                                                        BC_globalVars, BC_localVars, isNotInitialTimeStep);
      setBC(Temp_CC[m],"Temperature",gamma[m], cv[m], patch, d_matlManager,
                                         indx, new_dw,  BC_globalVars, BC_localVars, isNotInitialTimeStep);
#if SET_CFI_BC
//      set_CFI_BC<Vector>(vel_CC[m],  patch);
//      set_CFI_BC<double>(Temp_CC[m], patch);
#endif
      delete_CustomBCs( BC_globalVars, BC_localVars );
    }

    //__________________________________
    // Convert vars. primitive-> flux
    for (int m = 0; m < numALLMatls; m++) {
      if( eosOwner[m] ){    // carrier is e_s(T,Y)
        CCVariable<double> es_new;
        new_dw->allocateTemporary(es_new, patch);

        eosOwner[m]->computeSensibleEnergy( es_new, Temp_CC[m],
                              patch->getExtraCellIterator(), patch, new_dw,
                              FluidsBasedModel::YForm::Lagrangian, dwIndx[m] );

        for(CellIterator iter = patch->getExtraCellIterator(); !iter.done();iter++){
          IntVector c = *iter;
          int_eng_L_ME[m][c] = es_new[c]    * mass_L[m][c];
          mom_L_ME[m][c]     = vel_CC[m][c] * mass_L[m][c];
          Tdot[m][c]         = (Temp_CC[m][c] - old_temp[m][c])/delT;
        }
      }
      else {                // carrier is cv*T
        for(CellIterator iter = patch->getExtraCellIterator(); !iter.done();iter++){
          IntVector c = *iter;
          int_eng_L_ME[m][c] = Temp_CC[m][c]*cv[m][c] * mass_L[m][c];
          mom_L_ME[m][c]     = vel_CC[m][c]           * mass_L[m][c];
          Tdot[m][c]         = (Temp_CC[m][c] - old_temp[m][c])/delT;
        }
      }
    }
  } //patches
}
