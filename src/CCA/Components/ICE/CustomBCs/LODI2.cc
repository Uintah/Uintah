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

#include <CCA/Components/ICE/CustomBCs/LODI2.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <CCA/Components/ICE/EOS/EquationOfState.h>
#include <CCA/Components/MPM/Materials/MPMMaterial.h>
#include <CCA/Components/MPM/Materials/ConstitutiveModel/ConstitutiveModel.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/Grid/BoundaryConditions/BCData.h>
#include <Core/Grid/BoundaryConditions/BCDataArray.h>
#include <Core/Grid/BoundaryConditions/BCGeomBase.h>
#include <Core/Grid/Grid.h>
#include <Core/Grid/MaterialManager.h>
#include <Core/Grid/Variables/CellIterator.h>
#include <Core/Grid/Variables/VarTypes.h>
#include <Core/Math/MiscMath.h>
#include <Core/Parallel/Parallel.h>
#include <Core/Util/DebugStream.h>
#include <Core/Math/MiscMath.h>
#include <typeinfo>

#define d_SMALL_NUM 1e-100

// Boundary cells whose LODI-material vol_frac is below this (e.g. the trace
// gas inside an MPM solid in MPMICE) get a zero-gradient BC instead of the
// characteristic one.  The characteristic relations divide by rho_CC and by
// the normal velocity, both ~0 there, and blow up.  Single-material ICE has
// vol_frac = 1 everywhere, so it never takes this branch.
#define d_MIN_VOL_FRAC 1e-3

//#define DELT_METHOD
#undef DELT_METHOD

using namespace std;
using namespace Uintah;
namespace Uintah {
//__________________________________
//  To turn on couts
//  setenv SCI_DEBUG "LODI_DOING_COUT:+, LODI_DBG_COUT:+"
static DebugStream cout_doing("ICE_BC_CC", false);
static DebugStream cout_dbg("LODI_DBG_COUT", false);

// name of a LODI region whose <Face> has no name attribute: the default
// BCGeomBase::getBCName() returns, so setup and run time agree
static const string unknownRegion = "NotSet";

/* ______________________________________________________________________
 Function~  faceNameToType--
 Purpose~   convert a Face side="..." attribute ("x-", "x+", ...) to the
            matching Patch::FaceType, same mapping used below for LodiFaces.
 ______________________________________________________________________  */
static Patch::FaceType faceNameToType(const string& faceName)
{
  if (faceName == "x-") {
    return Patch::xminus;
  }
  if (faceName == "x+") {
    return Patch::xplus;
  }
  if (faceName == "y-") {
    return Patch::yminus;
  }
  if (faceName == "y+") {
    return Patch::yplus;
  }
  if (faceName == "z-") {
    return Patch::zminus;
  }
  if (faceName == "z+") {
    return Patch::zplus;
  }
  string warn="ERROR:\n Inputs:LODI Boundary Conditions: invalid face attribute '" + faceName + "'";
  throw ProblemSetupException(warn, __FILE__, __LINE__);
}

/* ______________________________________________________________________
 Function~  faceAttributeToType--
 Purpose~   return the Patch::FaceType of a <Face> block from whichever
            geometry attribute it carries: side, circle, rectangle,
            annulus or ellipse (see BoundCondReader.cc).
 ______________________________________________________________________  */
static Patch::FaceType faceAttributeToType( map<string,string>& faceAttr )
{
  const char* geomTypes[] = { "side", "circle", "rectangle", "annulus", "ellipse" };
  const int nGeomTypes = 5;

  for ( int i = 0; i < nGeomTypes; i++ ) {
    map<string,string>::const_iterator itr = faceAttr.find( geomTypes[i] );
    if ( itr != faceAttr.end() ) {  // first geometry attribute found gives the face
      return faceNameToType( itr->second );
    }
  }

  string warn = "ERROR:\n Inputs:LODI Boundary Conditions: a <Face> using LODI has none of the "
                "attributes side, circle, rectangle, annulus or ellipse";
  throw ProblemSetupException(warn, __FILE__, __LINE__);
}

/* ______________________________________________________________________
 Function~  readLodiFaceVar--
 Purpose~   read a <LODI> child tag that may appear
              - once with no attribute:  sets the global default,
              - with a "face" attribute (e.g. face="x+"): overrides that face,
              - with a "name" attribute (e.g. name="inletA"): overrides the
                LODI <Face ... name="inletA"> region only.
            Used for press_infinity/vel_infinity/rho_infinity, which only
            differ by value type (double vs. Vector) and whether a default
            is allowed.

            faceSet/faceValue must each point to Patch::numFaces entries;
            the caller is responsible for initializing faceSet[*] = false
            before the first call.

            defaultValue == nullptr: no default is allowed; every tag must
            carry a face or a name attribute (vel_infinity, rho_infinity).
            Returns whether a default was found.
 ______________________________________________________________________  */
template<class T>
static bool readLodiFaceVar(const ProblemSpecP& lodi_ps,
                            const string& tagName,
                            T* defaultValue,
                            bool faceSet[],
                            T faceValue[],
                            map<string,T>& regionValue)
{
  bool foundDefault = false;

  for( ProblemSpecP ps = lodi_ps->findBlock( tagName ); ps != nullptr; ps = ps->findNextBlock( tagName ) ) {
    map<string,string> attr;
    ps->getAttributes( attr );

    T value;
    ps->get( value );

    // a tag applies to either a face or a region, never both
    if ( attr.count( "face" ) == 1 && attr.count( "name" ) == 1 ) {
      string warn = "ERROR:\n Inputs:LODI Boundary Conditions: <" + tagName + "> may carry a 'face' or a 'name' "
                  + "attribute, not both (face=\"" + attr["face"] + "\" name=\"" + attr["name"] + "\")";
      throw ProblemSetupException(warn, __FILE__, __LINE__);
    }

    // name="inletA": overrides the LODI <Face ... name="inletA"> region only
    if ( attr.count( "name" ) == 1 ) {
      string name = attr["name"];

      if ( regionValue.count( name ) != 0 ) {        // each region may be set once
        string warn = "ERROR:\n Inputs:LODI Boundary Conditions: <" + tagName + " name=\"" + name
                    + "\"> is specified more than once";
        throw ProblemSetupException(warn, __FILE__, __LINE__);
      }
      regionValue[name] = value;
    }
    // face="x-": overrides every LODI region on that face without its own name tag
    else if ( attr.count( "face" ) == 1 ) {
      Patch::FaceType face = faceNameToType( attr["face"] );
      faceValue[face] = value;
      faceSet[face]   = true;
    }
    // no attribute: the default for every LODI face, where allowed
    else {
      if ( defaultValue == nullptr ) {
        string warn = "ERROR:\n Inputs:LODI Boundary Conditions: <" + tagName + "> must carry a "
                    + "face=\"...\" or a name=\"...\" attribute; the inflow far field has no default "
                    + "for every LODI face";
        throw ProblemSetupException(warn, __FILE__, __LINE__);
      }
      *defaultValue = value;
      foundDefault  = true;
    }
  }

  return foundDefault;
}

/* ______________________________________________________________________
 Function~  Lodi_globalVars::getRegionFarFieldValues--
 Purpose~   resolve press_infinity, vel_infinity and rho_infinity for the
            LODI region 'regionName' on 'face'.  Each value resolves
            independently: region (name) -> face, and press_infinity also
            -> default.  The inflow far field is used only when vel and rho
            both resolve.
 ______________________________________________________________________  */
void Lodi_globalVars::getRegionFarFieldValues( Patch::FaceType face,
                                               const string& regionName,
                                               LodiFarFieldValues& farField ) const
{
  //__________________________________
  //  press_infinity (always resolvable, see read_LODI_BC_inputs)
  map<string,double>::const_iterator p = press_infinity_region.find( regionName );
  if ( p != press_infinity_region.end() ) {     // region: <press_infinity name="...">
    farField.press = p->second;
  }
  else if ( press_infinity_faceSet[face] ) {    // face: <press_infinity face="...">
    farField.press = press_infinity_face[face];
  }
  else {                                        // default: <press_infinity> with no attribute
    farField.press = press_infinity;
  }

  //__________________________________
  //  inflow far field
  bool velSet = true;
  bool rhoSet = true;

  map<string,Vector>::const_iterator v = vel_infinity_region.find( regionName );
  if ( v != vel_infinity_region.end() ) {       // region: <vel_infinity name="...">
    farField.vel = v->second;
  }
  else if ( vel_infinity_faceSet[face] ) {      // face: <vel_infinity face="...">
    farField.vel = vel_infinity_face[face];
  }
  else {                                        // unset: no inflow far field
    farField.vel  = Vector( 0.0, 0.0, 0.0 );
    velSet = false;
  }

  map<string,double>::const_iterator r = rho_infinity_region.find( regionName );
  if ( r != rho_infinity_region.end() ) {       // region: <rho_infinity name="...">
    farField.rho = r->second;
  }
  else if ( rho_infinity_faceSet[face] ) {      // face: <rho_infinity face="...">
    farField.rho = rho_infinity_face[face];
  }
  else {                                        // unset: no inflow far field
    farField.rho  = 0.0;
    rhoSet = false;
  }

  farField.hasInflowFarField = ( velSet && rhoSet );
}

/* ______________________________________________________________________
 Function~  read_LODI_BC_inputs--
 Purpose~   returns if we are using LODI BC on any face,
            reads in any lodi parameters
            sets which boundaries are lodi
 ______________________________________________________________________  */
bool read_LODI_BC_inputs(const ProblemSpecP& prob_spec,
                         MaterialManagerP& materialManager,
                         Lodi_globalVars* global)
{
  //__________________________________
  // search the BoundaryConditions problem spec
  // determine if LODI bcs are specified


  ProblemSpecP phys_cons_ps = prob_spec->findBlock("PhysicalConstants");
  if(phys_cons_ps){
    phys_cons_ps->require("gravity",global->d_gravity);
  } else {
    global->d_gravity=Vector(0,0,0);
  }

  ProblemSpecP grid_ps= prob_spec->findBlock("Grid");
  ProblemSpecP bc_ps  = grid_ps->findBlock("BoundaryConditions");
 
  bool usingLODI = false;
  vector<int> matl_index;

  // every LODI <Face> block: its face and its name (unknownRegion when unnamed)
  vector<Patch::FaceType> regionFace;
  vector<string>          regionName;
  
  for( ProblemSpecP face_ps = bc_ps->findBlock( "Face" ); face_ps != nullptr; face_ps=face_ps->findNextBlock( "Face" ) ) {
    map<string,string> face;
    face_ps->getAttributes(face);
    bool is_a_Lodi_face = false;
    
    for( ProblemSpecP bc_iter = face_ps->findBlock( "BCType" ); bc_iter != nullptr; bc_iter = bc_iter->findNextBlock( "BCType" )){
      map<string,string> bc_type;
      bc_iter->getAttributes( bc_type );
      
      //__________________________________
      //  bulletproofing
      if (bc_type["var"] == "LODI"){
        if (bc_type["label"] == "Pressure" && bc_type["id"] != "0"){  // pressure BCs live under matl 0
          string warn="ERROR:\n Inputs:LODI Boundary Conditions: the pressure material index must = 0";
          throw ProblemSetupException(warn, __FILE__, __LINE__);
        } 
        if (bc_type["id"] == "all"){
          string warn="ERROR:\n Inputs:LODI Boundary Conditions: You've specified the 'id' = all \n The 'id' must be the ice material.";
          throw ProblemSetupException(warn, __FILE__, __LINE__);  
        }
        if (bc_type["label"] != "Pressure"){                          // checked against ice_material_index below
          matl_index.push_back(atoi(bc_type["id"].c_str()));
        }
      }

      if (bc_type["var"] == "LODI" && !is_a_Lodi_face) {  // first LODI <BCType> in this <Face>
        usingLODI = true;
        is_a_Lodi_face = true;

        //__________________________________
        // remember which faces are LODI.  The LODI region may be the
        // whole face (side="x-") or a subset of it (circle="x-",
        // rectangle="x-", annulus="x-", ellipse="x-").  A face is
        // stored once, even if several <Face> blocks on it use LODI.
        Patch::FaceType faceType = faceAttributeToType( face );

        bool alreadyStored = false;
        vector<Patch::FaceType>::const_iterator f_iter;
        for ( f_iter = global->LodiFaces.begin(); f_iter != global->LodiFaces.end(); f_iter++ ) {
          if ( *f_iter == faceType ) {
            alreadyStored = true;
          }
        }
        if ( !alreadyStored ) {
          global->LodiFaces.push_back( faceType );
        }

        //__________________________________
        // remember the region; a name identifies it for per-region
        // press_infinity/vel_infinity/rho_infinity and must be unique
        string name = unknownRegion;
        if ( face.count( "name" ) == 1 ) {
          name = face["name"];

          if ( name == unknownRegion ) {   // reserved for unnamed regions
            string warn = "ERROR:\n Inputs:LODI Boundary Conditions: a LODI <Face> may not be named \""
                        + unknownRegion + "\"; that name is reserved for <Face> blocks without a name";
            throw ProblemSetupException(warn, __FILE__, __LINE__);
          }

          for ( unsigned int r = 0; r < regionName.size(); r++ ) {
            if ( regionName[r] == name ) {
              string warn = "ERROR:\n Inputs:LODI Boundary Conditions: two LODI <Face> blocks have name=\""
                          + name + "\"; LODI region names must be unique";
              throw ProblemSetupException(warn, __FILE__, __LINE__);
            }
          }
        }
        regionFace.push_back( faceType );
        regionName.push_back( name );
      }
    }
  }
  //__________________________________
  //  read in master LODI variables
  if(usingLODI ){
    ProblemSpecP lodi_ps = bc_ps->findBlock("LODI");
    if (!lodi_ps) {
      string warn="ERROR:\n Inputs:Boundary Conditions: Cannot find LODI block";
      throw ProblemSetupException(warn, __FILE__, __LINE__);
    }
    lodi_ps->getWithDefault("sigma",       global->sigma, 0.27);
    lodi_ps->getWithDefault("Li_scale",    global->Li_scale, 1.0);

    //__________________________________
    //  press/vel/rho_infinity: face="x+" or name="<Face name>"; name wins.
    //  Only press_infinity may also have no attribute (default for every face).
    
    for (int f = 0; f < Patch::numFaces; f++) {
      global->press_infinity_faceSet[f] = false;
      global->vel_infinity_faceSet[f]   = false;
      global->rho_infinity_faceSet[f]   = false;
    }

    global->press_infinity_default =
    readLodiFaceVar( lodi_ps,
                     "press_infinity",
                     &global->press_infinity,
                     global->press_infinity_faceSet,
                     global->press_infinity_face,
                     global->press_infinity_region );

    readLodiFaceVar( lodi_ps,
                     "vel_infinity",
                     (Vector*) nullptr,
                     global->vel_infinity_faceSet,
                     global->vel_infinity_face,
                     global->vel_infinity_region );

    readLodiFaceVar( lodi_ps,
                     "rho_infinity",
                     (double*) nullptr,
                     global->rho_infinity_faceSet,
                     global->rho_infinity_face,
                     global->rho_infinity_region );

    //__________________________________
    //  bulletproofing: every name="..." must be a LODI region
    vector< map<string,double>* > dRegions;
    vector< string >              dTags;
    dRegions.push_back( &global->press_infinity_region );
    dTags.push_back( "press_infinity" );
    dRegions.push_back( &global->rho_infinity_region );
    dTags.push_back( "rho_infinity" );

    vector<string> taggedNames;
    vector<string> taggedTags;

    for ( unsigned int i = 0; i < dRegions.size(); i++ ) {
      map<string,double>::const_iterator it;
      for ( it = dRegions[i]->begin(); it != dRegions[i]->end(); it++ ) {
        taggedNames.push_back( it->first );
        taggedTags.push_back( dTags[i] );
      }
    }

    map<string,Vector>::const_iterator vIt;
    for ( vIt = global->vel_infinity_region.begin(); vIt != global->vel_infinity_region.end(); vIt++ ) {
      taggedNames.push_back( vIt->first );
      taggedTags.push_back( "vel_infinity" );
    }

    for ( unsigned int i = 0; i < taggedNames.size(); i++ ) {
      bool found = false;
      for ( unsigned int r = 0; r < regionName.size(); r++ ) {
        if ( regionName[r] == taggedNames[i] ) {
          found = true;
        }
      }
      if ( !found ) {
        string warn = "ERROR:\n Inputs:LODI Boundary Conditions: <" + taggedTags[i] + " name=\"" + taggedNames[i]
                    + "\"> does not match the name of any <Face> block that uses LODI";
        throw ProblemSetupException(warn, __FILE__, __LINE__);
      }
    }

    //__________________________________
    //  bulletproofing: per-region rho_infinity is disabled until the density
    //  inflow far field is fixed.  FaceDensity_LODI rebuilds the boundary density
    //  from drho/dx = L2/(u_n + d_SMALL_NUM) + ..., but the density relaxation
    //  added to L2 in Li() (rhoRelax) carries no factor of u_n.  Wherever
    //  rho != rho_infinity on an inlet with u_n ~ 0 (e.g. starting from rest)
    //  the boundary density becomes ~ +/-1e98 at the first timestep.
    //  Per-face rho_infinity has the same defect; it is left enabled because
    //  existing inputs set rho_infinity equal to the initial density, where
    //  rhoRelax = 0.
    //  See Docs/LODI_reflectionCoeff_tests.tex, "Known BUG: the density
    //  inflow far field".
    if ( !global->rho_infinity_region.empty() ) {
      string names = "";
      map<string,double>::const_iterator it;
      for ( it = global->rho_infinity_region.begin(); it != global->rho_infinity_region.end(); it++ ) {
        names = names + " \"" + it->first + "\"";
      }
      string warn = "ERROR:\n Inputs:LODI Boundary Conditions: <rho_infinity name=\"...\"> (per-region density "
                    "far field) is disabled, found for region(s):" + names + ".\n"
                    " The density inflow far field divides by the boundary-normal velocity when the boundary\n"
                    " density is reconstructed (FaceDensity_LODI), so any rho_infinity different from the\n"
                    " local density on an inlet at rest blows up at the first timestep.\n"
                    " Remove the name=\"...\" rho_infinity tag(s); per-region press_infinity and\n"
                    " vel_infinity are supported.  See Docs/LODI_reflectionCoeff_tests.tex.";
      throw ProblemSetupException(warn, __FILE__, __LINE__);
    }

    //__________________________________
    //  bulletproofing: press_infinity doesn't require a global default -
    //  specifying it per face or per region is also valid. What's not valid
    //  is a LODI region left with no way to resolve a press_infinity at all.
    for ( unsigned int r = 0; r < regionName.size(); r++ ) {
      bool resolved = ( global->press_infinity_region.count( regionName[r] ) == 1 ||
                        global->press_infinity_faceSet[ regionFace[r] ]         ||
                        global->press_infinity_default );
      if ( !resolved ) {  // no region, face or default press_infinity
        string where = "face " + Patch::getFaceName( regionFace[r] );
        if ( regionName[r] != unknownRegion ) {
          where = where + " region \"" + regionName[r] + "\"";
        }
        string warn = "ERROR:\n Inputs:LODI Boundary Conditions: " + where
                    + " has no <press_infinity>; specify one with no attribute (the default "
                    + "for every LODI face), one with face=\"...\" for the face, or one with "
                    + "name=\"...\" for the region";
        throw ProblemSetupException(warn, __FILE__, __LINE__);
      }
    }

    //__________________________________
    //  summary of the far-field values per LODI region
    proc0cout << "\n LODI far-field values (region -> face -> default):\n";
    for ( unsigned int r = 0; r < regionName.size(); r++ ) {
      LodiFarFieldValues farField;
      global->getRegionFarFieldValues( regionFace[r], regionName[r], farField );

      string name = regionName[r];
      if ( name == unknownRegion ) {  // whole face or unnamed region
        name = "(unnamed)";
      }
      proc0cout << "   " << Patch::getFaceName( regionFace[r] ) << " " << name
                << "  press_infinity = " << farField.press;
      if ( farField.hasInflowFarField ) {  // vel and rho far field both set
        proc0cout << "  inflow far field: vel = " << farField.vel << "  rho = " << farField.rho;
      }
      else {                              // vel or rho far field unset
        proc0cout << "  no inflow far field";
      }
      proc0cout << "\n";
    }
    proc0cout << endl;

    ProblemSpecP params = lodi_ps;
    Material* matl = materialManager->parseAndLookupMaterial(params, "material");
    global->iceMatl_indx = matl->getDWIndex();
      
    //__________________________________
    //  bulletproofing
    vector<int>::iterator iter;
    for( iter  = matl_index.begin();iter != matl_index.end(); iter++){
      if(*iter != global->iceMatl_indx){
        ostringstream warn;
        warn << "ERROR:\n Inputs: LODI Boundary Conditions: One of the material indices is not the specified ice_material_index: "<< global->iceMatl_indx;
        throw ProblemSetupException(warn.str(), __FILE__, __LINE__);
      }
    }
    
    int numICEMatls = materialManager->getNumMatls( "ICE" );
    bool foundMatl = false;
    ostringstream indicies;
    
    for(int m = 0; m < numICEMatls; m++){
      ICEMaterial* matl = (ICEMaterial*) materialManager->getMaterial( "ICE",  m );
      int indx = matl->getDWIndex();
      indicies << " " << indx ;
      if(indx == global->iceMatl_indx){
        foundMatl = true;
      }
    }
    
    if(foundMatl==false){
      ostringstream warn;                                                                                              
      warn << "ERROR:\n Inputs: LODI Boundary Conditions: The ice_material_index: "<< global->iceMatl_indx<< " is not "    
           << "\n an ICE material: " << indicies.str() << endl;
      throw ProblemSetupException(warn.str(), __FILE__, __LINE__);
    }
    
    //__________________________________
    //  Save Li Terms?
    global->saveLiTerms = false;
    ProblemSpecP DA_ps = prob_spec->findBlock("DataArchiver");
    for( ProblemSpecP child = DA_ps->findBlock( "save" ); child != nullptr; child = child->findNextBlock( "save" ) ) {
      map<string,string> var_attr;
      child->getAttributes(var_attr);
      if( ( var_attr["label"] == "Li1" ||
            var_attr["label"] == "Li2" ||
            var_attr["label"] == "Li3" ||
            var_attr["label"] == "Li4" ||
            var_attr["label"] == "Li5" )
          && usingLODI ) {
        global->saveLiTerms = true;
      }
    }
  
    proc0cout << "\n WARNING:  LODI boundary conditions are "
              << " NOT set during the problem initialization \n " <<endl;
  }  // usingLODI
  return usingLODI;
}

/* ______________________________________________________________________ 
 Function~  addRequires_Lodi--   
 Purpose~   requires for all the tasks depends on which task you're in
 ______________________________________________________________________  */
void addRequires_Lodi(Task* t, 
                      const string& where,
                      ICELabel* lb,
                      const MaterialSubset* ice_matls,
                      Lodi_globalVars* global)
{

  
  Ghost::GhostType  gn  = Ghost::None;
  Task::MaterialDomainSpec oims = Task::OutOfDomain;  //outside of ice matlSet.
  MaterialSubset* press_matl = scinew MaterialSubset();
  press_matl->add(0);
  press_matl->addReference();

  Task::WhichDW whichDW = Task::NewDW;
  bool setLODI_bcs = false;
  
  if(where == "EqPress"){
    setLODI_bcs = true;
    t->requiresVar(Task::OldDW, lb->vel_CCLabel,       ice_matls, gn);
    // requiresVar(Task::NewDW, lb->press_CCLabel,     press_matl,oims,gn, 0);
    // requiresVar(Task::NewDW, lb->rho_CCLabel,       ice_matls, gn); 
    // requiresVar(Task::NewDW, lb->speedSound_CCLabel,ice_matls, gn); 
    /*`==========TESTING==========*/
    t->requiresVar(Task::OldDW, lb->press_CCLabel, press_matl, oims, gn,0); 
    /*===========TESTING==========`*/
  }
  else if(where == "velFC_Exchange"){
    setLODI_bcs = false;
  }
  else if(where == "update_press_CC"){
    setLODI_bcs = true;
    //t->requiresVar(Task::NewDW, lb->press_CCLabel,     press_matl,oims,gn, 0);
    t->requiresVar(Task::OldDW, lb->vel_CCLabel,       ice_matls, gn);
    t->requiresVar(Task::NewDW, lb->rho_CCLabel,       ice_matls, gn); 
    t->requiresVar(Task::NewDW, lb->speedSound_CCLabel,ice_matls, gn);
/*`==========TESTING==========*/
     t->requiresVar(Task::OldDW, lb->press_CCLabel, press_matl, oims, gn,0); 
/*===========TESTING==========`*/
  }
  else if(where == "implicitPressureSolve"){
    setLODI_bcs = true;
    t->requiresVar(Task::OldDW, lb->vel_CCLabel,        ice_matls, gn);
    t->requiresVar(Task::NewDW, lb->speedSound_CCLabel, ice_matls, gn);
    t->requiresVar(Task::NewDW, lb->rho_CCLabel,        ice_matls, gn);
/*`==========TESTING==========*/
     t->requiresVar(Task::OldDW, lb->press_CCLabel, press_matl, oims, gn,0); 
/*===========TESTING==========`*/
  }
   
  else if(where == "imp_update_press_CC"){
    setLODI_bcs = true;
    whichDW  = Task::ParentNewDW;
    t->requiresVar(Task::ParentOldDW, lb->vel_CCLabel,        ice_matls, gn);
    t->requiresVar(Task::ParentNewDW, lb->speedSound_CCLabel, ice_matls, gn);
    t->requiresVar(Task::ParentNewDW, lb->rho_CCLabel,        ice_matls, gn);
    //t->requiresVar(Task::NewDW, lb->press_CCLabel,     press_matl,oims,gn, 0);
/*`==========TESTING==========*/
     t->requiresVar(Task::ParentOldDW, lb->press_CCLabel, press_matl, oims, gn,0); 
/*===========TESTING==========`*/
  }
  else if(where == "CC_Exchange"){
    setLODI_bcs = true;
    t->requiresVar(Task::NewDW, lb->press_CCLabel,     press_matl,oims,gn, 0);
    t->requiresVar(Task::NewDW, lb->rho_CCLabel,       ice_matls, gn);    
    t->requiresVar(Task::NewDW, lb->gammaLabel,        ice_matls, gn);
    t->requiresVar(Task::NewDW, lb->speedSound_CCLabel,ice_matls, gn);
    
/*`==========TESTING==========*/
     t->requiresVar(Task::OldDW, lb->rho_CCLabel, ice_matls, gn);
     t->requiresVar(Task::OldDW, lb->temp_CCLabel, ice_matls, gn);
     t->requiresVar(Task::OldDW, lb->vel_CCLabel,  ice_matls, gn); 
/*===========TESTING==========`*/
    
    t->computesVar(lb->vel_CC_XchangeLabel);
    t->computesVar(lb->temp_CC_XchangeLabel);
  }
  else if(where == "Advection"){
    setLODI_bcs = true;
    t->requiresVar(Task::NewDW, lb->press_CCLabel,     press_matl,oims,gn, 0);
    t->requiresVar(Task::NewDW, lb->gammaLabel,        ice_matls, gn); 
    // requiresVar(Task::NewDW, lb->vel_CCLabel,       ice_matls, gn); 
    // requiresVar(Task::NewDW, lb->rho_CCLabel,       ice_matls, gn); 
    // requiresVar(Task::NewDW, lb->speedSound_CCLabel,ice_matls, gn);
/*`==========TESTING==========*/
    t->requiresVar(Task::OldDW, lb->rho_CCLabel, ice_matls, gn);
    t->requiresVar(Task::OldDW, lb->temp_CCLabel,ice_matls, gn);
    t->requiresVar(Task::OldDW, lb->vel_CCLabel, ice_matls, gn); 
/*===========TESTING==========`*/
    
    t->requiresVar(Task::OldDW, lb->vel_CCLabel,ice_matls, gn);
  }else{
    throw InternalError("ERROR:ICE: addRequires_Lodi: no preprocessing for this task ("+where+")", __FILE__, __LINE__);
  }
  //__________________________________
  //   All tasks Lodi faces require(maxMach_<face>)
  if(setLODI_bcs){
  
    cout_doing<< "Doing addRequires_Lodi: \t\t" <<t->getName() << " " << where << endl;

    // previous time step's vol_frac: available in every LODI task, including
    // EqPress where the new one is computed by the task itself.
    // implicitPressureSolve never calls preprocess_Lodi_BCs, so it doesn't need it.
    if (where != "implicitPressureSolve") {
      Task::WhichDW oldDW = (where == "imp_update_press_CC") ? Task::ParentOldDW : Task::OldDW;
      t->requiresVar(oldDW, lb->vol_frac_CCLabel, ice_matls, gn);
    }

    vector<Patch::FaceType>::iterator f ;
    for( f = global->LodiFaces.begin();
         f !=global->LodiFaces.end(); ++f) {
      VarLabel* V_Label = getMaxMach_face_VarLabel(*f);
      t->requiresVar(whichDW,V_Label, ice_matls);
    }
    
    if(global->saveLiTerms && where == "Advection"){
      t->computesVar(lb->LODI_BC_Li1Label, ice_matls);
      t->computesVar(lb->LODI_BC_Li2Label, ice_matls);
      t->computesVar(lb->LODI_BC_Li3Label, ice_matls);
      t->computesVar(lb->LODI_BC_Li4Label, ice_matls);
      t->computesVar(lb->LODI_BC_Li5Label, ice_matls); 
    }
  }
  if ( press_matl && press_matl->removeReference()){
    delete press_matl;
  }
  
}
/*______________________________________________________________________ 
 Function~  preprocess_Lodi_BCs-- 
 Purpose~   get data from dw, compute Li
______________________________________________________________________ */
void  preprocess_Lodi_BCs(DataWarehouse* old_dw,
                          DataWarehouse* new_dw,
                          ICELabel* lb,
                          const Patch* patch,
                          const string& where,
                          const int matl_indx,
                          MaterialManagerP& materialManager,
                          bool& setLodiBcs,
                          Lodi_localVars* lv,
                          Lodi_globalVars* gv)
{
  cout_doing << "preprocess_Lodi_BCs on patch "<<patch->getID()<< endl;

  Material* matl = materialManager->getMaterial(gv->iceMatl_indx);
  int indx = matl->getDWIndex();  
  Ghost::GhostType  gn  = Ghost::None;
  
/*`==========TESTING==========*/
  delt_vartype delT;
  const Level* level   = patch->getLevel();
  old_dw->get(delT, lb->delTLabel,level);
  lv->delT = delT; 
/*===========TESTING==========`*/
  
  //__________________________________
  //    Equilibration pressure  ICE & MPMICE
  if(where == "EqPress"){
    setLodiBcs = true; 
    old_dw->get(lv->vel_CC,    lb->vel_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->press_CC,  lb->press_equil_CCLabel, 0,  patch,gn,0);
    new_dw->get(lv->rho_CC,    lb->rho_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->speedSound,lb->speedSound_CCLabel, indx,patch,gn,0);
    
    /*`==========TESTING==========*/
    old_dw->get(lv->press_old,   lb->press_CCLabel,       0,patch,gn,0);
    /*===========TESTING==========`*/
  }
  //__________________________________
  //    FC exchange
  else if(where == "velFC_Exchange"){
    setLodiBcs = false;
  }
  //__________________________________
  //    update pressure (explicit and implicit)
  else if(where == "update_press_CC"){
    setLodiBcs = true;
    old_dw->get(lv->vel_CC,     lb->vel_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->press_CC,   lb->press_CCLabel,      0,   patch,gn,0);  
    new_dw->get(lv->rho_CC,     lb->rho_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->speedSound, lb->speedSound_CCLabel, indx,patch,gn,0); 
    
    /*`==========TESTING==========*/
    old_dw->get(lv->press_old,   lb->press_CCLabel,       0,patch,gn,0);
    /*===========TESTING==========`*/
    
  }
  else if(where == "imp_update_press_CC"){
    setLodiBcs = true;
    DataWarehouse* sub_new_dw = new_dw->getOtherDataWarehouse(Task::NewDW);
    old_dw->get(lv->vel_CC,     lb->vel_CCLabel,        indx,patch,gn,0); 
    new_dw->get(lv->rho_CC,     lb->rho_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->speedSound, lb->speedSound_CCLabel, indx,patch,gn,0); 
    sub_new_dw->get(lv->press_CC,lb->press_CCLabel,      0,  patch,gn,0);
    
    /*`==========TESTING==========*/
    old_dw->get(lv->press_old,   lb->press_CCLabel,       0,patch,gn,0);
    /*===========TESTING==========`*/
  }
  //__________________________________
  //    cc_ Exchange
  else if(where == "CC_Exchange"){
    if (matl_indx == indx) {  // LODI matl only
      setLodiBcs = true;
      //gv->Li_scale = 1.0;
      new_dw->get(lv->vel_CC,     lb->vel_CC_XchangeLabel,indx,patch,gn,0);
      new_dw->get(lv->press_CC,   lb->press_CCLabel,      0,   patch,gn,0);  
      new_dw->get(lv->rho_CC,     lb->rho_CCLabel,        indx,patch,gn,0);
      new_dw->get(lv->gamma,      lb->gammaLabel,         indx,patch,gn,0);
      new_dw->get(lv->speedSound, lb->speedSound_CCLabel, indx,patch,gn,0);

      /*`==========TESTING==========*/
      old_dw->get(lv->vel_old,   lb->vel_CCLabel,        indx,patch,gn,0);
      old_dw->get(lv->temp_old,  lb->temp_CCLabel,       indx,patch,gn,0);
      /*===========TESTING==========`*/
    }
  }
  
  //__________________________________
  //    Advection
  else if(where == "Advection"){
      if (matl_indx == indx) {  // LODI matl only
      setLodiBcs = true;
      //gv->Li_scale = 1.0;
      new_dw->get(lv->rho_CC,    lb->rho_CCLabel,        indx,patch,gn,0); 
      new_dw->get(lv->vel_CC,    lb->vel_CCLabel,        indx,patch,gn,0);
      new_dw->get(lv->speedSound,lb->speedSound_CCLabel, indx,patch,gn,0); 
      new_dw->get(lv->gamma,     lb->gammaLabel,         indx,patch,gn,0); 
      new_dw->get(lv->press_CC,  lb->press_CCLabel,      0,   patch,gn,0); 
      /*`==========TESTING==========*/
      old_dw->get(lv->rho_old,   lb->rho_CCLabel,        indx,patch,gn,0);
      old_dw->get(lv->vel_old,   lb->vel_CCLabel,        indx,patch,gn,0);
      old_dw->get(lv->temp_old,  lb->temp_CCLabel,       indx,patch,gn,0);
      /*===========TESTING==========`*/
    }  
  } else{
    throw InternalError("ERROR:ICE: preprocess_Lodi_BCs: no preprocessing for this task ("+where+")", __FILE__, __LINE__);
  }
  
  //__________________________________
  //compute Li at boundary cells
  if(setLodiBcs){
    old_dw->get(lv->vol_frac, lb->vol_frac_CCLabel, indx, patch, gn, 0);

    // Skip the Li computation entirely on interior patches
    vector<Patch::FaceType> bf;
    patch->getBoundaryFaces(bf);
    bool patchHasLodiFace = false;
    
    for (vector<Patch::FaceType>::const_iterator f = bf.begin(); f != bf.end(); ++f){
      if (is_LODI_face(patch, *f, materialManager)){
        patchHasLodiFace = true;
        break;
      }
    }

    if( patchHasLodiFace ){
      for (int i = 0; i <= 5; i++){
        new_dw->allocateTemporary(lv->Li[i], patch);
      }

      computeLi(lv->Li, 
                lv->rho_CC,  
                lv->press_CC, 
                lv->vel_CC, 
                lv->speedSound,
                patch, 
                new_dw, 
                materialManager, 
                indx,
                gv, 
                false);

      if(gv->saveLiTerms  && where == "Advection"){
        
        CCVariable<Vector> Li1, Li2, Li3, Li4, Li5;
        new_dw->allocateAndPut(Li1, lb->LODI_BC_Li1Label, indx,patch);
        new_dw->allocateAndPut(Li2, lb->LODI_BC_Li2Label, indx,patch);
        new_dw->allocateAndPut(Li3, lb->LODI_BC_Li3Label, indx,patch);
        new_dw->allocateAndPut(Li4, lb->LODI_BC_Li4Label, indx,patch);
        new_dw->allocateAndPut(Li5, lb->LODI_BC_Li5Label, indx,patch);
        
        for (CellIterator iter = patch->getExtraCellIterator();!iter.done();iter++){
          IntVector c = *iter;
          Li1[c]=lv->Li[1][c];
          Li2[c]=lv->Li[2][c];
          Li3[c]=lv->Li[3][c];
          Li4[c]=lv->Li[4][c];
          Li5[c]=lv->Li[5][c];
        }
      }
    }
    else if(gv->saveLiTerms && where == "Advection"){
      // No LODI face on this patch
      // Advection task still computesVar(Li1..Li5) for every patch in its
      // patch subset (see addRequires_Lodi)
      
      CCVariable<Vector> Li1, Li2, Li3, Li4, Li5;
      new_dw->allocateAndPut(Li1, lb->LODI_BC_Li1Label, indx,patch);
      new_dw->allocateAndPut(Li2, lb->LODI_BC_Li2Label, indx,patch);
      new_dw->allocateAndPut(Li3, lb->LODI_BC_Li3Label, indx,patch);
      new_dw->allocateAndPut(Li4, lb->LODI_BC_Li4Label, indx,patch);
      new_dw->allocateAndPut(Li5, lb->LODI_BC_Li5Label, indx,patch);
      
      Li1.initialize(Vector(0.0,0.0,0.0));
      Li2.initialize(Vector(0.0,0.0,0.0));
      Li3.initialize(Vector(0.0,0.0,0.0));
      Li4.initialize(Vector(0.0,0.0,0.0));
      Li5.initialize(Vector(0.0,0.0,0.0));
    }
  }
}

/* ______________________________________________________________________ 
 Function~  getMaxMach_face_VarLabel--   
 Purpose~   returns varLabel for maxMach_<xminus.....zplus>
 ______________________________________________________________________  */
VarLabel* getMaxMach_face_VarLabel( Patch::FaceType face)
{
  string labelName = "maxMach_" + Patch::getFaceName(face);
  VarLabel* V_Label = VarLabel::find(labelName); 
  if (V_Label == nullptr){
    throw InternalError("Label " + labelName+ " doesn't exist", __FILE__, __LINE__);
  }
  return V_Label;
}

/* ______________________________________________________________________ 
 Function~  is_LODI_face--   
 Purpose~   returns true if this face on this patch is using LODI bcs
 ______________________________________________________________________  */
bool is_LODI_face(const Patch* patch,
                  Patch::FaceType face,
                  MaterialManagerP& materialManager)
{
  bool is_lodi_face = false;
  int numMatls = materialManager->getNumMatls( "ICE" );
  bool lodi_pressure =    patch->haveBC(face,0,"LODI","Pressure");
  
  for (int m = 0; m < numMatls; m++ ) {
    ICEMaterial* ice_matl = (ICEMaterial*) materialManager->getMaterial( "ICE", m);
    int indx= ice_matl->getDWIndex();

    bool lodi_density  =    patch->haveBC(face,indx,"LODI","Density");
    bool lodi_temperature = patch->haveBC(face,indx,"LODI","Temperature");
    bool lodi_velocity =    patch->haveBC(face,indx,"LODI","Velocity");
    
    if (lodi_pressure || lodi_density || lodi_temperature || lodi_velocity) {
      is_lodi_face = true; 
      cout_doing << "   "<< patch->getFaceName(face) <<  " Is a LODI face: "<< endl;
    }
  }
  
  return is_lodi_face;
}

/* ______________________________________________________________________
 Function~  isLodiChild--
 Purpose~   returns true if boundary-condition child 'child' of 'face',
            for material 'matl', uses LODI for Pressure, Density,
            Temperature or Velocity.  Children are the <Face> geometry
            pieces (side, circle, rectangle, ...) on that face; use this
            to restrict LODI work to a subset of the face.
            Note: pressure BCs are stored under matl 0, so callers looping
            over pressure children should pass matl = 0.
 ______________________________________________________________________  */
bool isLodiChild(const Patch* patch,
                 const Patch::FaceType face,
                 const int child,
                 const int matl)
{
  const BCDataArray* bcda = patch->getBCDataArray( face );
  if ( bcda == nullptr ) {
    return false;
  }

  if ( child < 0 || child >= bcda->getNumberChildren( matl ) ) {
    return false;
  }

  BCGeomBase* geom = bcda->getChild( matl, child );
  if ( geom == nullptr ) {
    return false;
  }

  BCData bc;
  geom->getBCData( bc );

  const char* labels[] = { "Pressure", "Density", "Temperature", "Velocity" };
  const int nLabels = 4;

  for ( int i = 0; i < nLabels; i++ ) {
    if ( bc.find( "LODI", labels[i] ) ) {
      return true;
    }
  }
  return false;
}

/* ______________________________________________________________________
 Function~  getLodiFaceCells--
 Purpose~   returns the boundary cells on 'face' that belong to a LODI
            child (see isLodiChild), restricted to the side of the face:
            edge and corner cells are excluded, matching the
            ExtraMinusEdgeCells face iterator, so that (cell - faceDirection)
            is always an interior cell.

            The children of iceMatl are searched and, when iceMatl != 0,
            also those of matl 0 where the pressure BCs live.  A cell may
            then appear twice; callers must be idempotent per cell
            (computeLi, max reductions).

            When gv and farField are given, farField[i] holds the far-field
            values (press/vel/rho_infinity) of cells[i], resolved from the
            name of the <Face> block (child) the cell belongs to.
 ______________________________________________________________________  */
void getLodiFaceCells(const Patch* patch,
                      const Patch::FaceType face,
                      const int iceMatl,
                      vector<IntVector>& cells,
                      const Lodi_globalVars* gv,
                      vector<LodiFarFieldValues>* farField)
{
  cells.clear();
  if ( farField != nullptr ) {
    farField->clear();
  }

  const BCDataArray* bcda = patch->getBCDataArray( face );
  if ( bcda == nullptr ) {
    return;
  }

  // limits of the side of the face (no edges or corners)
  CellIterator sideIter = patch->getFaceIterator( face, Patch::ExtraMinusEdgeCells );
  IntVector sideLo = sideIter.begin();
  IntVector sideHi = sideIter.end();

  vector<int> matls;
  matls.push_back( iceMatl );
  if ( iceMatl != 0 ) {  // also search matl 0: pressure BCs
    matls.push_back( 0 );
  }

  //__________________________________
  for ( unsigned int m = 0; m < matls.size(); m++ ) {
    int matl        = matls[m];
    int numChildren = bcda->getNumberChildren( matl );

    for ( int child = 0; child < numChildren; child++ ) {
      if ( !isLodiChild( patch, face, child, matl ) ) {
        continue;
      }

      Iterator boundPtr;
      bcda->getCellFaceIterator( matl, boundPtr, child );

      LodiFarFieldValues childFarField;
      if ( farField != nullptr ) {
        string regionName = bcda->getChild( matl, child )->getBCName();
        gv->getRegionFarFieldValues( face, regionName, childFarField );
      }

      for ( boundPtr.reset(); !boundPtr.done(); boundPtr++ ) {
        IntVector c = *boundPtr;
        bool onSide = true;

        for ( int d = 0; d < 3; d++ ) {
          if ( c[d] < sideLo[d] || c[d] >= sideHi[d] ) {  // edge or corner cell
            onSide = false;
          }
        }
        if ( onSide ) {
          cells.push_back( c );
          if ( farField != nullptr ) {                    // one far field per cell
            farField->push_back( childFarField );
          }
        }
      }
    }
  }
}

/*__________________________________________________________________
 Function~ oneSidedDifference_offsets-
 Purpose: utility function that computes offsets for 
          one-sided differencing
____________________________________________________________________*/
void oneSidedDifference_offsets(const Patch::FaceType face,
                                 const int P_dir,
                                 IntVector R_offset,
                                 IntVector L_offset) 
{
  R_offset= IntVector(0,0,0);
  L_offset= IntVector(0,0,0);     //  find the one sided derivative offsets

  if (face == Patch::xminus || face == Patch::yminus || face == Patch::zminus){  // minus face: forward difference
    R_offset[P_dir] += 1; 
  }
  if (face == Patch::xplus || face == Patch::yplus || face == Patch::zplus){     // plus face: backward difference
    L_offset[P_dir] -= 1;
  }
}
/*__________________________________________________________________
 Function~ characteristic_source_terms-
 Note:     Ignore all body force sources except those normal
           to the boundary face.
____________________________________________________________________*/
inline void characteristic_source_terms(const IntVector dir,
                                        const Vector grav,
                                        const double rho_CC,
                                        const double speedSound,
                                        vector<double>& s)
{
  //__________________________________
  // x_dir:  dir = (0,1,2) 
  // y_dir:  dir = (1,2,0)  right hand rule  
  // z_dir:  dir = (2,0,1)
  
  int P_dir = dir[0];
  Vector s_mom = Vector(0,0,0);
  s_mom[P_dir] = grav[P_dir];
  double s_press = 0.0;
  
  //__________________________________
  //  compute sources, Appendix:Table 4
  s[1] = 0.5 * (s_press - rho_CC * speedSound * s_mom[P_dir] );
  s[2] = -s_press/(speedSound * speedSound);
  s[3] = s_mom[dir[1]];
  s[4] = s_mom[dir[2]];
  s[5] = 0.5 * (s_press + rho_CC * speedSound * s_mom[P_dir] );
}


/*__________________________________________________________________
 Function~ debugging_Di-- this goes through the same logic as
           Di and dumps out data
____________________________________________________________________*/
void debugging_Li(const IntVector c,
                  const vector<double>& s,
                  const IntVector dir,
                  const Patch::FaceType face,
                  const double speedSound,
                  const Vector vel_CC,
                  double L1,
                  double L2, 
                  double L3,
                  double L4,
                  double L5 )
{
  int n_dir = dir[0];
  double normalVel = vel_CC[n_dir];
  double Mach = fabs(vel_CC.length()/speedSound);
   cout.setf(ios::scientific,ios::floatfield);
   cout.precision(10);  
  //__________________________________
  //right or left boundary
  // inflow or outflow
  double rightFace =1;
  double leftFace = 0;
  if (face == Patch::xminus || face == Patch::yminus || face == Patch::zminus){
    leftFace  = 1;
    rightFace = 0;
  }
  
  string flowDir = "outFlow";
  if( ( leftFace && normalVel >= 0 ) || ( rightFace && normalVel <= 0 ) ) {  // u_n points into the domain
    flowDir = "inFlow";
  }
  cout << " \n ----------------- " << c << endl;
  cout << " default values " << endl;
  string s_A  = " A = rho * speedSound * dVel_dx[n_dir]; ";
  string s_L1 = " 0.5 * (normalVel - speedSound) * (dp_dx - A) ";
  string s_L2 = " normalVel * (drho_dx - dp_dx/speedSoundsqr) ";
  string s_L3 = " normalVel * dVel_dx[dir[1]];  ";
  string s_L4 = " normalVel * dVel_dx[dir[2]];  ";
  string s_L5 = " 0.5 * (normalVel + speedSound) * (dp_dx + A); \n";
  
  cout << "s[1] = "<< s[1] << "  0.5 * (s_press - rho_CC * speedSound * s_mom[P_dir] ) "<< endl;
  cout << "s[2] = "<< s[2] << "  -s_press/(speedSound * speedSound);                     " << endl;
  cout << "s[3] = "<< s[3] << "  s_mom[P_dir];                                          " << endl;
  cout << "s[4] = "<< s[4] << "  s_mom[P_dir];                                          " << endl;
  cout << "s[5] = "<< s[5] << "  0.5 * (s_press + rho_CC * speedSound * s_mom[P_dir] )  " << endl;
  cout << "\n"<< endl;
  //__________________________________
  //Subsonic non-reflective inflow
  if (flowDir == "inFlow" && Mach < 1.0){
    cout << " SUBSONIC INFLOW:  rightFace " <<rightFace << " leftFace " << leftFace<< endl;
    cout << "L1 = leftFace * L1 + rightFace * s[1]  " << L1 << endl;
    cout << "L2 = s[2];                             " << L2 << endl;
    cout << "L3 = s[3];                             " << L3 << endl;
    cout << "L4 = s[4];                             " << L4 << endl;
    cout << "L5 = rightFace * L5 + leftFace * s[5]; " << L5 << endl;
  }
  //__________________________________
  // Subsonic non-reflective outflow
  if (flowDir == "outFlow" && Mach < 1.0){
    cout << " SUBSONIC OUTFLOW:  rightFace " <<rightFace << " leftFace " << leftFace << endl;
    cout << "L1   "<< L1 
         << "  rightFace *(0.5 * K * (press - p_infinity)/domainLength[n_dir] + s[1]) + leftFace  * L1 " << endl;
    cout << "L2   " << L2 <<" " << s_L2 << endl;
    cout << "L3   " << L3 <<" " << s_L3 << endl;
    cout << "L4   " << L4 <<" " << s_L4 << endl;
    cout << "L5   " << L5
         << "  leftFace  *(0.5 * K * (press - p_infinity)/domainLength[n_dir] + s[5]) rightFace * L5 " << endl;
  }
  
  //__________________________________
  //Supersonic non-reflective inflow
  // see Thompson II pg 453
  if (flowDir == "inFlow" && Mach > 1.0){
    cout << " SUPER SONIC inflow " << endl;
    cout << " L1 = s[1] " << L1 << endl;
    cout << " L2 = s[2] " << L2 << endl;
    cout << " L3 = s[3] " << L3 << endl;
    cout << " L4 = s[4] " << L4 << endl;
    cout << " L5 = s[5] " << L5 << endl;
  }
  //__________________________________
  // Supersonic non-reflective outflow
  //if (flowDir == "outFlow" && Mach > 1.0){
  //}   do nothing see Thompson II pg 453
}

/*__________________________________________________________________
 Function~ Li-- do the actual work of computing di
 Reference:  "Improved Boundary conditions for viscous, reacting compressible
              flows", James C. Sutherland, Chistopher A. Kenndey
              Journal of Computational Physics, 191, 2003, pp. 502-524
____________________________________________________________________*/
inline void Li(std::vector<CCVariable<Vector> >& L,
               const IntVector dir,
               const IntVector& c,
               const Patch::FaceType face,
               const Vector domainLength,
               const Lodi_globalVars* gv,
               const LodiFarFieldValues& farField,
               const double maxMach,
               const vector<double>& s,
               const double press,
               const double speedSound,
               const double rho,
               const Vector vel_CC,
               const double drho_dx,
               const double dp_dx,
               const Vector dVel_dx)
{ 
  //__________________________________
  // compute Li terms
  //  see table 5 of Sutherland and Kennedy 
  // x_dir:  dir = (0,1,2) 
  // y_dir:  dir = (1,2,0)  right hand rule  
  // z_dir:  dir = (2,0,1)
  
  int n_dir = dir[0];
  double normalVel = vel_CC[n_dir];
  double Mach = fabs(vel_CC.length()/speedSound);
  
  double speedSoundsqr = speedSound * speedSound;
  
  //__________________________________
  // default Li terms
  // The leading 0.5 on L1/L5 matches Sutherland & Kennedy Table 5's own convention
  // (their L1, L5 are defined with a 0.5 factor already included); this differs from
  // the bare Poinsot-Lele convention, which omits it and applies 0.5 only when later
  // combining L1/L5 into the d_i terms. Do not "correct" this against Poinsot-Lele.
  double A = rho * speedSound * dVel_dx[n_dir];
  double L1 = 0.5 * (normalVel - speedSound) * (dp_dx - A);
  double L2 = normalVel * (drho_dx - dp_dx/speedSoundsqr);
  double L3 = normalVel * dVel_dx[dir[1]];  // u dv/dx
  double L4 = normalVel * dVel_dx[dir[2]];  // u dw/dx
  double L5 = 0.5 * (normalVel + speedSound) * (dp_dx + A);
  
  #if 0
  cout << "    " << c << " default L1 " << L1 << " L5 " << L5
       << " dVel_dx " << dVel_dx[n_dir]
       << " dp_dx " << dp_dx << endl;  
  #endif
  //__________________________________
  //  global
  double p_infinity = farField.press;
  double sigma      = gv->sigma;
  
  //____________________________________________________________
  //  Modify the Li terms based on whether or not the normal
  //  component of the velocity if flowing out of the domain.
  //  Equation 8 & 9 of Sutherland: K = sigma*c*(1-M^2), used below as
  //  0.5*K*(p-p_infinity)/L -- the paper's own outflow relaxation term already
  //  has a "/2L" in it (Eq. 8-9); this is not an extra factor stacked on top
  //  of the 0.5 already inside the default L1/L5 above.
  double K =  sigma * speedSound *(1.0 - maxMach*maxMach);
  
  //__________________________________
  //right or left boundary
  // inflow or outflow
  double rightFace =1;
  double leftFace = 0;
  if (face == Patch::xminus || face == Patch::yminus || face == Patch::zminus){
    leftFace  = 1;
    rightFace = 0;
  }
  
  string flowDir = "outFlow";
  if( (leftFace && normalVel >= 0) || (rightFace && normalVel <= 0) ) {  // u_n points into the domain
    flowDir = "inFlow";
  }
  
  //__________________________________
  //Subsonic non-reflective inflow
  if (flowDir == "inFlow" && Mach < 1.0){
    L1 = leftFace * L1 + rightFace * s[1];
    L2 = s[2];
    L3 = s[3];
    L4 = s[4];
    L5 = rightFace * L5 + leftFace * s[5];

    if (farField.hasInflowFarField) {  // vel and rho far field both set
      double mFactor = 1.0 - Mach * Mach;

      // Normal velocity relaxation on the incoming acoustic wave (L5 at left face, L1 at right face).
      // Drives u_n toward vel_infinity[n_dir] using the same sigma and (1-M^2) weighting as outflow.
      double velRelax = gv->sigma * rho * speedSoundsqr * mFactor
                      * (normalVel - farField.vel[n_dir]) / domainLength[n_dir];
      L5 += leftFace  * velRelax;
      L1 -= rightFace * velRelax;

      // Density relaxation on the incoming entropy wave.
      // Drives rho toward rho_infinity so the inflow mass flux approaches rho_infinity*vel_infinity.
      double rhoRelax = gv->sigma * speedSound * mFactor
                      * (rho - farField.rho) / domainLength[n_dir];
      L2 += rhoRelax;
    }
  }
  //__________________________________
  // Subsonic non-reflective outflow
  else if (flowDir == "outFlow" && Mach < 1.0){
    // term1 = sigma*c*(1-M^2)*(p-p_infinity) / (2*L), i.e. Sutherland & Kennedy Eq. 8-9
    // verbatim (K carries sigma*c*(1-M^2); the 0.5 here is their "/2L", not a duplicate
    // of the 0.5 folded into L1/L5's own definition above).
    double term1 = 0.5 * K * (press - p_infinity)/domainLength[n_dir];
    
    L1 = rightFace * (term1 + s[1]) + leftFace  * L1;
    L5 = leftFace  * (term1 + s[5]) + rightFace * L5;
  }
  
  //__________________________________
  //Supersonic non-reflective inflow
  // see Thompson II pg 453
  else if (flowDir == "inFlow" && Mach > 1.0){
    L1 = s[1];
    L2 = s[2];
    L3 = s[3];
    L4 = s[4];
    L5 = s[5]; 
  }
  //__________________________________
  // Supersonic non-reflective outflow
  //if (flowDir == "outFlow" && Mach > 1.0){
  //}   do nothing see Thompson II pg 453
  
  //__________________________________
  //  compute Di terms in the normal direction based on the 
  // modified Ls  See Sutherland Table 7
  double scale = gv->Li_scale;
  L[1][c][n_dir] = L1*scale;
  L[2][c][n_dir] = L2*scale;
  L[3][c][n_dir] = L3*scale;
  L[4][c][n_dir] = L4*scale;
  L[5][c][n_dir] = L5*scale;

  

  if( cout_dbg.active() ) {
    //__________________________________
    //  debugging 
    vector<IntVector> dbgCells;
    dbgCells.push_back(IntVector(199,75,0));
    dbgCells.push_back(IntVector(199,74,0));
           
    for (int i = 0; i<(int) dbgCells.size(); i++) {
      if (c == dbgCells[i]) {
        debugging_Li(c, s, dir, face, speedSound, vel_CC, L1, L2, L3, L4, L5 );
        cout << " press " << press << " p_infinity " << p_infinity
           << " gradient " << (press - p_infinity)/domainLength[n_dir] << endl;
      }  // if(dbgCells)
    }  // dbgCells loop
  }
} 

/*__________________________________________________________________
 Function~ computeLi--
 Purpose~  compute Li's at one cell inward using upwind first-order 
           differenceing scheme
____________________________________________________________________*/
void computeLi(std::vector<CCVariable<Vector> >& L,
               const CCVariable<double>& rho,              
               const CCVariable<double>& press,                   
               const CCVariable<Vector>& vel,                  
               const CCVariable<double>& speedSound,              
               const Patch* patch,
               DataWarehouse* new_dw,
               MaterialManagerP& materialManager,
               const int indx,
               const Lodi_globalVars* user_inputs,
               const bool recursion)                              
{
  Vector dx = patch->dCell();
  
  // Characteristic Length of the overall domain
  Vector domainLength;
  const Level* level = patch->getLevel();
  GridP grid = level->getGrid();
  grid->getLength(domainLength, "minusExtraCells");
  
  Vector grav = user_inputs->d_gravity;

  for (int i = 1; i<= 5; i++ ) {           // don't initialize inside main loop
    L[i].initialize(Vector(0.0,0.0,0.0));  // you'll overwrite previously compute LI
  }
  
  //__________________________________
  // Iterate over the faces encompassing the domain
  vector<Patch::FaceType>::const_iterator iter;
  vector<Patch::FaceType> bf;
  patch->getBoundaryFaces(bf);
  for (iter  = bf.begin(); iter != bf.end(); ++iter){
    Patch::FaceType face = *iter;
    
    if (is_LODI_face(patch,face, materialManager) ) {
      cout_doing << "   computing LI \t\t " << patch->getFaceName(face) 
               << " patch " << patch->getID()<< " matl_indx " << indx << endl;
      //_____________________________________
      // S I D E S
      IntVector dir = patch->getFaceAxes(face);
      int P_dir = dir[0]; // find the principal dir
      double delta = dx[P_dir];

      IntVector R_offset(0,0,0);
      IntVector L_offset(0,0,0);     //  find the one sided derivative offsets

      if (face == Patch::xminus || face == Patch::yminus || face == Patch::zminus){  // minus face: forward difference
        R_offset[P_dir] += 1; 
      }
      if (face == Patch::xplus || face == Patch::yplus || face == Patch::zplus){     // plus face: backward difference
        L_offset[P_dir] -= 1;
      }
      
      // get the maxMach for that face
      DataWarehouse* pNewDW;
      if(recursion) {  // implicit: maxMach is in the parent DW
        pNewDW  = new_dw->getOtherDataWarehouse(Task::ParentNewDW);
      } else {
        pNewDW  = new_dw;
      }
    
      VarLabel* V_Label = getMaxMach_face_VarLabel(face);
      max_vartype maxMach;
      pNewDW->get(maxMach,   V_Label, level, indx);
      
      IntVector offset = patch->faceDirection(face);
      
      //__________________________________
      //  compute Li one cell in from the face, only
      //  behind the LODI portion(s) of the face
      vector<IntVector>    lodiCells;
      vector<LodiFarFieldValues> lodiFarField;
      getLodiFaceCells( patch, face, user_inputs->iceMatl_indx, lodiCells, user_inputs, &lodiFarField );

      for ( unsigned int i = 0; i < lodiCells.size(); i++ ) {
        IntVector c = lodiCells[i] - offset;
        IntVector r  = c + R_offset;
        IntVector l  = c + L_offset;
        
       
        // first order discretization
        double drho_dx = (rho[r]   - rho[l])/delta; 
        double dp_dx   = (press[r] - press[l])/delta;
        Vector dVel_dx = (vel[r]   - vel[l])/delta;
     
/*`==========TESTING==========*/
//        dVel_dx = user_inputs->Li_scale * dVel_dx; 
/*===========TESTING==========`*/
        
        vector<double> s(6);
        characteristic_source_terms(dir, grav, rho[c], speedSound[c], s);

        Li(L, dir, c, face, domainLength, user_inputs, lodiFarField[i], maxMach, s, press[c],
           speedSound[c], rho[c], vel[c], drho_dx, dp_dx, dVel_dx); 

      }  // lodiCells loop 
    }  // is Lodi face
  }  // loop over faces
}// end of function
   
  
/*_________________________________________________________________
 Function~ getBoundaryEdges--
 Purpose~  returns a list of edges where boundary conditions
           should be applied.
___________________________________________________________________*/  
void getBoundaryEdges(const Patch* patch,
                      const Patch::FaceType face,
                      vector<Patch::FaceType>& face0)
{
  IntVector patchNeighborLow  = patch->noNeighborsLow();
  IntVector patchNeighborHigh = patch->noNeighborsHigh();
  
  //__________________________________
  // Looking down on the face, examine 
  // each edge (clockwise).  If there
  // are no neighboring patches then it's a valid edge
  IntVector axes = patch->getFaceAxes(face);
  int dir1  = axes[1];  // other vector directions
  int dir2  = axes[2];   
  IntVector minus(Patch::xminus, Patch::yminus, Patch::zminus);
  IntVector plus(Patch::xplus,   Patch::yplus,  Patch::zplus);
  
  if ( patchNeighborLow[dir1] == 1 ){    // low dir1 edge is a domain boundary
   face0.push_back(Patch::FaceType(minus[dir1]));
  }  
  if ( patchNeighborHigh[dir1] == 1 ) {  // high dir1 edge is a domain boundary
   face0.push_back(Patch::FaceType(plus[dir1]));
  }
  if ( patchNeighborLow[dir2] == 1 ){    // low dir2 edge is a domain boundary
   face0.push_back(Patch::FaceType(minus[dir2]));
  }  
  if ( patchNeighborHigh[dir2] == 1 ) {  // high dir2 edge is a domain boundary
   face0.push_back(Patch::FaceType(plus[dir2]));
  }
}

/*_________________________________________________________________
 Function~ remainingVectorComponent--
 Purpose~  returns the remaining vector component.
___________________________________________________________________*/  
int remainingVectorComponent(int dir1, int dir2)
{ 
  int dir3 = -9;
  if ((dir1 == 0 && dir2 == 1) || (dir1 == 1 && dir2 == 0) ){  // x, y
    dir3 = 2; // z
  }
  if ((dir1 == 0 && dir2 == 2) || (dir1 == 2 && dir2 == 0) ){  // x, z
    dir3 = 1; // y
  }
  if ((dir1 == 1 && dir2 == 2) || (dir1 == 2 && dir2 == 1) ){   // y, z
    dir3 = 0; //x
  }
  return dir3;
}

/*_________________________________________________________________
 Function~ lodiCellType--
 Purpose~  classify boundary cell c on 'face':
             LODI_SIDE   -- the neighbor (c - faceDirection) is interior
             LODI_EDGE   -- extra cell on the edge shared with one other
                            boundary face; edgeOffset points from c to
                            the diagonal interior cell
             LODI_CORNER -- extra cell on a domain corner; edgeOffset
                            points from c to the interior cell diagonally
                            across the corner
           Extra cells only exist on domain boundaries, so this matches
           the old getBoundaryEdges()/getEdgeCellIterator()/getCornerCells()
           decomposition of the face.
___________________________________________________________________*/
enum LodiCellType { LODI_SIDE, LODI_EDGE, LODI_CORNER };

static LodiCellType lodiCellType(const Patch* patch,
                                 const Patch::FaceType face,
                                 const IntVector& c,
                                 IntVector& edgeOffset)
{
  IntVector axes = patch->getFaceAxes( face );
  IntVector lo   = patch->getCellLowIndex();
  IntVector hi   = patch->getCellHighIndex();

  edgeOffset = IntVector(0,0,0) - patch->faceDirection( face );
  int nOutside = 0;

  //__________________________________
  //  For each transverse direction (tangent to the face, not the normal) where
  //  c lies outside [lo, hi), step edgeOffset one more cell inward.
  //  nOutside: 0 = side, 1 = edge, 2 = corner.
  for ( int i = 1; i <= 2; i++ ) {     // transverse directions
    int d = axes[i];

    if ( c[d] < lo[d] ) {              // below the interior: low-side extra cell
      edgeOffset[d] += 1;              // step up, into the interior
      nOutside++;
    }
    else if ( c[d] >= hi[d] ) {        // at/above hi (hi is exclusive): high-side extra cell
      edgeOffset[d] -= 1;              // step down, into the interior
      nOutside++;
    }
  }

  if ( nOutside == 0 ) {
    return LODI_SIDE;
  }
  if ( nOutside == 1 ) {
    return LODI_EDGE;
  }
  return LODI_CORNER;
}

/*_________________________________________________________________
 Function~ FaceDensity_LODI--
 Purpose~  Compute density in boundary cells on any face
___________________________________________________________________*/
int FaceDensity_LODI(const Patch* patch,
                     const Patch::FaceType face,
                     Iterator& boundPtr,
                     CCVariable<double>& rho_CC,
                     Lodi_localVars* lv,
                     const Vector& DX)
{
  cout_doing << "   FaceDensity_LODI  \t\t" << patch->getFaceName(face)<<endl;
  // bulletproofing
  if (!lv){
    throw InternalError("FaceDensityLODI: Lodi_localVars = null", __FILE__, __LINE__);
  }  
  
  std::vector<CCVariable<Vector> >& L = lv->Li;
  constCCVariable<double>& speedSound = lv->speedSound;
  constCCVariable<Vector>& vel_CC     = lv->vel_CC;  
  
/*`==========TESTING==========*/
#ifdef DELT_METHOD
  constCCVariable<double>& rho_old     = lv->rho_old;
  double delT = lv->delT; 
#endif
/*===========TESTING==========`*/
  
  IntVector axes = patch->getFaceAxes(face);
  int P_dir = axes[0];  // principal direction
  
  IntVector offset = patch->faceDirection(face);
  double plus_minus_one = (double) offset[P_dir];
  double dx = DX[P_dir];
  int nCells = 0;
  
  cout_dbg << "\n____________________density"<< endl;

  // only the cells of this LODI child (boundPtr)
  for ( boundPtr.reset(); !boundPtr.done(); boundPtr++ ) {
    IntVector c = *boundPtr;
    nCells += 1;

    IntVector edgeOffset;
    LodiCellType cellType = lodiCellType( patch, face, c, edgeOffset );

    //__________________________________
    //    E D G E S  -- on boundaryFaces only
    if ( cellType == LODI_EDGE ) {
      rho_CC[c] = rho_CC[c + edgeOffset];
      continue;
    }

    //__________________________________
    // C O R N E R S  -- copy the diagonal interior cell, same as edges
    if ( cellType == LODI_CORNER ) {
      rho_CC[c] = rho_CC[c + edgeOffset];
      continue;
    }

    //__________________________________
    //    S I D E
    IntVector in = c - offset;

    if (lv->vol_frac[in] < d_MIN_VOL_FRAC) {   // trace material: zero gradient
      rho_CC[c] = rho_CC[in];
      continue;
    }

    double vel_norm = vel_CC[in][P_dir];
    double C        = speedSound[in];
    
    double term1 = L[2][in][P_dir]/(vel_norm + d_SMALL_NUM);
    double term2 = L[5][in][P_dir]/(vel_norm + C);
    double term3 = L[1][in][P_dir]/(vel_norm - C);
/*`==========TESTING==========*/
    double drho_dx =  term1 + (term2 + term3)/(C * C); 
    
//    double drho_dx = (term1 + (term2 + term3))/(C * C); 
/*===========TESTING==========`*/ 
        
    rho_CC[c] = rho_CC[in] + plus_minus_one * dx * drho_dx;
    
    #if 0
    cout_dbg << " c " << c << " in " << in << " rho_CC[c] "<< rho_CC[c] 
         << " drho_dx " << drho_dx << " rho_CC[in] " << rho_CC[in]<<endl;
    #endif
/*`==========TESTING==========*/
#ifdef DELT_METHOD
    cout << "    " << c << "\t rho (gradient Calc): " << rho_CC[c];
    rho_CC[c] = rho_old[c] - delT * (L[2][in][P_dir] + 0.5 * ( L[5][in][P_dir] + L[1][in][P_dir]))/(C*C);
    cout << "    rho (delT Calc): " << rho_CC[c] <<  " rho_old " << rho_old[c] << endl;
#endif
/*===========TESTING==========`*/
  }
  return nCells;
}

/*_________________________________________________________________
 Function~ FaceVel_LODI--
 Purpose~  Compute velocity in boundary cells on face
___________________________________________________________________*/
int FaceVel_LODI(const Patch* patch,
                 Patch::FaceType face,
                 Iterator& boundPtr,
                 CCVariable<Vector>& vel_CC,
                 Lodi_localVars* lv,
                 const Vector& DX,
                 MaterialManagerP& materialManager)                     

{
  cout_doing << "   FaceVel_LODI  \t\t" << patch->getFaceName(face) << endl;
  // bulletproofing
  if (!lv){
    throw InternalError("FaceVelLODI: Lodi_localVars = null", __FILE__, __LINE__);
  }
     
  // shortcuts       
  std::vector<CCVariable<Vector> >& L = lv->Li;      
  constCCVariable<double>& rho_CC     = lv->rho_CC;
  constCCVariable<double>& speedSound = lv->speedSound;
  
 /*`==========TESTING==========*/
#ifdef DELT_METHOD
  constCCVariable<Vector>& vel_old    = lv->vel_old;
  double delT = lv->delT; 
#endif
/*===========TESTING==========`*/
  
  IntVector dir= patch->getFaceAxes(face);                 
  int P_dir = dir[0];  // principal direction
  int dir1  = dir[1];  // transverse
  int dir2  = dir[2];  // transvers
  
  IntVector offset = patch->faceDirection(face);
  double plus_minus_one = (double) offset[P_dir];
  double dx = DX[P_dir];
  int nCells = 0;


  cout_dbg << "____________________velocity"<< endl;

  // only the cells of this LODI child (boundPtr)
  for ( boundPtr.reset(); !boundPtr.done(); boundPtr++ ) {
    IntVector c = *boundPtr;
    nCells += 1;

    IntVector edgeOffset;
    LodiCellType cellType = lodiCellType( patch, face, c, edgeOffset );

    //__________________________________
    //    E D G E S  -- on boundaryFaces only
    if ( cellType == LODI_EDGE ) {
      vel_CC[c] = vel_CC[c + edgeOffset];
      continue;
    }

    //__________________________________
    // C O R N E R S  -- copy the diagonal interior cell, same as edges
    if ( cellType == LODI_CORNER ) {
      vel_CC[c] = vel_CC[c + edgeOffset];
      continue;
    }

    //__________________________________
    //    S I D E
    IntVector in = c - offset;

    if (lv->vol_frac[in] < d_MIN_VOL_FRAC) {   // trace material: zero gradient
      vel_CC[c] = vel_CC[in];
      continue;
    }

    double vel_norm = vel_CC[in][P_dir];
    double C = speedSound[in];
    
    // normal direction velocity
    double term1 = L[5][in][P_dir]/(vel_norm + C);
    double term2 = L[1][in][P_dir]/(vel_norm - C);
    double dvel_norm_dx = (1.0/(rho_CC[in] * C) ) * (term1 - term2);
     
    // transverse velocities
    double dvel_dir1_dx = L[3][in][P_dir]/(vel_norm + d_SMALL_NUM);
    double dvel_dir2_dx = L[4][in][P_dir]/(vel_norm + d_SMALL_NUM);
    
    vel_CC[c][P_dir] = vel_norm         + plus_minus_one * dx * dvel_norm_dx;
    vel_CC[c][dir1]  = vel_CC[in][dir1] + plus_minus_one * dx * dvel_dir1_dx;
    vel_CC[c][dir2]  = vel_CC[in][dir2] + plus_minus_one * dx * dvel_dir2_dx;
    
    #if 0
    cout_dbg << " c " << c << " in " << in << " vel_CC[c] "   << vel_CC[c][P_dir]
             << " dvel_dx " << dvel_norm_dx << " vel_CC[in] " << vel_CC[in][P_dir]<<endl;
    #endif         
/*`==========TESTING==========*/
#ifdef DELT_METHOD
    cout << "    " << c << "\t vel (gradient calc): " << vel_CC[c][P_dir];

    vel_CC[c][P_dir] = vel_old[c][P_dir] - delT * (0.5 * ( L[5][in][P_dir] - L[1][in][P_dir]))/(rho_CC[c] * C); 
    vel_CC[c][dir1]  = 0.0;
    vel_CC[c][dir2]  = 0.0;
    
    cout << "    vel (delT calc): " << vel_CC[c][P_dir] <<  " vel_old " << vel_old[c][P_dir] << endl;
#endif
/*===========TESTING==========`*/

  }
  return nCells;
} //end of the function FaceVelLODI() 

/*_________________________________________________________________
 Function~ FaceTemp_LODI--
 Purpose~  Compute temperature in boundary cells on faces
___________________________________________________________________*/
int FaceTemp_LODI(const Patch* patch,
             const Patch::FaceType face,
             Iterator& boundPtr,
             CCVariable<double>& temp_CC,
             Lodi_localVars* lv, 
             const Vector& DX,
             MaterialManagerP& materialManager)
{
  cout_doing << "   FaceTemp_LODI \t\t" <<patch->getFaceName(face)<< endl; 
  
  // bulletproofing
  if (!lv){
    throw InternalError("FaceTempLODI: Lodi_localVars = null", __FILE__, __LINE__);
  } 
  // shortcuts  
  std::vector<CCVariable<Vector> >& L = lv->Li;
  constCCVariable<double>& speedSound= lv->speedSound;
  constCCVariable<double>& gamma     = lv->gamma;
  constCCVariable<double>& rho_CC    = lv->rho_CC;
  constCCVariable<Vector>& vel_CC   = lv->vel_CC;

 /*`==========TESTING==========*/
#ifdef DELT_METHOD
  constCCVariable<double>& temp_old    = lv->temp_old;
  double delT = lv->delT;
#endif 
/*===========TESTING==========`*/
              
  IntVector axes = patch->getFaceAxes(face);
  int P_dir = axes[0];  // principal direction
  double dx = DX[P_dir];
  int nCells = 0;
  
  IntVector offset = patch->faceDirection(face);
  double plus_minus_one = (double) offset[P_dir];
  cout_dbg << "\n____________________Temp"<< endl;

  // only the cells of this LODI child (boundPtr)
  for ( boundPtr.reset(); !boundPtr.done(); boundPtr++ ) {
    IntVector c = *boundPtr;
    nCells += 1;

    IntVector edgeOffset;
    LodiCellType cellType = lodiCellType( patch, face, c, edgeOffset );

    //__________________________________
    //    E D G E S  -- on boundaryFaces only
    if ( cellType == LODI_EDGE ) {
      temp_CC[c] = temp_CC[c + edgeOffset];
      continue;
    }

    //__________________________________
    // C O R N E R S  -- copy the diagonal interior cell, same as edges
    if ( cellType == LODI_CORNER ) {
      temp_CC[c] = temp_CC[c + edgeOffset];
      continue;
    }

    //__________________________________
    //    S I D E
    IntVector in = c - offset;

    if (lv->vol_frac[in] < d_MIN_VOL_FRAC) {   // trace material: zero gradient
      temp_CC[c] = temp_CC[in];
      continue;
    }

    double C        = speedSound[in];
    double vel_norm = vel_CC[in][P_dir];
    
    double term1 = temp_CC[in]/(rho_CC[in] * C * C);
    double term2 = L[2][in][P_dir]/(vel_norm + d_SMALL_NUM);
    double term3 = ( gamma[in] - 1.0);
    double term4 = L[5][in][P_dir]/(vel_norm + C);
    double term5 = L[1][in][P_dir]/(vel_norm - C);
    double dtemp_dx = term1 * (-term2 + term3 * (term4 + term5) ); // potential error James
    // double dtemp_dx = -(temp_CC[in]/rho_CC[in]) * term2
    //                 + term1 * term3 * (term4 + term5);
    
    temp_CC[c] = temp_CC[in] + plus_minus_one * dx * dtemp_dx;
   
    #if 0
    cout_dbg << " c " << c << " in " << in << " temp_CC[c] "<< temp_CC[c]
             << " dtemp_dx " << dtemp_dx << " temp_CC[in] " << temp_CC[in] << endl;
    #endif    
/*`==========TESTING==========*/

#ifdef DELT_METHOD
    cout << "    " << c << "\t temp (gradient calc): " << temp_CC[c];
    term1 = temp_CC[in]/(rho_CC[in] * C * C);
    
    temp_CC[c] = temp_old[c] - delT * term1 * ( -L[2][in][P_dir] + 0.5 * (gamma[in] - 1.0) * (L[5][in][P_dir] + L[1][in][P_dir]) ) ;
    cout << "    temp (delT calc) " << temp_CC[c] <<  " temp_old " << temp_old[c] << endl;
#endif
/*===========TESTING==========`*/
  }
  return nCells;
} //end of function FaceTempLODI()  


/* ______________________________________________________________________ 
 Function~  FacePress_LODI--
 Purpose~   Back out the pressure See Table 6 of Sutherland and Kennedy
______________________________________________________________________  */
int FacePress_LODI(const Patch* patch,
                    CCVariable<double>& press_CC,
                    std::vector<CCVariable<double> >& rho_micro,
                    MaterialManagerP& materialManager,
                    Patch::FaceType face,
                    Iterator& boundPtr,
                    Lodi_localVars* lv)
{
  cout_doing << "   FacePress_LODI \t\t" <<patch->getFaceName(face)<< endl;
  // bulletproofing
  if (!lv){
    throw InternalError("FacePress_LODI: Lodi_localVars = null", __FILE__, __LINE__);
  }

  std::vector<CCVariable<Vector> >& L = lv->Li;
 
  
  Vector DX =patch->dCell();
  IntVector axes = patch->getFaceAxes(face);
  int P_dir = axes[0];  // principal direction

 /*`==========TESTING==========*/
#ifdef DELT_METHOD
  constCCVariable<double>& press_old    = lv->press_old;
  double delT = lv->delT;
#endif 
/*===========TESTING==========`*/
  
  IntVector offset = patch->faceDirection(face);
  double plus_minus_one = (double) offset[P_dir];
  double dx = DX[P_dir];
  int nCells = 0;
  cout_dbg << "\n____________________press"<< endl;

  // only the cells of this LODI child (boundPtr)
  for ( boundPtr.reset(); !boundPtr.done(); boundPtr++ ) {
    IntVector c = *boundPtr;
    nCells += 1;

    IntVector edgeOffset;
    LodiCellType cellType = lodiCellType( patch, face, c, edgeOffset );

    //__________________________________
    //    E D G E S  -- on boundaryFaces only
    if ( cellType == LODI_EDGE ) {
      press_CC[c] = press_CC[c + edgeOffset];
      continue;
    }

    //__________________________________
    // C O R N E R S  -- copy the diagonal interior cell, same as edges
    if ( cellType == LODI_CORNER ) {
      press_CC[c] = press_CC[c + edgeOffset];
      continue;
    }

    //__________________________________
    //    S I D E
    IntVector in = c - offset;

    if (lv->vol_frac[in] < d_MIN_VOL_FRAC) {   // trace LODI matl: zero gradient
      press_CC[c] = press_CC[in];
      continue;
    }

    double vel_norm = lv->vel_CC[in][P_dir];
    double C = lv->speedSound[in];
    
    double term1 = L[5][in][P_dir]/(vel_norm + C);
    double term2 = L[1][in][P_dir]/(vel_norm - C);
    double dpress_dx = term1 + term2;

    press_CC[c] = press_CC[in] + plus_minus_one * dx * dpress_dx; 
    
    #if 0    
    cout_dbg << " c " << c << " in " << in << " press_CC[c] "<< press_CC[c] 
             << " dpress_dx " << dpress_dx << " press_CC[in] " << press_CC[in]<<endl;
    #endif
/*`==========TESTING==========*/
#ifdef DELT_METHOD
    cout << "    " << c << "\t press (gradient Calc): " << press_CC[c];
    
    press_CC[c] = press_old[c] - delT * 0.5 * (L[5][in][P_dir] + L[1][in][P_dir]);
    
    cout << "    press (delT calc): " << press_CC[c] <<  " press_old " << press_old[c] << endl;
#endif
/*===========TESTING==========`*/
  }
  return nCells;
} 
   
}  // using namespace Uintah
