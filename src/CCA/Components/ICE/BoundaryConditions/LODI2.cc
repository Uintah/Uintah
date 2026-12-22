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

#include <CCA/Components/ICE/BoundaryConditions/LODI2.h>
#include <CCA/Components/ICE/BoundaryConditions/C_BC_driver.h>
#include <CCA/Components/ICE/Materials/ICEMaterial.h>
#include <CCA/Ports/Scheduler.h>
#include <Core/Exceptions/ProblemSetupException.h>
#include <Core/Grid/BoundaryConditions/BCUtils.h>
#include <Core/Grid/BoundaryConditions/BCData.h>
#include <Core/Grid/BoundaryConditions/BCDataArray.h>
#include <Core/Grid/BoundaryConditions/BCGeomBase.h>
#include <Core/Grid/DbgOutput.h>
#include <Core/Grid/Grid.h>
#include <Core/Grid/MaterialManager.h>
#include <Core/Grid/Variables/CellIterator.h>
#include <Core/Grid/Task.h>
#include <Core/Grid/Variables/VarTypes.h>
#include <Core/Math/MinMax.h>
#include <Core/Parallel/Parallel.h>
#include <Core/Util/DebugStream.h>

using Uintah::ICE_Tasks::TaskName;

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

//__________________________________
//  What LODI computes in one task: the cell variables and Li terms
class LodiState : public CustomBC_TaskState {
public:
  Lodi_localVars lv;
};

// name of a LODI region whose <Face> has no name attribute: the default
// BCGeomBase::getBCName() returns, so setup and run time agree
static const string unknownRegion = "NotSet";

//__________________________________
//  input helpers, defined below, used by the constructor
static bool findLodiFaces( ProblemSpecP             bc_ps,
                           Lodi_globalVars*         global,
                           vector<Patch::FaceType>& regionFace,
                           vector<string>&          regionName,
                           vector<int>&             matl_index );

static void readLodiBlock( ProblemSpecP     lodi_ps,
                           Lodi_globalVars* global );

static void checkFarFields( const Lodi_globalVars*         global,
                            const vector<Patch::FaceType>& regionFace,
                            const vector<string>&          regionName );

static void printFarFields( const Lodi_globalVars*         global,
                            const vector<Patch::FaceType>& regionFace,
                            const vector<string>&          regionName );

static void readLodiMaterial( ProblemSpecP       lodi_ps,
                              MaterialManagerP&  materialManager,
                              const vector<int>& matl_index,
                              Lodi_globalVars*   global );

static bool savingLiTerms( ProblemSpecP prob_spec );

/* ______________________________________________________________________
 Function~  LodiBC--
 Purpose~   reads in the lodi parameters and sets which boundaries are
            lodi.  The factory makes a LodiBC only when a face uses
            BCType var = "LODI".
 ______________________________________________________________________  */
LodiBC::LodiBC( const ProblemSpecP & prob_spec,
                MaterialManagerP   & materialManager ) :
  CustomBC( "LODI", materialManager ),
  d_lodi()
{
  Lodi_globalVars* global = &d_lodi;

  ProblemSpecP phys_cons_ps = prob_spec->findBlock("PhysicalConstants");

  if(phys_cons_ps){
    phys_cons_ps->require("gravity",global->d_gravity);
  } else {
    global->d_gravity=Vector(0,0,0);
  }

  ProblemSpecP grid_ps= prob_spec->findBlock("Grid");
  ProblemSpecP bc_ps  = grid_ps->findBlock("BoundaryConditions");

  vector<int>             matl_index;
  vector<Patch::FaceType> regionFace;      // every LODI <Face> block: its face
  vector<string>          regionName;      // and its name

  bool usingLodi = findLodiFaces( bc_ps, global, regionFace, regionName, matl_index );

  if ( !usingLodi ) {
    throw InternalError( "LodiBC: no face uses LODI", __FILE__, __LINE__ );
  }

  ProblemSpecP lodi_ps = bc_ps->findBlock("LODI");

  if (!lodi_ps) {
    string warn="ERROR:\n Inputs:Boundary Conditions: Cannot find LODI block";
    throw ProblemSetupException(warn, __FILE__, __LINE__);
  }

  readLodiBlock(    lodi_ps, global );
  
  checkFarFields(   global, regionFace, regionName );
  
  printFarFields(   global, regionFace, regionName );
  
  readLodiMaterial( lodi_ps, materialManager, matl_index, global );

  global->saveLiTerms = savingLiTerms( prob_spec );

  proc0cout << "\n WARNING:  LODI boundary conditions are "
            << " NOT set during the problem initialization \n " <<endl;
}

//______________________________________________________________________
//
LodiBC::~LodiBC()
{
}


/* ______________________________________________________________________
 Function~  faceNameToType--
 Purpose~   convert a Face side="..." attribute ("x-", "x+", ...) to the
            matching Patch::FaceType, same mapping used below for LodiFaces.
 ______________________________________________________________________  */
static Patch::FaceType faceNameToType( const std::string& faceName )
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
static Patch::FaceType faceAttributeToType( std::map<std::string, std::string>& faceAttr )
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
static bool readLodiFaceVar( const ProblemSpecP& lodi_ps,
                             const std::string&  tagName,
                             T*   defaultValue,
                             bool faceSet[],
                             T    faceValue[],
                             std::map<std::string, T>& regionValue )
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

      if ( name == unknownRegion ) {                 // would match every unnamed region
        string warn = "ERROR:\n Inputs:LODI Boundary Conditions: <" + tagName + " name=\"" + name
                    + "\">: the name \"" + unknownRegion + "\" is reserved for <Face> blocks without a name";
        throw ProblemSetupException(warn, __FILE__, __LINE__);
      }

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

      if ( faceSet[face] ) {                         // each face may be set once
        string warn = "ERROR:\n Inputs:LODI Boundary Conditions: <" + tagName + " face=\"" + attr["face"]
                    + "\"> is specified more than once";
        throw ProblemSetupException(warn, __FILE__, __LINE__);
      }

      faceValue[face] = value;
      faceSet[face]   = true;
    }

    // no attribute: the default for every LODI face, where allowed
    else {
      if ( defaultValue == nullptr ) {
        string warn = "ERROR:\n Inputs:LODI Boundary Conditions: <" + tagName + "> must carry a "
                    + "face=\"...\" or a name=\"...\" attribute; vel_infinity and rho_infinity have no default "
                    + "for every LODI face";
        throw ProblemSetupException(warn, __FILE__, __LINE__);
      }

      if ( foundDefault ) {                          // the default may be set once
        string warn = "ERROR:\n Inputs:LODI Boundary Conditions: <" + tagName + "> with no attribute "
                    + "(the default for every LODI face) is specified more than once";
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
            -> default.  The vel/rho far field is used only when both
            resolve, and only where the flow is inflow.
 ______________________________________________________________________  */
void Lodi_globalVars::getRegionFarFieldValues( const Patch::FaceType face,
                                               const std::string&    regionName,
                                               LodiFarFieldValues&   farField ) const
{
  //__________________________________
  //  press_infinity (always resolvable, see the LodiBC constructor)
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
  //  vel/rho far field (used only where the flow is inflow)
  bool velSet = true;
  bool rhoSet = true;

  map<string,Vector>::const_iterator v = vel_infinity_region.find( regionName );

  if ( v != vel_infinity_region.end() ) {       // region: <vel_infinity name="...">
    farField.vel = v->second;
  }
  else if ( vel_infinity_faceSet[face] ) {      // face: <vel_infinity face="...">
    farField.vel = vel_infinity_face[face];
  }
  else {                                        // unset: no vel far field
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
  else {                                        // unset: no rho far field
    farField.rho  = 0.0;
    rhoSet = false;
  }

  farField.hasVelRhoFarField = ( velSet && rhoSet );
}

/* ______________________________________________________________________
 Function~  findLodiFaces--
 Purpose~   scan the <Face> blocks for LODI BCs: store the LODI faces in
            global->LodiFaces and each LODI <Face> block's face and name
            (unknownRegion when unnamed).  Returns whether any face uses LODI.
 ______________________________________________________________________  */
static bool findLodiFaces( ProblemSpecP             bc_ps,
                           Lodi_globalVars*         global,
                           vector<Patch::FaceType>& regionFace,
                           vector<string>&          regionName,
                           vector<int>&             matl_index )
{
  bool usingLodi = false;

  for( ProblemSpecP face_ps = bc_ps->findBlock( "Face" ); face_ps != nullptr; face_ps=face_ps->findNextBlock( "Face" ) ) {
    map<string,string> face;
    face_ps->getAttributes(face);
    bool isALodiFace = false;
    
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

      if (bc_type["var"] == "LODI" && !isALodiFace) {  // first LODI <BCType> in this <Face>
        usingLodi = true;
        isALodiFace = true;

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

  return usingLodi;
}

/* ______________________________________________________________________
 Function~  readLodiBlock--
 Purpose~   read sigma, Li_scale and press/vel/rho_infinity from <LODI>
 ______________________________________________________________________  */
static void readLodiBlock( ProblemSpecP     lodi_ps,
                           Lodi_globalVars* global )
{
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
}

/* ______________________________________________________________________
 Function~  regionDescription--
 Purpose~   'face xminus region "inletA"' for error messages
 ______________________________________________________________________  */
static string regionDescription( const Patch::FaceType face,
                                 const string&         name )
{
  string where = "face " + Patch::getFaceName( face );

  if ( name != unknownRegion ) {
    where = where + " region \"" + name + "\"";
  }

  return where;
}

/* ______________________________________________________________________
 Function~  regionHasNameTag--
 Purpose~   whether far-field tag 'tagName' has a name="..." entry for
            region 'name'
 ______________________________________________________________________  */
static bool regionHasNameTag( const Lodi_globalVars* global,
                              const string&          tagName,
                              const string&          name )
{
  if ( tagName == "press_infinity" ) {
    return global->press_infinity_region.count( name ) == 1;
  }

  if ( tagName == "vel_infinity" ) {
    return global->vel_infinity_region.count( name ) == 1;
  }

  return global->rho_infinity_region.count( name ) == 1;
}

/* ______________________________________________________________________
 Function~  checkFarFields--
 Purpose~   bulletproofing of the far-field inputs against the LODI regions
 ______________________________________________________________________  */
static void checkFarFields( const Lodi_globalVars*         global,
                            const vector<Patch::FaceType>& regionFace,
                            const vector<string>&          regionName )
{
  //__________________________________
  //  bulletproofing: every name="..." must be a LODI region
  vector< const map<string,double>* > dRegions;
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
  //  far field is fixed.  LodiBC::setScalar_CC rebuilds the boundary density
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
                  " The density far field divides by the boundary-normal velocity when the boundary\n"
                  " density is reconstructed (LodiBC::setScalar_CC), so any rho_infinity different from the\n"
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
      string warn = "ERROR:\n Inputs:LODI Boundary Conditions: " + regionDescription( regionFace[r], regionName[r] )
                  + " has no <press_infinity>; specify one with no attribute (the default "
                  + "for every LODI face), one with face=\"...\" for the face, or one with "
                  + "name=\"...\" for the region";
      throw ProblemSetupException(warn, __FILE__, __LINE__);
    }
  }

  //__________________________________
  //  bulletproofing: a face="..." tag must be on a face that uses LODI,
  //  and at least one LODI region on that face must use it
  vector< string >      faceTags;
  vector< const bool* > faceSet;

  faceTags.push_back( "press_infinity" );
  faceSet.push_back( global->press_infinity_faceSet );

  faceTags.push_back( "vel_infinity" );
  faceSet.push_back( global->vel_infinity_faceSet );

  faceTags.push_back( "rho_infinity" );
  faceSet.push_back( global->rho_infinity_faceSet );

  for ( unsigned int t = 0; t < faceTags.size(); t++ ) {
    for ( int f = 0; f < Patch::numFaces; f++ ) {

      if ( !faceSet[t][f] ) {
        continue;
      }

      bool onLodiFace = false;
      bool used       = false;

      for ( unsigned int r = 0; r < regionName.size(); r++ ) {

        if ( regionFace[r] == f ) {
          onLodiFace = true;

          if ( !regionHasNameTag( global, faceTags[t], regionName[r] ) ) {  // not overridden by name
            used = true;
          }
        }
      }

      string tag = "<" + faceTags[t] + " face=\"...\"> on face " + Patch::getFaceName( (Patch::FaceType) f );

      if ( !onLodiFace ) {
        string warn = "ERROR:\n Inputs:LODI Boundary Conditions: " + tag
                    + ": that face has no <Face> block that uses LODI";
        throw ProblemSetupException(warn, __FILE__, __LINE__);
      }

      if ( !used ) {
        string warn = "ERROR:\n Inputs:LODI Boundary Conditions: " + tag
                    + " is never used: every LODI region on that face has its own name=\"...\" tag";
        throw ProblemSetupException(warn, __FILE__, __LINE__);
      }
    }
  }

  //__________________________________
  //  bulletproofing: the press_infinity default must be used by some region
  if ( global->press_infinity_default ) {
    bool used = false;

    for ( unsigned int r = 0; r < regionName.size(); r++ ) {

      if ( !regionHasNameTag( global, "press_infinity", regionName[r] ) &&
           !global->press_infinity_faceSet[ regionFace[r] ] ) {
        used = true;
      }
    }

    if ( !used ) {
      string warn = "ERROR:\n Inputs:LODI Boundary Conditions: <press_infinity> with no attribute (the default "
                    "for every LODI face) is never used: every LODI region has a face=\"...\" or "
                    "name=\"...\" press_infinity";
      throw ProblemSetupException(warn, __FILE__, __LINE__);
    }
  }

  //__________________________________
  //  bulletproofing: vel_infinity and rho_infinity work as a pair; one
  //  without the other would be silently ignored
  for ( unsigned int r = 0; r < regionName.size(); r++ ) {
    const Patch::FaceType face = regionFace[r];

    bool velSet = ( regionHasNameTag( global, "vel_infinity", regionName[r] ) || global->vel_infinity_faceSet[face] );
    bool rhoSet = ( regionHasNameTag( global, "rho_infinity", regionName[r] ) || global->rho_infinity_faceSet[face] );

    if ( velSet != rhoSet ) {
      string has     = "<vel_infinity>";
      string missing = "<rho_infinity>";

      if ( rhoSet ) {
        has     = "<rho_infinity>";
        missing = "<vel_infinity>";
      }

      string warn = "ERROR:\n Inputs:LODI Boundary Conditions: " + regionDescription( face, regionName[r] )
                  + " has a " + has + " but no " + missing + ".  The far field relaxes toward both "
                  + "vel_infinity and rho_infinity; specify both or neither";
      throw ProblemSetupException(warn, __FILE__, __LINE__);
    }
  }
}

/* ______________________________________________________________________
 Function~  printFarFields--
 Purpose~   print the far-field values of every LODI region
 ______________________________________________________________________  */
static void printFarFields( const Lodi_globalVars*         global,
                            const vector<Patch::FaceType>& regionFace,
                            const vector<string>&          regionName )
{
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

    if ( farField.hasVelRhoFarField ) {  // vel and rho far field both set
      proc0cout << "  vel/rho far field (applied at inflow cells): vel = " << farField.vel << "  rho = " << farField.rho;
    }
    else {                              // vel or rho far field unset
      proc0cout << "  no vel/rho far field";
    }

    proc0cout << "\n";
  }

  proc0cout << endl;
}

/* ______________________________________________________________________
 Function~  readLodiMaterial--
 Purpose~   read the LODI material and check it against the LODI BCs
 ______________________________________________________________________  */
static void readLodiMaterial( ProblemSpecP       lodi_ps,
                              MaterialManagerP&  materialManager,
                              const vector<int>& matl_index,
                              Lodi_globalVars*   global )
{
  ProblemSpecP params = lodi_ps;
  Material* matl = materialManager->parseAndLookupMaterial(params, "material");
  global->iceMatl_indx = matl->getDWIndex();
    
  //__________________________________
  //  bulletproofing
  vector<int>::const_iterator iter;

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
}

/* ______________________________________________________________________
 Function~  savingLiTerms--
 Purpose~   true if the DataArchiver saves any of Li1..Li5
 ______________________________________________________________________  */
static bool savingLiTerms( ProblemSpecP prob_spec )
{
  bool saveLi = false;
  ProblemSpecP DA_ps = prob_spec->findBlock("DataArchiver");

  for( ProblemSpecP child = DA_ps->findBlock( "save" ); child != nullptr; child = child->findNextBlock( "save" ) ) {
    map<string,string> var_attr;
    child->getAttributes(var_attr);

    if( var_attr["label"] == "Li1" ||
        var_attr["label"] == "Li2" ||
        var_attr["label"] == "Li3" ||
        var_attr["label"] == "Li4" ||
        var_attr["label"] == "Li5" ) {
      saveLi = true;
    }
  }

  return saveLi;
}

//______________________________________________________________________
//  true if one of this patch's boundary faces is a LODI face
static bool patchHasLodiFace( const Patch*           patch,
                              const Lodi_globalVars* gv )
{
  vector<Patch::FaceType> bf;
  patch->getBoundaryFaces( bf );

  for ( unsigned int i = 0; i < bf.size(); i++ ) {
    if ( isLodiFace( patch, bf[i], gv ) ) {
      return true;
    }
  }

  return false;
}

/* ______________________________________________________________________
 Function~  addRequires--
 Purpose~   add the requires of the LODI BCs to task t; they depend on
            which task t is
 ______________________________________________________________________  */
void LodiBC::addRequires( Task                 * t,
                          const TaskName         where,
                          ICELabel             * lb,
                          const MaterialSubset * ice_matls,
                          const bool             /* recursiveTask */ ) const
{
  const Lodi_globalVars* global = &d_lodi;

  Ghost::GhostType  gn  = Ghost::None;
  Task::MaterialDomainSpec oims = Task::OutOfDomain;  //outside of ice matlSet.
  MaterialSubset* press_matl = scinew MaterialSubset();
  press_matl->add(0);
  press_matl->addReference();

  Task::WhichDW whichDW = Task::NewDW;
  bool setsLodi = false;

  if(where == TaskName::EqPress){
    setsLodi = true;
    t->requiresVar(Task::OldDW, lb->vel_CCLabel,       ice_matls, gn);
    // press_equil_CC, rho_CC, speedSound: computed by this task
#ifdef DELT_METHOD
    t->requiresVar(Task::OldDW, lb->press_CCLabel, press_matl, oims, gn,0);
#endif
  }
  else if(where == TaskName::velFC_Exchange){
    setsLodi = false;
  }
  else if(where == TaskName::update_press_CC){
    setsLodi = true;
    // press_CC: computed by this task
    t->requiresVar(Task::OldDW, lb->vel_CCLabel,       ice_matls, gn);
    t->requiresVar(Task::NewDW, lb->rho_CCLabel,       ice_matls, gn);
    t->requiresVar(Task::NewDW, lb->speedSound_CCLabel,ice_matls, gn);
#ifdef DELT_METHOD
    t->requiresVar(Task::OldDW, lb->press_CCLabel, press_matl, oims, gn,0);
#endif
  }
  else if(where == TaskName::implicitPressureSolve){
    setsLodi = true;
    t->requiresVar(Task::OldDW, lb->vel_CCLabel,        ice_matls, gn);
    t->requiresVar(Task::NewDW, lb->speedSound_CCLabel, ice_matls, gn);
    t->requiresVar(Task::NewDW, lb->rho_CCLabel,        ice_matls, gn);
#ifdef DELT_METHOD
    t->requiresVar(Task::OldDW, lb->press_CCLabel, press_matl, oims, gn,0);
#endif
  }
  else if(where == TaskName::imp_update_press_CC){
    setsLodi = true;
    whichDW  = Task::ParentNewDW;
    // press_CC: computed by this task, in the sub-scheduler NewDW
    t->requiresVar(Task::ParentOldDW, lb->vel_CCLabel,        ice_matls, gn);
    t->requiresVar(Task::ParentNewDW, lb->speedSound_CCLabel, ice_matls, gn);
    t->requiresVar(Task::ParentNewDW, lb->rho_CCLabel,        ice_matls, gn);
#ifdef DELT_METHOD
    t->requiresVar(Task::ParentOldDW, lb->press_CCLabel, press_matl, oims, gn,0);
#endif
  }
  else if(where == TaskName::CC_Exchange){
    setsLodi = true;
    t->requiresVar(Task::NewDW, lb->press_CCLabel,     press_matl,oims,gn, 0);
    t->requiresVar(Task::NewDW, lb->rho_CCLabel,       ice_matls, gn);
    t->requiresVar(Task::NewDW, lb->gammaLabel,        ice_matls, gn);
    t->requiresVar(Task::NewDW, lb->speedSound_CCLabel,ice_matls, gn);
#ifdef DELT_METHOD
    t->requiresVar(Task::OldDW, lb->rho_CCLabel, ice_matls, gn);
    t->requiresVar(Task::OldDW, lb->temp_CCLabel, ice_matls, gn);
    t->requiresVar(Task::OldDW, lb->vel_CCLabel,  ice_matls, gn);
#endif

    t->computesVar(lb->vel_CC_XchangeLabel);
    t->computesVar(lb->temp_CC_XchangeLabel);
  }
  else if(where == TaskName::Advection){
    setsLodi = true;
    // vel_CC, rho_CC, speedSound: required by this task
    t->requiresVar(Task::NewDW, lb->press_CCLabel,     press_matl,oims,gn, 0);
    t->requiresVar(Task::NewDW, lb->gammaLabel,        ice_matls, gn);
#ifdef DELT_METHOD
    t->requiresVar(Task::OldDW, lb->rho_CCLabel, ice_matls, gn);
    t->requiresVar(Task::OldDW, lb->temp_CCLabel,ice_matls, gn);
    t->requiresVar(Task::OldDW, lb->vel_CCLabel, ice_matls, gn);
#endif
  }else{
    throw InternalError("ERROR:ICE: LodiBC::addRequires: no preprocessing for this task ("+to_string( where )+")", __FILE__, __LINE__);
  }

  //__________________________________
  //   All tasks Lodi faces require(maxMach_<face>)
  if(setsLodi){

    cout_doing<< "Doing LodiBC::addRequires: \t\t" <<t->getName() << " " << where << endl;

    // previous time step's vol_frac: available in every LODI task, including
    // EqPress where the new one is computed by the task itself.
    // implicitPressureSolve never calls LodiBC::preprocess, so it doesn't need it.
    if (where != TaskName::implicitPressureSolve) {
      Task::WhichDW oldDW = (where == TaskName::imp_update_press_CC) ? Task::ParentOldDW : Task::OldDW;
      t->requiresVar(oldDW, lb->vol_frac_CCLabel, ice_matls, gn);
    }

    vector<Patch::FaceType>::const_iterator f ;

    for( f = global->LodiFaces.begin();
         f !=global->LodiFaces.end(); ++f) {
      const VarLabel* V_Label = getMaxMach_face_VarLabel(*f, lb);
      t->requiresVar(whichDW,V_Label, ice_matls);
    }

    if(global->saveLiTerms && where == TaskName::Advection){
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
 Function~  preprocess--
 Purpose~   get data from dw, compute Li.  getVars has already left out
            the tasks and materials that don't set LODI.
______________________________________________________________________ */
void LodiBC::preprocess( const CustomBC_TaskInfo & info,
                         CustomBC_TaskState      * state ) const
{
  DataWarehouse        * old_dw = info.old_dw;
  DataWarehouse        * new_dw = info.new_dw;
  ICELabel             * lb     = info.lb;
  const Patch          * patch  = info.patch;
  const TaskName         where  = info.where;
  Lodi_localVars       * lv     = &static_cast<LodiState*>( state )->lv;
  const Lodi_globalVars* gv     = &d_lodi;
  MaterialManagerP materialManager = d_materialManager;

  cout_doing << "LodiBC::preprocess on patch "<<patch->getID()<< endl;

  Material* matl = materialManager->getMaterial(gv->iceMatl_indx);
  int indx = matl->getDWIndex();
  Ghost::GhostType  gn  = Ghost::None;

#ifdef DELT_METHOD
  delt_vartype delT;
  const Level* level   = patch->getLevel();
  old_dw->get(delT, lb->delTLabel,level);
  lv->delT = delT;
#endif

  //__________________________________
  //    Equilibration pressure  ICE & MPMICE
  if(where == TaskName::EqPress){
    old_dw->get(lv->vel_CC,    lb->vel_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->press_CC,  lb->press_equil_CCLabel, 0,  patch,gn,0);
    new_dw->get(lv->rho_CC,    lb->rho_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->speedSound,lb->speedSound_CCLabel, indx,patch,gn,0);
#ifdef DELT_METHOD
    old_dw->get(lv->press_old,   lb->press_CCLabel,       0,patch,gn,0);
#endif
  }

  //__________________________________
  //    update pressure (explicit and implicit)
  else if(where == TaskName::update_press_CC){
    old_dw->get(lv->vel_CC,     lb->vel_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->press_CC,   lb->press_CCLabel,      0,   patch,gn,0);
    new_dw->get(lv->rho_CC,     lb->rho_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->speedSound, lb->speedSound_CCLabel, indx,patch,gn,0);
#ifdef DELT_METHOD
    old_dw->get(lv->press_old,   lb->press_CCLabel,       0,patch,gn,0);
#endif
  }
  else if(where == TaskName::imp_update_press_CC){      // old_dw/new_dw are the parent DWs
    DataWarehouse* sub_new_dw = new_dw->getOtherDataWarehouse(Task::NewDW);
    old_dw->get(lv->vel_CC,     lb->vel_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->rho_CC,     lb->rho_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->speedSound, lb->speedSound_CCLabel, indx,patch,gn,0);
    sub_new_dw->get(lv->press_CC,lb->press_CCLabel,      0,  patch,gn,0);
#ifdef DELT_METHOD
    old_dw->get(lv->press_old,   lb->press_CCLabel,       0,patch,gn,0);
#endif
  }

  //__________________________________
  //    cc_ Exchange
  else if(where == TaskName::CC_Exchange){
    new_dw->get(lv->vel_CC,     lb->vel_CC_XchangeLabel,indx,patch,gn,0);
    new_dw->get(lv->press_CC,   lb->press_CCLabel,      0,   patch,gn,0);
    new_dw->get(lv->rho_CC,     lb->rho_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->gamma,      lb->gammaLabel,         indx,patch,gn,0);
    new_dw->get(lv->speedSound, lb->speedSound_CCLabel, indx,patch,gn,0);
#ifdef DELT_METHOD
    old_dw->get(lv->vel_old,   lb->vel_CCLabel,        indx,patch,gn,0);
    old_dw->get(lv->temp_old,  lb->temp_CCLabel,       indx,patch,gn,0);
#endif
  }

  //__________________________________
  //    Advection
  else if(where == TaskName::Advection){
    new_dw->get(lv->rho_CC,    lb->rho_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->vel_CC,    lb->vel_CCLabel,        indx,patch,gn,0);
    new_dw->get(lv->speedSound,lb->speedSound_CCLabel, indx,patch,gn,0);
    new_dw->get(lv->gamma,     lb->gammaLabel,         indx,patch,gn,0);
    new_dw->get(lv->press_CC,  lb->press_CCLabel,      0,   patch,gn,0);
#ifdef DELT_METHOD
    old_dw->get(lv->rho_old,   lb->rho_CCLabel,        indx,patch,gn,0);
    old_dw->get(lv->vel_old,   lb->vel_CCLabel,        indx,patch,gn,0);
    old_dw->get(lv->temp_old,  lb->temp_CCLabel,       indx,patch,gn,0);
#endif
  } else{
    throw InternalError("ERROR:ICE: LodiBC::preprocess: no preprocessing for this task ("+to_string( where )+")", __FILE__, __LINE__);
  }

  old_dw->get(lv->vol_frac, lb->vol_frac_CCLabel, indx, patch, gn, 0);

  //__________________________________
  //  Li1..Li5 at boundary cells.  Saved Li (Advection) go straight into the DW
  const bool hasLodiFace = patchHasLodiFace( patch, gv );
  const bool saveLi      = ( gv->saveLiTerms && where == TaskName::Advection );

  if( !hasLodiFace && !saveLi ){
    return;
  }

  // Saved Li are zeroed: they are output over the whole patch.  Temporary Li
  // are not: the Face*_LODI functions read Li only at the cells computeLi fills.
  if( saveLi ){
    new_dw->allocateAndPut(lv->Li[1], lb->LODI_BC_Li1Label, indx,patch);
    new_dw->allocateAndPut(lv->Li[2], lb->LODI_BC_Li2Label, indx,patch);
    new_dw->allocateAndPut(lv->Li[3], lb->LODI_BC_Li3Label, indx,patch);
    new_dw->allocateAndPut(lv->Li[4], lb->LODI_BC_Li4Label, indx,patch);
    new_dw->allocateAndPut(lv->Li[5], lb->LODI_BC_Li5Label, indx,patch);

    for (int i = 1; i <= 5; i++){
      lv->Li[i].initialize(Vector(0.0,0.0,0.0));
    }
  }
  else{
    for (int i = 1; i <= 5; i++){
      new_dw->allocateTemporary(lv->Li[i], patch);
    }
  }

  if( !hasLodiFace ){        // Advection computes Li1..Li5 on every patch
    return;
  }

  const bool recursion = ( where == TaskName::imp_update_press_CC );   // semi-implicit pressure solve

  computeLi( lv,
             patch,
             new_dw,
             lb,
             indx,
             gv,
             recursion );
}

/* ______________________________________________________________________ 
 Function~  getMaxMach_face_VarLabel--   
 Purpose~   returns varLabel for maxMach_<xminus.....zplus>
 ______________________________________________________________________  */
const VarLabel* getMaxMach_face_VarLabel( const Patch::FaceType face,
                                          const ICELabel*       lb )
{
  switch ( face ) {
    case Patch::xminus: return lb->maxMach_xminusLabel;
    case Patch::xplus:  return lb->maxMach_xplusLabel;
    case Patch::yminus: return lb->maxMach_yminusLabel;
    case Patch::yplus:  return lb->maxMach_yplusLabel;
    case Patch::zminus: return lb->maxMach_zminusLabel;
    case Patch::zplus:  return lb->maxMach_zplusLabel;
    default:
      break;
  }

  throw InternalError("getMaxMach_face_VarLabel: invalid face " + Patch::getFaceName(face), __FILE__, __LINE__);
}

/* ______________________________________________________________________ 
 Function~  isLodiFace--   
 Purpose~   returns true if this face of the patch is a domain boundary
            that uses LODI (global->LodiFaces, read from the inputs)
 ______________________________________________________________________  */
bool isLodiFace( const Patch*           patch,
                 const Patch::FaceType  face,
                 const Lodi_globalVars* gv )
{
  if ( gv == nullptr || patch->getBCType( face ) != Patch::None ) {   // not a domain boundary
    return false;
  }

  for ( unsigned int i = 0; i < gv->LodiFaces.size(); i++ ) {
    if ( gv->LodiFaces[i] == face ) {
      return true;
    }
  }

  return false;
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
bool isLodiChild( const Patch*          patch,
                  const Patch::FaceType face,
                  const int             child,
                  const int             matl )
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
 Purpose~   LODI boundary cells on 'face', without edges and corners, so
            (cell - faceDirection) is interior.  Searches iceMatl and matl 0
            (pressure BCs); a cell may appear twice, so callers must be
            idempotent per cell.  With gv, farField[i] is the far field of
            cells[i].
 ______________________________________________________________________  */
void getLodiFaceCells( const Patch*            patch,
                       const Patch::FaceType   face,
                       const int               iceMatl,
                       std::vector<IntVector>& cells,
                       const Lodi_globalVars*           gv /* = nullptr */,
                       std::vector<LodiFarFieldValues>* farField /* = nullptr */ )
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

    for ( int child = 0; child < numChildren; child++ ) {       // childe loop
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

      for ( boundPtr.reset(); !boundPtr.done(); boundPtr++ ) {    // boundaryCells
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
        }  // on side
      }  // boundaryCells
    }  // child
  }  //matl
}

/*__________________________________________________________________
 Function~ oneSidedDifference_offsets-
 Purpose: utility function that computes offsets for 
          one-sided differencing
____________________________________________________________________*/
void oneSidedDifference_offsets( const Patch::FaceType face,
                                 const int             P_dir,
                                 IntVector             R_offset,
                                 IntVector             L_offset )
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
inline void characteristic_source_terms( const IntVector      dir,
                                         const Vector         grav,
                                         const double         rho_CC,
                                         const double         speedSound,
                                         std::vector<double>& s )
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
 Function~ debugging_Li-- prints the source terms and the final L1..L5
           of cell c with the formula Li() used for each.  Keep the
           formulas in step with Li().
____________________________________________________________________*/
void debugging_Li( const IntVector            c,
                   const std::vector<double>& s,
                   const LodiFaceVars&        faceVars,
                   const LodiCellVars&        cell,
                   const LodiFarFieldValues&  farField,
                   double L1,
                   double L2,
                   double L3,
                   double L4,
                   double L5 )
{
  const IntVector       dir        = faceVars.dir;
  const Patch::FaceType face       = faceVars.face;
  const double          speedSound = cell.speedSound;
  const Vector          vel_CC     = cell.vel;

  int n_dir = dir[0];
  double normalVel = vel_CC[n_dir];
  double Mach = fabs(vel_CC.length()/speedSound);

  ios::fmtflags   oldFlags     = cout.flags();
  std::streamsize oldPrecision = cout.precision();
  cout.setf(ios::scientific,ios::floatfield);
  cout.precision(10);

  //__________________________________
  //  minus or plus face; inflow when u_n points into the domain
  const bool minusFace = ( face == Patch::xminus || face == Patch::yminus || face == Patch::zminus );
  const bool inflow    = ( minusFace && normalVel >= 0 ) || ( !minusFace && normalVel <= 0 );

  cout << " \n ----------------- " << c << "  " << Patch::getFaceName( face ) << "  Mach " << Mach << endl;
  cout << " characteristic source terms (Sutherland & Kennedy Table 4)" << endl;

  string s_L2 = " normalVel * (drho_dx - dp_dx/speedSoundsqr) ";
  string s_L3 = " normalVel * dVel_dx[dir[1]];  ";
  string s_L4 = " normalVel * dVel_dx[dir[2]];  ";

  cout << "s[1] = "<< s[1] << "  0.5 * (s_press - rho_CC * speedSound * s_mom[P_dir] ) "<< endl;
  cout << "s[2] = "<< s[2] << "  -s_press/(speedSound * speedSound);                     " << endl;
  cout << "s[3] = "<< s[3] << "  s_mom[dir[1]];                                          " << endl;
  cout << "s[4] = "<< s[4] << "  s_mom[dir[2]];                                          " << endl;
  cout << "s[5] = "<< s[5] << "  0.5 * (s_press + rho_CC * speedSound * s_mom[P_dir] )  " << endl;

  cout << "\n final L values" << endl;

  //__________________________________
  //  Subsonic non-reflective inflow
  if ( inflow && Mach < 1.0 && !farField.hasVelRhoFarField ) {
    cout << " SUBSONIC INFLOW:  minusFace " << minusFace << endl;
    cout << "L1 = minusFace ? L1 : s[1]             " << L1 << endl;
    cout << "L2 = s[2];                             " << L2 << endl;
    cout << "L3 = s[3];                             " << L3 << endl;
    cout << "L4 = s[4];                             " << L4 << endl;
    cout << "L5 = minusFace ? s[5] : L5             " << L5 << endl;
  }

  //__________________________________
  //  Subsonic inflow relaxed toward the vel/rho far field
  if ( inflow && Mach < 1.0 && farField.hasVelRhoFarField ) {
    cout << " SUBSONIC INFLOW, far field vel " << farField.vel << " rho " << farField.rho
         << ":  minusFace " << minusFace << endl;
    cout << "   velRelax = sigma * rho * c^2 * (1-M^2) * (normalVel - vel_infinity[n_dir]) / domainLength[n_dir]" << endl;
    cout << "   rhoRelax = sigma * c * (1-M^2) * (rho - rho_infinity) / domainLength[n_dir]" << endl;
    cout << "L1 = minusFace ? L1 : s[1] - velRelax  " << L1 << endl;
    cout << "L2 = s[2] + rhoRelax                   " << L2 << endl;
    cout << "L3 = s[3];                             " << L3 << endl;
    cout << "L4 = s[4];                             " << L4 << endl;
    cout << "L5 = minusFace ? s[5] + velRelax : L5  " << L5 << endl;
  }

  //__________________________________
  //  Subsonic non-reflective outflow
  if ( !inflow && Mach < 1.0 ) {
    cout << " SUBSONIC OUTFLOW:  minusFace " << minusFace << endl;
    cout << "L1   "<< L1
         << "  minusFace ? L1 : 0.5 * K * (press - p_infinity)/domainLength[n_dir] + s[1] " << endl;
    cout << "L2   " << L2 <<" " << s_L2 << endl;
    cout << "L3   " << L3 <<" " << s_L3 << endl;
    cout << "L4   " << L4 <<" " << s_L4 << endl;
    cout << "L5   " << L5
         << "  minusFace ? 0.5 * K * (press - p_infinity)/domainLength[n_dir] + s[5] : L5 " << endl;
  }

  //__________________________________
  //  Supersonic non-reflective inflow
  //  see Thompson II pg 453
  if ( inflow && Mach > 1.0 ) {
    cout << " SUPER SONIC inflow " << endl;
    cout << " L1 = s[1] " << L1 << endl;
    cout << " L2 = s[2] " << L2 << endl;
    cout << " L3 = s[3] " << L3 << endl;
    cout << " L4 = s[4] " << L4 << endl;
    cout << " L5 = s[5] " << L5 << endl;
  }

  //__________________________________
  //  Supersonic non-reflective outflow
  //if ( !inflow && Mach > 1.0 ) {
  //}   do nothing see Thompson II pg 453

  cout.flags( oldFlags );
  cout.precision( oldPrecision );
}

/*__________________________________________________________________
 Function~ Li-- do the actual work of computing di
 Reference:  Sutherland & Kennedy (2003), see the top of this file
____________________________________________________________________*/
inline void Li( std::vector<CCVariable<Vector>>& L,
                const LodiFaceVars&              faceVars,
                const IntVector&                 c,
                const LodiFarFieldValues&        farField,
                const std::vector<double>&       s,
                const LodiCellVars&              cell )
{
  // short names, so the equations below read as in Sutherland & Kennedy
  const IntVector        dir          = faceVars.dir;
  const Patch::FaceType  face         = faceVars.face;
  const Vector           domainLength = faceVars.domainLength;
  const double           maxMach      = faceVars.maxMach;
  const Lodi_globalVars* gv           = faceVars.gv;

  const double press      = cell.press;
  const double speedSound = cell.speedSound;
  const double rho        = cell.rho;
  const Vector vel_CC     = cell.vel;
  const double drho_dx    = cell.drho_dx;
  const double dp_dx      = cell.dp_dx;
  const Vector dVel_dx    = cell.dVel_dx;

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
  //  minus or plus face; inflow when u_n points into the domain
  const bool minusFace = ( face == Patch::xminus || face == Patch::yminus || face == Patch::zminus );
  const bool inflow    = ( minusFace && normalVel >= 0 ) || ( !minusFace && normalVel <= 0 );

  //__________________________________
  //  Subsonic non-reflective inflow
  if ( inflow && Mach < 1.0 ) {

    // the incoming acoustic wave: L5 on a minus face, L1 on a plus face
    if ( minusFace ) {
      L5 = s[5];
    }
    else {
      L1 = s[1];
    }

    L2 = s[2];
    L3 = s[3];
    L4 = s[4];

    //__________________________________
    //
    if (farField.hasVelRhoFarField) {  // vel and rho far field both set
      double mFactor = 1.0 - Mach * Mach;

      // Normal velocity relaxation on the incoming acoustic wave.
      // Drives u_n toward vel_infinity[n_dir] using the same sigma and (1-M^2) weighting as outflow.
      double velRelax = gv->sigma * rho * speedSoundsqr * mFactor
                      * (normalVel - farField.vel[n_dir]) / domainLength[n_dir];

      if ( minusFace ) {
        L5 += velRelax;
      }
      else {
        L1 -= velRelax;
      }

      // Density relaxation on the incoming entropy wave.
      // Drives rho toward rho_infinity so the inflow mass flux approaches rho_infinity*vel_infinity.
      double rhoRelax = gv->sigma * speedSound * mFactor
                      * (rho - farField.rho) / domainLength[n_dir];
      L2 += rhoRelax;
    }
  }

  //__________________________________
  // Subsonic non-reflective outflow
  else if ( !inflow && Mach < 1.0 ) {
    // term1 = sigma*c*(1-M^2)*(p-p_infinity) / (2*L), i.e. Sutherland & Kennedy Eq. 8-9
    // verbatim (K carries sigma*c*(1-M^2); the 0.5 here is their "/2L", not a duplicate
    // of the 0.5 folded into L1/L5's own definition above).
    double term1 = 0.5 * K * (press - p_infinity)/domainLength[n_dir];

    // the incoming acoustic wave: L5 on a minus face, L1 on a plus face
    if ( minusFace ) {
      L5 = term1 + s[5];
    }
    else {
      L1 = term1 + s[1];
    }
  }
  
  //__________________________________
  //  Supersonic non-reflective inflow
  //  see Thompson II pg 453
  else if ( inflow && Mach > 1.0 ) {
    L1 = s[1];
    L2 = s[2];
    L3 = s[3];
    L4 = s[4];
    L5 = s[5]; 
  }

  //__________________________________
  //  Supersonic non-reflective outflow
  //  if ( !inflow && Mach > 1.0 ) {
  //  }   do nothing see Thompson II pg 453
  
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
        debugging_Li( c,
                      s,
                      faceVars,
                      cell,
                      farField,
                      L1,
                      L2,
                      L3,
                      L4,
                      L5 );

        cout << " press " << press << " p_infinity " << p_infinity
             << " outflow term 0.5*K*(press - p_infinity)/domainLength "
             << 0.5 * K * (press - p_infinity)/domainLength[n_dir] << endl;
      }  // if(dbgCells)
    }  // dbgCells loop
  }
} 

/*__________________________________________________________________
 Function~ computeLi--
 Purpose~  compute Li's at one cell inward using upwind first-order 
           differenceing scheme
____________________________________________________________________*/
void computeLi( Lodi_localVars*        lv,
                const Patch*           patch,
                DataWarehouse*         new_dw,
                const ICELabel*        lb,
                const int              indx,
                const Lodi_globalVars* user_inputs,
                const bool             recursion )
{
  std::vector<CCVariable<Vector>>& L          = lv->Li;
  const CCVariable<double>&        rho        = lv->rho_CC;
  const CCVariable<double>&        press      = lv->press_CC;
  const CCVariable<Vector>&        vel        = lv->vel_CC;
  const CCVariable<double>&        speedSound = lv->speedSound;

  Vector dx = patch->dCell();
  
  // Characteristic Length of the overall domain
  Vector domainLength;
  const Level* level = patch->getLevel();
  GridP grid = level->getGrid();
  grid->getLength(domainLength, "minusExtraCells");
  
  Vector grav = user_inputs->d_gravity;

  vector<double> s(6);                     // characteristic source terms, reused for every cell

  //__________________________________
  // Iterate over the faces encompassing the domain
  vector<Patch::FaceType>::const_iterator iter;
  vector<Patch::FaceType> bf;
  
  patch->getBoundaryFaces(bf);

  
  for (iter  = bf.begin(); iter != bf.end(); ++iter){       // boundaryFace
    Patch::FaceType face = *iter;
    
    if (isLodiFace(patch, face, user_inputs) ) {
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
      // get the maxMach for that face
      DataWarehouse* pNewDW;

      if( recursion ) {  // implicit: maxMach is in the parent DW
        pNewDW = new_dw->getOtherDataWarehouse(Task::ParentNewDW);
      }
      else {
        pNewDW = new_dw;
      }

      const VarLabel* V_Label = getMaxMach_face_VarLabel(face, lb);

      max_vartype maxMach;
      pNewDW->get(maxMach, V_Label, level, indx);
      
      IntVector offset = patch->faceDirection(face);
      
      //__________________________________
      //  compute Li one cell in from the face, only
      //  behind the LODI portion(s) of the face
      vector<IntVector>    lodiCells;
      vector<LodiFarFieldValues> lodiFarField;
      
      getLodiFaceCells( patch, 
                        face, 
                        user_inputs->iceMatl_indx, 
                        lodiCells, 
                        user_inputs, 
                        &lodiFarField );

      LodiFaceVars faceVars;
      faceVars.face         = face;
      faceVars.dir          = dir;
      faceVars.domainLength = domainLength;
      faceVars.maxMach      = maxMach;
      faceVars.gv           = user_inputs;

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
        
        characteristic_source_terms(dir, grav, rho[c], speedSound[c], s);

        LodiCellVars cellVars;
        cellVars.press      = press[c];
        cellVars.speedSound = speedSound[c];
        cellVars.rho        = rho[c];
        cellVars.vel        = vel[c];
        cellVars.drho_dx    = drho_dx;
        cellVars.dp_dx      = dp_dx;
        cellVars.dVel_dx    = dVel_dx;

        Li( L,
            faceVars,
            c,
            lodiFarField[i],
            s,
            cellVars );

      }  // lodiCells loop 
    }  // is Lodi face
  }  // loop over faces
}// end of function
   
  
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
static LodiCellType lodiCellType( const Patch*          patch,
                                  const Patch::FaceType face,
                                  const IntVector&      c,
                                  IntVector&            edgeOffset )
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
 Function~ lodiFaceGeometry--
 Purpose~  face axes, outward direction and normal cell size of a face
___________________________________________________________________*/
LodiFaceGeom lodiFaceGeometry( const Patch*          patch,
                               const Patch::FaceType face )
{
  LodiFaceGeom geom;
  geom.dir          = patch->getFaceAxes( face );
  geom.P_dir        = geom.dir[0];
  geom.offset       = patch->faceDirection( face );
  geom.plusMinusOne = (double) geom.offset[geom.P_dir];
  geom.dx           = patch->dCell()[geom.P_dir];

  return geom;
}

/*_________________________________________________________________
 Function~  LodiBC::setScalar_CC (Density)--
 Purpose~  Compute density in boundary cells on any face
___________________________________________________________________*/
int LodiBC::setScalar_CC( const Patch          * patch,
                          const Patch::FaceType  face,
                          CCVariable<double>   & rho_CC,
                          const string         & desc,
                          Iterator             & boundPtr,
                          const string         & /* bcKind */,
                          const double           /* bcValue */,
                          CustomBC_TaskState   * state ) const
{
  if( desc != "Density" ){
    return 0;
  }
  cout_doing << "   LodiBC::setScalar_CC (Density) \t\t" << patch->getFaceName(face) << endl;

  Lodi_localVars* lv = &static_cast<LodiState*>( state )->lv;
  
  std::vector<CCVariable<Vector> >& L = lv->Li;
  constCCVariable<double>& speedSound = lv->speedSound;
  constCCVariable<Vector>& vel_CC     = lv->vel_CC;  
  
/*`==========TESTING==========*/
#ifdef DELT_METHOD
  constCCVariable<double>& rho_old     = lv->rho_old;
  double delT = lv->delT; 
#endif
/*===========TESTING==========`*/
  
  const LodiFaceGeom geom           = lodiFaceGeometry( patch, face );
  const int          P_dir          = geom.P_dir;
  const IntVector    offset         = geom.offset;
  const double       plus_minus_one = geom.plusMinusOne;
  const double       dx             = geom.dx;

  int nCells = 0;
  
  cout_dbg << "\n____________________density"<< endl;

  // only the cells of this LODI child (boundPtr)
  for ( boundPtr.reset(); !boundPtr.done(); boundPtr++ ) {
    IntVector c = *boundPtr;
    nCells += 1;

    IntVector edgeOffset;
    LodiCellType cellType = lodiCellType( patch, face, c, edgeOffset );

    //__________________________________
    //    E D G E S  and  C O R N E R S  -- copy the diagonal interior cell
    if ( cellType != LODI_SIDE ) {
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
 Function~  LodiBC::setVelocity_CC--
 Purpose~  Compute velocity in boundary cells on face
___________________________________________________________________*/
int LodiBC::setVelocity_CC( const Patch          * patch,
                            const Patch::FaceType  face,
                            CCVariable<Vector>   & vel_CC,
                            const string         & desc,
                            Iterator             & boundPtr,
                            const string         & /* bcKind */,
                            const Vector         & /* bcValue */,
                            CustomBC_TaskState   * state ) const
{
  if( desc != "Velocity" ){
    return 0;
  }
  cout_doing << "   LodiBC::setVelocity_CC \t\t" << patch->getFaceName(face) << endl;

  Lodi_localVars* lv = &static_cast<LodiState*>( state )->lv;
     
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
  
  const LodiFaceGeom geom           = lodiFaceGeometry( patch, face );
  const int          P_dir          = geom.P_dir;
  const IntVector    offset         = geom.offset;
  const double       plus_minus_one = geom.plusMinusOne;
  const double       dx             = geom.dx;
  const int          dir1           = geom.dir[1];   // transverse
  const int          dir2           = geom.dir[2];

  int nCells = 0;


  cout_dbg << "____________________velocity"<< endl;

  // only the cells of this LODI child (boundPtr)
  for ( boundPtr.reset(); !boundPtr.done(); boundPtr++ ) {
    IntVector c = *boundPtr;
    nCells += 1;

    IntVector edgeOffset;
    LodiCellType cellType = lodiCellType( patch, face, c, edgeOffset );

    //__________________________________
    //    E D G E S  and  C O R N E R S  -- copy the diagonal interior cell
    if ( cellType != LODI_SIDE ) {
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
 Function~  LodiBC::setTemperature_CC--
 Purpose~  Compute temperature in boundary cells on faces
___________________________________________________________________*/
int LodiBC::setTemperature_CC( const Patch          * patch,
                               const Patch::FaceType  face,
                               CCVariable<double>   & temp_CC,
                               Iterator             & boundPtr,
                               const string         & /* bcKind */,
                               const double           /* bcValue */,
                               CustomBC_TaskState   * state ) const
{
  cout_doing << "   LodiBC::setTemperature_CC \t\t" << patch->getFaceName(face) << endl;

  Lodi_localVars* lv = &static_cast<LodiState*>( state )->lv;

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
              
  const LodiFaceGeom geom           = lodiFaceGeometry( patch, face );
  const int          P_dir          = geom.P_dir;
  const IntVector    offset         = geom.offset;
  const double       plus_minus_one = geom.plusMinusOne;
  const double       dx             = geom.dx;

  int nCells = 0;

  cout_dbg << "\n____________________Temp"<< endl;

  // only the cells of this LODI child (boundPtr)
  for ( boundPtr.reset(); !boundPtr.done(); boundPtr++ ) {
    IntVector c = *boundPtr;
    nCells += 1;

    IntVector edgeOffset;
    LodiCellType cellType = lodiCellType( patch, face, c, edgeOffset );

    //__________________________________
    //    E D G E S  and  C O R N E R S  -- copy the diagonal interior cell
    if ( cellType != LODI_SIDE ) {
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
 Function~  LodiBC::setPressure_CC--
 Purpose~   Back out the pressure See Table 6 of Sutherland and Kennedy
______________________________________________________________________  */
int LodiBC::setPressure_CC( const Patch          * patch,
                            const Patch::FaceType  face,
                            CCVariable<double>   & press_CC,
                            Iterator             & boundPtr,
                            const string         & /* bcKind */,
                            const double           /* bcValue */,
                            CustomBC_TaskState   * state ) const
{
  cout_doing << "   LodiBC::setPressure_CC \t\t" << patch->getFaceName(face) << endl;

  Lodi_localVars* lv = &static_cast<LodiState*>( state )->lv;

  std::vector<CCVariable<Vector> >& L = lv->Li;
 
  
  const LodiFaceGeom geom           = lodiFaceGeometry( patch, face );
  const int          P_dir          = geom.P_dir;
  const IntVector    offset         = geom.offset;
  const double       plus_minus_one = geom.plusMinusOne;
  const double       dx             = geom.dx;

 /*`==========TESTING==========*/
#ifdef DELT_METHOD
  constCCVariable<double>& press_old    = lv->press_old;
  double delT = lv->delT;
#endif 
/*===========TESTING==========`*/
  
  int nCells = 0;

  cout_dbg << "\n____________________press"<< endl;

  // only the cells of this LODI child (boundPtr)
  for ( boundPtr.reset(); !boundPtr.done(); boundPtr++ ) {
    IntVector c = *boundPtr;
    nCells += 1;

    IntVector edgeOffset;
    LodiCellType cellType = lodiCellType( patch, face, c, edgeOffset );

    //__________________________________
    //    E D G E S  and  C O R N E R S  -- copy the diagonal interior cell
    if ( cellType != LODI_SIDE ) {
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
   
//______________________________________________________________________
//  LodiBC
//______________________________________________________________________

//______________________________________________________________________
//
bool LodiBC::handles( const string & bcKind ) const
{
  return ( bcKind == "LODI" );
}

/*______________________________________________________________________
 Function~  getVars--
 Purpose~   LODI isn't set in the FC exchange, nor on the other materials
            in the CC exchange and advection
______________________________________________________________________ */
unique_ptr<CustomBC_TaskState>
LodiBC::getVars( const CustomBC_TaskInfo & info ) const
{
  const TaskName where    = info.where;
  const bool     lodiMatl = ( info.indx == d_lodi.iceMatl_indx );

  if( where == TaskName::velFC_Exchange ){
    return nullptr;
  }
  else if( ( where == TaskName::CC_Exchange || where == TaskName::Advection ) && !lodiMatl ){
    return nullptr;
  }
  return make_unique<LodiState>();
}

//______________________________________________________________________
//
bool LodiBC::isPressureDirichlet() const
{
  return true;
}

//______________________________________________________________________
//
bool LodiBC::needsXchangeVars() const
{
  return true;
}

//______________________________________________________________________
//
bool LodiBC::isLodiFace( const Patch          * patch,
                         const Patch::FaceType  face ) const
{
  bool onLodiFace = Uintah::isLodiFace( patch, face, &d_lodi );
  return onLodiFace;
}

/* _____________________________________________________________________
 Function~  scheduleTasks--
 Purpose~   compute the maxMach on the LODI faces, from the old timestep
_____________________________________________________________________*/
void LodiBC::scheduleTasks( SchedulerP        & sched,
                            const LevelP      & level,
                            const MaterialSet * ice_matls,
                            ICELabel          * lb )
{
  printSchedule( level, cout_doing, "LodiBC::scheduleTasks (maxMach)" );

  Task* t = scinew Task( "LodiBC::maxMach", this, &LodiBC::maxMach, lb );

  t->requiresVar( Task::OldDW, lb->vel_CCLabel,        Ghost::None );
  t->requiresVar( Task::OldDW, lb->speedSound_CCLabel, Ghost::None );

  for( size_t i = 0; i < d_lodi.LodiFaces.size(); i++ ){
    const VarLabel* V_Label = getMaxMach_face_VarLabel( d_lodi.LodiFaces[i], lb );
    t->computesVar( V_Label, ice_matls->getUnion() );
  }
  sched->addTask( t, level->eachPatch(), ice_matls );
}

/* _____________________________________________________________________
 Function~  maxMach--
 Purpose~   the max mach number on each LODI face.  Every patch computes
            a maxMach, even off the boundary: reduction variables can't
            use patch subsets yet.
_____________________________________________________________________*/
void LodiBC::maxMach( const ProcessorGroup *,
                      const PatchSubset    * patches,
                      const MaterialSubset * /* matls */,
                      DataWarehouse        * old_dw,
                      DataWarehouse        * new_dw,
                      ICELabel             * lb )
{
  const Level* level = getLevel( patches );

  for( int p = 0; p < patches->size(); p++ ){
    const Patch* patch = patches->get( p );

    printTask( patches, patch, cout_doing, "LodiBC::maxMach" );

    unsigned int numAllMatls = d_materialManager->getNumMatls();

    std::vector<constCCVariable<Vector> > vel_CC( numAllMatls );
    std::vector<constCCVariable<double> > speedSound( numAllMatls );

    for( unsigned int m = 0; m < numAllMatls; m++ ){
      Material* matl = d_materialManager->getMaterial( m );
      int indx = matl->getDWIndex();
      ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>( matl );

      if( ice_matl ){
        old_dw->get( vel_CC[m],     lb->vel_CCLabel,        indx, patch, Ghost::None, 0 );
        old_dw->get( speedSound[m], lb->speedSound_CCLabel, indx, patch, Ghost::None, 0 );
      }
    }

    //__________________________________
    //  maxMach on each LODI face, ICE matls only
    for( size_t f = 0; f < d_lodi.LodiFaces.size(); f++ ){
      Patch::FaceType face = d_lodi.LodiFaces[f];
      double maxMach = 0.0;

      if( !isLodiFace( patch, face ) ){
        continue;
      }

      // only the boundary cells in the LODI portion(s) of this face
      std::vector<IntVector> lodiCells;
      getLodiFaceCells( patch, face, d_lodi.iceMatl_indx, lodiCells );

      for( unsigned int m = 0; m < numAllMatls; m++ ){
        Material* matl = d_materialManager->getMaterial( m );
        int indx = matl->getDWIndex();
        ICEMaterial* ice_matl = dynamic_cast<ICEMaterial*>( matl );

        if( !ice_matl ){
          continue;
        }

        for( unsigned int i = 0; i < lodiCells.size(); i++ ){
          IntVector c = lodiCells[i];
          maxMach = Max( maxMach, vel_CC[m][c].length()/speedSound[m][c] );
        }

        const VarLabel* V_Label = getMaxMach_face_VarLabel( face, lb );

        new_dw->put( max_vartype( maxMach ), V_Label, level, indx );
      }
    }
  }
}

/* ---------------------------------------------------------------------
 Function~  setLodiBCs--
 Purpose~   set the LODI BCs before the other BCs, which then wipe out
            what LODI set in the corners and edges.
            -LODI is not set during the initialization, nor in the
             tasks where the LodiBC has no state.
            -LODI is applied per child, so it may cover a subset of a face
            Returns the number of cells set on each face.
 ---------------------------------------------------------------------  */
template<class T>
vector<int>
setLodiBCs( CCVariable<T>       & var_CC,
            const string        & desc,
            const Patch         * patch,
            const int             mat_id,
            customBC_globalVars * globalVars,
            customBC_localVars  * localVars,
            const bool            isNotInitialTimeStep )
{
  vector<int> nCellsLodi( Patch::numFaces, 0 );

  vector<Patch::FaceType> bf;
  patch->getBoundaryFaces( bf );

  for( size_t i = 0; i < bf.size(); i++ ){
    const Patch::FaceType face = bf[i];
    const int numChildren      = patch->getBCDataArray( face )->getNumberChildren( mat_id );

    for( int child = 0; child < numChildren; child++ ){
      T        bc_value{};
      string   bc_kind = "NotSet";
      Iterator bound_ptr;

      bool foundIterator =
        getIteratorBCValueBCKind<T>( patch, face, child, desc, mat_id,
                                     bc_value, bound_ptr, bc_kind );

      if( !foundIterator || !isLodiBC( globalVars, bc_kind ) ){
        continue;
      }

      CustomBC_TaskState* customState = nullptr;
      const CustomBC*     customBC    = findCustomBC( globalVars, localVars, bc_kind, customState );

      if( customBC && isNotInitialTimeStep ){
        nCellsLodi[face] += setCustomBC_CC( customBC, patch, face, var_CC, desc, bound_ptr,
                                             bc_kind, bc_value, customState );
      }
      else if( !isNotInitialTimeStep ){            // initialization: not set, cells left untouched
        nCellsLodi[face] += bound_ptr.size();
      }
    }
  }
  return nCellsLodi;
}


// the variables setLodiBCs is used with
template vector<int> setLodiBCs<double>( CCVariable<double>  &, const string &, const Patch *, const int,
                                         customBC_globalVars *, customBC_localVars *, const bool );
template vector<int> setLodiBCs<Vector>( CCVariable<Vector>  &, const string &, const Patch *, const int,
                                         customBC_globalVars *, customBC_localVars *, const bool );

//______________________________________________________________________
//  true if bcKind is handled by the LodiBC made by the factory
bool isLodiBC( const customBC_globalVars * gv,
               const string              & bcKind )
{
  const CustomBC* bc = findCustomBC( gv, bcKind );

  bool isLodi = ( dynamic_cast<const LodiBC*>( bc ) != nullptr );
  return isLodi;
}

//______________________________________________________________________
//  the LodiBC made by the factory; nullptr if no face uses LODI
const LodiBC *
findLodiBC( const customBC_globalVars * gv )
{
  const LodiBC* lodiBC = dynamic_cast<const LodiBC*>( findCustomBC( gv, "LODI" ) );
  return lodiBC;
}

}  // using namespace Uintah
