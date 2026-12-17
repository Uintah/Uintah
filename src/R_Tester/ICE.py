#!/usr/bin/env python3

from sys import argv, exit
from os import environ, system
from helpers.runSusTests_git import runSusTests, ignorePerformanceTests, getInputsDir
from helpers.modUPS import modUPS, modUPS2
#______________________________________________________________________
#  Modify the input files

the_dir = "%s/%s" % ( getInputsDir(),"ICE" )

riemann_1L_ups    = modUPS( the_dir,                       \
                             "riemann_sm.ups" ,            \
                             ["<maxTime>            0.0001      </maxTime>", \
                              "<outputInterval> 0.000025 </outputInterval>"])


advectAMR_perf_ups = modUPS2( the_dir, \
                               "advectAMR.ups", \
                               [("delete", "/Uintah_specification/DataAnalysis")] )

riemann_AMR_3L_ups = modUPS( the_dir,                       \
                             "riemann_AMR.ups" ,            \
                             ["<maxTime>            0.0001      </maxTime>", \
                              "<outputInterval> 0.000025 </outputInterval>"])

hotBlob_AMR_3L_ups = modUPS( the_dir,                       \
                             "hotBlob_AMR.ups",             \
                             ["<max_levels>3</max_levels>", \
                              "<filebase>AMR_HotBlob_3L.uda</filebase>"])

# use xmlstarlet el -v <ups> for xml paths
chanFlow_powerLaw_ups = modUPS2( the_dir,                       \
                                  "channelFlow_PowerLaw.ups",   \
                               [( "update", "/Uintah_specification/DataArchiver/filebase :powerLaw.uda" ),
                                ( "update", "/Uintah_specification/Grid/BoundaryConditions/include[@href='inputs/ICE/channelFlow.xml' and @section='inletVelocity']/@type :powerLawProfile" ),
                                ( "update", "/Uintah_specification/Grid/BoundaryConditions/Face[@side='x-']/BCType[@id='0' and @label='Velocity']/@var :powerLawProfile" ),
                                ( "update", "/Uintah_specification/CFD/ICE/customInitialization/include[@href='inputs/ICE/channelFlow.xml'and @section='initialization']/@type :powerLawProfile")
                               ] )

chanFlow_powerLaw2_ups = modUPS2( the_dir,                       \
                                  "channelFlow_PowerLaw.ups",   \
                               [( "update", "/Uintah_specification/DataArchiver/filebase :powerLaw2.uda" ),
                                ( "update", "/Uintah_specification/Grid/BoundaryConditions/include[@href='inputs/ICE/channelFlow.xml' and @section='inletVelocity']/@type :logLawProfile" ),
                                ( "update", "/Uintah_specification/Grid/BoundaryConditions/Face[@side='x-']/BCType[@id='0' and @label='Velocity']/@var :logLawProfile" ),
                                ( "update", "/Uintah_specification/CFD/ICE/customInitialization/include[@href='inputs/ICE/channelFlow.xml'and @section='initialization']/@type :powerLawProfile2")
                               ] )

chanFlow_logLaw_ups = modUPS2( the_dir,                       \
                                  "channelFlow_PowerLaw.ups",   \
                               [( "update", "/Uintah_specification/DataArchiver/filebase :logLaw.uda" ),
                                ( "update", "/Uintah_specification/Grid/BoundaryConditions/include[@href='inputs/ICE/channelFlow.xml' and @section='inletVelocity']/@type :logLawProfile" ),
                                ( "update", "/Uintah_specification/Grid/BoundaryConditions/Face[@side='x-']/BCType[@id='0' and @label='Velocity']/@var :logLawProfile" ),
                                ( "update", "/Uintah_specification/CFD/ICE/customInitialization/include[@href='inputs/ICE/channelFlow.xml'and @section='initialization']/@type :logLawProfile")
                               ] )
                               
impVortices_smag_ups      = modUPS2( the_dir,                   \
                                  "impVortices_turb.ups",         \
                               [( "update", "/Uintah_specification/DataArchiver/filebase :impVortex_Smag.uda" ),
                                ( "delete", "/Uintah_specification/CFD/ICE/turbulence[@model='Germano']" )
                               ] )
                               
impVortices_dyn_ups      = modUPS2( the_dir,                    \
                                  "impVortices_turb.ups",         \
                               [( "update", "/Uintah_specification/DataArchiver/filebase :impVortex_dynamic.uda" ),
                                ( "delete", "/Uintah_specification/CFD/ICE/turbulence[@model='Smagorinsky']" )
                               ] )

impAdvect_SineLodi_ups   = modUPS( the_dir,                     \
                                  "impAdvect-SineLodi.ups",     \
                               ["<outputInterval> 0.002 </outputInterval>"] )
#______________________________________________________________________
#  Test syntax: ( "folder name", "input file", # processors, "OS",["flags1","flag2"])
#
#  OS:  Linux, Darwin, or ALL
#
#  flags:
#       gpu:                        - run test if machine is gpu enabled
#       no_uda_comparison:          - skip the uda comparisons
#       no_memoryTest:              - skip all memory checks
#       no_restart:                 - skip the restart tests
#       no_dbg:                     - skip all debug compilation tests
#       no_opt:                     - skip all optimized compilation tests
#       no_cuda:                    - skip test if this is a cuda enable build
#       do_performance_test:        - Run the performance test, log and plot simulation runtime.
#                                     (You cannot perform uda comparsions with this flag set)
#       doesTestRun:                - Checks if a test successfully runs
#       abs_tolerance=[double]      - absolute tolerance used in comparisons
#       rel_tolerance=[double]      - relative tolerance used in comparisons
#       exactComparison             - set absolute/relative tolerance = 0  for uda comparisons
#       postProcessRun              - start test from an existing uda in the checkpoints directory.  Compute new quantities and save them in a new uda
#       startFromCheckpoint         - start test from checkpoint. (/home/rt/CheckPoints/..../testname.uda.000)
#       sus_options="string"        - Additional command line options for sus command
#       mpirun_options="string"     - Additional command line options for mpirun
#       compareUda_options="string" - Additional command line options for compare_uda
#       preProcessCmd="string"      - command run prior to running sus.  The command path must be defined with ADDTL_PATH
#                                     The command's final argument is the ups filename
#
#  Notes:
#  1) The "folder name" must be the same as input file without the extension.
#  2) Performance_tests are not run on a debug build.
#______________________________________________________________________

NIGHTLYTESTS = [   ("advect",             "advect.ups",              1, "All", ["exactComparison"]),
                   ("advectPeriodic",     "advect_periodic.ups",     8, "All", ["exactComparison"]),
                   ("advectScalar",       "advectScalar.ups",        4, "All", ["exactComparison"]),
                   ("riemann_1L",         riemann_1L_ups,            1, "All", ["exactComparison"]),
                   ("hotBlob2mat",        "hotBlob2mat.ups",         1, "All", ["exactComparison"]),
                   ("hotBlob2mat_sym",    "hotBlob2mat_sym.ups",     1, "All", ["exactComparison"]),
                   ("impAdvect",          "impAdvect.ups",           8, "All", ["exactComparison"]),
                   ("impAdvectPeriodic",  "impAdvect_periodic.ups",  8, "All", ["exactComparison"]),
                   ("impHotBlob",         "impHotBlob.ups",          1, "All", ["exactComparison"]),
                   ("hotBlob2mat8patch",  "hotBlob2mat8patch.ups",   8, "All", ["exactComparison"]),
                   ("waterAirOscillator", "waterAirOscillator.ups",  4, "All", ["exactComparison"]),
                   ("stagnationPoint",    "stagnationPoint.ups",     8, "All", ["exactComparison"]),
                   ("naturalConvection",    "naturalConvectionCavity_dx.ups",
                                                                     9, "All", ["exactComparison"]),
                   ("naturalConvection2mat","naturalConvectionCavity2mat_dx.ups",
                                                                     9, "All", ["exactComparison"])                                                 
              ]

DIFFUSION  = [     ("Poiseuille_XY", "CouettePoiseuille/XY.ups",     1, "All", ["exactComparison"]),         
                   ("Poiseuille_ZX", "CouettePoiseuille/ZX.ups",     1, "All", ["exactComparison"]),         
                   ("Poiseuille_YZ", "CouettePoiseuille/YZ.ups",     1, "All", ["exactComparison"]),         
                   ("Poiseuille_XY_freeSlip", "CouettePoiseuille/XY_freeSlip.ups", 
                                                                     1, "All", ["exactComparison"]),
                   ("rayleigh_dx",   "rayleigh_dx.ups",              1, "All", ["exactComparison"]),         
                   ("rayleigh_dy",   "rayleigh_dy.ups",              1, "All", ["exactComparison"]),         
                   ("rayleigh_dz",   "rayleigh_dz.ups",              1, "All", ["exactComparison"])          
              ]

BOUND_CONDS = [    ("Lodi_pulse",        "Lodi_pulse.ups",           8, "All", ["exactComparison"]),
                   ("Lodi_partialFace",  "Lodi_partialFace.ups",     8, "All", ["exactComparison"]),      # LODI on a subset of a face
                   ("stagnationPoint_LODI","stagnationPoint_LODI.ups",
                                                                     9, "All", ["exactComparison"]),      # inflow far field: default/face/name
                   ("Lodi_cube3D",       "Lodi_cube3D.ups",          8, "All", ["exactComparison"]),      # 3D: LODI edge and corner cells
                   ("impAdvect_SineLodi", impAdvect_SineLodi_ups,    1, "All", ["exactComparison", "no_restart"]),  # Sine inflow + LODI outflow, implicit.  The Sine & MMS_1 BCs segfault on restart:
                   ("mms_1_BCs",         "mms_1_BCs.ups",            4, "All", ["exactComparison", "no_restart"]),  # MMS_1 BCs, explicit.                       they look for <MaterialProperties> in input.xml
                   ("viscousSpongeLayers","viscousSpongeLayers_pulse.ups",
                                                                    16, "All", ["exactComparison"]),
                   ("constantPress_BC",   "constantPress_BC.ups",   8,  "All", ["exactComparison", "no_restart"]),  # dat file comparsion not working on restart

              ]


AMRTESTS =    [   ("advectAMR",          "advectAMR.ups",           8, "All", ["exactComparison"]),
                  ("advectAMR_perf",     advectAMR_perf_ups,        8, "All", ["do_performance_test"]),
                  ("riemann_AMR_3L",      riemann_AMR_3L_ups,       8, "All", ["exactComparison"]),
                  ("advect2matAMR",      "advect2matAMR.ups",       1, "All", ["exactComparison"]),
                  ("hotBlob_AMR",        "hotBlob_AMR.ups",         4, "All", ["exactComparison"]),
                  ("hotBlob_AMR_3L",      hotBlob_AMR_3L_ups,       4, "All", ["exactComparison"]),
                  ("impAdvect_ML_5L",    "impAdvect_ML_5L.ups",     8, "All", ["exactComparison"])
              ]

INITIALIZE =  [   ("chanFlow_powerLaw",   chanFlow_powerLaw_ups,    8, "All", ["exactComparison", "no_restart"]),
                  ("chanFlow_powerLaw2",  chanFlow_powerLaw2_ups,   8, "All", ["exactComparison", "no_restart"]),
                  ("chanFlow_LogLaw",     chanFlow_logLaw_ups,      8, "All", ["exactComparison", "no_restart"])
              ]

TURBULENCE =  [   ("impVortices_smag",    impVortices_smag_ups,    16, "All", ["exactComparison"]),
                  ("impVortices_dyn",     impVortices_dyn_ups,     16, "All", ["exactComparison"])
              ]

DEBUGGING =   [   ("chanFlow_powerLaw",   chanFlow_powerLaw_ups,    8, "All", ["exactComparison", "no_restart", "preProcessCmd=echo2 junk junkw"]),
                  ("chanFlow_powerLaw2",  chanFlow_powerLaw2_ups,   8, "All", ["exactComparison", "no_restart", "preProcessCmd=echo junk junkw"])
              ]
#__________________________________

#__________________________________
# One short case, run on the static build to check that it runs and shuts down.
STATIC_SMOKETESTS = [
   ("riemann_sm", "riemann_sm.ups", 1, "All", ["doesTestRun"])
]

ADDTL_PATH=["absolutePath=/bin","relativePath tools/pfs"]           # preprocessing cmd path.  It can be an absolute or relative path from the StandAlone directory
                                                                   # syntax:  (relativePath=<path> or absolutePath=<path>)

#__________________________________
# The following line is parsed by the local RT script
# and allows the user to select the different subsets
#LIST:  AMRTESTS BUILDBOTTESTS DIFFUSION DEBUGGING INITIALIZATION LOCALTESTS BOUND_CONDS NIGHTLYTESTS TURBULENCE STATIC_SMOKETESTS
#__________________________________
# returns the list

NIGHTLYTESTS = NIGHTLYTESTS + AMRTESTS + DIFFUSION + BOUND_CONDS + INITIALIZE + TURBULENCE

def getTestList(me) :
  if me ==  "AMRTESTS":
    TESTS = AMRTESTS
  elif me == "DEBUGGING":
    TESTS = DEBUGGING
  elif me == "DIFFUSION":
    TESTS = DIFFUSION
  elif me == "INITIALIZATION":
    TESTS = INITIALIZE
  elif me == "LOCALTESTS":
    TESTS = NIGHTLYTESTS
  elif me == "BOUND_CONDS":
    TESTS = BOUND_CONDS
  elif me == "NIGHTLYTESTS":
    TESTS = NIGHTLYTESTS
  elif me == "TURBULENCE":
    TESTS = TURBULENCE
  elif me == "STATIC_SMOKETESTS":
    TESTS = STATIC_SMOKETESTS
  elif me == "BUILDBOTTESTS":
    TESTS = ignorePerformanceTests( NIGHTLYTESTS )
  else:
    print("\nERROR:ICE.py  getTestList:  The test list (%s) does not exist!\n\n" % me)
    exit(1)
  return TESTS

#__________________________________
if __name__ == "__main__":

  TESTS = getTestList( environ['WHICH_TESTS'] )

  result = runSusTests(argv, TESTS, "ICE", ADDTL_PATH)

  # cleanup modified input files
  command = "/bin/rm -rf %s/tmp  " % (the_dir)

  system( command )

  exit( result )

