#!/usr/bin/env python3

from sys import argv, exit
from os import environ, system
from helpers.runSusTests_git import runSusTests, ignorePerformanceTests, getInputsDir
from helpers.modUPS import modUPS, modUPS2
from glob import glob


the_dir = "%s/%s" % ( getInputsDir(),"SPICE" )
#  Compile the expRB32 analytical Jacobian libraries (written by mech2jac.py)
#  with this machine's compiler.  A .so built on a machine with a newer glibc
#  will not dlopen here.
for cc in glob("%s/RX_MODELS/*_jac.cc" % the_dir):
  so  = cc[:-3] + ".so"
  cmd = "%s -O2 -fPIC -shared -o %s %s" % (environ.get("CXX", "g++"), so, cc)
  if system(cmd) != 0:
    print("\nERROR: SPICE.py could not compile %s\n" % cc)
    exit(1)

#______________________________________________________________________
#  Variants of riemann_gc_x.  Turning off a Kurganov-Tadmor option makes SPICE
#  schedule ICE's version of that task instead of its own copy, so each of the
#  first three tests one of those switches.
riemann_gc_x_noFaceVel_ups   = modUPS( the_dir, "riemann_gc_x.ups",
                                       ["<faceVelocity>   false </faceVelocity>",
                                        "<filebase>riemann_gc_x_noFaceVel.uda</filebase>"] )

riemann_gc_x_noFacePress_ups = modUPS( the_dir, "riemann_gc_x.ups",
                                       ["<facePressure>   false </facePressure>",
                                        "<filebase>riemann_gc_x_noFacePress.uda</filebase>"] )

riemann_gc_x_noKTpress_ups   = modUPS( the_dir, "riemann_gc_x.ups",
                                       ["<ktPressureFlux> false </ktPressureFlux>",
                                        "<filebase>riemann_gc_x_noKTpress.uda</filebase>"] )

riemann_gc_x_Tadmor_ups      = modUPS( the_dir, "riemann_gc_x.ups",
                                       ['<advection type = "CentralUpwind" limiter = "minmod" />',
                                        "<fluxScheme>     Tadmor </fluxScheme>",
                                        "<kappaFunction>  one    </kappaFunction>",
                                        "<filebase>riemann_gc_x_Tadmor.uda</filebase>"] )

#  PITCH with 3 passes (the only test that carries one outer iterate into the
#  next) and an outerTolerance that ends about a third of the timesteps after
#  the 2nd pass (the only test of the early exit).  theta = 1 is not used: it
#  diverges on this shock tube in the first timestep, in SPICE and in the
#  original in-ICE PIMPLE code alike.
riemann_gc_x_PITCH_ups       = modUPS( the_dir, "riemann_gc_x.ups",
                                       ["<nOuterCorrectors> 3    </nOuterCorrectors>",
                                        "<theta>            0.5  </theta>",
                                        "<outerTolerance>   1e-2 </outerTolerance>",
                                        "<filebase>riemann_gc_x_PITCH.uda</filebase>"] )

#______________________________________________________________________
#  Performance tests.  The tester turns off output and checkpoints for these
#  and times the whole sus run, so each one is sized to run about 10-20 s.
#  The DataAnalysis modules are removed because they write files.
#  riemann_gc_x has a checkpoint tag inside a comment.  The tester's
#  sed for checkpoints would break that comment, so it is deleted too.

#  shock tube, Kurganov-Tadmor, no PITCH (1 pass).  Runs to maxTime (~2600 timesteps)
riemann_gc_x_perf_ups        = modUPS2( the_dir, "riemann_gc_x.ups",
                                        [("delete", "/Uintah_specification/DataAnalysis"),
                                         ("delete", "/Uintah_specification/DataArchiver/comment()")] )

#  the same shock tube with 3 PITCH passes every timestep (outerTolerance = 0,
#  no early exit), so its run time compared to riemann_gc_x_perf is the cost of PITCH
riemann_gc_x_PITCH_perf_ups  = modUPS2( the_dir, "riemann_gc_x.ups",
                                        [("delete", "/Uintah_specification/DataAnalysis"),
                                         ("delete", "/Uintah_specification/DataArchiver/comment()"),
                                         ("update", "/Uintah_specification/CFD/SPICE/PITCH/nOuterCorrectors :3")] )

#  3D shocks, KT + PITCH, on a grid large enough for the solver to dominate the run time
riemann3D_KT_PITCH_perf_ups  = modUPS2( the_dir, "riemann3D_KT_PITCH.ups",
                                        [("update", "/Uintah_specification/Grid/Level/Box/resolution :[80,80,80]")] )

#  1D H2-air flame: chemistry, species and heat diffusion, KT + PITCH
hydrogenFlame1_perf_ups      = modUPS2( the_dir, "RX_MODELS/hydrogenFlame1_KT_PITCH.ups",
                                        [("update", "/Uintah_specification/Time/max_Timesteps :500")] )

#______________________________________________________________________
#  Test syntax: ( "folder name", "input file", # processors, "OS", ["flags1","flag2",...])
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

#  gasCombustion chemistry: 0D constant-volume ignition (stationary, so no KT or PITCH)
CHEMISTRY  = [   ("cvHydrogen1",              "RX_MODELS/cvHydrogen1.ups",               1,  "ALL", ["exactComparison"]),
                 ("cvHydrogen2",              "RX_MODELS/cvHydrogen2.ups",               1,  "ALL", ["exactComparison", "no_dbg"])
             ]

#  chemistry + species and heat diffusion + LODI: 1D laminar flames
DIFFUSION  = [   ("hydrogenFlame1_KT_PITCH",  "RX_MODELS/hydrogenFlame1_KT_PITCH.ups",  12,  "ALL", ["exactComparison", "no_dbg"]),
                 ("hydrogenFlame2",           "RX_MODELS/hydrogenFlame2.ups",           10,  "ALL", ["exactComparison", "no_dbg"])
             ]

#  Kurganov-Tadmor advection with every option on, along each axis, plus option variants
KT         = [   ("riemann_gc_x",             "riemann_gc_x.ups",              4,  "ALL", ["exactComparison"]),
                 ("riemann_gc_y",             "riemann_gc_y.ups",              4,  "ALL", ["exactComparison"]),
                 ("riemann_gc_z",             "riemann_gc_z.ups",              4,  "ALL", ["exactComparison"]),
                 ("riemann_gc_x_noFaceVel",   riemann_gc_x_noFaceVel_ups,      4,  "ALL", ["exactComparison"]),
                 ("riemann_gc_x_noFacePress", riemann_gc_x_noFacePress_ups,    4,  "ALL", ["exactComparison"]),
                 ("riemann_gc_x_noKTpress",   riemann_gc_x_noKTpress_ups,      4,  "ALL", ["exactComparison"]),
                 ("riemann_gc_x_Tadmor",      riemann_gc_x_Tadmor_ups,         4,  "ALL", ["exactComparison"])
             ]

#  Kurganov-Tadmor advection + the PITCH outer loop
KT_PITCH   = [   ("argonDetonation",          "RX_MODELS/argonDetonation.ups",           4,  "ALL", ["exactComparison"]),
                 ("riemann_gc_x_PITCH",       riemann_gc_x_PITCH_ups,          4,  "ALL", ["exactComparison"])
             ]

#  no KT or PITCH: ICE's tasks with SPICE's pressure work
ICE_ONLY   = [   ("rayleigh_dx",              "rayleigh_dx.ups",               1,  "ALL", ["exactComparison", "no_dbg"]),
                 ("rayleigh_dy",              "rayleigh_dy.ups",               1,  "ALL", ["exactComparison", "no_dbg"]),
                 ("rayleigh_dz",              "rayleigh_dz.ups",               1,  "ALL", ["exactComparison", "no_dbg"]),
                 ("impHotBlob",               "impHotBlob.ups",                1,  "ALL", ["exactComparison"]),
                 ("mms_1",                    "mms_1.ups",                     1,  "ALL", ["exactComparison", "no_restart"])
             ]

#  multiple dimensions
MULTI_D    = [   ("advect_periodic_KT",       "advect_periodic_KT.ups",        8,  "ALL", ["exactComparison"]),
                 ("riemann3D_KT_PITCH",       "riemann3D_KT_PITCH.ups",        8,  "ALL", ["exactComparison"])
             ]

#  run time only, no uda comparisons (opt builds only)
PERFORMANCE = [  ("hydrogenFlame1_perf",      hydrogenFlame1_perf_ups,        12,  "ALL", ["do_performance_test"]),
                 ("riemann_gc_x_perf",        riemann_gc_x_perf_ups,           4,  "ALL", ["do_performance_test"]),
                 ("riemann_gc_x_PITCH_perf",  riemann_gc_x_PITCH_perf_ups,     4,  "ALL", ["do_performance_test"]),
                 ("riemann3D_KT_PITCH_perf",  riemann3D_KT_PITCH_perf_ups,     8,  "ALL", ["do_performance_test"])
              ]

DEBUGTESTS   = []

NIGHTLYTESTS = CHEMISTRY + DIFFUSION + KT + KT_PITCH + ICE_ONLY + MULTI_D + PERFORMANCE

#__________________________________
ADDTL_PATH=[]           # preprocessing cmd path.  It can be an absolute or relative path from the StandAlone directory
                        # syntax:  (relativePath=<path> or absolutePath=<path>)

#__________________________________
# The following list is parsed by the local RT script
# and allows the user to select the tests to run
#LIST: BUILDBOTTESTS CHEMISTRY DEBUGTESTS DIFFUSION ICE_ONLY KT KT_PITCH LOCALTESTS MULTI_D NIGHTLYTESTS PERFORMANCE
#__________________________________


# returns the list
def getTestList(me) :
  if me == "CHEMISTRY":
    TESTS = CHEMISTRY
  elif me == "DIFFUSION":
    TESTS = DIFFUSION
  elif me == "KT":
    TESTS = KT
  elif me == "KT_PITCH":
    TESTS = KT_PITCH
  elif me == "ICE_ONLY":
    TESTS = ICE_ONLY
  elif me == "MULTI_D":
    TESTS = MULTI_D
  elif me == "PERFORMANCE":
    TESTS = PERFORMANCE
  elif me == "DEBUGTESTS":
    TESTS = DEBUGTESTS
  elif me == "LOCALTESTS":
    TESTS = NIGHTLYTESTS
  elif me == "NIGHTLYTESTS":
    TESTS = NIGHTLYTESTS
  elif me == "BUILDBOTTESTS":
    TESTS = ignorePerformanceTests( NIGHTLYTESTS )
  else:
    print("\nERROR:SPICE.py  getTestList:  The test list (%s) does not exist!\n\n" % me)
    exit(1)
  return TESTS
#__________________________________

if __name__ == "__main__":

  TESTS = getTestList( environ['WHICH_TESTS'] )

  result = runSusTests(argv, TESTS, "SPICE", ADDTL_PATH)

  # cleanup modified input files
  command = "/bin/rm -rf %s/tmp  " % (the_dir)
  system( command )

  exit( result )
