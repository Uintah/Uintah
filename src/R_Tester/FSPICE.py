#!/usr/bin/env python3

from sys import argv, exit
from os import environ, system
from helpers.runSusTests_git import runSusTests, ignorePerformanceTests, getInputsDir


the_dir = "%s/%s" % ( getInputsDir(),"FSPICE" )

#______________________________________________________________________
#  FSPICE: SPICE gas coupled to MPM solids.  The inputs are short versions of
#  the FSPICE verification runs: each header gives the full run and its exact
#  or reference solution.  "fspice" tests have a deformable MPM solid,
#  "rfspice" tests a rigid one.  Opt run times are 5-60 s each, 1-8 s for ONE_RULE_*.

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

#  rigid walls whose face lies on the grid: wall shear and heat, and a row of small cut cells
ALIGNED_WALLS  = [ ("rayleighWall",            "rayleighWall.ups",            1, "ALL", ["exactComparison"]),
                   ("rayleighColdWall",        "rayleighColdWall.ups",        1, "ALL", ["exactComparison"]),
                   ("cutCellFlatWall",         "cutCellFlatWall.ups",         1, "ALL", ["exactComparison"])
                 ]

#  rigid walls at an angle to the grid, static and moving: cut cells
CUT_WALLS      = [ ("rayleighColdWall_45deg",  "rayleighColdWall_45deg.ups",  2, "ALL", ["exactComparison", "no_dbg"]),
                   ("movingTiltedPlate",       "movingTiltedPlate.ups",       1, "ALL", ["exactComparison", "no_dbg"]),
                   ("movingDisk",              "movingDisk.ups",              4, "ALL", ["exactComparison", "no_dbg"]),
                   ("movingWedge",             "movingWedge.ups",             8, "ALL", ["exactComparison", "no_dbg"])
                 ]

#  deformable MPM solids: moving, struck by a shock, heated by the gas, next to reacting gas
DEFORMABLE     = [ ("ridingPiston",            "ridingPiston.ups",            4, "ALL", ["exactComparison", "no_dbg"]),
                   ("shockSoftWall",           "shockSoftWall.ups",           4, "ALL", ["exactComparison", "no_dbg"]),
                   ("heatIntoSteelWall",       "heatIntoSteelWall.ups",       1, "ALL", ["exactComparison"]),
                   ("autoignitionSoftWall",    "autoignitionSoftWall.ups",    1, "ALL", ["exactComparison"])
                 ]

#  the verticalPanel's small-cut-cell failure modes (2026-12-14/15): a crash and a tip
#  momentum runaway in the code before that round, and two bounded moving-wall errors
#  kept on purpose (see each input's header before replacing its gold standard)
SMALL_CUT_CELLS = [ ("cutCellFloorFastFlow",  "cutCellFloorFastFlow.ups",  6, "ALL", ["exactComparison", "no_dbg"]),
                    ("cutCellPlateTip",       "cutCellPlateTip.ups",       6, "ALL", ["exactComparison", "no_dbg"]),
                    ("coMovingTiltedPlate",   "coMovingTiltedPlate.ups",   2, "ALL", ["exactComparison", "no_dbg"]),
                    ("openingSliver",         "openingSliver.ups",         4, "ALL", ["exactComparison", "no_dbg"])
                  ]

#  one rule of the cut cells each, on walls that do not move: 1-4 s in the optimized build,
#  3-35 s in debug.  Each header says what the rule is, what went wrong without it and where to look
ONE_RULE_STATIC  = [ ("restingCutRow",          "restingCutRow.ups",          1, "ALL", ["exactComparison"]),
                     ("flowPastSlivers",        "flowPastSlivers.ups",        1, "ALL", ["exactComparison"]),
                     ("speciesOverCutRow",      "speciesOverCutRow.ups",      1, "ALL", ["exactComparison"]),
                     ("contactOverCutRow",      "contactOverCutRow.ups",      1, "ALL", ["exactComparison"]),
                     ("shockOverCutRow",        "shockOverCutRow.ups",        1, "ALL", ["exactComparison"]),
                     ("flowStoppedOverCutRow",  "flowStoppedOverCutRow.ups",  1, "ALL", ["exactComparison"]),
                     ("detonationOverCutRow",   "detonationOverCutRow.ups",   1, "ALL", ["exactComparison"]),
                     ("inletOverCutRow",        "inletOverCutRow.ups",        1, "ALL", ["exactComparison"]),
                     ("shockOverCylinder",      "shockOverCylinder.ups",      1, "ALL", ["exactComparison"]),
                     ("speciesOverWall45",      "speciesOverWall45.ups",      1, "ALL", ["exactComparison"]),
                     ("viscousWall45",          "viscousWall45.ups",          1, "ALL", ["exactComparison"]),
                     ("warmGasColdWall45",      "warmGasColdWall45.ups",      1, "ALL", ["exactComparison"]),
                     ("hotGasColdWall45",       "hotGasColdWall45.ups",       1, "ALL", ["exactComparison"]),
                     ("coolGasWall45",          "coolGasWall45.ups",          1, "ALL", ["exactComparison"]),
                     ("shockAlongTiltedWall",   "shockAlongTiltedWall.ups",  1, "ALL", ["exactComparison"]),
                     ("gasBehindATiltedSheet",  "gasBehindATiltedSheet.ups", 1, "ALL", ["exactComparison"])
                   ]

#  one rule each for walls that move, open and close cells, or deform: 1-8 s in the optimized
#  build, 5-85 s in debug
ONE_RULE_MOVING  = [ ("recedingTiltedWall",     "recedingTiltedWall.ups",     1, "ALL", ["exactComparison"]),
                     ("fastRecedingWall",       "fastRecedingWall.ups",       1, "ALL", ["exactComparison"]),
                     ("coldWallClosesCells",    "coldWallClosesCells.ups",    1, "ALL", ["exactComparison"]),
                     ("inletOverOpeningCell",   "inletOverOpeningCell.ups",   1, "ALL", ["exactComparison"]),
                     ("plateCarriedByTheGas",   "plateCarriedByTheGas.ups",   1, "ALL", ["exactComparison"]),
                     ("fastRing",               "fastRing.ups",               1, "ALL", ["exactComparison"]),
                     ("restingSoftWall",        "restingSoftWall.ups",        1, "ALL", ["exactComparison"]),
                     ("filmHeldByGas",          "filmHeldByGas.ups",          1, "ALL", ["exactComparison"]),
                     ("closingTube",            "closingTube.ups",            1, "ALL", ["exactComparison"]),
                     ("tubeClosesFully",        "tubeClosesFully.ups",        1, "ALL", ["exactComparison"]),
                     ("fourCellGrain",          "fourCellGrain.ups",          1, "ALL", ["exactComparison"]),
                     ("plateOverPatchFace",     "plateOverPatchFace.ups",     1, "ALL", ["exactComparison"]),
                     ("burningCutSurface",      "burningCutSurface.ups",      1, "ALL", ["exactComparison"]),
                     ("plateOverPatchCorner",   "plateOverPatchCorner.ups",   1, "ALL", ["exactComparison"]),
                     ("blocksPulledApart",      "blocksPulledApart.ups",      1, "ALL", ["exactComparison"]),
                     ("blocksPulledFast",       "blocksPulledFast.ups",       1, "ALL", ["exactComparison"]),
                     ("crackOpensFast",         "crackOpensFast.ups",         1, "ALL", ["exactComparison"]),
                     ("plateCarriedAlongALine", "plateCarriedAlongALine.ups", 1, "ALL", ["exactComparison"]),
                     ("ringUncoversCells",      "ringUncoversCells.ups",     1, "ALL", ["exactComparison"])
                   ]

#  one rule each for gaps with two walls in a cell, bodies that land, and outflows: 1-5 s in
#  the optimized build, 5-40 s in debug.  (At the end: localRT stops at the first test without
#  a gold standard)
ONE_RULE_GAPS    = [ ("viscousWallSplitInZ",     "viscousWallSplitInZ.ups",     1, "ALL", ["exactComparison"]),
                     ("narrowCrackOpens",        "narrowCrackOpens.ups",        1, "ALL", ["exactComparison"]),
                     ("softBlockLandsOnWall",    "softBlockLandsOnWall.ups",    1, "ALL", ["exactComparison"]),
                     ("softBlockLandsAtOutflow", "softBlockLandsAtOutflow.ups", 1, "ALL", ["exactComparison"]),
                     ("tiltedBlockLands",        "tiltedBlockLands.ups",        1, "ALL", ["exactComparison"]),
                     ("wallRecedesAtOutflow",    "wallRecedesAtOutflow.ups",    1, "ALL", ["exactComparison"])
                   ]

DEBUGTESTS   = []

NIGHTLYTESTS = ALIGNED_WALLS + CUT_WALLS + DEFORMABLE + SMALL_CUT_CELLS + ONE_RULE_STATIC + ONE_RULE_MOVING + ONE_RULE_GAPS

#__________________________________
#__________________________________
# One short case, run on the static build to check that it runs and shuts down.
STATIC_SMOKETESTS = [
   ("rayleighWall", "rayleighWall.ups", 1, "All", ["doesTestRun"])
]

ADDTL_PATH=[]           # preprocessing cmd path.  It can be an absolute or relative path from the StandAlone directory
                        # syntax:  (relativePath=<path> or absolutePath=<path>)

#__________________________________
# The following list is parsed by the local RT script
# and allows the user to select the tests to run
#LIST: ALIGNED_WALLS BUILDBOTTESTS CUT_WALLS DEBUGTESTS DEFORMABLE LOCALTESTS NIGHTLYTESTS ONE_RULE_MOVING ONE_RULE_STATIC SMALL_CUT_CELLS STATIC_SMOKETESTS
#__________________________________


# returns the list
def getTestList(me) :
  if me == "ALIGNED_WALLS":
    TESTS = ALIGNED_WALLS
  elif me == "CUT_WALLS":
    TESTS = CUT_WALLS
  elif me == "DEFORMABLE":
    TESTS = DEFORMABLE
  elif me == "SMALL_CUT_CELLS":
    TESTS = SMALL_CUT_CELLS
  elif me == "ONE_RULE_STATIC":
    TESTS = ONE_RULE_STATIC
  elif me == "ONE_RULE_MOVING":
    TESTS = ONE_RULE_MOVING
  elif me == "DEBUGTESTS":
    TESTS = DEBUGTESTS
  elif me == "LOCALTESTS":
    TESTS = NIGHTLYTESTS
  elif me == "NIGHTLYTESTS":
    TESTS = NIGHTLYTESTS
  elif me == "STATIC_SMOKETESTS":
    TESTS = STATIC_SMOKETESTS
  elif me == "BUILDBOTTESTS":
    TESTS = ignorePerformanceTests( NIGHTLYTESTS )
  else:
    print("\nERROR:FSPICE.py  getTestList:  The test list (%s) does not exist!\n\n" % me)
    exit(1)
  return TESTS
#__________________________________

if __name__ == "__main__":

  TESTS = getTestList( environ['WHICH_TESTS'] )

  result = runSusTests(argv, TESTS, "FSPICE", ADDTL_PATH)

  exit( result )
