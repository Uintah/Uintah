# Compiled-in reaction mechanisms for gasCombustion

Each mechanism `xml/<name>.xml` is turned by the developer script
`generateMechanisms.sh` into a C++ header with an unrolled analytical RHS and
Jacobian (`<name>.h`) plus a registration file (`<name>_register.cc`).  The
generated code, `MechanismList.cc` and `sub.mk` are COMMITTED, so a normal
build is just a plain compile of this directory; nothing is generated at
`make` time.  Select a mechanism in a .ups file with
`<mechanism> name </mechanism>`.

Layout:

    xml/<name>.xml            source mechanisms
    tools/mechGen.cc          generator (not compiled by make)
    tools/mechCheck.cc        checks generated code against ReactionMech (not compiled by make)
    generateMechanisms.sh     the developer script
    <name>.h, <name>_register.cc, MechanismList.cc, sub.mk   generated, committed

To add or change a mechanism:

1. Convert the Cantera yaml: `StandAlone/inputs/SPICE/RX_MODELS/yaml2xml.py`.
2. Put the resulting `<name>.xml` in `xml/`.  The name used in the .ups is the
   file basename.
3. Run `generateMechanisms.sh <buildDir> [name ...]` with a configured and built
   (shared-library) Uintah build directory.  It generates every mechanism,
   checks each against the runtime `ReactionMech` with `mechCheck`, and only if
   all pass writes the changed files into this directory (and removes generated
   files whose xml is gone).  The compiler is `$CXX` or the one in
   `<buildDir>/configVars.mk`.
4. Commit the generated files together with the xml.
5. Run `make`.

Each generated header embeds its xml, and the run time parses that embedded
copy, so editing `xml/<name>.xml` has no effect until the script is re-run.
At run time (chemistryMethod expRB32) the integrator constructor re-checks the
species names and the RHS at fixed reference states against `ReactionMech`,
and throws if they disagree: that catches committed code that is stale because
`ReactionMech` (gasCombustionMechanism.cc) or `mechGen` changed without
re-running the script.

Supported: reversible and irreversible elementary, three-body, Troe falloff
and Lindemann falloff reactions.  Not supported: SRI falloff, PLOG, Chebyshev,
explicit reaction orders and non-integer stoichiometry.  A mechanism that
fails the check is not written.
