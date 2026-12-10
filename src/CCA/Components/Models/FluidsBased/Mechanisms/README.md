# Compiled-in reaction mechanisms for gasCombustion

Every `<name>.xml` in this directory is turned into a C++ header (unrolled
analytical RHS and Jacobian) at `make` time by `mechGen`, checked once against
the runtime `ReactionMech` by `mechCheck`, and compiled into the Models library.
Select one in a .ups file with `<mechanism> name </mechanism>`.

To add a mechanism:

1. Convert the Cantera yaml: `StandAlone/inputs/SPICE/RX_MODELS/yaml2xml.py`.
2. Drop the resulting `<name>.xml` in this directory.
3. Re-run `make`.  The name used in the .ups is the file basename.

Supported: reversible and irreversible elementary, three-body, Troe falloff
and Lindemann falloff reactions.  Not supported: SRI falloff, PLOG, Chebyshev,
explicit reaction orders and non-integer stoichiometry.  A mechanism that
fails the build-time check fails the build.
