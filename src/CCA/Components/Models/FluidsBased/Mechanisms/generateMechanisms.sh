#!/usr/bin/env bash
#
#  The MIT License
#
#  Copyright (c) 1997-2026 The University of Utah
#
#  Permission is hereby granted, free of charge, to any person obtaining a copy
#  of this software and associated documentation files (the "Software"), to
#  deal in the Software without restriction, including without limitation the
#  rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
#  sell copies of the Software, and to permit persons to whom the Software is
#  furnished to do so, subject to the following conditions:
#
#  The above copyright notice and this permission notice shall be included in
#  all copies or substantial portions of the Software.
#
#  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
#  FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
#  IN THE SOFTWARE.
#
#______________________________________________________________________
#  generateMechanisms.sh: developer script that turns the mechanism xml
#  files in xml/ into the committed C++ in this directory.
#
#  Usage:
#    generateMechanisms.sh <buildDir> [name ...]
#
#    <buildDir>  a configured AND built Uintah build directory (it must
#                contain configVars.mk and lib/ with the Core shared
#                libraries).  Shared-library builds only.
#    name ...    xml basenames to regenerate (default: every xml/*.xml)
#
#  For each mechanism: mechGen writes <ident>.h and <ident>_register.cc
#  into a scratch directory, and mechCheck (compiled against that header)
#  verifies the generated RHS and Jacobian against ReactionMech.  Only if
#  ALL mechanisms pass is anything written to the source tree: changed
#  <ident>.h / <ident>_register.cc, MechanismList.cc and sub.mk, and
#  generated files whose xml was removed are deleted.
#
#  Environment: CXX overrides the compiler read from <buildDir>/configVars.mk
#
#  Written by James Karr December 2026
#______________________________________________________________________

set -euo pipefail

usage() {
  echo "usage: $0 <buildDir> [name ...]" >&2
  echo "  <buildDir>: configured and built Uintah build directory (shared libraries only)" >&2
  exit 2
}

if [ $# -lt 1 ]; then
  usage
fi

mechDir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(cd "$mechDir/../../../../.." && pwd)"
fbDir="$src/CCA/Components/Models/FluidsBased"
buildDir="$(cd "$1" && pwd)" || usage
shift

if [ ! -f "$buildDir/configVars.mk" ] || [ ! -d "$buildDir/lib" ]; then
  echo "error: $buildDir is not a configured and built Uintah build directory" >&2
  echo "       (needs configVars.mk and lib/)" >&2
  exit 1
fi

# sub.mk is rewritten keeping its license header, which ends at this line
if ! grep -q "^# Makefile fragment" "$mechDir/sub.mk" 2>/dev/null; then
  echo "error: $mechDir/sub.mk is missing or has no '# Makefile fragment' line;" >&2
  echo "       restore it from git before running this script" >&2
  exit 1
fi

for lib in Core_ProblemSpec Core_Exceptions Core_Util Core_Math; do
  if [ ! -e "$buildDir/lib/lib$lib.so" ]; then
    echo "error: $buildDir/lib/lib$lib.so not found: build Uintah first." >&2
    echo "       Only shared-library builds are supported." >&2
    exit 1
  fi
done

cxx="${CXX:-}"
if [ -z "$cxx" ]; then
  cxx="$(sed -n 's/^CXX[[:space:]]*:\?=[[:space:]]*\([^[:space:]]*\).*/\1/p' "$buildDir/configVars.mk" | head -n 1)"
fi
if [ -z "$cxx" ]; then
  echo "error: no CXX in environment or $buildDir/configVars.mk" >&2
  exit 1
fi

# The SCI allocator (debug builds) must come first on the link line
malloc=()
if [ -e "$buildDir/lib/libCore_Malloc.so" ]; then
  malloc=(-lCore_Malloc)
fi

cflags=(-std=c++14 -O2 -Wall -Wextra -Wno-unused-parameter
        "-I$src" "-I$buildDir" "-I$buildDir/include" $(xml2-config --cflags))
ldflags=("-L$buildDir/lib" "-Wl,-rpath,$buildDir/lib" "${malloc[@]}"
         -lCore_ProblemSpec -lCore_Exceptions -lCore_Util -lCore_Math $(xml2-config --libs))

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# all mechanisms known to the source tree
allNames=()
for f in "$mechDir"/xml/*.xml; do
  allNames+=("$(basename "$f" .xml)")
done
if [ ${#allNames[@]} -eq 0 ]; then
  echo "error: no xml files in $mechDir/xml" >&2
  exit 1
fi

if [ $# -gt 0 ]; then
  names=("$@")
else
  names=("${allNames[@]}")
fi
for n in "${names[@]}"; do
  if [ ! -f "$mechDir/xml/$n.xml" ]; then
    echo "error: $mechDir/xml/$n.xml does not exist" >&2
    exit 1
  fi
done

# A partial run still writes a registry over every xml, so every mechanism
# not regenerated now must already have its generated files.
for n in "${allNames[@]}"; do
  found=0
  for m in "${names[@]}"; do
    if [ "$m" = "$n" ]; then
      found=1
    fi
  done
  if [ $found -eq 0 ] && ! grep -lq "^// Generated by mechGen from xml/$n.xml " "$mechDir"/*_register.cc 2>/dev/null; then
    echo "error: no generated code for xml/$n.xml; run without a name list" >&2
    exit 1
  fi
done

echo "Compiler: $cxx"
echo "Compiling ReactionMech and mechGen"
"$cxx" "${cflags[@]}" -c "$fbDir/gasCombustionMechanism.cc" -o "$tmp/gasCombustionMechanism.o"
"$cxx" "${cflags[@]}" "$mechDir/tools/mechGen.cc" "$tmp/gasCombustionMechanism.o" -o "$tmp/mechGen" "${ldflags[@]}"

#______________________________________________________________________
# Generate and check every requested mechanism in the scratch directory
failed=0
for n in "${names[@]}"; do
  out="$tmp/gen_$n"
  mkdir -p "$out"
  "$tmp/mechGen" "$mechDir/xml/$n.xml" "$out"
  reg=("$out"/*_register.cc)
  ident="$(basename "${reg[0]}" _register.cc)"

  echo "Checking mechanism $n (ident $ident)"
  if ! "$cxx" "${cflags[@]}" -include "$out/$ident.h" -DUINTAH_MECH="$ident" \
        "$mechDir/tools/mechCheck.cc" "$tmp/gasCombustionMechanism.o" \
        -o "$tmp/mechCheck_$ident" "${ldflags[@]}" > "$tmp/compile_$n.log" 2>&1; then
    cat "$tmp/compile_$n.log"
    echo "FAILED: $n does not compile"
    failed=1
    continue
  fi
  if grep -q "$ident.h" "$tmp/compile_$n.log"; then
    cat "$tmp/compile_$n.log"
    echo "FAILED: $n generated header produces compiler warnings"
    failed=1
    continue
  fi
  if ! "$tmp/mechCheck_$ident" > "$tmp/check_$n.log" 2>&1; then
    cat "$tmp/check_$n.log"
    echo "FAILED: $n does not match ReactionMech"
    failed=1
    continue
  fi
  cat "$tmp/check_$n.log"
done

if [ $failed -ne 0 ]; then
  echo "At least one mechanism failed; the source tree was not modified." >&2
  exit 1
fi

#______________________________________________________________________
# All passed: update the source tree (only files whose content changed)
changed=()
copyIfChanged() {
  if [ ! -f "$2" ] || ! cmp -s "$1" "$2"; then
    cp "$1" "$2"
    changed+=("$(basename "$2")")
  fi
}

for n in "${names[@]}"; do
  out="$tmp/gen_$n"
  for f in "$out"/*.h "$out"/*_register.cc; do
    copyIfChanged "$f" "$mechDir/$(basename "$f")"
  done
done

"$tmp/mechGen" --registry "$tmp/MechanismList.cc" "${allNames[@]}"
copyIfChanged "$tmp/MechanismList.cc" "$mechDir/MechanismList.cc"

# remove generated files whose xml no longer exists
removed=()
for f in "$mechDir"/*_register.cc "$mechDir"/*.h; do
  if [ ! -f "$f" ]; then
    continue
  fi
  line="$(head -n 1 "$f")"
  case "$line" in
    "// Generated by mechGen from xml/"*.xml" -- DO NOT EDIT."*)
      base="${line#// Generated by mechGen from xml/}"
      base="${base%.xml -- DO NOT EDIT.*}"
      if [ ! -f "$mechDir/xml/$base.xml" ]; then
        rm -f "$f"
        removed+=("$(basename "$f")")
      fi
      ;;
  esac
done

# sub.mk: header (license block kept from the existing file, up to and
# including the "# Makefile fragment" line, checked at the top) and plain
# source list
{
  sed -n '1,/^# Makefile fragment/p' "$mechDir/sub.mk"
  echo
  echo "# Generated by Mechanisms/generateMechanisms.sh -- DO NOT EDIT.  To add or"
  echo "# change a mechanism, edit xml/<name>.xml and re-run the script."
  echo
  echo "SRCDIR := CCA/Components/Models/FluidsBased/Mechanisms"
  echo
  echo "SRCS += \\"
  for f in "$mechDir"/*_register.cc; do
    echo "       \$(SRCDIR)/$(basename "$f") \\"
  done
  echo "       \$(SRCDIR)/MechanismList.cc"
} > "$tmp/sub.mk"
copyIfChanged "$tmp/sub.mk" "$mechDir/sub.mk"

echo
echo "All ${#names[@]} mechanism(s) passed."
if [ ${#changed[@]} -gt 0 ]; then
  echo "Updated: ${changed[*]}"
else
  echo "Updated: nothing (generated code already up to date)"
fi
if [ ${#removed[@]} -gt 0 ]; then
  echo "Removed: ${removed[*]}"
fi
echo "Commit the result, e.g.:"
echo "  git add $mechDir"
