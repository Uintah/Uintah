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

#ifndef Uintah_Component_Models_FluidsBased_MechanismFactory_h
#define Uintah_Component_Models_FluidsBased_MechanismFactory_h

#include <CCA/Components/Models/FluidsBased/gasCombustion.h>

#include <string>
#include <vector>

//---------------------------------------------------------------
// Registry of the reaction mechanisms compiled into the library.  Every
// Mechanisms/xml/<name>.xml is turned into a generated header with an unrolled
// RHS + Jacobian by Mechanisms/generateMechanisms.sh (mechGen); the generated
// code is committed.  The generated MechanismList.cc defines table().  gasCombustion looks a mechanism up by its xml basename.
//
// Written by James Karr December 2026
//--------------------------------------------------------------

namespace Uintah {

struct MechanismEntry {
  const char* name;   // xml file basename
  const char* xml;    // the mechanism xml text
  int         nAll;   // number of species

  // new's the expRB32 integrator specialized for this mechanism (caller owns it)
  gasCombustion::chemistryIntegrator* (*makeExpRB32)(const ReactionMech& mech);
};

class MechanismFactory {
public:
  // nullptr if the mechanism is not compiled in
  static const MechanismEntry* find(const std::string& name);

  // names of all compiled-in mechanisms
  static std::vector<std::string> available();

  // defined in the generated Mechanisms/MechanismList.cc
  static const std::vector<const MechanismEntry*>& table();
};

} // namespace Uintah

#endif
