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

#ifndef ICE_CORE_ICE_TASKS_H
#define ICE_CORE_ICE_TASKS_H

#include <ostream>
#include <string>

namespace Uintah {

  //______________________________________________________________________
  //  The ICE tasks that set the custom boundary conditions.  In a .cc file:
  //    using Uintah::ICE_Tasks::TaskName;
  //  then write TaskName::Advection.  Headers use ICE_Tasks::TaskName.
  namespace ICE_Tasks {

    enum class TaskName {
      EqPress,
      update_press_CC,
      implicitPressureSolve,
      imp_update_press_CC,
      CC_Exchange,
      Advection,
      velFC_Exchange,
      imp_velFC_Exchange,
      setBC_FineLevel
    };

    //__________________________________
    //  The task's name, for output
    inline std::string to_string( const TaskName task )
    {
      switch( task ) {
        case TaskName::EqPress:               { return "EqPress"; }
        case TaskName::update_press_CC:       { return "update_press_CC"; }
        case TaskName::implicitPressureSolve: { return "implicitPressureSolve"; }
        case TaskName::imp_update_press_CC:   { return "imp_update_press_CC"; }
        case TaskName::CC_Exchange:           { return "CC_Exchange"; }
        case TaskName::Advection:             { return "Advection"; }
        case TaskName::velFC_Exchange:        { return "velFC_Exchange"; }
        case TaskName::imp_velFC_Exchange:    { return "imp_velFC_Exchange"; }
        case TaskName::setBC_FineLevel:       { return "setBC_FineLevel"; }
      }
      return "unknown TaskName";
    }

    inline std::ostream & operator<<( std::ostream   & out,
                                      const TaskName   task )
    {
      return out << to_string( task );
    }

  } // End namespace ICE_Tasks
} // End namespace Uintah

#endif
