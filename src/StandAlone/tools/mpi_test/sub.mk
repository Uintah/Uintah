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
# 
# Makefile fragment for this subdirectory 

SRCDIR := StandAlone/tools/mpi_test

##############################################

ifeq ($(IS_STATIC_BUILD),yes)

  PSELIBS := $(ALL_STATIC_PSE_LIBS)

else # Non-static build

  PSELIBS := \
      Core/Malloc \
      Core/Util

endif

PSELIBS := $(GPU_EXTRA_LINK) $(PSELIBS)

ifeq ($(IS_STATIC_BUILD),yes)
  LIBS := $(CORE_STATIC_LIBS) $(ZOLTAN_LIBRARY)        \
          $(BOOST_LIBRARY)                             \
          $(EXPRLIB_LIBRARY) $(SPATIALOPS_LIBRARY)     \
          $(TABPROPS_LIBRARY) $(RADPROPS_LIBRARY)      \
          $(M_LIBRARY) $(PIDX_LIBRARY)
else
  LIBS := $(XML2_LIBRARY) $(M_LIBRARY) $(MPI_LIBRARY) $(F_LIBRARY) $(CUDA_LIBRARY) \
          $(PIDX_LIBRARY) $(KOKKOS_LIBRARY)
endif

##############################################
# mpi_hang.cc

SRCS    := $(SRCDIR)/mpi_hang.cc
PROGRAM := $(SRCDIR)/mpi_hang

include $(SCIRUN_SCRIPTS)/program.mk

##############################################
# async_mpi_test.cc

SRCS    := $(SRCDIR)/async_mpi_test.cc
PROGRAM := $(SRCDIR)/async_mpi_test

include $(SCIRUN_SCRIPTS)/program.mk

##############################################
# mpi_test

PROGRAM := $(SRCDIR)/mpi_test
SRCS    := $(SRCDIR)/mpi_test.cc

include $(SCIRUN_SCRIPTS)/program.mk

