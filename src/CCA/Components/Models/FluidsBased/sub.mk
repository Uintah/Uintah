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
# 
# 
# 
# Makefile fragment for this subdirectory 

SRCDIR := CCA/Components/Models/FluidsBased

# Uncomment this like to compile with cantera
#CANTERA_DIR := /home/sci/sparker/canterataz
ifneq ($(CANTERA_DIR),)
 INCLUDES := $(INCLUDES) -I$(CANTERA_DIR)/include
 CANTERA_LIBRARY := -L$(CANTERA_DIR)/lib/cantera -loneD -lzeroD -ltransport -lconverters -lcantera -lrecipes -lcvode -lctlapack -lctmath -lctblas -lctcxx
endif

SRCS += \
       $(SRCDIR)/FluidsBasedModel.cc \
       $(SRCDIR)/ArchesTable.cc    \
       $(SRCDIR)/TableInterface.cc \
       $(SRCDIR)/TableFactory.cc 

# ICE Models
ifeq ($(BUILD_ICE),yes)
  SRCS += \
       $(SRCDIR)/AdiabaticTable.cc     \
       $(SRCDIR)/ConstantSources.cc    \
       $(SRCDIR)/flameSheet_rxn.cc     \
       $(SRCDIR)/gasCombustion.cc      \
       $(SRCDIR)/gasCombustionInitialization.cc \
       $(SRCDIR)/gasCombustionMechanism.cc \
       $(SRCDIR)/MaterialProperties.cc \
       $(SRCDIR)/Mixing.cc             \
       $(SRCDIR)/NonAdiabaticTable.cc  \
       $(SRCDIR)/PassiveScalar.cc      \
       $(SRCDIR)/BinaryProperties.cc   \
       $(SRCDIR)/MassMomEng_src.cc

#       $(SRCDIR)/Mixing2.cc
#       $(SRCDIR)/Mixing3.cc

#______________________________________________________________________
#  Compile-time chemistry mechanisms (gasCombustion).
#
#  Every Mechanisms/<name>.xml is turned at make time into
#     Mechanisms/Jacobians/<name>.h             unrolled analytical RHS + Jacobian
#     Mechanisms/Jacobians/<name>_register.cc   hooks it into MechanismFactory
#  by the host tool mechGen, checked once against ReactionMech by the host
#  tool mechCheck (stamp <name>.checked; a failed check fails the build),
#  and compiled into this library.  MechanismList.cc (the table of all
#  mechanisms) is regenerated only when the set of xml names changes.
#  Dropping a new xml into Mechanisms/ and re-running make is all that is
#  needed.  All generated files live in the OBJ tree.
#
#  The host tools are built with explicit rules (not program.mk, which would
#  clobber SRCS) and link only the Core libraries.  Variables are MECH_
#  prefixed because SRCDIR etc. are reassigned by later sub.mk files.
#
#  Written by James Karr December 2026
#______________________________________________________________________
  MECH_FB       := CCA/Components/Models/FluidsBased
  MECH_SRCDIR   := $(SRCTOP)/$(MECH_FB)/Mechanisms
  MECH_TOOLDIR  := $(MECH_FB)/Mechanisms
  MECH_GENDIR   := $(MECH_FB)/Mechanisms/Jacobians
  MECH_XMLS     := $(sort $(wildcard $(MECH_SRCDIR)/*.xml))
  MECH_NAMES    := $(sort $(basename $(notdir $(MECH_XMLS))))
  MECH_NAMEFILE := $(MECH_GENDIR)/mechanisms.txt
  MECH_HOSTOBJ  := $(MECH_TOOLDIR)/gasCombustionMechanism_host.$(OBJEXT)

  # rewrite the names file only if the set of names changed
  MECH_DUMMY := $(shell mkdir -p $(MECH_GENDIR); if [ "`cat $(MECH_NAMEFILE) 2>/dev/null`" != "$(MECH_NAMES)" ]; then echo "$(MECH_NAMES)" > $(MECH_NAMEFILE); fi)

  # The malloc library ($(MALLOCLIB)) goes first, as program.mk does for every
  # program: with --enable-sci-malloc (dbg builds) the Core libraries allocate
  # with scinew from the SCI allocator, so the tool's malloc/free/new/delete
  # must come from that library too, not glibc (else "munmap_chunk(): invalid pointer").
  #
  # Static builds link .a archives, which carry no dependencies of their own:
  # use the ordered Core list and system libraries from configVars, as the
  # static testprograms do (e.g. Core_Exceptions needs $(DL_LIBRARY) for dladdr).
  ifeq ($(IS_STATIC_BUILD),yes)
    MECH_PSELIBS  := $(CORE_STATIC_PSELIBS)
    MECH_SYSLIBS  := $(CORE_STATIC_LIBS)
  else
    MECH_PSELIBS  := $(subst /,_,$(MALLOCLIB)) Core_ProblemSpec Core_Exceptions Core_Util Core_Math
    MECH_SYSLIBS  := $(XML2_LIBRARY) $(MPI_LIBRARY)
  endif
  MECH_CORELIBS := $(foreach l,$(MECH_PSELIBS),$(LIBDIR)/lib$(l).$(SO_OR_A_FILE))
  MECH_LINK     := -L$(LIBDIR) $(addprefix -l,$(MECH_PSELIBS)) $(MECH_SYSLIBS) $(LDRUN_PREFIX)$(LIBDIR_ABS)
  MECH_MECHSRC  := $(SRCTOP)/$(MECH_FB)/gasCombustionMechanism.cc \
                   $(SRCTOP)/$(MECH_FB)/gasCombustionMechanism.h

  SRCS += $(SRCDIR)/MechanismFactory.cc \
          $(MECH_GENDIR)/MechanismList.cc

  # ReactionMech compiled once for the host tools
  $(MECH_HOSTOBJ): $(MECH_MECHSRC) $(MECH_CORELIBS)
	@mkdir -p $(@D)
	@echo "Compiling (host tool): gasCombustionMechanism.cc"
	@$(CXX) $(CXXFLAGS) $(INCLUDES) -c $(SRCTOP)/$(MECH_FB)/gasCombustionMechanism.cc -o $@

  $(MECH_TOOLDIR)/mechGen: $(MECH_SRCDIR)/mechGen.cc $(MECH_HOSTOBJ) $(MECH_CORELIBS)
	@mkdir -p $(@D)
	@echo "Building mechanism generator: $@"
	@$(CXX) $(CXXFLAGS) $(INCLUDES) $< $(MECH_HOSTOBJ) -o $@ $(MECH_LINK)

  $(MECH_GENDIR)/MechanismList.cc: $(MECH_NAMEFILE) $(MECH_TOOLDIR)/mechGen
	@mkdir -p $(@D)
	@echo "Generating mechanism table: $@"
	@$(MECH_TOOLDIR)/mechGen --registry $@ $(MECH_NAMES)
	@touch $@

  # C++ identifier of an xml basename: non [A-Za-z0-9_] -> '_' (the common
  # offenders), 'm_' prefix if it starts with a digit (matches mechGen)
  MECH_IDOF = $(if $(filter 0% 1% 2% 3% 4% 5% 6% 7% 8% 9%,$(1)),m_)$(subst +,_,$(subst .,_,$(subst -,_,$(1))))

  # per mechanism: $(1) = xml basename, $(2) = C++ identifier
  define MECH_TEMPLATE
  $$(MECH_GENDIR)/$(2).h: $$(MECH_SRCDIR)/$(1).xml $$(MECH_TOOLDIR)/mechGen
	@mkdir -p $$(@D)
	@echo "Generating mechanism $(1)"
	@$$(MECH_TOOLDIR)/mechGen $$< $$(MECH_GENDIR)
	@touch $$@

  $$(MECH_GENDIR)/$(2)_register.cc: $$(MECH_SRCDIR)/$(1).xml $$(MECH_TOOLDIR)/mechGen
	@mkdir -p $$(@D)
	@$$(MECH_TOOLDIR)/mechGen $$< $$(MECH_GENDIR)
	@touch $$@

  $$(MECH_TOOLDIR)/mechCheck_$(2): $$(MECH_SRCDIR)/mechCheck.cc $$(MECH_GENDIR)/$(2).h $$(MECH_HOSTOBJ) $$(MECH_CORELIBS)
	@mkdir -p $$(@D)
	@echo "Building mechanism check: $$@"
	@$$(CXX) $$(CXXFLAGS) $$(INCLUDES) -include $$(MECH_GENDIR)/$(2).h -DUINTAH_MECH=$(2) $$< $$(MECH_HOSTOBJ) -o $$@ $$(MECH_LINK)

  $$(MECH_GENDIR)/$(2).checked: $$(MECH_TOOLDIR)/mechCheck_$(2)
	@echo "Checking mechanism $(1) against ReactionMech"
	@if $$< > $$@.log 2>&1; then tail -n 1 $$@.log; rm -f $$@.log; touch $$@; \
	  else cat $$@.log; rm -f $$@.log $$@; echo "mechanism check FAILED for $(1)"; exit 1; fi

  $$(MECH_GENDIR)/$(2)_register.$$(OBJEXT): $$(MECH_GENDIR)/$(2).checked

  SRCS += $$(MECH_GENDIR)/$(2)_register.cc
  endef

  $(foreach n,$(MECH_NAMES),$(eval $(call MECH_TEMPLATE,$(n),$(call MECH_IDOF,$(n)))))

endif

# MPM - ICE Models
ifeq ($(BUILD_MPM)$(BUILD_ICE),yesyes)
  SRCS += \
        $(SRCDIR)/TestModel.cc
endif
