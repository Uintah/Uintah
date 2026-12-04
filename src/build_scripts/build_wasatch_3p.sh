#! /bin/bash

#
# This script is used by configure to build the thirdparty libraries required
# by the Wasatch (W3P) component: SpatialOps, TabProps, ExprLib.
#
# $1 - location to build the 3P
# $2 - which pieces of the 3P to build (eg: "radprops,tabprops" or "all")
# $3 - boost library location
# $4 - boost include location
# $5 - whether Uintah is being built in debug mode or not...
# $6 - whether Uintah is being built with static libraries or not ...
# $7 - whether Uintah is being built with CUDA
# $8 - CUDA SDK installation path
# $9 - C compiler Uintah is built with (CC)
# $10 - C++ compiler Uintah is built with (CXX)
# $11 - C++ flags Uintah is built with (CXXFLAGS)
#
# The 3P libraries are built with the same compilers and C++ standard as
# Uintah.  If $9-$11 are not given, CC, CXX and CXXFLAGS are taken from the
# environment; otherwise gcc and g++ are used (configure's first choices).
#
export GIT_SSL_NO_VERIFY=true
BASE_BUILD_DIR=$1
SCRIPT_DIR=$( dirname "$( readlink -f "$0" )" )


################################
# Arg 2: Determine which parts of the W3P to build.

component_list=$2

BUILD_SPATIALOPS=no
BUILD_EXPRLIB=no
BUILD_TABPROPS=no
BUILD_RADPROPS=no
BUILD_NSCBC=no

if test $component_list = "all"; then
  BUILD_SPATIALOPS=yes
  BUILD_EXPRLIB=yes
  BUILD_TABPROPS=yes
  BUILD_RADPROPS=yes
  BUILD_NSCBC=yes
else

  PIECES=$(echo $component_list | tr "," "\n")
  for piece in $PIECES; do
    case $piece in
      spatialops)
        BUILD_SPATIALOPS=yes
        ;;
      exprlib)
        BUILD_EXPRLIB=yes
        ;;
      tabprops)
        BUILD_TABPROPS=yes
        ;;
      radprops)
        BUILD_RADPROPS=yes
        ;;
      nscbc)
        BUILD_NSCBC=yes
        ;;
    esac
  done
fi
################################

BOOST_LIBRARY=$3
BOOST_INCLUDE=$4

if [[ "$5" != "no" ]]; then
  DEBUG="-DCMAKE_BUILD_TYPE=Debug"
  BUILD_TYPE="Debug"
else
  DEBUG=""
  BUILD_TYPE="default"
fi

if [[ "$6" == "yes" ]]; then
  STATIC="-DBoost_USE_STATIC_LIBS=ON"
else
  STATIC=""
fi

if test "$7" = "yes"; then
  # Building with CUDA
  THREADS="-DENABLE_THREADS=OFF -DNTHREADS=1"
  if [[ `hostname` = titan* ]]; then
    CUDA="-DENABLE_CUDA=ON -DDISABLE_INTROSPECTION=ON -DCUDA_ARCHITECTURE_MINIMUM=\"3.5\" -DCUDA_HOST_COMPILER=/opt/gcc/4.9.0/bin/g++ -DCUDA_TOOLKIT_ROOT_DIR=$8"
  else
    CUDA="-DENABLE_CUDA=ON -DDISABLE_INTROSPECTION=ON -DCUDA_TOOLKIT_ROOT_DIR=$8"
  fi
else
  # Building without CUDA
  THREADS="-DENABLE_THREADS=OFF -DNTHREADS=1"
  CUDA=""
fi

###########################################################################
# GIT Hash Tags for the various libraries

SPATIAL_OPS_TAG=c673081a6214ac3020d2fa92d09663922815f740
TAB_PROPS_TAG=0a671fcdaf53cb517666ba760513a7ce141ecb6e
RAD_PROPS_TAG=a2626cdccfbb97ccb7d68d43bfe085194cccf4d5
EXPR_LIB_TAG=c35e361ef6af365e7cd6afca6548595693bd149a
NSCBC_TAG=e50c2e3fb79687dc26745fe2dea6e4252d2757cd

############################################################################

show_error()
{
    echo ""
    echo "An error occurred in the buid_wasatch script:"
    echo ""
    echo "  The error was from this line: $@"
    echo ""
    exit 1
}

############################################################################
# Run() runs the command sent in, and tests to make sure it succeeded.

run()
{
    echo "$@"
    eval $@
    if test $? != 0; then
        show_error "$@"
    fi
}

############################################################################
# fetchIfMissing() runs 'git remote update' in the current clone only if the
# pinned commit is not there already, so a build from existing clones needs
# no network access.  'git reset --hard <tag>' below only needs the commit to
# be present locally.
#   $1 - library name (for the message)
#   $2 - pinned commit

fetchIfMissing()
{
    local name="$1"
    local tag="$2"
    local rc

    git cat-file -e "${tag}^{commit}" 2>/dev/null
    rc=$?
    if [[ $rc -eq 0 ]]; then
        echo "$name: commit $tag is already in the local clone - not fetching"
    else
        run "git remote update"
    fi
}

############################################################################
# Args 9-11: Compilers and C++ flags.  Build the 3P with the same compilers
# and C++ standard as Uintah.

if test -n "$9"; then
  CC=$9
fi
if test -n "${10}"; then
  CXX=${10}
fi
if test -n "${11}"; then
  CXXFLAGS=${11}
fi
if test -z "$CC"; then
  CC=gcc
fi
if test -z "$CXX"; then
  CXX=g++
fi

CXX_STD=$( "$SCRIPT_DIR/cxx_std.sh" "$CXX" "$CXXFLAGS" )
if test $? != 0; then
  show_error "$SCRIPT_DIR/cxx_std.sh $CXX $CXXFLAGS"
fi

COMPILER_FLAGS="-DCMAKE_C_COMPILER=$CC -DCMAKE_CXX_COMPILER=$CXX"

# What a library's .cxx_std stamp must hold for it to be current: the C++
# standard AND the build type, so that switching between debug and
# non-debug configures rebuilds the 3P.  (Stamps written before the build
# type was added hold only the standard, so those libraries rebuild once.)
BUILD_STAMP="$CXX_STD $BUILD_TYPE"

############################################################################
# installed_std() prints the C++ standard and build type a library was
# installed with (from its .cxx_std stamp file), or nothing if it is not
# installed.

installed_std()
{
    stamp=$BASE_BUILD_DIR/Wasatch3P/install/$1/.cxx_std
    if [ -f $stamp ]; then
        cat $stamp
    fi
}

############################################################################

echo   ""
echo   "------------------------------------------------------------------"
echo   "Building Wasatch Thirdparty Libraries ($component_list)..."
echo   ""

if test -z "$BOOST_INCLUDE"; then
  echo "  Using Boost: Built In"
else
  echo "  Using Boost: Include: $BOOST_INCLUDE"
  echo "               Lib:     $BOOST_LIBRARY"
  BOOST_FLAGS="-DBOOST_INCLUDEDIR=$BOOST_INCLUDE -DBOOST_LIBRARYDIR=$BOOST_LIBRARY"
fi

echo   ""
echo   "  Using Cmake: "`which cmake`
echo   "  Using C:     $CC"
echo   "  Using C++:   $CXX  (C++$CXX_STD)"
echo   ""
echo   "------------------------------------------------------------------"

############################################################################
# Go to build/install directory

run "cd $BASE_BUILD_DIR/Wasatch3P"
run "mkdir -p src"
run "mkdir -p install"
#run "rm -rf install/*"

############################################################################
# SpatialOps

if test "$BUILD_SPATIALOPS" = "yes"; then

  run "cd src"
  needsrecompile=true
  if [ -d "SpatialOps" ]; then
      run "cd SpatialOps"
      fetchIfMissing SpatialOps "$SPATIAL_OPS_TAG"
      
      LOCAL=$(git rev-parse HEAD)
      #REMOTE=$(git rev-parse origin/master)
      REMOTE=$SPATIAL_OPS_TAG
      
      INSTALLED_STD=$(installed_std SpatialOps)

      if [[ "$LOCAL" == "$REMOTE" ]]; then
        if [[ "$INSTALLED_STD" == "$BUILD_STAMP" ]]; then
          echo "SpatialOps is current - not rebuilding"
          needsrecompile=false
        else
          echo "SpatialOps is not installed for C++$CXX_STD ($BUILD_TYPE build) - rebuilding"
        fi
      else
        echo "updating SpatialOps..."
      fi
      run "cd .."
  else
    run "git clone https://gitlab.multiscale.utah.edu/common/SpatialOps.git SpatialOps"
    run "mkdir $BASE_BUILD_DIR/Wasatch3P/src/SpatialOps/build"
  fi
  if test ! -z $SPATIAL_OPS_TAG ; then
      run "cd SpatialOps"
      run "git reset --hard $SPATIAL_OPS_TAG"
      # Build at Uintah's C++ standard (Boost.Math >= 1.82 requires C++14)
      run "sed -i -e 's/set( *CMAKE_CXX_STANDARD [0-9]* *)/set( CMAKE_CXX_STANDARD $CXX_STD )/' CMakeLists.txt"
      run "cd .."
  fi

  run "cd $BASE_BUILD_DIR/Wasatch3P/src/SpatialOps/build"

  if [ "$needsrecompile" = true ]; then
    # begin debugging
    run "pwd"
    run "ls -l"
    run "which cmake"
    run "cmake --version"
    # end debugging

    INSTALL_HERE=$BASE_BUILD_DIR/Wasatch3P/install/SpatialOps

    run \
    "cmake \
      $DEBUG \
      $STATIC \
      $CUDA \
      $THREADS \
      -DENABLE_TESTS=OFF \
      -DENABLE_EXAMPLES=OFF \
      $BOOST_FLAGS \
      -DCMAKE_INSTALL_PREFIX=${INSTALL_HERE} \
      $COMPILER_FLAGS \
      -DCMAKE_CXX_FLAGS="-fPIC" \
      .."

    run "make -j4 install"
    run "echo $BUILD_STAMP > ${INSTALL_HERE}/.cxx_std"

    if test "$CUDA" != ""; then

      # Building with CUDA - Hack the SpatialOps installed NeboOperators.h file to cast the 2nd arg of pow to a double.
      echo ""
      echo ""
      echo "WARNING: Hacking NeboOperators.h to cast 2nd parameter of std::pow() to be a double!"
      echo ""
      echo ""
      run "mv $INSTALL_HERE/include/spatialops/NeboOperators.h $INSTALL_HERE/include/spatialops/NeboOperators.h.orig"
      run "sed -r -e 's,(std::pow.*)operand2_,\1(double)operand2_,' $INSTALL_HERE/include/spatialops/NeboOperators.h.orig > NeboOperators.h.tmp"
      run "sed -r -e 's,(std::pow.*)exp_,\1(double)exp_,' NeboOperators.h.tmp > $INSTALL_HERE/include/spatialops/NeboOperators.h"
      run "rm NeboOperators.h.tmp"

    fi
  fi

  run "cd ../../.."  # back to Wasatch3P
fi

############################################################################
# ExprLib

if test "$BUILD_EXPRLIB" = "yes"; then

  run "cd src"
  needsrecompile=true
  if [ -d "ExprLib" ]; then
      run "cd ExprLib"
      fetchIfMissing ExprLib "$EXPR_LIB_TAG"

      LOCAL=$(git rev-parse HEAD)
      #REMOTE=$(git rev-parse origin/master)
      REMOTE=$EXPR_LIB_TAG

      INSTALLED_STD=$(installed_std ExprLib)

      if [[ "$LOCAL" == "$REMOTE" ]]; then
        if [[ "$INSTALLED_STD" == "$BUILD_STAMP" ]]; then
          echo "ExprLib is current - not rebuilding"
          needsrecompile=false
        else
          echo "ExprLib is not installed for C++$CXX_STD ($BUILD_TYPE build) - rebuilding"
        fi
      else
        echo "updating ExprLib..."
      fi
      run "cd .."
  else
      run "git clone https://gitlab.multiscale.utah.edu/common/ExprLib.git ExprLib"
      run "mkdir $BASE_BUILD_DIR/Wasatch3P/src/ExprLib/build"
  fi
  if test ! -z $EXPR_LIB_TAG ; then
      run "cd ExprLib"
      run "git reset --hard $EXPR_LIB_TAG"
      # Build at Uintah's C++ standard (Boost.Math >= 1.82 requires C++14)
      run "sed -i -e 's/set( *CMAKE_CXX_STANDARD [0-9]* *)/set( CMAKE_CXX_STANDARD $CXX_STD )/' CMakeLists.txt"
      # C++17 libstdc++ requires std::set comparators to be const-invocable
      run "sed -i -e 's/\(bool operator()( const DepInfo& id1, const DepInfo& id2 )\){/\1 const {/' expression/ExpressionFactory.h"
      run "sed -i -e 's/\(bool operator()( const SrcTermInfo& s1, const SrcTermInfo& s2 )\){/\1 const {/' expression/ExpressionBase.h"
      run "cd .."
  fi
  run "cd $BASE_BUILD_DIR/Wasatch3P/src/ExprLib/build"

  if [ "$needsrecompile" = true ]; then
    INSTALL_HERE=$BASE_BUILD_DIR/Wasatch3P/install/ExprLib
    SPATIAL_OPS_INSTALL_DIR=$BASE_BUILD_DIR/Wasatch3P/install/SpatialOps

    run                  \
    "cmake               \
      $DEBUG             \
      $STATIC            \
      $CUDA              \
      \
      -DENABLE_TESTS=OFF \
      -DBUILD_GUI=OFF    \
      \
      -DSpatialOps_DIR=${SPATIAL_OPS_INSTALL_DIR}/share \
      \
      $BOOST_FLAGS \
      \
      -DENABLE_UINTAH=ON \
      \
      -DCMAKE_INSTALL_PREFIX=${INSTALL_HERE}            \
      $COMPILER_FLAGS \
      -DCMAKE_CXX_FLAGS="-fPIC"                         \
      .."

    run "make -j4 install"
    run "echo $BUILD_STAMP > ${INSTALL_HERE}/.cxx_std"
  fi

  run "cd ../../.."  # back to Wasatch3P
fi
  
############################################################################
# TabProps
  
if test "$BUILD_TABPROPS" = "yes"; then

  run "cd src"
  needsrecompile=true
  if [ -d "TabProps" ]; then
      run "cd TabProps"
      fetchIfMissing TabProps "$TAB_PROPS_TAG"

      LOCAL=$(git rev-parse HEAD)
      #REMOTE=$(git rev-parse origin/master)
      REMOTE=$TAB_PROPS_TAG

      INSTALLED_STD=$(installed_std TabProps)

      if [[ "$LOCAL" == "$REMOTE" ]]; then
        if [[ "$INSTALLED_STD" == "$BUILD_STAMP" ]]; then
          echo "TabProps is current - not rebuilding"
          needsrecompile=false
        else
          echo "TabProps is not installed for C++$CXX_STD ($BUILD_TYPE build) - rebuilding"
        fi
      else
        echo "updating TabProps..."
      fi
      run "cd .."
  else
      run "git clone https://gitlab.multiscale.utah.edu/common/TabProps.git TabProps"
      run "mkdir $BASE_BUILD_DIR/Wasatch3P/src/TabProps/build"
  fi
  if test ! -z $TAB_PROPS_TAG ; then
      run "cd TabProps"
      run "git reset --hard $TAB_PROPS_TAG"
      # Build at Uintah's C++ standard (Boost.Math >= 1.82 requires C++14)
      run "sed -i -e 's/set( *CMAKE_CXX_STANDARD [0-9]* *)/set( CMAKE_CXX_STANDARD $CXX_STD )/' CMakeLists.txt"
      run "cd .."
  fi
  run "cd $BASE_BUILD_DIR/Wasatch3P/src/TabProps/build"

  if [ "$needsrecompile" = true ]; then

    INSTALL_HERE=$BASE_BUILD_DIR/Wasatch3P/install/TabProps

    run \
    "cmake \
      $DEBUG \
      $STATIC \
      $CUDA \
      -DTabProps_PREPROCESSOR=OFF \
      -DTabProps_UTILS=OFF \
      -DTabProps_ENABLE_TESTING=OFF \
      $BOOST_FLAGS \
      -DCMAKE_INSTALL_PREFIX=${INSTALL_HERE} \
      $COMPILER_FLAGS \
      -DCMAKE_CXX_FLAGS=-fPIC \
      .."

    run "make install"
    run "echo $BUILD_STAMP > ${INSTALL_HERE}/.cxx_std"
  fi

  run "cd ../../.."  # back to Wasatch3P

fi
  
############################################################################
# RadProps
  
if test "$BUILD_RADPROPS" = "yes"; then

  run "cd src"
  needsrecompile=true
  if [ -d "RadProps" ]; then
      run "cd RadProps"
      fetchIfMissing RadProps "$RAD_PROPS_TAG"

      LOCAL=$(git rev-parse HEAD)
      #REMOTE=$(git rev-parse origin/master)
      REMOTE=$RAD_PROPS_TAG

      INSTALLED_STD=$(installed_std RadProps)

      if [[ "$LOCAL" == "$REMOTE" ]]; then
        if [[ "$INSTALLED_STD" == "$BUILD_STAMP" ]]; then
          echo "RadProps is current - not rebuilding"
          needsrecompile=false
        else
          echo "RadProps is not installed for C++$CXX_STD ($BUILD_TYPE build) - rebuilding"
        fi
      else
        echo "updating RadProps..."
      fi
      run "cd .."
  else
     run "git clone https://gitlab.multiscale.utah.edu/common/RadProps.git RadProps"
     run "mkdir $BASE_BUILD_DIR/Wasatch3P/src/RadProps/build"
  fi
  if test ! -z $RAD_PROPS_TAG ; then
      run "cd RadProps"
      run "git reset --hard $RAD_PROPS_TAG"
      # Build at Uintah's C++ standard (Boost.Math >= 1.82 requires C++14)
      run "sed -i -e 's/set( *CMAKE_CXX_STANDARD [0-9]* *)/set( CMAKE_CXX_STANDARD $CXX_STD )/' CMakeLists.txt"
      run "cd .."
  fi

  run "cd $BASE_BUILD_DIR/Wasatch3P/src/RadProps/build"

  if [ "$needsrecompile" = true ]; then

    INSTALL_HERE=$BASE_BUILD_DIR/Wasatch3P/install/RadProps

    # We turn off testing in RadProps so don't need Boost...
    # If, in the future, testing is turned on, add $BOOST_FLAGS back to the cmake line below.

    run \
    "cmake \
      $DEBUG \
      $STATIC \
      $CUDA \
      -DRadProps_ENABLE_TESTING=OFF \
      -DRadProps_ENABLE_PREPROCESSOR=OFF \
      -DCMAKE_INSTALL_PREFIX=${INSTALL_HERE} \
      $COMPILER_FLAGS \
      -DCMAKE_CXX_FLAGS=-fPIC \
      -DTabProps_DIR=${BASE_BUILD_DIR}/Wasatch3P/install/TabProps/share \
      .."

    run "make -j4 install"
    run "echo $BUILD_STAMP > ${INSTALL_HERE}/.cxx_std"
  fi

  run "cd ../../.."  # back to Wasatch3P

fi  

############################################################################
# NSCBC

if test "$BUILD_NSCBC" = "yes"; then

  run "cd src"
  needsrecompile=true
  if [ -d "NSCBC" ]; then
    run "cd NSCBC"
    fetchIfMissing NSCBC "$NSCBC_TAG"

    LOCAL=$(git rev-parse HEAD)
    #REMOTE=$(git rev-parse origin/master)
    REMOTE=$NSCBC_TAG

    INSTALLED_STD=$(installed_std NSCBC)

    if [[ "$LOCAL" == "$REMOTE" ]]; then
      if [[ "$INSTALLED_STD" == "$BUILD_STAMP" ]]; then
        echo "NSCBC is current - not rebuilding"
        needsrecompile=false
      else
        echo "NSCBC is not installed for C++$CXX_STD ($BUILD_TYPE build) - rebuilding"
      fi
    else
      echo "updating NSCBC..."
    fi
    run "cd .."
  else
    run "git clone https://gitlab.multiscale.utah.edu/common/NSCBC.git NSCBC"
    run "mkdir $BASE_BUILD_DIR/Wasatch3P/src/NSCBC/build"
  fi
  if test ! -z $NSCBC_TAG ; then
    run "cd NSCBC"
    run "git reset --hard $NSCBC_TAG"
    # Build at Uintah's C++ standard (Boost.Math >= 1.82 requires C++14)
    run "sed -i -e 's/set( *CMAKE_CXX_STANDARD [0-9]* *)/set( CMAKE_CXX_STANDARD $CXX_STD )/' CMakeLists.txt"
    run "cd .."
  fi
  run "cd $BASE_BUILD_DIR/Wasatch3P/src/NSCBC/build"

  if [ "$needsrecompile" = true ]; then

    INSTALL_HERE=$BASE_BUILD_DIR/Wasatch3P/install/NSCBC

    run \
      "cmake \
         $DEBUG \
         $STATIC \
         -DCMAKE_INSTALL_PREFIX=${INSTALL_HERE} \
         $COMPILER_FLAGS \
         -DCMAKE_CXX_FLAGS=-fPIC \
         -DExprLib_DIR=$BASE_BUILD_DIR/Wasatch3P/install/ExprLib/share \
         .."

    run "make install"
    run "echo $BUILD_STAMP > ${INSTALL_HERE}/.cxx_std"
  fi

  run "cd ../../.."  # back to Wasatch3P

fi

############################################################################
  
echo ""
echo "Done Building Wasatch Thirdparty Libraries ($component_list)."
echo "------------------------------------------------------------------"
echo ""
export GIT_SSL_NO_VERIFY=false

# Return 0 == success
exit 0
