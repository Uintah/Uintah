<?xml version="1.0" encoding="ISO-8859-1"?>
<!--
 Outward-traveling blast-wave reflection test for LODI applied to a SUBSET of a
 boundary face.  See LODI_reflection/Lodi_blastReflection_partialFace.ups for the
 geometry, the timing argument and the expected results.

 One base input, three tests that differ only in the x+ face:
   partialFace  LODI over y in [0.25, 0.75] (rectangle child), no-slip wall elsewhere
   wholeFace    the wall (side) child switched to LODI  -> LODI over the whole face
   wall         the LODI (rectangle) child switched to a wall -> wall over the whole face
 The wholeFace and wall tests reproduce Lodi_blastReflection_wholeFace.ups and
 Lodi_blastReflection_wall.ups bit-for-bit (verified with compare_uda).

 Each test reports |R| = max|p_minus| (1.6-2.3 ms window) / max|p_plus| at the
 centerline probe.  Expected (sigma = 0.27):
   wall ~ 0.47,  wholeFace ~ 0.028,  partialFace ~ 0.028 (equal to wholeFace)
 The wall value is below 1 because the reflected blast travels 0.4 m farther than
 the incident one and decays as it spreads; only the comparison is meaningful.
 The x value orders the bars on the plot: 1 = wall, 2 = wholeFace, 3 = partialFace.
-->
<start>
<upsFile>LODI_reflection/Lodi_blastReflection_partialFace.ups</upsFile>

<gnuplot>
  <script>plotScript_blastReflection.gp</script>
  <title>LODI blast-wave reflection: wall vs whole-face vs partial-face LODI</title>
  <ylabel>|R|  (reflected-to-incident amplitude ratio)</ylabel>
  <xlabel>x+ face</xlabel>
</gnuplot>

<Test>
    <Title>wall</Title>
    <sus_cmd>mpirun -n 16 sus </sus_cmd>
    <postProcess_cmd>compute_LODI_reflectionCoeff.py -dir x -index 160 100 0 -window 0.0016 0.0023</postProcess_cmd>
    <x>1</x>
    <replace_values>
         <entry path="/Uintah_specification/Grid/BoundaryConditions/Face[@rectangle='x+']/BCType[@label='Pressure']/@var"    value="Neumann"   />
         <entry path="/Uintah_specification/Grid/BoundaryConditions/Face[@rectangle='x+']/BCType[@label='Velocity']/@var"    value="Dirichlet" />
         <entry path="/Uintah_specification/Grid/BoundaryConditions/Face[@rectangle='x+']/BCType[@label='Temperature']/@var" value="Neumann"   />
         <entry path="/Uintah_specification/Grid/BoundaryConditions/Face[@rectangle='x+']/BCType[@label='Density']/@var"     value="Neumann"   />
    </replace_values>
</Test>

<Test>
    <Title>wholeFace</Title>
    <sus_cmd>mpirun -n 16 sus </sus_cmd>
    <postProcess_cmd>compute_LODI_reflectionCoeff.py -dir x -index 160 100 0 -window 0.0016 0.0023</postProcess_cmd>
    <x>2</x>
    <replace_values>
         <entry path="/Uintah_specification/Grid/BoundaryConditions/Face[@side='x+']/BCType[@label='Pressure']/@var"    value="LODI" />
         <entry path="/Uintah_specification/Grid/BoundaryConditions/Face[@side='x+']/BCType[@label='Velocity']/@var"    value="LODI" />
         <entry path="/Uintah_specification/Grid/BoundaryConditions/Face[@side='x+']/BCType[@label='Temperature']/@var" value="LODI" />
         <entry path="/Uintah_specification/Grid/BoundaryConditions/Face[@side='x+']/BCType[@label='Density']/@var"     value="LODI" />
    </replace_values>
</Test>

<Test>
    <Title>partialFace</Title>
    <sus_cmd>mpirun -n 16 sus </sus_cmd>
    <postProcess_cmd>compute_LODI_reflectionCoeff.py -dir x -index 160 100 0 -window 0.0016 0.0023</postProcess_cmd>
    <x>3</x>
</Test>

</start>
