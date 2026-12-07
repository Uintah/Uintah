# Lodi_blastReflection.tst: |R| for each x+ face treatment.
# allRuns.out columns: <x> <|R|>,  x = 1 wall, 2 wholeFace, 3 partialFace
# uncomment below for post script output
set terminal postscript color solid "Times-Roman" 14
set output "blastReflection.ps"

set grid ytics
set xrange [0.5:3.5]
set yrange [0:*]
set xtics ("wall" 1, "wholeFace" 2, "partialFace" 3)
set boxwidth 0.5
set style fill solid 0.5

#title
#xlabel
#ylabel
#label

plot 'allRuns.out' using 1:2 t 'LODI |R|, centerline probe' with boxes, \
     'allRuns.out' using 1:2:(sprintf("%.4f", $2)) notitle with labels offset 0,1

!ps2pdf blastReflection.ps
