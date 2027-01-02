# FSPICE — notes for Claude agents

FSPICE couples SPICE (gas) to MPM (solid). The source comments are kept short on purpose: the reasons behind the code are
here and in `SPICE/CLAUDE.md`, which covers the cut-cell transport, forces, redistribution, exchange and wall fluxes.

If `CLAUDE.local.md`, `PROJECT_NOTES.md` or `BUG_*.md` exist in this directory, read them before changing a cut-cell rule.
They are one developer's working notes and are not in the repository.

## Structure

- FSPICE owns a `SPICE` object (which owns the `ICE` object) and an MPM object. It schedules them the way MPMICE does and
  has its own modified copies of the MPMICE tasks. MPMICE itself is not used. Port MPMICE fixes here too.
- `fspice` uses SerialMPM, `rfspice` uses RigidMPM. Without MPM materials FSPICE runs as SPICE.
- Limits: one level, one ICE material, at least 4 cells in a periodic direction. PITCH needs the scalar exchange model
  without convective heat transfer.
- PITCH runs MPM once per step. Later passes re-run only the gas with the solid frozen (`scheduleGasChainForPitch`).

## Solid volume fraction (`computeSolidVolFracP`)

- MPMICE's node-averaged solid mass spreads a sharp surface over about two cells. FSPICE takes the solid's volume fraction
  from the particles instead. The solid's mass, velocity, temperature and sp_vol stay node averages, so momentum and
  energy are conserved through the exchange.
- The nodal particle volume `r` is 1 inside, 1/2 at the surface, 0 in the gas. A node on a non-periodic domain face has
  half the control volume per face it lies on, whatever the BC.
- The signed distance is interpolated, not `r`. Interpolating `r` makes shallow walls wavy and lets gas at rest move.
- The interior flag needs all 8 nodes at least 5 % solid. GIMP spills a tiny volume one node row outside the surface.
- Boxes around the particles do not work: the deformation gradient drifts from the particle spacing and opens holes.

## End of the step (`computeSolidVolumeNext`, `computeSolidVolFracNext`)

- Gives the solid fraction the next step will find, from the moved particles. It has to agree to the last digit with the
  next step's value, so it uses `pXLabel_preReloc` and not the old position plus the displacement.
- A particle may have left a neighbor patch through any side, so the tasks need a particle layer all around. Uintah keeps
  one set of ghost particles for all tasks: asking for more layers than MPM does changes MPM's results.

## Surface geometry (`computeSurfaceGeometry`)

- One flat piece per cut cell: ELVIRA normal, PLIC plane. Contouring the nodal volume instead gives a wavy wall with a
  pressure drag that does not shrink with refinement.
- The plane that sets the apertures is fitted to the whole block, so the pieces of a flat wall line up. Wall fluxes and
  centroids use the cell's own volume. The fit may move the plane by at most half the cell's own gas or solid.
- Two surfaces less than a cell apart are not one plane. Where the plane misrepresents the block, a layer between two
  parallel planes is tried.
- At the domain edge the block contains copies of the edge cells. They count in the fit, but copies alone must not decide
  that a plane is wrong, otherwise round-off picks a floating gap in some cells of a flat wall.
- Known issue: the aperture of a face on the domain edge is averaged with the plane of a copied cell. A wall leaving the
  edge then opens its faces only halfway, in cells that depend on round-off.

## Equilibration pressure (`computeEquilibrationPressure`)

- Cells with real gas use ICE's volume fractions (`vol_frac = rho_CC*sp_vol`), so the pressure follows the gas's mass in the
  room it has. MPMICE's normalization by the total volume hides gas piling up at a wall.
- In a cut cell the solid's volume is held at its particles' value and the gas fills the rest. Gas and solid on two sides
  of a surface do not share a pressure. Letting the solid's EOS fill a volume the gas has not reached puts it in
  unphysical tension.
- Nearly covered cells (room below `phiMin/2`, `phiMin` = 1 %) use MPMICE's form.
- Trace gas is a placeholder. Its density is frozen, it takes no part in finding the pressure, books no pressure work and
  deforms with its host. With its own compressibility it takes far more than its share of the solid's work, and its
  energy goes negative.
- Blend volumes, not densities, for a partly held material. With blended densities the gas cannot expand past a fixed
  multiple of its old volume and no pressure fills the cell.
- Whether gas is real is judged at the pressure of the gas around the cell, not at the cell's own pressure (often the
  solid's) or 1 atm. Empty neighbours do not count as gas around it.
- A cell with no real gas and less than half full of solid is empty. There is no pressure to solve for.
- A Newton step below zero halves the pressure. The residual is convex, so a positive restart on the wrong side diverges.
- Extra cells hold a boundary copy of the solid density and do not get the cut-cell form.

## Other changes to the MPMICE tasks

- `computeGridVelocityStarBC`: `gVelocityStar` has no BCs when the solid's CC momentum is built. At a clamped node it holds
  the reaction, which the exchange would hand to the gas.
- `initializeCutCellGas`: refills the cut cells' gas to their room at t = 0. ICE fills from the geometry pieces, which
  do not match the particle surface exactly, and the cells would start at the wrong pressure. The initialization has no old DW,
  so neighbor particles are summed through cell corners.
- `interpolatePAndGradP`: a corner of a stretched CPDI particle can lie outside the domain. Use the
  nearest node.

## Input advice

- Use GIMP or CPDI for deforming walls. With linear shape functions, particles crossing cells open gaps in the wall.
- The exchange coefficients only act in cells of solid with trace gas. Use 0 for an adiabatic wall.
- Fast flow diagonal to the grid needs `cfl` 0.2, because ICE's time step is per direction.
- Explicit MPM has little margin in stiff walls. If a steel wall starts to peel, lower `timestep_multiplier` (0.5 is usually
  stable) before suspecting the gas.
- A rigid or specified contact without a velocity profile leaves the material stress-free and unheld. `problemSetup` warns.

## Known errors

- Gas squeezed by a cold moving wall overheats when its layer is much thinner than a cell.
- At the corners of a plate moving with the gas: pressure up to about 27 % and temperature up to about 50 K off.
- A sliver opening at the inside corner of a moving body overheats, because its room grows in jumps. Booking the
  jumps as work fixes that case but heats gas carried by fast walls, so the error is kept.
- Gas at rest beside a shallow, soft wall moves slightly.
- Wall shear and heat at shallow wall angles are too high on coarse grids. Judge walls by refinement, not on one grid.

## Regression tests: what goes wrong when the rule is broken

Inputs in `StandAlone/inputs/FSPICE`, list in `R_Tester/FSPICE.py`. The header of each input says what it checks and where
to look. All compare exactly.

### Static walls

| Test | Without the rule |
|---|---|
| `cutCellFloorFastFlow` | temperature goes negative in the small cut cells under a fast flow |
| `cutCellPlateTip` | the momentum of the cut cells at a plate's tip runs away |
| `restingCutRow` | a 6 % cut cell amplifies round-off until gas at rest moves |
| `flowPastSlivers` | 1 % slivers stand in the flow along a tilted wall as steps |
| `speciesOverCutRow`, `speciesOverWall45` | species leave the range they start in |
| `contactOverCutRow` | a cut cell at a hot/cold contact is drained in a few steps |
| `shockOverCutRow` | full cells beside the cut row are charged for heat booked only in cut cells |
| `flowStoppedOverCutRow` | a cut cell keeps its mass and loses its heat: negative internal energy |
| `detonationOverCutRow` | products and fresh gas mix through the cut cells ahead of the front |
| `inletOverCutRow` | a cut cell at the inlet receives a full cell's gas |
| `shockOverCylinder` | pressure builds up in cut cells and gas shoots out of them |
| `shockAlongTiltedWall` | the limiter is off at the wall, gas behind the front runs too fast |
| `viscousWall45` | round-off moves the wall stencil out by one cell layer and changes the friction |
| `warmGasColdWall45` | face values beside a tilted wall are extrapolated from cell to cell |
| `hotGasColdWall45` | density is not limited with the heat: gas gets hotter and faster than it started |
| `coolGasWall45` | gas heats at a wall of its own temperature, because `cv*T` is not the model's energy |
| `gasBehindATiltedSheet` | the shock's gas passes through a thin sheet |
| `viscousWallSplitInZ` | segmentation fault when a wall crosses a patch boundary in z |

### Moving and deforming walls

| Test | Without the rule |
|---|---|
| `recedingTiltedWall` | gas filling an uncovered cell is counted only in the cell that gives it |
| `fastRecedingWall` | no pressure fills the cell behind a wall receding at Mach 3, the solve fails |
| `coldWallClosesCells` | closed cells are charged for the wall's heat. Also shows the domain-edge aperture issue above |
| `inletOverOpeningCell` | the inlet fills a cell that has just cracked open as if it were a full one |
| `plateCarriedByTheGas`, `plateCarriedAlongALine` | a plate moving with the gas disturbs it |
| `plateOverPatchFace`, `plateOverPatchCorner` | the result depends on the patch layout |
| `fastRing` | a cell is still open when a fast wall passes over it |
| `restingSoftWall` | a wavy, trembling surface moves gas at rest |
| `filmHeldByGas` | the solid's placeholder volume rejects timesteps forever |
| `closingTube` | the solid's pressure in a closed cell pushes the gas beside it, the run stops |
| `tubeClosesFully` | a closed cell keeps trading with a trace of gas: negative energy just before the tube is shut |
| `fourCellGrain` | a sliver keeps gas that flowed through it |
| `burningCutSurface` | gas made at a burning surface shares its heat but not its mass |
| `ringUncoversCells` | a cell beside another newly uncovered cell gets a tenth of its gas, its heat goes below zero |

### Gaps, cracks and bodies that touch

| Test | Without the rule |
|---|---|
| `blocksPulledApart` | the gap between two parting blocks is never filled |
| `blocksPulledFast` | empty neighbours count as gas, a trace passes for real gas and loses more heat than it has |
| `crackOpensFast` | a trace of gas gets the whole cell and the full pressure beside it, in a crack that outruns the gas |
| `openingSliver` | the hottest cell in a sliver opening at an inside corner gets much hotter than its known error (about 50 K) |
| `narrowCrackOpens` | the openings along a crack narrower than a cell follow round-off, heat goes below zero |
| `softBlockLandsOnWall` | crashes as the block touches down: the waiting push falls on the last trace of gas in the closing row |
| `softBlockLandsAtOutflow` | the same at an outflow: the push stays after its gas has left the domain |
| `tiltedBlockLands` | crashes as the wedge under the block closes at the domain edge: one surface is read as two |
| `wallRecedesAtOutflow` | the cut cell at the outflow gains half its gas every step |

Reference problems with an exact or independent solution: `rayleighWall`, `rayleighColdWall`, `rayleighColdWall_45deg` (wall
shear and heat), `ridingPiston`, `shockSoftWall`, `heatIntoSteelWall`, `autoignitionSoftWall` (deformable wall), `movingWedge`
(oblique shock), `movingDisk`, `movingTiltedPlate`, `cutCellFlatWall` (isentropic), `coMovingTiltedPlate` (uniform flow).

## When changing a cut-cell rule

- Prefer one physical rule over a threshold or a case switch.
- Run the moving-wall tests first. Most rejected ideas fail there.
- Check several patch layouts, a narrow periodic domain, 3D, and a gas-only run.
- Judge wall accuracy by refinement. The coarsest grid has too few cells across the boundary layer.
- Runs where round-off decides (`coldWallClosesCells`, `softBlockLandsOnWall`) can change a lot from a tiny change. Look at the
  extremes of T, p and velocity before replacing a gold standard.
- `SCI_DEBUG` streams: `FSPICE_NORMAL_COUT`, `FSPICE_DOING_COUT`, `FSPICE_DBG_EqPress` (every iteration of a failing cell).
