# SPICE — notes for Claude agents

SPICE (Semi-implicit Pressure Iterated Compressible EOS) is a single-fluid compressible flow component built on ICE.
The source comments are kept short on purpose: the reasons behind the code are here. Method write-up:
`Docs/PIMPLE_KT_method.pdf`.

## Structure

- SPICE owns an `ICE` object (`d_ice`) the way MPMICE does. ICE parses the `<CFD><SPICE>` block and most tasks are
  scheduled through `d_ice`. SPICE owns only the tasks it changes.
- These tasks are copies of ICE's (or of `ScalarExch`'s) with modifications. Port ICE fixes to both:
  `accumulateEnergySourceSinks`, `accumulateMomentumSourceSinks`, `computeLagrangianSpecificVolume`,
  `advectAndAdvanceInTime`, `viscousShearStress`, `computeVel_FC`, `computePressFC`,
  `computeDelPressAndUpdatePressCC`, and the exchange tasks in `Exchange/InterfaceScalarExch.cc`.
- `computeVel_FC`, `computePressFC` and `computeDelPressAndUpdatePressCC` fall back to ICE's task when the
  Kurganov-Tadmor option that changes them is off.
- `Core/CentralUpwind.h` and `Core/CutWallFit.h` are pure math. `Core/SPICELabel` holds only labels ICE does not have.
- The gas-solid interface models used by FSPICE also live in SPICE. They do nothing without MPM materials, and
  gas-only results must stay bit-identical when they change. Stand-alone SPICE rejects MPM materials.
- Limits: one level, exactly one ICE material (species are transported scalars), no impICE with KT or PITCH, no
  turbulence model with PITCH.

## Kurganov-Tadmor fluxes

- `computeCentralWeights` gives the face weights, `computeCentralFluxes` the mass fluxes, `CentralUpwindAdvector`
  carries everything else with those fluxes. Names follow reactingPimpleCentralFoam.
- `kappa` blends the full KT flux (1) with the pressure-based upwind flux (0).
- The limiter uses forms in `1/r` for `r > 1`. The textbook forms give inf/inf for trace species at a front.
- No KT dissipation on a domain face with no flow through it. Reconstructing from the extra cell there acts as a
  numerical wall drag and, with a Dirichlet temperature, a heat flux.
- The KT face pressure has no impedance-jump (Riemann) term on purpose: a dissipative face pressure can collapse the
  induction zone of a detonation. If an induction zone looks wrong, try `<facePressure> false` first.
- Face fluxes needed at the high face of a patch's last cell are computed on demand, or fetched with 2 ghost cells. A
  patch's SFC iterator does not include the face shared with the neighbor patch.

## PITCH outer loop (Picard ITeration of the fluid CHain)

- `nOuterCorrectors > 1` re-runs the fluid chain in a sub-scheduler. The main graph is pass 0. Later passes are
  blended, `X^k = X^n + (1-theta)(X_adv0 - X^n) + theta (X_sub - X^(k-1))`.
- Total energy is blended, not internal energy. Blending internal energy creates or destroys heat.
- Model sources are evaluated once and frozen.
- Anything the sub-graph reads through `ParentNewDW` must also be required by the `pitchOuterLoop` task, otherwise the
  scheduler scrubs it.
- In the sub-graph `OldDW` is the previous iterate, not time n. The cut-cell transfers need the time-n mass, so cut
  cells are reset to time n before every pass. Letting them iterate crashes or breaks the equilibration.
- The reset includes the pressure. In a solid cell the equilibration returns about the pressure it starts from, so
  otherwise the solid's dilatation is added once per pass.
- `theta = 1` can diverge on a strong shock tube.

## Consistent pressure work

ICE's pressure work does not match the kinetic energy its pressure force adds, so internal + kinetic energy is not
conserved discretely and post-shock temperatures come out low. SPICE always uses

    int_eng_source_m = f_theta_m * ( -delT*( TE_flux - KE_work ) )

- `TE_flux` is the flux of `press_FC*phi`, with `phi` the mixture face volume flux the pressure equation used. One
  value per face, so it telescopes.
- `KE_work` is the kinetic energy from the same `press_FC` differences as in the momentum equation. It uses
  `u^(n+1/2)`. With `u^n` every step heats by `|mom_source|^2/(2 mass)`.
- Gravity and viscous sources stay out of it. Viscous dissipation is a separate source.
- The mixture work is computed once and split by `f_theta = vol_frac*kappa/sumKappa`. In a stiff/compliant pair the
  compliant material must take nearly all of the work.
- With MPM materials the work is done face by face with the mixture velocity `W` over all materials, and the MPM share is
  dropped (MPM keeps its own energy). A trace gas inside a solid holds almost no energy, so any residual in a solid
  cell drives it negative. That is why `W` includes the solids and why the half step is taken on the mixture.
- Known limit: a compressible phase present only in trace amounts in a stiff host multiplies whatever residual is left.
- `advectAndAdvanceInTime` advects total energy and recovers the internal energy, so the kinetic energy lost by the
  momentum advection becomes heat.
- In `computeLagrangianSpecificVolume` the thermal expansion scales with the material's own volume (`TMV`), not the cell
  volume. Otherwise gas cooled by a wall can lose more than its whole volume.

## Cut cells: terms

| Term | Meaning |
|---|---|
| solid fraction `s` | `solidVolFracP_CC`, from the particles (see `FSPICE/CLAUDE.md`) |
| room | `1 - s`, the part of the cell open to gas |
| aperture `alpha_f` | open fraction of a face |
| trace gas / placeholder | gas vol_frac <= 1e-3: numerical filler inside the solid. Real gas from 1e-2, linear between |
| cut cell | `0 < s < 1` |
| dead / closing | the surface covers the cell by the end of the step: it takes no gas and sends its gas away |
| small | a cell that is filled from, or mixed with, its neighbours |
| sliver | too little room to hold real gas (< 1 %), but with open faces: passes on what flows in |
| `sharedPart` | 1 below 5 % room, 0 above 10 %: how far a cell's gas belongs to its neighbours |

The classes are set once, in `computeCentralFluxes`, and stored in `cutRedistClass_CC`. Everything downstream
(redistribution, inflow) must use those and not its own test. Weights are linear between two thresholds so nothing
switches on round-off; keep it that way.

## Cut-cell transport (`computeCentralFluxes`, `<interfaceTransport> donorAcceptor`)

- Finite-volume form over the gas part of the cell, `d(rho phi V)/dt + sum alpha_f rho_f u_f A_f = 0`. No flux crosses the
  surface. `donorAcceptor` is a historical name.
- KT is off on faces of cut cells, because its dissipation moves trace gas in and out of the solid. Instead the face
  velocity gets the part a pressure jump drives (impedance-weighted, backward Euler). Without it pressure builds up in cut
  cells and slivers drain along the wall.
- `predictCutRoom` gives the room at the end of the step. What a surface sweeps beyond its cell goes to the next
  cell. Clipping it at the cell makes the gas in front of a piston lose the swept room twice.
- A static sliver must pass gas on. Closing it puts a step in the wall, with stagnation and suction pressures and a drag
  of the order of the wall shear.
- Faces between two regular gas cells use reconstructed values. A first-order donor value there acts as a large
  cross-stream viscosity at tilted walls. Mixing, filling and closing transfers use the donor's value, because they can
  take up to half a cell's gas and a reconstructed value would overdraw it.
- On the wall side of the stencil the cell beyond the wall is replaced by the gas cell at the wall. Continuing the
  profile linearly through the wall switches the limiter off, and a shock front runs ahead along the wall.
- Small cells are merged with their targets in momentum, energy, sp_vol and scalars (`daMergeFace`), not only in mass.
  Alone, a few percent of a cell's gas answers the full face forces and runs away.
- A closing cell with no open face sends its gas to the neighbours by room. An outflow face counts as an open neighbour.

## Forces and work in cut cells

- Force on the gas: `-sum alpha_f A_f n_f (press_FC - p_B)`. The solids take the rest, so the total is MPMICE's. MPMICE's
  `-vol_frac grad(p)` would use the solid's face pressure on the gas.
- `p_B` is the gas pressure at the surface piece's centroid: linear extrapolation plus a limited reflecting-wall term.
  The result is exact for a linear pressure field.
- Only gas joined through an open face counts as a neighbour. What lies beyond a thin wall is another gas.
- A face toward a cell without gas is a wall and pushes back with the gas's own pressure. The pressure stored in a
  closed cell is the solid's contact stress and must never push gas or do work on it.
- The gas's work in a cut cell is built from its own force, face flux and velocity. The part from face-to-cell
  differences may heat the gas but not cool it below the isentropic `-p dV`.
- What a small cell cannot take alone (`cutDeferred*`) waits for the redistribution: the shared part, a push that changes
  the speed by more than the speed of sound, a loss of more than half its heat.

## Redistribution (`redistributeCutCells`)

Colella et al. (2006) hybrid update. A cut cell keeps `kappa` of its own change plus `1 - kappa` of the neighbourhood's, and
hands the difference to its neighbours by mass.

- Every field takes the same operations with one common limit: mass, momentum, total energy, sp_vol and species. With
  separate limits a cell keeps its mass and loses its heat.
- Sources are redistributed too, not only fluxes. Otherwise a steady flame keeps its heat and hands on the cold gas.
- The relaxation is limited so each touched cell stays within the gas states around it. The rest is an exchange of equal
  volumes at the cells' own states. Unlimited, a contact or flame over a cut row makes states no gas around it has.
- A cell trades only with cells it is joined to through open faces, otherwise gas passes through thin sheets.
- The room the cell really finds at the end of the step comes from the particles (`solidVolFracNext`). The difference to
  the prediction is filled with the neighbours' gas as it is, at no work. Booking it as work heats gas carried along by a
  fast wall.
- The swept room's gas and the relaxed change must be limited together. In a uniform flow carrying the surface they cancel.
- It needs `m_nRedistGhost` ghost layers. Check narrow periodic domains and several patches after touching it.

## Interface exchange (`InterfaceScalarExch`)

- The exchange coefficients K, H model materials mixed in a cell. A cell cut by a sharp surface is not mixed, so the lock
  only acts where the solid holds trace gas (`lockWeight`). Locking real gas in a cut cell carries it with the solid and
  traps it inside.
- The per-mass factor uses `v_ex = theta_m V/M_m`. The solid's volume fraction comes from its particles and its mass from
  the nodes, so the specific volume would create momentum and energy next to a surface.
- At the surface face every material takes the solid's face velocity from before the exchange. Otherwise a small leak of
  gas velocity into a pure solid cell is divided by the solid's compressibility and grows every step.
- Weighting this condition by the closed part of the face was tried and lets gas into nearly full cells.
- At most `MAX_MATLS` (8) materials.

## Wall shear and heat (`interfaceShear`, `interfaceConduction`)

- ICE's face flux uses the harmonic mean of `coeff*vol_frac`, about zero against the trace gas in the solid, so the
  surface needs its own flux. Both functions use the same gas-solid pairs (`forInterfacePairs`) over the true area and
  normal of the surface piece.
- The wall gradient comes from two points on the normal (`ebNormalStencil`), with weights that vary smoothly with how the
  surface cuts the grid. A switch between cell rows changes the friction by tens of percent from cell to cell.
- The gas node must hold real gas, otherwise a closed cell pays for the heat and shear of the gas above it.
- Transport properties are harmonic means with the value at the surface temperature, as at a Dirichlet wall.
- Both are point implicit and use start-of-step values, so every PITCH pass books the same exchange.
- On when the gas material has a viscosity or conductivity in the input. gasCombustion fills those fields regardless, so
  do not test the fields.
- `viscousShearStress` reflects the velocity only in cells locked to the solid. Reflecting every cell with `s >= 1/2` makes
  a second wall inside the gas.
- Known limit: at shallow wall angles shear and heat are too high on coarse grids.

## Wall fit (`Core/CutWallFit.h`, `cutWallPlanes`)

Read cell by cell along the axes, a boundary layer at a tilted wall looks jagged and the limiter clips it. Next to a cut
wall the face values come from a quadratic in the distance to the wall.

- Weights are products over the directions, so a 1-cell-deep and a 4-cell-deep grid give the same fit.
- The step to the face is limited by the slope on the cell's other side, otherwise layers thinner than a cell zigzag.
- The steps from both sides together are limited by the mean jump to keep some upwinding. Using the pair's own jump
  removes it and waves grow along the wall.
- What leaves a cell is limited so the gas left behind stays within its neighbours and the wall. Velocity, energy and
  density need the same limit.
- The gas's energy at the wall comes from the model that owns the caloric EOS, not from `cv*T`.
- No fit at corners, at face-aligned walls, or without viscosity and conductivity. Species are not fitted.

## Inflow on a cut domain face (`cutInflowBC`)

The prescribed density is the gas's own, the extra cell's `rho_CC` is that times the room. Nothing flows into a closed
cell. Otherwise a cut cell at an inlet receives a full cell's gas.

## Debugging

- `SCI_DEBUG` streams: `SPICE_tasks`, `SPICE_PITCH` (residual of each pass), `SPICE_pressWork` (the volume flux against the pressure equation's dilatation).
- In the OldDW `vol_frac_CC` is from the start of the previous step, while `rho_CC`, `sp_vol_CC` and `temp_CC` are from its
  end. The end-of-step gas fraction is `rho_CC*sp_vol_CC`.

## Testing

`R_Tester/SPICE.py` covers each KT switch, both PITCH exits, chemistry, diffusion and run time. Any change to the
interface models also needs `R_Tester/FSPICE.py`; gas-only results must not change at all.
