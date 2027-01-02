# ICE discrete pressure work equation
Background: The internal energy equation in the continuum sense is an accurate method for tracking energy 
and can be used to recover the temperature. However while the continuum equations collapse to the internal
energy equation, the discrete forms of do not below is the formulation

### Continuum Formulation
Formulation can be found on pages 45 and 46 of Computational Fluid Dynamics 3e by J. Anderson et al.
The total inviscid energy equation is described as:
$$
\rho \frac{D}{Dt} (e + \frac{V^2}{2}) = \rho \dot{q} + \frac{\partial}{\partial x} (k \frac{\partial T}{\partial x}) 
                                                     + \frac{\partial}{\partial y} (k \frac{\partial T}{\partial y})
                                                     + \frac{\partial}{\partial z} (k \frac{\partial T}{\partial z})
                                                     - \frac{\partial (up)}{\partial x}
                                                     - \frac{\partial (vp)}{\partial y}
                                                     - \frac{\partial (wp)}{\partial z}
                                                     + \rho \vec{f} \cdot \vec{V}
$$

The invisicd kinetic energy equation is:

$$
\rho \frac{D}{Dt} (\frac{V^2}{2}) =  -u \frac{\partial p}{\partial x}
                                     -v \frac{\partial p}{\partial y}
                                     -w \frac{\partial p}{\partial z}
                                     +\rho(uf_x + vf_y + wf_z)
$$

When subtracting the two the invisicid internal energy equation is recovered with the recognition that from the product rule
$\frac{\partial (up)}{\partial x} = u\frac{\partial p}{\partial x} + p\frac{\partial u}{\partial x}$

$$
\rho \frac{D}{Dt} (e) = \rho \dot{q} + \frac{\partial}{\partial x} (k \frac{\partial T}{\partial x}) 
                                     + \frac{\partial}{\partial y} (k \frac{\partial T}{\partial y})
                                     + \frac{\partial}{\partial z} (k \frac{\partial T}{\partial z})
                                     - p\frac{\partial (u)}{\partial x}
                                     - p\frac{\partial (v)}{\partial y}
                                     - p\frac{\partial (w)}{\partial z}
$$

### Discrete Formulation
When taking the same exact approach but using the discrete equations, the direct discretization of the internal equation is 
not the same as the subtraction of the total and kinetic energy equations. Looking at just the pressure work term since that 
is where discrepency arise we can see the issue.
Half terms will be taken as the density based averages (e.g. $u_{i+1/2} = \frac{\rho_i u_i + \rho_{i+1} u_{i+1}}{\rho_i + \rho_{i+1}}$)
For reference directly discretizing the internal energy pressure work term is:
$$
p\frac{\partial u}{\partial x} = p_i \frac{u_{i+1/2} - u_{i-1/2}}{\Delta x} = 
\frac{p_i}{\Delta x} \left[ \frac{\rho_i u_i + \rho_{i+1} u_{i+1}}{\rho_i + \rho_{i+1}} - \frac{\rho_{i-1} u_{i-1} + \rho_i u_i}{\rho_{i-1} + \rho_i} \right]
$$

Starting with the total energy pressure work term: 
$$
\frac{\partial (up)}{\partial x} = \frac{up_{i+1/2} - up_{i-1/2}}{\Delta x} =
\frac{1}{\Delta x} \left[ \frac{\rho_i u_i p_i + \rho_{i+1} u_{i+1} p_{i+1}}{\rho_i + \rho_{i+1}} - \frac{\rho_{i-1} u_{i-1} p_{i-1} + \rho_i u_i p_i}{\rho_{i-1} + \rho_i} \right]
$$

And the kinetic energy pressure work term:
$$
p\frac{\partial (u)}{\partial x} =u_i \frac{p_{i+1/2} - p_{i-1/2}}{\Delta x} =
\frac{u_i}{\Delta x} \left[ \frac{\rho_i p_i + \rho_{i+1} p_{i+1}}{\rho_i + \rho_{i+1}} - \frac{\rho_{i-1} p_{i-1} + \rho_i p_i}{\rho_{i-1} + \rho_i} \right]
$$

Now subtracting the discrete total and kinetic energy pressure work terms the following is recovered:
$$
\begin{aligned}
\frac{\partial (up)}{\partial x} - p\frac{\partial u}{\partial x} =\;
& \frac{1}{\Delta x}\left(\frac{\rho_i u_i p_i + \rho_{i+1} u_{i+1} p_{i+1}}{\rho_i + \rho_{i+1}} - u_i\frac{\rho_i p_i + \rho_{i+1} p_{i+1}}{\rho_i + \rho_{i+1}}\right) \\
& - \frac{1}{\Delta x}\left(\frac{\rho_{i-1} u_{i-1} p_{i-1} + \rho_i u_i p_i}{\rho_{i-1} + \rho_i} - u_i\frac{\rho_{i-1} p_{i-1} + \rho_i p_i}{\rho_{i-1} + \rho_i}\right)
\end{aligned}
$$

In each parenthetical the $\rho_i u_i p_i - u_i \rho_i p_i$ terms cancel identically, leaving:

$$
\frac{\partial (up)}{\partial x} - p\frac{\partial u}{\partial x} =
\frac{1}{\Delta x}\left[ \frac{\rho_{i+1} p_{i+1}(u_{i+1} - u_i)}{\rho_i + \rho_{i+1}} + \frac{\rho_{i-1} p_{i-1}(u_i - u_{i-1})}{\rho_{i-1} + \rho_i} \right]
$$

This is the internal energy pressure work term recovered by subtraction of the discrete total and kinetic energy equations. It is not algebraically identical to the direct discretization derived above,
$$
p\frac{\partial u}{\partial x} = \frac{p_i}{\Delta x}\left[ \frac{\rho_i u_i + \rho_{i+1} u_{i+1}}{\rho_i + \rho_{i+1}} - \frac{\rho_{i-1} u_{i-1} + \rho_i u_i}{\rho_{i-1} + \rho_i} \right]
$$
which is the discrete analogue of the discrepancy noted in the continuum formulation above.


# ICE as the base of SPICE and FSPICE
SPICE (`CCA/Components/SPICE`) owns an ICE object and runs most of ICE's tasks unchanged, FSPICE (`CCA/Components/FSPICE`)
couples SPICE to MPM. An edit to ICE can change both.

- **Copied tasks.** Functions in `ICE.cc` marked "SPICE owns a modified copy" exist a second time in `SPICE.cc`. Port fixes to
  both. They are the schedule/task pairs of `computeVel_FC`, `computePressFC`, `computeDelPressAndUpdatePressCC`,
  `accumulateMomentumSourceSinks`, `accumulateEnergySourceSinks`, `computeLagrangianSpecificVolume` and
  `advectAndAdvanceInTime`, plus `scheduleTimeAdvance`. `viscousShearStress` is copied too but not marked.
- **Hooks.** `setCFDBlockName()` points ICE at another `<CFD>` block, `setAdvectorFactory()` replaces `AdvectionFactory`. Both must
  be called before `problemSetup()`. Plain ICE never calls them.
- **Advector hook.** `SecondOrderAdvector::adjustSlabs()` lets a derived advector change the slab values of the `vol_frac`
  advection. The default does nothing.
- **Input spec.** `spice_spec.xml` includes `ice_spec.xml`, so a new ICE option also works in SPICE. `CentralUpwind` is listed in
  the ICE spec only for that reason.
- **Model sources.** SPICE's PITCH sub-graph copies exactly the labels `ICE::zeroModelSources()` computes. Add a new source
  label in both places.
- **The string `"afterAdvection"`.** `conservedtoPrimitive_Vars` only computes `temp_CC`, `vel_CC`, `mach` and the species when it
  is scheduled with this string.

### Models that own the caloric EOS
A model such as gasCombustion can own a material's internal energy `e_s(T,Y)`. Then the energy carrier is `e_s` and not `cv*T`:
- `e_s` can be negative below the reference temperature, so do not clamp it or treat it as an error.
- Never compare it with `cv*T`. The two differ by a constant and by the composition.
- The exchange task needs the Lagrangian transported scalars, so they are scheduled before it. Without such a model the
  original order is kept and results stay bit-identical.

### Pressure work in SPICE
SPICE uses the discretely consistent form derived above, with the face volume flux of the pressure equation. See "Consistent
pressure work" in `SPICE/CLAUDE.md`.
