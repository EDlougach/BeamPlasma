# BeamPlasma

BeamPlasma provides axisymmetric equilibrium geometry for neutral beam calculations. It is an independent Python package for analytical Miller, reduced fixed-boundary, and imported G-EQDSK equilibria.

```python
from beamplasma import MillerBoundary, MillerEquilibrium

boundary = MillerBoundary(major_radius=0.65, minor_radius=0.35,
                          elongation=2.2, triangularity=-0.40)
equilibrium = MillerEquilibrium(boundary)

R, Z = equilibrium.boundary.contour()           # LCFS for plotting
rho = equilibrium.rho([0.65, 0.79], [0, 0.77])
volume = equilibrium.enclosed_volume([0, 0.5, 1])
```

`Boundary` exposes the closed LCFS contour, containment and bounds. `Equilibrium` exposes the boundary, axis, radial label, sampled surfaces, enclosed volume, signed poloidal flux and field. Distances are in metres, volumes in cubic metres, and fields in tesla. Array-valued evaluations broadcast over the supplied coordinates. Points outside the LCFS have undefined radial labels and return NaN. Shell volumes are differences of enclosed volumes at the shell edges.

The analytical provider uses nested Miller surfaces, up–down symmetric about `z0`. The magnetic axis is assumed to coincide with the geometric centre. The dimensionless label `rho` is the ratio of the surface minor radius to the boundary minor radius. Triangularity is geometric, so the upper and lower apexes are at `R0 - a * delta`. Each surface uses the same elongation and triangularity. The provider integrates the toroidal volume over these surfaces and recovers the legacy elliptical volume when triangularity is zero.

## Development checkpoint

The Stage 10A audit established that HI-FNS drew a Miller boundary in Profiles and Summary and used an ellipse for legacy hotjass tracing and shell volumes. For the PONTE inputs above, the Miller LCFS encloses 3.566099 m³ and the legacy ellipse encloses 3.457816 m³. BeamPlasma derives its volume, containment and radial label from the same boundary. HI-FNS v0.2.0 and hotjass v0.9.0 are separate compatibility baselines.

## Signed flux and fields

The package uses signed poloidal flux ψ in Wb/rad with B_R = −∂ψ/∂Z / R and B_Z = ∂ψ/∂R / R. The field order is (B_R, B_φ, B_Z), with +φ counter-clockwise as seen from above. B_φ is F/R with the sign retained. The calculated and imported radial label is the square root of (ψ − ψ_axis)/(ψ_edge − ψ_axis). The explicit LCFS defines containment. The gridded providers report the flux discrepancy at that contour. They use the axis-connected closed contour to compute interior shell volumes.

- `MillerEquilibrium(boundary, plasma_current_A, toroidal_field_T)` uses quadratic flux in the minor-radius ratio, normalized to the specified signed current by the circulation of the magnetic field at the LCFS. It assumes constant F.
- `CalculatedEquilibrium.from_boundary(boundary, plasma_current_A, toroidal_field_T)` solves the reduced fixed-boundary equation with current density proportional to 1 − ψ_N, normalized to the supplied signed current. The finite-difference stencil places exterior Dirichlet values at the Miller LCFS intersections. The model assumes constant F and does not infer a discharge from a measurement.
- `GEQDSKEquilibrium.from_file(path, flux_scale=1.0)` reads explicit LCFS and limiter points separately, retains the signed F and supplied safety-factor profiles, and uses the grid as supplied. Set `flux_scale` to ±1 for Wb/rad or ±1/(2π) for Wb, following the source file convention. The package contains only synthetic test fixtures. The earlier EQDSK_trans source audit informed the choice of interfaces.

## Neutral deposition

`beamplasma.deposition.FluxTrace` traces weighted straight rays through a revolved LCFS contour and separates multiple plasma intervals from vacuum gaps. A central cylinder can terminate a ray. For each energy component, `deposit` uses midpoint sampling and the supplied attenuation coefficient in inverse metres to integrate Beer–Lambert survival and births. Shell volume converts births to a density rate. The output also gives birth-weighted pitch and the transmitted and intercepted powers. The LCFS intersection is exact on its sampled polygon. Miller geometry uses 1,201 points by default to approximate its smooth contour.

HI-FNS supplies the hotjass v0.9.0 aperture weights and stopping cross sections through its adapter. Prompt or delayed ion orbit losses, slowing down and stationary source coupling are downstream operations outside this neutral kernel.

## Checks

```sh
python -m pip install .
python -m unittest discover -s tests -v
```

## Stationary operating points

`beamplasma.operating_point.EquilibriumModel(model, provider)` accepts a
`hotjass.core.HotJassModel` from hotjass 0.9.0. Install that optional dependency
in the calling application's environment. Providers are `analytical_miller`
and `calculated_2d`. Call `operating_point()` to solve and
`current_drive(point)` for NBCD and bootstrap diagnostics. Radial profiles are
tabulated in the square root of the enclosed volume fraction.

The coupling traces neutral birth and pitch through the equilibrium, then
uses the existing stopping fits at their 10 keV reference temperature and the
analytical prompt, delayed and CX loss models. Thermal and fast-ion
integrals use the selected equilibrium volume. The stationary-balance and
current modules adapt hotjass 0.9.0 under the bundled Apache-2.0 license.
