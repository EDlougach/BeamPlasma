# BeamPlasma

BeamPlasma provides axisymmetric equilibrium geometry for neutral beam calculations. It is an independent Python package. The first Stage 10B checkpoint implements the analytical Miller provider.

```python
from beamplasma import MillerBoundary, MillerEquilibrium

boundary = MillerBoundary(major_radius=0.65, minor_radius=0.35,
                          elongation=2.2, triangularity=-0.40)
equilibrium = MillerEquilibrium(boundary)

R, Z = equilibrium.boundary.contour()           # LCFS for plotting
rho = equilibrium.rho([0.65, 0.79], [0, 0.77])
volume = equilibrium.enclosed_volume([0, 0.5, 1])
```

`Boundary` exposes the closed LCFS contour, containment and bounds. `Equilibrium` exposes the boundary, axis, radial label, sampled surfaces and enclosed volume. Distances are in metres and volumes in cubic metres. Array-valued evaluations broadcast over the supplied coordinates. Points outside the LCFS have undefined radial labels and return NaN. Shell volumes are differences of enclosed volumes at the shell edges.

The analytical provider uses nested Miller surfaces, up–down symmetric about `z0`. The magnetic axis is assumed to coincide with the geometric centre. The dimensionless label `rho` is the ratio of the surface minor radius to the boundary minor radius. Triangularity is geometric, so the upper and lower apexes are at `R0 - a * delta`. Each surface uses the same elongation and triangularity. The provider integrates the toroidal volume over these surfaces and recovers the legacy elliptical volume when triangularity is zero.

## Development checkpoint

The Stage 10A audit established that HI-FNS drew a Miller boundary in Profiles and Summary and used an ellipse for legacy hotjass tracing and shell volumes. For the PONTE inputs above, the Miller LCFS encloses 3.566099 m³ and the legacy ellipse encloses 3.457816 m³. BeamPlasma derives its volume, containment and radial label from the same boundary. HI-FNS v0.2.0 and hotjass v0.9.0 are separate compatibility baselines.

The analytical provider supplies geometry at this checkpoint. The magnetic field contract and calculated and imported providers remain part of 10B. The field contract must specify signed cylindrical components and physical poloidal flux normalization. Stage 10C will consume the provider geometry in the deposition kernel. Stage 10D will expose the optional equilibrium selection and diagnostics in HI-FNS.

## Checks

```sh
python -m pip install .
python -m unittest discover -s tests -v
```
