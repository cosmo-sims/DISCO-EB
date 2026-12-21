# Building models

`discoeb.models` defines the following built-in cosmological models:

| Model | Components added to `LCDM` |
|---|---|
| {py:class}`~discoeb.LCDM` | CDM, baryons, photons, massless neutrinos, a cosmological constant, Thomson scattering |
| {py:class}`~discoeb.LCDM_MNU` | {py:class}`~discoeb.components.species.MassiveNeutrinos` |
| {py:class}`~discoeb.W0WACDM` | {py:class}`~discoeb.components.species.DarkEnergy` in place of the cosmological constant |
| {py:class}`~discoeb.W0WACDM_MNU` | both |

## Constructing a new model

New cosmological models can be built by defining a new class that inherits from existing models and/or base components that define new species or physics.

```python
from discoeb import LCDM
from discoeb.components.species import MassiveNeutrinos

class LCDM_MNU(LCDM, MassiveNeutrinos):
    """LCDM with massive neutrinos."""
```

Model settings, such as the lengths of the
multipole hierarchies, are defined via class keyword arguments. The following example defines a model with fewer photon and neutrino multipoles:

```python
class Coarse(LCDM, LMAX_G=10, LMAX_NR=10):
    """LCDM with fewer photon and neutrino multipoles."""
```

You can also modify an existing model by adding, removing or swapping components, or changing its settings, as follows:

```python
from discoeb.components.species import CosmologicalConstant, DarkEnergy, Fluid

LCDM.swap(CosmologicalConstant, DarkEnergy, name="w0waCDM")
LCDM.add(Fluid.named("dr"), name="LCDM+dr")   # parameters dr_omega, dr_w, dr_cs2
LCDM.remove(CosmologicalConstant, name="CDM")
LCDM.with_settings(LMAX_G=20)
```

## Writing a new component

Components are base classes that model a particular fluid species, interaction between species, or gravitational theory. A new component is defined by creating a new class that inherits from an existing component like {py:class}`~discoeb.components.Species`. It declares its state, cosmological parameters and settings as class attributes. Its `@derivative` methods define contributions to the Einstein-Boltzmann equations, and `@contributes` methods mark summed quantities that they contribute to. 

Components consist of the following elemtents:

- `State(size, initial=...)` is a state, scalar by default, with `initial` its starting value.
- `Parameter(default)` defines a run-time parameter of the model.
- `Setting(defult)` defines a compile-time constant.
- `@derivative("x")` marks a contribution to the rate of the state `x`, in
  conformal time.
- `@contributes("rho")` marks a contribution to a summed quantity. The gravity
  components read the sums `rho`, `pressure`, `delta_rho`, `momentum` and
  `stress`, and the initial conditions read `rho_matter`, `rho_radiation`
  and `rho_free_streaming`.

The methods compile to CUDA device code, so they must be written in plain Python. `math` functions and
plain loops with bounds fixed by settings are acceptable. A model missing a quantity that
one of its components' methods requires as an input will error at compile time.

For example, the following component adds a dark radiation species which
feels a drag. It inherits from the built-in `Fluid` component, which evolves
the density contrast $\delta$ and the velocity divergence $\theta$ of a
fluid with equation of state $w$ and sound speed $c_s^2$. It sets the
defaults of both inherited parameters to those of radiation,
$w = c_s^2 = \tfrac{1}{3}$, and introduces one new cosmological parameter,
the drag rate $\gamma$. The method `radiation` adds the inherited background
density to the radiation density that sets the adiabatic initial conditions.
The `drag` method contributes $-\gamma\theta$ to the conformal-time
derivative of $\theta$, in addition to the inherited Euler equation. The new
state and parameters are prefixed with `dr` so they remain unique. The new
model is then solved for two cosmologies, one without the new species and
one with a physical density $\omega_\mathrm{dr} = 2\times10^{-6}$ and a drag
rate $\gamma = 10^{-2}\,\mathrm{Mpc}^{-1}$.

```python
from jax.typing import ArrayLike
from discoeb import LCDM
from discoeb.components import Parameter, contributes, derivative
from discoeb.components.species import Fluid

class SelfDraggedDarkRadiation(Fluid):
    # new defaults for the inherited parameters
    w: ArrayLike = Parameter(1.0 / 3.0)
    cs2: ArrayLike = Parameter(1.0 / 3.0)
    # a new parameter: the drag rate in 1/Mpc
    gamma: ArrayLike = Parameter(0.0)

    # count the inherited density as radiation in the initial conditions
    @contributes("rho_radiation")
    def radiation(self, density):
        return density

    # add a drag to the inherited Euler equation
    @derivative("theta")
    def drag(self, theta, gamma):
        return -gamma * theta

# a name prefixes the generic states and parameters: dr_delta, dr_omega
LCDM_DR = LCDM.add(SelfDraggedDarkRadiation.named("dr"), name="LCDM+dr")
```

The new model solves like a built-in one. The following solves it for a cosmology without the species and one with $\omega_\mathrm{dr} = 2 \times 10^{-6}$ and $\gamma = 10^{-2}\,\mathrm{Mpc}^{-1}$:

```python
import numpy as np
from discoeb import solve_eb

fiducial = LCDM_DR(
    omega_b=0.02239, omega_c=0.12, omega_de=0.3108, dr_omega=0.0,
    A_s=2.1e-9, n_s=0.966, T_cmb=2.7255, Y_He=0.2454, N_eff=3.046,
)
# cosmologies are immutable: replace returns a modified copy
cosmologies = [fiducial, fiducial.replace(dr_omega=2.0e-6, dr_gamma=1.0e-2)]

k = np.geomspace(1e-4, 1.0, 64)    # wavenumbers in 1/Mpc
a = np.geomspace(1e-6, 1.0, 100)   # scale factors, ending today

values = solve_eb(
    cosmologies, k, a,
    keep=("delta_c", "dr_delta", "dr_theta"),
)
# values.shape == (2, 3, 64, 100): (cosmology, quantity, k, a)
```
