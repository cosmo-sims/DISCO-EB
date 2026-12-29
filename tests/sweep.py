"""
Helpers that define sweeps of the parameter space.

Not a test file. ``test_models.py`` calls the ``check_*`` functions;
:func:`swept` solves each model's sweep once a session. Every launch here
keeps ``PK_KEEP``, so a model's sweep, its crossing and its self-convergence
share one kernel.
"""

import functools

import numpy as np
import pytest
from helpers import (
    MATTER_THERMO_WEIGHT,
    PK_KEEP,
    REFERENCE_COSMOLOGY,
    _class_base,
    _matter_power,
    class_subset,
    cosmologies_of,
)

SWEEP_SEED = 20261113
N_SWEEP = 32
SWEEP_K = np.geomspace(1.0e-4, 1.0, 64)

BOUNDS = {
    "Omega_m": (0.2, 0.45),
    "Omega_b": (0.035, 0.065),
    "H_0": (55.0, 85.0),
    "N_eff": (2.5, 4.0),
    "Y_He": (0.2, 0.3),
}
"""The Latin hypercube's box, shared by every model; ``T_cmb``, ``A_s`` and ``n_s`` stay fixed."""

MODEL_BOUNDS = {
    "lcdm": {},
    "w0wacdm": {"w_DE_0": (-1.3, -0.7), "w_DE_a": (-0.5, 0.5)},
    "lcdm-m_nu": {"m_nu": (0.02, 0.6)},
}
"""Each model's own parameters. ``w_DE_0 + w_DE_a`` stays below -0.2 in the box."""


def _model(name):
    from discoeb.models import LCDM, LCDM_MNU, W0WACDM

    return {"lcdm": LCDM, "w0wacdm": W0WACDM, "lcdm-m_nu": LCDM_MNU}[name]


def sweep(name, n=N_SWEEP, seed=SWEEP_SEED):
    """``n`` parameter dictionaries of model ``name`` on a Latin hypercube at a fixed seed."""

    from scipy.stats import qmc

    bounds = {**BOUNDS, **MODEL_BOUNDS[name]}
    lo, hi = np.array(list(bounds.values())).T
    points = qmc.scale(qmc.LatinHypercube(d=len(bounds), seed=seed).random(n), lo, hi)
    cosmologies = []
    for row in points:
        param = {**REFERENCE_COSMOLOGY, **dict(zip(bounds, map(float, row)))}
        if "m_nu" in param and name == "lcdm-m_nu":
            param["N_mnu"] = 1.0
        cosmologies.append(param)
    return cosmologies


def _crosses_phantom_divide(param):
    """Whether CPL's ``w(a)`` passes through -1 for ``0 < a < 1``."""

    today = param["w_DE_0"] + 1.0
    early = param["w_DE_0"] + param["w_DE_a"] + 1.0
    return today * early < 0.0


def _matter_power_and_steps(model, cosmologies, **options):
    """``P(k)`` at :data:`SWEEP_K` through ``solve_eb``, and each trajectory's step count.

    The steps come from a second launch of the same trajectories with the
    same settings, hook and states it reads, so on the same kernel, whose modax call
    returns them: ``(n_k, n_cosmologies)`` loop steps, which stop at
    ``max_steps``.
    """

    import jax
    from helpers import _solve_batch

    from discoeb.solver._kernel import _hook_reads, _keep_hook

    options.setdefault("thermo_weight", MATTER_THERMO_WEIGHT)
    batch = cosmologies_of(model, cosmologies)
    pk = np.asarray(jax.block_until_ready(_matter_power(SWEEP_K, batch, **options)))
    (_, _, stats), _, k_sorted = _solve_batch(
        model,
        batch,
        SWEEP_K,
        save_hook=_keep_hook(model.resolved(), (), PK_KEEP),
        save_states=_hook_reads(
            model.resolved(), (), PK_KEEP, len(model.state_names())
        ),
        save_history=False,
        return_stats=True,
        **options,
    )
    steps = np.asarray(stats["loop_steps"]).reshape(len(k_sorted), len(cosmologies))
    return pk, steps


def _class_pk(param, k_values):
    """CLASS's linear ``P(k)`` of the cold dark matter and baryons today, in Mpc^3.

    The settings of the existing comparison, plus the dark-energy fluid
    (without PPF where ``w`` does not cross -1, so the same equations as
    DISCO-EB's) and one massive species at DISCO-EB's neutrino temperature.
    """

    Class = pytest.importorskip("classy").Class
    settings = {
        **_class_base(param),
        "A_s": param["A_s"],
        "n_s": param["n_s"],
        "k_pivot": 0.05,
        "output": "mPk",
        "P_k_max_1/Mpc": float(k_values[-1]) * 1.1,
        "z_max_pk": 0.0,
    }
    if param.get("w_DE_0", -1.0) != -1.0 or param.get("w_DE_a", 0.0) != 0.0:
        settings.update(
            {
                "Omega_Lambda": 0.0,
                "w0_fld": param["w_DE_0"],
                "wa_fld": param["w_DE_a"],
                "cs2_fld": param["cs2_DE"],
                "use_ppf": "yes" if _crosses_phantom_divide(param) else "no",
            }
        )
    if param.get("N_mnu", 0.0):
        settings.update(
            {
                "N_ncdm": 1,
                "deg_ncdm": param["N_mnu"],
                "m_ncdm": param["m_nu"],
                "T_ncdm": (4.0 / 11.0) ** (1.0 / 3.0),
            }
        )
    cosmo = Class()
    cosmo.set(settings)
    try:
        cosmo.compute()
        # CLASS has P_cb only beside massive neutrinos; without them it is P_m
        pk = cosmo.pk_cb_lin if settings.get("N_ncdm") else cosmo.pk_lin
        return np.array([pk(float(k), 0.0) for k in k_values])
    finally:
        cosmo.struct_cleanup()
        cosmo.empty()


def _swept_cosmologies(name):
    """The sweep of model ``name`` the tests gate: CPL histories that cross -1 left out."""

    return [c for c in sweep(name) if not _crosses_phantom_divide(c)]


@functools.lru_cache(maxsize=None)
def swept(name):
    """One model's sweep, solved in one batch: ``(name, cosmologies, P(k), steps)``."""

    cosmologies = _swept_cosmologies(name)
    pk, steps = _matter_power_and_steps(_model(name), cosmologies)
    return name, cosmologies, pk, steps


def check_sweep_is_stable(name):
    """Every cosmology of the sweep gives a finite, positive ``P(k)`` well within ``max_steps``.

    Measured 2026-11-13 (64 modes): the most loop steps a trajectory took was
    469 for LCDM, 501 for W0WACDM and 1105 for LCDM_MNU, against a
    ``max_steps`` of 20000.
    """

    from discoeb.solver._kernel import PERTURB_MAX_STEPS

    name, cosmologies, pk, steps = swept(name)
    assert pk.shape == (len(cosmologies), len(SWEEP_K))
    bad = ~(np.isfinite(pk) & (pk > 0.0)).all(axis=1)
    assert not bad.any(), (
        f"{name}: P(k) not finite and positive for {np.flatnonzero(bad)}"
    )
    worst = int(np.argmax(steps.max(axis=0)))
    assert steps.max() < PERTURB_MAX_STEPS // 10, (
        f"{name}: {steps.max()} steps for {cosmologies[worst]}"
    )


SWEEP_PK_GATES = {"lcdm": 6.0e-3, "w0wacdm": 7.0e-3, "lcdm-m_nu": 9.0e-3}
"""Largest ``|P / P_CLASS - 1|`` over the sweep's modes and cosmologies.

Measured 2026-11-13 over ``k`` in 1e-4 to 1 Mpc^-1 (median of each
cosmology's maximum, then the sweep's maximum):

- ``lcdm``, 32 cosmologies: 3.7e-3, 5.0e-3, at the highest ``k`` (8.6e-1 to
  1); below ``k = 0.3`` at most 2.5e-3, below 0.01 at most 1.4e-4.
- ``w0wacdm``, the 25 that do not cross -1: 3.5e-3, 5.9e-3, also at the
  highest ``k``.
- ``lcdm-m_nu``, 32 with one species of 0.02 to 0.6 eV: 3.7e-3, 7.7e-3, the
  largest at ``k ~ 0.1`` for the heaviest masses (0.49 to 0.58 eV), the
  three-node momentum quadrature (``NQMAX = 3``).
"""


def check_sweep_matches_class(name, most=8):
    """``P(k)`` of ``most`` of the sweep's cosmologies agrees with CLASS (default precision) to the measured gate.

    CLASS is the slow side, seconds a cosmology with a massive neutrino, so
    it is the reference for an evenly spaced few. The gates were measured
    over every cosmology.
    """

    name, cosmologies, pk, _ = swept(name)
    compared = class_subset(cosmologies, most)
    pk_class = np.stack([_class_pk(cosmologies[i], SWEEP_K) for i in compared])
    rel = np.abs(pk[compared] / pk_class - 1.0)
    i, j = np.unravel_index(np.argmax(rel), rel.shape)
    assert rel[i, j] < SWEEP_PK_GATES[name], (
        f"{name}: max relative error {rel[i, j]:.4g} at k={SWEEP_K[j]:.4g} Mpc^-1 "
        f"for {cosmologies[compared[i]]}"
    )


CROSSING_COSMOLOGY = {
    **REFERENCE_COSMOLOGY,
    "Omega_m": 0.2566426945368695,
    "Omega_b": 0.03777689274686536,
    "H_0": 70.39801665473514,
    "N_eff": 3.544575558736806,
    "Y_He": 0.27119999546858503,
    "w_DE_0": -1.0190233214019964,
    "w_DE_a": 0.3578979092001213,
}
"""The mildest of the sweep's seven CPL cosmologies whose ``w`` crosses -1
(at ``a = 0.95``): P(k) 5.5 percent off CLASS (with PPF)."""


def check_dark_energy_crossing_minus_one():
    """The model rejects every CPL history of the sweep that crosses ``w = -1``.

    Until 2026-11-17 it accepted them without warning: the sweep's seven
    crossing cosmologies hit ``max_steps`` on every one and missed CLASS
    (with PPF) by 5.5e-2 to 9.9e-1 (measured 2026-11-13).
    """

    cosmologies = [c for c in sweep("w0wacdm") if _crosses_phantom_divide(c)]
    assert CROSSING_COSMOLOGY in cosmologies
    for cosmology in cosmologies:
        with pytest.raises(ValueError, match="through -1"):
            cosmologies_of(_model("w0wacdm"), cosmology)


CONVERGENCE_COSMOLOGIES = {
    "lcdm": REFERENCE_COSMOLOGY,
    "w0wacdm": {**REFERENCE_COSMOLOGY, "w_DE_0": -0.9, "w_DE_a": 0.1},
    "lcdm-m_nu": {**REFERENCE_COSMOLOGY, "N_mnu": 1.0, "m_nu": 0.06},
}
"""One cosmology per model for the self-convergence test: Planck 2018, with
a CPL fluid that stays above -1, or one massive species of 0.06 eV."""

TIGHT = {"rtol": 1.0e-6, "atol": 1.0e-8, "thermo_weight": 0.1, "max_steps": 200_000}
"""Solver settings of the converged reference: 100 times tighter than the defaults.

It is as tight as single precision allows: at ``rtol = 1e-7``, or at a
background weight of 0.3, the solve runs out of steps and returns NaN. In
double precision this reference was within 1e-5 of one at 1e-7 (LCDM,
W0WACDM and LCDM_MNU, 2026-12-26)."""


SELF_CONVERGENCE_GATE = 3.0e-4
"""Largest ``|P / P_converged - 1|`` of a default solve against :data:`TIGHT`.

Measured 2026-12-26 on a P100 over 64 modes: 1.6e-4 (LCDM), 1.5e-4 (W0WACDM),
1.7e-4 (LCDM_MNU), median 4e-5. The converged solve differs from CLASS by
3.4e-3 to 3.6e-3 like the default one (2026-11-13), so the CLASS gap is not
the solver's tolerance. ``pytest -m slow``.
"""


SELF_CONVERGENCE_OUTLIER_GATE = 1.5e-3
"""The gate of the worst mode, which may be an outlier. One mode in a few
hundred lands 3e-4 to 8e-4 off (LCDM_MNU at k = 0.054, 2026-11-17) and any
rounding-level change of the solve moves it to another mode or removes it.
A solver step that straddles the hard switch of the matter temperature's
rate is the likely cause (``MAX_STRADDLED`` in ``test_components.py``), which
was not confirmed."""


def check_self_convergence(name):
    """A default-tolerance ``P(k)`` agrees with a converged solve (:data:`TIGHT`)."""

    cosmology = CONVERGENCE_COSMOLOGIES[name]
    pk, _ = _matter_power_and_steps(_model(name), [cosmology])
    converged, steps = _matter_power_and_steps(_model(name), [cosmology], **TIGHT)
    assert steps.max() < TIGHT["max_steps"]
    rel = np.abs(pk[0] / converged[0] - 1.0)
    order = np.argsort(rel)
    j, second = int(order[-1]), int(order[-2])
    assert rel[second] < SELF_CONVERGENCE_GATE, (
        f"{name}: {rel[second]:.3g} from the converged P(k) at k={SWEEP_K[second]:.4g} Mpc^-1"
    )
    assert rel[j] < SELF_CONVERGENCE_OUTLIER_GATE, (
        f"{name}: {rel[j]:.3g} from the converged P(k) at k={SWEEP_K[j]:.4g} Mpc^-1"
    )
