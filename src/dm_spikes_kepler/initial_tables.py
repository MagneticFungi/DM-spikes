"""Fixed NFW/Hernquist initial systems and transportable interpolation tables.

Only arrays and metadata cross process boundaries. Interpolators and direct
fallbacks are reconstructed locally; table sampling is performed once per job.
"""

from concurrent.futures import FIRST_COMPLETED, wait
import math
import time

import numpy as np

from .adiabatic_map import InitialActionTable, build_initial_action_table, _solve_action_energy
from .constants import G, C_LIGHT
from .density_models import NFWPotential, HernquistPotential, nfw, hernquist
from .eddington import make_eddington_df, TabulatedEddingtonDF, tabulate_eddington_df


_MODELS = {
    "dm_spikes_kepler.density_models:nfw": (nfw, NFWPotential),
    "dm_spikes_kepler.density_models:hernquist": (hernquist, HernquistPotential),
}
_DEFAULTS = dict(initial_df=True, initial_action=True, initial_df_rtol=1e-6,
                 initial_df_max_points=4097, initial_df_logit_range=20.0,
                 action_points_per_decade=12, action_circularity_points=49)


def recognized(config):
    return (config.get("density", {}).get("factory") in _MODELS
            and config.get("boundary") == "finite_escape"
            and "initial_potential" not in config and "initial_df" not in config)


def configure(config):
    """Validate and record defaults so the saved configuration is reproducible."""
    supplied = config.get("tabulation", {})
    if not isinstance(supplied, dict):
        raise TypeError("tabulation must be an object")
    if not recognized(config):
        if supplied:
            raise ValueError("tabulation requires built-in finite-escape NFW/Hernquist without initial overrides")
        return
    if supplied.keys() - _DEFAULTS.keys():
        raise ValueError("invalid initial tabulation settings")
    settings = dict(_DEFAULTS, **supplied)
    for key in ("initial_df", "initial_action"):
        if type(settings[key]) is not bool:
            raise ValueError(f"tabulation.{key} must be boolean")
    for key, minimum in (("initial_df_max_points", 33), ("action_points_per_decade", 2),
                         ("action_circularity_points", 4)):
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"tabulation.{key} must be an integer >= {minimum}")
    if not 0 < settings["initial_df_rtol"] < 0.01:
        raise ValueError("initial_df_rtol must lie between zero and 0.01")
    if not 0 < settings["initial_df_logit_range"] <= 30:
        raise ValueError("initial_df_logit_range must lie between zero and 30")
    config["tabulation"] = settings


def direct_state(config):
    density_factory, potential_factory = _MODELS[config["density"]["factory"]]
    parameters = config["density"].get("parameters", {})
    density = density_factory(**parameters)
    potential = potential_factory(**parameters, G=config.get("G", G))
    options = dict(config.get("eddington", {}))
    center = options.get("central_potential", potential.central_potential)
    if not math.isclose(center, potential.central_potential, rel_tol=1e-12, abs_tol=0):
        raise ValueError("central_potential disagrees with the analytic initial potential")
    options["central_potential"] = potential.central_potential
    # These built-in pairs have exact, stable derivatives. Explicit False is
    # retained as a diagnostic route; omitted flags enable the exact forms.
    if config.get("density_derivatives", True):
        options.update(density_prime=density.prime, density_second=density.second)
    if config.get("potential_derivatives", True):
        options.update(potential_prime=potential.prime, potential_second=potential.second)
    distribution = make_eddington_df(density, potential, "finite_escape", **options)
    return potential, distribution


def needs_tables(config):
    return recognized(config) and any(config.get("tabulation", _DEFAULTS)[k]
                                      for k in ("initial_df", "initial_action"))


def prepare_tables(config, *, evaluator=None, report=lambda message: None):
    """Return serializable samples, with no bound on the physical action domain."""
    if not needs_tables(config):
        return None
    settings = config.get("tabulation", _DEFAULTS)
    gravity, mass, light = config.get("G", G), config["M_bh"], config.get("clight", C_LIGHT)
    data = {"model": config["density"], "G": gravity, "metadata": {"potential": "analytic"}}
    if max(config["radii"]) <= 8 * gravity * mass / light**2:
        data["metadata"]["tables"] = "skipped: all radii inside capture cutoff"
        return data
    potential, direct = direct_state(config)
    if settings["initial_df"]:
        report("Preparando tabla DF inicial")
        table = tabulate_eddington_df(
            direct, potential.central_potential, rtol=settings["initial_df_rtol"],
            max_points=settings["initial_df_max_points"],
            logit_range=settings["initial_df_logit_range"],
            _sample_evaluator=evaluator.df if evaluator else None,
        )
        data["df"] = dict(logit_nodes=table.logit_nodes, log_values=table.log_values,
                          max_validation_error=table.max_validation_error)
        data["metadata"].update(df_nodes=len(table.logit_nodes),
                                df_validation_error=table.max_validation_error)
        report(f"Tabla DF lista: {len(table.logit_nodes)} nodos")
    if settings["initial_action"]:
        report("Preparando tabla de accion inicial")
        # S=Jr+L=GM/sqrt(-2E') >= L_capture for any retained Kepler orbit.
        # E' -> 0 gives unbounded S: queries beyond this table use the direct
        # map, rather than truncating the phase-space integral.
        minimum = 4 * gravity * mass / light
        maximum = max(2 * minimum, 100 * math.sqrt(gravity * mass * max(config["radii"])))
        table = build_initial_action_table(
            potential, potential.central_potential, minimum, maximum,
            points_per_decade=settings["action_points_per_decade"],
            circularity_points=settings["action_circularity_points"],
            map_kwargs=config.get("final", {}).get("map_kwargs", {}),
            _energy_evaluator=evaluator.energies if evaluator else None,
        )
        data["action"] = dict(log_scales=table.log_scales, circularities=table.circularities,
                              binding_logits=table.binding_logits)
        data["metadata"].update(action_nodes=int(table.binding_logits.size),
                                action_min_scale=minimum, action_max_scale=maximum)
        report(f"Tabla de accion lista: {table.binding_logits.size} nodos")
    return data


def restore_tables(config, potential, direct, data):
    if data is None:
        return direct, None
    if data["model"] != config["density"] or data["G"] != config.get("G", G):
        raise ValueError("initial tables disagree with the configured halo")
    distribution = (TabulatedEddingtonDF(potential.central_potential, direct=direct, **data["df"])
                    if "df" in data else direct)
    action = (InitialActionTable(potential, potential.central_potential, **data["action"])
              if "action" in data else None)
    return distribution, action


_sample_state = None


def initialize_samples(config):
    global _sample_state
    _sample_state = direct_state(config)


def sample_df(energy):
    return float(_sample_state[1](energy))


def sample_energy(job):
    target, momentum, options = job
    potential = _sample_state[0]
    return _solve_action_energy(0, momentum, potential, potential, _target_action=target, **options)


class TableEvaluator:
    """Bounded parallel sampling; refinement and interpolation stay in parent."""

    def __init__(self, executor, workers, report, interval=10.0):
        self.executor, self.workers, self.report = executor, workers, report
        self.interval = interval

    def _run(self, function, jobs, label):
        jobs = list(jobs)
        results = [None] * len(jobs)
        pending, completed = {}, 0
        remaining = iter(enumerate(jobs))
        last_report = time.perf_counter()

        def submit():
            item = next(remaining, None)
            if item is not None:
                index, job = item
                pending[self.executor.submit(function, job)] = index

        self.report(f"{label}: 0/{len(jobs)} muestras")
        try:
            for _ in range(min(2 * self.workers, len(jobs))):
                submit()
            while pending:
                done, _ = wait(pending, timeout=self.interval, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    try:
                        results[index] = future.result()
                    except Exception as exc:
                        raise RuntimeError(f"{label}, muestra {index}: {exc}") from exc
                    completed += 1
                    submit()
                now = time.perf_counter()
                if completed == len(jobs) or now - last_report >= self.interval:
                    self.report(f"{label}: {completed}/{len(jobs)} muestras")
                    last_report = now
        finally:
            for future in pending:
                future.cancel()
        return results

    def df(self, energies):
        return self._run(sample_df, energies, "DF inicial")

    def energies(self, targets, options):
        return self._run(sample_energy, [(a, l, options) for a, l in targets], "Accion inicial")
