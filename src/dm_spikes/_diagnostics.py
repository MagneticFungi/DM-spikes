"""Optional elapsed-time diagnostics; Poisson time is nested in map/DF time."""

import math
import os
import time


COUNTER_KEYS = tuple(f"{stage}_{suffix}" for stage in ("map", "df", "poisson", "poisson_local")
                     for suffix in ("calls", "seconds")) + (
                         "action_table_accepted", "action_table_fallback",
                         "power_law_density_calls", "power_law_tail_error_bound",
                         "moment_table_builds", "moment_table_cells",
                     )


def timed_call(counters, stage, function, *args, **kwargs):
    if counters is None:
        return function(*args, **kwargs)
    started = time.perf_counter()
    name = stage + "_calls"
    counters[name] = counters.get(name, 0) + 1
    try:
        return function(*args, **kwargs)
    finally:
        name = stage + "_seconds"
        counters[name] = counters.get(name, 0.0) + time.perf_counter() - started


def difference(counters, before):
    return {key: counters.get(key, 0) - before.get(key, 0) for key in COUNTER_KEYS}


def totals(records):
    return {key: sum(record.get(key, 0) for record in records) for key in COUNTER_KEYS}


def evaluate_radius(profile, radius, index, counters):
    before = dict(counters or {})
    started = time.perf_counter()
    try:
        value = float(profile(radius))
        if not math.isfinite(value) or value < 0.0:
            raise ArithmeticError("profile returned invalid density")
    except Exception as exc:
        detail = f"radius index {index} (r={radius:.17g}), elapsed={time.perf_counter() - started:.3f}s"
        if counters is not None:
            detail += ", " + ", ".join(f"{key}={value:.6g}"
                                       for key, value in difference(counters, before).items())
        raise RuntimeError(f"{detail}: {type(exc).__name__}: {exc}") from exc
    record = {"index": index, "radius": radius, "pid": os.getpid(),
              "radius_seconds": time.perf_counter() - started}
    if counters is not None:
        record.update(difference(counters, before))
    return value, record


def radius_message(iteration, completed, count, record, elapsed):
    message = (f"Iteracion {iteration}: {completed}/{count} radios; transcurrido={elapsed:.1f}s; "
               f"indice={record['index']}, r={record['radius']:.8g}, pid={record['pid']}, "
               f"radio={record['radius_seconds']:.3f}s")
    if "map_calls" in record:
        message += (f"; mapa={record['map_seconds']:.3f}s/{record['map_calls']} llamadas"
                    f"; DF={record['df_seconds']:.6f}s/{record['df_calls']} llamadas"
                    f"; cuadraturas Poisson={record['poisson_seconds']:.3f}s/{record['poisson_calls']}")
    accepted, fallback = record.get("action_table_accepted", 0), record.get("action_table_fallback", 0)
    if accepted or fallback:
        message += f"; tabla acciones: aceptadas={accepted}, busquedas completas={fallback}"
    if record.get("power_law_density_calls", 0):
        message += f"; cota densidad asintotica={record['power_law_tail_error_bound']:.3g}"
    if record.get("poisson_local_calls", 0):
        message += f"; momentos locales={record['poisson_local_calls']}"
    return message
