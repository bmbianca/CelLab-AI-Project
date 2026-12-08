"""
CelLab – Trajectory and attractor analysis.

Fully data-driven routines for detecting steady states and periodic cycles
in any cellular-automaton trajectory.  Nothing here refers to a specific
automaton, state name, or grid geometry.

Functions
---------
first_repeat
    Simulate step by step until a previously seen grid state (identified by
    its BLAKE2b digest from :func:`cellab.storage.summarize_world`) recurs, or
    ``t_max`` steps have been simulated.
when_stable
    Question Q2: return the generation index at which the world enters a
    fixed point (period 1), or ``None`` if it does not stabilize within
    ``t_max`` steps.
enters_cycle
    Question Q5: return ``(t_enter, period)`` if the world enters a periodic
    oscillation with ``period >= 2`` within ``t_max`` steps, or ``None``.
"""

from __future__ import annotations

import numpy as np

from cellab.engine import step
from cellab.model import Automaton
from cellab.storage import summarize_world, validate_world

__all__ = ["first_repeat", "when_stable", "enters_cycle"]


def _validate_t_max(t_max: int) -> int:
    """Validate that *t_max* is a non-negative integer and return ``int(t_max)``."""
    if isinstance(t_max, bool) or not isinstance(t_max, (int, np.integer)) or t_max < 0:
        raise ValueError(f"t_max must be a non-negative integer, got {t_max!r}.")
    return int(t_max)


def first_repeat(
    world: np.ndarray,
    automaton: Automaton,
    t_max: int,
    rng: np.random.Generator | None = None,
) -> tuple[int | None, int | None, list[np.ndarray]]:
    """Simulate until the first repeated world state or *t_max* steps.

    Starting from generation ``t = 0`` (a copy of *world*), this function
    advances the simulation generation by generation via
    :func:`cellab.engine.step` and tracks seen grids in a dictionary mapping
    ``world_hash -> generation_index`` using the BLAKE2b hash returned by
    :func:`cellab.storage.summarize_world`.

    Parameters
    ----------
    world : np.ndarray
        Initial 2-D grid of integer state indices with shape ``(H, W)``.
        Never mutated in place.
    automaton : Automaton
        Automaton definition driving the simulation.
    t_max : int
        Maximum number of simulation steps (generations ``1..t_max``) to run.
    rng : np.random.Generator | None, optional
        NumPy random generator passed to :func:`cellab.engine.step`.  If
        ``None``, a fresh local :class:`numpy.random.Generator` is created
        without touching global NumPy random state.

    Returns
    -------
    tuple[int | None, int | None, list[np.ndarray]]
        ``(t_enter, period, generations)``:

        * When generation ``t`` produces a hash already seen at generation
          ``s``, stops immediately and returns ``(s, t - s, generations)``.
          ``generations`` contains every simulated grid from index ``0``
          through ``t`` inclusive (length ``t + 1``), so
          ``generations[t_enter]`` and ``generations[-1]`` have matching
          hashes.
        * When no repeat occurs within ``t_max`` steps, returns
          ``(None, None, generations)`` where ``generations`` has length
          ``t_max + 1`` (generations ``0..t_max``).
    """
    max_steps = _validate_t_max(t_max)
    current = np.array(world, copy=True, order="C")
    validate_world(current, automaton)

    generator = np.random.default_rng() if rng is None else rng

    generations: list[np.ndarray] = [current]
    initial_hash = summarize_world(current, automaton, generation=0)["hash"]
    seen: dict[str, int] = {initial_hash: 0}

    for t in range(1, max_steps + 1):
        current = step(current, automaton, generator)
        generations.append(current)
        world_hash = summarize_world(current, automaton, generation=t)["hash"]
        if world_hash in seen:
            t_enter = seen[world_hash]
            period = t - t_enter
            return t_enter, period, generations
        seen[world_hash] = t

    return None, None, generations


def when_stable(
    world: np.ndarray,
    automaton: Automaton,
    t_max: int,
    rng: np.random.Generator | None = None,
) -> int | None:
    """Return the generation when *world* reaches a stable fixed point (Q2).

    Calls :func:`first_repeat` and returns ``t_enter`` as an ``int`` if
    ``period == 1``; otherwise returns ``None``.
    """
    t_enter, period, _ = first_repeat(world, automaton, t_max, rng)
    if t_enter is not None and period == 1:
        return t_enter
    return None


def enters_cycle(
    world: np.ndarray,
    automaton: Automaton,
    t_max: int,
    rng: np.random.Generator | None = None,
) -> tuple[int, int] | None:
    """Return ``(t_enter, period)`` when *world* enters a cycle of period >= 2 (Q5).

    Calls :func:`first_repeat` and returns ``(t_enter, period)`` if
    ``period is not None and period >= 2``; otherwise returns ``None``.
    """
    t_enter, period, _ = first_repeat(world, automaton, t_max, rng)
    if t_enter is not None and period is not None and period >= 2:
        return (t_enter, period)
    return None
