import numpy as np
import pytest

from cellab.analysis import enters_cycle, first_repeat, when_stable
from cellab.library import load_automaton
from cellab.model import Automaton
from cellab.world import empty_world, from_template, from_text


@pytest.fixture
def life() -> Automaton:
    return load_automaton("game_of_life")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


# ════════════════════════════════════════════════════════════════════
#  Mandatory Game of Life cases (Moore, toroidal, 16x16)
# ════════════════════════════════════════════════════════════════════


class TestMandatoryGameOfLife:

    def test_block_is_immediately_stable(self, life, rng):
        world = from_template("block", (16, 16), life)

        t_enter, period, generations = first_repeat(world, life, t_max=20, rng=rng)
        assert (t_enter, period) == (0, 1)
        assert len(generations) == 2
        assert np.array_equal(generations[0], generations[-1])

        assert when_stable(world, life, t_max=20, rng=rng) == 0
        assert enters_cycle(world, life, t_max=20, rng=rng) is None

    def test_blinker_is_period_2_cycle(self, life, rng):
        world = from_template("blinker", (16, 16), life)

        t_enter, period, generations = first_repeat(world, life, t_max=20, rng=rng)
        assert (t_enter, period) == (0, 2)
        assert len(generations) == 3
        assert np.array_equal(generations[0], generations[-1])
        assert not np.array_equal(generations[0], generations[1])

        assert enters_cycle(world, life, t_max=20, rng=rng) == (0, 2)
        assert when_stable(world, life, t_max=20, rng=rng) is None

    def test_empty_16x16_world_is_immediately_stable(self, life, rng):
        empty_rows = "\n".join(["." * 16] * 16)
        world = from_text(empty_rows, life)
        assert world.shape == (16, 16)
        assert np.all(world == life.states.index("DEAD"))

        t_enter, period, generations = first_repeat(world, life, t_max=20, rng=rng)
        assert (t_enter, period) == (0, 1)
        assert len(generations) == 2
        assert np.array_equal(generations[0], generations[-1])

        assert when_stable(world, life, t_max=20, rng=rng) == 0
        assert enters_cycle(world, life, t_max=20, rng=rng) is None

    def test_glider_16x16_toroidal_has_period_64(self, life, rng):
        world = from_template("glider", (16, 16), life)

        t_enter, period, generations = first_repeat(world, life, t_max=100, rng=rng)
        assert (t_enter, period) == (0, 64)
        assert len(generations) == 65
        assert np.array_equal(generations[0], generations[-1])

        assert enters_cycle(world, life, t_max=100, rng=rng) == (0, 64)
        assert when_stable(world, life, t_max=100, rng=rng) is None


# ════════════════════════════════════════════════════════════════════
#  Transient entry (t_enter > 0), t_max horizon, and immutability
# ════════════════════════════════════════════════════════════════════


class TestTransientsAndHorizons:

    def test_transient_to_still_life(self, life, rng):
        # A 1x4 horizontal bar evolves into a 2x3 block at t=1 and a beehive at t=2.
        world = empty_world((16, 16), life)
        world[7, 6:10] = life.states.index("ALIVE")

        t_enter, period, generations = first_repeat(world, life, t_max=30, rng=rng)
        assert (t_enter, period) == (2, 1)
        assert len(generations) == 4
        assert np.array_equal(generations[2], generations[3])

        assert when_stable(world, life, t_max=30, rng=rng) == 2
        assert enters_cycle(world, life, t_max=30, rng=rng) is None

    def test_transient_to_cycle(self, life, rng):
        # A T-tetromino enters a 4-blinker cycle (period 2) at generation 9.
        world = empty_world((16, 16), life)
        alive = life.states.index("ALIVE")
        world[7, 7:10] = alive
        world[8, 8] = alive

        t_enter, period, generations = first_repeat(world, life, t_max=30, rng=rng)
        assert (t_enter, period) == (9, 2)
        assert len(generations) == 12
        assert np.array_equal(generations[9], generations[11])

        assert enters_cycle(world, life, t_max=30, rng=rng) == (9, 2)
        assert when_stable(world, life, t_max=30, rng=rng) is None

    def test_no_repeat_within_t_max_returns_none(self, life, rng):
        world = from_template("glider", (16, 16), life)

        t_enter, period, generations = first_repeat(world, life, t_max=63, rng=rng)
        assert t_enter is None
        assert period is None
        assert len(generations) == 64

        assert when_stable(world, life, t_max=63, rng=rng) is None
        assert enters_cycle(world, life, t_max=63, rng=rng) is None

        # Exact boundary t_max == 64 detects the repeat.
        assert enters_cycle(world, life, t_max=64, rng=rng) == (0, 64)

    def test_t_max_zero_returns_initial_generation_only(self, life, rng):
        world = from_template("block", (8, 8), life)

        t_enter, period, generations = first_repeat(world, life, t_max=0, rng=rng)
        assert (t_enter, period) == (None, None)
        assert len(generations) == 1
        assert np.array_equal(generations[0], world)
        assert when_stable(world, life, t_max=0, rng=rng) is None
        assert enters_cycle(world, life, t_max=0, rng=rng) is None

    def test_input_world_is_never_mutated(self, life, rng):
        world = from_template("blinker", (8, 8), life)
        original = world.copy()

        _, _, generations = first_repeat(world, life, t_max=10, rng=rng)
        assert np.array_equal(world, original)
        assert when_stable(world, life, t_max=10, rng=rng) is None
        assert np.array_equal(world, original)
        assert enters_cycle(world, life, t_max=10, rng=rng) == (0, 2)
        assert np.array_equal(world, original)

        # Mutating returned generation 0 must not affect the caller's world.
        generations[0][0, 0] = 1 - generations[0][0, 0]
        assert np.array_equal(world, original)


# ════════════════════════════════════════════════════════════════════
#  Generalization and validation
# ════════════════════════════════════════════════════════════════════


class TestGeneralizationAndValidation:

    def test_custom_three_state_automaton(self):
        automaton = Automaton.model_validate({
            "name": "Three-State Cycle",
            "states": ["S0", "S1", "S2"],
            "default_state": "S0",
            "neighborhood": "von neumann",
            "boundary": "fixed",
            "rules": [
                {"from": "S0", "to": "S1"},
                {"from": "S1", "to": "S2"},
                {"from": "S2", "to": "S1"},
            ],
        })
        world = empty_world((3, 3), automaton)
        rng = np.random.default_rng(123)

        # Gen 0: S0 -> Gen 1: S1 -> Gen 2: S2 -> Gen 3: S1 (matches Gen 1).
        t_enter, period, generations = first_repeat(world, automaton, t_max=10, rng=rng)
        assert (t_enter, period) == (1, 2)
        assert len(generations) == 4
        assert enters_cycle(world, automaton, t_max=10, rng=rng) == (1, 2)
        assert when_stable(world, automaton, t_max=10, rng=rng) is None

    def test_1d_automaton(self):
        automaton = Automaton.model_validate({
            "name": "1D Shift",
            "states": ["ZERO", "ONE"],
            "default_state": "ZERO",
            "neighborhood": "left-center-right",
            "boundary": "toroidal",
            "rules": [
                {"from": "ZERO", "to": "ONE", "pattern": ["ONE", "ZERO", "ZERO"]},
                {"from": "ZERO", "to": "ONE", "pattern": ["ONE", "ZERO", "ONE"]},
                {"from": "ONE", "to": "ZERO", "pattern": ["ZERO", "ONE", "ZERO"]},
                {"from": "ONE", "to": "ZERO", "pattern": ["ZERO", "ONE", "ONE"]},
            ],
        })
        # Rule shifts a single ONE right by 1 cell each generation on width 5.
        world = np.array([[1, 0, 0, 0, 0]], dtype=np.int8)
        rng = np.random.default_rng(0)

        assert enters_cycle(world, automaton, t_max=10, rng=rng) == (0, 5)
        assert when_stable(world, automaton, t_max=10, rng=rng) is None

    def test_brians_brain_library_automaton(self):
        brain = load_automaton("brians_brain")
        world = from_template("glider", (8, 8), brain)
        rng = np.random.default_rng(0)

        t_enter, period, generations = first_repeat(world, brain, t_max=100, rng=rng)
        assert t_enter is not None
        assert period is not None and period >= 1
        assert np.array_equal(generations[t_enter], generations[-1])

    def test_stochastic_automaton_reproducible_with_same_seed(self):
        forest = load_automaton("forest_fire")
        world = empty_world((6, 6), forest)

        res_a = first_repeat(world, forest, t_max=5, rng=np.random.default_rng(42))
        res_b = first_repeat(world, forest, t_max=5, rng=np.random.default_rng(42))

        assert res_a[:2] == res_b[:2]
        assert len(res_a[2]) == len(res_b[2])
        for g_a, g_b in zip(res_a[2], res_b[2]):
            assert np.array_equal(g_a, g_b)

    @pytest.mark.parametrize("bad_t_max", [-1, -5, True, False, 1.5])
    def test_invalid_t_max_raises_value_error(self, life, rng, bad_t_max):
        world = empty_world((4, 4), life)
        with pytest.raises(ValueError, match="t_max"):
            first_repeat(world, life, bad_t_max, rng)

    def test_invalid_world_raises_value_error(self, life, rng):
        with pytest.raises(ValueError):
            first_repeat(np.array([0, 1, 0], dtype=np.int8), life, 5, rng)

        bad_state_world = np.full((4, 4), 99, dtype=np.int8)
        with pytest.raises(ValueError):
            first_repeat(bad_state_world, life, 5, rng)
