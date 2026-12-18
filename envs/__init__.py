from gymnasium.envs.registration import register

from .grid_coverage_env import GridCoverageEnv, RewardConfig, ACTIONS, ACTION_NAMES
from .map_generator import generate_map, sample_starts, largest_free_component, reachable_from, STYLES

register(id="GridCoverage-v0", entry_point="envs.grid_coverage_env:GridCoverageEnv")
