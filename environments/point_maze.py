import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import environment, spaces

LARGE_SPIRAL = (
    "################",
    "#.............G#",
    "#..............#",
    "#..#############",
    "#..#...........#",
    "#..#...........#",
    "#..#..#######..#",
    "#..#..#S....#..#",
    "#..#..#.....#..#",
    "#..#..####..#..#",
    "#..#........#..#",
    "#..#........#..#",
    "#..##########..#",
    "#..............#",
    "#..............#",
    "################",
)
CELL_SIZE = 2.5
WALL_HALF_SIZE = 0.55 * CELL_SIZE  # neighbouring walls overlap
BALL_RADIUS = 0.35
ACTION_SCALE = 0.25
GOAL_RADIUS = 1.0
BINS_PER_CELL_AXIS = 2


@struct.dataclass
class EnvParams(environment.EnvParams):
    max_steps_in_episode: int = 1000


@struct.dataclass
class EnvState(environment.EnvState):
    xy: jax.Array


class PointMaze(environment.Environment[EnvState, EnvParams]):
    """DEVOTE's PointMaze: a ball displaced by the action unless it would hit a wall.

    As in the DEVOTE release, the time limit terminates (rather than truncates).
    """

    def __init__(self, layout: tuple[str, ...] = LARGE_SPIRAL):
        super().__init__()
        cells = np.array([list(row) for row in layout[::-1]]).T  # [x, y], y upwards

        def centers(char):
            return np.argwhere(cells == char) * CELL_SIZE

        self.walls = jnp.asarray(centers("#"), jnp.float32)
        self.start = jnp.asarray(centers("S")[0], jnp.float32)
        self.goal = jnp.asarray(centers("G")[0], jnp.float32)
        self.coverage_mask = np.kron(
            cells != "#", np.ones((BINS_PER_CELL_AXIS,) * 2, dtype=bool)
        )

    @property
    def default_params(self) -> EnvParams:
        return EnvParams()

    def reset_env(self, key, params):
        state = EnvState(time=0, xy=self.start)
        return self.get_obs(state), state

    def step_env(self, key, state, action, params):
        xy = state.xy + ACTION_SCALE * jnp.clip(action, -1.0, 1.0)
        reach = WALL_HALF_SIZE + BALL_RADIUS
        collision = (jnp.abs(xy - self.walls) <= reach).all(axis=-1).any()
        state = EnvState(time=state.time + 1, xy=jnp.where(collision, state.xy, xy))
        reward = (jnp.linalg.norm(state.xy - self.goal) < GOAL_RADIUS).astype(
            jnp.float32
        )
        terminated = self.is_terminated(state, params)
        return self.get_obs(state), state, reward, terminated, {}

    def get_obs(self, state, params=None, key=None):
        return jnp.concatenate([state.xy, jnp.zeros(2), self.goal])

    def is_terminated(self, state, params):
        return state.time >= params.max_steps_in_episode

    def coverage_bin(self, obs) -> jax.Array:
        bins = jnp.asarray(self.coverage_mask.shape)
        index = jnp.floor((obs[:2] / CELL_SIZE + 0.5) * BINS_PER_CELL_AXIS)
        return jnp.clip(index, 0, bins - 1).astype(jnp.int32)

    def action_space(self, params=None) -> spaces.Box:
        return spaces.Box(-1.0, 1.0, (2,))

    def observation_space(self, params=None) -> spaces.Box:
        return spaces.Box(-jnp.inf, jnp.inf, (6,))
