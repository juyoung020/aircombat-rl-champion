from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from wrappers import State


class Policy:
    ACTION_MODE = "continuous"

    def __init__(self, weights=None, device="cpu"):
        if weights is None:
            weights = Path(__file__).with_name("policy_net.zip")
        self.state = State()
        self.model = PPO.load(str(weights), device=device)
        self.model.policy.set_training_mode(False)
        if self.model.observation_space.shape != (33,):
            raise ValueError("This model expects the supplied 33-feature state.")
        if self.model.action_space.shape not in ((2,), (3,)):
            raise ValueError("Unsupported policy action shape.")

    def act(self, obs):
        action, _ = self.model.predict(self.state(obs), deterministic=True)
        # project_wvr exposes heading and speed. Its autopilot holds altitude.
        return np.clip(np.asarray(action, dtype=np.float32)[:2], -1.0, 1.0)
