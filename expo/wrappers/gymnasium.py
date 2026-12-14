import gym


class GymnasiumAdapter(gym.Wrapper):
    """Expose a single Gymnasium environment through the legacy Gym API."""

    def reset(self, **kwargs):
        observation, _ = self.env.reset(**kwargs)
        self.episode_return = 0.0
        self.episode_length = 0
        return observation

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        info = dict(info)
        # Legacy runners test key membership, so never leave a False value here.
        info.pop("TimeLimit.truncated", None)
        if truncated and not terminated:
            info["TimeLimit.truncated"] = True
        self.episode_return += reward
        self.episode_length += 1
        if done:
            info["episode"] = {"return": self.episode_return, "length": self.episode_length}
        return observation, reward, done, info
