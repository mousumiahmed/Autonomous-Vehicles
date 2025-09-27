# train_rl.py
# Train a PPO agent on CVRLToyEnv
import gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import seaborn as sn
import gymnasium as gym
from gym import spaces
from tqdm import tqdm
from cv_rl_env import CVRLToyEnv
import os


# image_folder = "./demo_images"
# print("Found images:", os.listdir(image_folder))


def make_env(image_folder):
    def _init():
        return CVRLToyEnv(image_folder=image_folder, max_objects=5)
    return _init

if __name__ == "__main__":
    # path to a folder of camera-like images for the demo
    image_folder = "./demo_images"  # create and fill with jpg/png frames for a meaningful run
    if not os.path.isdir(image_folder):
        raise SystemExit(f"create a folder with sample images at {image_folder} and retry.")

    env = DummyVecEnv([make_env(image_folder)])
    # model = PPO("MlpPolicy", env, verbose=1, n_steps=128, batch_size=64, ent_coef=0.0, learning_rate=3e-4)
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=128,
        batch_size=64,
        ent_coef=0.0,
        learning_rate=3e-4
    )

    model.learn(total_timesteps=20000)
    model.save("ppo_cv_rl_demo")
    print("Saved model to ppo_cv_rl_demo.zip")
