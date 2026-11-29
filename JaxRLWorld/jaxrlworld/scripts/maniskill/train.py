"""Train state-based PPO on a ManiSkill task.

Hyperparameters come from the ManiSkillStatePPOConfig preset + the per-task
STATE_PPO_TASKS table (ManiSkill's official baseline recipe). Builds the
ManiSkill env from cfgs.env.gym_make_kwargs and injects it into OnPolicyRunner
with env=. No Genesis/MuJoCo import.

Run (JAX-based -> jaxpy to avoid GPU preallocation/OOM):

    jaxpy -m jaxrlworld.scripts.maniskill.train --task PickCube-v1
    jaxpy -m jaxrlworld.scripts.maniskill.train --task PushT-v1
    # ManiSkill's walltime-efficient PegInsertionSide recipe (baselines.sh, ppo_fast.py)
    jaxpy -m jaxrlworld.scripts.maniskill.train --task PegInsertionSide-v1 \
        --num_envs 2048 --num_steps 16 --gamma 0.97 --gae_lambda 0.95 --total_timesteps 75000000

``--num_envs`` / ``--total_timesteps`` / ``--num_steps`` / ``--gamma`` /
``--gae_lambda`` override the task table (ManiSkill's sample-efficient
``examples.sh`` recipe); the iteration count follows
(total_timesteps // (num_envs * num_steps)).
"""

from __future__ import annotations

import argparse

import gymnasium as gym
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

from jaxrlworld.rl.configs.presets.maniskill.base import STATE_PPO_TASKS, get_config
from jaxrlworld.rl.envs.maniskill_env import ManiSkillEnv
from jaxrlworld.rl.runners import OnPolicyRunner


def build_env(cfgs, num_envs, seed):
    """Build the ManiSkill env from the config's gym_make_kwargs."""
    base = gym.make(cfgs.env.task_name, num_envs=num_envs, **cfgs.env.gym_make_kwargs)
    venv = ManiSkillVectorEnv(base, num_envs, auto_reset=True, ignore_terminations=False)
    return ManiSkillEnv(
        venv,
        env_cfg=cfgs.env,
        scene_cfg=cfgs.scene,
        obs_cfg=cfgs.observation,
        act_cfg=cfgs.action,
        reward_cfg=cfgs.reward,
        command_cfg=cfgs.command,
        seed=seed,
    )


def main():
    p = argparse.ArgumentParser(description="Train state-based PPO on a ManiSkill task")
    p.add_argument("--task", type=str, default="PickCube-v1", choices=sorted(STATE_PPO_TASKS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_envs", type=int, default=None, help="parallel envs (default: the task table's)")
    p.add_argument(
        "--total_timesteps", type=int, default=None, help="env steps to train for (default: the task table's)"
    )
    p.add_argument("--num_steps", type=int, default=None, help="rollout steps per env per iteration")
    p.add_argument("--gamma", type=float, default=None, help="discount")
    p.add_argument("--gae_lambda", type=float, default=None, help="GAE lambda")
    p.add_argument("--no_wandb", action="store_true")
    args = p.parse_args()

    overrides = {"seed": args.seed}
    for name in ("num_envs", "total_timesteps", "num_steps", "gamma", "gae_lambda"):
        value = vars(args)[name]
        if value is not None:
            overrides[name] = value
    cfgs = get_config(args.task, **overrides)

    train_env = build_env(cfgs, cfgs.env.num_envs, args.seed)
    runner = OnPolicyRunner(env=train_env, cfgs=cfgs, use_wandb=not args.no_wandb, seed=args.seed)

    # Eval env (same adapter) injected so the lazy creator skips the public
    # dispatch; only when in-training eval is enabled.
    if cfgs.runner.eval_interval > 0:
        runner._eval_env = build_env(cfgs, cfgs.runner.eval_num_envs, args.seed + 10_000)

    runner.learn(num_learning_iterations=cfgs.runner.max_iterations)


if __name__ == "__main__":
    main()
