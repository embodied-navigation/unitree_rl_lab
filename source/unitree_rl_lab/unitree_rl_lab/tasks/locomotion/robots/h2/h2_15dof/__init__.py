import gymnasium as gym


def _register(task_id: str, runner_cfg_entry_point: str) -> None:
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": (
                "unitree_rl_lab.tasks.locomotion.robots.h2.h2_15dof.velocity_env_cfg:"
                "RobotEnvCfg"
            ),
            "play_env_cfg_entry_point": (
                "unitree_rl_lab.tasks.locomotion.robots.h2.h2_15dof.velocity_env_cfg:"
                "RobotPlayEnvCfg"
            ),
            "rsl_rl_cfg_entry_point": runner_cfg_entry_point,
        },
    )


_register(
    "Unitree-H2-15dof-Velocity",
    "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:H2_15DOFPPORunnerCfg",
)
_register(
    "Unitree-H2-Velocity",
    "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:H2PPORunnerCfg",
)
