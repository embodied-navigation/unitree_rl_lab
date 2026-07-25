import gymnasium as gym


gym.register(
    id="Unitree-H2-29dof-Velocity",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.robots.h2.h2_29dof.velocity_env_cfg:"
            "RobotEnvCfg"
        ),
        "play_env_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.robots.h2.h2_29dof.velocity_env_cfg:"
            "RobotPlayEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:"
            "H2_29DOFPPORunnerCfg"
        ),
    },
)
