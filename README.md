# Unitree RL Lab

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)
[![Discord](https://img.shields.io/badge/-Discord-5865F2?style=flat&logo=Discord&logoColor=white)](https://discord.gg/ZwcVwxv5rq)


## Overview

This project provides a set of reinforcement learning environments for Unitree robots, built on top of [IsaacLab](https://github.com/isaac-sim/IsaacLab).

Currently supports Unitree **Go2**, **H1**, **G1-29dof**, and **H2** robots.

<div align="center">

| <div align="center"> Isaac Lab </div> | <div align="center">  Mujoco </div> |  <div align="center"> Physical </div> |
|--- | --- | --- |
| [<img src="https://oss-global-cdn.unitree.com/static/d879adac250648c587d3681e90658b49_480x397.gif" width="240px">](g1_sim.gif) | [<img src="https://oss-global-cdn.unitree.com/static/3c88e045ab124c3ab9c761a99cb5e71f_480x397.gif" width="240px">](g1_mujoco.gif) | [<img src="https://oss-global-cdn.unitree.com/static/6c17c6cf52ec4e26bbfab1fbf591adb2_480x270.gif" width="240px">](g1_real.gif) |

</div>

## Installation

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
- Install the Unitree RL IsaacLab standalone environments.

  - Clone or copy this repository separately from the Isaac Lab installation (i.e. outside the `IsaacLab` directory):

    ```bash
    git clone https://github.com/unitreerobotics/unitree_rl_lab.git
    ```
  - Use a python interpreter that has Isaac Lab installed, install the library in editable mode using:

    ```bash
    conda activate env_isaaclab
    ./unitree_rl_lab.sh -i
    # restart your shell to activate the environment changes.
    ```
- Download unitree robot description files

  *Method 1: Using USD Files*
  - Download unitree usd files from [unitree_model](https://huggingface.co/datasets/unitreerobotics/unitree_model/tree/main), keeping folder structure
    ```bash
    git clone https://huggingface.co/datasets/unitreerobotics/unitree_model
    ```
  - Config `UNITREE_MODEL_DIR` in `source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py`.

    ```bash
    UNITREE_MODEL_DIR = "</home/user/projects/unitree_usd>"
    ```

  *Method 2: Using URDF Files [Recommended]* Only for Isaacsim >= 5.0
  -  Download unitree robot urdf files from [unitree_ros](https://github.com/unitreerobotics/unitree_ros)
      ```
      git clone https://github.com/unitreerobotics/unitree_ros.git
      ```
  - Config `UNITREE_ROS_DIR` in `source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py`.
    ```bash
    UNITREE_ROS_DIR = "</home/user/projects/unitree_ros/unitree_ros>"
    ```
  - [Optional]: change *robot_cfg.spawn* if you want to use urdf files



- Verify that the environments are correctly installed by:

  - Listing the available tasks:

    ```bash
    ./unitree_rl_lab.sh -l # This is a faster version than isaaclab
    ```
  - Running a task:

    ```bash
    ./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Velocity # support for autocomplete task-name
    # same as
    python scripts/rsl_rl/train.py --headless --task Unitree-G1-29dof-Velocity
    ```
  - Inference with a trained agent:

    ```bash
    ./unitree_rl_lab.sh -p --task Unitree-G1-29dof-Velocity # support for autocomplete task-name
    # same as
    python scripts/rsl_rl/play.py --task Unitree-G1-29dof-Velocity
    ```

## H2 Locomotion Training

The H2 velocity tasks have explicit action-space variants:

| Task ID | Robot asset and action space |
| --- | --- |
| `Unitree-H2-15dof-Velocity` | Uses `assets/urdf/h2_description/H2_15dof_backpack.urdf`, adds a fixed 5.5 kg backpack payload, and controls 15 leg-and-waist joints with 15 actions. The payload-free asset remains available as `H2_15dof.urdf`. |
| `Unitree-H2-29dof-Velocity` | Uses `assets/urdf/h2_description/H2_29dof_backpack.urdf`, adds a fixed 5.5 kg backpack payload, and has 31 physical joints with 29 policy-controlled joints. The policy controls the leg, waist, and arm joints with 29 actions; the two head joints are held by PD control. The payload-free asset remains available as `H2_29dof.urdf`. |
| `Unitree-H2-Velocity` | Compatibility alias for `Unitree-H2-15dof-Velocity`. Existing 15-DoF workflows can keep using this ID, but new configurations should use the explicit ID. |

Both explicit tasks depend on H2 URDF assets in the complete root `legged_rl` workspace. A standalone clone of this submodule does not include those assets and cannot run either H2 task.

The local development laptop does not have Isaac Lab installed. On the validation GPU server, use its site-local isolated environment:

```bash
conda activate legged_rl_unitree_rl_lab
cd <legged_rl>/modules/unitree_rl_lab
```

On other systems, activate the Isaac Lab environment created during the normal installation flow before entering the same workspace-relative directory.

Run the 15-DoF training configuration with:

```bash
python scripts/rsl_rl/train.py --headless --task Unitree-H2-15dof-Velocity --num_envs 4096 --max_iterations 30000 --seed 42
```

The 29-DoF task must pass the staged checks in the root workspace's [H2 29-DoF implementation plan](../../docs/superpowers/plans/2026-07-25-h2-29dof-velocity.md) before a formal run. Start with the 32-environment, 2-iteration shape smoke test:

```bash
python scripts/rsl_rl/train.py --headless --task Unitree-H2-29dof-Velocity --num_envs 32 --max_iterations 2 --seed 42
```

If the smoke test has no NaN/Inf, joint mapping, actuator, or self-collision initialization errors, run the 300-iteration stage:

```bash
python scripts/rsl_rl/train.py --headless --task Unitree-H2-29dof-Velocity --num_envs 4096 --max_iterations 300 --seed 42
```

Inspect survival, NaN/Inf, head drift, arm collision/oscillation, and wrist/action saturation. Continue to the 1000-iteration stage only when those checks pass:

```bash
python scripts/rsl_rl/train.py --headless --task Unitree-H2-29dof-Velocity --num_envs 4096 --max_iterations 1000 --seed 42
```

Do not start the 5000-iteration run until the smoke, 300-iteration, and 1000-iteration stages all pass the same qualitative gates. The formal training command is:

```bash
python scripts/rsl_rl/train.py --headless --task Unitree-H2-29dof-Velocity --num_envs 4096 --max_iterations 5000 --seed 42
```

Evaluate a 29-DoF checkpoint against the fixed-command scenarios with:

```bash
python scripts/rsl_rl/evaluate_h2.py --headless --task Unitree-H2-29dof-Velocity --checkpoint /path/to/model.pt --num_envs 256 --duration 20 --seed 42 --output logs/h2_29dof_evaluation.json
```

The configured PD parameters are initial training defaults. Verify them against the actual H2 hardware specifications before using a resulting policy beyond Isaac Lab. The current deployment, Sim2Sim, and Sim2Real path is a 56-observation-to-15-action, 15-DoF deployment only. It must not load a 29-DoF checkpoint. The 29-DoF task currently has no deployment, Sim2Sim, or Sim2Real guarantee.

## Deploy

After the model training is completed, we need to perform sim2sim on the trained strategy in Mujoco to test the performance of the model.
Then deploy sim2real.

### Setup

```bash
# Install dependencies
sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev
# Install unitree_sdk2
git clone git@github.com:unitreerobotics/unitree_sdk2.git
cd unitree_sdk2
mkdir build && cd build
cmake .. -DBUILD_EXAMPLES=OFF # Install on the /usr/local directory
sudo make install
# Compile the robot_controller
cd unitree_rl_lab/deploy/robots/g1_29dof # or other robots
mkdir build && cd build
cmake .. && make
```

### Sim2Sim

Installing the [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco?tab=readme-ov-file#installation).

#### H2

The root `legged_rl` workspace includes a pinned `modules/unitree_mujoco` fork with the official 31-motor H2 MJCF. Link MuJoCo 3.3.6 and build both processes:

```bash
ln -s ~/.mujoco/mujoco-3.3.6 ../unitree_mujoco/simulate/mujoco
cmake -S ../unitree_mujoco/simulate -B ../unitree_mujoco/simulate/build
cmake --build ../unitree_mujoco/simulate/build -j4
cmake -S deploy/robots/h2 -B deploy/robots/h2/build
cmake --build deploy/robots/h2/build -j4
```

Export `policy.onnx` and `params/deploy.yaml` from the Isaac Lab training server, then place them in this ignored runtime directory:

```text
deploy/robots/h2/config/policy/velocity/exported/policy.onnx
deploy/robots/h2/config/policy/velocity/params/deploy.yaml
```

For the reproducible eight-scenario regression, create one output directory and start the controller before the simulator:

```bash
RUN_DIR=/absolute/path/to/legged_rl/artifacts/h2_sim2sim/<timestamp>
mkdir -p "$RUN_DIR"

# terminal A
deploy/robots/h2/build/h2_ctrl \
  --domain 1 --network lo --input scripted --output-dir "$RUN_DIR" --log

# terminal B, from the root workspace
modules/unitree_mujoco/simulate/build/unitree_mujoco \
  --metrics-output "$RUN_DIR"
```

The controller performs `Passive -> FixStand -> Velocity`, runs a 30-second zero-velocity stand followed by seven 10-second forward/backward/lateral/yaw/stop scenarios, and writes `metrics.json` plus `timeseries.csv`. MuJoCo writes `contacts.csv`. For joystick debugging, keep automatic elastic-band release disabled and use MuJoCo keys `7`/`8` to adjust support and `9` to release it manually.

For joystick visualization, start `h2_ctrl` with `--input joystick`, enable the joystick in `unitree_mujoco/simulate/config.yaml`, then use `L2 + Up`, `R1 + X`, and `L2 + B` for FixStand, policy, and Passive. Sim2Sim defaults to DDS domain 1 and `lo`; domain 0 is rejected unless `--allow-real` is explicitly supplied. Do not use that override without separate real-robot authorization and safety preparation.

- Set the `robot` at `/simulate/config.yaml` to g1
- Set `domain_id` to 0
- Set `enable_elastic_hand` to 1
- Set `use_joystck` to 1.

```bash
# start simulation
cd unitree_mujoco/simulate/build
./unitree_mujoco
# ./unitree_mujoco -i 0 -n eth0 -r g1 -s scene_29dof.xml # alternative
```

```bash
cd unitree_rl_lab/deploy/robots/g1_29dof/build
./g1_ctrl
# 1. press [L2 + Up] to set the robot to stand up
# 2. Click the mujoco window, and then press 8 to make the robot feet touch the ground.
# 3. Press [R1 + X] to run the policy.
# 4. Click the mujoco window, and then press 9 to disable the elastic band.
```

### Sim2Real

You can use this program to control the robot directly, but make sure the on-borad control program has been closed.

```bash
./g1_ctrl --network eth0 # eth0 is the network interface name.
```

## Acknowledgements

This repository is built upon the support and contributions of the following open-source projects. Special thanks to:

- [IsaacLab](https://github.com/isaac-sim/IsaacLab): The foundation for training and running codes.
- [mujoco](https://github.com/google-deepmind/mujoco.git): Providing powerful simulation functionalities.
- [robot_lab](https://github.com/fan-ziqi/robot_lab): Referenced for project structure and parts of the implementation.
- [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking): Versatile humanoid control framework for motion tracking.
