#include "FSM/State_RLBase.h"

#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "unitree_articulation.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace
{

constexpr int EXPECTED_OBSERVATION_DIM = 56;
constexpr int EXPECTED_ACTION_DIM = 15;
constexpr float EXPECTED_STEP_DT = 0.02F;

const std::array<const char*, EXPECTED_ACTION_DIM> EXPECTED_POLICY_JOINTS = {
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_roll_joint",
    "left_ankle_pitch_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
};

// The policy action term preserves EXPECTED_POLICY_JOINTS order. The exported
// joint_ids_map instead maps Isaac articulation data order to SDK motor IDs and
// must only be used while constructing observations.
const std::array<int, EXPECTED_ACTION_DIM> POLICY_MOTOR_IDS = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
};

const std::array<float, EXPECTED_ACTION_DIM> POLICY_DEFAULT_Q = {
    -0.15F, 0.0F, 0.0F, 0.30F, 0.0F, -0.15F,
    -0.15F, 0.0F, 0.0F, 0.30F, 0.0F, -0.15F,
    0.0F, 0.0F, 0.0F,
};

const std::array<std::array<float, 2>, EXPECTED_ACTION_DIM> POLICY_HARD_LIMITS = {{
    {-2.4526F, 2.77542F}, {-0.467441F, 2.16886F}, {-2.827F, 2.827F},
    {-0.08725F, 2.53025F}, {-0.349066F, 0.296706F}, {-1.13446F, 0.610865F},
    {-2.4526F, 2.77542F}, {-2.16886F, 0.467441F}, {-2.827F, 2.827F},
    {-0.08725F, 2.53025F}, {-0.296706F, 0.349066F}, {-1.13446F, 0.610865F},
    {-1.7453F, 1.7453F}, {-0.5236F, 0.5236F}, {-0.43633F, 0.5236F},
}};

std::atomic_bool policy_invalid{false};
std::chrono::steady_clock::time_point policy_started_at;
long last_episode_length = -1;

bool invalid_low_state()
{
    const auto& state = FSMState::lowstate->msg_;
    for (const float value : state.imu_state().quaternion())
    {
        if (!std::isfinite(value)) return true;
    }
    for (const float value : state.imu_state().gyroscope())
    {
        if (!std::isfinite(value)) return true;
    }
    for (std::size_t i = 0; i < POLICY_HARD_LIMITS.size(); ++i)
    {
        const float q = state.motor_state()[i].q();
        const float dq = state.motor_state()[i].dq();
        if (!std::isfinite(q) || !std::isfinite(dq)) return true;
        if (q < POLICY_HARD_LIMITS[i][0] || q > POLICY_HARD_LIMITS[i][1]) return true;
    }
    return false;
}

void validate_policy_contract(isaaclab::ManagerBasedRLEnv* env)
{
    if (std::abs(env->step_dt - EXPECTED_STEP_DT) > 1e-6F)
    {
        throw std::runtime_error("H2 policy step_dt must be 0.02 seconds");
    }
    if (env->action_manager->total_action_dim() != EXPECTED_ACTION_DIM)
    {
        throw std::runtime_error("H2 policy action dimension must be 15");
    }
    if (env->robot->data.joint_ids_map.size() != EXPECTED_ACTION_DIM)
    {
        throw std::runtime_error("H2 joint_ids_map must contain 15 entries");
    }

    const auto action_cfg = env->cfg["actions"]["JointPositionAction"];
    const auto action_joint_names = action_cfg["joint_names"].as<std::vector<std::string>>();
    if (action_joint_names.size() != EXPECTED_POLICY_JOINTS.size())
    {
        throw std::runtime_error("H2 action joint_names must contain 15 entries");
    }
    for (std::size_t i = 0; i < action_joint_names.size(); ++i)
    {
        if (action_joint_names[i] != EXPECTED_POLICY_JOINTS[i])
        {
            throw std::runtime_error("H2 action joint_names order does not match SDK motor order");
        }
    }

    std::unordered_set<int> ids;
    for (const float raw_id : env->robot->data.joint_ids_map)
    {
        const int id = static_cast<int>(raw_id);
        if (raw_id != static_cast<float>(id) || id < 0 || id >= 31 || !ids.insert(id).second)
        {
            throw std::runtime_error("H2 joint_ids_map contains an invalid or duplicate motor ID");
        }
    }

    const auto observations = env->observation_manager->compute();
    const auto policy = observations.find("obs");
    if (policy == observations.end() || policy->second.size() != EXPECTED_OBSERVATION_DIM)
    {
        throw std::runtime_error("H2 policy observation dimension must be 56");
    }
}

}  // namespace

State_RLBase::State_RLBase(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    const auto cfg = param::config["FSM"][state_string];
    const auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );
    validate_policy_contract(env.get());
    auto runner = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "policy.onnx");
    if (runner->total_input_size() != EXPECTED_OBSERVATION_DIM ||
        runner->output_size() != EXPECTED_ACTION_DIM)
    {
        throw std::runtime_error("H2 ONNX shape must be 56 inputs and 15 outputs");
    }
    env->alg = std::move(runner);

    registered_checks.emplace_back(
        std::make_pair(
            [&]() -> bool { return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
            FSMStringMap.right.at("Passive")
        )
    );
    registered_checks.emplace_back(
        std::make_pair(
            []() -> bool {
                const bool invalid = invalid_low_state() || policy_invalid.exchange(false);
                if (invalid) spdlog::error("H2 safety check failed; returning to Passive");
                return invalid;
            },
            FSMStringMap.right.at("Passive")
        )
    );

    spdlog::info(
        "H2 policy contract: observation {} -> action {}, step_dt {} s, {} mapped joints",
        EXPECTED_OBSERVATION_DIM,
        EXPECTED_ACTION_DIM,
        EXPECTED_STEP_DT,
        EXPECTED_POLICY_JOINTS.size()
    );
}

void State_RLBase::run()
{
    const auto action = env->action_manager->processed_actions();
    if (action.size() != EXPECTED_ACTION_DIM)
    {
        spdlog::error("H2 processed action dimension changed to {}", action.size());
        policy_invalid = true;
        return;
    }

    if (env->episode_length <= 1 || env->episode_length < last_episode_length)
    {
        policy_started_at = std::chrono::steady_clock::now();
    }
    last_episode_length = env->episode_length;
    const float elapsed = std::chrono::duration<float>(
        std::chrono::steady_clock::now() - policy_started_at
    ).count();
    const float blend = std::clamp(elapsed, 0.0F, 1.0F);

    for (std::size_t i = 0; i < action.size(); ++i)
    {
        if (!std::isfinite(action[i]))
        {
            spdlog::error("H2 policy produced non-finite action at index {}", i);
            policy_invalid = true;
            return;
        }
        const int motor_id = POLICY_MOTOR_IDS[i];
        const float default_q = POLICY_DEFAULT_Q[i];
        lowcmd->msg_.motor_cmd()[motor_id].q() = default_q + blend * (action[i] - default_q);
    }
}
