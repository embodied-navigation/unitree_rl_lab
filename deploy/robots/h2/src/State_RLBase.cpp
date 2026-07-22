#include "FSM/State_RLBase.h"

#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "unitree_articulation.h"
#include "unitree/dds_wrapper/robots/go2/go2.h"

#include <array>
#include <atomic>
#include <chrono>
#include <ctime>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <sstream>
#include <unordered_set>
#include <vector>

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
std::atomic_int policy_failure_code{0};
std::chrono::steady_clock::time_point policy_started_at;
long last_episode_length = -1;

struct Scenario
{
    std::string name;
    float duration;
    std::array<float, 3> command;
    long samples = 0;
    double linear_error_sq = 0.0;
    double yaw_error_sq = 0.0;
    long soft_limit_events = 0;
};

struct Sim2SimMetrics
{
    bool enabled = false;
    bool finalized = false;
    bool passed = true;
    std::string failure_reason;
    std::vector<Scenario> scenarios;
    std::array<float, 3> command = {0.0F, 0.0F, 0.0F};
    std::array<float, 3> ramp_rate = {0.5F, 0.5F, 0.8F};
    std::shared_ptr<unitree::robot::go2::subscription::SportModeState> sport_state;
    std::ofstream csv;
    std::filesystem::path output_dir;
    long last_logged_step = -1;
    std::chrono::steady_clock::time_point last_wall_time;
    float max_abs_roll = 0.0F;
    float max_abs_pitch = 0.0F;
    float min_height = std::numeric_limits<float>::infinity();
    float max_control_dt = 0.0F;
    long dds_timeout_count = 0;
    bool hold_initialized = false;
    std::array<float, EXPECTED_ACTION_DIM> hold_start_q{};
    std::chrono::steady_clock::time_point hold_started_at;
};

Sim2SimMetrics metrics;

void write_metrics_json()
{
    if (!metrics.enabled || metrics.output_dir.empty()) return;
    std::ofstream json(metrics.output_dir / "metrics.json", std::ios::trunc);
    json << std::boolalpha << "{\n";
    json << "  \"passed\": " << metrics.passed << ",\n";
    json << "  \"failure_reason\": \"" << metrics.failure_reason << "\",\n";
    json << "  \"max_abs_roll\": " << metrics.max_abs_roll << ",\n";
    json << "  \"max_abs_pitch\": " << metrics.max_abs_pitch << ",\n";
    json << "  \"min_height\": " << metrics.min_height << ",\n";
    json << "  \"max_control_dt\": " << metrics.max_control_dt << ",\n";
    json << "  \"dds_timeout_count\": " << metrics.dds_timeout_count << ",\n";
    json << "  \"scenarios\": [\n";
    for (std::size_t i = 0; i < metrics.scenarios.size(); ++i)
    {
        const auto& scenario = metrics.scenarios[i];
        const double denominator = std::max(1L, scenario.samples);
        json << "    {\"name\": \"" << scenario.name << "\", "
             << "\"samples\": " << scenario.samples << ", "
             << "\"linear_rmse\": " << std::sqrt(scenario.linear_error_sq / denominator) << ", "
             << "\"yaw_rmse\": " << std::sqrt(scenario.yaw_error_sq / denominator) << ", "
             << "\"soft_limit_events\": " << scenario.soft_limit_events << "}";
        if (i + 1 != metrics.scenarios.size()) json << ',';
        json << '\n';
    }
    json << "  ]\n}\n";
}

void finalize_metrics(bool passed, const std::string& reason)
{
    if (!metrics.enabled || metrics.finalized) return;
    metrics.finalized = true;
    if (!passed || metrics.failure_reason.empty())
    {
        metrics.passed = passed;
        metrics.failure_reason = reason;
    }
    if (metrics.csv.is_open()) metrics.csv.flush();
    write_metrics_json();
    spdlog::info("H2 sim2sim metrics finalized: passed={}, reason='{}', output={}",
                 metrics.passed, metrics.failure_reason, metrics.output_dir.string());
}

void record_nonfatal_failure(const std::string& reason)
{
    if (!metrics.enabled || !metrics.failure_reason.empty()) return;
    metrics.passed = false;
    metrics.failure_reason = reason;
    spdlog::warn(
        "H2 scripted Sim2Sim acceptance failure: {}; continuing policy output", reason
    );
}

void initialize_metrics()
{
    metrics.enabled = param::config["Runtime"]["input"].as<std::string>("joystick") == "scripted";
    if (!metrics.enabled) return;

    for (const auto item : param::config["Sim2Sim"]["scenarios"])
    {
        const auto command = item["command"].as<std::vector<float>>();
        metrics.scenarios.push_back({
            item["name"].as<std::string>(), item["duration"].as<float>(),
            {command[0], command[1], command[2]},
        });
    }
    const auto rates = param::config["Sim2Sim"]["command_ramp_rate"].as<std::vector<float>>();
    metrics.ramp_rate = {rates[0], rates[1], rates[2]};
    metrics.sport_state = std::make_shared<unitree::robot::go2::subscription::SportModeState>();

    const std::string base = param::config["Runtime"]["output_dir"].as<std::string>("");
    if (base.empty()) return;
    metrics.output_dir = std::filesystem::path(base);
    std::filesystem::create_directories(metrics.output_dir);
    metrics.csv.open(metrics.output_dir / "timeseries.csv", std::ios::trunc);
    metrics.csv << "time,scenario,cmd_x,cmd_y,cmd_yaw,pos_x,pos_y,height,vel_x,vel_y,yaw_speed,"
                   "roll,pitch,control_dt";
    for (int i = 0; i < 31; ++i) metrics.csv << ",q" << i;
    for (int i = 0; i < 31; ++i) metrics.csv << ",dq" << i;
    for (int i = 0; i < 31; ++i) metrics.csv << ",tau" << i;
    for (int i = 0; i < EXPECTED_ACTION_DIM; ++i) metrics.csv << ",action" << i;
    metrics.csv << '\n';
    spdlog::info("H2 sim2sim output directory: {}", metrics.output_dir.string());
}

std::size_t update_scripted_command(isaaclab::ManagerBasedRLEnv* env)
{
    const float elapsed = env->episode_length * env->step_dt;
    float boundary = 0.0F;
    std::size_t index = metrics.scenarios.size();
    for (std::size_t i = 0; i < metrics.scenarios.size(); ++i)
    {
        boundary += metrics.scenarios[i].duration;
        if (elapsed < boundary)
        {
            index = i;
            break;
        }
    }

    const std::array<float, 3> target = index < metrics.scenarios.size()
        ? metrics.scenarios[index].command : std::array<float, 3>{0.0F, 0.0F, 0.0F};
    for (std::size_t i = 0; i < metrics.command.size(); ++i)
    {
        const float delta = std::clamp(
            target[i] - metrics.command[i],
            -metrics.ramp_rate[i] * env->step_dt,
            metrics.ramp_rate[i] * env->step_dt
        );
        metrics.command[i] += delta;
    }
    env->velocity_command_override.assign(metrics.command.begin(), metrics.command.end());
    if (index == metrics.scenarios.size()) finalize_metrics(true, "completed");
    return index;
}

void record_metrics(isaaclab::ManagerBasedRLEnv* env, std::size_t scenario_index,
                    const std::vector<float>& action)
{
    if (!metrics.enabled || metrics.finalized || env->episode_length == metrics.last_logged_step) return;
    metrics.last_logged_step = env->episode_length;

    const auto now = std::chrono::steady_clock::now();
    const float control_dt = metrics.last_wall_time.time_since_epoch().count() == 0
        ? env->step_dt : std::chrono::duration<float>(now - metrics.last_wall_time).count();
    metrics.last_wall_time = now;
    metrics.max_control_dt = std::max(metrics.max_control_dt, control_dt);
    if (FSMState::lowstate->isTimeout()) ++metrics.dds_timeout_count;

    std::array<float, 3> position{};
    std::array<float, 3> velocity{};
    float yaw_speed = 0.0F;
    if (metrics.sport_state && !metrics.sport_state->isTimeout())
    {
        std::lock_guard<std::mutex> lock(metrics.sport_state->mutex_);
        position = metrics.sport_state->msg_.position();
        velocity = metrics.sport_state->msg_.velocity();
    }

    const auto& low = FSMState::lowstate->msg_;
    yaw_speed = low.imu_state().gyroscope()[2];
    const float roll = low.imu_state().rpy()[0];
    const float pitch = low.imu_state().rpy()[1];
    metrics.max_abs_roll = std::max(metrics.max_abs_roll, std::abs(roll));
    metrics.max_abs_pitch = std::max(metrics.max_abs_pitch, std::abs(pitch));
    metrics.min_height = std::min(metrics.min_height, position[2]);

    if (scenario_index < metrics.scenarios.size())
    {
        auto& scenario = metrics.scenarios[scenario_index];
        ++scenario.samples;
        const double dx = velocity[0] - metrics.command[0];
        const double dy = velocity[1] - metrics.command[1];
        scenario.linear_error_sq += dx * dx + dy * dy;
        const double dyaw = yaw_speed - metrics.command[2];
        scenario.yaw_error_sq += dyaw * dyaw;
        for (std::size_t i = 0; i < POLICY_HARD_LIMITS.size(); ++i)
        {
            const float q = low.motor_state()[i].q();
            const float lower = POLICY_HARD_LIMITS[i][0];
            const float upper = POLICY_HARD_LIMITS[i][1];
            const float soft_lower = lower + 0.05F * (upper - lower);
            const float soft_upper = upper - 0.05F * (upper - lower);
            if (q < soft_lower || q > soft_upper) ++scenario.soft_limit_events;
        }
    }

    if (!metrics.csv.is_open()) return;
    const std::string scenario = scenario_index < metrics.scenarios.size()
        ? metrics.scenarios[scenario_index].name : "complete";
    metrics.csv << env->episode_length * env->step_dt << ',' << scenario << ','
                << metrics.command[0] << ',' << metrics.command[1] << ',' << metrics.command[2] << ','
                << position[0] << ',' << position[1] << ',' << position[2] << ','
                << velocity[0] << ',' << velocity[1] << ',' << yaw_speed << ','
                << roll << ',' << pitch << ',' << control_dt;
    for (int i = 0; i < 31; ++i) metrics.csv << ',' << low.motor_state()[i].q();
    for (int i = 0; i < 31; ++i) metrics.csv << ',' << low.motor_state()[i].dq();
    for (int i = 0; i < 31; ++i) metrics.csv << ',' << low.motor_state()[i].tau_est();
    for (const float value : action) metrics.csv << ',' << value;
    metrics.csv << '\n';
}

std::string invalid_low_state_reason()
{
    const auto& state = FSMState::lowstate->msg_;
    for (std::size_t i = 0; i < state.imu_state().quaternion().size(); ++i)
    {
        if (!std::isfinite(state.imu_state().quaternion()[i]))
            return "non_finite_imu_quaternion_" + std::to_string(i);
    }
    for (std::size_t i = 0; i < state.imu_state().gyroscope().size(); ++i)
    {
        if (!std::isfinite(state.imu_state().gyroscope()[i]))
            return "non_finite_imu_gyro_" + std::to_string(i);
    }
    for (std::size_t i = 0; i < POLICY_HARD_LIMITS.size(); ++i)
    {
        const float q = state.motor_state()[i].q();
        const float dq = state.motor_state()[i].dq();
        if (!std::isfinite(q)) return "non_finite_joint_q_" + std::to_string(i);
        if (!std::isfinite(dq)) return "non_finite_joint_dq_" + std::to_string(i);
        if (q < POLICY_HARD_LIMITS[i][0]) return "hard_limit_lower_joint_" + std::to_string(i);
        if (q > POLICY_HARD_LIMITS[i][1]) return "hard_limit_upper_joint_" + std::to_string(i);
    }
    return "";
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
    initialize_metrics();

    registered_checks.emplace_back(
        std::make_pair(
            [&]() -> bool {
                const bool bad_orientation = isaaclab::mdp::bad_orientation(env.get(), 1.0);
                if (metrics.enabled && bad_orientation)
                {
                    record_nonfatal_failure("bad_orientation");
                    return false;
                }
                return bad_orientation;
            },
            FSMStringMap.right.at("Passive")
        )
    );
    registered_checks.emplace_back(
        std::make_pair(
            []() -> bool {
                std::string reason = invalid_low_state_reason();
                if (reason.empty() && policy_invalid.exchange(false))
                {
                    const int code = policy_failure_code.exchange(0);
                    reason = code == 1 ? "processed_action_dimension" : "non_finite_policy_action";
                }
                if (reason.empty()) return false;
                const bool is_hard_limit = reason.rfind("hard_limit_", 0) == 0;
                if (metrics.enabled && is_hard_limit)
                {
                    record_nonfatal_failure(reason);
                    return false;
                }
                spdlog::error("H2 safety check failed: {}; returning to Passive", reason);
                finalize_metrics(false, reason);
                return true;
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
    const std::size_t scenario_index = metrics.enabled
        ? update_scripted_command(env.get()) : metrics.scenarios.size();
    if (action.size() != EXPECTED_ACTION_DIM)
    {
        spdlog::error("H2 processed action dimension changed to {}", action.size());
        policy_failure_code = 1;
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

    if (metrics.finalized && !metrics.hold_initialized)
    {
        std::copy(action.begin(), action.end(), metrics.hold_start_q.begin());
        metrics.hold_started_at = std::chrono::steady_clock::now();
        metrics.hold_initialized = true;
        spdlog::info("H2 scripted run complete; blending to default stand over 3 seconds");
    }
    const float hold_blend = metrics.hold_initialized
        ? std::clamp(std::chrono::duration<float>(
            std::chrono::steady_clock::now() - metrics.hold_started_at
          ).count() / 3.0F, 0.0F, 1.0F)
        : 0.0F;

    for (std::size_t i = 0; i < action.size(); ++i)
    {
        if (!std::isfinite(action[i]))
        {
            spdlog::error("H2 policy produced non-finite action at index {}", i);
            policy_failure_code = 2;
            policy_invalid = true;
            return;
        }
        const int motor_id = POLICY_MOTOR_IDS[i];
        const float default_q = POLICY_DEFAULT_Q[i];
        const float policy_q = metrics.hold_initialized
            ? metrics.hold_start_q[i] + hold_blend * (default_q - metrics.hold_start_q[i])
            : action[i];
        lowcmd->msg_.motor_cmd()[motor_id].q() = default_q + blend * (policy_q - default_q);
    }
    record_metrics(env.get(), scenario_index, action);
}
