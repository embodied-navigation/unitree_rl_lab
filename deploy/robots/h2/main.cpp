#include "FSM/CtrlFSM.h"
#include "FSM/State_FixStand.h"
#include "FSM/State_Passive.h"
#include "FSM/State_RLBase.h"

#include <cstdlib>
#include <memory>
#include <string>
#include <unistd.h>

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = nullptr;

namespace
{

void init_fsm_state()
{
    auto lowcmd_sub = std::make_shared<unitree::robot::g1::subscription::LowCmd>();
    usleep(0.2 * 1e6);
    if (!lowcmd_sub->isTimeout())
    {
        spdlog::critical("Another process is using rt/lowcmd; close it before starting h2_ctrl.");
        std::exit(EXIT_FAILURE);
    }

    FSMState::lowcmd = std::make_unique<LowCmd_t>();
    FSMState::lowstate = std::make_shared<LowState_t>();
    spdlog::info("Waiting for H2 LowState...");
    FSMState::lowstate->wait_for_connection();
    spdlog::info("Connected to H2 LowState.");
}

}  // namespace

int main(int argc, char** argv)
{
    const auto vm = param::helper(argc, argv);
    const auto dds_cfg = param::config["DDS"];

    int domain_id = dds_cfg["domain_id"].as<int>();
    std::string interface = dds_cfg["interface"].as<std::string>();
    if (vm["domain"].as<int>() >= 0)
    {
        domain_id = vm["domain"].as<int>();
    }
    if (!vm["network"].as<std::string>().empty())
    {
        interface = vm["network"].as<std::string>();
    }

    if (interface.empty() || domain_id < 0)
    {
        spdlog::critical("Invalid DDS configuration: domain={}, interface='{}'", domain_id, interface);
        return EXIT_FAILURE;
    }
    if (domain_id == 0 && !vm["allow-real"].as<bool>())
    {
        spdlog::critical("DDS domain 0 is blocked. Use domain 1/lo for sim2sim.");
        return EXIT_FAILURE;
    }

    const std::string input = vm["input"].as<std::string>();
    if (input != "joystick" && input != "scripted")
    {
        spdlog::critical("Unsupported input source '{}'; expected joystick or scripted.", input);
        return EXIT_FAILURE;
    }
    param::config["Runtime"]["input"] = input;
    param::config["Runtime"]["output_dir"] = vm["output-dir"].as<std::string>();

    std::cout << " --- Unitree Robotics ---\n";
    std::cout << "     H2 Sim2Sim Controller\n";
    spdlog::info("DDS domain={}, interface={}, input={}", domain_id, interface, input);

    unitree::robot::ChannelFactory::Instance()->Init(domain_id, interface);
    init_fsm_state();

    auto fsm = std::make_unique<CtrlFSM>(param::config["FSM"]);
    fsm->start();

    std::cout << "Press [L2 + Up] to enter FixStand.\n";
    std::cout << "Press [R1 + X] to start the velocity policy.\n";
    std::cout << "Press [L2 + B] to return to Passive.\n";

    if (input == "scripted")
    {
        spdlog::info("Scripted startup: requesting FixStand in 1 second");
        sleep(1);
        fsm->request_state(2);
        spdlog::info("Scripted startup: requesting Velocity after 4 more seconds");
        sleep(4);
        fsm->request_state(3);
    }

    while (true)
    {
        sleep(1);
    }
}
