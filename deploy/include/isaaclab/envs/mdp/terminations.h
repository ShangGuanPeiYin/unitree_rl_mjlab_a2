#pragma once

#include "isaaclab/envs/manager_based_rl_env.h"

namespace isaaclab
{
namespace mdp
{

inline bool bad_orientation(ManagerBasedRLEnv*, float = 1.0)
{
    // Orientation-based termination is disabled.
    return false;
}

} 
} 