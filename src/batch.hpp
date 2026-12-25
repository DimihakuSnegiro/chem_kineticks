#pragma once

#include "solver.hpp"

struct Batch {
    Mechanism mechanism;
    std::vector<Experiment> experiments;
};

Batch load_batch(const std::filesystem::path& configuration);
int run_batch(const std::filesystem::path& configuration,
              const std::filesystem::path& output_directory, size_t workers);
