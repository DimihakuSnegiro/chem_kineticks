#include "solver.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

// The caller supplies initial concentrations in the YAML species order.
static int simulate_impl(const char* folder, int n, const double* c, double T, double rho,
                         double horizon, double tolerance, int nr, const double* parameters,
                         bool replace, double max_step,
                         int capacity, double* output, double* stats, char* error, int size) {
    try {
        auto input = load(folder);
        auto& m = input.mechanism;
        auto& run = input.experiment;
        if (m.species.size() != size_t(n) || m.reactions.size() != size_t(nr))
            throw std::runtime_error("Inconsistent mechanism dimensions");
        for (int j = 0; j < nr; ++j) {
            auto& forward = m.reactions[j].forward;
            if (replace)
                forward = {parameters[3*j], parameters[3*j+1], parameters[3*j+2]};
            else
                forward.A *= parameters[j];
        }
        run.initial = {0, T, rho, std::vector<double>(c, c + n)};
        run.end_time = horizon;
        run.save_every = 1;
        run.solver.rtol = tolerance;
        run.solver.atol = tolerance * 1e-3;
        if (max_step > 0) run.solver.max_step = max_step;
        int count = 0;
        const auto start = std::chrono::steady_clock::now();
        auto result = integrate_observed(m, run, [&](const State& s) {
            if (count >= capacity) throw std::runtime_error("Trajectory exceeds capacity");
            auto row = output + (count++) * (4 + 2*n);
            row[0] = s.time;
            row[1] = s.temperature;
            double heat = 0, cv = 0;
            auto flow = rates(m, s, run.explicit_reverse);
            for (int i = 0; i < n; ++i) {
                auto th = thermo(m.species[i], s.temperature);
                cv += th.cv * s.c[i];
                heat -= th.u * flow.source[i];
                row[4+i] = s.c[i];
                row[4+n+i] = flow.source[i];
            }
            row[2] = heat / cv;
            row[3] = heat;
        });
        stats[0] = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        stats[1] = result.max_mass_error;
        stats[2] = result.max_atom_error;
        stats[3] = result.max_energy_error;
        stats[4] = double(result.rejected);
        return count;
    } catch (const std::exception& e) {
        std::snprintf(error, size, "%s", e.what());
        return -1;
    }
}

extern "C" int simulate(const char* folder, int n, const double* c, double T, double rho,
                        double horizon, double tolerance, int nr, const double* factors,
                        int capacity, double* output, double* stats, char* error, int size) {
    return simulate_impl(folder, n, c, T, rho, horizon, tolerance, nr, factors, false, 0.,
                         capacity, output, stats, error, size);
}

extern "C" int simulate_arrhenius(const char* folder, int n, const double* c, double T, double rho,
                                  double horizon, double tolerance, int nr, const double* parameters,
                                  double max_step, int capacity, double* output, double* stats,
                                  char* error, int size) {
    return simulate_impl(folder, n, c, T, rho, horizon, tolerance, nr, parameters, true, max_step,
                         capacity, output, stats, error, size);
}
