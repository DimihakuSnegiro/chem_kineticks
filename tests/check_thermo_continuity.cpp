#include "solver.hpp"

#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>

namespace {

void check_target(const Mechanism& mechanism, State& state, const std::string& label,
                  double join, double expected, double target, const char* kind) {
    for (double guess : {mechanism.Tmin, join, 1500.0, mechanism.Tmax}) {
        double found = std::numeric_limits<double>::quiet_NaN();
        double residual = found;
        try {
            found = temperature(mechanism, state.c, target, guess);
            state.temperature = found;
            residual = energy(mechanism, state) - target;
        } catch (const std::runtime_error&) {
            // Missing roots in the original table are part of the comparison.
        }
        std::cout << label << ',' << join << ',' << kind << ',' << expected << ','
                  << guess << ',' << found << ',' << residual << '\n';
    }
}

void check_composition(const Mechanism& mechanism, State state, const std::string& label,
                       const std::set<double>& joins) {
    for (double join : joins) {
        for (double offset : {-1e-4, 0.0, 1e-4}) {
            const double expected = join + offset;
            state.temperature = expected;
            const double target = energy(mechanism, state);
            check_target(mechanism, state, label, join, expected, target, "roundtrip");
        }
        state.temperature = join;
        const double left = energy(mechanism, state);
        state.temperature = std::nextafter(join, std::numeric_limits<double>::infinity());
        const double right = energy(mechanism, state);
        if (right - left > 1e-8) {
            check_target(mechanism, state, label, join, std::numeric_limits<double>::quiet_NaN(),
                         (left + right) / 2, "gap");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: check_thermo_continuity <data directory>\n";
        return 2;
    }
    const auto input = load(std::filesystem::path(argv[1]));
    const auto& mechanism = input.mechanism;
    std::set<double> joins;
    for (const auto& species : mechanism.species) {
        for (const auto& interval : species.thermo) {
            if (interval.Tmin > mechanism.Tmin && interval.Tmin < mechanism.Tmax) {
                joins.insert(interval.Tmin);
            }
        }
    }
    std::cout << std::setprecision(17)
              << "composition,join_K,kind,expected_K,guess_K,found_K,residual_J_m3\n";
    auto mixture = input.initial;
    for (std::size_t i = 0; i < mixture.c.size(); ++i) {
        mixture.c[i] += 0.05 * (i + 1);
    }
    check_composition(mechanism, mixture, "test_mixture", joins);
    for (std::size_t i = 0; i < mixture.c.size(); ++i) {
        auto pure = input.initial;
        pure.c.assign(mixture.c.size(), 0.0);
        pure.c[i] = 1.0;
        check_composition(mechanism, pure, mechanism.species[i].name, joins);
    }
}
