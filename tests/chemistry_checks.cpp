#include "solver.hpp"
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

static int assertions = 0;
static int failures = 0;

static void require(bool condition, const std::string& message) {
    ++assertions;
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static double relative(double a, double b) {
    return std::abs(a - b) / std::max({1.0, std::abs(a), std::abs(b)});
}

static void suite(const std::string& name, const std::function<void()>& body) {
    try {
        body();
        std::cout << "PASS " << name << '\n';
    } catch (const std::exception& error) {
        ++failures;
        std::cout << "FAIL " << name << ": " << error.what() << '\n';
    }
}

static Mechanism simple_mechanism(bool reversible) {
    ThermoInterval interval{500, 6000, {}};
    interval.b[5] = 30;
    Species a{"A", 0.01, {{"X", 1}}, {interval}};
    Species b = a;
    b.name = "B";
    Reaction r;
    r.reactants = {{0, 1}};
    r.products = {{1, 1}};
    r.forward = {12, 0, 0};
    r.reversible = reversible;
    Mechanism m;
    m.species = {a, b};
    m.reactions = {r};
    prepare(m);
    return m;
}

static double check_jacobian(const Mechanism& m, State s, bool reverse) {
    const double e = energy(m, s);
    const auto analytic = rates(m, s, reverse, true);
    double worst = 0;
    for (size_t j = 0; j < s.c.size(); ++j) {
        const double h = 2e-5 * std::max(s.c[j], 0.1);
        std::vector<std::vector<double>> values;
        const bool central = s.c[j] >= 2 * h;
        for (int k : (central ? std::vector<int>{-2, -1, 1, 2} : std::vector<int>{0, 1, 2})) {
            State trial = s;
            trial.c[j] += k * h;
            trial.temperature = temperature(m, trial.c, e, s.temperature);
            values.push_back(rates(m, trial, reverse).source);
        }
        double scale = 1;
        double error = 0;
        for (size_t i = 0; i < s.c.size(); ++i) {
            const double numeric = central ? (values[0][i] - 8 * values[1][i] + 8 * values[2][i] - values[3][i]) / (12 * h) : (-3 * values[0][i] + 4 * values[1][i] - values[2][i]) / (2 * h);
            scale = std::max({scale, std::abs(numeric), std::abs(analytic.jacobian[i][j])});
            error = std::max(error, std::abs(numeric - analytic.jacobian[i][j]));
        }
        worst = std::max(worst, error / scale);
    }
    return worst;
}

int main(int argc, char** argv) {
    std::cout << std::setprecision(15);
    const std::filesystem::path data = argc > 1 ? argv[1] : "data";
    Input input;
    suite("load supplied mechanism", [&] {
        input = load(data);
        require(input.mechanism.species.size() == 9, "expected 9 species");
        require(input.mechanism.reactions.size() == 18, "expected 18 reactions");
        require(relative(mass(input.mechanism, input.initial), input.initial.density) < 1e-14, "composition normalization");
    });
    if (failures) {
        return 1;
    }
    const auto& m = input.mechanism;

    suite("thermodynamic identities and numerical derivatives", [&] {
        double worst = 0;
        for (const auto& species : m.species) {
            for (double t : {550., 800., 1100., 2000., 3500., 5999.}) {
                const double dt = t * 1e-5;
                const auto v = thermo(species, t);
                const auto plus = thermo(species, t + dt);
                const auto minus = thermo(species, t - dt);
                worst = std::max(worst, relative((plus.h - minus.h) / (2 * dt), v.cp));
                worst = std::max(worst, relative((plus.s - minus.s) / (2 * dt), v.cp / t));
                require(relative(v.u, v.h - R * t) < 1e-14, species.name + " u=h-RT");
                require(relative(v.cv, v.cp - R) < 1e-14, species.name + " cv=cp-R");
                require(v.cv > 0, species.name + " positive cv");
            }
        }
        std::cout << "METRIC thermo_derivative_error " << worst << '\n';
        require(worst < 2e-8, "dh/dT=cp or ds/dT=cp/T");
    });

    suite("temperature inversion away from interval joins", [&] {
        State s = input.initial;
        for (size_t i = 0; i < s.c.size(); ++i) {
            s.c[i] += 0.05 * (i + 1);
        }
        double worst = 0;
        for (double t : {500., 550., 800., 1100., 2000., 3500., 5999., 6000.}) {
            s.temperature = t;
            for (double guess : {500., 1500., 6000.}) {
                const double found = temperature(m, s.c, energy(m, s), guess);
                worst = std::max(worst, std::abs(found - t));
                require(std::abs(found - t) < 2e-8, "inversion at T=" + std::to_string(t) + " guess=" + std::to_string(guess));
            }
        }
        std::cout << "METRIC temperature_roundtrip_K " << worst << '\n';
    });

    suite("unique temperature inversion at thermodynamic interval joins", [&] {
        State s = input.initial;
        for (size_t i = 0; i < s.c.size(); ++i) {
            s.c[i] += 0.05 * (i + 1);
        }
        double worst = 0;
        int errors = 0;
        for (const auto& species : m.species) {
            for (size_t k = 1; k < species.thermo.size(); ++k) {
                const double join = species.thermo[k].Tmin;
                const double left = thermo(species, join).h;
                const double right = thermo(species, std::nextafter(join, std::numeric_limits<double>::infinity())).h;
                std::cout << "JOIN_DATA species=" << species.name << " T_K=" << join << " enthalpy_jump_J_mol=" << right - left << '\n';
            }
        }
        for (double t : {600., 700., 900., 1000.}) {
            s.temperature = t;
            const double e = energy(m, s);
            for (double guess : {500., 1500., 6000.}) {
                try {
                    const double found = temperature(m, s.c, e, guess);
                    worst = std::max(worst, std::abs(found - t));
                    std::cout << "JOIN target_K=" << t << " guess_K=" << guess << " found_K=" << found << '\n';
                    State restored = s;
                    restored.temperature = found;
                    require(relative(energy(m, restored), e) < 2e-13, "inversion energy residual");
                } catch (const std::exception& error) {
                    ++errors;
                    std::cout << "JOIN target_K=" << t << " guess_K=" << guess << " error=" << error.what() << '\n';
                }
            }
        }
        std::cout << "METRIC join_roundtrip_K " << worst << '\n';
        std::cout << "METRIC join_inversion_errors " << errors << '\n';
        require(errors == 0 && worst < 2e-8, "interval joins give nonunique roots or prevent convergence");
    });

    suite("18 reference forward rates and thermodynamic equilibrium constants", [&] {
        const auto yaml = YAML::LoadFile((data / "reactions.yaml").string());
        double worst_forward = 0;
        double worst_equilibrium = 0;
        double worst_reverse = 0;
        for (size_t j = 0; j < m.reactions.size(); ++j) {
            const auto ref = yaml["reactions"][j]["reference"];
            const auto k = rate_constants(m, j, ref["temperature_K"].as<double>(), false);
            worst_forward = std::max(worst_forward, std::abs(k.forward / ref["forward_rate_constant"].as<double>() - 1));
            worst_equilibrium = std::max(worst_equilibrium, std::abs(std::exp(k.log_Kc) / ref["equilibrium_constant"].as<double>() - 1));
            worst_reverse = std::max(worst_reverse, std::abs(k.reverse / ref["reverse_rate_constant"].as<double>() - 1));
        }
        std::cout << "METRIC reference_forward_relative " << worst_forward << '\n';
        std::cout << "METRIC reference_equilibrium_relative " << worst_equilibrium << '\n';
        std::cout << "METRIC reference_reverse_relative " << worst_reverse << '\n';
        require(worst_forward < 1e-12, "forward reference constants");
        // Reference Kc and kr differ slightly from this thermo dataset (README section 7.3).
        require(worst_equilibrium < 0.002, "equilibrium reference difference above documented 0.2%");
        require(worst_reverse < 0.002, "reverse reference difference above documented 0.2%");
    });

    suite("source terms and Jacobian preserve atoms and mass", [&] {
        State s = input.initial;
        for (size_t i = 0; i < s.c.size(); ++i) {
            s.c[i] += 0.1 * (i + 1);
        }
        for (double t : {550., 1100., 2000., 3500., 5800.}) {
            s.temperature = t;
            const auto f = rates(m, s, false, true);
            for (const std::string atom : {"H", "O", "N", "mass"}) {
                for (int column = -1; column < int(s.c.size()); ++column) {
                    double sum = 0;
                    double scale = 1;
                    for (size_t i = 0; i < s.c.size(); ++i) {
                        const auto it = m.species[i].atoms.find(atom);
                        const double weight = atom == "mass" ? m.species[i].molar_mass : (it == m.species[i].atoms.end() ? 0 : it->second);
                        const double value = weight * (column < 0 ? f.source[i] : f.jacobian[i][column]);
                        sum += value;
                        scale += std::abs(value);
                    }
                    require(std::abs(sum) / scale < 2e-14, "conservation of " + atom);
                }
            }
            require(f.source.back() == 0, "inert N2 has a source");
        }
    });

    suite("energy constrained Jacobian versus finite differences", [&] {
        double worst = 0;
        for (double t : {550., 1100., 2000., 3500., 5800.}) {
            State s = input.initial;
            s.temperature = t;
            for (size_t i = 0; i < s.c.size(); ++i) {
                s.c[i] += 0.1 * (i + 1);
            }
            worst = std::max(worst, check_jacobian(m, s, false));
        }
        worst = std::max(worst, check_jacobian(m, input.initial, false));
        Mechanism explicit_m = m;
        for (auto& r : explicit_m.reactions) {
            r.reverse = Arrhenius{1000, 0.3, 1200};
            for (size_t i = 0; i < r.efficiencies.size(); ++i) {
                r.efficiencies[i] = 0.2 + i * 0.3;
            }
        }
        State s = input.initial;
        s.temperature = 2000;
        for (double& c : s.c) {
            c += 0.2;
        }
        worst = std::max(worst, check_jacobian(explicit_m, s, true));
        std::cout << "METRIC jacobian_max_column_relative " << worst << '\n';
        require(worst < 2e-5, "Jacobian disagrees with numerical derivatives");
    });

    suite("third body efficiencies, irreversible and zero rates", [&] {
        State s = input.initial;
        s.temperature = 2000;
        for (double& c : s.c) {
            c += 0.2;
        }
        const auto baseline = rates(m, s, false);
        auto changed = m;
        for (auto& r : changed.reactions) {
            for (double& efficiency : r.efficiencies) {
                efficiency *= 3;
            }
        }
        const auto scaled = rates(changed, s, false);
        for (size_t j = 0; j < m.reactions.size(); ++j) {
            const double factor = m.reactions[j].efficiencies.empty() ? 1 : 3;
            require(relative(scaled.forward[j], factor * baseline.forward[j]) < 2e-14, "third-body forward multiplier");
            require(relative(scaled.reverse[j], factor * baseline.reverse[j]) < 2e-14, "third-body reverse multiplier");
        }
        for (auto& r : changed.reactions) {
            r.reversible = false;
        }
        const auto irreversible = rates(changed, s, false, true);
        require(std::all_of(irreversible.reverse.begin(), irreversible.reverse.end(), [](double x) { return x == 0; }), "irreversible reverse rate");
        for (auto& r : changed.reactions) {
            r.forward.A = 0;
        }
        const auto zero = rates(changed, s, false, true);
        require(std::all_of(zero.source.begin(), zero.source.end(), [](double x) { return x == 0; }), "zero kinetics source");
        for (const auto& row : zero.jacobian) {
            require(std::all_of(row.begin(), row.end(), [](double x) { return x == 0; }), "zero kinetics Jacobian");
        }
        require(arrhenius({3, 0.7, 400}, 200) == arrhenius({3, 0.7, 400}, 300) * (200. / 300.), "low-temperature Arrhenius continuation");
    });

    suite("analytic first order reaction and time convergence", [&] {
        const auto simple = simple_mechanism(false);
        const State initial{0, 1100, 0.03, {3, 0}};
        const double e = energy(simple, initial);
        for (double theta : {0.5, 0.6, 1.0}) {
            std::vector<double> errors;
            for (int steps : {10, 20, 40}) {
                State s = initial;
                Settings settings;
                settings.theta = theta;
                settings.rtol = 1e-9;
                settings.atol = 1e-13;
                for (int step = 0; step < steps; ++step) {
                    s = implicit_step(simple, s, 0.1 / steps, e, settings, false);
                }
                const double error = std::abs(s.c[0] - 3 * std::exp(-1.2));
                errors.push_back(error);
                require(relative(s.c[0] + s.c[1], 3) < 1e-13, "analytic reaction mass");
                require(std::abs(s.temperature - initial.temperature) < 1e-8, "identical species changed temperature");
                require(s.c[0] >= 0 && s.c[1] >= 0, "negative analytic concentration");
            }
            const double ratio = errors[1] / errors[2];
            std::cout << "METRIC convergence_ratio_theta_" << theta << ' ' << ratio << '\n';
            require(theta == 0.5 ? (ratio > 3.8 && ratio < 4.2) : (ratio > 1.8 && ratio < 2.2), "wrong time convergence order");
        }
    });

    suite("stationary equilibrium", [&] {
        const auto simple = simple_mechanism(true);
        const State initial{0, 1100, 0.02, {1, 1}};
        const auto f = rates(simple, initial, false, true);
        require(f.source[0] == 0 && f.source[1] == 0, "equilibrium source is nonzero");
        const auto next = implicit_step(simple, initial, 1, energy(simple, initial), Settings{}, false);
        require(next.c == initial.c, "equilibrium moved");
    });

    std::cout << "SUMMARY assertions=" << assertions << " failed_suites=" << failures << '\n';
    return failures ? 1 : 0;
}
