// Read-only diagnostic linked against the existing, unchanged chemistry library.
#include "solver.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const auto in = load(argv[1]);
    const auto& m = in.mechanism;
    const double e0 = energy(m, in.initial);
    std::ifstream csv(argv[2]);
    std::string line, last;
    std::getline(csv, line);
    const auto columns = std::count(line.begin(), line.end(), ',');
    size_t rows = 0;
    while (std::getline(csv, line)) {
        if (std::count(line.begin(), line.end(), ',') == columns) { last = line; ++rows; }
    }
    std::vector<double> v;
    std::istringstream parser(last);
    while (std::getline(parser, line, ',')) v.push_back(std::stod(line));
    if (v.size() < 8 + m.species.size()) return 3;
    State old = in.initial;
    old.time = v[0]; old.temperature = v[1]; old.density = v[3];
    for (size_t i = 0; i < old.c.size(); ++i) old.c[i] = v[8+i];
    std::cout << std::setprecision(17);
    std::cout << "rows=" << rows << " last_time_s=" << old.time << " temperature_K=" << old.temperature
              << " relative_energy_residual=" << std::abs(energy(m, old)-e0)/std::max(1.0,std::abs(e0)) << '\n';
    const auto f0 = rates(m, old, in.explicit_reverse).source;
    for (double nl : {1e-3, 1e-5, 1e-7}) {
        for (double dt : {1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13}) {
            auto cfg = in.solver; cfg.nonlinear_tolerance = nl;
            std::cout << "nl=" << nl << " dt_s=" << dt;
            try {
                const auto s = implicit_step(m, old, dt, e0, cfg, in.explicit_reverse);
                const auto f = rates(m, s, in.explicit_reverse).source;
                double norm = 0;
                for (size_t i=0; i<old.c.size(); ++i) {
                    const double residual = s.c[i]-old.c[i]-dt*((1-cfg.theta)*f0[i]+cfg.theta*f[i]);
                    norm = std::max(norm, std::abs(residual)/(cfg.atol+cfg.rtol*std::max(old.c[i],s.c[i])));
                }
                std::cout << " status=success normalized_residual=" << norm << '\n';
            } catch (const std::exception& e) { std::cout << " status=failed reason=" << e.what() << '\n'; }
        }
    }
}
