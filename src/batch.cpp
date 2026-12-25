#include "batch.hpp"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;

struct ExperimentResult {
    std::string csv;
    std::string error;
    size_t accepted = 0;
    size_t rejected = 0;
};

static fs::path write_manifest(const fs::path& directory, const Batch& batch,
                               const std::vector<ExperimentResult>& results) {
    const auto path = directory / "manifest.csv";
    const auto temporary = directory / "manifest.csv.part";
    std::ofstream out(temporary);
    out << std::setprecision(17)
        << "experiment_id,status,csv,temperature_K,density_kg_m3,time_end_s,"
           "accepted_steps,rejected_steps,error\n";

    for (size_t i = 0; i < results.size(); ++i) {
        const auto& experiment = batch.experiments[i];
        const auto& result = results[i];
        out << i + 1 << ',' << (result.csv.empty() ? "failed" : "ok") << ',' << result.csv
            << ',' << experiment.initial.temperature << ',' << experiment.initial.density
            << ',' << experiment.end_time << ',';
        if (result.csv.empty()) {
            out << ",,\"";
            for (const char ch : result.error) {
                if (ch == '"') {
                    out << '"';
                }
                out << ch;
            }
            out << '"';
        } else {
            out << result.accepted << ',' << result.rejected << ',';
        }
        out << '\n';
    }

    out.close();
    if (!out) {
        throw std::runtime_error("Не удалось записать список экспериментов: " + path.string());
    }

    fs::rename(temporary, path);
    return path;
}

int run_batch(const fs::path& configuration, const fs::path& output_directory, size_t workers) {
    auto batch = load_batch(configuration);
    std::vector<ExperimentResult> results(batch.experiments.size());
    if (workers == 0) {
        workers = std::max(1U, std::thread::hardware_concurrency());
    }
    workers = std::min(workers, results.size());

    if (!fs::create_directories(output_directory)) {
        throw std::runtime_error("Каталог результатов уже существует: " + output_directory.string());
    }

    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t i = next++; i < results.size(); i = next++) {
            auto& experiment = batch.experiments[i];
            auto& result = results[i];
            const auto filename = "experiment_" + std::to_string(i + 1) + ".csv";
            experiment.csv = output_directory / (filename + ".part");

            try {
                const auto stats = integrate(batch.mechanism, experiment);
                fs::rename(experiment.csv, output_directory / filename);
                result.csv = filename;
                result.accepted = stats.accepted;
                result.rejected = stats.rejected;
            } catch (const std::exception& e) {
                result.error = e.what();
                std::error_code ignored;
                fs::remove(experiment.csv, ignored);
            }
        }
    };

    std::vector<std::future<void>> threads;
    threads.reserve(workers - 1);
    for (size_t i = 1; i < workers; ++i) {
        threads.push_back(std::async(std::launch::async, work));
    }
    work();
    for (auto& thread : threads) {
        thread.get();
    }

    const auto manifest = write_manifest(output_directory, batch, results);
    const auto completed = std::count_if(results.begin(), results.end(),
                                         [](const auto& result) { return !result.csv.empty(); });
    const auto failed = results.size() - static_cast<size_t>(completed);
    std::cout << "Потоков CPU: " << workers
              << "\nЭкспериментов завершено: " << completed
              << ", ошибок: " << failed
              << "\nСписок экспериментов: " << manifest.string() << '\n';
    return failed == 0 ? 0 : 1;
}
