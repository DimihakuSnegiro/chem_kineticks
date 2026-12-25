#include "batch.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <string_view>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

static int usage() {
    std::cerr << "Использование: chemar [каталог_данных]\n"
              << "               chemar --batch <пакет.yaml> <каталог_вывода> [потоки]\n";
    return 2;
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif

    try {
        if (argc > 1 && std::string_view(argv[1]) == "--batch") {
            if (argc < 4 || argc > 5) {
                return usage();
            }

            size_t workers = 0;
            if (argc == 5) {
                const std::string_view arg = argv[4];
                const auto end = arg.data() + arg.size();
                const auto parsed = std::from_chars(arg.data(), end, workers);
                if (parsed.ec != std::errc{} || parsed.ptr != end || workers == 0) {
                    std::cerr << "Число потоков должно быть положительным целым числом\n";
                    return 2;
                }
            }
            return run_batch(argv[2], argv[3], workers);
        }

        if (argc > 2) {
            return usage();
        }

        std::filesystem::path directory = "data";

        if (argc == 2) {
            directory = argv[1];
        }

        const auto input = load(directory);
        const auto result = integrate(input);

        std::cout << std::setprecision(12)
                  << "CSV: " << input.experiment.csv.string()
                  << "\nПринято шагов: " << result.accepted
                  << ", отклонено: " << result.rejected
                  << "\nКонечное время [с]: " << result.final.time
                  << "\nКонечная температура [К]: " << result.final.temperature
                  << "\nКонечное давление [Па]: " << pressure(result.final)
                  << "\nМаксимальные относительные ошибки массы / энергии / числа атомов: " << result.max_mass_error
                  << " / " << result.max_energy_error
                  << " / " << result.max_atom_error << '\n';
    } catch (const std::exception& e) {
        std::cerr << "CHEMAR: " << e.what() << '\n';
        return 1;
    }
}
