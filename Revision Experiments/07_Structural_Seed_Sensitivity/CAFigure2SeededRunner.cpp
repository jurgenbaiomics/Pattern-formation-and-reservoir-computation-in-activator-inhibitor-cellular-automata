// Seeded, selected-configuration runner for Figure 2 replication.
// This file deliberately includes the UNMODIFIED historical C++ source.
// Use -DCA_SIGMOID or -DCA_LOG when compiling (C++14 for legacy source).
#if defined(CA_SIGMOID) && !defined(CA_LOG)
  #define main historical_sweep_main
  #include "CASigmoidTuringPStatesCore.cpp"
  #undef main
#elif defined(CA_LOG) && !defined(CA_SIGMOID)
  #define main historical_sweep_main
  #include "CALogTuringPStatesCore.cpp"
  #undef main
#else
  #error "Compile with exactly one of -DCA_SIGMOID or -DCA_LOG."
#endif

#include <vector>
#include <climits>
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <fstream>

int main(int argc, char** argv) {
    // grid steps initial_probability lambda Ra Ri Wa Wi unsigned_seed output_path
    if (argc != 11) {
        std::cerr << "Usage: seeded_runner GRID STEPS PROB LAMBDA Ra Ri Wa Wi SEED OUTFILE\n";
        return 2;
    }
    const long grid_size = std::atol(argv[1]);
    const int steps = std::atoi(argv[2]);
    const float prob = static_cast<float>(std::atof(argv[3]));
    const float lambda = static_cast<float>(std::atof(argv[4]));
    const int ra = std::atoi(argv[5]);
    const int ri = std::atoi(argv[6]);
    const float wa = static_cast<float>(std::atof(argv[7]));
    const float wi = static_cast<float>(std::atof(argv[8]));
    errno = 0;
    char* end = nullptr;
    const unsigned long parsed_seed = std::strtoul(argv[9], &end, 10);
    if (grid_size <= 0 || grid_size > 4096 || steps < 0 ||
        prob < 0 || prob > 1 || ra < 1 || ri < 1 ||
        !end || *end != '\0' || errno || parsed_seed > UINT_MAX) {
        std::cerr << "Invalid argument; no output written.\n";
        return 2;
    }
    const unsigned seed = static_cast<unsigned>(parsed_seed);
    const size_t cells = static_cast<size_t>(grid_size) * static_cast<size_t>(grid_size);
    std::vector<double> state(cells), buffer(cells);

    // The only change to the original simulation procedure is the explicit,
    // recorded seed at the start of each independent realisation.
    std::srand(seed);
    randomGridUniform(state.data(), grid_size, prob);
    for (int t = 0; t < steps; ++t) {
        cellular_automata(state.data(), buffer.data(), ra, ri, wa, wi,
                          lambda, grid_size);
    }
    // Match the original legacy whitespace-delimited output and default
    // stream precision (do NOT silently change quantisation for DPC).
    std::ofstream out(argv[10]);
    if (!out) {
        std::cerr << "Cannot open output: " << argv[10] << "\n";
        return 3;
    }
    for (size_t i = 0; i < cells; ++i) out << state[i] << ' ';
    out << '\n';
    if (!out) {
        std::cerr << "Write failed: " << argv[10] << "\n";
        return 4;
    }
    return 0;
}
