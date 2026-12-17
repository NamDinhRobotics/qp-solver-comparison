// Native C++ timing harness for the dense QP solvers that have no ready
// Python binding: qpOASES, qpmad and eiquadprog.
//
// It reads the plain-text instances written by export_problems.py, so the
// decimal round-trip preserves the exported double arrays. Hash and compare
// actual files before making cross-host identity claims. The timed region
// excludes constructors and conversion; Python wrapper timing includes setup,
// so a difference across these paths does not isolate binding overhead.
//
// Build: see build_cpp_bench.sh

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <stdexcept>
#include <locale>
#include <vector>

#include <Eigen/Dense>

#include <qpmad/solver.h>
#include <qpOASES.hpp>
#include "eiquadprog/eiquadprog-fast.hpp"

using Clock = std::chrono::steady_clock;
using Eigen::MatrixXd;
using Eigen::VectorXd;

struct Problem {
    std::string name;
    int n = 0, n_eq = 0, n_in = 0;
    MatrixXd P, A, G;
    VectorXd q, b, h;
};

static Problem load(const std::string& path) {
    std::ifstream f(path);
    if (!f) { std::cerr << "cannot open " << path << "\n"; std::exit(1); }
    Problem p;
    p.name = path.substr(path.find_last_of('/') + 1);
    p.name = p.name.substr(0, p.name.find_last_of('.'));
    if (!(f >> p.n >> p.n_eq >> p.n_in) || p.n <= 0 || p.n_eq < 0 || p.n_in < 0) throw std::runtime_error("bad instance dimensions");
    auto rd = [&f](int rows, int cols) {
        MatrixXd M(rows, cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) if(!(f >> M(i,j)) || !std::isfinite(M(i,j))) throw std::runtime_error("invalid instance coefficient");
        return M;
    };
    p.P = rd(p.n, p.n);
    p.q = rd(1, p.n).transpose();
    if (p.n_eq) { p.A = rd(p.n_eq, p.n); p.b = rd(1, p.n_eq).transpose(); }
    p.G = rd(p.n_in, p.n);
    p.h = rd(1, p.n_in).transpose();
    std::string trailing;
    if(f>>trailing)throw std::runtime_error("unexpected trailing instance data");
    return p;
}

#include "native_measurement.inc"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: cpp_bench <reps> <file1.txt> [file2.txt ...]\n";
        return 1;
    }
    try {
    size_t end=0;const int reps = std::stoi(argv[1],&end);
    if(end!=std::string(argv[1]).size() || reps<=0 || reps>1000000)throw std::invalid_argument("reps must be an integer in [1,1000000]");
    native_warmup();
    std::vector<Problem> inputs;
    for(int i=2;i<argc;++i)inputs.push_back(load(argv[i]));
    std::cout.imbue(std::locale::classic());
    std::cout.precision(17);
    std::cout << "[\n";
    bool first = true;
    for (const Problem& p : inputs) {
        std::cerr << "-- " << p.name << " n=" << p.n
                  << " n_eq=" << p.n_eq << " n_in=" << p.n_in << "\n";
        emit(p.name, "qpmad", run_qpmad(p, reps), first);
        emit(p.name, "eiquadprog", run_eiquadprog(p, reps), first);
        for (bool mpc : {false, true}) {
            const std::string name = mpc ? "qpOASES_mpc" : "qpOASES";
            const auto results = run_qpoases(p, reps, mpc);
            emit(p.name, name, results.cold, first);
            emit(p.name, name + "_hotstart", results.hot, first, &results.paired_reset);
        }
    }
    std::cout << "\n]\n";
    return 0;
    } catch(const std::exception& exc) { std::cerr<<"benchmark failed: "<<exc.what()<<"\n";return 2; }
}
