// Build (from dmk/build):  make matern_matvec        Run:  ./examples/matern_matvec

#include <dmk.h>
#include <dmk/matern.hpp> // C(r), used only for the spot check in main()

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

// Builds the DMK tree once for a fixed set of points; apply() then computes y = K x for any x.
class MaternMatvec {
  public:
    // points: x0, y0, x1, y1, ... (any bounding box). eps: requested relative accuracy of K x (1e-12 to 1e-2).
    MaternMatvec(const std::vector<double> &points, double nu, double lambda, double sigma2, double eps)
        : n_(points.size() / 2) {
        // DMK needs the points in the unit square [0,1)^2. C depends on r only through lambda*r, so map the points
        // into the unit square and multiply lambda by the same factor L: the matrix K is unchanged.
        double lo[2] = {points[0], points[1]}, hi[2] = {points[0], points[1]};
        for (int i = 0; i < n_; ++i)
            for (int d = 0; d < 2; ++d) {
                lo[d] = std::min(lo[d], points[2 * i + d]);
                hi[d] = std::max(hi[d], points[2 * i + d]);
            }
        const double L = 1.001 * std::max({hi[0] - lo[0], hi[1] - lo[1], 1e-300});
        std::vector<double> scaled(points.size());
        for (int i = 0; i < n_; ++i)
            for (int d = 0; d < 2; ++d)
                scaled[2 * i + d] = (points[2 * i + d] - lo[d]) / L;

        pdmk_params params;
        pdmk_init_default_params(&params);
        params.n_dim = 2;
        params.kernel = DMK_MATERN;
        params.eps = eps;
        params.matern_nu = nu;
        params.fparam = lambda * L;
        params.matern_sigma2 = sigma2;

        const std::vector<double> zeros(n_, 0.0); // the vector x is supplied later, in apply()
        tree_ = pdmk_tree_create(MPI_COMM_WORLD, params, n_, scaled.data(), zeros.data(), nullptr, 0, nullptr);
        if (!tree_)
            throw std::runtime_error(pdmk_last_error_message());
    }

    ~MaternMatvec() { pdmk_tree_destroy(tree_); }
    MaternMatvec(const MaternMatvec &) = delete;
    MaternMatvec &operator=(const MaternMatvec &) = delete;

    // y = K x, with x and y of length n (same order as the points).
    void apply(const double *x, double *y) {
        if (pdmk_tree_update_charges(tree_, x, nullptr) != DMK_SUCCESS || pdmk_tree_eval(tree_, y, nullptr) != DMK_SUCCESS)
            throw std::runtime_error(pdmk_last_error_message());
    }

  private:
    int n_;
    pdmk_tree tree_;
};

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    {
        // 200,000 random points in [0, 10]^2 and a random vector x.
        const int n = 200000;
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        std::vector<double> points(2 * n), x(n), y(n);
        for (auto &p : points)
            p = 10 * U(rng);
        for (auto &v : x)
            v = U(rng) - 0.5;

        const double nu = 2, lambda = 1.5, sigma2 = 1.0, eps = 1e-6;
        MaternMatvec K(points, nu, lambda, sigma2, eps); // build once per point set ...
        K.apply(x.data(), y.data());                    // ... then y = K x as often as needed
    }
    MPI_Finalize();
    return 0;
}
