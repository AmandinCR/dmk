// Tests for the 2D DMK_MATERN kernel, nu in {1, 2, 3} (see latex/matern_dmk_method.tex).
//
//   1. Unit checks: C(r), A, the window phi_m, the difference-kernel series and the root windowed kernel.
//   2. Choice of c: phi_m(1) against the target psi_beta0(1)/psi_beta0(0) at the c that DMK uses.
//   3. Full DMK solve against brute-force summation (diagonal included), sweeping nu, lambda*h0, eps.
//
// Usage: test_matern [quick]   ("quick" runs a reduced DMK sweep)

#include <dmk.h>
#include <dmk/fourier_data.hpp>
#include <dmk/legeexps.hpp>
#include <dmk/matern.hpp>
#include <dmk/prolate0_fun.hpp>
#include <dmk/types.hpp>
#include <dmk/util.hpp>

#include <mpi.h>
#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {
int n_checks = 0, n_fail = 0;

void check(bool ok, const std::string &what) {
    ++n_checks;
    if (!ok)
        ++n_fail;
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
}

bool rel_close(double a, double b, double rtol) { return std::abs(a - b) <= rtol * std::abs(b); }

std::string fmt(const char *f, auto... args) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), f, args...);
    return buf;
}

// K_nu(z) = \int_0^inf exp(-z cosh t) cosh(nu t) dt, by the trapezoid rule (spectrally accurate here).
double besselk_integral(int nu, double z) {
    const double dt = 0.005, T = std::acosh(750.0 / z + 1.0);
    double s = 0.5 * std::exp(-z);
    for (double t = dt; t < T; t += dt)
        s += std::exp(-z * std::cosh(t)) * std::cosh(nu * t);
    return s * dt;
}

// --------------------------------------------------------------------------------------------------------------
// 1. Unit checks
// --------------------------------------------------------------------------------------------------------------
void unit_checks() {
    std::printf("\n== Unit checks ==\n");

    // C(r) against sigma2 2^(1-nu)/Gamma(nu) z^nu K_nu(z) with K_nu from its integral representation.
    for (int nu : {1, 2, 3}) {
        double err = 0;
        for (double z : {1e-3, 0.1, 1.0, 5.0, 20.0}) {
            const double ref = 1.7 * std::pow(2.0, 1 - nu) / std::tgamma(nu) * std::pow(z, nu) * besselk_integral(nu, z);
            err = std::max(err, std::abs(dmk::matern::kernel(nu, 2.0, 1.7, z / 2.0) - ref) / ref);
        }
        check(err < 1e-12, fmt("nu=%d: C(r) matches the K_nu integral (max rel err %.1e)", nu, err));
    }
    check(dmk::matern::kernel(3, 2.0, 1.7, 0.0) == 1.7, "C(0) = sigma2");

    // A: Chat(0) = A / lambda^2m must equal 2 pi \int_0^inf C(r) r dr.
    for (int nu : {1, 2, 3}) {
        const double lambda = 2.5, sigma2 = 1.3, R = 60 / lambda;
        std::vector<double> breaks;
        for (int e = -8; e <= 0; ++e)
            breaks.push_back(std::pow(10.0, e) * R / 60);
        for (int i = 2; i <= 60; ++i)
            breaks.push_back(i * R / 60);
        double integral = 0;
        std::vector<double> x(32), w(32);
        dmk::legerts(1, 32, x.data(), w.data());
        double a = 0;
        for (double b : breaks) {
            for (int j = 0; j < 32; ++j) {
                const double r = a + 0.5 * (x[j] + 1) * (b - a);
                integral += 0.5 * (b - a) * w[j] * dmk::matern::kernel(nu, lambda, sigma2, r) * r;
            }
            a = b;
        }
        const double A = dmk::matern::fourier_constant(nu, lambda, sigma2);
        const double chat0 = A / std::pow(lambda, 2 * (nu + 1));
        check(rel_close(chat0, 2 * M_PI * integral, 1e-12),
              fmt("nu=%d: A/lambda^2m = %.12e matches 2 pi int C r dr (A/sigma2 = %g lambda^%d)", nu, chat0,
                  A / sigma2 / std::pow(lambda, 2 * nu), 2 * nu));
    }

    // Window phi_m at c = 30.
    dmk::Prolate0Fun pf(30.0, 10000);
    const double psi0 = pf.eval_val(0.0);
    check(rel_close(pf.eval_val(1.0) / psi0, 1.8014e-12, 1e-3),
          fmt("psi_c(1)/psi_c(0) = %.5e at c = 30 (ref 1.8014e-12)", pf.eval_val(1.0) / psi0));

    dmk::MaternWindow w2(pf, 2), w3(pf, 3), w4(pf, 4);
    const double Mref[4] = {3.2493e-2, 3.0614e-3, 4.6468e-4, 9.5460e-5};
    for (int n = 1; n <= 4; ++n)
        check(rel_close(w2.moments[n], Mref[n - 1], 2e-4),
              fmt("M_%d = %.5e (ref %.4e)", 2 * n, w2.moments[n], Mref[n - 1]));
    check(rel_close(w2.moments[1], pf.intvals(30.0)[2], 1e-12), "M_2 matches prolate_intvals");

    // phi_m (eigen-relation form) against the derivative formulas, with psi, psi' from prol0eva and psi'', psi'''
    // from the differentiated Legendre series of psi (accurate to ~1e-10 at c = 30).
    {
        const int iw = int(pf.workarray[0]), nterms = int(pf.workarray[4]);
        std::vector<double> a0(pf.workarray.begin() + (iw - 1), pf.workarray.begin() + (iw - 1) + (nterms - 1));
        auto deriv = [](const std::vector<double> &a) { // Legendre coefficients of f'
            const int N = int(a.size()) - 1;
            std::vector<double> b(N + 2, 0.0);
            for (int n = N; n >= 1; --n)
                b[n - 1] = (2 * n - 1) * (a[n] + b[n + 1] / (2 * n + 3));
            b.resize(N);
            return b;
        };
        const auto a1 = deriv(a0), a2 = deriv(a1);
        double err[5] = {0, 0, 0, 0, 0};
        for (double x = 0; x <= 1.0; x += 0.01) {
            double p0, p1, dum, p2, p3;
            dmk::legeFDER(x, p0, p1, a0.data(), int(a0.size()) - 1);
            dmk::legeFDER(x, dum, p2, a1.data(), int(a1.size()) - 1);
            dmk::legeFDER(x, dum, p3, a2.data(), int(a2.size()) - 1);
            const auto [psi, dpsi] = pf.eval_val_derivative(x);
            err[2] = std::max(err[2], std::abs(w2.phi(x) - (psi - 0.5 * x * dpsi) / psi0));
            err[3] = std::max(err[3], std::abs(w3.phi(x) - (p0 - 5. / 8 * x * p1 + 1. / 8 * x * x * p2) / psi0));
            err[4] = std::max(err[4], std::abs(w4.phi(x) - (p0 - 11. / 16 * x * p1 + 3. / 16 * x * x * p2 -
                                                             1. / 48 * x * x * x * p3) /
                                                                psi0));
        }
        check(err[2] < 1e-13 && err[3] < 1e-11 && err[4] < 1e-9,
              fmt("phi_m matches the derivative formulas on [0,1] (max abs diff m=2,3,4: %.0e %.0e %.0e)", err[2],
                  err[3], err[4]));
    }

    check(std::abs(w2.phi(0) - 1) < 1e-14 && std::abs(w3.phi(0) - 1) < 1e-14 && std::abs(w4.phi(0) - 1) < 1e-14,
          "phi_m(0) = 1");
    check(rel_close(w2.phi(1.0), 3.9e-10, 0.05), fmt("phi_2(1) = %.3e (ref ~3.9e-10)", w2.phi(1.0)));
    std::printf("         phi_3(1) = %.3e, phi_4(1) = %.3e\n", w3.phi(1.0), w4.phi(1.0));

    // 1 - phi_m(x) = O(x^2m): compare with the leading series term M_2m (cx)^2m / (2m)! at small x.
    for (auto *w : {&w2, &w3, &w4}) {
        const int m = w->m;
        const double x = 0.02;
        double fact = 1;
        for (int i = 1; i <= 2 * m; ++i)
            fact *= i;
        const double lead = std::pow(30.0 * x, 2 * m) * w->moments[m] / fact;
        const double one_minus_phi = 1 - w->phi(x);
        check(std::abs(one_minus_phi - lead) < 0.05 * lead + 1e-15,
              fmt("m=%d: 1-phi(0.02) = %.4e ~ leading term %.4e", m, one_minus_phi, lead));
    }

    // Difference-kernel series.
    check(rel_close(w2.difference_symbol_series(5.0, 1.0), 9.18508376293e-5, 1e-9),
          fmt("Dhat series (A=h=1, m=2, xi=5) = %.11e (ref 9.18508376293e-5)", w2.difference_symbol_series(5.0, 1.0)));
    for (auto *w : {&w2, &w3, &w4}) {
        const double D0 = w->difference_symbol_series(0.0, 1.0), xs = w->series_switch;
        const double diff = std::abs(w->difference_symbol_series(xs, 1.0) - w->difference_symbol_subtract(xs, 1.0));
        check(diff < 1e-13 * D0, fmt("m=%d: series and subtraction agree at the switch xi*h = %.2f (%.0e of Dhat(0))",
                                     w->m, xs, diff / D0));
    }

    // Root windowed kernel. At lambda*L = 42 the truncation of C at L = 2 sqrt(2) h0 is below 1e-14, so the stored
    // values must equal ws/(2 pi) phi_m(xi h0/c) A/xi^2m.
    for (int nu : {1, 2, 3}) {
        const int npw = 59;
        const double beta = 30.0, h0 = 1.0, lambda = 15.0, sigma2 = 1.7;
        const double kp[3] = {lambda, double(nu), sigma2};
        sctl::Vector<double> ft;
        dmk::get_windowed_kernel_ft<double, 2>(DMK_MATERN, kp, beta, npw, h0, pf, ft);
        const dmk::MaternWindow win(pf, nu + 1);
        const double hpw = 1.0 / h0, ws = hpw * hpw / (2 * M_PI);
        const double A = dmk::matern::fourier_constant(nu, lambda, sigma2);
        double max_err = 0, max_val = 0;
        for (int i = 0; i < ft.Dim(); ++i) {
            const double k = std::sqrt(double(i)) * hpw, xi = std::sqrt(k * k + lambda * lambda);
            const double ref = ws / (2 * M_PI) * win.phi(xi * h0 / beta) * A / std::pow(xi, 2 * (nu + 1));
            max_err = std::max(max_err, std::abs(ft[i] - ref));
            max_val = std::max(max_val, std::abs(ref));
        }
        check(max_err < 1e-12 * max_val,
              fmt("nu=%d: root windowed kernel matches phi_m A/xi^2m (rel err %.1e)", nu, max_err / max_val));
    }
}

// --------------------------------------------------------------------------------------------------------------
// 2. Choice of c
// --------------------------------------------------------------------------------------------------------------
void bandwidth_checks() {
    std::printf("\n== Choice of c: phi_m(1) <= psi_beta0(1)/psi_beta0(0), unless c hits its cap ==\n");
    std::printf("  %-6s %-3s %-7s %-7s %-10s %-10s\n", "eps", "nu", "beta0", "c", "phi_m(1)", "target");
    const double beta_max = (dmk::max_proxy_order + 3.26) / 1.43;
    for (double eps : {1e-3, 1e-6, 1e-9, 1e-12}) {
        for (int nu : {1, 2, 3}) {
            pdmk_params p;
            p.eps = eps;
            p.n_dim = 2;
            p.kernel = DMK_MATERN;
            p.matern_nu = nu;
            const double c = dmk::util::calc_bandlimiting(p);
            const double beta0 = 2.664 * std::log10(1 / eps) + 0.306;
            const dmk::Prolate0Fun pf0(beta0, 10000);
            const double target = pf0.eval_val(1.0) / pf0.eval_val(0.0);
            const double phi1 = dmk::MaternWindow(dmk::Prolate0Fun(c, 10000), nu + 1).phi(1.0);
            const bool capped = c + 0.25 > beta_max;
            std::printf("  %-6.0e %-3d %-7.2f %-7.2f %-10.1e %-10.1e %s\n", eps, nu, beta0, c, phi1, target,
                        capped ? "(capped)" : "");
            ++n_checks;
            if (!(phi1 <= target || capped))
                ++n_fail;
        }
    }
}

// --------------------------------------------------------------------------------------------------------------
// 3. Full DMK solve vs brute force
// --------------------------------------------------------------------------------------------------------------
template <typename Real>
double rel_l2(const std::vector<Real> &a, const std::vector<double> &ref) {
    double e2 = 0, r2 = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        e2 += (double(a[i]) - ref[i]) * (double(a[i]) - ref[i]);
        r2 += ref[i] * ref[i];
    }
    return std::sqrt(e2 / r2);
}

// u_i = sum_j C(|x_i - y_j|) q_j in double precision, coincident points included (C(0) = sigma2).
std::vector<double> brute_force(int nu, double lambda, double sigma2, const std::vector<double> &r_src,
                                const std::vector<double> &q, const std::vector<double> &r_trg) {
    const int n_src = q.size(), n_trg = r_trg.size() / 2;
    std::vector<double> u(n_trg);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < n_trg; ++t) {
        double s = 0;
        for (int j = 0; j < n_src; ++j)
            s += dmk::matern::kernel(nu, lambda, sigma2,
                                     std::hypot(r_trg[2 * t] - r_src[2 * j], r_trg[2 * t + 1] - r_src[2 * j + 1])) *
                 q[j];
        u[t] = s;
    }
    return u;
}

template <typename Real>
std::pair<double, double> dmk_vs_direct(int nu, double lambda, double sigma2, double eps, int n_src, int n_trg,
                                        int n_per_leaf, bool clustered, double &t_dmk) {
    std::mt19937_64 eng(1236 + int(10 * nu));
    std::uniform_real_distribution<double> U(0, 1);
    std::normal_distribution<double> G(0, 1);
    std::vector<Real> r_src(2 * n_src), r_trg(2 * n_trg), q(n_src);
    for (int i = 0; i < n_src; ++i) {
        for (int d = 0; d < 2; ++d) {
            double x = U(eng);
            if (clustered && i % 2) { // half the points in a tight Gaussian blob, to force an adaptive tree
                do
                    x = 0.3 + 0.03 * G(eng);
                while (x <= 0 || x >= 1);
            }
            r_src[i * 2 + d] = x;
        }
        q[i] = U(eng) - 0.5;
    }
    for (auto &x : r_trg)
        x = U(eng);

    pdmk_params params;
    params.n_dim = 2;
    params.eps = eps;
    params.kernel = DMK_MATERN;
    params.fparam = lambda;
    params.matern_nu = nu;
    params.matern_sigma2 = sigma2;
    params.n_per_leaf = n_per_leaf;
    params.log_level = DMK_LOG_OFF;

    std::vector<Real> pot_src(n_src), pot_trg(n_trg);
    const auto t0 = std::chrono::steady_clock::now();
    dmk_error rc;
    if constexpr (std::is_same_v<Real, double>)
        rc = pdmk(MPI_COMM_WORLD, params, n_src, r_src.data(), q.data(), nullptr, n_trg, r_trg.data(), pot_src.data(),
                  pot_trg.data());
    else
        rc = pdmkf(MPI_COMM_WORLD, params, n_src, r_src.data(), q.data(), nullptr, n_trg, r_trg.data(),
                   pot_src.data(), pot_trg.data());
    t_dmk = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (rc != DMK_SUCCESS) {
        std::printf("pdmk failed: %s\n", pdmk_last_error_message());
        return {1e300, 1e300};
    }

    const std::vector<double> rs(r_src.begin(), r_src.end()), rt(r_trg.begin(), r_trg.end()), qd(q.begin(), q.end());
    return {rel_l2(pot_src, brute_force(nu, lambda, sigma2, rs, qd, rs)),
            rel_l2(pot_trg, brute_force(nu, lambda, sigma2, rs, qd, rt))};
}

void dmk_sweep(bool quick) {
    std::printf("\n== DMK vs brute force (relative L2 error; sources include the diagonal) ==\n");
    std::printf("  %-3s %-8s %-6s %-9s %-10s %-10s %-8s\n", "nu", "lam*h0", "eps", "points", "err_src", "err_trg",
                "t_dmk");
    const std::vector<double> lambdas = quick ? std::vector<double>{10, 0.1} : std::vector<double>{100, 10, 1, 0.1, 0.01};
    const std::vector<double> epss = quick ? std::vector<double>{1e-6} : std::vector<double>{1e-3, 1e-6, 1e-9, 1e-12};
    for (int nu : {1, 2, 3})
        for (double eps : epss)
            for (double lambda : lambdas)
                for (bool clustered : {false, true}) {
                    if (quick && clustered)
                        continue;
                    double t;
                    auto [es, et] = dmk_vs_direct<double>(nu, lambda, 2.5, eps, 20000, 500, 40, clustered, t);
                    const bool ok = es < 10 * eps && et < 10 * eps; // within a small factor of eps
                    ++n_checks;
                    if (!ok)
                        ++n_fail;
                    std::printf("  %-3d %-8g %-6.0e %-9s %-10.2e %-10.2e %-8.2f %s\n", nu, lambda, eps,
                                clustered ? "cluster" : "uniform", es, et, t, ok ? "ok" : "FAIL");
                    std::fflush(stdout);
                }

    std::printf("\n  single precision (eps = 1e-4):\n");
    for (int nu : {1, 2, 3}) {
        double t;
        auto [es, et] = dmk_vs_direct<float>(nu, 1.0, 1.0, 1e-4, 20000, 500, 40, false, t);
        const bool ok = es < 1e-3 && et < 1e-3;
        ++n_checks;
        if (!ok)
            ++n_fail;
        std::printf("  %-3d %-8g %-6.0e %-9s %-10.2e %-10.2e %-8.2f %s\n", nu, 1.0, 1e-4, "uniform", es, et, t,
                    ok ? "ok" : "FAIL");
    }
}
} // namespace

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    const bool quick = argc > 1 && std::string(argv[1]) == "quick";
    unit_checks();
    bandwidth_checks();
    dmk_sweep(quick);
    std::printf("\n%d/%d checks passed\n", n_checks - n_fail, n_checks);
    MPI_Finalize();
    return n_fail ? 1 : 0;
}
