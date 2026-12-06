#ifndef DMK_MATERN_HPP
#define DMK_MATERN_HPP

// 2D Matern covariance kernel helpers for DMK_MATERN (see latex/matern_dmk_method.tex).
//
//   C(r) = sigma2 * 2^(1-nu)/Gamma(nu) * (lambda r)^nu K_nu(lambda r),   C(0) = sigma2,
//   Chat(k) = A / xi^(2m),  xi = sqrt(|k|^2 + lambda^2),  m = nu + 1,  A = 4 pi nu sigma2 lambda^(2 nu).
//
// Supported: nu in {1, 2, 3}, i.e. m in {2, 3, 4}.

#include <limits> // before bessel.hpp, which uses std::numeric_limits

#include <dmk/bessel.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace dmk::matern {

// m = nu + 1. Throws unless nu is 1, 2 or 3.
inline int order(double nu) {
    if (nu != 1.0 && nu != 2.0 && nu != 3.0)
        throw std::runtime_error("Matern kernel: unsupported nu = " + std::to_string(nu) + " (need nu in {1, 2, 3})");
    return int(nu) + 1;
}

// A in Chat(k) = A / xi^(2m).
inline double fourier_constant(double nu, double lambda, double sigma2) {
    return 4.0 * M_PI * nu * sigma2 * std::pow(lambda, 2.0 * nu);
}

// C(r), using K_2 = K_0 + (2/z) K_1 and K_3 = K_1 + (4/z) K_2:
//   nu = 1: z K_1(z),   nu = 2: z^2/2 K_2 = z^2/2 K_0 + z K_1,   nu = 3: z^3/8 K_3 = z^3/8 K_1 + z^2/2 K_0 + z K_1.
// Each tends to 1 at z = 0.
inline double kernel(int nu, double lambda, double sigma2, double r) {
    const double z = lambda * r;
    if (z == 0.0)
        return sigma2;
    const double zk1 = z * dmk::bessel::k1(z);
    if (nu == 1)
        return sigma2 * zk1;
    const double z2k0 = 0.5 * z * z * dmk::bessel::k0(z);
    if (nu == 2)
        return sigma2 * (z2k0 + zk1);
    return sigma2 * (0.125 * z * z * zk1 + z2k0 + zk1);
}

// Polynomial fit of the residual R_l = C - W_l on 0 < r < h (latex "Residual R_l"), in x = 2r^2/h^2 - 1:
//   exact_kernel = false: R_l = log(r/h) log_poly(x) + reg_poly(x).
//   exact_kernel = true (fallback for large lambda h): R_l = C(r) - reg_poly(x), reg_poly fits W_l
//   (empty when lambda h >= c, where W_l = 0). Coefficients are in ascending order.
struct ResidualFit {
    double h = 0;
    bool exact_kernel = false;
    std::vector<double> log_poly, reg_poly;
};

} // namespace dmk::matern

#endif
