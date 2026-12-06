#ifndef FOURIER_DATA_HPP
#define FOURIER_DATA_HPP

#include <cmath>
#include <complex>
#include <dmk.h>
#include <dmk/matern.hpp>
#include <dmk/prolate0_fun.hpp>
#include <dmk/types.hpp>
#include <sctl.hpp>
#include <vector>

namespace dmk {

// DMK_MATERN: the window phi_m (m = 2, 3, 4) built from the prolate psi_c with c = pf.c, plus the moments M_2n used
// for the cancellation-free difference-kernel series (latex/matern_dmk_method.tex, Sections 2 and 4).
struct MaternWindow {
    MaternWindow(const Prolate0Fun &pf, int m);

    // phi_m(x) for x >= 0; zero for x > 1.
    double phi(double x) const;
    // Dhat_l(xi)/A for box size h: subtraction formula or the series, whichever is accurate at xi*h.
    double difference_symbol(double xi, double h) const;
    double difference_symbol_subtract(double xi, double h) const;
    double difference_symbol_series(double xi, double h) const;

    int m;
    double c;                          // prolate bandwidth (beta)
    std::vector<double> t, wpsi;       // Gauss-Legendre nodes on [0,1], weights w_j psi(t_j)/int_0^1 psi
    std::vector<double> moments;       // M_2n, n = 0, 1, ...
    std::vector<double> series_coeffs; // a_n = binom(n-1,m-1) M_2n (1-4^-n)/(2n)!, n >= m (index n-m)
    double series_switch;              // use the series when xi*h < series_switch
};

template <typename T>
struct FourierData {
    FourierData() = default;
    FourierData(dmk_ikernel kernel_, int n_dim_, T eps, int n_pw_win, int n_pw_diff, T fparam_, double beta,
                const sctl::Vector<T> &boxsize_, double matern_nu = 0.0, double matern_sigma2 = 1.0);

    T yukawa_windowed_kernel_value_at_zero(int i_level);
    void calc_planewave_coeff_matrices(int i_level, int n_order, int n_pw, sctl::Vector<std::complex<T>> &prox2pw,
                                       sctl::Vector<std::complex<T>> &pw2poly) const;

    // Per-level Yukawa short-range residual coefficients, generated on demand
    // (captured into the residual evaluator at construction; not stored here).
    // reg_poly is the monomial remainder polynomial (3D: the full fit Q; 2D: PB).
    // log_poly is the 2D log-coefficient polynomial PA and is empty in 3D.
    struct LocalCorrectionCoeffs {
        std::vector<double> log_poly;
        std::vector<double> reg_poly;
    };
    LocalCorrectionCoeffs local_correction_coeffs(int i_level, int n_digits);

    // DMK_MATERN (2D): per-level residual fit of R_l = C - W_l, and W_l(0) for the self-correction.
    matern::ResidualFit matern_residual_fit(int i_level, int n_digits) const;
    double matern_windowed_kernel_value_at_zero(int i_level) const;
    double matern_sigma2() const { return matern_sigma2_; }

    T beta() const { return beta_; }

    struct kernel_params {
        T hpw{0};
        T ws{0};
        T rl{0};
    };

    const struct kernel_params &windowed_kernel() const { return windowed_kernel_; }
    const struct kernel_params &difference_kernel(int i_level) const { return difference_kernels_[i_level]; }

    Prolate0Fun prolate0_fun;

  private:
    dmk_ikernel kernel_;
    int n_dim_{0};
    int n_levels_{0};
    T fparam_{0};
    T beta_{0};
    double matern_nu_{0};
    double matern_sigma2_{1};
    // DMK_MATERN: box size of the level-i residual (h_0/2 at the root, whose near field runs one level finer).
    double matern_box_size(int i_level) const {
        return (i_level == 0) ? 0.5 * double(box_sizes_[0]) : double(box_sizes_[i_level]);
    }

    struct kernel_params windowed_kernel_;
    sctl::Vector<struct kernel_params> difference_kernels_;
    sctl::Vector<T> box_sizes_;
};

template <int DIM, typename T>
void calc_planewave_translation_matrix(int nmax, T xmin, int npw, const sctl::Vector<T> &ts,
                                       sctl::Vector<std::complex<T>> &shift_vec);

template <typename Real, int DIM>
void get_windowed_kernel_ft(dmk_ikernel kernel, const double *rpars, Real beta, int npw, Real boxsize, Prolate0Fun &pf,
                            sctl::Vector<Real> &windowed_kernel);
template <typename Real, int DIM>
void get_difference_kernel_ft(bool init, dmk_ikernel kernel, const double *rpars, Real beta, int npw, Real boxsize,
                              Prolate0Fun &pf, sctl::Vector<Real> &windowed_kernel);

// Windowed scalar-kernel FT (Laplace, Yukawa, Sqrt-Laplace; 2D and 3D) in ESP's reciprocal-lattice
// convention, sampled on kappa = sqrt(i)*dk (dk = 2*pi/boxsize). freespace=false: periodic root-box
// symbol (k=0 dropped for the non-screened kernels). freespace=true: the same symbol with its bare
// Green's-function FT truncated at radius rl (Vico-Greengard) and the k=0 mode kept finite.
template <typename Real, int DIM>
void get_periodic_windowed_kernel_ft(dmk_ikernel kernel, const double *rpars, Real beta, int n_pw_periodic,
                                     Real boxsize, Real sigma1, Prolate0Fun &pf, sctl::Vector<Real> &kernel_ft,
                                     bool freespace = false, Real rl = 0);

// Real-space value at r=0 of the windowed log kernel at the given box scale (the log-kernel
// self-interaction constant). Used by the tree's self correction and by ESP.
template <typename Real>
Real calc_log_windowed_kernel_value_at_zero(int dim, const Prolate0Fun &pf, Real beta, Real boxsize);

} // namespace dmk

#endif
