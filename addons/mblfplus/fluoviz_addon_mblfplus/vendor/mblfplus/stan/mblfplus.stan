// MvtBLF+: multivariate Bayesian latent factor model with non-negative components (any number of modes D).
// Report "Bayesian factor models for EEMs: theory", chapter 3 and appendix B.
//
//   log eta_ik        = gamma_k + beta_k' x_i + zeta_ik,      zeta_i ~ N_K(0, Omega),  Omega = diag(s) C diag(s)
//   f_dk              = kappa_dk exp(Bl_d alpha_dk) / int exp(Bl_d alpha_dk),   alpha_dk ~ N(0, a_d^2 I)
//   theta_di | eta_i  ~ N(sum_k eta_ik lambda_dk, diag(1 / tau_d)),             lambda_dk = P_d f_dk
//   y_dim | theta_di  ~ N(mu_dim, sd_d(mu_dim)^2),  mu_di = B_d theta_di           (noise = 1, the default)
//                       sd_d(mu) = (sigma0_d^k + (cv_d |mu|)^k)^(1/k), k = sharp_d: a floor and a proportional noise
//                       joined by a smooth maximum (report "How the noise scales"); theta sampled, see theta_param
//   y_di | theta_di   ~ N(B_di theta_di, psi2_d I)                                (noise = 0; theta integrated out)
//
// Class sizes carry the shrinkage: e^gamma_k | omega_k ~ half-t_nu(0, sqrt(b_size / omega_k)), omega_k the
// cumulative product of the delta of its group (fluorescent classes first, then dark classes, each group with its
// own multiplicative gamma process). Other priors: beta_kl ~ N(0, sigma_beta^2); s_k ~ N+(0, sigma_s^2);
// C ~ LKJ(lkj_eta); a_d ~ logN(amp_loc_d, amp_sd_d); log kappa_dk ~ N(0, kappa_sd^2);
// tau_dj ~ Ga(a_tau_d, b_tau_d); psi2_d ~ Inv-Ga(a_psi_d, b_psi_d) (as in mblf).
//
// The kind of class k in mode d (kind[d, k]) is 0 (absent: f_dk = 0, the fluorescence of a dark class) or 1 (a free
// non-negative function). is_ref[d, k] = 1 marks the mode where the class has unit volume (kappa_dk = 1): mode 1 for a
// fluorescent class, mode 2 for a dark class. Integrals are sums with the quadrature weights w_d (summing to one,
// so "unit volume" is "mean one over the domain" and eta_ik is the mean level of class k over the reference domain).
//
// Every mode has a latent basis Bl_d (M_d x q_d) on its grid and a projection P_d (p_d x M_d) on its data basis;
// ragged sizes are passed in padded arrays (top-left blocks are used). The columns of Bl_d have weighted mean zero,
// so that the normalisation leaves no direction of alpha unidentified.
//
// The coefficients theta are integrated out (report, section "The posterior" of chapter 3): with the Gram summaries
// of mblf (T_di least-squares coefficients, rss_di, G_di with G'G = B_di'B_di), z_di = G_di T_di and
// E_d = psi2_d I + G diag(1/tau_d) G',
//   log p(y_di | eta_i) = -m_di/2 log(2 pi psi2_d) + p_d/2 log psi2_d - rss_di / (2 psi2_d) - 1/2 log|E_d|
//                         - 1/2 (z_di - G Lambda_d eta_i)' E_d^{-1} (z_di - G Lambda_d eta_i).
// Samples of a mode with the same observed pixels share G, hence E and its Cholesky factor: they form a group.
// (This integrated form is the noise = 0 likelihood only.)
//
// Parameterisation: the log-scores and the latent coefficients are centred when centered_scores / centered_alpha
// are 1 (the default: EEMs determine them well), non-centred otherwise (z ~ N(0, I) scaled by the prior).

functions {
  // exp(x) normalised to unit weighted sum (stable for large x)
  vector unit_volume(vector x, vector w) {
    vector[rows(x)] g = exp(x - max(x));
    return g / dot_product(w, g);
  }
}

data {
  // ---- skeleton: Gram summaries of every mode
  int<lower=1> N;                    // samples
  int<lower=1> D;                    // modes
  int<lower=1> K;                    // classes (fluorescent and dark)
  int<lower=0> L;                    // covariates
  matrix[L, N] X;                    // covariates (one column per sample)
  int<lower=1> P;                    // sum of the data basis sizes
  array[D] int<lower=1> p;           // data basis size of every mode
  int<lower=1> p_max;
  matrix[P, N] Z;                    // z_di = G_di T_di, modes stacked (zero where a mode is missing)
  vector<lower=0>[D] sum_rss;        // residual sum of squares of every mode
  array[D] int<lower=0> sum_M;       // number of observed values of every mode
  array[D] int<lower=0> n_present;   // samples that have the mode
  int<lower=1> G;                    // groups: a mode and the samples sharing its Gram factor
  array[G] int<lower=1, upper=D> grp_mode;
  array[G] int<lower=1> grp_n;
  array[G + 1] int<lower=0> grp_start;                   // offsets in grp_samples
  array[grp_start[G + 1]] int<lower=1, upper=N> grp_samples;
  array[G] matrix[p_max, p_max] Gf;  // the Gram factor of every group (top-left p_d x p_d block)

  // ---- non-negative loadings
  array[D] int<lower=1> M;           // grid size of every mode
  array[D] int<lower=1> q;           // latent basis size of every mode
  int<lower=1> M_max;
  int<lower=1> q_max;
  array[D] matrix[M_max, q_max] Bl;  // latent bases
  array[D] matrix[p_max, M_max] Pr;  // projections on the data bases
  array[D] vector[M_max] w;          // quadrature weights (the first M_d sum to one)
  array[D, K] int<lower=0, upper=1> kind;
  array[D, K] int<lower=0, upper=1> is_ref;
  array[K] int<lower=0, upper=1> group_start;   // 1 where a multiplicative gamma process starts
  int<lower=0, upper=1> centered_scores;
  int<lower=0, upper=1> centered_alpha;

  // ---- priors
  vector<lower=0>[D] a_psi;
  vector<lower=0>[D] b_psi;
  vector<lower=0>[D] a_tau;
  vector<lower=0>[D] b_tau;
  real<lower=0> a1;
  real<lower=0> a2;
  real<lower=0> nu;
  real<lower=0> b_size;
  real<lower=0> sigma_beta;
  real<lower=0> sigma_s;
  real<lower=0> lkj_eta;
  vector[D] amp_loc;
  vector<lower=0>[D] amp_sd;
  real<lower=0> kappa_sd;

  // ---- measurement error: noise = 0, constant variance psi2_d (theta integrated out); noise = 1, a floor below
  // a knee and a proportional noise above it, joined by a smooth maximum (theta sampled):
  //   sd_d(mu) = (sigma0_d^k + (cv_d |mu|)^k)^(1/k),  k = sharp_d,  mu = (B_d theta_di)_m the noise-free signal.
  int<lower=0, upper=1> noise;
  // theta_param: 0 non-centred, 1 centred, 2 whitened: theta_di = theta_hat_di + W_di' z_di with W_di lower
  // triangular, fixed constants of the data (the conditional mean and the inverse Cholesky factor of the
  // conditional precision of theta_di at a plug-in of the noise and of tau). The Jacobian is constant.
  int<lower=0, upper=2> theta_param;
  matrix[theta_param == 2 ? P : 0, theta_param == 2 ? N : 0] theta_hat;
  int<lower=0> n_w;                  // N sum_d p_d (p_d + 1) / 2 when whitened, else 0
  vector[n_w] w_packed;              // W_di lower triangles, column by column, mode by mode then sample by sample
  array[D] matrix[M_max, p_max] Bd;  // data bases (noise = 1)
  int<lower=0> n_obs;                // observed values, modes stacked (noise = 1)
  array[D + 1] int<lower=0> obs_start;
  vector[n_obs] y_obs;
  array[n_obs] int<lower=1> obs_idx; // (sample - 1) M_d + pixel, within its mode
  vector[D] floor_loc;               // log sigma0_d ~ N(floor_loc, floor_sd), likewise cv_d and sharp_d
  vector<lower=0>[D] floor_sd;
  vector[D] cv_loc;
  vector<lower=0>[D] cv_sd;
  vector[D] sharp_loc;
  vector<lower=0>[D] sharp_sd;
}

transformed data {
  array[D] int start;                // offset of every mode in the stacked data coefficients
  array[D] int qstart;               // offset of every mode in the stacked latent coefficients
  start[1] = 0;
  qstart[1] = 0;
  for (d in 2:D) {
    start[d] = start[d - 1] + p[d - 1];
    qstart[d] = qstart[d - 1] + q[d - 1];
  }
  int Q = sum(q);
  int Pn = noise == 1 ? P : 0;
  int Dn = noise == 1 ? D : 0;
  int Dc = noise == 1 ? 0 : D;
  int pw = theta_param == 2 ? max(p) : 0;
  array[theta_param == 2 ? D : 0, N] matrix[pw, pw] Wt;   // W_di' (upper triangular), padded with zeros
  if (theta_param == 2) {
    int pos = 0;
    for (d in 1:D)
      for (i in 1:N) {
        Wt[d, i] = rep_matrix(0, pw, pw);
        for (c in 1:p[d])
          for (r in c:p[d]) {
            pos += 1;
            Wt[d, i][c, r] = w_packed[pos];
          }
      }
  }
}

parameters {
  vector<lower=0>[K] size;           // e^gamma: size of every class
  vector<lower=0>[K] delta;          // multiplicative gamma process
  matrix[K, L] beta;                 // covariate effects on the log-scores
  vector<lower=0>[K] s;              // spread of the log-scores
  cholesky_factor_corr[K] L_C;       // correlation between classes
  matrix[K, N] eta_raw;              // log-scores (centred) or their standardised deviations (non-centred)
  vector<lower=0>[D] amp;            // amplitude a_d of the latent processes
  matrix[Q, K] alpha_raw;            // latent coefficients, modes stacked (centred), or standardised
  matrix[D - 1, K] log_kappa;        // size of a class in modes 2..D (used where is_ref = 0)
  vector<lower=0>[P] tau;
  vector<lower=0>[Dc] psi2;          // constant noise variance (noise = 0)
  matrix[Pn, N] theta_raw;           // data coefficients (noise = 1): centred, or standardised deviations
  vector<lower=0>[Dn] sigma0;        // noise floor (noise = 1)
  vector<lower=0>[Dn] cv;            // proportional noise (noise = 1)
  vector<lower=0>[Dn] sharp;         // sharpness of the smooth maximum (noise = 1)
}

transformed parameters {
  vector<lower=0>[K] omega;
  matrix[K, N] log_eta_mean = rep_matrix(log(size), N) + beta * X;
  matrix[K, N] log_eta = centered_scores == 1 ? eta_raw : log_eta_mean + diag_pre_multiply(s, L_C) * eta_raw;
  matrix[Q, K] alpha = alpha_raw;
  matrix[P, K] Lambda = rep_matrix(0, P, K);
  for (k in 1:K) omega[k] = group_start[k] == 1 ? delta[k] : omega[k - 1] * delta[k];
  if (centered_alpha == 0)
    for (d in 1:D) alpha[(qstart[d] + 1):(qstart[d] + q[d])] = amp[d] * alpha_raw[(qstart[d] + 1):(qstart[d] + q[d])];
  for (d in 1:D) {
    matrix[M[d], q[d]] B_d = block(Bl[d], 1, 1, M[d], q[d]);
    matrix[p[d], M[d]] P_d = block(Pr[d], 1, 1, p[d], M[d]);
    vector[M[d]] w_d = head(w[d], M[d]);
    for (k in 1:K) {
      if (kind[d, k] == 1) {
        real kap = is_ref[d, k] == 1 ? 1.0 : exp(log_kappa[d - 1, k]);
        vector[M[d]] f = unit_volume(B_d * segment(col(alpha, k), qstart[d] + 1, q[d]), w_d);
        Lambda[(start[d] + 1):(start[d] + p[d]), k] = kap * (P_d * f);
      }
    }
  }
  matrix[Pn, N] theta = theta_raw;   // noise = 1: the data coefficients of every sample
  if (noise == 1 && theta_param == 2) {
    for (d in 1:D)
      for (i in 1:N)
        theta[(start[d] + 1):(start[d] + p[d]), i] = theta_hat[(start[d] + 1):(start[d] + p[d]), i]
          + block(Wt[d, i], 1, 1, p[d], p[d]) * theta_raw[(start[d] + 1):(start[d] + p[d]), i];
  }
  if (noise == 1 && theta_param == 0) {
    matrix[K, N] eta_t = exp(log_eta);
    for (d in 1:D)
      theta[(start[d] + 1):(start[d] + p[d])] = Lambda[(start[d] + 1):(start[d] + p[d])] * eta_t
        + diag_pre_multiply(inv_sqrt(segment(tau, start[d] + 1, p[d])), theta_raw[(start[d] + 1):(start[d] + p[d])]);
  }
}

model {
  for (k in 1:K) delta[k] ~ gamma(group_start[k] == 1 ? a1 : a2, 1);
  size ~ student_t(nu, 0, sqrt(b_size * inv(omega)));
  to_vector(beta) ~ normal(0, sigma_beta);
  s ~ normal(0, sigma_s);
  L_C ~ lkj_corr_cholesky(lkj_eta);
  if (centered_scores == 1) {
    matrix[K, K] L_Omega = diag_pre_multiply(s, L_C);
    for (i in 1:N) col(eta_raw, i) ~ multi_normal_cholesky(col(log_eta_mean, i), L_Omega);
  } else {
    to_vector(eta_raw) ~ std_normal();
  }
  amp ~ lognormal(amp_loc, amp_sd);
  if (centered_alpha == 1) {
    for (d in 1:D) to_vector(alpha_raw[(qstart[d] + 1):(qstart[d] + q[d])]) ~ normal(0, amp[d]);
  } else {
    to_vector(alpha_raw) ~ std_normal();
  }
  to_vector(log_kappa) ~ normal(0, kappa_sd);

  for (d in 1:D) segment(tau, start[d] + 1, p[d]) ~ gamma(a_tau[d], b_tau[d]);
  if (noise == 0) {
    matrix[K, N] eta = exp(log_eta);
    psi2 ~ inv_gamma(a_psi, b_psi);
    for (d in 1:D)
      target += -0.5 * sum_M[d] * log(psi2[d]) + 0.5 * p[d] * n_present[d] * log(psi2[d]) - 0.5 * sum_rss[d] / psi2[d];
    for (g in 1:G) {
      int d = grp_mode[g];
      matrix[p[d], p[d]] R = block(Gf[g], 1, 1, p[d], p[d]);
      matrix[p[d], p[d]] Lc = cholesky_decompose(symmetrize_from_lower_tri(
        add_diag(tcrossprod(diag_post_multiply(R, inv_sqrt(segment(tau, start[d] + 1, p[d])))), psi2[d])));
      array[grp_n[g]] int ids = grp_samples[(grp_start[g] + 1):(grp_start[g] + grp_n[g])];
      matrix[p[d], grp_n[g]] res = Z[(start[d] + 1):(start[d] + p[d]), ids]
                                   - (R * Lambda[(start[d] + 1):(start[d] + p[d])]) * eta[:, ids];
      target += -grp_n[g] * sum(log(diagonal(Lc))) - 0.5 * sum(square(mdivide_left_tri_low(Lc, res)));
    }
  } else {
    sigma0 ~ lognormal(floor_loc, floor_sd);
    cv ~ lognormal(cv_loc, cv_sd);
    sharp ~ lognormal(sharp_loc, sharp_sd);
    if (theta_param >= 1) {                 // centred and whitened: the prior of theta itself
      matrix[K, N] eta = exp(log_eta);
      for (d in 1:D)
        to_vector(theta[(start[d] + 1):(start[d] + p[d])])
          ~ normal(to_vector(Lambda[(start[d] + 1):(start[d] + p[d])] * eta),
                   to_vector(rep_matrix(inv_sqrt(segment(tau, start[d] + 1, p[d])), N)));
    } else {
      to_vector(theta_raw) ~ std_normal();
    }
    for (d in 1:D) {
      int n = obs_start[d + 1] - obs_start[d];
      if (n > 0) {
        vector[M[d] * N] mu = to_vector(block(Bd[d], 1, 1, M[d], p[d]) * theta[(start[d] + 1):(start[d] + p[d])]);
        vector[n] m_obs = mu[obs_idx[(obs_start[d] + 1):(obs_start[d] + n)]];
        // log |mu| smoothed below a hundredth of the knee sigma0 / cv; the term the smoothing alone adds is taken
        // off (0.01^k = (cv delta / sigma0)^k), so that sd(0) = sigma0
        vector[n] lm = 0.5 * log(square(m_obs) + square(0.01 * sigma0[d] / cv[d]));
        real a = sharp[d] * log(sigma0[d]);
        vector[n] log_sd = (a + log1p(exp(sharp[d] * (log(cv[d]) + lm) - a) - pow(0.01, sharp[d]))) / sharp[d];
        segment(y_obs, obs_start[d] + 1, n) ~ normal(m_obs, exp(log_sd));
      }
    }
  }
}
