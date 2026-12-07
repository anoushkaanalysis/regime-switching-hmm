# fit_hmm

Fits a K-state Gaussian hidden Markov model to a return series and gives back the regime probabilities, ordered from calmest to most volatile. It is the regime-identification step for the Bates scenario generator: the smoothed probabilities are the weights the calibrator uses to estimate each regime's parameters, and the transition matrix is the one the simulator uses to generate regime paths.

## Model

A hidden state s_t ∈ {1,…,K} follows a Markov chain with transition matrix P, where P_ij = Pr(s_{t+1} = j | s_t = i). Given the state, the observation is Gaussian:

$$y_t \mid s_t = k \;\sim\; \mathcal N(\mu_k, \sigma_k^2)$$

So each regime has its own mean and volatility, and regimes are persistent because P is diagonal-heavy. In practice the states separate mainly on volatility, which is why they are sorted by σ at the end.

## Estimation

Parameters (P, μ, σ) are fitted by EM (Baum–Welch). Each iteration runs a forward pass, a backward pass, and a re-estimation.

**Forward (filtering).** With b_t the predicted state distribution before seeing y_t (b_1 uniform):

$$f_t(k) \propto b_t(k)\,\varphi(y_t;\mu_k,\sigma_k), \qquad b_{t+1} = P^\top f_t$$

The normalising constants give the log-likelihood, ℓ = Σ_t log Σ_k b_t(k) φ(y_t; μ_k, σ_k). Everything is done in scaled form, subtracting the max log-density before exponentiating, so long series don't underflow.

**Backward (smoothing).** The smoothed probabilities γ_t(k) = Pr(s_t = k | y_{1:T}) use the whole sample, and are computed backwards from γ_T = f_T:

$$\gamma_t(i) \propto f_t(i)\sum_j P_{ij}\,\frac{\gamma_{t+1}(j)}{b_{t+1}(j)}$$

**Re-estimation.** The expected transition counts are

$$\xi_t(i,j) = f_t(i)\,P_{ij}\,\frac{\gamma_{t+1}(j)}{b_{t+1}(j)}$$

and the updates are

$$P_{ij} = \frac{\sum_t \xi_t(i,j)}{\sum_t\sum_{j'} \xi_t(i,j')}, \qquad \mu_k = \frac{\sum_t \gamma_t(k)\,y_t}{\sum_t \gamma_t(k)}, \qquad \sigma_k^2 = \frac{\sum_t \gamma_t(k)(y_t-\mu_k)^2}{\sum_t \gamma_t(k)}$$

Iteration stops when the log-likelihood improves by less than `tol`.

## Practical safeguards

EM for mixtures and HMMs has many local optima, so the fit is restarted from `starts` random initialisations and the highest-likelihood run is kept. Initial transition matrices are 0.9 on the diagonal blended with a random Dirichlet draw, which starts the chain persistent rather than at a degenerate identity.

Variances are floored at 5% of the sample variance. Without this, a state can collapse onto a handful of points and σ → 0, sending the likelihood to infinity, which is the standard degeneracy of Gaussian mixture likelihoods.

States are relabelled by ascending σ, so regime 0 is always the calmest and regime K−1 the most volatile. Without this the labels are arbitrary between runs, and everything downstream that indexes regimes by position would silently change meaning.

## Output

| | |
|---|---|
| `P` | K×K transition matrix, reordered by volatility |
| `mu`, `sd` | per-regime mean and standard deviation, per observation period (not annualised) |
| `g` | T×K smoothed probabilities γ, which use the full sample |
| `f` | T×K filtered probabilities, which use only data up to t |
| `ll` | log-likelihood including the −½T·log 2π constant |

Use `g` to calibrate parameters, since it is the best estimate of the regime at each past date. Use `f` for anything that has to be causal, such as backtesting a signal, because `g` looks ahead.

The stationary distribution π solves πP = π. It tells you how much time the model spends in each regime and is what the Bates drift rescaling uses.

## Caveats

The Gaussian emission means the model finds regimes in volatility and level but doesn't capture fat tails within a regime. That is handled downstream by the jumps and the t-copula. A single series is fitted, so for a multi-asset portfolio you typically fit it on a market or composite return. K is chosen by you; compare log-likelihoods across K with a penalty (BIC) rather than picking the largest. Regime labels describe the data, and a "crisis" state can easily just be the last few high-vol weeks.
