import torch
from prior import PolynomialDecayPrior

class VariationalBayesModel:
    def __init__(self, prior: PolynomialDecayPrior, m: int, sigma_sq: float, device: torch.device):
        """
        Variational Bayes approximator.
        """
        self.prior = prior
        self.m = m
        self.sigma_sq = sigma_sq
        self.device = device
        
        # State variables cached during fit
        self.N = None
        self.Phi_m = None
        self.mu_star = None
        self.Sigma_star = None

    def fit(self, X: torch.Tensor, y: torch.Tensor):
        """
        Computes the optimal variational parameters mu* and Sigma* for the inducing variables.
        Caches the design matrix Phi_m to avoid redundant computations later.
        """
        self.N = X.shape[0]
        
        # Cache design matrix for inducing variables
        self.Phi_m = self.prior.basis.compute_design_matrix(X, self.m)
        
        s_sq_m = self.prior.eigenvalues[:self.m]
        K_uu_inv = torch.diag(1.0 / s_sq_m)
        
        Sigma_star_inv = K_uu_inv + (1.0 / self.sigma_sq) * torch.matmul(self.Phi_m.t(), self.Phi_m)
        self.Sigma_star = torch.linalg.inv(Sigma_star_inv)
        
        y_col = y.view(-1, 1)
        rhs = (1.0 / self.sigma_sq) * torch.matmul(self.Phi_m.t(), y_col)
        self.mu_star = torch.matmul(self.Sigma_star, rhs).squeeze(-1)

    def compute_elbo(self, y: torch.Tensor) -> float:
        """
        Computes the ELBO efficiently by reusing cached parameters and Phi_m.
        """
        if self.mu_star is None or self.Sigma_star is None:
            raise RuntimeError("Model must be fitted before ELBO can be computed.")
            
        y_col = y.view(-1, 1)
        s_sq_m = self.prior.eigenvalues[:self.m]
        K_uu_inv_diag = 1.0 / s_sq_m
        
        trace_K_inv_Sigma = torch.sum(K_uu_inv_diag * torch.diag(self.Sigma_star))
        mu_K_inv_mu = torch.sum(self.mu_star * K_uu_inv_diag * self.mu_star)
        
        log_det_K_uu = torch.sum(torch.log(s_sq_m))
        log_det_Sigma_star = torch.logdet(self.Sigma_star)
        
        kl = 0.5 * (trace_K_inv_Sigma + mu_K_inv_mu - self.m + log_det_K_uu - log_det_Sigma_star)
        
        predictions = torch.matmul(self.Phi_m, self.mu_star.view(-1, 1))
        rss = torch.sum((y_col - predictions) ** 2)
        
        phi_t_phi = torch.matmul(self.Phi_m.t(), self.Phi_m)
        trace_data_variance = torch.sum(phi_t_phi * self.Sigma_star)
        
        constant_term = -0.5 * self.N * torch.log(2.0 * torch.pi * torch.tensor(self.sigma_sq, device=self.device))
        expected_log_likelihood = constant_term - (1.0 / (2.0 * self.sigma_sq)) * (rss + trace_data_variance)
        
        elbo = expected_log_likelihood - kl
        return elbo.item()

    def predict(self, diag_K_ff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the variational posterior mean and diagonal variance.
        """
        if self.mu_star is None or self.Sigma_star is None:
            raise RuntimeError("Model must be fitted before predicting.")

        mu_vb = torch.matmul(self.Phi_m, self.mu_star.view(-1, 1)).squeeze(-1)
        
        s_sq_m = self.prior.eigenvalues[:self.m]
        K_uu = torch.diag(s_sq_m)
        M = K_uu - self.Sigma_star
        
        Phi_M = torch.matmul(self.Phi_m, M)
        diag_sigma_vb = diag_K_ff - torch.sum(self.Phi_m * Phi_M, dim=1)
        
        return mu_vb, diag_sigma_vb