import torch
import numpy as np
from prior import PolynomialDecayPrior

class ExactPosteriorModel:
    def __init__(self, prior: PolynomialDecayPrior, sigma_sq: float, device: torch.device):
        self.prior = prior
        self.sigma_sq = sigma_sq
        self.device = device
        
    def fit_predict(self, X: torch.Tensor, y: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the exact posterior mean and diagonal variance.
        """
        n = X.shape[0]
        
        # compute full n x n prior covariance matrix
        K_ff = self.prior.compute_K_ff(X)
        
        # add noise variance to the diagonal: A = K_ff + sigma_sq * I
        A = K_ff.clone()
        diag_idx = torch.arange(n, device=self.device)
        A[diag_idx, diag_idx] += self.sigma_sq
        
        # Cholesky decomposition: A = L * L^T
        L = torch.linalg.cholesky(A)
        
        # Exact mean: mu = K_ff * (K_ff + sigma_sq * I)^-1 * y
        beta = torch.cholesky_solve(y.view(-1, 1), L)
        mu_exact = torch.matmul(K_ff, beta).squeeze(-1)
        
        # Exact diagonal variance: diag(K_ff - K_ff * A^-1 * K_ff)
        W = torch.cholesky_solve(K_ff, L)
        diag_reduction = torch.sum(K_ff * W, dim=1)
        diag_sigma_exact = torch.diagonal(K_ff) - diag_reduction
        
        return mu_exact.detach().cpu().numpy(), diag_sigma_exact.detach().cpu().numpy()