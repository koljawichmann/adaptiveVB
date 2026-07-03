import torch

class FourierBasis:
    """Manages the generation of the Fourier design matrix."""
    def __init__(self, device: torch.device):
        self.device = device

    def compute_design_matrix(self, X: torch.Tensor, truncating_index: int) -> torch.Tensor:
        """
        Evaluates basis functions at X
        
        Args:
            X (Tensor): shape [N, 1] with values in [0, 1].
            truncating_index (int): truncation index (number of basis functions).
        Returns:
            Tensor: design matrix of shape [N, truncating_index].
        """
        N = X.shape[0]
        design_matrix = torch.zeros((N, truncating_index), dtype=torch.float64, device=self.device)
        
        # First column is the constant term
        design_matrix[:, 0] = 1.0
        if truncating_index == 1:
            return design_matrix
            
        # Generate frequency indices k for remaining columns
        j_indices = torch.arange(1, truncating_index, device=self.device)
        k_freqs = torch.div(j_indices + 1, 2, rounding_mode='floor').to(torch.float64)
        
        # Outer product to compute arguments: [N, 1] * [1, J - 1] -> [N, J - 1]
        arguments = 2.0 * torch.pi * X[:, 0].unsqueeze(1) * k_freqs.unsqueeze(0)
        
        # Alternating masks: odd j are cosine, even j are sine
        is_cos = (j_indices % 2 == 1)
        
        # Vectorized evaluation of trig functions
        design_matrix[:, 1:] = torch.where(is_cos, torch.cos(arguments), torch.sin(arguments)) * torch.sqrt(torch.tensor(2.0, dtype=torch.float64))
                
        return design_matrix

class PolynomialDecayPrior:
    """Represents a prior with polynomially decaying eigenvalues."""
    def __init__(self, alpha: float, truncating_index: int, device: torch.device):
        self.alpha = alpha
        self.truncating_index = truncating_index
        self.device = device
        self.basis = FourierBasis(device)
        self._init_eigenvalues()
    
    def _init_eigenvalues(self):
        """eigenvalues are (s_j^alpha)^2 = j^(-1 - 2*alpha)"""
        j_indices = torch.arange(1, self.truncating_index + 1, dtype=torch.float64, device=self.device)
        self.eigenvalues = torch.pow(j_indices, -1.0 - 2.0 * self.alpha)

    def evaluate_diag_Kff(self, X: torch.Tensor) -> torch.Tensor:
        """
        Computes only the diagonal of K_ff using truncating_index components. 
        Optimized to avoid building the full matrix.
        """
        N = X.shape[0]
        diag = torch.ones(N, dtype=torch.float64, device=self.device)
        
        if self.truncating_index == 1:
            return diag
            
        j_indices = torch.arange(1, self.truncating_index, device=self.device)
        k_freqs = torch.div(j_indices + 1, 2, rounding_mode='floor').to(torch.float64)
        
        s_sq = torch.pow(j_indices.to(torch.float64) + 1, -1.0 - 2.0 * self.alpha)
        arguments = 2.0 * torch.pi * X[:, 0].unsqueeze(1) * k_freqs.unsqueeze(0)
        is_cos = (j_indices % 2 == 1)
        
        phi_sq = torch.where(is_cos, torch.cos(arguments)**2, torch.sin(arguments)**2) * 2.0
        diag += torch.sum(phi_sq * s_sq.unsqueeze(0), dim=1)
        
        return diag
    
    def compute_K_ff(self, X: torch.Tensor) -> torch.Tensor:
        """
        Computes the full prior covariance matrix K_ff of size [N, N].
        Scale: O(N^2 * truncating_index) memory and time.
        """
        Phi = self.basis.compute_design_matrix(X, self.truncating_index)
        s_sq = self.eigenvalues[:self.truncating_index]
        Phi_scaled = Phi * s_sq.unsqueeze(0)  # Broadcasts across rows
        
        K_ff = torch.matmul(Phi_scaled, Phi.t())
        return K_ff