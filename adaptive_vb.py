#%%
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import torch
from prior_polyn_dec_eigenvalues import Prior_polyn_dec_eigenvalues
from vb_approximation import compute_K_uu, compute_K_fu, compute_optimal_parameters, compute_posterior_vb, compute_elbo
from compute_design_matrix_fourier_basis import compute_design_matrix_fourier_basis
from compute_exact_posterior import compute_exact_posterior

#%%
# 1. Setup and Parameters
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(1)

n = 10**3
m = 100
sigma_sq = 1
sigma = np.sqrt(sigma_sq)

# 2. Data Generation (Uniform on [0, 1] and sorted for plotting stability)
X = torch.rand(n, dtype=torch.float64, device=device).view(-1, 1)
X, _ = torch.sort(X, dim=0)

J=500
design_matrix = compute_design_matrix_fourier_basis(X, J+1, device=device)


# True function f_0 via Sobolev truncation
f_0 = torch.sum(torch.stack([
        torch.sin(torch.tensor(j, dtype=torch.float64, device=device))
            / torch.pow(torch.tensor(j, dtype=torch.float64, device=device), 1.01) 
            * design_matrix[:, j] 
            for j in range(1, J+1)
        ]), 
    dim=0)

noise = torch.randn(n, dtype=torch.float64, device=device) * sigma
y = f_0 + noise

# 3. Alpha Grid Space Lambda (step = 1/log(n))
alpha_min = 0.1
alpha_max = 2.0
step = 1.0 / np.log(n)
len_lambda  = int(np.floor((alpha_max - alpha_min) / step)) + 1
alphas = np.linspace(alpha_min, alpha_min + (len_lambda - 1) * step, len_lambda)


# 4. Compute VB for every alpha in Lambda_n
elbo_history = []
all_mu_vb = []
all_std_vb = []

for alpha in alphas:
    model = Prior_polyn_dec_eigenvalues(alpha=alpha, truncating_index=n, device=device)
    
    mu_star, Sigma_star = compute_optimal_parameters(
        X=X, y=y, eigenvalues=model.eigenvalues, design_matrix=design_matrix[:,:m], truncating_index=m, sigma_sq=sigma_sq
    )
    
    current_elbo = compute_elbo(
        X=X, y=y, eigenvalues=model.eigenvalues, mu_star=mu_star, Sigma_star=Sigma_star,
        truncating_index_m=m, sigma_sq=sigma_sq, device=device
    )
    elbo_history.append(current_elbo)
    
    diag_K_ff = model.evaluate_diag_Kff(X, n)
    mu_vb, diag_sigma_vb = compute_posterior_vb(
        X=X, eigenvalues=model.eigenvalues, mu_star=mu_star, Sigma_star=Sigma_star,
        truncating_index_m=m, diag_K_ff=diag_K_ff, design_matrix=design_matrix[:,:m], device=device
    )
    
    all_mu_vb.append(mu_vb.detach().cpu().numpy().flatten())
    all_std_vb.append(torch.sqrt(torch.clamp(diag_sigma_vb, min=1e-10)).detach().cpu().numpy().flatten())

best_idx = np.argmax(elbo_history)
best_alpha = alphas[best_idx]

#%%
# 5. compute exact posterior for some alphas
exact_alphas = {"true": 0.51, "best": best_alpha, "min": alphas[0], "max": alphas[-1]}
exact_results = {}
J_kernel = 500 

for key, alpha_val in exact_alphas.items():
    mu_exact, diag_sigma_exact = compute_exact_posterior(X, y, alpha_val, J_kernel, sigma_sq, device)
    exact_results[key] = {
        "mu": mu_exact,
        "std": np.sqrt(np.clip(diag_sigma_exact, a_min=1e-10, a_max=None))
    }

# Convert to numpy for visualization
X_np = X.cpu().numpy().flatten()
f_0_np = f_0.cpu().numpy().flatten()

# Prepare output directory for server saves
output_dir = "vb_results_plots"
os.makedirs(output_dir, exist_ok=True)

num_plot_points = 1000
sub_idx = np.unique(np.linspace(0, n - 1, num_plot_points, dtype=int))
#%%
# 5. PLOT 1: Single ELBO Profile Curve
fig1, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(alphas, elbo_history, 'o-', color='purple', label='Hierarchical ELBO')
ax1.axvline(best_alpha, color='red', linestyle='--', label=f'Best $\\alpha$ = {best_alpha:.3f}')
ax1.set_title('Model Selection via ELBO($\\alpha$)')
ax1.set_xlabel('Smoothness $\\alpha$')
ax1.set_ylabel('ELBO')
ax1.grid(True)
ax1.legend()
plt.tight_layout()

fig1.savefig(os.path.join(output_dir, f"01_elbo_selection_n_{n:.0e}_m_{m}.png"), dpi=200)
plt.show()


# %%
# 6. PLOT 2: Three Separate Representative Fits (Min, Best, Max)
three_indices = [0, best_idx, len_lambda - 1]
plot_color = 'blue'

for idx in three_indices:
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    
    line_f0 = ax2.plot(X_np, f_0_np, color='black', linewidth=2.5, label='$f_0$')
    
    ax2.plot(X_np[sub_idx], all_mu_vb[idx][sub_idx], color=plot_color, linewidth=2)
    
    ax2.fill_between(X_np[sub_idx], 
                     all_mu_vb[idx][sub_idx] - 1.96 * all_std_vb[idx][sub_idx], 
                     all_mu_vb[idx][sub_idx] + 1.96 * all_std_vb[idx][sub_idx], 
                     color=plot_color, alpha=0.15)
    
    ax2.grid(True)
    
    vb_proxy = mlines.Line2D([], [], color=plot_color, linewidth=2,
                             marker='s', markersize=12,
                             markerfacecolor=(0, 0, 1, 0.15), 
                             markeredgecolor='none')
    
    if idx == best_idx:
        alpha_label = r'\hat{\alpha}^\text{var}_n'
        filename_suffix = "best"
    elif idx == 0:
        alpha_label = r'\alpha'
        filename_suffix = "min"
    else:
        alpha_label = r'\alpha'
        filename_suffix = "max"
        
    legend_labels = ['$f_0$', r'$\tilde{\Pi}_{' + alpha_label + r'}(\cdot|\mathbf{x},\mathbf{y})$']
    legend_handles = [line_f0[0], vb_proxy]
    
    ax2.legend(handles=legend_handles, labels=legend_labels, 
                loc='lower left', bbox_to_anchor=(0.05, 0.05), 
                fontsize='large') 
    
    plt.tight_layout()
    
    filename = f"pol_dec_vb_{filename_suffix}_n_{n:.0e}_m_{m}.png"
    fig2.savefig(os.path.join(output_dir, filename), dpi=200)
    plt.show()
# %%
