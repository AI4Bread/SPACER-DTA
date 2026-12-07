import math
import torch
import torch.nn as nn
import torch.nn.functional as F
EPS = 1e-12

class ChebnetII_prop(nn.Module):

    def __init__(self, K: int=10):
        super().__init__()
        self.K = int(K)
        self.beta_a_h = nn.Parameter(torch.tensor(0.0))
        self.beta_b_h = nn.Parameter(torch.tensor(2.0))
        self.beta_a_l = nn.Parameter(torch.tensor(2.0))
        self.beta_b_l = nn.Parameter(torch.tensor(2.0))
        self._cache_adj = False
        self.register_buffer('_cached_A_hat_indices', None, persistent=False)
        self.register_buffer('_cached_A_hat_values', None, persistent=False)
        self._cached_size = None

    def reset_parameters(self):
        with torch.no_grad():
            self.beta_a_h.fill_(0.0)
            self.beta_b_h.fill_(2.0)
            self.beta_a_l.fill_(2.0)
            self.beta_b_l.fill_(2.0)
        self._cached_A_hat_indices = None
        self._cached_A_hat_values = None
        self._cached_size = None

    @staticmethod
    def _build_norm_adj(edge_index: torch.Tensor, num_nodes: int, device=None):
        if device is None:
            device = edge_index.device
        row, col = (edge_index[0], edge_index[1])
        edge_index_sym = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        self_loops = torch.arange(num_nodes, device=device).unsqueeze(0).repeat(2, 1)
        edge_index_with_self = torch.cat([edge_index_sym, self_loops], dim=1)
        edge_index_unique = torch.unique(edge_index_with_self, dim=1)
        values = torch.ones(edge_index_unique.size(1), device=device)
        A = torch.sparse_coo_tensor(edge_index_unique, values, size=(num_nodes, num_nodes), device=device).coalesce()
        deg = torch.sparse.sum(A, dim=1).to_dense().clamp(min=EPS)
        deg_inv_sqrt = deg.pow(-0.5)
        r, c = A.indices()
        v = A.values() * deg_inv_sqrt[r] * deg_inv_sqrt[c]
        A_hat = torch.sparse_coo_tensor(A.indices(), v, size=A.size(), device=device).coalesce()
        return A_hat

    @staticmethod
    def _cheb_T_list(A_hat: torch.Tensor, X: torch.Tensor, K: int):
        T = [X]
        if K == 0:
            return T
        T1 = torch.sparse.mm(A_hat, X)
        T.append(T1)
        for _ in range(2, K + 1):
            Tk = 2.0 * torch.sparse.mm(A_hat, T[-1]) - T[-2]
            T.append(Tk)
        return T

    @staticmethod
    def _cosine_param_gamma(K: int, highpass: bool, beta_a: torch.Tensor, beta_b: torch.Tensor, device):
        j = torch.arange(0, K + 1, device=device, dtype=torch.float32)
        base = 1.0 + torch.cos(math.pi * (1.0 + j / K))
        if highpass:
            gamma = F.relu(beta_a) + 0.5 * F.relu(beta_b) * base
        else:
            gamma = F.relu(beta_a) - 0.5 * F.relu(beta_b) * base
        return gamma

    @staticmethod
    def _cheb_interpolate_weights(K: int, gamma: torch.Tensor):
        device = gamma.device
        j = torch.arange(0, K + 1, device=device, dtype=torch.float32)
        theta = (j + 0.5) * math.pi / (K + 1)
        k = torch.arange(0, K + 1, device=device, dtype=torch.float32).unsqueeze(1)
        cos_kj = torch.cos(k * theta)
        w = 2.0 / (K + 1) * (cos_kj @ gamma)
        return w

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor=None, highpass: bool=True) -> torch.Tensor:
        x = x.float()
        device = x.device
        N = x.size(0)
        if highpass:
            beta_a, beta_b = (self.beta_a_h, self.beta_b_h)
        else:
            beta_a, beta_b = (self.beta_a_l, self.beta_b_l)
        if edge_weight is not None:
            if edge_weight.device != device:
                edge_weight = edge_weight.to(device)
            if edge_index.device != device:
                edge_index = edge_index.to(device)
            A_hat = torch.sparse_coo_tensor(edge_index, edge_weight, size=(N, N), device=device).coalesce()
        else:
            if edge_index.device != device:
                edge_index = edge_index.to(device)
            A_hat = self._build_norm_adj(edge_index, num_nodes=N, device=device)
            if self._cache_adj:
                self._cached_A_hat_indices = A_hat.indices().detach()
                self._cached_A_hat_values = A_hat.values().detach()
                self._cached_size = A_hat.size()
        T_list = self._cheb_T_list(A_hat, x, self.K)
        gamma = self._cosine_param_gamma(self.K, highpass, beta_a, beta_b, device)
        w = self._cheb_interpolate_weights(self.K, gamma)
        y = 0.0
        for Tk, wk in zip(T_list, w):
            y = y + wk * Tk
        return y

    def enable_cache(self):
        self._cache_adj = True

    def disable_cache(self):
        self._cache_adj = False
        self._cached_A_hat_indices = None
        self._cached_A_hat_values = None
        self._cached_size = None
