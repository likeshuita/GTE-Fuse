
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
import functions as fn

use_cuda = True
device = torch.device("cuda:0" if use_cuda and torch.cuda.is_available() else "cpu")
fn.set_seed(seed=2023, flag=True)



class MAB(nn.Module):
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn    = nn.MultiheadAttention(d_model, num_heads,
                                             dropout=dropout, batch_first=True)
        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V):
        out, _ = self.attn(Q, K, V)
        return self.norm(Q + self.dropout(out))


class IAB(nn.Module):
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.mab1 = MAB(d_model, num_heads, dropout)
        self.mab2 = MAB(d_model, num_heads, dropout)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model)
        )

    def forward(self, H_in, I):
        # H_in: [B,N,d]  I: [B,m,d]
        H_mid = self.mab1(I, H_in, H_in)
        H_out = self.mab2(H_in, H_mid, H_mid)
        return self.proj(H_out)


class PEM(nn.Module):
    def __init__(self, d_in, K=5):
        super().__init__()
        self.K     = K
        self.theta = nn.Parameter(torch.ones(K + 1) / (K + 1))

        self.W_X = nn.Linear(d_in, d_in, bias=False)
        self.U_X = nn.Linear(d_in, d_in, bias=False)
        self.W_E = nn.Linear(1, 1, bias=False)
        self.U_E = nn.Linear(1, 1, bias=False)


        self._A_pows = None

    def _get_pows(self, A_hat):
        """只在第一次调用时计算并缓存 Â^0…Â^K"""
        if self._A_pows is None:
            pows = [torch.eye(A_hat.size(0), device=A_hat.device)]
            for _ in range(self.K):
                pows.append(pows[-1] @ A_hat)
            self._A_pows = torch.stack(pows, dim=0)
        return self._A_pows

    def _poly_filter(self, A_hat):
        pows  = self._get_pows(A_hat)
        theta = torch.softmax(self.theta, dim=0)

        P = torch.einsum('l,lnm->nm', theta, pows)
        return P

    def forward(self, X, E, A_hat):
        """
        X    : [B, P, N, d_in]
        E    : [B, P, N, 1]
        A_hat: [N, N]
        """
        P = self._poly_filter(A_hat)


        X_tilde = torch.einsum('nm,bpmd->bpnd', P, X)
        X_star  = X + torch.sigmoid(self.W_X(X_tilde)) * torch.tanh(self.U_X(X_tilde))


        E_tilde = torch.einsum('nm,bpmd->bpnd', P, E)
        E_star  = E * (1 + torch.sigmoid(self.W_E(E_tilde)) * torch.tanh(self.U_E(E_tilde)))

        return X_star, E_star


class SGAE(nn.Module):

    def __init__(self, d_in, d_model, m=32, num_heads=4, dropout=0.1):
        super().__init__()
        self.m          = m
        self.input_proj = nn.Linear(d_in + 1, d_model)

        d_half          = max(d_model // 2, 1)
        self.Theta1     = nn.Linear(d_model, d_half, bias=False)
        self.Theta2     = nn.Linear(d_model, d_half, bias=False)
        self.beta       = nn.Parameter(torch.tensor(0.5))

        self.gcn_score   = nn.Linear(d_model, 1)
        self.anchor_proj = nn.Linear(d_model, d_model)

        self.iab1  = IAB(d_model, num_heads, dropout)
        self.iab2  = IAB(d_model, num_heads, dropout)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, X_t, E_t, A_norm):

        B, N, _ = X_t.shape


        H = self.input_proj(torch.cat([X_t, E_t], dim=-1))


        Q       = self.Theta1(H)
        K       = self.Theta2(H)
        dynamic = F.softmax(F.relu(Q @ K.transpose(-1, -2)), dim=-1)
        beta    = self.beta.clamp(0.0, 1.0)
        A_tilde = (1 - beta) * A_norm.unsqueeze(0) + beta * dynamic


        gcn_feat = torch.bmm(A_tilde, H)
        scores   = self.gcn_score(gcn_feat).squeeze(-1)
        topk_idx = scores.topk(self.m, dim=-1).indices


        b_idx = torch.arange(B, device=H.device).unsqueeze(1).expand(B, self.m)
        I     = self.anchor_proj(H[b_idx, topk_idx])


        Z1 = self.iab1(H, I)
        Z2 = self.iab2(Z1, I)


        alpha = self.alpha.clamp(0.0, 1.0)
        return (1 - alpha) * Z2 + alpha * ((1 - alpha) * Z1 + alpha * H)


class CausalConvBlock(nn.Module):
    def __init__(self, d_model, kernel_size=3, dilation=1, dropout=0.2):
        super().__init__()
        self.pad  = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(d_model, d_model, kernel_size,
                              padding=self.pad, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.conv(x)
        return out[:, :, :-self.pad] if self.pad > 0 else out


class TACT(nn.Module):

    def __init__(self, d_model, num_layers=3, kernel_size=3, dropout=0.2):
        super().__init__()
        self.conv_layers = nn.ModuleList([
            CausalConvBlock(d_model, kernel_size, dilation=2**l, dropout=dropout)
            for l in range(num_layers)
        ])
        self.price_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU()
        )
        self.dropout = nn.Dropout(dropout)

    def _one_layer(self, conv, Z, E_proj):

        H     = conv(Z)
        H_mod = H * (1 + torch.tanh(E_proj))
        return Z + self.dropout(torch.tanh(H_mod) * torch.sigmoid(H_mod))

    def forward(self, Z_seq, E_star):

        B, P, N, d = Z_seq.shape

        Z      = Z_seq.permute(0, 2, 3, 1).reshape(B * N, d, P)
        E_proj = self.price_proj(E_star)
        E_proj = E_proj.permute(0, 2, 3, 1).reshape(B * N, d, P)

        for conv in self.conv_layers:

            Z = grad_ckpt(self._one_layer, conv, Z, E_proj,
                          use_reentrant=False)

        Z_out = Z.reshape(B, N, d, P).permute(0, 3, 1, 2)
        return Z_out.mean(dim=1)


class CMCA(nn.Module):

    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn_S  = nn.MultiheadAttention(d_model, num_heads,
                                              dropout=dropout, batch_first=True)
        self.attn_T  = nn.MultiheadAttention(d_model, num_heads,
                                              dropout=dropout, batch_first=True)
        self.norm_S  = nn.LayerNorm(d_model)
        self.norm_T  = nn.LayerNorm(d_model)


        self.W_ES = nn.Linear(1, d_model, bias=False)
        self.W_ET = nn.Linear(1, d_model, bias=False)


        self.ffn = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, Z_S, Z_T, E_star):


        S_cross, _ = self.attn_S(Z_S, Z_T, Z_T)
        Z_S_prime  = self.norm_S(Z_S + S_cross)

        T_cross, _ = self.attn_T(Z_T, Z_S, Z_S)
        Z_T_prime  = self.norm_T(Z_T + T_cross)


        E_cond = E_star.mean(dim=1)
        Z_S_pp = Z_S_prime * torch.sigmoid(self.W_ES(E_cond))
        Z_T_pp = Z_T_prime * torch.sigmoid(self.W_ET(E_cond))


        Z_fuse = self.norm_out(self.ffn(torch.cat([Z_S_pp, Z_T_pp], dim=-1)))
        return Z_fuse


class PARP(nn.Module):

    def __init__(self, d_model, horizon=1, dropout=0.1):
        super().__init__()
        self.horizon = horizon
        self.mlp_dyn = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d_model, horizon)
        )
        self.mlp_fix = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d_model, horizon)
        )
        self.w_p = nn.Parameter(torch.tensor(1.0))
        self.b_p = nn.Parameter(torch.tensor(0.0))

    def forward(self, Z_fuse, E_raw):
        """
        Z_fuse: [B, N, d]
        E_raw : [B, P, N, 1]
        """
        v = E_raw.squeeze(-1).var(dim=1)
        w = torch.sigmoid(self.w_p * v + self.b_p)

        y_dyn = self.mlp_dyn(Z_fuse)
        y_fix = self.mlp_fix(Z_fuse)
        y     = w.unsqueeze(-1) * y_dyn + (1 - w.unsqueeze(-1)) * y_fix

        return y.squeeze(-1) if self.horizon == 1 else y


class GTEFuse(nn.Module):

    def __init__(self,
                 a_sparse,
                 seq         = 12,
                 pre_l       = 1,
                 d_model     = 16,
                 K_poly      = 5,
                 m_anchor    = 16,
                 num_heads   = 2,
                 tact_layers = 2,
                 dropout     = 0.2):
        super().__init__()
        self.seq   = seq
        self.pre_l = pre_l


        adj     = a_sparse.to_dense()
        deg_row = adj.sum(dim=1, keepdim=True).clamp(min=1e-6)
        A_hat   = adj / deg_row
        self.register_buffer('A_hat', A_hat)

        deg_sym = adj.sum(dim=1).clamp(min=1e-6).pow(-0.5)
        A_norm  = torch.diag(deg_sym) @ adj @ torch.diag(deg_sym)
        self.register_buffer('A_norm', A_norm)


        self.pem  = PEM(1, K=K_poly)
        self.sgae = SGAE(1, d_model, m=m_anchor,
                         num_heads=num_heads, dropout=dropout)
        self.tact = TACT(d_model, num_layers=tact_layers,
                         kernel_size=3, dropout=dropout)
        self.cmca = CMCA(d_model, num_heads=num_heads, dropout=dropout)
        self.parp = PARP(d_model, horizon=pre_l, dropout=dropout)

    def forward(self, occ, prc):
        X = occ.permute(0, 2, 1).unsqueeze(-1)
        E = prc.permute(0, 2, 1).unsqueeze(-1)


        X_star, E_star = self.pem(X, E, self.A_hat)


        P = X_star.shape[1]
        Z_list = []
        for t in range(P):
            Z_t = grad_ckpt(self.sgae,
                            X_star[:, t], E_star[:, t], self.A_norm,
                            use_reentrant=False)
            Z_list.append(Z_t)
        Z_seq = torch.stack(Z_list, dim=1)
        Z_S   = Z_seq[:, -1]

        Z_T = self.tact(Z_seq, E_star)


        Z_fuse = self.cmca(Z_S, Z_T, E_star)

        y = self.parp(Z_fuse, E)

        return y, None

