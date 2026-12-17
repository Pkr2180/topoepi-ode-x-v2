"""TopoEpi-ODE-X, rebuilt so every size, switch and loss weight comes from the config.

Same component design as the published model (two encoders -> fusion -> topology-preserving
autoencoder -> neural-ODE latent flow -> classifier with self-evaluation, optional PPO head),
but: binary clinical endpoint, configurable everything, and modules that can be switched off
cleanly for ablation. The ODE flows over a *pseudo-time* of the latent state; the data are
cross-sectional, so it is a learned representation refiner, not a model of disease progression.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim, hidden, dropout, act=nn.GELU):
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.LayerNorm(h), act(), nn.Dropout(dropout)]
        prev = h
    return nn.Sequential(*layers), prev


class TopologyModule(nn.Module):
    def __init__(self, in_dim, latent_dim, lam_topo, lam_smooth):
        super().__init__()
        self.lam_topo, self.lam_smooth = lam_topo, lam_smooth
        self.enc = nn.Sequential(nn.Linear(in_dim, 64), nn.LayerNorm(64), nn.GELU(),
                                 nn.Linear(64, latent_dim), nn.LayerNorm(latent_dim))
        self.dec = nn.Sequential(nn.Linear(latent_dim, 64), nn.GELU(), nn.Linear(64, in_dim))

    def forward(self, x):
        z = self.enc(x)
        return z, self.dec(z)

    def loss(self, x, z):
        """Distance-preservation (pairwise-distance correlation) + spread smoothness."""
        bs = x.shape[0]
        if bs < 4:
            return x.new_zeros(())
        iu = torch.triu_indices(bs, bs, 1, device=x.device)
        dx = torch.cdist(x, x)[iu[0], iu[1]]
        dz = torch.cdist(z, z)[iu[0], iu[1]]
        dxn = (dx - dx.mean()) / (dx.std() + 1e-8)
        dzn = (dz - dz.mean()) / (dz.std() + 1e-8)
        return self.lam_topo * (1 - (dxn * dzn).mean()) + self.lam_smooth * dz.var() / (dz.mean() + 1e-8)


class ODEFunc(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.Tanh(), nn.Linear(h, d), nn.Tanh())

    def forward(self, y):
        return self.net(y)


class LatentFlow(nn.Module):
    """mode: ode (integrate dz/dt), l2 (no flow, L2 penalty), manifold (no flow, kNN smoothness), none."""

    def __init__(self, in_dim, c):
        super().__init__()
        self.mode, self.solver = c["mode"], c["solver"]
        self.n_steps, self.horizon = int(c["n_steps"]), float(c["horizon"])
        sd = int(c["state_dim"])
        self.proj = nn.Sequential(nn.Linear(in_dim, sd), nn.LayerNorm(sd), nn.Tanh())
        self.f = ODEFunc(sd, int(c["hidden"])) if self.mode == "ode" else None
        self.out_dim = sd

    def forward(self, z):
        z0 = self.proj(z)
        if self.mode != "ode":
            return z0, z0.unsqueeze(0)
        dt, y, traj = self.horizon / self.n_steps, z0, [z0]
        for _ in range(self.n_steps):
            if self.solver == "rk4":
                k1 = self.f(y); k2 = self.f(y + dt / 2 * k1); k3 = self.f(y + dt / 2 * k2); k4 = self.f(y + dt * k3)
                y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            else:
                y = y + dt * self.f(y)
            traj.append(y)
        return y, torch.stack(traj)

    def regulariser(self, zf, traj, z_in):
        if self.mode == "ode":
            if traj.shape[0] < 3:
                return zf.new_zeros(())
            v = traj[1:] - traj[:-1]
            return (v[1:] - v[:-1]).pow(2).mean()          # smooth (low-acceleration) flow
        if self.mode == "l2":
            return zf.pow(2).mean()
        if self.mode == "manifold":
            bs = zf.shape[0]
            k = min(10, bs - 1)
            if k < 2:
                return zf.new_zeros(())
            with torch.no_grad():
                idx = torch.cdist(z_in, z_in).topk(k + 1, largest=False).indices[:, 1:]
            return (zf.unsqueeze(1) - zf[idx]).pow(2).mean()
        return zf.new_zeros(())


class SelfEval(nn.Module):
    def __init__(self, d, n_cls):
        super().__init__()
        self.critic = nn.Sequential(nn.Linear(d + n_cls, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1), nn.Sigmoid())
        self.corr = nn.Sequential(nn.Linear(d + 1, 64), nn.ReLU(), nn.Linear(64, n_cls))

    def forward(self, z, logits):
        conf = self.critic(torch.cat([z, logits], -1)).squeeze(-1)
        w = (1 - conf).unsqueeze(-1)
        corrected = logits * (1 - w) + self.corr(torch.cat([z, conf.unsqueeze(-1)], -1)) * w
        return conf, corrected


class PPOHead(nn.Module):
    def __init__(self, d, n_act):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, n_act))
        self.critic = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))


class TopoEpiODEX(nn.Module):
    def __init__(self, epi_dim, clin_dim, mc, n_cls=2):
        super().__init__()
        self.n_cls = n_cls
        self.epi = self.clin = None
        parts = 0
        if epi_dim > 0:
            self.epi, e_out = mlp(epi_dim, mc["epi_hidden"], mc["dropout_epi"])
            parts += e_out
        if clin_dim > 0:
            self.clin, c_out = mlp(clin_dim, mc["clin_hidden"], mc["dropout_clin"], act=nn.ReLU)
            parts += c_out
        fd = int(mc["fused_dim"])
        self.fusion = nn.Sequential(nn.Linear(parts, fd), nn.LayerNorm(fd), nn.GELU())
        tc = mc["topology"]
        self.use_topo = bool(tc["enabled"])
        self.topo = TopologyModule(fd, int(tc["latent_dim"]), tc["lam_topo"], tc["lam_smooth"]) if self.use_topo else None
        self.flow = LatentFlow(int(tc["latent_dim"]) if self.use_topo else fd, mc["ode"])
        sd = self.flow.out_dim
        self.cls = nn.Sequential(nn.Linear(sd, 64), nn.ReLU(), nn.Linear(64, n_cls))
        self.self_eval = SelfEval(sd, n_cls) if mc["self_eval"] else None
        self.ppo = PPOHead(sd, n_cls) if mc["ppo"] else None

    def forward(self, xe, xc):
        hs = []
        if self.epi is not None:
            hs.append(self.epi(xe))
        if self.clin is not None:
            hs.append(self.clin(xc))
        zf = self.fusion(torch.cat(hs, -1))
        if self.use_topo:
            zt, zr = self.topo(zf)
        else:
            zt, zr = zf, None
        z_end, traj = self.flow(zt)
        logits = self.cls(z_end)
        conf = None
        final = logits
        if self.self_eval is not None:
            conf, final = self.self_eval(z_end, logits)
        return {"logits": final, "raw_logits": logits, "conf": conf, "z_fused": zf, "z_topo": zt,
                "z_recon": zr, "z_end": z_end, "traj": traj}


def compute_loss(out, y, model, lw, class_w):
    ce = F.cross_entropy(out["logits"], y, weight=class_w)
    total = lw["cls"] * ce
    if lw["traj"]:
        total = total + lw["traj"] * model.flow.regulariser(out["z_end"], out["traj"], out["z_topo"])
    if model.use_topo:
        if lw["topo"]:
            total = total + lw["topo"] * model.topo.loss(out["z_fused"], out["z_topo"])
        if lw["recon"]:
            total = total + lw["recon"] * F.mse_loss(out["z_recon"], out["z_fused"].detach())
    if lw["brier"]:
        p = F.softmax(out["logits"], -1)
        total = total + lw["brier"] * ((p - F.one_hot(y, model.n_cls).float()) ** 2).sum(-1).mean()
    if model.self_eval is not None and lw["eval"]:
        correct = (out["raw_logits"].argmax(-1) == y).float()
        total = total + lw["eval"] * F.binary_cross_entropy(out["conf"].clamp(1e-6, 1 - 1e-6), correct)
    return total
