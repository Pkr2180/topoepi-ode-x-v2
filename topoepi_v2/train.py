"""Training with early stopping on a patient-grouped validation split; seed ensembles."""
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from .model import TopoEpiODEX, compute_loss

torch.set_num_threads(1)   # parallelism comes from running folds in separate processes


def _t(a, dt=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dt)


def _ppo_step(model, Xe, Xc, y, opt):
    """Faithful to the published PPO head: it is updated on detached latent states, so it
    never changes the classifier's predictions. Kept only so the ablation can show that."""
    model.eval()
    with torch.no_grad():
        out = model(Xe, Xc)
        s = out["z_end"].detach()
        logits = model.ppo.actor(s)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        lp_old = dist.log_prob(a)
        p = F.softmax(out["logits"], -1)
        reward = (p.argmax(-1) == y).float()
        v_old = model.ppo.critic(s).squeeze(-1)
        adv = reward - v_old
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    model.train()
    for _ in range(5):
        logits = model.ppo.actor(s)
        dist = torch.distributions.Categorical(logits=logits)
        ratio = torch.exp(dist.log_prob(a) - lp_old)
        loss = (-torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                + 0.5 * F.mse_loss(model.ppo.critic(s).squeeze(-1), reward) - 0.01 * dist.entropy().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()


def train_one(cfg, tr, va, seed):
    """tr/va: dicts with Xe, Xc, y (numpy). Returns trained model (best val-loss state)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    mc, tc, lw = cfg["model"], cfg["train"], cfg["loss"]
    model = TopoEpiODEX(tr["Xe"].shape[1], tr["Xc"].shape[1], mc, n_cls=2)
    params = [p for n, p in model.named_parameters() if not n.startswith("ppo.")]
    opt = AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["max_epochs"], eta_min=tc["lr"] * 0.01)
    ppo_opt = AdamW(model.ppo.parameters(), lr=3e-4) if model.ppo is not None else None

    y_tr = tr["y"].astype(int)
    if tc["class_weighting"] == "balanced":
        cnt = np.bincount(y_tr, minlength=2).astype(float)
        class_w = _t(len(y_tr) / (2 * np.maximum(cnt, 1)))
    else:
        class_w = None

    Xe, Xc, Y = _t(tr["Xe"]), _t(tr["Xc"]), _t(y_tr, torch.long)
    Ve, Vc, VY = _t(va["Xe"]), _t(va["Xc"]), _t(va["y"].astype(int), torch.long)
    n, bs = len(Y), int(tc["batch_size"])
    g = torch.Generator().manual_seed(seed)

    best, best_state, wait, best_epoch = float("inf"), None, 0, 0
    for ep in range(int(tc["max_epochs"])):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 4:          # BatchNorm-free, but distance losses need a few points
                continue
            out = model(Xe[idx], Xc[idx])
            loss = compute_loss(out, Y[idx], model, lw, class_w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()
        if ppo_opt is not None and ep > 0 and ep % 5 == 0:
            _ppo_step(model, Xe, Xc, Y, ppo_opt)
        model.eval()
        with torch.no_grad():
            # early stopping on plain (weighted) cross-entropy of the validation patients
            vl = F.cross_entropy(model(Ve, Vc)["logits"], VY, weight=class_w).item()
        if vl < best - 1e-5:
            best, wait, best_epoch = vl, 0, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= int(tc["patience"]):
                break
    model.load_state_dict(best_state)
    model.eval()
    model.best_epoch = best_epoch
    model.best_val = best
    return model


@torch.no_grad()
def predict_proba(model, Xe, Xc):
    model.eval()
    return F.softmax(model(_t(Xe), _t(Xc))["logits"], -1)[:, 1].numpy()


def train_ensemble(cfg, tr, va, seeds=None):
    seeds = seeds if seeds is not None else cfg["train"]["seeds"]
    return [train_one(cfg, tr, va, s) for s in seeds]


def ensemble_proba(models, Xe, Xc):
    return np.mean([predict_proba(m, Xe, Xc) for m in models], axis=0)
