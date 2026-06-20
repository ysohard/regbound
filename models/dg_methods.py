'''
=================================================
Backbone-agnostic Domain-Generalization building blocks (Tier1 DG baselines).
=================================================
These modules/functions add training-time DG methods WITHOUT editing any backbone
in models/*.py. They plug into the uniform interface every backbone already exposes
through the train loop's `base_network(x) -> (feat, logits)` call, plus -- for
MixStyle only -- generic forward hooks on the backbone's earliest convolution
layers. So every method works for EVERY backbone (EEGNet / Shallow / Deep / FBCNet /
Conformer / DBConformer / ...), not just DBConformer.

Strict zero-shot is the CALLER's contract: every routine here is fed source tensors
only; the target subject is never passed in and no target statistic is ever fitted.

Methods (each a faithful, minimal reference implementation):
  - MixStyle   (Zhou et al., ICLR 2021)        -> MixStyle + install_mixstyle_hooks
  - DANN       (Ganin & Lempitsky, ICML 2015)  -> grad_reverse + DomainDiscriminator
  - IRM        (Arjovsky et al., 2019)         -> irm_penalty
  - VREx       (Krueger et al., ICML 2021)     -> vrex_penalty
  - Volpi/ADA  (Volpi et al., NeurIPS 2018)    -> volpi_perturb
'''
import math
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# MixStyle (Zhou et al., ICLR 2021)                                           #
# --------------------------------------------------------------------------- #
class MixStyle(nn.Module):
    """Mix instance-level feature statistics across a random batch permutation to
    synthesise novel 'styles', regularising the encoder against domain-specific
    low-level statistics.

    Operates on a conv feature map [B, C, *spatial]: per-instance mean/std are taken
    over the spatial dims, then each sample's (mean, std) is linearly interpolated
    with a shuffled partner's via lambda ~ Beta(alpha, alpha). mix='random' (the
    official default) needs NO domain labels, so the backbone's forward signature
    stays untouched. The caller gates this module by `module.training` inside the
    hook, so it is identity at eval / BN-recompute time.
    """
    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps

    def forward(self, x):
        if x.dim() < 3 or x.size(0) < 2:
            return x                              # need a batch + spatial dims to mix
        if torch.rand(1, device=x.device).item() > self.p:
            return x                              # apply with probability p per call
        B = x.size(0)
        dims = tuple(range(2, x.dim()))           # spatial dims (everything past B, C)
        mu = x.mean(dim=dims, keepdim=True)
        sig = (x.var(dim=dims, keepdim=True, unbiased=False) + self.eps).sqrt()
        x_norm = (x - mu) / sig
        beta = torch.distributions.Beta(self.alpha, self.alpha)
        lam = beta.sample((B,) + (1,) * (x.dim() - 1)).to(x.device)
        perm = torch.randperm(B, device=x.device)
        mu_mix = lam * mu + (1.0 - lam) * mu[perm]
        sig_mix = lam * sig + (1.0 - lam) * sig[perm]
        return x_norm * sig_mix + mu_mix


def install_mixstyle_hooks(model, p=0.5, alpha=0.1, n_layers=2,
                           conv_types=(nn.Conv2d, nn.Conv1d)):
    """Attach MixStyle after the first `n_layers` convolution modules of ANY backbone.

    Backbone-agnostic: we never edit the network; we intercept the OUTPUT of its
    earliest conv layers (where style/low-level statistics concentrate) via forward
    hooks. The hook is a no-op when the conv module is in eval mode, so inference and
    SWAD-style BN recompute stay byte-identical to the bare backbone. Module-traversal
    order matches forward order for these (largely sequential) EEG nets, so the first
    `n_layers` convs are the earliest ones -- the canonical MixStyle placement.

    Returns (mixstyle_module, handles). MixStyle has no learnable params; the module
    is returned only so the caller can remove the hooks via `handles` if desired.
    """
    ms = MixStyle(p=p, alpha=alpha)
    handles, count = [], 0
    for m in model.modules():
        if isinstance(m, conv_types):
            if count >= n_layers:
                break

            def hook(mod, inp, out, _ms=ms):
                return _ms(out) if mod.training else out

            handles.append(m.register_forward_hook(hook))
            count += 1
    return ms, handles


# --------------------------------------------------------------------------- #
# DANN (Ganin & Lempitsky, ICML 2015) -- source-side multi-domain adversary    #
# --------------------------------------------------------------------------- #
class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)                       # identity forward

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None      # reverse + scale gradient


def grad_reverse(x, lambd=1.0):
    return _GradientReversalFn.apply(x, lambd)


class DomainDiscriminator(nn.Module):
    """MLP domain classifier for DANN. The source SUBJECTS are the domains; pushing
    the fused feature to be subject-indistinguishable (via the reversed gradient) is
    the cross-subject invariance objective. STRICT ZERO-SHOT: only source subjects
    are domains -- no unlabeled target is ever introduced.
    """
    def __init__(self, feat_dim, n_domains, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(hidden, n_domains))

    def forward(self, x):
        return self.net(x)


def dann_lambda(iter_num, max_iter, lambda_max=1.0, gamma=10.0):
    """DANN GRL weight schedule: lambda = lambda_max * (2/(1+e^{-gamma*p}) - 1),
    p = iter/max_iter, ramping 0 -> lambda_max so the adversary starts gently."""
    p = iter_num / max(max_iter, 1)
    return lambda_max * (2.0 / (1.0 + math.exp(-gamma * p)) - 1.0)


# --------------------------------------------------------------------------- #
# IRM (Arjovsky et al., 2019) / VREx (Krueger et al., ICML 2021)               #
# --------------------------------------------------------------------------- #
def irm_penalty(logits, y, criterion):
    """IRMv1 gradient penalty for ONE domain: with a dummy scale w=1 applied to the
    logits, penalty = ||d/dw CE(w*logits, y)||^2 -- zero iff the classifier is locally
    optimal in every domain (invariant predictor). create_graph=True so it can be
    backpropagated as part of the total loss."""
    scale = torch.ones(1, device=logits.device, requires_grad=True)
    loss = criterion(logits * scale, y)
    grad = torch.autograd.grad(loss, [scale], create_graph=True)[0]
    return (grad ** 2).sum()


def vrex_penalty(domain_losses):
    """VREx penalty: variance across the per-domain risks (CE losses). Penalising
    risk variance equalises performance across source subjects."""
    if len(domain_losses) < 2:
        return domain_losses[0].new_zeros(())
    return torch.stack(domain_losses).var(unbiased=False)


def penalty_weight(iter_num, anneal_iters, full):
    """Two-stage anneal shared by IRM/VREx: weight 1.0 (warm-up ERM) before
    `anneal_iters`, then the `full` penalty weight afterwards (Arjovsky et al.'s
    recipe -- a strong penalty from step 0 stalls optimisation)."""
    return full if iter_num >= anneal_iters else 1.0


# --------------------------------------------------------------------------- #
# Volpi / Adversarial Data Augmentation (Volpi et al., NeurIPS 2018)           #
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# AdvStyle -- adversarial feature-statistic STYLE augmentation (our new method) #
#   Lineage: MixStyle (random style mix) -> MaxStyle (adversarial style).       #
#   EEG-MI rationale: the cross-subject shift lives largely in the per-channel  #
#   feature statistics (mean / scale) -- a 'subject style'. Instead of MixStyle #
#   randomly interpolating styles, we craft the WORST-CASE subject style via    #
#   PGD/FGSM on SOURCE features and train the classifier to be invariant to it. #
#   Strict zero-shot: style is crafted only on source batches; the target is    #
#   never touched and inference is a plain (style-off) forward.                 #
# --------------------------------------------------------------------------- #
class StyleAttackHook:
    """Stateful conv-output hook that injects an adversarial style shift.

    On a feature map f[B, C, *spatial] it takes per-instance, per-channel statistics
    mu, sig over the spatial dims, then re-styles:
        f' = (f - mu)/sig * (sig + d_sig) + (mu + d_mu).
    The shifts are parametrised in a dimensionless RATIO space r_mu, r_sig in
    [-eps, eps]; the applied shift is r * (batch spread of that statistic), so the
    perturbation is scaled to the style variation actually present in the source
    batch. r_mu, r_sig are crafted by advstyle_craft (PGD/FGSM). Modes:
      - 'off'    : identity (eval, and prob-gated clean batches)
      - 'attack' : apply the current (lazily-initialised) r_mu, r_sig
    Plain object (not nn.Module): holds no parameters and must NOT toggle with
    model.train()/eval(); gating is the explicit `mode` flag.
    """
    def __init__(self, eps=1.0, random_init=True):
        self.mode = 'off'
        self.eps = eps
        self.random_init = random_init
        self.r_mu = None
        self.r_sig = None
        self.mu_scale = None
        self.sig_scale = None

    def reset(self):
        self.r_mu = None
        self.r_sig = None

    def __call__(self, f):
        if self.mode == 'off' or f.dim() < 3:
            return f
        dims = tuple(range(2, f.dim()))
        mu = f.mean(dim=dims, keepdim=True)
        sig = (f.var(dim=dims, keepdim=True, unbiased=False) + 1e-6).sqrt()
        # Budget = how much this statistic naturally varies across the source batch.
        self.mu_scale = mu.detach().std(dim=0, keepdim=True)
        self.sig_scale = sig.detach().std(dim=0, keepdim=True)
        if self.r_mu is None:                     # lazy init once batch shape is known
            if self.random_init:
                self.r_mu = torch.empty_like(mu).uniform_(-self.eps, self.eps).requires_grad_(True)
                self.r_sig = torch.empty_like(sig).uniform_(-self.eps, self.eps).requires_grad_(True)
            else:
                self.r_mu = torch.zeros_like(mu).requires_grad_(True)
                self.r_sig = torch.zeros_like(sig).requires_grad_(True)
        d_mu = self.r_mu.clamp(-self.eps, self.eps) * self.mu_scale
        d_sig = self.r_sig.clamp(-self.eps, self.eps) * self.sig_scale
        f_norm = (f - mu) / sig
        return f_norm * (sig + d_sig).clamp_min(1e-4) + (mu + d_mu)


def install_style_hooks(model, n_layers=1, eps=1.0, random_init=True,
                        conv_types=(nn.Conv2d, nn.Conv1d)):
    """Attach a StyleAttackHook after the first `n_layers` conv modules of ANY backbone
    (backbone-agnostic, no network edit -- same mechanism as install_mixstyle_hooks).
    Returns (hooks, handles); the hooks are driven by advstyle_craft."""
    hooks, handles, count = [], [], 0
    for m in model.modules():
        if isinstance(m, conv_types):
            if count >= n_layers:
                break
            sh = StyleAttackHook(eps=eps, random_init=random_init)

            def hook(mod, inp, out, _sh=sh):
                return _sh(out)

            handles.append(m.register_forward_hook(hook))
            hooks.append(sh)
            count += 1
    return hooks, handles


def advstyle_craft(model, x, y, criterion, hooks, eps, n_iter):
    """Craft the worst-case style (r_mu, r_sig) per hook via PGD (n_iter>1) or FGSM
    (n_iter==1), maximising CE on the SOURCE batch with the network frozen. Leaves the
    hooks in 'attack' mode holding the (detached) crafted shifts, so the caller's next
    forward trains the classifier on the worst-case subject style. Strict zero-shot:
    only source x is used; the target is never seen."""
    was_training = model.training
    model.eval()                                  # freeze BN/dropout while crafting
    for h in hooks:
        h.mode = 'attack'
        h.eps = eps
        h.reset()
    alpha = 2.0 * eps / max(n_iter, 1)
    for _ in range(n_iter):
        _, out = model(x)                         # hooks apply current r (alloc on step 0)
        loss = criterion(out, y)
        params = []
        for h in hooks:
            params += [h.r_mu, h.r_sig]
        grads = torch.autograd.grad(loss, params)
        gi = 0
        for h in hooks:
            r_mu = (h.r_mu.detach() + alpha * grads[gi].sign()).clamp(-eps, eps)
            r_sig = (h.r_sig.detach() + alpha * grads[gi + 1].sign()).clamp(-eps, eps)
            h.r_mu = r_mu.requires_grad_(True)
            h.r_sig = r_sig.requires_grad_(True)
            gi += 2
    for h in hooks:                               # fix shifts as constants for the train forward
        h.r_mu = h.r_mu.detach()
        h.r_sig = h.r_sig.detach()
    if was_training:
        model.train()


def volpi_perturb(model, x, y, criterion, gamma, n_iter, eta):
    """Craft fictitious worst-case samples x_adv that maximise
        CE(out(x_adv), y) - gamma * ||feat(x_adv) - feat(x_orig)||^2,
    i.e. hard examples bounded in the network's OWN semantic (feature) space rather
    than an L_inf pixel ball. K-step gradient ascent with step `eta`. The model is
    trained on x_orig union x_adv (concatenation done by the caller). STRICT
    ZERO-SHOT: only source x is perturbed; the target is never touched.
    """
    was_training = model.training
    model.eval()                                  # craft without dropout/BN noise
    x_orig = x.detach()
    with torch.no_grad():
        feat_orig, _ = model(x_orig)
    feat_orig = feat_orig.detach()
    x_adv = x_orig.clone()
    for _ in range(n_iter):
        x_adv.requires_grad_(True)
        feat, out = model(x_adv)
        loss = criterion(out, y) - gamma * ((feat - feat_orig) ** 2).sum(dim=1).mean()
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = (x_adv.detach() + eta * grad)
    if was_training:
        model.train()
    return x_adv.detach()
