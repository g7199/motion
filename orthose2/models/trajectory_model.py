"""The trajectory network: the root's diffusion model, conditioned on the text and on five joints.

The state is the root as the pose model reads it, smoothed (B,T,4: turn rate, body-frame velocity xz, pelvis
height; normalised). One transformer, reading the text by cross-attention, takes the noisy root and gives its v,
and a clean estimate of seven joints in the root's body frame: the ankles and wrists, which take targets, then the
toes and the head, which the network only generates.

The conditions are anchors on the pelvis (world xz) and targets on the ankles and wrists (world xyz). The network
reads them as given and relative to its previous clean estimate (a target against the estimate's root and against
the estimate's own joint, an anchor against its root; in the estimate's body frame), at its input and in every
layer, where they add to the layer's input and scale a function of its state. Every condition path is bias-free,
so an absent condition adds nothing. A target on a toe or the head reaches the network through the joint that
carries it (the ankle; the pelvis), placed where the estimate's own body puts that joint.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

JT_JOINTS = (7, 8, 20, 21)              # the joints that take targets: the ankles, the wrists
SLOT_JOINTS = JT_JOINTS + (10, 11, 15)  # the joints the network estimates: those, then the toes and the head
CARRIER_OF = {10: 7, 11: 8, 15: 0}      # a toe is reached through its ankle, the head through the pelvis
N_JT = len(JT_JOINTS)
JT_DIM = 4 * N_JT                       # the targets: world xyz (masked), mask
JSC_DIM = 3 * N_JT                      # ... relative to the estimate's root
EE_DIM = 3 * N_JT                       # ... relative to the estimate's own joints
COND_DIM = JT_DIM + JSC_DIM + EE_DIM + 5    # with the pelvis anchors: relative to the root (2), mask, world xz (2)


# ── the root's geometry (models/root_frame) ─────────────────────────────────
def root_path(phys):
    """(B,T,4) physical root -> world xz (B,T,2) and heading (B,T): H[t] = 2 sum_{u<t} turn[u],
    p[t] = p[t-1] + R(H[t]) v[t-1]."""
    H = F.pad(2.0 * torch.cumsum(phys[:, :-1, 0], dim=1), (1, 0))
    c, s = torch.cos(H[:, 1:]), torch.sin(H[:, 1:])
    dx = phys[:, :-1, 1] * c - phys[:, :-1, 2] * s
    dz = phys[:, :-1, 1] * s + phys[:, :-1, 2] * c
    P = F.pad(torch.stack([torch.cumsum(dx, 1), torch.cumsum(dz, 1)], -1), (0, 0, 1, 0))
    return P, H


def slot_world(P, H, L):
    """Joints in the root's body frame L (B,T,J,3: x, absolute height, z) -> the world, through the root path P
    (B,T,2) and heading H (B,T) (local = R(-H)(world - p))."""
    c, s = torch.cos(H).unsqueeze(-1), torch.sin(H).unsqueeze(-1)
    x = P[..., :1] + L[..., 0] * c - L[..., 2] * s
    z = P[..., 1:] + L[..., 0] * s + L[..., 2] * c
    return torch.stack([x, L[..., 1], z], -1)


def slot_local(P, H, W):
    """The inverse of slot_world: world joints W (B,T,J,3) -> the root's body frame."""
    e = W[..., [0, 2]] - P.unsqueeze(2)
    c, s = torch.cos(H).unsqueeze(-1), torch.sin(H).unsqueeze(-1)
    return torch.stack([e[..., 0] * c + e[..., 1] * s, W[..., 1], -e[..., 0] * s + e[..., 1] * c], -1)


def joint_input(joint_anchor, joint_mask):
    """(B,T,N_JT,3) world targets, (B,T,N_JT) mask -> the network's target input (B,T,JT_DIM)."""
    return torch.cat([(joint_anchor * joint_mask.unsqueeze(-1)).flatten(-2), joint_mask], -1)


# ── the network ─────────────────────────────────────────────────────────────
class StepEmb(nn.Module):
    """The diffusion step's sinusoidal embedding."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -(math.log(10000) / (half - 1)))
        a = t.float().unsqueeze(-1) * f.unsqueeze(0)
        return torch.cat([a.sin(), a.cos()], dim=-1)


class FrameEmb(nn.Module):
    """A frame's place in its clip (0 .. 1), embedded sinusoidally."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, u):
        half = self.dim // 2
        f = torch.exp(torch.arange(half, device=u.device, dtype=torch.float32) * -(math.log(10000) / (half - 1)))
        a = u.unsqueeze(-1) * f * 1000
        return torch.cat([a.sin(), a.cos()], dim=-1)


class Denoiser(nn.Module):
    def __init__(self, d=512, heads=8, layers=6, text_dim=512, dropout=0.1):
        super().__init__()
        self.jt_proj = nn.Linear(JT_DIM, d, bias=False)         # the targets ...
        self.jsc_proj = nn.Linear(JSC_DIM, d, bias=False)       # ... relative to the estimate's root
        # the root's input: the noisy root (4) and the pelvis anchors (xz, mask; channels 9..11). The other seven
        # channels are always empty (the layout of the text-to-root model this network was first built as)
        self.input_proj = nn.Linear(14, d)
        self.out_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))
        self.time_emb = nn.Sequential(StepEmb(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.pos_emb = FrameEmb(d)
        self.length_emb = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.text_proj = nn.Linear(text_dim, d)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=d, nhead=heads, dim_feedforward=4 * d, dropout=dropout,
                                       activation="gelu", batch_first=True, norm_first=True), num_layers=layers)
        self.ee_sc_proj = nn.Linear(EE_DIM, d, bias=False)      # ... relative to the estimate's own joints
        self.ee_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3 * len(SLOT_JOINTS)))
        mlp = lambda: nn.Sequential(nn.Linear(COND_DIM, 256, bias=False), nn.GELU(), nn.Linear(256, d, bias=False))
        self.inj = nn.ModuleList(mlp() for _ in range(layers))          # added to each layer's input
        self.inj_mod = nn.ModuleList(mlp() for _ in range(layers))      # scaling tanh(W h) of its state
        self.inj_h = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        for m in [self.jt_proj, self.jsc_proj, self.ee_sc_proj] + [s[2] for s in self.inj] + [s[2] for s in self.inj_mod]:
            nn.init.zeros_(m.weight)                                    # the conditions start silent

    def forward(self, x, t, text, lengths, pos_anchor=None, pos_mask=None, jt=None, jsc=None, ee_sc=None, psc=None):
        """x (B,T,4) the noisy root, t (B,) the step, text (B,77,text_dim) CLIP tokens; the conditions (absent: none):
        pos_anchor / pos_mask (B,T,2) / (B,T,1), jt (B,T,JT_DIM) the targets, and relative to the previous
        estimate jsc (its root), ee_sc (its joints), psc (B,T,2) the anchors (its root). -> (B,T,4 + 3 * 7): the
        root's v, then the slot joints' clean estimate (normalised)."""
        B, T, _ = x.shape
        z = lambda n: torch.zeros(B, T, n, device=x.device)
        pos_anchor = z(2) if pos_anchor is None else pos_anchor
        pos_mask = z(1) if pos_mask is None else pos_mask
        jt, jsc, ee_sc, psc = (z(n) if a is None else a for a, n in ((jt, JT_DIM), (jsc, JSC_DIM), (ee_sc, EE_DIM), (psc, 2)))
        u = torch.zeros(B, T, device=x.device)
        for i, l in enumerate(lengths):
            u[i, :l] = torch.linspace(0, 1, l, device=x.device)
        h = (self.input_proj(torch.cat([x, z(5), pos_anchor, pos_mask, z(2)], -1)) + self.pos_emb(u)
             + self.length_emb(torch.tensor([[l / 196.0] for l in lengths], device=x.device)).unsqueeze(1))
        h = h + self.time_emb(t).unsqueeze(1)
        h = h + (self.jt_proj(jt) + self.jsc_proj(jsc))
        h = h + self.ee_sc_proj(ee_sc)
        c = torch.cat([jt, jsc, ee_sc, psc, pos_mask, pos_anchor * pos_mask], -1)
        pad = torch.ones(B, T, dtype=torch.bool, device=x.device)
        for i, l in enumerate(lengths):
            pad[i, :l] = False
        mem = self.text_proj(text)
        for layer, add, scale, w in zip(self.decoder.layers, self.inj, self.inj_mod, self.inj_h):
            h = layer(h + (add(c) + scale(c) * torch.tanh(w(h))), mem, tgt_key_padding_mask=pad)
        out = torch.cat([self.out_proj(h), self.ee_out(h)], -1)
        for i, l in enumerate(lengths):
            out[i, l:] = 0.0
        return out


def cosine_beta_schedule(n, s=0.008):
    x = torch.linspace(0, n, n + 1)
    ab = torch.cos(((x / n) + s) / (1 + s) * math.pi * 0.5) ** 2
    ab = ab / ab[0]
    return torch.clamp(1 - (ab[1:] / ab[:-1]), 0, 0.999)


class TrajectoryModel(nn.Module):
    def __init__(self, num_timesteps=200, **net):
        super().__init__()
        self.register_buffer("phys_scale", torch.ones(4))       # normalised -> physical root (set by the trainer)
        self.register_buffer("phys_shift", torch.zeros(4))
        self.num_timesteps = num_timesteps
        self.denoiser = Denoiser(**net)
        self.slot_joints = SLOT_JOINTS
        self.ee_dim = 3 * len(SLOT_JOINTS)
        self.register_buffer("ee_mean", torch.zeros(self.ee_dim))  # the slot joints' statistics (set by the trainer)
        self.register_buffer("ee_std", torch.ones(self.ee_dim))
        betas = cosine_beta_schedule(num_timesteps)
        ab = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", ab)
        self.register_buffer("sqrt_alphas_cumprod", ab.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - ab).sqrt())
        self.null_text = nn.Parameter(torch.randn(1, 77, 512) * 0.02)

    # the conditions relative to a clean estimate x0 (normalised), in its body frame
    def pel_features(self, x0, pos_anchor, pos_mask):
        """The anchors relative to the estimate's root (B,T,2), masked."""
        P, H = root_path(x0[..., :4] * self.phys_scale + self.phys_shift)
        e = pos_anchor - P
        c, s = torch.cos(H), torch.sin(H)
        return torch.stack([e[..., 0] * c + e[..., 1] * s, -e[..., 0] * s + e[..., 1] * c], -1) * pos_mask

    def joint_features(self, x0, joint_anchor, joint_mask):
        """The targets relative to the estimate's root (its height for y), JSC_DIM."""
        ph = x0 * self.phys_scale + self.phys_shift
        P, H = root_path(ph)
        e = joint_anchor[..., [0, 2]] - P.unsqueeze(2)
        c, s = torch.cos(H).unsqueeze(-1), torch.sin(H).unsqueeze(-1)
        lx = e[..., 0] * c + e[..., 1] * s
        lz = -e[..., 0] * s + e[..., 1] * c
        ly = joint_anchor[..., 1] - ph[..., 3].unsqueeze(-1)
        return (torch.stack([lx, ly, lz], -1) * joint_mask.unsqueeze(-1)).flatten(-2)

    def slot_features(self, x0, joint_anchor, joint_mask):
        """The targets relative to the estimate's own joints, EE_DIM."""
        P, H = root_path(x0[..., :4] * self.phys_scale + self.phys_shift)
        own = (x0[..., 4:] * self.ee_std + self.ee_mean).unflatten(-1, (len(SLOT_JOINTS), 3))[..., :N_JT, :]
        return ((slot_local(P, H, joint_anchor) - own) * joint_mask.unsqueeze(-1)).flatten(-2)

    def slots_world(self, x0):
        """(B,T,4+ee_dim) estimate -> its slot joints in the world (B,T,7,3)."""
        P, H = root_path(x0[..., :4] * self.phys_scale + self.phys_shift)
        return slot_world(P, H, (x0[..., 4:] * self.ee_std + self.ee_mean).unflatten(-1, (len(SLOT_JOINTS), 3)))

    # v-parameterised diffusion
    def _ab(self, t):
        B = t.shape[0]
        return self.sqrt_alphas_cumprod[t].view(B, 1, 1), self.sqrt_one_minus_alphas_cumprod[t].view(B, 1, 1)

    def q_sample(self, x0, t):
        a, b = self._ab(t)
        eps = torch.randn_like(x0)
        return a * x0 + b * eps, eps

    def v_target(self, x0, eps, t):
        a, b = self._ab(t)
        return a * eps - b * x0

    def v_to_x0(self, x, v, t):
        a, b = self._ab(t)
        return a * x - b * v

    def v_to_eps(self, x, v, t):
        a, b = self._ab(t)
        return b * x + a * v

    @torch.no_grad()
    def sample(self, text, lengths, guidance, pos_anchor, pos_mask, joint_anchor, joint_mask, carried, carry=None,
               stop_at=None, num_steps=20, noise=None):
        """DDIM over the root, with classifier-free guidance on the text.

        pos_anchor / pos_mask (B,T,2) / (B,T,1) and joint_anchor / joint_mask (B,T,N_JT,3) / (B,T,N_JT): the given
        conditions. carried: per sample [(frame, slot k, world xyz)], targets on the toes and the head, which reach
        the network through their carrier where each clean estimate's body puts it (where the carrier has no
        condition of its own). carry(x0, w, pelvis): a change of each step's clean estimate x0 (B,T,4+ee_dim, in
        place) before the step goes on from it: w the signal level of the state the step goes to, pelvis per sample
        the anchors the head's targets have become {frame: (x, z)}. stop_at: the state and inputs at that step.
        noise: the initial state (B,T,4), drawn here when None.

        Returns the root (B,T,4) and the last clean estimate of the slot joints (B,T,ee_dim)."""
        B, T = text.shape[0], max(lengths)
        dev = text.device
        null = self.null_text.expand(B, -1, -1)
        ts = torch.linspace(self.num_timesteps - 1, 0, num_steps + 1, dtype=torch.long).tolist()
        x = torch.randn(B, T, 4, device=dev) if noise is None else noise.to(dev).clone()
        for i, l in enumerate(lengths):
            x[i, l:] = 0.0
        pa, pm, ja, jm = pos_anchor, pos_mask, joint_anchor, joint_mask
        jt = joint_input(ja, jm)
        jsc, ee_sc, psc = (torch.zeros(B, T, n, device=dev) for n in (JSC_DIM, EE_DIM, 2))
        to_pelvis = [[(int(f), int(k), w) for f, k, w in c if CARRIER_OF[SLOT_JOINTS[k]] == 0] for c in carried]
        to_ankle = [[(int(f), int(k), JT_JOINTS.index(CARRIER_OF[SLOT_JOINTS[k]]), w) for f, k, w in c
                     if CARRIER_OF[SLOT_JOINTS[k]] != 0] for c in carried]
        pa_c, pm_c = torch.zeros_like(pos_anchor), torch.zeros_like(pos_mask)
        ja_c, jm_c = torch.zeros_like(joint_anchor), torch.zeros_like(joint_mask)
        # the carried targets that take effect (where the carrier has no condition of its own), the same every step
        pmask, jmask = pos_mask.cpu().numpy(), joint_mask.cpu().numpy()
        cp = [(b, f, k, w) for b in range(B) for f, k, w in to_pelvis[b] if 0 < f < lengths[b] and not pmask[b, f, 0] > 0]
        ck = [(b, f, k, ka, w) for b in range(B) for f, k, ka, w in to_ankle[b]
              if 0 <= f < lengths[b] and not jmask[b, f, ka] > 0]
        ix = lambda rows, i: torch.as_tensor([r[i] for r in rows], device=dev)          # noqa: E731
        if cp:
            pb, pf, pk = ix(cp, 0), ix(cp, 1), ix(cp, 2)
            pw = torch.tensor([[float(w[0]), float(w[2])] for *_, w in cp], dtype=torch.float32, device=dev)
        if ck:
            kb, kf, kk, ka_ = ix(ck, 0), ix(ck, 1), ix(ck, 2), ix(ck, 3)
            kw = torch.tensor([[float(w[0]), float(w[1]), float(w[2])] for *_, w in ck], dtype=torch.float32, device=dev)
        two = lambda a: torch.cat([a, a], 0)
        for idx in range(num_steps):
            t = torch.full((B,), ts[idx], device=dev, dtype=torch.long)
            if idx == stop_at:
                return dict(x=x, t=t, pa=pa, pm=pm, jt=jt, jsc=jsc, ee_sc=ee_sc, psc=psc)
            vb = self.denoiser(two(x), two(t), torch.cat([text, null], 0), lengths + lengths, pos_anchor=two(pa),
                               pos_mask=two(pm), jt=two(jt), jsc=two(jsc), ee_sc=two(ee_sc), psc=two(psc))
            v = vb[B:] + guidance * (vb[:B] - vb[B:])
            x0 = torch.cat([self.v_to_x0(x, v[..., :4], t).clamp(-5, 5), v[..., 4:]], -1)
            # the carried targets' carriers, where this estimate's body puts them
            P, H = root_path(x0[..., :4] * self.phys_scale + self.phys_shift)
            L = (x0[..., 4:] * self.ee_std + self.ee_mean).unflatten(-1, (len(SLOT_JOINTS), 3))
            pelvis = [dict() for _ in range(B)]
            if cp:              # the head's targets -> the pelvis under the head
                h, o = H[pb, pf], L[pb, pf, pk]
                c, s = torch.cos(h), torch.sin(h)
                pa_c[pb, pf, 0] = pw[:, 0] - (o[:, 0] * c - o[:, 2] * s)
                pa_c[pb, pf, 1] = pw[:, 1] - (o[:, 0] * s + o[:, 2] * c)
                pm_c[pb, pf, 0] = 1.0
                for (b, f, _, _), q in zip(cp, pa_c[pb, pf].tolist()):
                    pelvis[b][f] = (q[0], q[1])
            if ck:              # a toe's targets -> its ankle, at the estimate's toe-over-ankle offset
                h, o = H[kb, kf], L[kb, kf, kk] - L[kb, kf, ka_]
                c, s = torch.cos(h), torch.sin(h)
                ja_c[kb, kf, ka_, 0] = kw[:, 0] - (o[:, 0] * c - o[:, 2] * s)
                ja_c[kb, kf, ka_, 1] = kw[:, 1] - o[:, 1]
                ja_c[kb, kf, ka_, 2] = kw[:, 2] - (o[:, 0] * s + o[:, 2] * c)
                jm_c[kb, kf, ka_] = 1.0
            ja = torch.where(jm_c.unsqueeze(-1) > 0, ja_c, joint_anchor); jm = torch.maximum(joint_mask, jm_c)
            pa = torch.where(pm_c > 0, pa_c, pos_anchor); pm = torch.maximum(pos_mask, pm_c)
            # the next step reads the conditions and this estimate (before any carry)
            jt = joint_input(ja, jm)
            psc = self.pel_features(x0[..., :4], pa, pm)
            jsc = self.joint_features(x0[..., :4], ja, jm)
            ee_sc = self.slot_features(x0, ja, jm)
            eps = self.v_to_eps(x, v[..., :4], t)
            t_prev = ts[idx + 1]
            if carry is not None:
                carry(x0, 1.0 if t_prev <= 0 else float(self.alphas_cumprod[t_prev]), pelvis)
            ab = self.alphas_cumprod[t_prev] if t_prev > 0 else torch.tensor(1.0, device=dev)
            x = ab.sqrt() * x0[..., :4] + (1 - ab).clamp(min=0).sqrt() * eps
            for i, l in enumerate(lengths):
                x[i, l:] = 0.0
        return x, x0[..., 4:]
