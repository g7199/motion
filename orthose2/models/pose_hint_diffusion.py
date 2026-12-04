"""Latent motion diffusion conditioned on a masked five-joint pose hint.

Per-frame denoiser input:

    [ z_t (8) | positions (5 x 3) | mask (5) | trajectory condition (4) ]

Only the pelvis and the four end sites (l/r wrist, l/r ankle) enter, as a
packed 5-slot block, each slot maskable on its own: one joint, several, or
all five. Positions are root-local, exactly the model's own feature channels
(joint 0 is (0, root_height, 0); joints 1..21 are channels 4:67), normalised
by the dataset statistics.

Training adds a direct position loss: the predicted x0 is decoded through
the frozen VAE and the hinted joints' own channels are penalised (alpha-bar
scaled). The frame-level hint weight alone cannot make a single hinted joint
matter inside an 8-d latent v-MSE.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion_utils import (NormalizedTimeEmb, SinusoidalPosEmb,
                              cosine_beta_schedule)

HINT_JOINTS = (0, 20, 21, 7, 8)                  # pelvis, l/r wrist, l/r ankle
PACK_SLOTS = {j: s for s, j in enumerate(HINT_JOINTS)}
POSE_DIM = len(HINT_JOINTS) * 3                  # 15
HINT_COORDS = torch.tensor([[0.0, 1.0, 0.0]] + [[1.0, 1.0, 1.0]] * (len(HINT_JOINTS) - 1))  # the pelvis: its height
MASK_DIM = len(HINT_JOINTS)                      # 5
HINT_DIM = POSE_DIM + MASK_DIM                   # 20


def joint_channels(j):
    """Feature channels of joint j's root-local position (j >= 1)."""
    return slice(4 + 3 * (j - 1), 4 + 3 * j)


def pose_block(motion_denorm, mean, std):
    """(T,263) denormalised -> (T,5,3) normalised packed positions."""
    m = np.asarray(motion_denorm, dtype=np.float32)
    T = len(m)
    p = np.zeros((T, len(HINT_JOINTS), 3), dtype=np.float32)
    p[:, 0, 1] = (m[:, 3] - mean[3]) / std[3]
    for s, j in enumerate(HINT_JOINTS[1:], start=1):
        ch = joint_channels(j)
        p[:, s] = (m[:, ch] - mean[ch]) / std[ch]
    return p


def pose_block_torch(motion_denorm, mean_t, std_t):
    """Batched version of `pose_block`. (B,T,263) -> (B,T,5,3)."""
    B, T, _ = motion_denorm.shape
    p = torch.zeros(B, T, len(HINT_JOINTS), 3, device=motion_denorm.device)
    p[:, :, 0, 1] = (motion_denorm[:, :, 3] - mean_t[3]) / std_t[3]
    for s, j in enumerate(HINT_JOINTS[1:], start=1):
        ch = joint_channels(j)
        p[:, :, s] = (motion_denorm[:, :, ch] - mean_t[ch]) / std_t[ch]
    return p


def make_hint(pose, joint_mask):
    """(pose (...,5,3), mask (...,5)) -> hint block (...,20).

    Unmasked slots are zeroed, so an absent joint is indistinguishable from a
    joint the model was told nothing about."""
    m = joint_mask.unsqueeze(-1)
    return torch.cat([(pose * m).flatten(-2), joint_mask], dim=-1)


def _linspace01(lens, T):
    """(B,) clip lengths -> (B,T): each row torch.linspace(0, 1, l) over its first l frames, 0 after -- computed the way
    the linspace kernels do (step = 1 / (l - 1); the first half from 0, the second half back from 1), so the values are
    the same bits, in one pass instead of a call per clip."""
    idx = torch.arange(T, device=lens.device)[None].expand(len(lens), T)
    l = lens[:, None]
    step = 1.0 / (l - 1).clamp_min(1).float()
    fwd = step * idx.float()
    bwd = 1.0 - step * (l - idx - 1).float()
    out = torch.where(idx < l // 2, fwd, bwd)
    out = torch.where(l == 1, torch.zeros_like(out), out)
    return torch.where(idx < l, out, torch.zeros_like(out))


class PoseHintDenoiser(nn.Module):
    """patch: frames per transformer token. The denoiser reads and writes frames; inside, `patch` consecutive frames
    ([z_t | hint | trajectory] each) form one token and the output head writes them back, so the stack runs over
    ceil(T / patch) tokens. A token's time is its first frame's; frames past a clip's end enter as zeros."""

    def __init__(self, latent_dim=8, traj_dim=4, d_model=512, nhead=8,
                 num_layers=8, text_dim=512, dropout=0.1, hint_inject=False, patch=1):
        super().__init__()
        self.latent_dim = latent_dim
        self.traj_dim = traj_dim
        self.patch = int(patch)
        if hint_inject and self.patch > 1:
            raise ValueError("hint_inject reads the hint per frame: patch must be 1")
        self.input_proj = nn.Linear((latent_dim + HINT_DIM + traj_dim) * self.patch, d_model)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Linear(d_model, latent_dim * self.patch),
        )
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(d_model), nn.Linear(d_model, d_model * 4),
            nn.GELU(), nn.Linear(d_model * 4, d_model),
        )
        self.pos_emb = NormalizedTimeEmb(d_model)
        self.length_emb = nn.Sequential(
            nn.Linear(1, d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.text_proj = nn.Linear(text_dim, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        # hint_inject: the hint also enters every layer through a bias-free MLP (zero-initialised): with
        # no hint the input is zero and the model computes exactly what it did without the adapter
        self.hint_inj = None
        if hint_inject:
            # built without drawing from the global random stream (its weights are loaded), so a pipeline
            # that builds the model after seeding draws exactly the noise it drew without the adapter
            with torch.random.fork_rng(devices=[]):
                self.hint_inj = nn.ModuleList([nn.Sequential(nn.Linear(HINT_DIM, 256, bias=False), nn.GELU(),
                                                             nn.Linear(256, d_model, bias=False)) for _ in range(num_layers)])
            for m in self.hint_inj:
                nn.init.zeros_(m[2].weight)

    def forward(self, z_t, t, text_tokens, lengths, traj_cond=None, hint=None, unmasked=False):
        """unmasked: every clip has T frames (a training batch of one length) -- no padding mask, so the attention
        runs its fast kernels; the same result as the mask that masks nothing."""
        B, T, _ = z_t.shape
        device = z_t.device
        if traj_cond is None:
            traj_cond = torch.zeros(B, T, self.traj_dim, device=device)
        if hint is None:
            hint = torch.zeros(B, T, HINT_DIM, device=device)

        lens = torch.as_tensor(lengths, device=device)
        x = torch.cat([z_t, hint, traj_cond], dim=-1)
        P = self.patch
        if unmasked:
            t_norm = _linspace01(lens[:1], T)
            len_vals = (lens[:1].float() / 196.0)[:, None]
            if P > 1:
                Tp = -(-T // P) * P
                if Tp > T:
                    x = F.pad(x, (0, 0, 0, Tp - T))
                    t_norm = F.pad(t_norm, (0, Tp - T))
                x = x.reshape(B, Tp // P, P * x.shape[-1])
                t_norm = t_norm[:, ::P]
            h = self.input_proj(x)
            h = h + (self.pos_emb(t_norm) + self.length_emb(len_vals).unsqueeze(1))
            h = h + self.time_emb(t).unsqueeze(1)
            out = self.decoder(tgt=h, memory=self.text_proj(text_tokens), tgt_key_padding_mask=None)
            v = self.out_proj(out)
            if P > 1:
                v = v.reshape(B, -1, self.latent_dim)[:, :T]
            return v

        valid = torch.arange(T, device=device)[None] < lens[:, None]
        t_norm = _linspace01(lens, T)
        len_vals = (lens.double() / 196.0).float()[:, None]

        if P > 1:
            Tp = -(-T // P) * P
            x = x * valid[..., None].to(x.dtype)
            if Tp > T:
                x = F.pad(x, (0, 0, 0, Tp - T))
                t_norm = F.pad(t_norm, (0, Tp - T))
            x = x.reshape(B, Tp // P, P * x.shape[-1])
            t_norm = t_norm[:, ::P]
            tok_valid = torch.arange(Tp // P, device=device)[None] * P < lens[:, None]
        else:
            tok_valid = valid
        h = self.input_proj(x)
        h = h + self.pos_emb(t_norm) + self.length_emb(len_vals).unsqueeze(1)
        h = h + self.time_emb(t).unsqueeze(1)

        pad_mask = None if unmasked else ~tok_valid
        if self.hint_inj is not None:
            mem = self.text_proj(text_tokens)
            for layer, inj in zip(self.decoder.layers, self.hint_inj):
                h = layer(h + inj(hint), mem, tgt_key_padding_mask=pad_mask)
            out = self.decoder.norm(h) if self.decoder.norm is not None else h
        else:
            out = self.decoder(tgt=h, memory=self.text_proj(text_tokens),
                               tgt_key_padding_mask=pad_mask)
        v = self.out_proj(out)
        if P > 1:
            v = v.reshape(B, -1, self.latent_dim)[:, :T]
        return v.masked_fill(~valid[..., None], 0.0)


class PoseHintDiffusion(nn.Module):
    """v-parameterised latent DDPM (cosine schedule) with the pose hint."""

    def __init__(self, latent_dim=8, traj_dim=4, num_timesteps=200,
                 d_model=512, nhead=8, num_layers=8, text_dim=512, hint_inject=False, patch=1):
        super().__init__()
        self.latent_dim = latent_dim
        self.traj_dim = traj_dim
        self.num_timesteps = num_timesteps
        self.denoiser = PoseHintDenoiser(
            latent_dim=latent_dim, traj_dim=traj_dim, d_model=d_model,
            nhead=nhead, num_layers=num_layers, text_dim=text_dim, hint_inject=hint_inject, patch=patch)
        betas = cosine_beta_schedule(num_timesteps)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', alphas_cumprod.sqrt())
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                             (1.0 - alphas_cumprod).sqrt())
        self.null_text = nn.Parameter(torch.randn(1, 77, text_dim) * 0.02)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        a = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        s = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return a * x0 + s * noise, noise

    def _v_target(self, x0, noise, t):
        a = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        s = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return a * noise - s * x0

    def _v_to_x0(self, x_t, v, t):
        a = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        s = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return a * x_t - s * v

    def _v_to_eps(self, x_t, v, t):
        a = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        s = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return s * x_t + a * v

    def training_step(self, z0, text_tokens, lengths, traj_cond=None,
                      hint=None, cfg_dropout_prob=0.1, hint_weight=1.0,
                      decode_fn=None, pos_loss_weight=0.0, root_loss_weight=0.0, smooth_fn=None,
                      loss_channels=None, pos_fn=None, pos_coords=None, v_norm=None, pos_norm=None,
                      unmasked=False, min_snr_gamma=0.0, hinted_rows=None, vel_loss_weight=0.0):
        """Hint-weighted v-loss plus the decoded position loss and the decoded root loss.

        decode_fn: z -> normalised (B,T,263) features through the frozen VAE
        (conditioned on the same trajectory). Required for pos_loss_weight > 0 unless pos_fn is given.
        pos_fn: z -> the hint joints' positions (B,T,5,3) in the hint's frame and units (default: from decode_fn's
        features, the pelvis's height and the joints' root-local positions); pos_coords (5,3): the coordinates of each
        slot that the hint gives (default: the pelvis's height, the other joints' x, y, z).
        root_loss_weight: the decoded root, smoothed as the condition is (smooth_fn), reproduces the condition -- the
        trajectory fixes the root's low frequencies, the model generates the rest of the root itself.
        loss_channels: the v-loss is the squared error summed over the state channels and divided by this many (default:
        all of them = the channel mean). A state with extra channels beside the latent passes the latent's own count:
        each extra channel adds a term weighted like a latent channel, and the latent's loss stays what it is without them.
        v_norm / pos_norm: constant denominators (the weights' expected sums over a batch) in place of each batch's own
        -- a frame then weighs the same whatever else its batch holds (batches grouped by length, train_pose_hint --fast).
        unmasked: every clip of the batch has T frames (train_pose_hint --fast 2): the denoiser runs without a mask.
        """
        B, T, _ = z0.shape
        device = z0.device
        if not unmasked:
            valid = (torch.arange(T, device=device)[None] < torch.as_tensor(lengths, device=device)[:, None])[..., None]
            z0.masked_fill_(~valid, 0.0)
        else:
            valid = None
        if cfg_dropout_prob > 0:
            drop = torch.rand(B, device=device) < cfg_dropout_prob
            null = self.null_text.expand(B, -1, -1).to(text_tokens)
            text_tokens = torch.where(drop.view(B, 1, 1), null, text_tokens)

        t = torch.randint(0, self.num_timesteps, (B,), device=device)
        z_t, noise = self.q_sample(z0, t)
        v_pred = self.denoiser(z_t, t, text_tokens, lengths,
                               traj_cond=traj_cond, hint=hint, unmasked=unmasked)
        v_tgt = self._v_target(z0, noise, t)

        se = (v_pred - v_tgt).pow(2)
        if hint_weight != 1.0 and hint is not None:
            hinted = (hint[..., POSE_DIM:].amax(dim=-1, keepdim=True) > 0).float()
            w = 1.0 + (hint_weight - 1.0) * hinted
        else:
            w = torch.ones(B, T, 1, device=device)
        if valid is not None:
            w = w * valid.float()
        if min_snr_gamma > 0.0:
            sp1 = 1.0 / (1.0 - self.alphas_cumprod).clamp_min(1e-8)
            wt_all = torch.clamp(sp1, max=min_snr_gamma + 1.0) / sp1
            wt_all = wt_all / wt_all.mean()
            w = w * wt_all[t].view(B, 1, 1)
        if v_norm is None:
            loss = (se * w).sum() / (w.sum() * (loss_channels or se.shape[-1])).clamp_min(1.0)
        else:
            loss = (se * w).sum() / (v_norm * (loss_channels or se.shape[-1]))
        out = {'loss': loss}

        conf = self.alphas_cumprod[t].view(-1, 1, 1)
        x0p_all = None
        if vel_loss_weight > 0 and loss_channels is not None and z0.shape[-1] > loss_channels and T > 1:
            x0p_all = self._v_to_x0(z_t, v_pred, t)
            dv = (x0p_all[:, 1:, loss_channels:] - x0p_all[:, :-1, loss_channels:]) - (
                z0[:, 1:, loss_channels:] - z0[:, :-1, loss_channels:])
            ve = dv.float().pow(2).mean(-1, keepdim=True)
            vw = conf.expand(-1, T - 1, 1) if valid is None else (valid[:, 1:] & valid[:, :-1]).float() * conf
            vel_loss = (ve * vw).sum() / vw.sum().clamp_min(1.0)
            out['vel_loss'] = vel_loss.detach()
            out['loss'] = out['loss'] + vel_loss_weight * vel_loss
        feats = None
        if (pos_fn is not None or decode_fn is not None) and pos_loss_weight > 0 and hint is not None:
            bh = B if hinted_rows is None else int(hinted_rows)
            m5 = hint[:bh, :, POSE_DIM:]
            if True:        # (no host sync: with no hinted frame the weights below are all 0 and so is the loss)
                x0p = self._v_to_x0(z_t[:bh], v_pred[:bh], t[:bh]) if x0p_all is None else x0p_all[:bh]
                if pos_fn is None:
                    feats = decode_fn(x0p)                 # (bh,T,263) normalised
                    pos = feats.new_zeros(*feats.shape[:2], len(HINT_JOINTS), 3)
                    pos[..., 0, 1] = feats[..., 3]
                    for s, j in enumerate(HINT_JOINTS[1:], start=1):
                        pos[..., s, :] = feats[..., joint_channels(j)]
                else:
                    pos = pos_fn(x0p)
                cw = HINT_COORDS if pos_coords is None else pos_coords
                cw = cw.to(device=pos.device, dtype=torch.float32)
                tgt5 = hint[:bh, :, :POSE_DIM].reshape(*m5.shape, 3)
                pe = ((pos.float() - tgt5.float()) ** 2 * cw).sum(-1) / cw.sum(-1)
                pw = m5 * conf[:bh] if valid is None else m5 * valid[:bh].float() * conf[:bh]
                pos_loss = (pe * pw).sum() / (pw.sum().clamp_min(1.0) if pos_norm is None else pos_norm)
                out['pos_loss'] = pos_loss.detach()
                out['loss'] = out['loss'] + pos_loss_weight * pos_loss
        if decode_fn is not None and root_loss_weight > 0 and traj_cond is not None:
            if feats is None:
                feats = decode_fn(self._v_to_x0(z_t, v_pred, t))
            re = (smooth_fn(feats[..., :4].float()) - traj_cond.float()).pow(2).mean(-1, keepdim=True)
            rw = valid.float() * conf
            root_loss = (re * rw).sum() / rw.sum().clamp_min(1.0)
            out['root_loss'] = root_loss.detach()
            out['loss'] = out['loss'] + root_loss_weight * root_loss
        return out

    @torch.no_grad()
    def sample(self, text_tokens, lengths, num_steps=50, guidance_scale=7.5,
               traj_cond=None, hint=None, noise=None, carve=None):
        """Deterministic DDIM with classifier-free guidance on the text, from noise (B,T,latent) when given.
        carve: a projection of the clean estimate (B,T,latent), in place, at every step -- the step then goes on from
        the projected estimate along the state's own line (its noise read against that estimate)."""
        B = text_tokens.shape[0]
        T = max(lengths)
        device = text_tokens.device
        z = torch.randn(B, T, self.latent_dim, device=device) if noise is None else noise.to(device).clone()
        for i, l in enumerate(lengths):
            if l < T:
                z[i, l:] = 0.0
        steps = torch.linspace(self.num_timesteps - 1, 0, num_steps,
                               device=device).long()
        null = self.null_text.expand(B, -1, -1).to(text_tokens)
        cat = lambda a: None if a is None else torch.cat([a, a], 0)
        for idx in range(len(steps)):
            t = steps[idx].expand(B)
            if guidance_scale == 1.0:
                v = self.denoiser(z, t, text_tokens, lengths,
                                  traj_cond=traj_cond, hint=hint)
            else:
                v_both = self.denoiser(
                    torch.cat([z, z], 0), torch.cat([t, t], 0),
                    torch.cat([text_tokens, null], 0), lengths + lengths,
                    traj_cond=cat(traj_cond), hint=cat(hint))
                v_c, v_u = v_both[:B], v_both[B:]
                v = v_u + guidance_scale * (v_c - v_u)
            z0 = self._v_to_x0(z, v, t).clamp(-6, 6)
            if carve is None:
                eps = self._v_to_eps(z, v, t)
            else:
                carve(z0)
                a_t = self.alphas_cumprod[steps[idx]].view(1, 1, 1)
                eps = (z - a_t.sqrt() * z0) / (1 - a_t).clamp(min=1e-8).sqrt()
            if idx + 1 < len(steps):
                a_prev = self.alphas_cumprod[steps[idx + 1]].view(1, 1, 1)
                z = a_prev.sqrt() * z0 + (1 - a_prev).clamp(min=0).sqrt() * eps
            else:
                z = z0
            for i, l in enumerate(lengths):
                if l < T:
                    z[i, l:] = 0.0
        return z
