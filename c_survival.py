from __future__ import annotations

import jax
import jax.numpy as jnp


def get_bin_discount_factors(bins: jnp.ndarray, gamma: float) -> jnp.ndarray:
    """Compute D_k = sum_{t=b_k}^{b_{k+1}-1} gamma^t."""
    bins = jnp.asarray(bins, dtype=jnp.int32)
    starts = bins[:-1].astype(jnp.float32)
    lengths = (bins[1:] - bins[:-1]).astype(jnp.float32)

    if gamma == 1.0:
        return lengths

    gamma_start = jnp.power(gamma, starts)
    gamma_len = jnp.power(gamma, lengths)
    return gamma_start * (1.0 - gamma_len) / (1.0 - gamma)


def create_perbin_value_fn(
    bins: jnp.ndarray,
    gamma: float,
    add_tail: bool = True,
):
    """Per-bin hazard model value under S(t)=S(b_k) within each bin."""
    bins = jnp.asarray(bins, dtype=jnp.int32)
    K = int(bins.shape[0] - 1)
    H = int(bins[-1])

    bin_discounts = get_bin_discount_factors(bins, gamma)  # (K,)

    @jax.jit
    def value_from_logits(logit0: jnp.ndarray, logits: jnp.ndarray) -> jnp.ndarray:
        B, K_logits = logits.shape
        assert K_logits == K

        log1mp0 = jax.nn.log_sigmoid(-logit0)
        log1mh = jax.nn.log_sigmoid(-logits)

        prefix = jnp.cumsum(log1mh, axis=-1)
        prefix_before = jnp.concatenate(
            [jnp.zeros((B, 1), dtype=logits.dtype), prefix[:, :-1]],
            axis=1,
        )

        logS_start = log1mp0[:, None] + prefix_before
        S_start = jnp.exp(logS_start)

        v = -jnp.sum(S_start * bin_discounts[None, :], axis=-1)

        if add_tail and gamma < 1.0:
            logS_end = log1mp0 + prefix[:, -1]
            S_end = jnp.exp(logS_end)
            v = v - (jnp.power(gamma, H) * S_end) / (1.0 - gamma)

        return v

    return value_from_logits


def create_perbin_nll_fn(bins: jnp.ndarray):
    """Per-bin hazard NLL.

    Convention:
      tau in [0..H]; tau=0 means event at time 0 via p0; tau>0: event belongs to bin containing tau (side='right').
      censor in [0..H]; censor=c credits survival through bins [0..edge-1] where edge = searchsorted(bins, c, 'left').
    """
    bins = jnp.asarray(bins, dtype=jnp.int32)
    K = int(bins.shape[0] - 1)

    @jax.jit
    def nll_from_logits(
        logit0: jnp.ndarray,
        logits: jnp.ndarray,
        is_event: jnp.ndarray,
        tau: jnp.ndarray,
        censor: jnp.ndarray,
    ) -> jnp.ndarray:
        B, K_logits = logits.shape
        assert K_logits == K
        bidx = jnp.arange(B)

        logp0 = jax.nn.log_sigmoid(logit0)
        log1mp0 = jax.nn.log_sigmoid(-logit0)

        logh = jax.nn.log_sigmoid(logits)
        log1mh = jax.nn.log_sigmoid(-logits)

        prefix = jnp.cumsum(log1mh, axis=-1)
        prefix_before = jnp.concatenate(
            [jnp.zeros((B, 1), dtype=logits.dtype), prefix[:, :-1]],
            axis=1,
        )

        tau = jnp.asarray(tau, dtype=jnp.int32)
        censor = jnp.asarray(censor, dtype=jnp.int32)

        # event log-likelihood
        ll_tau0 = logp0
        tau_bin = jnp.searchsorted(bins, tau, side="right") - 1
        tau_bin = jnp.clip(tau_bin, 0, K - 1).astype(jnp.int32)
        ll_event_pos = log1mp0 + prefix_before[bidx, tau_bin] + logh[bidx, tau_bin]
        ll_event = jnp.where(tau == 0, ll_tau0, ll_event_pos)

        # censor log-likelihood
        censor_edge = jnp.searchsorted(bins, censor, side="left")
        censor_edge = jnp.clip(censor_edge, 0, K).astype(jnp.int32)
        surv_bins = jnp.where(
            censor_edge == 0,
            jnp.zeros((B,), dtype=logits.dtype),
            prefix[bidx, censor_edge - 1],
        )
        ll_censor = log1mp0 + surv_bins

        ll = jnp.where(is_event > 0.5, ll_event, ll_censor)
        return -ll

    return nll_from_logits


####### Isaac ####### c-step function

def create_perbin_cstep_loss_fn(
    bins: jnp.ndarray,
    gamma: float,
    expectile: float = 0.5,
    add_tail: bool = True,
):
    bins = jnp.asarray(bins, dtype=jnp.int32)
    bins_f = bins.astype(jnp.float32)
    K = int(bins.shape[0] - 1)
    H_f = bins_f[-1]
    value_from_logits = create_perbin_value_fn(bins, gamma, add_tail=add_tail)

    @jax.jit
    def cstep_loss_from_logits(
        logit0: jnp.ndarray,
        logits: jnp.ndarray,
        t_logit0: jnp.ndarray,
        t_logits: jnp.ndarray,
        is_event: jnp.ndarray,
        censor: jnp.ndarray,
    ) -> jnp.ndarray:
        B, K_logits = logits.shape
        assert K_logits == K

        t_logit0 = jax.lax.stop_gradient(t_logit0)
        t_logits = jax.lax.stop_gradient(t_logits)
        censor = jnp.asarray(censor, dtype=jnp.int32)
        censor_f = censor.astype(jnp.float32)

        # log S_target at every bin boundary b_0..b_K -> (B, K+1)
        log1mp0_t = jax.nn.log_sigmoid(-t_logit0)
        log1mh_t = jax.nn.log_sigmoid(-t_logits)
        logS_nodes = jnp.concatenate(
            [log1mp0_t[:, None], log1mp0_t[:, None] + jnp.cumsum(log1mh_t, axis=-1)],
            axis=1,
        )

        # Shift survival curve by +c on non-uniform log-bins
        t_shift = jnp.clip(bins_f[None, :] - censor_f[:, None], 0.0, H_f)
        logS_shifted = jax.vmap(lambda ts, ls: jnp.interp(ts, bins_f, ls))(t_shift, logS_nodes)

        delta_logS = jnp.minimum(logS_shifted[:, 1:] - logS_shifted[:, :-1], 0.0)
        h_tilde = -jnp.expm1(delta_logS)          # (B, K) in [0, 1]
        S_tilde = jnp.exp(logS_shifted[:, :-1])   # (B, K)

        # Mask bins after censor time c
        censor_edge = jnp.clip(jnp.searchsorted(bins, censor, side="left"), 0, K)
        mask = (jnp.arange(K)[None, :] >= censor_edge[:, None]).astype(logits.dtype)

        # Weighted survival BCE
        bce = -(
            h_tilde * jax.nn.log_sigmoid(logits)
            + (1.0 - h_tilde) * jax.nn.log_sigmoid(-logits)
        )
        per_sample = jnp.sum(mask * S_tilde * bce, axis=-1)

        # IQL-style expectile weight (0.5 => weight 1.0 = Mean)
        if expectile == 0.5:
            w = 1.0
        else:
            v_cur = value_from_logits(
                jax.lax.stop_gradient(logit0),
                jax.lax.stop_gradient(logits),
            )
            v_end = value_from_logits(t_logit0, t_logits)
            if gamma == 1.0:
                v_tilde = -censor_f + v_end
            else:
                gamma_c = jnp.power(gamma, censor_f)
                v_tilde = -(1.0 - gamma_c) / (1.0 - gamma) + gamma_c * v_end
            w = jnp.where(v_tilde >= v_cur, 2.0 * expectile, 2.0 * (1.0 - expectile))

        return (1.0 - is_event) * w * per_sample

    return cstep_loss_from_logits
