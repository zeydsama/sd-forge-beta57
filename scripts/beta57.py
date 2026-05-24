"""sd-forge-beta57: standalone scheduler extension for forge-neo.

Adds the RES4LYF ``beta57`` sigma scheduler - the Beta-distribution-PPF
schedule with the alpha/beta knobs hard-pinned at the RES4LYF defaults
(``alpha = 0.5``, ``beta = 0.7``).

Upstream reference
------------------
``RES4LYF/sigmas.py`` line 1421::

    if scheduler == "beta57":
        sigmas = comfy.samplers.beta_scheduler(
            model_sampling, total_steps, alpha=0.5, beta=0.7
        ).cpu()

That is the same math as forge-neo's built-in ``Beta`` scheduler in
``modules/sd_schedulers.py`` - the only difference is that the
upstream ``Beta`` reads ``alpha`` / ``beta`` from
``shared.opts.beta_dist_alpha`` / ``beta_dist_beta``, while ``beta57``
hard-codes them so the curve is stable regardless of UI option
changes.

Source: https://github.com/ClownsharkBatwing/RES4LYF
"""

from __future__ import annotations

import logging
import traceback

import torch

logger = logging.getLogger("sd-forge-beta57")


def _beta57_scheduler(n, sigma_min, sigma_max, inner_model, device):
    """Compute the RES4LYF ``beta57`` sigma schedule.

    Parameters mirror forge-neo's ``beta_scheduler`` exactly so that the
    same dispatch path inside ``KDiffusionSampler`` works without
    modification (``need_inner_model=True`` causes forge-neo to pass the
    underlying predictor in as ``inner_model``).
    """
    # ``numpy`` and ``scipy`` ship with the WebUI; both are required by
    # the upstream ``beta_scheduler`` too.
    import numpy as np
    from scipy import stats

    alpha = 0.5
    beta = 0.7

    total_timesteps = len(inner_model.sigmas) - 1
    ts = 1 - np.linspace(0, 1, n, endpoint=False)
    ts = np.rint(stats.beta.ppf(ts, alpha, beta) * total_timesteps)

    sigs = []
    last_t = -1
    for t in ts:
        if t != last_t:
            sigs += [float(inner_model.sigmas[int(t)])]
        last_t = t
    sigs += [0.0]
    return torch.FloatTensor(sigs).to(device)


def _register() -> None:
    try:
        from modules import sd_schedulers
    except Exception as exc:  # pragma: no cover - WebUI not loaded
        logger.error("sd-forge-beta57: could not import sd_schedulers: %s", exc)
        return

    Scheduler = sd_schedulers.Scheduler
    existing = {s.name for s in sd_schedulers.schedulers}
    if "beta57" in existing:
        # Either an older copy of this extension or the bigger
        # ``sd-forge-res4lyf`` extension already added it.
        logger.info("sd-forge-beta57: scheduler 'beta57' already registered; skipping.")
        return

    sch = Scheduler(
        "beta57",
        "Beta57 (RES4LYF)",
        _beta57_scheduler,
        need_inner_model=True,
    )

    sd_schedulers.schedulers.append(sch)
    sd_schedulers.schedulers_map[sch.name] = sch
    if sch.label:
        sd_schedulers.schedulers_map[sch.label] = sch

    logger.info("sd-forge-beta57: registered scheduler 'beta57' as 'Beta57 (RES4LYF)'.")


# Run registration at import time.
try:
    _register()
except Exception as exc:  # pragma: no cover - extension boot guard
    logger.error("sd-forge-beta57: registration failed: %s", exc)
    logger.debug(traceback.format_exc())
