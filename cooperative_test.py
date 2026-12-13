"""Compare independent adjacent increments with a shared-ratio restriction."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from cooperative_model import (HOLDOUT_SEED, N, P_RANGE, RHO, SEEDS, V_RANGE,
                               CooperativeMLP, heldout, optimal_common_ratios, reference)


def run(output):
    rng = np.random.default_rng(HOLDOUT_SEED)
    v = rng.uniform(*V_RANGE, 1024)
    p = rng.uniform(*P_RANGE, v.size)
    true_h, true_speed, _ = reference(v, p)
    h, speed, width = optimal_common_ratios(v, p)
    control = dict(H_max=float(np.max(abs(h-true_h))),
                   speed_max=float(np.max(abs(speed-true_speed))),
                   width_max=float(np.max(width)))
    model = CooperativeMLP(SEEDS[0])
    report = dict(N=int(N), rho=RHO, w=0., pw=0., training=model.stats,
                  multiple_log_ratios=heldout(model), optimal_common_log_ratio=control)
    output.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, indent=2)
    (output / "cooperative_test.json").write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent/"results"/"cooperative_fc")
    with threadpool_limits(limits=1):
        run(parser.parse_args().output)
