import os
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import scipy.sparse as sparse
from bposd.css import css_code

from lp_threshold_sim import css_decode_sim, wilson_halfwidth, _run_chunk

# Manual sim parameters
TARGET_RUNS = 1000
BP_METHOD = 'product_sum'
MS_SCALING = 0.625
OSD_METHOD = 'osd_cs'
OSD_ORDER = 8
MAX_ITER = 50
CHANNEL_UPDATE = None
HADAMARD_ROTATE = 0
HAD_SECTOR1_LEN = 0
APPLY_DEFORMED_ERROR = False
APPLY_STATIC_DEFORMATION = False
P_DEFORM = 0.0
Q_DEFORM = 0.0
ERROR_BAR_PRECISION_CUTOFF = 1e-3
OUTPUT_ROOT = 'results_scaling'
SEED_BASE = 42

def load_lp_code(name):
    print(f"Loading '{name}' LP code matrices...")
    Hx = sparse.load_npz(f"{name}_hx.npz").toarray()
    Hz = sparse.load_npz(f"{name}_hz.npz").toarray()
    qcode = css_code(Hx, Hz)
    return Hx, Hz, qcode.lx.toarray(), qcode.lz.toarray(), qcode.N

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name', type=str, help='Code name, e.g. bb18, lp35_20')
    parser.add_argument('--bias', type=float, default=1.0, help='Bias ratio eta (default 1.0)')
    args = parser.parse_args()
    
    name = args.name
    eta = args.bias
    target_runs = int(TARGET_RUNS)

    # Evaluate error rates
    error_rates = np.linspace(0.01, 0.25, 10)
    results = []

    Hx_def, Hz_def, lx_def, lz_def, n = load_lp_code(name)

    print(f"Starting sweep: {name} | eta = {eta} | target runs = {target_runs}")

    for error_rate in error_rates:
        sim_input_base = {
            'error_rate': error_rate,
            'target_runs': target_runs,
            'bp_method': BP_METHOD,
            'ms_scaling_factor': MS_SCALING,
            'osd_method': OSD_METHOD,
            'osd_order': OSD_ORDER,
            'xyz_error_bias': [1.0, 1.0, eta],
            'hadamard_rotate': HADAMARD_ROTATE,
            'hadamard_rotate_sector1_length': HAD_SECTOR1_LEN,
            'channel_update': CHANNEL_UPDATE,
            'max_iter': MAX_ITER,
            'tqdm_disable': True,
            'run_sim': True,
            'error_bar_precision_cutoff': ERROR_BAR_PRECISION_CUTOFF,
            'p': P_DEFORM,
            'q': Q_DEFORM,
            'apply_deformed_error': APPLY_DEFORMED_ERROR,
            'apply_static_error_deformation': APPLY_STATIC_DEFORMATION,
            'static_deformation_map_data': None
        }

        max_workers = max(1, int(os.getenv('SLURM_CPUS_PER_TASK', '4')))
        parts = np.array_split(np.arange(target_runs), max_workers)
        runs_per_chunk = [len(p) for p in parts if len(p) > 0]

        base_seed = int(SEED_BASE + n + int(eta) + int(error_rate * 1000))
        ss = np.random.SeedSequence(base_seed)
        child_seeds = [int(c.generate_state(1, dtype=np.uint32)[0]) for c in ss.spawn(len(runs_per_chunk))]

        total_success = 0
        total_runs_done = 0

        with ProcessPoolExecutor(max_workers=len(runs_per_chunk)) as ex:
            futs = [
                ex.submit(_run_chunk, Hx_def, Hz_def, lx_def, lz_def, sim_input_base, shots, wseed)
                for shots, wseed in zip(runs_per_chunk, child_seeds)
            ]
            for fut in as_completed(futs):
                succ, cnt = fut.result()
                total_success += succ
                total_runs_done += cnt

        ler = 1.0 - (total_success / total_runs_done) if total_runs_done > 0 else 1.0
        ler_eb = wilson_halfwidth(ler, total_runs_done)

        results.append({
            'Physical Z Error Rate': error_rate,
            'Logical Error Rate': ler,
            'Wilson Error Bar': ler_eb,
        })
        print(f"  [{error_rate:.4f}] -> LER={ler:.6e} ± {ler_eb:.6e}")

    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    csv_path = os.path.join(OUTPUT_ROOT, f"{name}_eta{int(eta)}.csv")
    pd.DataFrame(results).to_csv(csv_path, index=False)
    print(f"[WROTE] {csv_path}")

if __name__ == '__main__':
    main()
