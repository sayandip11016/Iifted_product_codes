import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from numpy.random import SeedSequence
from scipy.stats import bootstrap
from bposd.css import css_code
import scipy.sparse as sparse
try:
    from ldpc import BpOsdDecoder
except ImportError:
    from ldpc import bposd_decoder as BpOsdDecoder
import csv

def load_lp_family(name):
    Hx = sparse.load_npz(f"{name}_hx.npz").toarray()
    Hz = sparse.load_npz(f"{name}_hz.npz").toarray()
    qcode = css_code(Hx, Hz)
    qcode.test()
    return Hx, qcode.lx.toarray(), qcode.N

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name', type=str, help='Code name e.g. lp37_family_L20')
    parser.add_argument('--runs', type=int, default=1000, help='Number of trials')
    parser.add_argument('--run_number', type=int, default=0, help='Parallel job ID')
    args = parser.parse_args()

    name = args.name
    num_trials = args.runs
    run_number = args.run_number

    error_rates = np.linspace(0.01, 0.15, 15)

    print(f"[INFO] Loading {name} ...")
    Hx, lx, num_qubits_final = load_lp_family(name)
    print(f"Code: n={num_qubits_final}, Hx shape={Hx.shape}")

    seed_file = f"master_seed_single_{name}.txt"
    if not os.path.exists(seed_file):
        seed_val = int(SeedSequence(12345).generate_state(1)[0])
        with open(seed_file, "w") as f: f.write(f"{seed_val}\n")
    else:
        with open(seed_file) as f: seed_val = int(f.readline().strip())
    
    master_seq = SeedSequence(seed_val)
    total_trials = num_trials * len(error_rates)
    child_seeds = master_seq.spawn(total_trials)
    
    with open(f"run_{run_number}_bp_osd_seedinfo_{name}.json", "w") as f:
        json.dump({
            "run_number": run_number,
            "master_seed": seed_val,
            "system_size": {"name": name},
            "total_trials": total_trials
        }, f, indent=2)

    trial_log_filename = f'trial_logical_failures_bp_osd_N_{num_qubits_final}_{name}_run{run_number}.csv'
    trial_log_file = open(trial_log_filename, 'w', newline='')
    trial_writer = csv.writer(trial_log_file)
    trial_writer.writerow(["Physical Z Error Rate","Logical Failure"])

    summary_list = []
    trial_seed_index = 0

    for error_rate in error_rates:
        print(f"[INFO] Sampling error_rate={error_rate:.4f} ...")
        trial_outcomes = np.empty(num_trials, dtype=np.uint8)

        # Initialize decoder ONCE outside the loop for extreme efficiency boost
        decoder = BpOsdDecoder(
            Hx,
            error_rate=float(error_rate),
            bp_method='product_sum',
            max_iter=100,
            schedule='serial',
            osd_method='osd_e',
            osd_order=8
        )

        for trial in range(num_trials):
            trial_seq = child_seeds[trial_seed_index]
            trial_seed_index += 1
            rng = np.random.default_rng(trial_seq)
            
            # Infinite bias Z error model
            z_error = (rng.random(num_qubits_final) < error_rate).astype(np.uint8)
            syndrome = (Hx @ z_error) % 2
            
            correction = decoder.decode(syndrome)
            if correction is None:
                logical_fail = 1
            else:
                residual = (correction + z_error) % 2
                logical_fail = int((lx @ residual % 2).any())
            
            trial_outcomes[trial] = logical_fail
            trial_writer.writerow([error_rate, logical_fail])
            
        mean_ler = trial_outcomes.mean()
        try:
            bs = bootstrap((trial_outcomes,), np.mean, n_resamples=499, confidence_level=0.95, method='BCa')
            bootstrap_err = bs.standard_error
        except Exception:
            bootstrap_err = 0.0
            
        summary_list.append([error_rate, mean_ler, bootstrap_err])
        print(f"Error rate {error_rate:.3f}: LER = {mean_ler:.5e} ± {bootstrap_err:.2e}")
        del trial_outcomes

    trial_log_file.close()

    summary_df = pd.DataFrame(summary_list, columns=[
        'Physical Z Error Rate', 'Logical Error Rate', 'Bootstrap Standard Error'
    ])
    csv_filename = f'error_rates_periodic_bp_osd_N_{num_qubits_final}_{name}_run{run_number}_infz.csv'
    summary_df.to_csv(csv_filename, index=False)
    print(f"[INFO] BP-OSD summary data saved to {csv_filename}")
    print(f"[INFO] Per-trial results saved to {trial_log_filename}") 

if __name__ == '__main__':
    main()
