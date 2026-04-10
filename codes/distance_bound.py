import numpy as np
import scipy.sparse as sp
from bposd.css import css_code
from ldpc import bposd_decoder

def get_distance_bound(name, trials=100):
    hx = sp.load_npz(f'{name}_hx.npz').toarray()
    hz = sp.load_npz(f'{name}_hz.npz').toarray()
    qcode = css_code(hx, hz)
    lx = qcode.lx
    k = qcode.K
    n = qcode.N
    
    d_Z_bound = n
    for _ in range(trials):
        # Sample a random non-zero logical X operator
        c = np.random.randint(0, 2, size=k)
        if np.all(c == 0):
            c[np.random.randint(k)] = 1
        e = (c @ lx) % 2
        
        # We want to find min weight v such that H_x v = 0 and e.v = 1 (mod 2)
        H_ext = np.vstack([hx, e])
        syndrome = np.zeros(H_ext.shape[0], dtype=np.uint8)
        syndrome[-1] = 1
        
        bpd = bposd_decoder(
            H_ext, 
            error_rate=0.1, 
            max_iter=10, 
            bp_method='ms', 
            ms_scaling_factor=0.625,
            osd_method='osd_cs', 
            osd_order=40
        )
        bpd.decode(syndrome)
        v = bpd.osdw_decoding
        if v is not None:
            # verify
            if np.array_equal((H_ext @ v) % 2, syndrome):
                wt = np.sum(v)
                if wt < d_Z_bound:
                    d_Z_bound = wt
                    
    print(f'Code {name}: Estimated d_Z <= {d_Z_bound}')

if __name__ == '__main__':
    for name in ['lp35_20', 'lp37_16', 'lp37_20', 'lp37_24']:
        print(f"Checking {name}...")
        get_distance_bound(name, trials=10)
