import numpy as np
import scipy.sparse as sp
import os

OUT_DIR = "."

def lift_poly(p_val, L):
    if p_val < 0: return np.zeros((L, L), dtype=np.uint8)
    mat = np.roll(np.eye(L, dtype=np.uint8), p_val % L, axis=1)
    return mat % 2

def build_lp_matrix(shift_matrix, L, name):
    r, c = shift_matrix.shape
    A_poly = np.empty((r, c), dtype=object)
    for i in range(r):
        for j in range(c):
            A_poly[i, j] = lift_poly(shift_matrix[i, j], L)
            
    B_poly = np.empty((c, r), dtype=object)
    for i in range(c):
        for j in range(r):
            B_poly[i, j] = A_poly[j, i].T  
            
    Hx_left = np.zeros((r*c*L, c*c*L), dtype=np.uint8)
    for i in range(r): 
        for j in range(c):
            for u in range(c):
                Hx_left[(i*c+u)*L:(i*c+u+1)*L, (j*c+u)*L:(j*c+u+1)*L] = A_poly[i, j]
    Hx_right = np.zeros((r*c*L, r*r*L), dtype=np.uint8)
    for i in range(r): 
        for u in range(c):
            for v in range(r):
                Hx_right[(i*c+u)*L:(i*c+u+1)*L, (i*r+v)*L:(i*r+v+1)*L] = B_poly[u, v]
    Hx = np.hstack([Hx_left, Hx_right])
    
    Hz_left = np.zeros((c*r*L, c*c*L), dtype=np.uint8)
    for i in range(c):
        for u in range(r):
            for v in range(c):
                Hz_left[(i*r+u)*L:(i*r+u+1)*L, (i*c+v)*L:(i*c+v+1)*L] = B_poly[v, u].T
    Hz_right = np.zeros((c*r*L, r*r*L), dtype=np.uint8)
    for i in range(c):
        for j in range(r):
            for u in range(r): 
                Hz_right[(i*r+u)*L:(i*r+u+1)*L, (j*r+u)*L:(j*r+u+1)*L] = A_poly[j, i].T
    Hz = np.hstack([Hz_left, Hz_right])
    
    print(f"Generated {name}: L={L}, n={Hx.shape[1]}")
    sp.save_npz(f"{OUT_DIR}/{name}_hx.npz", sp.csr_matrix(Hx))
    sp.save_npz(f"{OUT_DIR}/{name}_hz.npz", sp.csr_matrix(Hz))

def lift_bivariate(poly_str, Lx, Ly):
    mat = np.zeros((Lx*Ly, Lx*Ly), dtype=np.uint8)
    if poly_str.strip() == '0': return mat
    for term in poly_str.split('+'):
        term = term.strip()
        if not term: continue
        xp, yp = 0, 0
        if term != '1':
            if 'x' in term:
                parts = term.split('y')
                xpt = parts[0].replace('x', '').replace('^', '').strip()
                xp = 1 if xpt == '' else int(xpt)
                if len(parts) > 1:
                    ypt = parts[1].replace('^', '').strip()
                    yp = 1 if ypt == '' else int(ypt)
            elif 'y' in term:
                ypt = term.replace('y', '').replace('^', '').strip()
                yp = 1 if ypt == '' else int(ypt)
        mat += np.kron(np.roll(np.eye(Lx, dtype=np.uint8), xp % Lx, axis=1),
                       np.roll(np.eye(Ly, dtype=np.uint8), yp % Ly, axis=1))
    return mat % 2

def build_bb_matrix(name, a_str, b_str, Lx, Ly):
    A = lift_bivariate(a_str, Lx, Ly)
    B = lift_bivariate(b_str, Lx, Ly)
    Hx = np.hstack([A, B])
    Hz = np.hstack([B.T, A.T])
    print(f"Generated BB {name}: Lx={Lx}, Ly={Ly}, n={Hx.shape[1]}")
    sp.save_npz(f"{OUT_DIR}/{name}_hx.npz", sp.csr_matrix(Hx))
    sp.save_npz(f"{OUT_DIR}/{name}_hz.npz", sp.csr_matrix(Hz))

# Oratomic Base Shifts
lp_3_5_20_shifts = np.array([
    [0, 0, 0, 0, 0],
    [0, 14, 19, 11, 26],
    [0, 13, 2, 15, 21]
])
lp_3_7_16_shifts = np.array([
    [29, 21, 31, 15, 37, 25, 27],
    [13, 25, 19, 26, 11, 18, 29],
    [31, 2, 27, 32, 41, 41, 18]
])
lp_3_7_20_shifts = np.array([
    [0, 71, 73, 68, 33, 50, 47],
    [38, 39, 60, 26, 18, 1, 23],
    [73, 6, 5, 42, 20, 22, 73]
])
lp_3_7_24_shifts = np.array([
    [57, 75, 42, 80, 7, 67, 27],
    [57, 73, 34, 12, 27, 50, 87],
    [21, 53, 70, 18, 1, 3, 18]
])

if __name__ == '__main__':
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else 'all'
    
    if target in ['lp35_20', 'all']:
        for L in [33, 44, 55, 66, 77, 88]: 
            build_lp_matrix(lp_3_5_20_shifts, L, f"lp3_5_20_L{L}")
    
    if target in ['lp37_16', 'all']:
        for L in [45, 60, 75, 90, 105, 120]:
            build_lp_matrix(lp_3_7_16_shifts, L, f"lp3_7_16_L{L}")
        
    if target in ['lp37_20', 'all']:
        for L in [75, 90, 105, 120, 135, 150]:
            build_lp_matrix(lp_3_7_20_shifts, L, f"lp3_7_20_L{L}")
        
    if target in ['lp37_24', 'all']:
        for L in [91, 105, 119, 133, 147, 161]:
            build_lp_matrix(lp_3_7_24_shifts, L, f"lp3_7_24_L{L}")
        
    if target in ['bb18', 'all']:
        for Lx, Ly in [(31, 4), (46, 6), (62, 8), (77, 10), (93, 12), (108, 14)]:
            build_bb_matrix(f"bb18_Lx{Lx}_Ly{Ly}", "1 + x^6y + x^27", "y^2 + x^15y^3 + x^24", Lx, Ly)
