import numpy as np
import scipy.sparse as sp
import os

OUT_DIR = "/Users/sayandipdhara/Desktop/lifted_product_deform/codes"
os.makedirs(OUT_DIR, exist_ok=True)

def lift_poly(p_val, L):
    if p_val < 0: return np.zeros((L, L), dtype=np.uint8)
    mat = np.roll(np.eye(L, dtype=np.uint8), p_val % L, axis=1)
    return mat % 2

def build_LP_family_member(shift_matrix, L, name):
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
    
    dot = (Hx @ Hz.T) % 2
    assert not np.any(dot), f"Hx Hz.T != 0 for {name}!"
    
    print(f"Generated {name}: L={L}, n={Hx.shape[1]}")
    sp.save_npz(f"{OUT_DIR}/{name}_hx.npz", sp.csr_matrix(Hx))
    sp.save_npz(f"{OUT_DIR}/{name}_hz.npz", sp.csr_matrix(Hz))

# Oratomic lp37_20 base polynomials
base_shifts = np.array([
    [0, 71, 73, 68, 33, 50, 47],
    [38, 39, 60, 26, 18, 1, 23],
    [73, 6, 5, 42, 20, 22, 73]
])

for L in [20, 40, 60, 80]:
    name = f"lp37_family_L{L}"
    build_LP_family_member(base_shifts, L, name)
