import numpy as np
import scipy.sparse as sp
import os

OUT_DIR = "/Users/sayandipdhara/Desktop/lifted_product_deform/codes"
os.makedirs(OUT_DIR, exist_ok=True)

def lift_poly(poly_str, L):
    if poly_str.strip() == '0': return np.zeros((L, L), dtype=np.uint8)
    terms = poly_str.split('+')
    mat = np.zeros((L, L), dtype=np.uint8)
    for term in terms:
        term = term.strip()
        if not term: continue
        if term == '1' or term == 'x0' or term == 'x^0':
            p = 0
        else:
            p = int(term.replace('x^', 'x').replace('x', ''))
        mat += np.roll(np.eye(L, dtype=np.uint8), p, axis=1)
    return mat % 2

def build_LP_code(matrix_str, L, r, c, name):
    lines = matrix_str.strip().split('\n')
    A_poly = np.empty((r, c), dtype=object)
    for i, line in enumerate(lines):
        terms = line.split()
        for j, term in enumerate(terms):
            A_poly[i, j] = lift_poly(term, L)
            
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
    
    print(f"{name}: n={Hx.shape[1]}, k>=..., d<=...")
    sp.save_npz(f"{OUT_DIR}/{name}_hx.npz", sp.csr_matrix(Hx))
    sp.save_npz(f"{OUT_DIR}/{name}_hz.npz", sp.csr_matrix(Hz))
    np.savetxt(f"{OUT_DIR}/{name}_hx.txt", Hx, fmt='%d')
    np.savetxt(f"{OUT_DIR}/{name}_hz.txt", Hz, fmt='%d')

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
        
        mat += np.kron(np.roll(np.eye(Lx, dtype=np.uint8), xp, axis=1),
                       np.roll(np.eye(Ly, dtype=np.uint8), yp, axis=1))
    return mat % 2

def build_BB_code(a_str, b_str, Lx, Ly, name):
    A = lift_bivariate(a_str, Lx, Ly)
    B = lift_bivariate(b_str, Lx, Ly)
    Hx = np.hstack([A, B])
    Hz = np.hstack([B.T, A.T])
    assert not np.any((Hx @ Hz.T) % 2)
    sp.save_npz(f"{OUT_DIR}/{name}_hx.npz", sp.csr_matrix(Hx))
    sp.save_npz(f"{OUT_DIR}/{name}_hz.npz", sp.csr_matrix(Hz))
    np.savetxt(f"{OUT_DIR}/{name}_hx.txt", Hx, fmt='%d')
    np.savetxt(f"{OUT_DIR}/{name}_hz.txt", Hz, fmt='%d')

build_LP_code('''
1 1 1 1 1
1 x14 x19 x11 x26
1 x13 x2 x15 x21
''', 33, 3, 5, 'lp35_20')

build_LP_code('''
x29 x21 x31 x15 x37 x25 x27
x13 x25 x19 x26 x11 x18 x29
x31 x2 x27 x32 x41 x41 x18
''', 45, 3, 7, 'lp37_16')

build_LP_code('''
1 x71 x73 x68 x33 x50 x47
x38 x39 x60 x26 x18 x1 x23
x73 x6 x5 x42 x20 x22 x73
''', 75, 3, 7, 'lp37_20')

build_LP_code('''
x57 x75 x42 x80 x7 x67 x27
x57 x73 x34 x12 x27 x50 x87
x21 x53 x70 x18 x1 x3 x18
''', 91, 3, 7, 'lp37_24')

build_BB_code("1 + x^6y + x^27", "y^2 + x^15y^3 + x^24", 31, 4, 'bb18')
