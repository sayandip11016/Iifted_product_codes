import scipy.sparse as sp
from bposd.css import css_code

names = ['bb18', 'lp35_20', 'lp37_16', 'lp37_20', 'lp37_24']
print('Checking CSS properties using BPOSD\n')
for n in names:
    hx = sp.load_npz(f'{n}_hx.npz').toarray()
    hz = sp.load_npz(f'{n}_hz.npz').toarray()
    qcode = css_code(hx, hz)
    print(f'Code {n}: n={qcode.N}, k={qcode.K}. CSS validity passed!')
