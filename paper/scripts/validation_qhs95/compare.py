import sys, json, glob, numpy as np
sys.path.insert(0,'/tmp/w/scripts')
from sigma import *
curves=json.load(open('/tmp/w/papers/fig4a.json'))
curves=[np.array(c) for c in curves if len(c)>100]
curves=sorted(curves,key=lambda c:c[0,1])  # by value at R=1e-4
labels={0.001:0,0.003:1,0.01:2,0.03:3,0.1:4}
for m in [float(x) for x in sys.argv[1:]]:
    f=sys.argv and sorted(glob.glob(f'/tmp/w/runs/m{m:g}_it*.npz'))[-1]
    d=np.load(f); g=make_rho(d['r'],d['rho'])
    c=curves[labels[m]]
    print(f'M_bh={m}  file={f.split("/")[-1]}')
    for lR in [-4,-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0]:
        R=10**lR; ours=np.log10(project(g,R)); i=np.argmin(abs(c[:,0]-lR))
        pub=np.interp(lR,c[:,0],c[:,1])
        print(f'  logR={lR:5.1f}  QHS={pub:7.3f}  nuestro={ours:7.3f}  dif={ours-pub:+.3f} dex  (x{10**(ours-pub):.3f})')
