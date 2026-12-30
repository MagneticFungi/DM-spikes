import numpy as np, glob, json, math, sys
G=4.30091e-3
def ana(d, label):
    fs=sorted(glob.glob(d+'/*iter_*.npz')); 
    if len(fs)<2: print(label,'iters',len(fs)); return None
    a=np.load(fs[0],allow_pickle=True); b=np.load(fs[-1],allow_pickle=True)
    c=json.loads(str(b['config_json'])); M=c['M_bh']; p=c['density']['parameters']
    Mh=p.get('total_mass'); A=p.get('scale_radius')
    K=Mh/(2*math.pi*A**2); Rsp=0.1234*math.sqrt(M/K)
    r=b['radii']; x=r/Rsp; q=b['rho_prime']/a['rho_prime']
    out=[label,'M/Mh=%.2e'%(M/Mh),'Rsp=%.3g pc'%Rsp,'Rsp/a=%.3g'%(Rsp/A),'iters=%d'%len(fs),'last change=%.1e'%float(b['max_relative_density_change'])]
    for f in (1e-4,1e-2,0.1,0.3,0.5):
        i=np.argmin(abs(np.log(x/f))); out.append('%g:%.4f'%(f,q[i]))
    print(' '.join(out)); return x,q
if __name__=='__main__':
    for d in sys.argv[1:]: ana(d,d.split('/')[-1])
