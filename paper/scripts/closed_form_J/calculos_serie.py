import mpmath as mp
mp.mp.dps=30
def pars(g):
    b=mp.pi*(2-g)/mp.beta(1/(2-g),1.5)
    lam=(2/(4-g))**(1/(2-g))*mp.sqrt((2-g)/(4-g))
    beta=(6-g)/(2*(2-g)); nu=(4-g)/(2*(2-g)); p=(6-g)/(4-g)
    k=2*(1-1/(b*lam))
    return b,lam,beta,nu,p,k
def term(n,p,k,eta=0):
    t=mp.gamma(p+n)/(mp.factorial(n)*mp.gamma(p))*k**n*mp.beta((p+n)/2+1,0.5)
    a,c=n/2+1,(p+n+3)/2
    return t*(mp.beta(a,c)-(mp.betainc(a,c,0,eta) if eta>0 else 0))
def alpha(g,N=400):
    b,lam,beta,nu,p,k=pars(g)
    X=mp.fsum(term(n,p,k) for n in range(N))
    A=(X/mp.sqrt(mp.pi)*mp.gamma(beta)/mp.gamma(beta-1.5)*(2/b)**((6-g)/(4-g))*(4*mp.pi/((3-g)*(2-g)))**((g-3)/(4-g)))**((4-g)/(g-3)**2)
    return A,X,k,b*lam
for g in [0.05,0.2,0.4,0.6,0.8,1.0,1.2,1.4,1.95]:
    A,X,k,bl=alpha(g); print(g,'alpha=%.4f'%A,'kappa=%.4f'%k,'b*lam=%.4f'%bl)
# truncation: terms needed for rel tol 1e-6, 1e-10 for eta=0
for g in [0.05,1.0,1.95]:
    b,lam,beta,nu,p,k=pars(g)
    tot=mp.fsum(term(n,p,k) for n in range(600)); s=0
    out=[]
    for n in range(600):
        s+=term(n,p,k)
        for tol in (1e-4,1e-6,1e-10):
            if abs(1-s/tot)<tol and tol not in [o[0] for o in out]: out.append((tol,n))
    print('gamma',g,'nmax for tol',out, 'n=0 share %.3f'%(term(0,p,k)/tot))

print('--- g comparisons')
for g in [0.5,1.0,1.5]:
    b,lam,beta,nu,p,k=pars(g); gsp=(9-2*g)/(4-g)
    X0=mp.fsum(term(n,p,k) for n in range(60))
    worst0=0;worst3=0
    for eta in [0.01,0.05,0.1,0.2,0.3,0.5,0.7]:
        ge=mp.fsum(term(n,p,k,eta) for n in range(60))/X0
        d0=(1-eta)**gsp/ge-1; d3=(1-eta)**3/ge-1
        print(g,eta,'g=%.4f'%ge,'rel(order0)=%+.3f'%d0,'rel(GS cubic)=%+.3f'%d3)
