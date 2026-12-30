"""Auditoría de cifras de la sec. 5.4 y del cuadro tab:Jstars de la v22 contra los perfiles del servidor."""
import sys, numpy as np
sys.path.insert(0, '/tmp/w/steep/mod')
from dm_spikes.stellar import chatzopoulos2015_nsc as c
from scipy.optimize import brentq
D='../../data/stars/'
a=np.loadtxt(D+'perfiles_sens_nfw.txt',skiprows=1); st=np.loadtxt(D+'perfil_nscsteep_nfw.txt',skiprows=1)[:,1]
r,none,nsc,grow,x001,x05,x2=a.T
def at(y,x): return np.exp(np.interp(np.log(x),np.log(r),np.log(y)))
chk=[]
def ok(name,val,ref,tol): chk.append((name,val,ref,abs(val/ref-1)<=tol))
for x,ref in [(1e-3,90),(1e-2,100),(0.1,100),(1,40)]: ok(f'none/nsc @{x}',at(none,x)/at(nsc,x),ref,0.06)
ok('grow/none @0.1',at(grow,0.1)/at(none,0.1),1.018,0.002)
for x,ref in [(1,1.7),(10,7.5),(100,11),(1000,2)]: ok(f'grow/none @{x}',at(grow,x)/at(none,x),ref,0.06)
for y,ref,n in [(x001,2.8,'x0.01'),(x05,62,'x0.5'),(x2,158,'x2'),(st,145,'steep')]: ok(f'none/{n} @0.1',at(none,0.1)/at(y,0.1),ref,0.02)
ok('none/steep @1e-3',at(none,1e-3)/at(st,1e-3),250,0.02)
G=4.301e-3; M=4.3e6; rs=8500; rhos=4*0.0062*2/3
mdm=lambda x: 4*np.pi*rhos*rs**3*(np.log(1+x/rs)-x/(rs+x)/1)  # NFW enclosed
s0=c()
ri0=brentq(lambda x: x*mdm(x)-M*0.1,0.1,100); ok('r_i(0.1 pc) sin estrellas',ri0,8,0.05)
ok('M_DM(<8pc)',mdm(8),6e4,0.1); ok('M*(<8pc)',s0.enclosed_mass(8),2e7,0.15)
ri1=brentq(lambda x: x*(mdm(x)+s0.enclosed_mass(x))-M*0.01,1e-3,100); ri2=brentq(lambda x: x*mdm(x)-M*0.01,1e-3,100)
print('r_i(0.01 pc): sin estrellas %.2f pc, con estrellas %.2f pc; M_DM ratio %.0f'%(ri2,ri1,mdm(ri2)/mdm(ri1)))
for n,v,rf,good in chk: print(('OK ' if good else 'XX ')+f'{n}: {v:.4g} (texto {rf})')
