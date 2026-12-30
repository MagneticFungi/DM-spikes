import math, numpy as np
G=4.30091e-3; C=299792.458; Msun_GeV=1.115e57; pc_cm=3.0857e18; yr=3.156e7
M=2.6e6; K=35.13; a1=0.1219; D=8500.
Rsp=a1*math.sqrt(M/K); rhoR=K/Rsp; A=rhoR*Rsp**(7/3); RS=2*G*M/C**2
print('Rsp',Rsp,'rhoR',rhoR,'RS',RS)
for r in [0.01,0.2,1.0,Rsp]:
    Mdm=6*math.pi*A*r**(2/3); print('r',r,'M_DM(<r)/M_BH = %.3g'%(Mdm/M))
# orbital periods (Kepler)
km_pc=3.0857e13
for r in [0.001,0.01,1,Rsp]:
    Menc=M+6*math.pi*A*r**(2/3); v=math.sqrt(G*Menc/r); P=2*math.pi*r*km_pc/v/yr; print('P(%g pc)=%.3g yr'%(r,P))
def rsat(m,sv): return m/(sv*1e10*yr)/Msun_GeV*pc_cm**3
r=np.geomspace(4*RS*1.0001,Rsp,20000)
for b,(m,sv) in {'B1':(100,3e-26),'B2':(1000,3e-26),'B3':(100,3e-28)}.items():
    out=[]
    for gsp in (7/3,1.5):
        rho=rhoR*(Rsp/r)**gsp; rs=rho*rsat(m,sv)/(rho+rsat(m,sv))
        J=4*math.pi/D**2*np.trapezoid(rs**2*r**3,np.log(r))*Msun_GeV**2/pc_cm**5; out.append(J)
    print(b,'J(7/3)=%.3g J(3/2)=%.3g ratio=%.2e'%(out[0],out[1],out[1]/out[0]))
