import fitz, numpy as np, sys, json
d=fitz.open(sys.argv[1]); p=d[int(sys.argv[2])]
dr=p.get_drawings()
idx=int(sys.argv[3]); X0,X1,Y0,Y1=map(float,sys.argv[4:8]); lx0,lx1,ly0,ly1=map(float,sys.argv[8:12])
def tr(pt): 
    lx=lx0+(pt.x-X0)/(X1-X0)*(lx1-lx0); ly=ly0+(pt.y-Y0)/(Y1-Y0)*(ly1-ly0); return lx,ly
curves=[];cur=[]
last=None
for it in dr[idx]['items']:
    if it[0]!='l': continue
    a,b=it[1],it[2]
    if last is None or abs(a.x-last.x)>1e-3 or abs(a.y-last.y)>1e-3:
        if cur: curves.append(cur)
        cur=[tr(a)]
    cur.append(tr(b)); last=b
if cur: curves.append(cur)
out=[np.array(c).tolist() for c in curves]
for c in out: print(len(c), c[0], c[-1])
json.dump(out,open(sys.argv[12],'w'))
