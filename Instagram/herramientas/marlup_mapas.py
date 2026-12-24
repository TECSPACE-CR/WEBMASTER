"""Capas del mapa del reel de MARLUP, extraidas de los dos mapas de la presentacion CEC.pptx (mapa de tierra: Ing. Marilyn Loaiza, fuentes SNIT/SINAC/DGAC).
Todo queda en CRTM05 (m). Guarda reel_marlup/datos/capas.npz: contornos de costa, areas protegidas, aerodromos y zona maritima."""
from pathlib import Path
import cv2,numpy as np
D=Path(__file__).resolve().parent.parent/'reel_marlup'/'datos'
def tm(lat,lon):
    a=6378137.;f=1/298.257222101;e=f*(2-f);p=np.radians(lat);n=a/np.sqrt(1-e*np.sin(p)**2);t=np.tan(p)**2;c=e/(1-e)*np.cos(p)**2;A=np.radians(np.asarray(lon)+84)*np.cos(p)
    M=a*((1-e/4-3*e*e/64)*p-(3*e/8+3*e*e/32)*np.sin(2*p)+15*e*e/256*np.sin(4*p))
    return 500000+.9999*n*(A+(1-t+c)*A**3/6),.9999*(M+n*np.tan(p)*(A*A/2+(5-t+9*c)*A**4/24))
im=cv2.imdecode(np.fromfile(D/'mapa_tierra.jpg',np.uint8),1); mar=cv2.imdecode(np.fromfile(D/'mapa_mar.jpg',np.uint8),1)
K=200000/(1193-466); px2m=lambda x,y:(400000+(x-466)*K,1200000-(y-183)*K)
b,g,r=[im[...,i].astype(int) for i in range(3)]
agua=(b>225)&(r<215)&(r>140)&(g>205); verde=(g-r>30)&(g-b>30)&(g<150); rojo=(r>165)&(g<95)&(b<95)
val=np.zeros(agua.shape,bool); val[13:1428,26:1446]=1; val[740:1422,40:722]=0; val[527:546,1224:1382]=0
agua&=val; verde&=val
# silueta de baja resolucion del segundo mapa (gris), llevada a la rejilla del primero
gm=mar.astype(int); gris=((abs(gm-103).max(2)<16)).astype(np.uint8); gris=cv2.morphologyEx(gris,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
n,l,s,_=cv2.connectedComponentsWithStats(gris); gris=(l==1+s[1:,4].argmax()).astype(np.float32)
Y,X=np.mgrid[0:im.shape[0],0:im.shape[1]]; E,N=px2m(X,Y)
la=np.linspace(8,11.4,60);lo=np.linspace(-86.2,-82.3,60); LO,LA=np.meshgrid(lo,la); e,no=tm(LA,LO); q=np.stack([e/1e5-5,no/1e6-1],-1).reshape(-1,2)
P=lambda a,b_:np.stack([np.ones_like(a),a,b_,a*b_,a*a,b_*b_,a*a*b_,a*b_*b_,a**3,b_**3],-1)
cl=np.linalg.lstsq(P(q[:,0],q[:,1]),np.stack([LO.ravel(),LA.ravel()],1),rcond=None)[0]; g2=P(E/1e5-5,N/1e6-1)@cl
mx=(180+(g2[...,0]+90)*128.7)/2; my=(97+(11-g2[...,1])*129.45)/2
sil=cv2.remap(gris,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR)>.5
gor=cv2.dilate(sil.astype(np.uint8),np.ones((13,13),np.uint8))>0
PAN=[(833,440),(775,480),(735,492),(690,490),(650,450),(600,400),(560,385),(480,360),(440,400),(455,450),(487,500),(377,527),(377,1000),(430,995),(520,1070),(610,1120),(645,1190),(595,1228),(520,1265),(445,1300),(460,1330),(405,1390),(412,1430),(465,1500),(505,1560),(512,1620),(500,1700),(460,1775),(380,1790),(330,1850),(240,1900),(310,1970),(370,1990),(410,2100),(435,2180),(425,2260),(440,2339),(989,2339),(989,440)]
pan=np.zeros(agua.shape,np.uint8); cv2.fillPoly(pan,[np.int32([(1130+x/3,560+y/3) for x,y in PAN])],1)   # frontera con Panama, calcada del mapa
vc=cv2.morphologyEx(verde.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))>0
NIC=[(150,95),(166,92),(193,34),(210,40),(222,53),(292,74),(466,148),(558,90),(600,106),(645,139),(688,128),(702,146),(742,180),(744,206),(790,214),(850,236),(890,238),(925,225),(950,205),(962,180),(958,150),(1100,60),(1100,0),(0,0),(0,95)]
nic=np.zeros(agua.shape,np.uint8); cv2.fillPoly(nic,[np.int32(NIC)],1); nic=nic>0                       # frontera con Nicaragua, calcada del mapa
tierra=((~agua&~vc|vc&gor)&val&~nic&(pan==0)).astype(np.uint8); tierra[:13]=0
tierra=cv2.morphologyEx(tierra,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); tierra=cv2.morphologyEx(tierra,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
sv=cv2.GaussianBlur(tierra.astype(np.float32),(0,0),1.6)>.5; tierra=sv.astype(np.uint8)
n,l,s_,_=cv2.connectedComponentsWithStats(tierra); tierra=np.isin(l,[i for i in range(1,n) if s_[i,4]>60 and (sil&(l==i)).sum()>.15*s_[i,4]]).astype(np.uint8)
verde=cv2.morphologyEx(verde.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); verde=cv2.morphologyEx(verde,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
def cont(m,amin):
    c,_=cv2.findContours(cv2.resize(m*255,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)//128,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    return [np.stack(px2m(k[:,0,0]/3,k[:,0,1]/3),1) for k in c if cv2.contourArea(k)>amin*9]
costa=cont(tierra,40); prot=cont(verde&tierra,25); n,l,s,c=cv2.connectedComponentsWithStats((rojo&val).astype(np.uint8))
aer=np.array([px2m(*c[i]) for i in range(1,n) if 7<s[i,4]<140 and tierra[int(c[i][1]),int(c[i][0])]])
z=[(735,88),(697,86),(640,105),(578,122),(285,267),(303,340),(345,432),(305,455),(258,492),(205,550),(165,620),(137,695),(125,770),(124,850),(140,935),(252,1078),(548,1244),(600,1243),(690,1223),(780,1180),(858,1130),(912,1068),(912,877),(1050,565),(1092,485)]
zee=np.stack(tm(np.array([11-(y-97)/129.45 for x,y in z]),np.array([-90+(x-180)/128.7 for x,y in z])),1)
A=lambda p:abs(np.dot(p[:,0],np.roll(p[:,1],1))-np.dot(p[:,1],np.roll(p[:,0],1)))/2e6
t=sum(map(A,costa)); print('tierra km2',round(t),'protegida',round(sum(map(A,prot))),f'{sum(map(A,prot))/t:.0%}','aerodromos',len(aer),'poligono Pacifico (incluye parte de tierra)',round(A(zee)),'piezas',len(costa),len(prot))
np.savez(D/'capas.npz',costa=np.array(costa,object),prot=np.array(prot,object),aer=aer,zee=zee)
v=np.full((1100,1100,3),(60,28,6),np.uint8); w=lambda p:np.int32(np.stack([(p[:,0]-270000)/370,1100-(p[:,1]-880000)/370],1))
cv2.fillPoly(v,[w(p) for p in costa],(120,90,50)); cv2.fillPoly(v,[w(p) for p in prot],(90,170,80)); [cv2.circle(v,tuple(map(int,q)),3,(60,60,255),-1) for q in w(aer)]; cv2.polylines(v,[w(zee)],True,(240,220,90),2); cv2.imwrite(str(D/'capas.png'),v) or cv2.imencode('.png',v)[1].tofile(D/'capas.png')
