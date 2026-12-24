"""Texturas y datos para el mapa 3D (marlup_mapa3d.py)."""
import sys; sys.argv=['x']; from pathlib import Path
A=Path(__file__).resolve().parent/'armar_marlup.py'; src=A.read_text('utf-8'); exec(src[:src.index('# ---- textos')].replace('__file__',repr(str(A))))
O=T/'m3d'; O.mkdir(exist_ok=True); g=lambda n,im:cv2.imwrite(str(O/n),im[...,::-1] if im.ndim==3 else im)
e=DM['ce']; h,w=DM['cerca'].shape; q=lambda p:np.int32(np.round(np.stack([(p[:,0]-e[0])/e[4],(e[3]-p[:,1])/e[4]],1)*16)); A_=dict(lineType=cv2.LINE_AA,shift=4)
cr=np.zeros((h,w),np.uint8); cv2.fillPoly(cr,[q(p) for p in COSTA],255,**A_); pr=np.zeros((h,w),np.uint8); cv2.fillPoly(pr,[q(p) for p in PROT],255,**A_)
cur=np.zeros((h,w),np.uint8)
for z in range(500,3800,500):      # curvas de nivel cada 500 m
    c,_=cv2.findContours((cv2.GaussianBlur(DM['cerca'].astype(np.float32),(0,0),2.5)>z).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE); cv2.drawContours(cur,[k for k in c if len(k)>60],-1,255,1,cv2.LINE_AA)
k=(cr/255.)[...,None]; tierra=(CER[0]*(1-k)*.8+CER[1]*k).astype(np.uint8); cc=(cur/255.*.30)[...,None]*k; tierra=(tierra*(1-cc)+np.array([190,240,235])*cc).astype(np.uint8)
g('cerca.png',tierra); g('prot.png',pr); g('cr.png',cr)
le=DM['le']; lh,lw=DM['lejos'].shape; ql=lambda p:np.int32(np.round(np.stack([(p[:,0]-le[0])/le[4],(le[3]-p[:,1])/le[4]],1)*16)); im=LEJ[0].copy(); ce,cn=e[0],e[3]
from collections import OrderedDict
for lo in range(-94,-78): cv2.polylines(im,[ql(np.stack(tm(np.linspace(-3,17,40),np.full(40,lo*1.)),1))],False,(30,82,128),1,**A_)
for la in range(-3,18): cv2.polylines(im,[ql(np.stack(tm(np.full(30,la*1.),np.linspace(-95,-78,30)),1))],False,(30,82,128),1,**A_)
zm=np.zeros((lh,lw),np.uint8); cv2.fillPoly(zm,[ql(ZEE)],255,**A_); cv2.fillPoly(zm,[ql(p) for p in COSTA],0,**A_); g('lejos.png',im); g('zee.png',zm)
np.savez(O/'geo.npz',cerca=DM['cerca'][::3,::3],cr=(cr>127)[::3,::3],ce=e,lejos=DM['lejos'][::8,::8],le=le,costa=np.concatenate(COSTA),largo=[len(p) for p in COSTA],zee=ZEE,aer=AER,ciu=CXY,pob=[c[2] for c in CIU],co2=CO[2],co0=CO[0]); print(CXY.shape,AER.shape,[len(p) for p in COSTA])
