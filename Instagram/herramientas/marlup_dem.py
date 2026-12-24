"""Relieve para el mapa del reel: baja Terrain Tiles (AWS/Mapzen: SRTM en tierra, ETOPO1 en mar) y lo lleva a CRTM05 -> datos/dem.npz"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request,cv2,numpy as np
B=Path(__file__).resolve().parent.parent; D=B/'reel_marlup'/'datos'; C=D/'teselas'; C.mkdir(exist_ok=True)
ms=(B/'herramientas'/'marlup_mapas.py').read_text('utf-8'); exec(ms[ms.index('def tm('):ms.index('im=cv2')])
def inv(E,N):
    la=N/110600.; lo=-84+(E-5e5)/(111320*np.cos(np.radians(la)))
    for _ in range(7): e,n=tm(la,lo); la=la+(N-n)/110600.; lo=lo+(E-e)/(111320*np.cos(np.radians(la)))
    e,n=tm(la,lo); print('error de proyeccion m',float(np.abs(e-E).max()),float(np.abs(n-N).max())); return la,lo
def tes(a):
    z,x,y=a; f=C/f'{z}_{x}_{y}.png'
    if not f.exists(): f.write_bytes(urllib.request.urlopen(f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png',timeout=40).read())
    b=cv2.imdecode(np.fromfile(f,np.uint8),1).astype(np.float32); return b[...,2]*256+b[...,1]+b[...,0]/256-32768
def malla(z,e0,e1,n0,n1,s):
    E,N=np.meshgrid(np.arange(e0,e1,s)+s/2.,np.arange(n1,n0,-s)-s/2.); la,lo=inv(E,N); k=2**z*256
    X=(lo+180)/360*k; Y=(1-np.arcsinh(np.tan(np.radians(la)))/np.pi)/2*k; x0,x1,y0,y1=[int(v//256) for v in(X.min()-2,X.max()+2,Y.min()-2,Y.max()+2)]
    L=[(z,x,y) for y in range(y0,y1+1) for x in range(x0,x1+1)]; print('teselas',len(L))
    with ThreadPoolExecutor(8) as p: R=list(p.map(tes,L))
    M=np.vstack([np.hstack(R[i*(x1-x0+1):(i+1)*(x1-x0+1)]) for i in range(y1-y0+1)])
    return cv2.remap(M,(X-x0*256-.5).astype(np.float32),(Y-y0*256-.5).astype(np.float32),cv2.INTER_LINEAR)
CE=(250000,750000,850000,1270000,300); LE=(-420000,960000,-420000,1980000,1000)
c=malla(9,*CE); l=malla(7,*LE); np.savez_compressed(D/'dem.npz',cerca=c.astype(np.int16),lejos=l.astype(np.int16),ce=CE,le=LE); print('max',c.max(),'min mar',l.min(),c.shape,l.shape)
i=np.unravel_index(c.argmax(),c.shape); print('cumbre E,N',CE[0]+i[1]*300,CE[3]-i[0]*300,'Chirripo',tm(9.484,-83.489),'Baru',tm(8.808,-82.543))
