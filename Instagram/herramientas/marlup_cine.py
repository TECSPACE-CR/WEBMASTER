"""Vista cinematica original (render_cinematico.py del repo, solo lectura) con la MISMA camara e instante de cada toma de marlup_3d.py.
python marlup_cine.py verificar | <toma> <a:b|lista> [procesos]  ->  _tmp/c/<toma>/####.jpg"""
import sys,math,os,re; sys.dont_write_bytecode=True; os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent.parent; T=B/'reel_marlup'/'_tmp'; RC=Path.home()/'Desktop/SII 2026/LAB-DE-CONTROL-GR5/v2-stewart/render_cinematico'; sys.path.insert(0,str(RC))
import render_cinematico as rc
# las tomas se leen del propio marlup_3d.py para que no haya dos versiones de la camara
f3=(B/'herramientas'/'marlup_3d.py').read_text('utf-8'); SOL=math.radians(118); Vector=lambda v:np.array(v,float)
su=lambda x:(lambda x:x*x*(3-2*x))(min(1,max(0,x))); sal=lambda x:1-(1-min(1,max(0,x)))**3; ip=lambda a,b,k:a+(b-a)*k
def pol(az,el,r): az,el=math.radians(az),math.radians(el); return np.array([r*math.cos(az)*math.cos(el),r*math.sin(az)*math.cos(el),r*math.sin(el)])
G=math.degrees(SOL); exec(f3[f3.index('TOMAS={'):f3.index('T0,NC,FC=')])
class Toma:
    def __init__(s,n,D):
        s.t0,s.nc,s.fc=TOMAS[n]; s.D=D; s.su=np.linspace(max(0,s.t0-1.5),s.t0+s.nc/30+1.5,60); b=np.array([D.pose('base',t)[:3,3] for t in s.su]); s.po=np.stack([np.convolve(np.pad(b[:,i],4,'edge'),np.ones(9)/9,'valid') for i in range(3)],1)
    def cam(s,i):
        t=s.t0+i/30; e,p,l,_=s.fc(i/max(1,s.nc-1)); c=np.array([np.interp(t,s.su,s.po[:,k]) for k in range(3)]); ojo=c+e+np.array([math.sin(t*2.1)*.02+math.sin(t*5.3)*.006,math.sin(t*1.7+1)*.02,math.sin(t*2.6+2)*.016])*(np.linalg.norm(e)/7); ojo[2]=max(ojo[2],float(s.D.eta(ojo[0],ojo[1],t))+.35)
        return t,CAM(c+p,eye=ojo,fov=2*math.degrees(math.atan(18/l)),v0=960.),c
CAM=rc.Camara; g={}
def ini(n,zr):
    g['D']=D=rc.Datos(str(rc.DATOS)); g['T']=Toma(n,D); S=dict(rc.estilos()['06_plano_dual']); S.update(zrange=zr,cam_fija=False,cm=True,n=340,malla=3,a_malla=.28); g['S']=S; g['n']=n
def uno(i):
    from PIL import Image
    s=T/'c'/g['n']/f'{i:04d}.jpg'
    if s.exists(): return i
    t,cam,c=g['T'].cam(i); E=rc.Escena(g['D'],t); E.centro=np.array(c[:2]); rc.Camara=lambda *a,**k:cam; p=s.with_suffix('.png'); rc.dibujar(E,g['S'],p); Image.open(p).convert('RGB').save(s,quality=94); p.unlink(); return i
if __name__=='__main__':
    D=rc.Datos(str(rc.DATOS)); a=sys.argv[1:]
    if a[0]=='verificar':
        for n in TOMAS:
            f=T/'b'/f'{n}.npz'
            if not f.exists(): continue
            z=np.load(f); q=Toma(n,D); e=[]
            for i in range(0,q.nc,7):
                t,cam,_=q.cam(i)
                for k in range(1,7): e.append(np.linalg.norm(cam(D.pose(f'cuerpo{k}',t)[:3,3])[0]-z[f'cil{k}'][i][:2]))
            print(n,'error maximo px',round(max(e),2))
        sys.exit()
    n=a[0]; q=TOMAS[n]; L=range(*map(int,a[1].split(':'))) if ':' in a[1] else [int(x) for x in a[1].split(',')]; (T/'c'/n).mkdir(parents=True,exist_ok=True); zr=(-1.35,1.35); import time; z=time.time()
    if len(a)<3: ini(n,zr); [uno(i) for i in L]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(int(a[2]),initializer=ini,initargs=(n,zr)) as x: list(x.map(uno,L))
    print(n,len(list(L)),'cuadros',round(time.time()-z),'s')
