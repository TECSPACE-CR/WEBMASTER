"""Reel de la tobera (correr antes tobera_subtitulos.py), voz Documental, efectos sintetizados y musica.mp3. Voz: reel_tobera/voz/l0..l4.wav, una por subtitulo."""
import subprocess,wave
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfilt,fftconvolve
B=Path(__file__).resolve().parent.parent; R=B/'reel_tobera'; T=R/'_tmp'; T.mkdir(exist_ok=True)
SR=48000; INI=3.5; D=22.5; CORTE=20.0; SUB=[0,4,8,12,16]; VOZ=[.55,4.15,8.15,12.15,16.1]; rng=np.random.default_rng(7)
def ff(*a): return subprocess.run(['ffmpeg','-v','error','-y',*map(str,a)],check=True,stdin=subprocess.DEVNULL,capture_output=True).stdout
def leer(p): return np.frombuffer(ff('-i',p,'-ac',1,'-ar',SR,'-f','f32le','-'),np.float32).astype(float)
def guardar(p,x):
    if x.ndim==1: x=np.stack([x,x],1)
    with wave.open(str(p),'wb') as h: h.setparams((2,2,SR,0,'NONE','')); h.writeframes((np.clip(x,-1,1)*32000).astype('<i2').tobytes())
def fil(x,a,b): return sosfilt(butter(2,[a,b],'band',fs=SR,output='sos'),x)
def norm(x): return x/np.abs(x).max()
def seg(d): return np.arange(int(d*SR))/SR
N=int(D*SR); sfx=np.zeros((N,2)); t=np.arange(N)/SR
def pon(t0,s,g,pan=0):
    j=int(t0*SR); s=s[:N-j]; sfx[j:j+len(s),0]+=g*s*(1-max(0,pan)); sfx[j:j+len(s),1]+=g*s*(1+min(0,pan))
def golpe(d=1.8,f=36): u=seg(d); return norm(np.sin(2*np.pi*(f*u+8*(1-np.exp(-u*10))))*np.exp(-u*3)+.25*fil(rng.normal(size=len(u)),60,900)*np.exp(-u*7))
def soplido(d,a,b,pico=.6):
    u=seg(d); r=rng.normal(size=len(u)); k=u/d; z=sum(fil(r,f,f*1.6)*np.exp(-((k-c)/.22)**2) for f,c in zip(np.geomspace(a,b,6),np.linspace(.15,.85,6)))
    return norm(z*np.where(k<pico,(k/pico)**2,((1-k)/(1-pico))**1.5))
def tic(): u=seg(.05); return norm(np.sin(2*np.pi*2300*u)*np.exp(-u*120)+.4*rng.normal(size=len(u))*np.exp(-u*400))
def brillo(f):
    u=seg(1.4); return norm(sum(np.sin(2*np.pi*f*m*u)*np.exp(-u*(3+2*m))/m for m in(1,2.01,2.99)))
def motor(env):
    """Motor de cohete sintetizado, estereo. env: empuje 0-1 por muestra; a mas empuje, mas grave, mas brillo y mas crepitar."""
    n=len(env); out=[]; r0=rng.normal(size=n); q=n//2400+2; turb=np.interp(np.arange(n),np.arange(q)*2400,1+.22*rng.normal(size=q).clip(-1.6,1.6))
    for c in(0,1):
        r=.6*r0+.8*rng.normal(size=n); u=lambda a,b:(lambda y:y/y.std())(fil(r,a,b))
        cuerpo=1.35*u(28,75)+.8*u(75,170)+.22*u(170,420)*env
        k=np.zeros(n); j=rng.integers(0,n,int(n/SR*75)); k[j]=rng.pareto(2.2,len(j)).clip(0,5)        # crepitar: golpes de presion bruscos
        e=seg(.03); crep=fftconvolve(k,np.exp(-e*260)-.55*np.exp(-e*95))[:n]; crep=fil(crep,45,320); crep/=crep.std()
        y=np.tanh((cuerpo*turb+.45*crep*env**1.5)*env*.5); y=sosfilt(butter(4,260,'low',fs=SR,output='sos'),y); out.append(y)
    return np.stack(out,1)
# motor: ruido grave y soplido que abren al salir el gas, siguen al chorro y se cortan con el cierre
emp=np.interp(t,[0,.28,.42,.6,1.6,4,8,12,16,CORTE-.06,CORTE+.35,CORTE+1.1],[0,.06,1,1,.74,.7,.76,.82,.9,1,.18,0])
sfx+=motor(emp)*.62
pon(0,soplido(.45,300,3500,.9),.4); pon(.4,golpe(),.8)                       # el gas cruza la garganta y sale
for s in SUB[1:]: pon(s-.25,soplido(.7,250,2600),.36,rng.choice([-.4,.4]))     # cambio de frase
for s in SUB:
    for k in range(9): pon(s+.06+k*.11,tic(),.07*rng.uniform(.6,1),rng.uniform(-.3,.3))  # el subtitulo se escribe
for k,(f,p) in enumerate(((1175,-.5),(1397,.4),(1760,-.2),(2093,.5))): pon(12.45+k*.17,brillo(f),.15,p)      # los diamantes
pon(CORTE-1.1,soplido(1.1,200,4000,.93),.34); pon(CORTE,golpe(2.4,33),.75)    # cierre con los logos
ir=rng.normal(size=(int(1.2*SR),2))*np.exp(-seg(1.2)*5)[:,None]; ir/=np.sqrt((ir**2).sum(0))
sfx+=.16*np.stack([fftconvolve(sfx[:,c],ir[:,c])[:N] for c in(0,1)],1); guardar(T/'sfx.wav',sfx*.8)
# voz: recorta silencios, pasa 1,0x-1,1x si una frase no cabe
voz=np.zeros(N); fin=0
for i,t0 in enumerate(VOZ):
    x=leer(R/'voz'/f'l{i}.wav'); e=np.abs(x)>.02*np.abs(x).max(); a,z=np.flatnonzero(e)[[0,-1]]; x=x[max(0,a-600):z+3600].copy(); x[-2400:]*=np.linspace(1,0,2400)
    x/=np.sqrt((x[np.abs(x)>.05*np.abs(x).max()]**2).mean())*8; tope=(VOZ[i+1]-.1 if i<4 else D-.6)-t0; v=len(x)/SR/tope
    print(f'frase {i}: {len(x)/SR:.2f} s, cabe en {tope:.2f} s',f'-> acelerar {v:.2f}x' if v>1 else '')
    if v>1:
        assert v<1.12,'frase demasiado larga'; guardar(T/'x.wav',x); x=np.frombuffer(ff('-i',T/'x.wav','-af',f'atempo={v:.4f}','-ac',1,'-f','f32le','-'),np.float32).astype(float)
    j=int(t0*SR); voz[j:j+len(x)]+=x[:N-j]
guardar(T/'voz.wav',voz)
s=R/'reel_tobera_voz_sfx_v4.mp4'
ff('-i',R/'base_v4.mp4','-ss',3.5,'-i',B/'material'/'musica.mp3','-i',T/'sfx.wav','-i',T/'voz.wav','-filter_complex',
 f'[3:a]loudnorm=I=-15:TP=-2,aresample=48000,apad,atrim=0:{D},asplit=3[v][k][k2];[1:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{D},volume=0.34[m];[m][k]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=300[md];'
 f'[2:a][k2]sidechaincompress=threshold=0.03:ratio=3.2:attack=12:release=350[e];[md][e][v]amix=3:duration=first:normalize=0,alimiter=limit=0.89:level=0,afade=t=out:st={D-1.2}:d=1.2[a]',
 '-map','0:v','-map','[a]','-t',D,'-c:v','libx264','-preset','slow','-crf','17','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',s); print(s)
