"""Musica y efectos propios (sintetizados) + voz -> audio.wav, 48 kHz, -14 LUFS."""
import json, subprocess, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt
Z=json.load(open('web/datos/voz.json',encoding='utf8')); C,I,P=Z['C'],Z['I'],Z['P']; D=C[9]; w=lambda i,k:P[i][k][0]
SR=48000; N=int(round(D*SR)); L=N+SR*4; rng=np.random.default_rng(5); mus=np.zeros((L,2)); fx=np.zeros((L,2)); voz=np.zeros(L); T=lambda d:np.arange(int(d*SR))/SR
def pon(b,x,t,g=1,p=0):
    i=int(t*SR)
    if i<0: x=x[-i:]; i=0
    n=min(len(x),L-i); b[i:i+n,0]+=x[:n]*g*np.cos((p+1)*np.pi/4)*1.414; b[i:i+n,1]+=x[:n]*g*np.sin((p+1)*np.pi/4)*1.414
fil=lambda x,f,k,o=2:sosfilt(butter(o,f,k,fs=SR,output='sos'),x); ru=lambda n:rng.normal(size=n); m=lambda n:440*2**((n-69)/12)
def kick(): t=T(.35); return np.sin(2*np.pi*(48*t+5.5*(1-np.exp(-t*28))))*np.exp(-t*10)
def clap(): t=T(.22); return fil(ru(len(t)),[900,5200],'band')*np.exp(-t*24)*.6
def hat(d=55): t=T(.09); return fil(ru(len(t)),7500,'high')*np.exp(-t*d)*.3
def pluck(f,d=.6): t=T(d); return sum(np.sin(2*np.pi*f*k*t+.3*k)*np.exp(-t*(5+3*k))/k**1.3 for k in range(1,6))*.3*np.minimum(1,t*400)
def bajo(f,d): t=T(d); return np.tanh(1.6*(np.sin(2*np.pi*f*t)+.3*np.sin(4*np.pi*f*t)))*np.minimum(1,t*200)*np.minimum(1,(d-t)*60)*.5
def pad(fs,d,a=.4): t=T(d); return sum(np.sin(2*np.pi*f*(1+q)*t+k) for k,f in enumerate(fs) for q in(-.003,0,.003))*.03*np.minimum(1,t/a)*np.minimum(1,(d-t)/a)
def barrido(d=.5,f0=300,f1=5000):
    t=T(d); x=ru(len(t)); y=np.zeros(len(t)); W=2*np.sin(np.pi*f0*(f1/f0)**np.sin(np.pi*t/d)/SR); lp=bp=0.
    for i in range(len(t)): lp+=W[i]*bp; hp=x[i]-lp-.7*bp; bp+=W[i]*hp; y[i]=bp
    return y*np.sin(np.pi*t/d)**2*.5
def pop(f=520): t=T(.13); return np.sin(2*np.pi*(f*t+f*3.2*t*t))*np.exp(-t*34)*.8
def golpe(): t=T(.7); return np.sin(2*np.pi*(40*t+5*(1-np.exp(-t*30))))*np.exp(-t*6)
def metal(): t=T(.8); return sum(np.sin(2*np.pi*f*t+k)*np.exp(-t*(6+3*k)) for k,f in enumerate((2637,3951,5274,7040)))*.16
def sube(d): t=T(d); return fil(ru(len(t)),[600,6000],'band')*(t/d)**3*.5
def clic(f=2000,k=150): t=T(.05); return fil(ru(len(t)),f,'high')*np.exp(-t*k)
def error(): t=T(.32); return (np.sign(np.sin(2*np.pi*196*t))*(t<.13)+np.sign(np.sin(2*np.pi*147*t))*(t>=.16))*.22*np.minimum(1,(.32-t)*30)
# --- problema: abanico que sube y pulso tenso, corte seco en Kabre
t=T(C[4]); u=t/C[4]; f=70+75*u; ab=fil(ru(len(t)),[150,1500],'band')*.5+.22*np.sin(2*np.pi*np.cumsum(f)/SR)+.12*np.sin(2*np.pi*np.cumsum(f*3.02)/SR); ab*=(.25+.75*u**1.3)*np.minimum(1,t*3); pon(fx,ab,0,.17); 
bt=.5; Am=[[57,60,64],[53,57,60],[50,53,57],[52,56,59]]
for b in range(int(C[4]/bt)+1):
    x=b*bt; k=x/C[4]
    if x>C[4]-.08: break
    ac=Am[(b//8)%4]
    if b%8==0: q=pad([m(n) for n in ac]+[m(ac[0]-12)],min(4.2,C[4]-x),.25); pon(mus,q,x,.8)
    pon(mus,kick(),x,.35+.3*k) if b%2==0 else None
    for j in range(2): pon(mus,pluck(m(ac[(b+j)%3]+12),.25),x+j*bt/2,.16+.12*k,.4*(-1)**j); pon(mus,hat(120),x+j*bt/2,.18+.25*k,-.3)
    pon(mus,bajo(m(ac[0]-24),.2),x,.25+.2*k)
# --- Kabre: silencio, golpe en el nombre y tema mayor
G=w(4,3)-.02; AC=[[57,60,64,67],[53,57,60,64],[60,64,67,71],[55,59,62,67]]; side=np.ones(L); pon(fx,sube(.38),G-.38,.9)
for b in range(int((D-G)/bt)+1):
    x=G+b*bt; ac=AC[(b//4)%4]; fin=x>w(8,3)-.1
    if x>D-.6: break
    if b%4==0: pon(mus,pad([m(n) for n in ac]+[m(ac[0]-12)],2.15,.08),x,1.1)
    lleno=not(C[8]-.02<=x<w(8,3)-.1)
    if lleno: pon(mus,kick(),x,.9); i=int(x*SR); e=1-.5*np.exp(-T(.3)*14); side[i:i+len(e)]=np.minimum(side[i:i+len(e)],e); pon(mus,bajo(m(ac[0]-24),.22),x,.5); pon(mus,bajo(m(ac[0]-24),.16),x+.25,.4); pon(mus,hat(),x+.25,.5,.3)
    if lleno and b%2: pon(mus,clap(),x,.4)
    for j,n in enumerate((ac[1],ac[3],ac[2],ac[3]+12*(b%2))): pon(mus,pluck(m(n+12)),x+j*.125,.3 if lleno else .2,.5*(-1)**j)
for k,n in enumerate((60,67,72,76,79)): pon(mus,pluck(m(n+12),1.8),D-1.1+k*.02,.35)
eco=np.zeros_like(mus)
for d,g in((.375,.22),(.75,.10)): k=int(d*SR); eco[k:]+=mus[:-k,::-1]*g
mus=(mus+fil(eco.T,500,'high').T)*side[:,None]
i,j=int(C[4]*SR),int((G-.01)*SR); mus[i:j]*=np.linspace(1,0,min(3000,j-i)).tolist()[-1] if j<=i else 0      # corte seco
# --- efectos por escena
pon(fx,barrido(.7,200,4000),.1,.9); pon(fx,golpe(),.72,.8); pon(fx,error(),w(0,4),.6)
pon(fx,golpe(),C[1],.5); pon(fx,pop(420),C[1]+.25,.6); pon(fx,pop(520),w(1,5),.5); pon(fx,barrido(.35),w(1,5)-.3,.5); pon(fx,golpe(),w(1,5)+.05,.45); pon(fx,pop(330),w(1,5)+.06,.7)
for c in(C[2],C[3]): pon(fx,barrido(.55,300,6500),c-.3,1.3)
Lr=w(2,4)-C[2]
for k in range(4): pon(fx,pop(400+90*k),C[2]+Lr*(.34+k*.21)-.05,.4,.4)
pon(fx,error(),w(2,4),.9); pon(fx,golpe(),w(2,4),.6)
for k in range(8): pon(fx,pop(380+45*k),w(3,1)+k*.1+.03,.5,rng.uniform(-.6,.6))
pon(fx,golpe(),G,1.1); pon(fx,metal(),G,.5); pon(fx,barrido(.9,200,3000),G+.3,.4)
pon(fx,barrido(.5),C[5]-.2,.9); pon(fx,golpe(),w(5,1),.6); pon(fx,metal(),w(5,1),.4,-.4); pon(fx,golpe(),w(5,8),.6); pon(fx,metal(),w(5,8),.4,.4)
for k in range(3): pon(fx,metal(),C[5]+1.35+k*.18,.3,(-.6,0,.6)[k])
pon(fx,barrido(.45),C[6]-.15,.9); pon(fx,pop(360),C[6]+.12,.5)
a,b=w(6,3)-.1,w(6,5)+.25
for k in range(22): pon(fx,clic(),a+(b-a)*k/22+rng.random()*.012,.3,rng.uniform(-.3,.3))
pon(fx,clic(900,90),C[7]-.55,1.1); pon(fx,metal(),C[7]-.5,.5)
pon(fx,clic(700,70),C[7]+.28,1.1); pon(fx,pop(560),C[7]+.45,.6); tk=w(7,4)+.55; pon(fx,barrido(.4,200,1200),tk-.38,.5); pon(fx,clic(500,60),tk,1.6); pon(fx,golpe(),tk,.8)
pon(fx,barrido(.4),w(8,3)-.2,.7); pon(fx,metal(),w(8,3)+.05,.6); pon(fx,pop(560),w(8,3)+.25,.6)
# --- voz y mezcla
for k in range(9):
    x=np.frombuffer(subprocess.run(['ffmpeg','-loglevel','error','-i',f'voz/v{k}.wav','-ar',str(SR),'-ac','1','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32); i=int(I[k]*SR); voz[i:i+len(x)]+=x
lp=lambda x,f:sosfiltfilt(butter(1,f,'low',fs=SR,output='sos'),x)
voz=sosfiltfilt(butter(2,80,'high',fs=SR,output='sos'),voz); voz+=.3*fil(voz,3200,'high'); en=np.sqrt(lp(voz**2,12).clip(1e-9)); u=.5*en.max(); voz*=np.where(en>u,(u/en)**.5,1); voz*=.8/np.abs(voz).max()
act=np.sqrt(lp(voz**2,3).clip(0)); act=np.clip(act/act.max()*2.2,0,1); du=(1-.5*act)[:,None]; mus*=.23/np.abs(mus).max(); fx*=.30/np.abs(fx).max()
y=(mus*du+fx*(1-.3*act)[:,None]+voz[:,None])[:N]; k=int(.4*SR); y[-k:]*=np.linspace(1,0,k)[:,None]; sf.write('_a.wav',np.tanh(y*1.1),SR)
subprocess.run('ffmpeg -y -loglevel error -i _a.wav -af loudnorm=I=-14:TP=-1.5:LRA=9 -ar 48000 audio_v3.wav',shell=True,check=True); __import__('os').remove('_a.wav')
sf.write('narracion_v3.wav',voz[:N]*.9,SR)
db=lambda z:round(20*np.log10(np.sqrt(np.mean(z**2))+1e-9),1); s=act[:N]>.4; fo=(mus*du+fx*(1-.3*act)[:,None])[:N].mean(1); print('voz-fondo dB por escena',[round(db(voz[:N][q])-db(fo[q]),1) for i in range(9) for q in[s&(np.arange(N)>=C[i]*SR)&(np.arange(N)<C[i+1]*SR)]],'dur',D)
