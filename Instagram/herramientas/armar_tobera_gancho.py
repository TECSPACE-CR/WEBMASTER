"""Gancho «¿Ves los diamantes?» (2,4 s) + reel de la tobera. Correr despues de armar_tobera.py (usa sus pistas _tmp/sfx.wav y voz.wav). Voz: reel_tobera/voz/gancho.wav"""
import sys,subprocess,wave
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
sys.argv=sys.argv[:1]
B=Path(__file__).resolve().parent.parent; R=B/'reel_tobera'; T=R/'_tmp'; M=B/'material'; SR=48000; G=2.4; D=22.5; rng=np.random.default_rng(5)
import re; src=(B/'herramientas'/'armar_tobera.py').read_text('utf-8'); exec(src[:src.index('N=int(D*SR)')].replace('__file__',repr(str(B/'herramientas'/'x.py'))))   # ff, leer, guardar, fil, norm, seg
exec(src[src.index('def golpe'):src.index('# motor\n') if '# motor\n' in src else src.index('# motor:')])                                     # golpe, soplido, tic, brillo
N=int(G*SR); t=np.arange(N)/SR
# voz: segundo en que empieza «diamantes» = primer hueco tras «¿Ves los»; se afina a mano con DIA
x=leer(R/'voz'/'gancho.wav'); e=np.flatnonzero(np.abs(x)>.03*np.abs(x).max()); x=x[max(0,e[0]-600):e[-1]+3000].copy(); x[-2400:]*=np.linspace(1,0,2400)
V0=.32; DIA=V0+.39*len(x)/SR; print(f'voz {len(x)/SR:.2f} s, diamantes ~{DIA:.2f} s'); assert V0+len(x)/SR<G-.1
def imagen():
    W,H=1080,1920; n=int(G*30); esc=2; y0=225
    raw=ff('-ss',5.65,'-t',.75,'-i',M/'fluido.mp4','-vf',f'crop=540:960:270:{y0},minterpolate=fps=120:mi_mode=mci,scale={W}:{H}:flags=lanczos','-frames:v',n,'-f','rawvideo','-pix_fmt','rgb24','-')
    C=np.frombuffer(raw,np.uint8).reshape(-1,H,W,3); print('cuadros',len(C))
    Y=lambda y:(y+130-y0)*esc; X=lambda d:540+d*esc
    rom=[[(X(0),Y(300)),(X(84),Y(405)),(X(0),Y(533)),(X(-84),Y(405))],[(X(0),Y(533)),(X(88),Y(630)),(X(0),Y(692)),(X(-88),Y(630))]]
    f=ImageFont.truetype(FUENTE,150); tx=Image.new('RGBA',(W,H)); d=ImageDraw.Draw(tx); s=Image.new('L',(W,H)); ds=ImageDraw.Draw(s)
    for k,(l,c) in enumerate((('¿Ves los','white'),('diamantes?',(255,140,26)))):
        for q,cc in((ds,255),(d,c)): q.text((540,1270+k*160),l,font=f,fill=cc,anchor='mt')
    s=s.filter(ImageFilter.GaussianBlur(26)).point(lambda p:min(235,int(p*1.7))); so=Image.new('RGBA',(W,H),(0,3,10,255)); so.putalpha(s); so.alpha_composite(tx); tx=so
    ImageDraw.Draw(tx).text((540,1625),'Simulación',font=ImageFont.truetype(FUENTE,34),fill=(200,210,225,255),anchor='mt')
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',str(T/'gancho.mp4')],stdin=subprocess.PIPE)
    for i in range(n):
        u=i/30; im=Image.fromarray(C[min(i,len(C)-1)]); lin=Image.new('RGBA',(W,H)); dl=ImageDraw.Draw(lin)
        for k,r in enumerate(rom):
            a=np.clip((u-DIA-.22*k)/.4,0,1)
            if a<=0: continue
            pts=[r[0]]; per=r+[r[0]]; q=a*4
            for j in range(4):
                z=np.clip(q-j,0,1)
                if z>0: pts.append(tuple(np.array(per[j])+(np.array(per[j+1])-per[j])*z))
            dl.line(pts,fill=(255,255,255,255),width=9,joint='curve')
        if lin.getbbox():
            gl=lin.filter(ImageFilter.GaussianBlur(14)); im=im.convert('RGBA'); im.alpha_composite(gl); im.alpha_composite(gl); im.alpha_composite(lin); im=im.convert('RGB')
        z=1.0+.05*u/G+.05*np.exp(-u*9); w,h=W/z,H/z; cx,cy=540,800; im=im.resize((W,H),Image.BICUBIC,box=(cx-w*cx/W,cy-h*cy/H,cx-w*cx/W+w,cy-h*cy/H+h)).convert('RGBA'); im.alpha_composite(tx); p.stdin.write(im.convert('RGB').tobytes())
    p.stdin.close(); assert p.wait()==0
def sonido():
    s=np.zeros((N,2))
    def pon(t0,y,g,pan=0):
        j=int(t0*SR); y=y[:N-j]; s[j:j+len(y),0]+=g*y*(1-max(0,pan)); s[j:j+len(y),1]+=g*y*(1+min(0,pan))
    ab=np.interp(t,[0,.02,.5,G-.5,G-.12,G-.04],[.5,.85,.7,.75,1,0])
    s+=motor(ab)*.62
    pon(0,golpe(1.5,40),.24)
    for k,(f,pa) in enumerate(((1175,-.4),(1760,.4))): pon(DIA+.22*k,brillo(f),.2,pa)
    pon(G-1,soplido(.96,250,4000,.93),.42)
    a=leer_st(T/'sfx.wav'); guardar(T/'sfx_g.wav',np.concatenate([s*.8,a])); v=np.zeros(int((G+D)*SR)); j=int(V0*SR); y=x/np.sqrt((x[np.abs(x)>.05*np.abs(x).max()]**2).mean())/8; v[j:j+len(y)]=y; b=leer_st(T/'voz.wav')[:,0]; o=int(G*SR); v[o:o+len(b)]+=b[:len(v)-o]; guardar(T/'voz_g.wav',v)
def leer_st(p): return np.frombuffer(ff('-i',p,'-ac',2,'-ar',SR,'-f','f32le','-'),np.float32).reshape(-1,2).astype(float)
FUENTE=next(p for p in('C:/Windows/Fonts/GOTHICB.TTF','C:/Windows/Fonts/segoeuib.ttf') if Path(p).exists())
imagen(); sonido(); L=G+D; s=R/'reel_tobera_gancho_v4.mp4'
ff('-i',T/'gancho.mp4','-i',R/'base_v4.mp4','-ss',round(3.94-G-.45,2),'-i',M/'musica.mp3','-i',T/'sfx_g.wav','-i',T/'voz_g.wav','-filter_complex',
 f'[0:v]setsar=1,format=yuv420p,settb=1/30[p];[1:v]fps=30,setsar=1,format=yuv420p,settb=1/30[q];[p][q]concat=n=2:v=1[o];[4:a]loudnorm=I=-15:TP=-2,aresample=48000,apad,atrim=0:{L},asplit=3[v][k][k2];[2:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{L},volume=0.34[m];[m][k]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=300[md];'
 f'[3:a][k2]sidechaincompress=threshold=0.03:ratio=3.2:attack=12:release=350[e];[md][e][v]amix=3:duration=first:normalize=0,alimiter=limit=0.89:level=0,afade=t=out:st={L-1.2}:d=1.2[a]',
 '-map','[o]','-map','[a]','-t',L,'-c:v','libx264','-preset','medium','-crf','18.5','-c:a','aac','-b:a','192k','-movflags','+faststart',s); print(s)
