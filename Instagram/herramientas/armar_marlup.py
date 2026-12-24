"""Reel «Diez veces mas mar» (MARLUP v2). Correr antes marlup_mapas.py. Voz: reel_marlup/voz/v0..v6.wav (una por frase); los tiempos salen de su duracion.
python armar_marlup.py [prueba]   ->  prueba: solo un cuadro por escena (reel_marlup/_tmp/prueba.png)"""
import sys,subprocess
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from scipy.signal import butter,sosfilt,fftconvolve
import wave
B=Path(__file__).resolve().parent.parent; R=B/'reel_marlup'; T=R/'_tmp'; T.mkdir(exist_ok=True); M=B/'material'; V2=M/'marlup_v2'; W,H,FPS,SR=1080,1920,30,48000; rng=np.random.default_rng(11)
src=(B/'herramientas'/'armar_tobera.py').read_text('utf-8'); exec(src[src.index('def ff('):src.index('N=int(D*SR)')]); exec(src[src.index('def golpe'):src.index('def motor')])
NAR,CEL,AMA,VER,ROJ=(255,140,26),(92,205,240),(255,206,84),(88,190,96),(255,84,84)
def F(t,neg=True):
    f=ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf',t); f.set_variation_by_name('Bold' if neg else 'Regular'); return f
# ---- voz y tiempos
SUB=[['Costa Rica tiene','diez veces más mar que tierra.'],['¿Y si lanzamos cohetes','desde ahí?'],['En tierra cuesta:','hay áreas protegidas,','espacio aéreo restringido','y zonas densamente pobladas.'],['En el mar sobra espacio,','pero el piso se mueve.'],
 ['Con olas de dos metros,','la base puede inclinarse','casi tres grados.'],['MARLUP mide esa inclinación','y mueve seis cilindros hidráulicos','para compensarla.'],['Hoy lo probamos en simulación.','Seguinos, y mirá cómo avanza.']]
def frase(i):
    p=R/'voz'/f'v{i}.wav'
    if not p.exists(): return np.zeros(int([3.2,2.1,6.4,3.2,4.2,5.2,4.4][i]*SR))+1e-6
    x=leer(p); e=np.flatnonzero(np.abs(x)>.025*np.abs(x).max()); x=x[max(0,e[0]-700):e[-1]+3600].copy(); x[-2400:]*=np.linspace(1,0,2400); return x
VZ=[frase(i) for i in range(7)]; ANT=[.3,.22,.35,.35,.3,.35,.35]; COLA=[.12,.3,.3,.3,.3,.3,1.7]
INI=[]; t0=0
for x,a,c in zip(VZ,ANT,COLA): INI.append(t0); t0+=a+len(x)/SR+c
D=round(t0*FPS)/FPS; FIN=INI[1:]+[D]; HAB=[(i+a,i+a+len(x)/SR) for i,a,x in zip(INI,ANT,VZ)]
def cortes(i):
    """Instantes en que empieza cada trozo del subtitulo: reparto por letras, ajustado al silencio mas cercano."""
    a,b=HAB[i]; n=np.cumsum([0]+[len(s)+2 for s in SUB[i]]); e=np.convolve(np.abs(VZ[i]),np.ones(2400)/2400,'same'); r=[a]
    for k in n[1:-1]:
        c=int(len(e)*k/n[-1]); w=int(.45*SR); lo=max(0,c-w); r.append(a+(lo+int(np.argmin(e[lo:c+w])))/SR+.03)
    return r+[b]
CO=[cortes(i) for i in range(7)]; print('duracion',round(D,2),'escenas',[round(x,2) for x in INI])
ease=lambda x:(lambda x:x*x*(3-2*x))(np.clip(x,0,1)); mez=lambda a,b,k:a+(b-a)*k
# ---- fuentes de imagen
class Clip:
    """Lee cuadros directo del mp4 (sin descomprimir a disco); avanza en secuencia y solo salta si hace falta."""
    def __init__(s,n): s.c=cv2.VideoCapture(str(V2/f'{n}.mp4')); s.n=int(s.c.get(cv2.CAP_PROP_FRAME_COUNT)); s.i=-1; s.f=None
    def __len__(s): return s.n
    def __getitem__(s,k):
        if k!=s.i:
            if not s.i<k<s.i+40: s.c.set(cv2.CAP_PROP_POS_FRAMES,k); s.i=k-1
            while s.i<k: ok,f=s.c.read(); assert ok,k; s.i+=1
            s.f=cv2.cvtColor(f,cv2.COLOR_BGR2RGB)
        return s.f
REAL,CIN=Clip('marlup_v2_12s'),Clip('marlup_cinematico_12s')
def seguir():
    f=R/'datos'/'seguimiento.npy'
    if not f.exists():
        q=[]
        for k in range(0,360,3): a=REAL[k][::4,::4].astype(int); m=((a[...,0]>70)&(a[...,0]-a[...,2]>45)&(np.arange(480)[:,None]>200)).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(m); b=st[1+st[1:,4].argmax()]; q.append((k,(b[0]+b[2]/2)*4,(b[1]+b[3]/2)*4))
        q=np.array(q); g=np.exp(-(np.arange(-12,13)/5.)**2); g/=g.sum(); print('ancho flotador',b[2]*4); np.save(f,np.stack([q[:,0]]+[np.convolve(np.pad(q[:,j],12,'edge'),g,'valid') for j in(1,2)],1))
    return np.load(f)
SEG=seguir()
def cua(c,t,z=1,cx=540,cy=1080):
    k=np.clip(t*30,0,359); cx+=(np.interp(k,SEG[:,0],SEG[:,1])-540)*.92; cy+=(np.interp(k,SEG[:,0],SEG[:,2])-np.median(SEG[:,2]))*.5   # centra en x; en y deja medio vaiven
    im=np.asarray(c[int(np.clip(t*30,0,len(c)-1))]); w,h=W/z,H/z; x=np.clip(cx-w/2,0,W-w); y=np.clip(cy-h*.55,0,H-h)
    return cv2.warpAffine(im,np.float32([[z,0,-x*z],[0,z,-y*z]]),(W,H),flags=cv2.INTER_CUBIC) if z!=1 else im.copy()
FOTO={}
def foto(n,cx,ancho,cy=540,yc=960):
    """Encuadre vertical de un render 16:9: ancho = pixeles originales visibles; lo que falte arriba o abajo se prolonga con el degradado de cielo y mar."""
    if n not in FOTO: FOTO[n]=np.asarray(Image.open(V2/f'{n}.jpg').convert('RGB'))
    z=W/ancho; m=np.float32([[z,0,540-cx*z],[0,z,yc-cy*z]]); im=cv2.warpAffine(FOTO[n],m,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); a,b=yc-cy*z,yc+(1080-cy)*z
    for lim,sg in((a,-1),(b,1)):
        if 0<lim<H:
            l=int(lim); f=cv2.GaussianBlur(cv2.resize(im,(W//4,H//4)),(0,0),40); f=cv2.resize(f,(W,H)); k=np.clip((np.arange(H)-l)*sg/90+1,0,1)[:,None,None]; im=(im*(1-k)+f*k).astype(np.uint8)
    return im
# ---- mapa
Z=np.load(R/'datos'/'capas.npz',allow_pickle=True); COSTA,PROT=[[np.asarray(p,float) for p in Z[k]] for k in('costa','prot')]; AER,ZEE=Z['aer'],Z['zee']
import ast; ms=(B/'herramientas'/'marlup_mapas.py').read_text('utf-8'); exec(ms[ms.index('def tm('):ms.index('im=cv2')])
CIU=[(9.93,-84.08,340),(10.016,-84.214,250),(10.0,-84.117,130),(9.864,-83.919,150),(9.897,-84.07,210),(10.634,-85.437,60),(9.99,-83.036,90),(9.976,-84.838,55),(10.323,-84.427,48),(9.374,-83.70,45),(10.216,-83.785,40),(9.904,-83.683,35),(10.148,-85.452,25),(10.26,-85.585,22),(10.088,-84.47,45),(10.07,-84.31,55),(10.097,-83.506,30),(8.64,-83.167,15),(8.65,-82.94,20),(9.43,-84.16,15),(10.43,-85.09,20),(9.614,-84.628,15)]
CXY=np.array([[*tm(a,b)] for a,b,_ in CIU]); yy,xx=np.mgrid[0:H,0:W]; FON=np.zeros((H,W,3),np.float32); g=np.exp(-(((xx-540)/900)**2+((yy-900)/1000)**2))[...,None]; FON[:]=np.array([3,17,42]); FON+=g*np.array([4,28,58])
DM=np.load(R/'datos'/'dem.npz')
def relieve(h,paso,ex):
    # sombreado del noroeste + luz difusa
    h=h.astype(np.float32); gy,gx=np.gradient(cv2.GaussianBlur(h,(0,0),.7),paso); gx=gx*ex; gy=-gy*ex; n=np.sqrt(1+gx*gx+gy*gy); al=np.radians(42)
    return np.clip((( gx*np.sin(np.radians(45))-gy*np.cos(np.radians(45)))*np.cos(al)+np.sin(al))/n,0,None)/np.sin(al)
def rampa(h,x,c): return np.stack([np.interp(h,x,[k[i] for k in c]) for i in range(3)],-1)
def pintar(h,paso):
    so=relieve(h,paso,7 if paso<500 else 16); mr=rampa(h,[-6000,-4000,-2500,-1200,-150,0],[(2,10,30),(3,18,48),(5,30,70),(9,48,98),(18,84,138),(26,104,158)])*(.45+.55*relieve(h,paso,5 if paso<500 else 14)[...,None])
    ti=rampa(h,[0,150,700,1500,2400,3300,3800],[(38,78,98),(50,98,112),(78,128,132),(122,158,150),(172,190,176),(222,228,220),(255,255,255)])*(.18+.82*so[...,None]); ve=(rampa(h,[0,3500],[(14,34,54),(44,70,92)])*(.3+.7*so[...,None]))
    return [np.clip(q,0,255).astype(np.uint8) for q in(np.where((h>0)[...,None],ve,mr),ti)]+[np.clip(so*150,0,255).astype(np.uint8)]
CER,LEJ=pintar(DM['cerca'],300),pintar(DM['lejos'],1000)
def llevar(a,e,cam):
    ce,cn,s,cy=cam; k=e[4]/s; return cv2.warpAffine(a,np.float32([[k,0,540+(e[0]-ce)/s],[0,k,cy-(e[3]-cn)/s]]),(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def tinte(im,masc,so,col,al):
    c=np.stack([cv2.convertScaleAbs(so,alpha=.75*v/150,beta=.25*v) for v in col],-1); return fundir(im,c,cv2.convertScaleAbs(masc,alpha=al))
def halo(g,b): return cv2.resize(cv2.GaussianBlur(cv2.resize(g,(W//4,H//4),interpolation=cv2.INTER_AREA),(0,0),b/4),(W,H))
def fundir(a,b,m):
    y=np.flatnonzero(m.any(1)); 
    if not len(y): return a
    y0,y1=y[0],y[-1]+1; k=(m[y0:y1].astype(np.float32)/255)[...,None]; a=a.copy(); a[y0:y1]=(a[y0:y1]*(1-k)+b[y0:y1]*k).astype(np.uint8); return a
def mapa(cam,zee=0,traz=0,prot=0,aer=0,pob=0,brillo=1):
    ce,cn,s,cy=cam; q=lambda p:np.int32(np.round(np.stack([540+(p[:,0]-ce)/s,cy-(p[:,1]-cn)/s],1)*16)); im=llevar(LEJ[0],DM['le'],cam); so=llevar(CER[2],DM['ce'],cam); A=dict(lineType=cv2.LINE_AA,shift=4)
    for lo in range(-94,-78): cv2.polylines(im,[q(np.stack(tm(np.linspace(-1,14,30),np.full(30,lo*1.)),1))],False,(24,66,108),1,**A)
    for la in range(-1,15): cv2.polylines(im,[q(np.stack(tm(np.full(30,la*1.),np.linspace(-94,-79,30)),1))],False,(24,66,108),1,**A)
    if zee>0:
        c=im.copy(); c[:]=0; cv2.fillPoly(c,[q(ZEE)],(30,150,215),**A); im=cv2.addWeighted(cv2.addWeighted(c,.42,im,1,0),zee,im,1-zee,0); p=q(ZEE); L=np.concatenate([[0],np.cumsum(np.hypot(*np.diff(p,axis=0).T))]); u=np.linspace(0,L[-1]*traz,200); p2=np.int32(np.stack([np.interp(u,L,p[:,k]) for k in(0,1)],1))
        g=np.zeros_like(im); cv2.polylines(g,[p2],False,CEL,14,**A); im=cv2.add(im,halo(g,9)); cv2.polylines(im,[p2],False,(190,240,255),4,**A)
    t=[q(p) for p in COSTA]; g=np.zeros_like(im); cv2.polylines(g,t,True,CEL,10,**A); im=cv2.add(im,cv2.convertScaleAbs(halo(g,10),alpha=.8)); ma=np.zeros((H,W),np.uint8); cv2.fillPoly(ma,t,255,**A); im=fundir(im,llevar(CER[1],DM['ce'],cam),ma)
    if prot>0: c=np.zeros((H,W),np.uint8); cv2.fillPoly(c,[q(p) for p in PROT],255,**A); im=tinte(im,c,so,(70,205,84),prot*.82)
    cv2.polylines(im,t,True,(170,225,245),2,**A)
    if aer>0:
        c=im.copy(); pp=q(AER); orden=np.argsort(AER[:,0])
        for k,i in enumerate(orden):
            a=ease((aer*1.6-k/len(AER)*.6)); r=9000/s*(1.7-.7*a)
            if a>0: cv2.circle(c,tuple(map(int,pp[i])),int(r*16),(150,40,48),-1,**A); cv2.circle(c,tuple(map(int,pp[i])),int(r*16),ROJ,2,**A)
        im=cv2.addWeighted(c,.62,im,.38,0); [cv2.circle(im,tuple(map(int,pp[i])),int(4*16*ease(aer*1.6-k/len(AER)*.6)),(255,150,150),-1,**A) for k,i in enumerate(orden)]
    if pob>0:
        g=np.zeros((H//2,W//2),np.float32)
        for (x,y),(_,_,n) in zip(q(CXY)/32,CIU):
            r=(5+np.sqrt(n)*1.9)*430/s; g+=np.exp(-((xx[:H//2,:W//2]-x)**2+(yy[:H//2,:W//2]-y)**2)/(2*(r*.62)**2))
        g=np.clip(cv2.resize(g,(W,H)),0,1)[...,None]*pob; im=fundir(im,np.full_like(im,AMA),(g[...,0]*.92*255).astype(np.uint8))
    return im
# ---- textos
CAPA={}
def capa(clave,dib,sombra=24,fza=1.5):
    if clave not in CAPA:
        im=Image.new('RGBA',(W,H),(0,0,0,0)); dib(ImageDraw.Draw(im),im)
        if sombra:
            s=im.getchannel('A').filter(ImageFilter.GaussianBlur(sombra)).point(lambda p:min(205,int(p*fza))); so=Image.new('RGBA',(W,H),(2,8,20,255)); so.putalpha(s); so.alpha_composite(im); im=so
        x0,y0,x1,y1=im.getbbox() or (0,0,1,1); a=np.asarray(im.crop((x0,y0,x1,y1))); CAPA[clave]=(a.copy(),x0,y0)
    return CAPA[clave]
def pon_capa(im,c,al=1,dy=0):
    if al<=0: return im
    a,x0,y0=c; y0+=dy; d0,d1=max(0,y0),min(H,y0+len(a)); a=a[d0-y0:d1-y0]; x1=x0+a.shape[1]; k=a[...,3:].astype(np.float32)*(al/255); im[d0:d1,x0:x1]=(im[d0:d1,x0:x1]*(1-k)+a[...,:3]*k).astype(np.uint8); return im
def titulo(im,cl,lineas,y,u,x=540,ancla='ma',sal=99,paso=1.08):
    def dib(d,_):
        yy_=y
        for t,tam,col in lineas: d.text((x,yy_),t,font=F(tam),fill=col,anchor=ancla); yy_+=int(tam*paso)
    a=ease(u/.28)*(1-ease((u-sal)/.2)); return pon_capa(im,capa(cl,dib),a,int(26*(1-ease(u/.35))))
def subtitulo(im,t):
    for i in range(7):
        for k,s in enumerate(SUB[i]):
            a,b=CO[i][k],CO[i][k+1]+(.12 if k==len(SUB[i])-1 else 0)
            if a<=t<b: return pon_capa(im,capa(('s',i,k),lambda d,_:d.text((540,1420),s,font=F(56),fill='white',anchor='ma'),14,2.4),ease((t-a)/.1))
    return im
LOGO=Image.open(M/'logo_tecspace_blanco.png').convert('RGBA'); LOGO=LOGO.crop(LOGO.getbbox())
def pie(im,cl,t,al=1): return pon_capa(im,capa(cl,lambda d,_:d.text((540,1512),t,font=F(27,False),fill=(205,220,235),anchor='ma'),10,2),al)
# ---- escenas: u = segundos desde el inicio de la escena, t = tiempo del video
PLA=(505000,1062000,425,800); MAR=(262000,735000,1130,1035)
def e0(u,t):
    k=ease((t-HAB[0][0]-.35)/1.7); cam=(mez(PLA[0],MAR[0],k),mez(PLA[1],MAR[1],k),PLA[2]*(MAR[2]/PLA[2])**k,mez(1035,MAR[3],k)); im=mapa(cam,ease((k-.25)/.6),ease((k-.2)/.8))
    im=titulo(im,'t0',[('10×',260,NAR),('más mar que tierra',84,'white')],200,u+.25); return pie(im,'p0','Mar: 530 903 km² (IGN) · Tierra: unos 51 100 km² · Relieve: SRTM y ETOPO1',ease((u-1.6)/.4))
def e1(u,t):
    im=cua(REAL,4+u,mez(1.5,1.62,u/3),540,1060); return titulo(im,'t1',[('¿Cohetes',150,'white'),('desde el mar?',150,NAR)],230,u-.1)
def e2(u,t):
    c=CO[2]; z=mez(1,.94,u/7); im=mapa((PLA[0],PLA[1],PLA[2]*z,PLA[3]),0,0,ease((t-c[1])/.5),np.clip((t-c[2])/.9,0,1),ease((t-c[3])/.6))
    im=titulo(im,'t2',[('¿Y en tierra?',120,'white')],190,u)
    for k,(tx,col) in enumerate((('Áreas protegidas',VER),('Espacio aéreo restringido',ROJ),('Zonas densamente pobladas',AMA))):
        def dib(d,_,k=k,tx=tx,col=col): d.ellipse((150,1168+k*70,182,1200+k*70),fill=col); d.text((206,1184+k*70),tx,font=F(48),fill='white',anchor='lm')
        im=titulo_c(im,('l',k),dib,t-c[k+1])
    return pie(im,'p2','Mapa: Ing. M. Loaiza (SNIT, SINAC, DGAC) · Relieve: SRTM · Radio rojo ilustrativo',ease((u-.6)/.4))
def titulo_c(im,cl,dib,u): return pon_capa(im,capa(cl,dib,16,2),ease(u/.25),int(18*(1-ease(u/.3))))
def e3(u,t):
    c=CO[3][1]
    if t<c: return foto('marlup_cam4_aerea',960,mez(607,470,u/3),mez(560,560,u/3),1000)
    v=t-c; return titulo(cua(REAL,.9+v*1.15,mez(1.55,1.8,v/2.4),540,1090),'t3',[('El piso',170,'white'),('se mueve.',170,NAR)],220,v-.05)
def e4(u,t):
    d=FIN[4]-INI[4]; tc=2.6+u*1.0; z=mez(1.55,1.7,u/d); a=cua(REAL,tc,z,540,1090); b=cua(CIN,tc,z,540,1090); y=int(H*ease((u-.25)/1.0)); im=a; im[:y]=b[:y]
    if 0<y<H: g=np.exp(-((np.arange(H)-y)/7.)**2)[:,None,None].astype(np.float32)*.95; g2=np.exp(-((np.arange(H)-y)/60.)**2)[:,None,None].astype(np.float32)*.35; im=np.clip(im+np.array(CEL,np.float32)*(g+g2),0,255).astype(np.uint8)
    k=ease((t-CO[4][1])/.5); ang=np.radians(2.87)*np.sin((t-CO[4][1])*2.2-0.0)*k if t<CO[4][2] else np.radians(2.87)*mez(np.sin((CO[4][2]-CO[4][1])*2.2),1,ease((t-CO[4][2])/.5))
    if k>0:
        yb=640; L=400; A=dict(lineType=cv2.LINE_AA,shift=4); P=lambda x,y:(int(x*16),int(y*16)); o=im.copy(); dx,dy=L*np.cos(ang),L*np.sin(ang)
        for s in(-1,1): cv2.fillPoly(o,[np.int32([P(540,yb),P(540+s*L,yb),P(540+s*dx,yb-s*dy)])],NAR,**A)
        im=cv2.addWeighted(o,.55*k,im,1-.55*k,0); [cv2.line(im,(140+j*40,yb),(160+j*40,yb),(210,225,240),3,cv2.LINE_AA) for j in range(20)]; cv2.line(im,P(540-dx,yb+dy),P(540+dx,yb-dy),NAR,7,**A); cv2.circle(im,(540,yb),11,(255,255,255),-1,cv2.LINE_AA)
    im=titulo(im,'t4',[('Olas de 2 m',96,'white')],190,t-CO[4][0]); im=titulo(im,'t4b',[('casi 3°',190,NAR)],300,t-CO[4][2])
    return pie(im,'p4','Simulación: olas de 2 m cada 10 s inclinan la base hasta 2,87°',ease((t-CO[4][2])/.3))
def e5(u,t):
    c=CO[5]
    if t<c[1]: im=foto('marlup_15g_cam6_ojodepez',955,mez(980,900,u/2.5),560,1010)
    elif t<c[2]: v=(t-c[1])/(c[2]-c[1]); im=foto('marlup_cam8_macro190mm',mez(600,1290,ease(v)),606,540,960)
    else: v=t-c[2]; im=foto('marlup_15g_cam7_zoom150mm',mez(985,1020,v/2),606,540,960)
    if t<c[1]: im=titulo(im,'t5',[('MARLUP',170,'white')],210,u-.1)
    elif t<c[2]: im=titulo(im,'t5b',[('6 cilindros',150,'white'),('hidráulicos',150,NAR)],210,t-c[1])
    else: im=titulo(im,'t5c',[('La mesa',140,'white'),('se corrige',140,NAR)],210,t-c[2])
    for k,tx in enumerate(('Sensor','Cinemática inversa','Cilindros')):
        x0,x1=((70,290),(330,730),(770,1010))[k]; on=t>=(c[0]+.5,c[1]-.15,c[1]+.6)[k]
        def dib(d,_,x0=x0,x1=x1,tx=tx,on=on,k=k):
            d.rounded_rectangle((x0,1290,x1,1366),20,fill=(*NAR,255) if on else (12,34,66,225),outline=(*CEL,255) if not on else None,width=2); d.text(((x0+x1)//2,1328),tx,font=F(38),fill='white',anchor='mm')
            if k<2: d.text((x1+20,1326),'›',font=F(52),fill='white',anchor='mm')
        im=pon_capa(im,capa(('c',k,bool(on)),dib,12,1.4),ease((u-.3)/.3))
    return pie(im,'p5','Render ilustrativo: base a 15°, para que se note',ease((u-.4)/.3)) if not c[1]<=t<c[2] else im
def e6(u,t):
    c=CO[6][1]; im=cua(REAL,6.2+u*.95,mez(1.3,1.12,ease(u/6)),540,1090)
    if t<c: return titulo(im,'t6',[('Hoy: en',130,'white'),('simulación',150,NAR)],220,u-.1)
    v=t-c; k=ease(v/.6)*.6; g=np.clip(1-(np.arange(H)-850)/500,0,1)[:,None,None]; im=(im*(1-k*g)+np.array([2,16,42])*k*g).astype(np.uint8)
    def dib(d,im2): l=LOGO.resize((620,round(LOGO.height*620/LOGO.width)),Image.LANCZOS); im2.alpha_composite(l,(230,300)); d.text((540,520),'Seguinos',font=F(120),fill=NAR,anchor='ma'); d.text((540,655),'@tecspace_cr',font=F(76),fill='white',anchor='ma')
    im=titulo_c(im,'fin',dib,v-.1); return pie(im,'p6','Proyecto MARLUP de TECSPACE · Render y simulación · Voz y música con IA',ease((v-.3)/.3))
ESC=[e0,e1,e2,e3,e4,e5,e6]
def cuadro(t):
    i=max(k for k in range(7) if t>=INI[k]-1e-6); im=ESC[i](t-INI[i],t); im=np.ascontiguousarray(im)
    if i in(1,3,5,6) and t-INI[i]<.1: im=cv2.addWeighted(im,1,np.full_like(im,255),.45*(1-(t-INI[i])/.1),0)
    return subtitulo(im,t)
def hoja(ts,nom,col=7):
    w=300; h=533; o=Image.new('RGB',(col*w,-(-len(ts)//col)*h),(18,20,26)); [o.paste(Image.fromarray(cuadro(t)).resize((w-6,h-6),Image.LANCZOS),(k%col*w,k//col*h)) for k,t in enumerate(ts)]; o.save(nom)
muestras=[HAB[0][0]+.2,HAB[0][0]+1.3,HAB[0][1]-.1,INI[1]+1.2]+[c+.75 for c in CO[2][:4]]+[INI[3]+.9,CO[3][1]+.9]+[INI[4]+.75,CO[4][1]+.7,CO[4][2]+.7]+[CO[5][0]+.8,CO[5][1]+.6,CO[5][2]-.25,CO[5][2]+.7]+[CO[6][0]+.8,CO[6][1]+1.2,D-.2]
def audio():
    N=int(D*SR); s=np.zeros((N,2)); t=np.arange(N)/SR
    def pon(t0,x,g,pan=0):
        j=max(0,int(t0*SR)); x=x[:max(0,N-j)]; s[j:j+len(x),0]+=g*x*(1-max(0,pan)); s[j:j+len(x),1]+=g*x*(1+min(0,pan))
    env=np.zeros(N)
    for i,a in((1,.8),(3,.9),(4,.6),(5,.4),(6,.8)): env+=a*np.clip((t-INI[i])/.35+.5,0,1)*np.clip((FIN[i]-t)/.35+.5,0,1)
    for c in(0,1):
        r=rng.normal(size=N); ola=norm(fil(r,120,900)*(.55+.45*np.sin(2*np.pi*t/4.3+c*.5))**2+.35*fil(r,900,3800)*(.5+.5*np.sin(2*np.pi*t/4.3-1+c*.5))**3+1.2*fil(r,35,120)); s[:,c]+=ola*env*.42          # olas
    a,b=CO[5][1],CO[5][2]; u=seg(b-a+.5); f=np.interp(u,[0,.3,b-a,b-a+.5],[48,72,84,50]); ph=2*np.pi*np.cumsum(f)/SR; hid=norm((np.sin(ph)+.5*np.sin(2*ph)+.25*np.sin(3*ph)+.35*fil(rng.normal(size=len(u)),150,900))*np.minimum(1,u/.15)*np.minimum(1,(u[-1]-u)/.4)); pon(a,hid,.34)   # hidraulica
    pon(HAB[0][0]+.3,soplido(1.7,150,1800,.8),.3); pon(HAB[0][0]+2,golpe(1.8,38),.5)
    for k in(1,3,5,6): pon(INI[k]-.3,soplido(.5,250,3000,.8),.34,(-.3,.3)[k%2]); pon(INI[k],golpe(1.3,44),.42)
    pon(CO[3][1],golpe(1.6,36),.55); pon(INI[4]+.25,soplido(1.1,300,4200,.6),.3)
    for k in(1,2,3): pon(CO[2][k],golpe(.9,58),.38); pon(CO[2][k],tic(),.22)
    for k in range(26): pon(CO[2][2]+k*.028,tic(),.05*rng.uniform(.5,1),rng.uniform(-.6,.6))
    for x in(CO[5][0]+.5,CO[5][1]-.15,CO[5][1]+.6): pon(x,tic(),.24)
    pon(CO[4][2],brillo(740),.13); pon(CO[6][1],brillo(988),.13); pon(CO[6][1],golpe(2.4,34),.6); guardar(T/'sfx.wav',s*.8)
    v=np.zeros(N)
    for x,(a,_) in zip(VZ,HAB): j=int(a*SR); v[j:j+len(x)]+=x[:N-j]
    guardar(T/'voz.wav',v)
cv2.setNumThreads(2); NF=round(D*FPS); pe=np.cumsum([[.4,.26,.6,.22,.7,.17,.25][max(k for k in range(7) if i/FPS>=INI[k]-1e-6)] for i in range(NF)]); TR=[0]+[int(np.searchsorted(pe,pe[-1]*k/3)) for k in(1,2)]+[NF]
if 'tiempos' in sys.argv:
    import time,traceback
    for i in range(7):
        q=[]
        for t in np.arange(INI[i]+.02,FIN[i],.4):
            a=time.time()
            try: cuadro(t)
            except Exception: print('FALLA',i,round(t,2),traceback.format_exc()[-400:]); break
            q.append(time.time()-a)
        print('escena',i,'s por cuadro',np.round(np.median(q),2),flush=True)
    sys.exit()
if 'mapas' in sys.argv: hoja([HAB[0][0]+.2,HAB[0][0]+1.1,HAB[0][1]-.1]+[c+.75 for c in CO[2][:4]],T/'mapas.png'); sys.exit()
if 'prueba' in sys.argv: hoja(muestras,T/'prueba.png'); sys.exit()
if 'tramo' in sys.argv:
    k=int(sys.argv[-1]); a,b=TR[k],TR[k+1]
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','veryfast','-crf','13','-pix_fmt','yuv420p','-threads','2',str(T/f'tramo{k}.mp4')],stdin=subprocess.PIPE)
    for i in range(a,b): p.stdin.write(cuadro(i/FPS).tobytes())
    p.stdin.close(); assert p.wait()==0; sys.exit()
if 'audio' in sys.argv: audio(); sys.exit()
if 'unir' not in sys.argv: audio(); ps=[subprocess.Popen([sys.executable,'-B',__file__,'tramo',str(k)]) for k in range(3)]; assert not any(p.wait() for p in ps)
(T/'l.txt').write_text(''.join(f"file 'tramo{k}.mp4'\n" for k in range(3))); sal=R/'reel_marlup_v1.mp4'
ff('-f','concat','-i',T/'l.txt','-i',M/'musica.mp3','-i',T/'sfx.wav','-i',T/'voz.wav','-filter_complex',
 f'[3:a]loudnorm=I=-15:TP=-2,aresample=48000,apad,atrim=0:{D},asplit=3[v][k][k2];[1:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{D},volume=0.32[m];[m][k]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=300[md];'
 f'[2:a][k2]sidechaincompress=threshold=0.03:ratio=3.2:attack=12:release=350[e];[md][e][v]amix=3:duration=first:normalize=0,alimiter=limit=0.89:level=0,afade=t=out:st={D-1.2}:d=1.2[a]',
 '-map','0:v','-map','[a]','-t',D,'-c:v','libx264','-preset','medium','-b:v','2000k','-maxrate','4000k','-bufsize','6000k','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',sal); print(sal)
