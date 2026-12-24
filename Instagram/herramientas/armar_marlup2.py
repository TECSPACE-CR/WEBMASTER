"""Reel de MARLUP v2: todo animado. Cuadros 3D de marlup_3d.py y marlup_mapa3d.py + graficos. python armar_marlup2.py prueba|audio|tramo k|unir"""
import sys; ARG=sys.argv[1:]
from pathlib import Path
A=Path(__file__).resolve().parent/'armar_marlup.py'; FTE=A.read_text('utf-8').replace('__file__',repr(str(A)))
i=FTE.index("REAL,CIN="); exec(FTE[:i]); CIN,REAL=Clip('marlup_cinematico_12s'),Clip('marlup_v2_12s'); j=FTE.index('# ---- textos'); exec(FTE[j:FTE.index('# ---- escenas')])
BB=T/'b'; LAB=Path.home()/'Desktop/SII 2026/LAB-DE-CONTROL-GR5/v2-stewart/MUJOCO/datos_render'; SE=np.load(LAB/'senales.npz'); SC=[str(c) for c in SE['columnas']]; SD=SE['datos']; sen=lambda n,t: np.interp(t,SD[:,0],SD[:,SC.index(n)])
T0=dict(caida=12.,olas=15.,espacio=17.,mueve=13.2,marlup=18.2,cilindros=14.,mesa=20.6,cierre=15.6); PT={k:np.load(BB/f'{k}.npz') for k in T0}
def reb(x): x=np.clip(x,0,1); return 1-np.exp(-5.5*x)*np.cos(9*x) if x<1 else 1.
def toma(n,t):
    """cuadro de una toma 3D en el segundo t de la toma; mezcla dos cuadros vecinos si t cae entre ambos"""
    L=TM.setdefault(n,sorted((BB/n).glob('*.jpg'))); k=int(np.clip(round(t*30),0,len(L)-1)); im=cv2.imdecode(np.fromfile(L[k],np.uint8),1)[...,::-1]; im=cv2.resize(im,(W,H),interpolation=cv2.INTER_CUBIC); f=cv2.GaussianBlur(im,(0,0),1.6); im=cv2.addWeighted(im,1.45,f,-.45,0)
    b=cv2.resize(im,(W//6,H//6),interpolation=cv2.INTER_AREA); b=cv2.GaussianBlur(cv2.subtract(b,np.full_like(b,175)),(0,0),7); return cv2.add(im,cv2.resize(b,(W,H)))   # nitidez + resplandor
TM={}
def camara(im,z=1.,dx=0.,dy=0.,rot=0.,cx=540,cy=960):
    m=cv2.getRotationMatrix2D((cx,cy),rot,z); m[0,2]+=dx; m[1,2]+=dy; return cv2.warpAffine(im,m,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
SPR={}
def spr(cl,w,h,dib,sombra=16,fz=1.7):
    """dibujo suelto con sombra, en su propio lienzo"""
    if cl not in SPR:
        m=60; im=Image.new('RGBA',(w+2*m,h+2*m),(0,0,0,0)); dib(ImageDraw.Draw(im),im,m)
        s=im.getchannel('A').filter(ImageFilter.GaussianBlur(sombra)).point(lambda p:min(200,int(p*fz))); so=Image.new('RGBA',im.size,(2,8,20,255)); so.putalpha(s); so.alpha_composite(im); a=np.asarray(so).astype(np.float32); a[...,:3]*=a[...,3:]/255; SPR[cl]=a
    return SPR[cl]
def poner(im,a,cx,cy,s=1.,al=1.,rot=0.,gy=0.,gx=0.,des=0):
    """coloca un sprite con escala, giro y perspectiva (gy, gx en grados); des = desenfoque de movimiento vertical en px"""
    if al<=.01 or s<=.02: return im
    h,w=a.shape[:2]; P=np.float32([[-w/2,-h/2,0],[w/2,-h/2,0],[w/2,h/2,0],[-w/2,h/2,0]])*s; r,y,x=np.radians([rot,gy,gx]); Rz=np.array([[np.cos(r),-np.sin(r),0],[np.sin(r),np.cos(r),0],[0,0,1]]); Ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]]); Rx=np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]])
    Q=P@(Rz@Ry@Rx).T; k=1500/(1500+Q[:,2]); Q=np.float32(Q[:,:2]*k[:,None]+[cx,cy]); x0,y0=np.floor(Q.min(0)).astype(int)-2; x1,y1=np.ceil(Q.max(0)).astype(int)+2; y0-=des; y1+=des; X0,Y0,X1,Y1=max(0,x0),max(0,y0),min(W,x1),min(H,y1)
    if X1<=X0 or Y1<=Y0: return im
    M=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]),Q-np.float32([X0,Y0])); b=cv2.warpPerspective(a,M,(X1-X0,Y1-Y0),flags=cv2.INTER_AREA if s<.8 else cv2.INTER_LINEAR)
    if des>2: b=cv2.blur(b,(1,des))
    im[Y0:Y1,X0:X1]=np.clip(im[Y0:Y1,X0:X1]*(1-b[...,3:]/255*al)+b[...,:3]*al,0,255).astype(np.uint8); return im
def letra(tx,tam,col,neg=True):
    f=F(tam,neg); x0,y0,x1,y1=f.getbbox(tx); w=int(f.getlength(tx))+6; h=int(tam*1.22); return spr(('t',tx,tam,col,neg),w,h,lambda d,i,m:d.text((m,m),tx,font=f,fill=col),18,1.6),w
def cinetico(im,lineas,y,u,modo='golpe',sal=99,sep=.09,xc=540,giro=0,abre=0.):
    """lineas = [(texto, tamano, color, retraso)]; cada palabra entra sola: golpe (grande a chico con rebote), sube, letras"""
    fo=np.clip((sal-u)/.18,0,1); yy=y
    for tx,tam,col,re_ in lineas:
        pz=list(tx) if modo=='letras' else tx.split(' '); esp=F(tam).getlength(' '); an=[F(tam).getlength(p) for p in pz]; hu=(abre*tam if modo=='letras' else esp); tot=sum(an)+hu*(len(pz)-1); x=xc-tot/2
        for k,p in enumerate(pz):
            if p.strip():
                v=u-re_-k*(.045 if modo=='letras' else sep); a=np.clip(v/.12,0,1)*fo
                if v>0:
                    s_,_=letra(p,tam,col); r=reb(v/.55); s=(1+(1-r)*1.1) if modo=='golpe' else (.6+.4*r); dy=(1-r)*(90 if modo!='golpe' else 0); des=int(max(0,(1-v/.14))*46); cx_=x+an[k]/2; cy_=yy+tam*.61+dy; g=np.radians(giro)
                    poner(im,s_,xc+(cx_-xc)*np.cos(g)-(cy_-y)*np.sin(g),y+(cx_-xc)*np.sin(g)+(cy_-y)*np.cos(g),s*(1+.012*np.sin(u*2.2+k)),a,rot=giro+(1-r)*(-7 if k%2 else 7),des=des)
            x+=an[k]+hu
        yy+=tam*1.04
    return im
def tarjeta(cl,w,h,dib,borde=CEL): return spr(cl,w,h,lambda d,i,m:(d.rounded_rectangle((m,m,m+w,m+h),26,fill=(8,26,54,236),outline=(*borde,255),width=3),dib(d,m)),26,1.3)
def entra(im,a,cx,cy,u,lado=1,s=1.,sal=99):
    """tarjeta que entra girando en 3D con rebote y queda flotando"""
    if u<=0: return im
    r=reb(u/.75); return poner(im,a,cx+(1-r)*lado*420,cy+5*np.sin(u*2.3),s*(.75+.25*r),np.clip(u/.12,0,1)*np.clip((sal-u)/.18,0,1),rot=(1-r)*lado*6,gy=lado*(-62*(1-r)-9)+4*np.sin(u*1.5),gx=3*np.sin(u*1.9+1))
def lin(im,p,q,c,g=3,al=1.):
    o=im if al>=1 else im.copy(); cv2.line(o,tuple(int(v*8) for v in p),tuple(int(v*8) for v in q),c,g,cv2.LINE_AA,3); return im if al>=1 else cv2.addWeighted(o,al,im,1-al,0)
def rotulo(im,tx,p,q,u,col=CEL,sub=None,sal=99):
    """punto con ondas sobre la pieza + linea que crece + etiqueta; p sigue la pieza"""
    if u<=0 or u>sal: return im
    p=np.array(p,float); q=np.array(q,float)
    for k in range(2):
        f=(u*1.1+k*.5)%1; o=im.copy(); cv2.circle(o,(int(p[0]*8),int(p[1]*8)),int((12+46*f)*8),col,3,cv2.LINE_AA,3); im=cv2.addWeighted(o,(1-f)*.8,im,1-(1-f)*.8,0)
    cv2.circle(im,(int(p[0]*8),int(p[1]*8)),72,(255,255,255),-1,cv2.LINE_AA,3); cv2.circle(im,(int(p[0]*8),int(p[1]*8)),72,col,3,cv2.LINE_AA,3); r=ease(u/.3); lin(im,p,p+(q-p)*r,col,4)
    if u>.2:
        f1=F(40); w=int(max(f1.getlength(tx),F(28,False).getlength(sub or ''))+44); h=104 if sub else 66; a=spr(('r',tx,sub),w,h,lambda d,i,m:(d.rounded_rectangle((m,m,m+w,m+h),16,fill=(6,20,44,240),outline=(*col,255),width=3),d.text((m+22,m+(10 if sub else 11)),tx,font=f1,fill='white'),d.text((m+22,m+58),sub or '',font=F(28,False),fill=(190,215,235))),14,1.4); b=reb((u-.2)/.5); poner(im,a,q[0],q[1],.5+.5*b,np.clip((u-.2)/.1,0,1))
    return im
def flujo(im,u,on):
    x=[(60,300),(352,728),(780,1020)]
    for k,tx in enumerate(('Sensor','Cinemática inversa','Cilindros')):
        v=u-.12*k
        if v<=0: continue
        act=u>=on[k]; x0,x1=x[k]; a=spr(('fl',k,act),x1-x0,78,lambda d,i,m:(d.rounded_rectangle((m,m,m+x1-x0,m+78),22,fill=(*NAR,255) if act else (8,26,54,236),outline=(*(NAR if act else CEL),255),width=3),d.text((m+(x1-x0)//2,m+39),tx,font=F(39),fill='white',anchor='mm')),12,1.3)
        p=1+.16*np.exp(-6*max(0,u-on[k]))*(act); poner(im,a,(x0+x1)/2,1288+(1-reb(v/.5))*70,p,np.clip(v/.12,0,1))
        if k<2 and v>.3:
            xa,xb=x1+4,x[k+1][0]-4; lin(im,(xa,1288),(xb,1288),(150,200,230),4)
            for h_ in range(2): f=(u*2.2+h_*.5)%1; cv2.circle(im,(int(xa+(xb-xa)*f),1288),7,NAR if act else CEL,-1,cv2.LINE_AA)
    return im
nota=lambda im,cl,tx,al: pon_capa(im,capa(('n',cl),lambda d,_:d.text((540,1452),tx,font=F(29,False),fill=(215,228,240),anchor='ma'),12,2.4),al)
def esquinas(im,cx,cy,w,h,u,col=CEL):
    if u<=0: return im
    r=reb(u/.6); k=1+(1-r)*.9; w*=k; h*=k; L=52
    for sx in(-1,1):
        for sy in(-1,1): p=(cx+sx*w/2,cy+sy*h/2); lin(im,p,(p[0]-sx*L,p[1]),col,5); lin(im,p,(p[0],p[1]-sy*L),col,5)
    return im
P2=lambda n,p,u: PT[n][p][int(np.clip(round(u*30),0,len(PT[n][p])-1))]
def cuadro_cine(n,u):
    L=TM.setdefault('c'+n,{int(p.stem):p for p in (T/'c'/n).glob('*.jpg')}); k=round(u*30); k=min(L,key=lambda x:abs(x-k)); return cv2.imdecode(np.fromfile(L[k],np.uint8),1)[...,::-1]
def cine(im,n,u,k):
    """barrido hacia la vista cinematica original, generada con la misma camara e instante de la toma 3D; k 0..1 = altura"""
    if k<=0: return im
    y=int(H*min(1,k)); im=im.copy(); im[:y]=cuadro_cine(n,u)[:y]
    if y<H: im[max(0,y-5):y+5]=CEL
    return im
# ---- escenas
def e0(u,t):
    im=toma('mapa_mar',t); 
    n=int(np.clip(1+9*ease((t-.35)/.75),1,10)); g=np.exp(-7*max(0,t-1.1))*(t>1.1); a,_=letra(f'{n}×',290,NAR); poner(im,a,540,330,(.55+.45*reb((t+.12)/.5))*(1+.28*g),1,rot=-4*g)
    cinetico(im,[('más mar que tierra',88,'white',.95)],470,t,sep=.12)
    if t>1.45: km=int(530903*ease((t-1.45)/.35)); a=tarjeta(('km',km),560,150,lambda d,m:(d.text((m+280,m+16),f'{km:,}'.replace(',',' ')+' km²',font=F(70),fill='white',anchor='ma'),d.text((m+280,m+98),'de mar (IGN)',font=F(34,False),fill=CEL,anchor='ma'))); SPR.pop(('km',km)) if km<530903 else 0; entra(im,a,540,1262,t-1.45)
    return nota(im,'0','Relieve real: SRTM y ETOPO1 · altura exagerada',ease((t-.5)/.3))
def e1(u,t):
    im=toma('caida',u)
    if u<.5: q=1-ease((u-.3)/.2); m=np.clip((np.hypot(np.arange(W)-540,np.arange(H)[:,None]-960)-230)/160,0,1)[...,None]*q; im=(im*(1-m)+np.median(im[::16,::16].reshape(-1,3),0)*SOM*m).astype(np.uint8)
    if u<.34: k=ease(u/.34); im=cv2.addWeighted(im,k,toma('mapa_mar',t),1-k,0)
    im=cinetico(im,[('¿Cohetes',165,'white',.16),('desde el mar?',142,NAR,1.0)],170,u); p=P2('caida','punta',u); b=P2('caida','base',u); im=esquinas(im,(p[0]+b[0])/2,(p[1]+b[1])/2+20,abs(b[1]-p[1])*1.25+80,abs(b[1]-p[1])*1.5+110,u-1.35); return im
CAP=(('Áreas protegidas',VER),('Espacio aéreo restringido',ROJ),('Zonas densamente pobladas',AMA))
def e2(u,t):
    c=CO[2]; g=sum(np.exp(-9*(t-c[k]))*(t>c[k]) for k in(1,2,3)); im=camara(toma('mapa_capas',u),1.02+.013*u+.035*g,rot=.5*g+.35*np.sin(u*.8)); im=cinetico(im,[('¿Y en tierra?',132,'white',.1)],180,u,'letras')
    for k,(tx,col) in enumerate(CAP):
        a=tarjeta(('cap',k),700,92,lambda d,m,col=col,tx=tx:(d.ellipse((m+28,m+28,m+64,m+64),fill=col),d.text((m+92,m+46),tx,font=F(45),fill='white',anchor='lm')),col); im=entra(im,a,540,372+k*74,t-c[k+1],-1 if k%2 else 1,.70)
    return nota(im,'2','Mapa: Ing. M. Loaiza (SNIT, SINAC, DGAC) · volúmenes ilustrativos',ease((u-.6)/.4))
def e3(u,t):
    c=CO[3][1]
    if t<c: im=toma('espacio',u); v=t-CO[3][0]+.1; return cinetico(im,[('espacio',150,'white',.05)],200,v,'letras',sal=c-CO[3][0],abre=.02+.30*ease(v/1.5))
    v=t-c; im=toma('mueve',v); q=np.sin(v*5.2)*np.exp(-v*.5); im=camara(im,1.06+.10*np.exp(-9*v),6*np.sin(v*31)*np.exp(-5*v),9*np.sin(v*27)*np.exp(-5*v),rot=1.3*np.sin(v*3.3)); return cinetico(im,[('El piso',165,'white',.35),('se mueve',165,NAR,.62)],190,v,giro=5*q)
def e4(u,t):
    c=CO[4]; d=FIN[4]-INI[4]; k=ease((u-.15)/.8); im=cine(toma('olas',u) if k<1 else np.zeros((H,W,3),np.uint8),'olas',u,k)
    v=t-c[0]
    def ola(d_,m):
        d_.text((m+34,m+18),'Olas de 2 m',font=F(62),fill='white'); d_.text((m+34,m+92),'cada 10 s',font=F(40,False),fill=CEL)
    im=entra(im,tarjeta('ola',620,300,ola),540,330,v,1,sal=c[2]-c[0]-.05)
    if .35<v<c[2]-c[0]-.05:
        xs=np.linspace(265,815,120); ys=400+34*np.sin((xs-265)/550*4*np.pi-v*3.2); cv2.polylines(im,[np.int32(np.stack([xs,ys],1)*8)],False,CEL,6,cv2.LINE_AA,3); lin(im,(800,366),(800,434),NAR,4); [lin(im,(786,y_),(814,y_),NAR,4) for y_ in(366,434)]; k=60; x_=265+((v*3.2/(4*np.pi)*550)%550); cv2.circle(im,(int(x_),int(400+34*np.sin((x_-265)/550*4*np.pi-v*3.2))),11,(255,255,255),-1,cv2.LINE_AA)
    w=t-c[1]
    if w>0:
        am=2.87; an=am*np.sin(w*2.2) if t<c[2] else am*mez(np.sin((c[2]-c[1])*2.2),1,ease((t-c[2])/.4)); k=reb(w/.6); yb=700; L=410*k; r=np.radians(an); dx,dy=L*np.cos(r),L*np.sin(r); o=im.copy()
        for s in(-1,1): cv2.fillPoly(o,[np.int32(np.array([(540,yb),(540+s*L,yb),(540+s*dx,yb-s*dy)])*8)],NAR,cv2.LINE_AA,3)
        im=cv2.addWeighted(o,.55,im,.45,0); [lin(im,(540-L+j*2*L/20,yb),(540-L+(j+.5)*2*L/20,yb),(225,238,250),3) for j in range(20)]; lin(im,(540-dx,yb+dy),(540+dx,yb-dy),NAR,8); cv2.circle(im,(540,yb),12,(255,255,255),-1,cv2.LINE_AA)
    if t>c[2]:
        x=t-c[2]; im=cinetico(im,[('casi 3°',235,NAR,0)],215,x); g=f'{2.87*ease(x/.7):.2f}°'.replace('.',','); a=tarjeta(('g',g),420,104,lambda d_,m:(d_.text((m+210,m+52),'Máximo: '+g,font=F(48),fill='white',anchor='mm'))); SPR.pop(('g',g)) if x<.7 else 0; im=entra(im,a,540,545,x-.25,-1)
        im=nota(im,'4','Simulación de la base con olas de 2 m cada 10 s',ease(x/.3))
    return im
def cua_cin(t,z,CL=None): im=np.asarray((CL or CIN)[int(np.clip(t*30,0,359))]); f=SEG_; k=np.clip(t*30,0,359); cx=540+(np.interp(k,f[:,0],f[:,1])-540)*.92; x,y=np.clip(cx-W/z/2,0,W-W/z),np.clip(1080-H/z*.55,0,H-H/z); return cv2.warpAffine(im,np.float32([[z,0,-x*z],[0,z,-y*z]]),(W,H),flags=cv2.INTER_CUBIC)
SEG_=np.load(R/'datos'/'seguimiento.npy')
def medidores(d,m,ts):
    d.text((m+30,m+18),'Carrera de los 6 cilindros',font=F(38),fill='white')
    for k in range(6):
        x=m+52+k*98; v=float(np.clip((sen(f'x{k+1}',ts)-.15)/.16,0.03,1)); d.rounded_rectangle((x,m+82,x+50,m+262),12,fill=(20,48,86)); d.rounded_rectangle((x,m+262-180*v,x+50,m+262),12,fill=NAR if k%2 else CEL); d.text((x+25,m+290),str(k+1),font=F(32),fill='white',anchor='mm')
def grafica(d,m,ts):
    d.text((m+30,m+16),'Inclinación',font=F(40),fill='white'); x0,y0,w,h=m+30,m+84,620,170; [d.line((x0,y0+h*j/3,x0+w,y0+h*j/3),fill=(34,66,104),width=2) for j in range(4)]; tt=np.linspace(ts-2.6,ts,110)
    for (a,b),col,g in((('base_roll','base_pitch'),NAR,6),(('mesa_roll','mesa_pitch'),CEL,7)): v=np.hypot(sen(a,tt),sen(b,tt))/.15; p=[(x0+w*i/109,y0+h*(1-min(1,q))) for i,q in enumerate(v)]; d.line(p,fill=col,width=g,joint='curve'); d.ellipse((p[-1][0]-10,p[-1][1]-10,p[-1][0]+10,p[-1][1]+10),fill='white')
    for x,tx,col in((x0,'Base',NAR),(x0+190,'Mesa',CEL)): d.rounded_rectangle((x,m+272,x+34,m+288),8,fill=col); d.text((x+46,m+280),tx,font=F(36),fill='white',anchor='lm')
def e5(u,t):
    c=CO[5]; on=(c[0]-INI[5]+.45,c[1]-INI[5]-.1,c[1]-INI[5]+.55)
    if t<c[1]: im=cine(toma('marlup',u),'marlup',u,ease((t-c[0]-.15)/.55)); im=camara(im,1+.5*(1-reb(u/.6))*(u<.6)); im=cinetico(im,[('MARLUP',205,'white',.12)],165,u,'letras',sal=c[1]-INI[5],abre=.02);
    elif t<c[2]:
        v=t-c[1]; im=cine(toma('cilindros',v),'cilindros',v,1-ease((v-.75)/.55)); ts=T0['cilindros']+v; im=camara(im,1.02+.12*np.exp(-10*v)); im=cinetico(im,[('6 cilindros',150,'white',0),('hidráulicos',150,NAR,.3)],150,v,sal=c[2]-c[1])
        a=tarjeta('med',650,320,lambda d,m:medidores(d,m,ts)); SPR.pop('med'); im=entra(im,a,540,590,v-.45,1,.80)
    else:
        v=t-c[2]; im=toma('mesa',v); ts=T0['mesa']+v; im=camara(im,1.02+.10*np.exp(-10*v)); im=cinetico(im,[('La mesa',145,'white',0),('se corrige',145,NAR,.25)],150,v); a=tarjeta('gra',680,316,lambda d,m:grafica(d,m,ts)); SPR.pop('gra'); im=entra(im,a,540,610,v-.1,-1,1.0)
    return nota(flujo(im,u-.25,[x-.25 for x in on]),'5','Movimiento tomado de la simulación con olas de 2 m',ease((u-.4)/.3))
def e6(u,t):
    c=CO[6][1]; im=toma('cierre',u); im=cine(im,'cierre',u,ease((u-.95)/.5)*(1-ease((t-c+.45)/.45)))
    if t<c: im=camara(im,1+.08*np.exp(-8*u)); im=esquinas(im,540,985,860,760,u-.3); return cinetico(im,[('Hoy: en',140,'white',.25),('simulación',158,NAR,1.05)],165,u,sal=c-INI[6])
    v=t-c; k=ease(v/.6)*.55; g=np.clip(1-(np.arange(H)-900)/520,0,1)[:,None,None].astype(np.float32); im=(im*(1-k*g)+np.array([2,16,42],np.float32)*k*g).astype(np.uint8)
    l=LOGO.resize((640,round(LOGO.height*640/LOGO.width)),Image.LANCZOS); a=spr('logo',640,l.height,lambda d,i,m:i.alpha_composite(l,(m,m)),20,1.4); r=reb((v-.05)/.7); poner(im,a,540,335,.7+.3*r,np.clip(v/.15,0,1),gy=-50*(1-r)+3*np.sin(v*1.4))
    im=cinetico(im,[('Seguinos',140,NAR,.12)],430,v,'letras'); im=cinetico(im,[('@tecspace_cr',80,'white',.5)],590,v)
    q=v-1.05
    if q>0:      # boton Seguir que se toca y cambia a Siguiendo
        to=1.15; si=q>to; b=spr(('b',si),400,100,lambda d,i,m:(d.rounded_rectangle((m,m,m+400,m+100),28,fill=(26,52,88,255) if si else (0,120,240,255),outline=(*CEL,255) if si else None,width=3),d.text((m+200,m+50),'Siguiendo' if si else 'Seguir',font=F(52),fill='white',anchor='mm')),18,1.5); ap=1-.10*np.exp(-((q-to)/.07)**2); poner(im,b,540,762,(.6+.4*reb(q/.5))*ap,np.clip(q/.12,0,1))
        if q>.35:
            z=ease((q-.35)/(to-.42)); x,y=mez(860,640,z),mez(1120,790,z); f=np.clip((q-to)/.45,0,1)
            if 0<f<1: o=im.copy(); cv2.circle(o,(620,770),int(20+110*f),(255,255,255),6,cv2.LINE_AA); im=cv2.addWeighted(o,1-f,im,f,0)
            pt=np.array([(0,0),(0,62),(15,49),(25,72),(36,67),(26,45),(46,45)])*1.25+[x,y]; cv2.fillPoly(im,[np.int32(pt*8)],(255,255,255),cv2.LINE_AA,3); cv2.polylines(im,[np.int32(pt*8)],True,(10,20,40),4,cv2.LINE_AA,3)
    return nota(im,'6','Proyecto MARLUP de TECSPACE · Voz y música con IA',ease((v-.3)/.3))
ESC=[e0,e1,e2,e3,e4,e5,e6]; BAR=[INI[2],INI[3],INI[5],INI[6]]; SG=[-1,1,-1,1]
_y=np.arange(H); SOM=(1-.50*np.clip((_y-1050)/330,0,1)**1.3)[:,None,None].astype(np.float32)
_t0=toma
def toma(n,t):
    im=_t0(n,t).astype(np.float32)
    if n=='mapa_mar' and t>2.1: k=ease((t-2.1)/.6)*.9; im=im*(1-k)+(im*np.array([.0,.12,.12],np.float32)+np.array([1,20,30],np.float32))*k   # el mapa se oscurece hasta el color del mar 3D
    return (im*SOM).astype(np.uint8)      # sombra suave bajo subtitulos y notas
def base(t): i=max(k for k in range(7) if t>=INI[k]-1e-6); return np.ascontiguousarray(ESC[i](t-INI[i],t))
def cuadro(t):
    im=base(t)
    for c,s in zip(BAR,SG):          # barrido (whip pan) con desenfoque de movimiento
        d=t-c
        if c in(INI[3],INI[6]):
            if -.134<=d<.24: k=(1+d/.134)**2 if d<0 else (1-d/.24)**2; im=camara(im,1+k*(1.6 if d<0 else .7)); b=int(k*46)|1; im=cv2.GaussianBlur(im,(b,b),0) if b>3 else im
        elif -.134<=d<.2: k=(1+d/.134)**2 if d<0 else (1-d/.2)**2; x=int(s*(-1 if d<0 else 1)*k*760); im=cv2.warpAffine(im,np.float32([[1,0,x],[0,1,0]]),(W,H),borderMode=cv2.BORDER_REFLECT); b=int(k*300)|1; im=cv2.blur(im,(b,1)) if b>3 else im
    d=t-INI[4]
    if 0<=d<.2: im=cv2.addWeighted(im,1,np.full_like(im,(60,150,210)),.8*(1-d/.2)**2,0)
    for c in(CO[3][1],CO[5][1],CO[5][2]):
        if 0<=t-c<.1: im=cv2.addWeighted(im,1,np.full_like(im,255),.14*(1-(t-c)/.1),0)
    return subtitulo(im,t)
def subtitulo(im,t):
    for i in range(7):
        for k,s in enumerate(SUB[i]):
            a,b=CO[i][k],CO[i][k+1]+(.12 if k==len(SUB[i])-1 else 0)
            if a<=t<b: sp,_=letra(s,58,'white'); return poner(im,sp,540,1398,.86+.14*reb((t-a)/.35),np.clip((t-a)/.07+.25,0,1))
    return im
muestras=[.2,.9,1.4,2.4,INI[1],3.3,4.2]+[INI[2]+.8]+[c+.7 for c in CO[2][1:4]]+[INI[3]+.4,CO[3][1]-.3,CO[3][1]+1.2]+[INI[4]+.9,CO[4][1]+.7,CO[4][2]+.8]+[CO[5][0]+.3,CO[5][0]+1.3,CO[5][1]+.5,CO[5][1]+1.8,CO[5][2]+.8]+[CO[6][0]+1.4,CO[6][1]+.5,CO[6][1]+1.8,CO[6][1]+2.35,CO[6][1]+3.2,INI[5]-.05]
def hoja(ts,nom,col=7):
    w=300; h=533; o=Image.new('RGB',(col*w,-(-len(ts)//col)*h),(18,20,26)); [o.paste(Image.fromarray(cuadro(t)).resize((w-6,h-6),Image.LANCZOS),(k%col*w,k//col*h)) for k,t in enumerate(ts)]; o.save(nom)
src3=FTE[FTE.index('def audio():'):FTE.index("cv2.setNumThreads(2)")] if 'def audio():' in FTE else ''; src3=src3[:src3.index('if ')] if False else src3
exec(src3[:src3.index("guardar(T/'sfx.wav'")]+"""extra(pon); guardar(T/'sfx.wav',s*.8)
    v=np.zeros(N)
    for x,(a,_) in zip(VZ,HAB): j=int(a*SR); v[j:j+len(x)]+=x[:N-j]
    guardar(T/'voz.wav',v)
""")
def extra(pon):
    pon(2.1,soplido(1.1,200,3800,.75),.34); pon(3.25,golpe(1.2,44),.35)
    for c in BAR: pon(c-.22,soplido(.45,300,4600,.7),.30)
    for x in np.linspace(.35,1.1,9): pon(x,tic(),.10)
    pon(1.1,golpe(1.2,50),.5); pon(1.55,tic(),.2); pon(CO[1][1],golpe(1.,52),.3); pon(CO[3][1]+.35,golpe(1.2,46),.3); pon(CO[3][1]+.62,golpe(1.2,42),.35)
    for x in(CO[5][1]+.45,CO[5][2]+.1,CO[4][0],CO[4][2]+.25): pon(x,soplido(.25,500,3500,.6),.16)
    pon(CO[6][1]+2.2,tic(),.6); pon(CO[6][1]+2.22,brillo(1319),.16)
cv2.setNumThreads(2); NF=round(D*FPS); K_=3
if 'prueba' in ARG: hoja(muestras,T/'prueba2.png')
elif 'mapas' in ARG: hoja(muestras[:4]+muestras[7:11],T/'prueba2.png',8)
elif 'lista' in ARG: hoja([float(x) for x in ARG[1].split(',')],T/'prueba2.png',7)
elif 'audio' in ARG: audio()
elif 'cuadro' in ARG: Image.fromarray(cuadro(float(ARG[1]))).save(T/'c.png')
elif 'clip' in ARG:
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p',str(R/'avance_clip.mp4')],stdin=subprocess.PIPE)
    for q in ARG[1:]:
        a,b=map(float,q.split(':')); [p.stdin.write(cuadro(i/FPS).tobytes()) for i in range(round(a*FPS),round(b*FPS))]
    p.stdin.close(); assert p.wait()==0
elif 'tramo' in ARG:
    k=int(ARG[-1]); a,b=NF*k//K_,NF*(k+1)//K_; p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-threads','2',str(T/f'tramo{k}.mp4')],stdin=subprocess.PIPE)
    for i in range(a,b): p.stdin.write(cuadro(i/FPS).tobytes())
    p.stdin.close(); assert p.wait()==0
elif 'unir' in ARG:
    (T/'l.txt').write_text(''.join(f"file 'tramo{k}.mp4'\n" for k in range(K_))); sal=R/'reel_marlup_v3.mp4'; u=FTE[FTE.index("ff('-f','concat'"):]; exec(u[:u.index("; print(sal)")].replace("'2000k'","'2150k'")); print(sal)
