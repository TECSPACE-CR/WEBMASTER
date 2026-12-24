"""Tres estilos de anuncio 1080x1920 cortados al ritmo de musica.mp3 (120 bpm, estalla en 3,94 s). Uso: python armar_propuestas.py [A B C]"""
import sys,subprocess,wave
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
B=Path(__file__).resolve().parent.parent; M=B/'material'; L=M/'marlup_v2'; O=B/'propuestas'; T=O/'_tmp'; T.mkdir(parents=True,exist_ok=True)
CEL=(92,205,240); NAR=(255,140,50)
def F(n,v=b'Bold Condensed'):
    f=ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf',n); f.set_variation_by_name(v); return f
b=lambda k:0.44+0.5*k                       # segundo del golpe k; el 7 es el estallido
# clip: (archivo, recorte)
V=dict(chorro=(M/'fluido.mp4',None),tubo=(M/'tobera3d.mp4','crop=800:1422:140:255'),mar=(L/'marlup_v2_12s.mp4','crop=780:1387:175:120'),malla=(L/'marlup_cinematico_12s.mp4','crop=780:1387:175:120'),
  onda=(M/'onda_lora_3d.mp4','crop=460:818:130:215'),lata=(M/'mision_v4.mp4','crop=400:711:70:0'))
I=dict(ola1=('marlup_15g_cam1_3cuartos',950),ola2=('marlup_15g_cam2_herobaja',944),ola3=('marlup_15g_cam5_granangular',1045),zoom=('marlup_15g_cam7_zoom150mm',1314),macro=('marlup_cam8_macro190mm',950),calma=('marlup_cam2_herobaja',963),lejos=('marlup_cam4_aerea',957))
# escena: (golpe inicial, visual, segundo del clip, velocidad, texto, y, opciones)
AN={
'A':[(-.88,'tubo',0,0,'No\nparpadeés.',330,'lento'),(4,'tubo',0,0,'3',330,'num'),(5,'tubo',0,0,'2',330,'num'),(6,'tubo',0,0,'1',330,'num'),
  (7,'chorro',.25,1.5,'',0,'flash'),(9,'chorro',1.9,1,'Ya pasó.',1010,''),(11,'tubo',.6,1,'Duró\n5 milésimas\nde segundo.',240,''),(15,'chorro',3.5,1,'Un parpadeo\ndura 20 veces\nmás.',850,''),
  (18,'tubo',3,1.4,'',0,''),(19,'chorro',6,1.4,'',0,''),(20,'tubo',6,1.4,'',0,''),(21,'mar',2,1,'Lo calcularon\nestudiantes.',240,''),(24,'fin',0,0,'¿Qué vas a\ncrear vos?',0,'')],
'B':[(-.88,'mar',0,1,'Mirá solo\nel cohete.',240,''),(4,'mar',1.94,1,'El mar quiere\ntumbarlo.',240,''),
  (7,'ola3',0,0,'',0,'flash'),(8,'ola1',0,0,'',0,''),(9,'zoom',0,0,'Y sigue\nderecho.',1130,''),(12,'malla',4.4,1,'Seis brazos\nlo sostienen.',240,''),(14,'mar',5.4,1,'Seis brazos\nlo sostienen.',240,''),
  (15,'macro',0,0,'',0,''),(16,'malla',6.4,1,'Un programa\nlos mueve.',240,''),(18,'mar',7.4,1,'Un programa\nlos mueve.',240,''),(19,'malla',7.9,1,'Ese programa\nlo escriben\nestudiantes.',240,''),(23,'fin',0,0,'¿Te animás\na escribir\nel próximo?',0,'')],
'C':[(-.88,'cuaderno1',0,0,'',0,'seco'),(1,'cuaderno2',0,0,'',0,'seco'),(2,'cuaderno3',0,0,'',0,'seco'),(3,'cuaderno4',0,0,'¿Y esto\npara qué me\nva a servir?',980,'tinta'),
  (7,'chorro',.4,1.3,'Para esto.',1010,'flash'),(9,'tubo',1.2,1,'F = m · a',330,'formula'),(11,'ola2',0,0,'sen θ',330,'formula'),(13,'onda',0,1,'c = λ · f',330,'formula'),(15,'lata',1.3,1,'v = d / t',330,'formula'),
  (17,'malla',4,1,'',0,''),(18,'chorro',5,1.4,'',0,''),(19,'macro',0,0,'',0,''),(20,'mar',3,1,'Lo hacen\nestudiantes.',240,''),(23,'fin',0,0,'La próxima\nidea puede\nser tuya.',0,'')]}
FIN={'A':b(24)+3,'B':b(23)+3,'C':b(23)+3}
def sombra(im,dib):
    s=Image.new('L',im.size,0); dib(ImageDraw.Draw(s),255); s=s.filter(ImageFilter.GaussianBlur(16)).point(lambda p:min(255,int(p*1.15)))
    im.paste((0,8,24,255),(0,0),s.point(lambda p:int(p*.8))); 
def capa(n,t,y,op,fin):
    im=Image.new('RGBA',(1080,1920),(0,0,0,0)); d=ImageDraw.Draw(im)
    if fin:
        f=F(150); 
        for k,l in enumerate(t.split('\n')): d.text((90,330+k*152),l,font=f,fill='white')
        g=Image.open(M/'logo_tecspace_blanco.png').convert('RGBA'); g=g.resize((560,round(g.height*560/g.width)),Image.LANCZOS); im.alpha_composite(g,(90,1010))
        d.text((90,1135),'Ingeniería espacial hecha por\nestudiantes, en Costa Rica',font=F(50,b'Regular'),fill=(214,230,246),spacing=12)
        d.text((90,1290),'@tecspace_cr',font=F(64),fill=CEL); d.text((90,1385),'Simulaciones y diseños del equipo',font=F(30,b'Regular'),fill=(150,175,200))
    else:
        if t:
            tam=560 if op=='num' else 240 if op=='formula' else 165; f=F(tam)
            while max(d.textlength(l,font=f) for l in t.split('\n'))>810: tam-=5; f=F(tam)
            col=(24,40,84) if op=='tinta' else NAR if op=='formula' else 'white'
            def dib(q,c): 
                for k,l in enumerate(t.split('\n')): q.text((80,y+k*tam*1.0),l,font=f,fill=c)
            if op!='tinta': sombra(im,dib)
            dib(ImageDraw.Draw(im),col)
        if op!='seco' and op!='tinta':
            def nota(q,c): q.text((84,1385),'Simulación',font=F(32,b'Regular'),fill=c)
            sombra(im,nota); nota(ImageDraw.Draw(im),(225,235,245))
    p=T/f'{n}.png'; im.save(p); return p
def cuaderno(k):
    im=Image.new('RGB',(1080,1920),(247,245,238)); d=ImageDraw.Draw(im)
    for y in range(0,1920,60): d.line((0,y,1080,y),fill=(205,219,234),width=2)
    for x in range(0,1080,60): d.line((x,0,x,1920),fill=(205,219,234),width=2)
    d.line((60,0,60,1920),fill=(226,120,120),width=4); f=lambda n:ImageFont.truetype('C:/Windows/Fonts/segoepr.ttf',n)
    for i,(t,x,y,n) in enumerate((('F = m · a',110,290,120),('sen²θ + cos²θ = 1',110,490,84),('v = d / t      c = λ · f',110,660,72))):
        if i<k: d.text((x,y),t,font=f(n),fill=(38,58,120))
    return im
def base_foto(v):
    if v[:-1]=='cuaderno': return cuaderno(int(v[-1]))
    if v=='fin':
        im=Image.open(L/'marlup_cam4_aerea.jpg').convert('RGB'); x=957; im=im.crop((x-304,0,x+304,1080)).resize((1080,1920),Image.LANCZOS).filter(ImageFilter.GaussianBlur(5)); return Image.blend(im,Image.new('RGB',im.size,(3,14,40)),.62)
    a,x=I[v]; im=Image.open(L/(a+'.jpg')).convert('RGB'); w=760 if v in('ola1','ola2','ola3','calma') else 607; x0=max(0,min(1920-w,x-w//2)); m=im.crop((x0,0,x0+w,1080)); m=m.resize((1080,round(1080*1080/w)),Image.LANCZOS); y=1920-m.height
    if y<=0: return m.crop((0,0,1080,1920))
    f=m.crop((0,0,1080,12)).resize((8,1),Image.BOX).resize((1080,1),Image.BICUBIC); o=Image.new('RGB',(1080,1920)); o.paste(f.resize((1080,y+90)),(0,0)); q=Image.new('L',m.size,255); q.paste(Image.linear_gradient('L').resize((1080,90)),(0,0)); o.paste(m,(0,y),q); return o
def ff(*a): subprocess.run(['ffmpeg','-v','error','-y',*map(str,a)],check=True,stdin=subprocess.DEVNULL)
def escena(a,i):
    e=AN[a]; k,v,ini,vel,t,y,op=e[i]; f0=max(0,round(b(k)*30)); f1=round((b(e[i+1][0]) if i+1<len(e) else FIN[a])*30); n=f1-f0; c=capa(f'{a}{i}',t,y,op,v=='fin'); out=T/f'{a}{i}.mp4'
    if v in V:
        s,r=V[v]; pre=(r+',') if r else ''
        if vel==0:
            p=T/f'{a}{i}_c.png'; ff('-i',s,'-vf',pre+'scale=1080:1920:flags=lanczos','-frames:v',1,p); ent=['-loop','1','-framerate','30','-i',p]; fil='[0:v]null'
        else: ent=['-stream_loop','2','-ss',ini,'-i',s]; fil=f'[0:v]{pre}setpts=(PTS-STARTPTS)/{vel},fps=30,scale=1080:1920:flags=lanczos'
    else:
        p=T/f'{a}{i}_c.png'; base_foto(v).save(p); ent=['-loop','1','-framerate','30','-i',p]; fil='[0:v]null'
    golpe=0 if op in('seco','tinta','lento') or v=='fin' else .09; lento=.0 if op in('seco','tinta') else .0016
    fil+=f",scale=1620:2880,zoompan=z='1.001+{lento}*on+{golpe}*exp(-on/3.5)':x='iw/2-iw/zoom/2':y='ih*.55-ih/zoom*.55':d=1:s=1080x1920:fps=30"
    if op=='flash': fil+=",fade=t=in:st=0:d=0.22:color=white"
    ff(*ent,'-i',c,'-filter_complex',fil+'[v];[v][1:v]overlay,setsar=1,format=yuv420p[o]','-map','[o]','-frames:v',n,'-r','30','-c:v','libx264','-preset','ultrafast','-crf','12',out); return out
def efectos(a):
    sr=48000; x=np.zeros(int(FIN[a]*sr)+sr); rng=np.random.default_rng(3)
    def pon(t,s): j=int(t*sr); x[j:j+len(s)]+=s[:len(x)-j]
    u=np.arange(int(1.6*sr))/sr; pon(b(7),.75*np.sin(2*np.pi*(38*u+9*(1-np.exp(-u*9))))*np.exp(-u*3.2))
    w=np.arange(int(1.0*sr))/sr; r=np.cumsum(rng.normal(size=len(w))); r-=np.convolve(r,np.ones(200)/200,'same'); pon(b(7)-1,.22*r/np.abs(r).max()*w**3)
    if a=='A':
        q=np.arange(int(.12*sr))/sr
        for k in(4,5,6): pon(b(k),.35*np.sin(2*np.pi*880*q)*np.exp(-q*40))
    with wave.open(str(T/f'{a}.wav'),'wb') as h: h.setparams((1,2,sr,0,'NONE','')); h.writeframes((np.clip(x,-1,1)*32000).astype('<i2').tobytes())
def armar(a):
    efectos(a); (T/f'{a}.txt').write_text(''.join(f"file '{a}{i}.mp4'\n" for i in range(len(AN[a])))); d=FIN[a]
    ff('-f','concat','-i',T/f'{a}.txt','-i',M/'musica.mp3','-i',T/f'{a}.wav','-filter_complex',f'[1:a]atrim=0:{d},aresample=48000,volume=0.85[m];[m][2:a]amix=2:duration=first:normalize=0,alimiter=limit=0.89,afade=t=out:st={d-.9}:d=0.9[a]',
       '-map','0:v','-map','[a]','-t',d,'-c:v','libx264','-preset','medium','-b:v','4400k','-maxrate','6500k','-bufsize','9000k','-c:a','aac','-b:a','160k','-movflags','+faststart',O/f'propuesta_{a}.mp4')
if __name__=='__main__':
    cs=sys.argv[1:] or list(AN)
    with ThreadPoolExecutor(4) as ex: list(ex.map(lambda x:escena(*x),[(a,i) for a in cs for i in range(len(AN[a]))]))
    with ThreadPoolExecutor(3) as ex: list(ex.map(armar,cs))
    o=Image.new('RGB',(14*212,len(cs)*375),(18,20,26))
    for r,a in enumerate(cs):
        for i in range(len(AN[a])):
            p=T/'v.png'; ff('-sseof','-0.12','-i',T/f'{a}{i}.mp4','-frames:v',1,'-vf','scale=206:-2',p); o.paste(Image.open(p),(i*212,r*375))
    o.save(O/'vista_previa.png')
