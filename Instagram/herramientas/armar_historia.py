"""«Un cohete desde el mar»: 6 capítulos verticales 1080x1920. Uso: python armar_historia.py [1-6 ...]"""
import sys,os
import piezas as z
from piezas import *
O=B/'historia'; T=O/'_tmp'; T.mkdir(exist_ok=True); L=M/'marlup_v2'
A=dict(calma1=L/'marlup_cam1_3cuartos.jpg',calma2=L/'marlup_cam2_herobaja.jpg',lejos=L/'marlup_cam4_aerea.jpg',ola1=L/'marlup_15g_cam1_3cuartos.jpg',
  ola2=L/'marlup_15g_cam2_herobaja.jpg',ola3=L/'marlup_15g_cam5_granangular.jpg',brazos=L/'marlup_cam5_granangular.jpg',arriba=L/'marlup_cam3_cenital.jpg',mar=L/'marlup_v2_12s.mp4',
  lata=M/'portada.png',partes=M/'explosionada.png',placas=M/'electronica.png',tubo=M/'tobera3d.mp4',chorro=M/'fluido.mp4',onda=M/'onda_lora_3d.mp4')
# centro horizontal y ancho del recorte en la foto de 1920x1080; lo que falta arriba se completa con cielo
CX=dict(calma1=(966,820),calma2=(963,840),lejos=(957,607),ola1=(950,820),ola2=(944,840),ola3=(1045,860),brazos=(975,1040),arriba=(982,900))
REC=dict(mar='crop=900:1600:144:230',tubo='crop=800:1422:140:255',onda='crop=460:818:130:215') # quita los rótulos técnicos del original
# (visual, segundos, texto, inicio en el clip)
CAP={
1:[('mar',3.2,'¿Y si un cohete despegara desde el mar?',0),('lejos',3.2,'Ahí hay campo de sobra y no hay casas cerca.',0),
   ('ola1',3.2,'Pero hay un problema: el mar no se queda quieto.',0),('ola2',3.6,'Si la balsa se inclina, el cohete saldría torcido. ¿Qué harías vos?',0)],
2:[('mar',3.4,'Imaginate que vas de pie en un bus, con una bandeja llena de vasos.',0),('mar',3.4,'El bus se mueve. Vos movés los brazos para que no se caiga nada.',3.4),
   ('brazos',3.4,'MARLUP hace lo mismo, con seis brazos que se estiran y se encogen.',0),('ola3',3.8,'La balsa se inclina. El cohete sigue derecho.',0)],
3:[('chorro',3.0,'¿Qué empuja a un cohete?',1),('chorro',3.6,'Inflá un globo y soltalo. El aire sale para un lado y el globo, para el otro.',4),
   ('tubo',3.6,'El cohete hace lo mismo, con un tubo que se hace angosto y después se abre.',1),('tubo',3.6,'Con esa forma, el aire sale rapidísimo. Y entre más rápido sale, más empuja.',5)],
4:[('lata',3.2,'Un cohete siempre lleva algo arriba. Podría ser esto.',0),('lata',3.4,'Es un CanSat: un satélite para aprender, del tamaño de una lata.',0),
   ('partes',3.6,'Adentro lleva batería, una compu chiquita, sensores y un paracaídas.',0),('placas',3.6,'Mientras cae, mide el aire y nos cuenta cómo le va.',0)],
5:[('onda',3.0,'No tiene wifi ni chip de celular. ¿Cómo nos habla?',0),('onda',3.0,'Por radio, como un walkie-talkie.',3),
   ('onda',3.4,'La señal sale para todos lados, como cuando gritás en una plaza.',0),('onda',3.4,'No se puede ver. Aquí la pintamos de colores para que la veás.',2.5)],
6:[('calma2',3.0,'¿Quién hace todo esto?',0),('arriba',3.0,'Estudiantes.',0),
   ('placas',3.6,'Hay quien programa, quien dibuja, quien arma y quien cuenta la historia.',0),('calma1',4.4,'No tenés que saber de cohetes. Solo tener ganas de aprender.\nSeguí a @tecspace_cr',0)]}
PIE={1:'Diseño hecho en computadora',2:'Simulación. Todavía no se ha construido',3:'Simulación con aire, sin fuego',4:'Diseño. Todavía no ha volado',5:'Simulación en cámara muy lenta',6:'Proyectos en diseño'}
def rotulo(c,i,t):
    im=Image.new('RGBA',(1080,1920),(0,0,0,0)); d=ImageDraw.Draw(im); f=F(68 if i or c in(4,5) else 78); ls=[]
    for par in t.split('\n'):
        ln=''
        for p in par.split():
            if d.textlength((ln+' '+p).strip(),font=f)>820: ls.append(ln); ln=p
            else: ln=(ln+' '+p).strip()
        ls.append(ln)
    h=int(f.size*1.2); alto=h*len(ls)+76; y=270
    d.rounded_rectangle((80,y,1000,y+alto),38,fill=(4,22,58,232))
    for k,l in enumerate(ls): d.text((540,y+34+k*h),l,font=f,fill=CEL if l.startswith('Seguí a') else 'white',anchor='ma')
    d.rounded_rectangle((330,1395,750,1530),28,fill=(4,22,58,215)); l=LOGO.resize((270,round(LOGO.height*270/LOGO.width)),Image.LANCZOS); im.paste(l,(405,1412),l)
    d.text((540,1482),PIE[c],font=F(25,False) if len(PIE[c])<34 else F(21,False),fill=(205,222,242),anchor='ma')
    p=T/f'{c}_{i}.png'; im.save(p); return p
def ff(*a): subprocess.run(['ffmpeg','-v','error','-y',*map(str,a)],check=True,stdin=subprocess.DEVNULL)
def tramo(c,i,v,s,t,ini):
    r=rotulo(c,i,t); src=A[v]; out=T/f'{c}_{i}.mp4'; n=round(s*30); fil='[0:v]'
    if src.suffix in('.png','.jpg'):
        im=Image.open(src).convert('RGB'); w,h=im.size
        if v=='partes':
            import numpy as np; m=im.resize((520,800),Image.LANCZOS).crop((4,4,516,796)); base=Image.fromarray(np.pad(np.asarray(m),((598,530),(284,284),(0,0)),mode='edge'))
        elif v=='placas':
            g=fondo().resize((1080,1920)); m=im.resize((1080,720)); g.paste(m,(0,680)); base=g
        elif v=='lata':
            g=Image.new('RGB',(1080,1920),(14,15,18)); m=im.resize((1080,1350)).crop((0,150,1080,1350)); g.paste(m,(0,720)); base=g
        else:
            x,k=CX[v]; m=im.crop((x-k//2,0,x-k//2+k,h)); m=m.resize((1080,round(h*1080/k)),Image.LANCZOS); y=1920-m.height
            base=Image.new('RGB',(1080,1920))
            if y>0:
                f=m.crop((0,0,1080,12)).resize((8,1),Image.BOX).resize((1080,1),Image.BICUBIC); base.paste(f.resize((1080,y+60)),(0,0))
                q=Image.new('L',m.size,255); q.paste(Image.linear_gradient('L').resize((1080,60)),(0,0)); base.paste(m,(0,y),q)
            else: base.paste(m,(0,y))
        p=T/f'{c}_{i}_b.png'; base.resize((1620,2880),Image.LANCZOS).save(p); ent=['-loop','1','-framerate','30','-t',s,'-i',p]
        fil+=f"zoompan=z='1+0.07*on/{n}':x='iw/2-(iw/zoom/2)':y='ih*0.62-(ih/zoom*0.62)':d=1:s=1080x1920:fps=30[v]"
    else:
        ent=['-stream_loop','2','-ss',ini,'-t',s,'-i',src]
        fil+=(REC[v]+',' if v in REC else '')+'scale=1080:1920:flags=lanczos,fps=30[v]'
    ff(*ent,'-i',r,'-filter_complex',fil+';[v][1:v]overlay,setsar=1,format=yuv420p[o]','-map','[o]','-frames:v',n,'-c:v','libx264','-preset','veryfast','-crf','14',out)
    return out
def capitulo(c):
    ps=[tramo(c,i,*x) for i,x in enumerate(CAP[c])]; dur=sum(round(x[1]*30) for x in CAP[c])/30
    (T/f'{c}.txt').write_text(''.join(f"file '{p.name}'\n" for p in ps))
    ff('-f','concat','-i',T/f'{c}.txt','-ss',(c-1)*7,'-i',M/'musica.mp3','-filter_complex',f'[1:a]atrim=0:{dur},loudnorm=I=-16:TP=-1.5,afade=t=in:d=0.4,afade=t=out:st={dur-1.2}:d=1.2[a]',
      '-map','0:v','-map','[a]','-t',dur,'-c:v','libx264','-preset','medium','-b:v','4500k','-maxrate','4800k','-bufsize','9000k','-c:a','aac','-b:a','160k','-ar','48000','-movflags','+faststart',O/f'capitulo_{c}.mp4')
if __name__=='__main__':
    cs=[int(x) for x in sys.argv[1:]] or list(CAP)
    with ThreadPoolExecutor(3) as ex: list(ex.map(capitulo,cs))
