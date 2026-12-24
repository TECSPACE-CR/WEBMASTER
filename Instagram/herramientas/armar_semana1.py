"""Arma los carruseles (JPEG 1080x1350) y reels (MP4 < 10 MB) de la semana 1. Uso: python armar_semana1.py"""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
B=Path(__file__).resolve().parent.parent; M=B/'material'; S=B/'semana1'; TMP=S/'_capas'; TMP.mkdir(exist_ok=True)
AZUL=(0,62,138); CEL=(92,205,240); W,H=1080,1350
def F(t,neg=True):
    f=ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf',t); f.set_variation_by_name('Bold' if neg else 'Regular'); return f
LOGO=Image.open(M/'logo_tecspace_blanco.png').convert('RGBA'); LOGO=LOGO.crop(LOGO.getbbox())
def logo(im,x,y,w=230):
    l=LOGO.resize((w,round(LOGO.height*w/LOGO.width)),Image.LANCZOS); im.paste(l,(x,y),l)
def texto(d,x,y,t,f,c,ancho,esp=1.18):
    for par in t.split('\n'):
        ln=''
        for p in par.split():
            if d.textlength((ln+' '+p).strip(),font=f)>ancho: d.text((x,y),ln,font=f,fill=c); y+=int(f.size*esp); ln=p
            else: ln=(ln+' '+p).strip()
        d.text((x,y),ln,font=f,fill=c); y+=int(f.size*esp)
    return y
def fondo():
    g=Image.new('RGB',(1,H))
    for y in range(H): g.putpixel((0,y),tuple(int(a+(b-a)*y/H) for a,b in zip((6,14,34),(0,44,104))))
    return g.resize((W,H))
def lamina(nombre,titulo,cuerpo,img=None,n=None,total=None,portada=False,nota=''):
    im=fondo(); d=ImageDraw.Draw(im); logo(im,70,64)
    if n: d.text((W-70,70),f'{n}/{total}',font=F(30,False),fill=(170,195,225),anchor='ra')
    y=texto(d,70,150,titulo,F(76 if portada else 60),'white',940)+8
    y=texto(d,70,y,cuerpo,F(35,False),(205,222,242),940,1.28)+24
    if img:
        pie=1262 if nota else 1290; a=Image.open(M/img).convert('RGB'); a.thumbnail((940,pie-y),Image.LANCZOS)
        if a.width<940 and a.height<pie-y:
            k=min(940/a.width,(pie-y)/a.height); a=a.resize((int(a.width*k),int(a.height*k)),Image.LANCZOS)
        m=Image.new('L',a.size,0); ImageDraw.Draw(m).rounded_rectangle((0,0,a.width-1,a.height-1),26,fill=255)
        im.paste(a,((W-a.width)//2,y+(pie-y-a.height)//2),m)
    if nota: d.text((70,1288),nota,font=F(25,False),fill=(160,185,215))
    im.save(S/nombre,quality=93,subsampling=0)
R='Render del diseño. El CanSat todavía no ha volado.'
lamina('dia2_1.jpg','¿Qué lleva un satélite del tamaño de una lata?','Un CanSat es un satélite de práctica: no llega al espacio, pero trabaja como uno.','portada.png',1,4,True,R)
lamina('dia2_2.jpg','Todo cabe en un cilindro','Paracaídas arriba, motor de la puerta al centro y electrónica abajo.','explosionada.png',2,4,nota=R)
lamina('dia2_3.jpg','Varias placas, un trabajo cada una','Potencia, computadora con radio, sensores con GPS y una placa que las conecta.','electronica.png',3,4,nota=R)
lamina('dia2_4.jpg','¿Qué parte harías vos?','Electrónica, código, mecánica o paracaídas. Contanos en los comentarios.','detalle.png',4,4,nota=R)
D='Render de diseño. BIODOMO, prototipo ALS-1.'
lamina('dia4_1.jpg','¿Cómo se cultiva donde nada crece?','BIODOMO es una cápsula hermética pensada para cultivar en condiciones extremas.','als1_capsula_exterior.jpg',1,5,True,D)
lamina('dia4_2.jpg','Plantas en vertical','Adentro, las torres aprovechan la altura para poner más plantas en menos espacio.','als1_corte_frontal_torres.jpg',2,5,nota=D)
lamina('dia4_3.jpg','Raíces en el aire','En aeroponía no hay tierra: las raíces reciben una solución nutritiva.','torre_aeroponica_corte_detalle.jpg',3,5,nota=D)
lamina('dia4_4.jpg','El agua vuelve a empezar','La solución regresa al reservorio y se recircula. Los sensores vigilarían pH, temperatura y nivel.','reservorio_hexagonal.jpg',4,5,nota=D)
lamina('dia4_5.jpg','De Costa Rica a París','El proyecto se presentó en el IAC 2022. Sigue en diseño: aún no hay datos de cosecha.','torre_aeroponica_exterior.jpg',5,5,nota=D)
N='Modelo ideal cuasi-1D con aire. No es CFD.'
lamina('dia6_1.jpg','Entra a 27 °C y sale a −134 °C','Eso le pasaría al aire en esta tobera ideal. ¿A dónde se va el calor?','vis3_graficas.png',1,3,True,N)
lamina('dia6_2.jpg','Se convierte en velocidad','En la garganta llega a Mach 1. A la salida, a Mach 2,4: unos 568 m/s.','vis1_mach.png',2,3,nota=N)
lamina('dia6_3.jpg','Presión y temperatura caen','La presión baja al 7 % de la inicial y la temperatura absoluta, al 46 %.','vis2_p_T.png',3,3,nota=N)
def capa(n,titulo,pie,y=230):
    im=Image.new('RGBA',(1080,1920),(0,0,0,0)); d=ImageDraw.Draw(im)
    if titulo:
        lineas=titulo.split('\n'); f=F(78)
        for i,l in enumerate(lineas): d.text((540,y+i*92),l,font=f,fill='white',anchor='ma',stroke_width=5,stroke_fill=(0,0,0,220))
    if pie: d.text((540,1505),pie,font=F(32,False),fill='white',anchor='ma',stroke_width=3,stroke_fill=(0,0,0,220))
    p=TMP/n; im.save(p); return p
def marca():
    im=Image.new('RGBA',(1080,1920),(0,0,0,0)); logo(im,405,1430,270); p=TMP/'marca.png'; im.save(p); return p
MK=marca()
def reel(sal,ent,dur,gancho,pie,y=230,lazo=0,kbps=4600):
    g=capa(sal+'_g.png',gancho,''); 
    if y!=230: g=capa(sal+'_g.png',gancho,'',y)
    p=capa(sal+'_p.png','',pie)
    fc=(f"[0:v]scale=1080:1920:flags=lanczos,fps=30[v];[v][1:v]overlay=enable='lt(t,4)'[a];[a][2:v]overlay[b];[b][3:v]overlay,format=yuv420p[o];"
        f"[4:a]atrim=0:{dur},loudnorm=I=-16:TP=-1.5,afade=t=in:d=0.5,afade=t=out:st={dur-1.5}:d=1.5[au]")
    subprocess.run(['ffmpeg','-v','error','-y','-stream_loop',str(lazo),'-i',M/ent,'-i',g,'-i',p,'-i',MK,'-i',M/'musica.mp3','-filter_complex',fc,'-map','[o]','-map','[au]','-t',str(dur),
      '-c:v','libx264','-preset','medium','-b:v',f'{kbps}k','-maxrate',f'{kbps}k','-bufsize',f'{kbps*2}k','-c:a','aac','-b:a','160k','-ar','48000','-movflags','+faststart',S/sal],check=True,stdin=subprocess.DEVNULL)
def d7():
    subprocess.run(['ffmpeg','-v','error','-y','-i',M/'mision_v4.mp4','-vf','scale=1080:1920:flags=lanczos,format=yuv420p','-c:v','libx264','-preset','medium','-b:v','1080k','-maxrate','1400k','-bufsize','2800k','-c:a','aac','-b:a','128k','-ar','48000','-movflags','+faststart',S/'dia7_provisional.mp4'],check=True,stdin=subprocess.DEVNULL)
with ThreadPoolExecutor(2) as ex:
    fs=[ex.submit(reel,'dia1.mp4','fluido.mp4',15,'Así arranca el chorro\nde una tobera','Simulación con aire. Color: número de Mach',620),
        ex.submit(reel,'dia3.mp4','tobera3d.mp4',15,'15 segundos de video,\n5 milésimas reales','Simulación con aire, sin combustión',1150),
        ex.submit(reel,'dia5.mp4','onda_lora_3d.mp4',12,'Así se vería\nuna señal de radio','',300,1), ex.submit(d7)]
    [f.result() for f in fs]
