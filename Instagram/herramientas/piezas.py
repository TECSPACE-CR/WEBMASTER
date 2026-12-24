"""Funciones para láminas (JPEG 1080x1350) y reels (MP4 < 10 MB) de TECSPACE."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
B=Path(__file__).resolve().parent.parent; M=B/'material'; S=B/'campana'; TMP=S/'_capas'; TMP.mkdir(exist_ok=True)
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

def tarjeta(nombre,grande,titulo,cuerpo,n=None,total=None,nota=''):
    """Lámina sin imagen: palabra o cifra grande, título y texto."""
    im=fondo(); g=Image.new('RGBA',(W*2,H*2),(0,0,0,0)); q=ImageDraw.Draw(g)
    for r,al in ((520,70),(760,48),(1000,30)): q.ellipse((1800-r,2560-r,1800+r,2560+r),outline=(92,205,240,al),width=5)
    q.ellipse((1800-230,2560-230,1800+230,2560+230),fill=(92,205,240,45)); q.ellipse((1405,1880,1449,1924),fill=(255,255,255,230))
    g=g.resize((W,H),Image.LANCZOS); im.paste(g,(0,0),g); d=ImageDraw.Draw(im); logo(im,70,64)
    if n: d.text((W-70,70),f'{n}/{total}',font=F(30,False),fill=(170,195,225),anchor='ra')
    y=300 if grande else 360
    if grande:
        t=230
        while d.textlength(grande,font=F(t))>930: t-=6
        d.text((66,y),grande,font=F(t),fill=CEL); y+=int(t*1.22)+20
    y=texto(d,70,y,titulo,F(74 if grande else 104),'white',940,1.12)+26
    texto(d,70,y,cuerpo,F(43,False),(205,222,242),900,1.32)
    if nota: d.text((70,1288),nota,font=F(25,False),fill=(160,185,215))
    im.save(S/nombre,quality=93,subsampling=0)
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
