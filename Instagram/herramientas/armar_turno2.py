"""Anuncio del turno 2: propuesta C con la voz Documental. La música entra 0,37 s tarde para que «¡Para esto!» (4,31 s) caiga en el estallido."""
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw
import armar_propuestas as P
from armar_propuestas import F,M,T,B,CEL,NAR,sombra,ff
RET=.37; P.b=b=lambda k:0.81+0.5*k; FINAL=24.4; P.FIN['D']=FINAL
H='¿Y esto\npara qué me\nva a servir?'
P.AN['D']=[(-1.62,'cuaderno3',0,0,'¿Y esto',980,'tinta'),(1,'cuaderno4',0,0,H,980,'tinta'),
 (7,'chorro',.4,1.3,'¡Para esto!',1010,'flash'),(9,'tubo',.6,1,'',0,''),
 (11,'tubo',2.4,1,'F = m · a|Empujar\nun cohete',330,''),(14,'chorro',4,1.3,'F = m · a|Empujar\nun cohete',330,''),
 (16,'ola2',0,0,'sen θ|Mantenerlo derecho\nen medio del mar',330,''),(18,'mar',2,1,'sen θ|Mantenerlo derecho\nen medio del mar',330,''),
 (21,'lata',1.3,1,'v = d / t|Un satélite del\ntamaño de una lata',330,''),(25,'onda',0,1,'c = λ · f|Un satélite del\ntamaño de una lata',330,''),
 (28,'macro',0,0,'Lo hacen\nestudiantes.',240,''),(30,'mar',5,1,'Lo hacen\nestudiantes.',240,''),(32,'malla',4,1,'Aquí, en\nCosta Rica.',240,''),
 (36,'fin',0,0,'La próxima\nidea puede\nser tuya.',0,'')]
vieja=P.capa
def capa(n,t,y,op,fin):
    if fin:
        im=Image.new('RGBA',(1080,1920),(0,0,0,0)); d=ImageDraw.Draw(im)
        for k,l in enumerate(t.split('\n')): d.text((90,300+k*152),l,font=F(150),fill='white')
        d.text((90,820),'¿Llevarías un curso de\ningeniería aeroespacial?',font=F(74),fill='white',spacing=10)
        d.text((90,1000),'Comentá «YO»',font=F(120),fill=NAR)
        g=Image.open(M/'logo_tecspace_blanco.png').convert('RGBA'); g=g.resize((440,round(g.height*440/g.width)),Image.LANCZOS); im.alpha_composite(g,(90,1205))
        d.text((90,1310),'@tecspace_cr',font=F(56),fill=CEL); d.text((90,1392),'Simulaciones y diseños del equipo',font=F(30,b'Regular'),fill=(150,175,200))
        p=T/f'{n}.png'; im.save(p); return p
    if '|' not in t: return vieja(n,t,y,op,fin)
    fo,le=t.split('|'); p=vieja(n,'',0,op,False); im=Image.open(p).convert('RGBA')
    def dib(q,c):
        q.text((80,y),fo,font=F(230),fill=c or NAR)
        for k,l in enumerate(le.split('\n')): q.text((80,1080+k*124),l,font=F(122),fill=c or 'white')
    sombra(im,dib); dib(ImageDraw.Draw(im),None); im.save(p); return p
P.capa=capa
def main():
    with ThreadPoolExecutor(4) as ex: list(ex.map(lambda i:P.escena('D',i),range(len(P.AN['D']))))
    P.efectos('D'); (T/'D.txt').write_text(''.join(f"file 'D{i}.mp4'\n" for i in range(len(P.AN['D'])))); s=B/'anuncio_curso'/'turno2_para_que_me_va_a_servir.mp4'; d=FINAL
    ff('-f','concat','-i',T/'D.txt','-i',M/'musica.mp3','-i',T/'D.wav','-i',M/'voz_documental.wav','-filter_complex',
     f'[3:a]aresample=48000,loudnorm=I=-15:TP=-2,aresample=48000,apad,atrim=0:{d},asplit[v][k];[1:a]aresample=48000,aformat=channel_layouts=stereo,adelay={int(RET*1000)}:all=1,atrim=0:{d},volume=0.6[m];[m][k]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=300[md];[2:a]volume=0.5[e];[md][e][v]amix=3:duration=first:normalize=0,alimiter=limit=0.89,afade=t=out:st={d-1.2}:d=1.2[a]',
     '-map','0:v','-map','[a]','-t',d,'-c:v','libx264','-preset','medium','-b:v','2600k','-maxrate','4000k','-bufsize','6000k','-c:a','aac','-b:a','160k','-movflags','+faststart',s)
    n=len(P.AN['D']); o=Image.new('RGB',(7*300,2*532),(18,20,26))
    for i in range(n):
        ff('-sseof','-0.12','-i',T/f'D{i}.mp4','-frames:v',1,'-vf','scale=294:-2',T/'v.png'); o.paste(Image.open(T/'v.png'),(i%7*300,i//7*532))
    o.save(s.with_name('turno2_preview.png'))
main()
