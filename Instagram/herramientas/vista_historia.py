import subprocess,os,sys
from PIL import Image
from armar_historia import CAP,O,T
o=Image.new('RGB',(4*330,6*580),(18,20,26))
for c in CAP:
    t=0
    for i,x in enumerate(CAP[c]):
        p=T/f'v{c}{i}.png'; subprocess.run(['ffmpeg','-v','error','-y','-ss',str(t+x[1]/2),'-i',O/f'capitulo_{c}.mp4','-frames:v','1','-vf','scale=320:-2',p],check=True); t+=x[1]
        o.paste(Image.open(p),(i*330+5,(c-1)*580+5))
o.save(O/'vista_previa.png')
