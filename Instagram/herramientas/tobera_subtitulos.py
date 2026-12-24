"""Quita la portada y cambia dos subtitulos del reel de la tobera, reusando las letras (Poppins cursiva) de los otros subtitulos. Salida: reel_tobera/base_v4.mp4"""
import subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import label,find_objects,distance_transform_edt
R=Path(__file__).resolve().parent.parent/'reel_tobera'; V=str(R/'original_v3.mp4'); INI=3.5; Y0,Y1=1684,1850
def letras(t):
    a=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i',V,'-frames:v','1','-vf','crop=1080:80:0:1700','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout,np.uint8).reshape(80,1080,3).astype(float)
    bg=np.median(a.reshape(-1,3),0); al=np.clip((a-bg).mean(2)/(245-bg.mean()),0,1); l,_=label(al>.25,np.ones((3,3))); d,(iy,ix)=distance_transform_edt(l==0,return_indices=True); l=np.where(d<4,l[iy,ix],0)
    o={}
    for k,s in enumerate(find_objects(label(al>.25,np.ones((3,3)))[0]),1): o[s[1].start]=al*(l==k)
    return o,bg
S,BG=letras(22); I,_=letras(5); T,_=letras(9)
def pieza(o,x,nx): return (o[x],nx-x)
def frase(lineas):
    out=[]
    for ps,dy in lineas:
        xs=[np.flatnonzero((m>.25).any(0))+dx for m,dx in ps]; c=round(540-(min(x[0] for x in xs)+max(x[-1] for x in xs))/2)
        for m,dx in sorted(ps,key=lambda p:np.flatnonzero((p[0]>.25).any(0))[0]+p[1]):
            z=np.zeros((Y1-Y0,1080)); ys,xx=np.nonzero(m); z[ys+16+dy,xx+dx+c]=m[ys,xx]; out.append(z)
    return out
A=frase([([pieza(T,x,x) for x in T if x<350]+[pieza(T,x,x-88) for x in T if x>=448],0)])
l2=[pieza(I,x,x) for x in(217,227,263,291)]+[pieza(I,741,306),pieza(I,484,330),pieza(S,120,359),pieza(S,144,383)]+[pieza(I,x,x+64) for x in(330,350,354,360,369,385)]
l2+=[pieza(S,416,485),pieza(S,473,512),pieza(S,120,548),pieza(I,960,573)]+[pieza(S,x,x-231) for x in(841,864,889,914,939,953)]+[pieza(S,1026,746)]
Bf=frase([([pieza(S,x,x) for x in S if x<687 and x<650 or 673<=x<680],-22),(l2,34)])
def rango(k):                                        # cuadros de las frases 2 y 5
    return next(((f,k-a) for f,a,b in((A,120,240),(Bf,480,600)) if a<=k<b),(None,0))
if __name__=='__main__':
    H=1920; e=subprocess.Popen(['ffmpeg','-v','error','-ss',str(INI),'-i',V,'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
    w=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','12','-pix_fmt','yuv420p',str(R/'base_v4.mp4')],stdin=subprocess.PIPE)
    k=0
    while len(b:=e.stdout.read(1080*H*3))==1080*H*3:
        f,j=rango(k)
        if f:
            a=np.frombuffer(b,np.uint8).reshape(H,1080,3).copy(); n=min(len(f),int((j+1)*1.35)+1); m=np.max(f[:n],0)[...,None]; a[Y0:Y1]=np.round(BG*(1-m)+245*m); b=a.tobytes()
        w.stdin.write(b); k+=1
    w.stdin.close(); w.wait(); print('cuadros',k,'letras',len(A),len(Bf))
