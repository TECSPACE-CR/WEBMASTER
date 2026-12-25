"""Une las oraciones de la voz Documental (voz/doc) -> voz/v0..v8.wav y web/datos/voz.json. ELIGE fuerza una toma: {'1_0':3}"""
import json, os, subprocess, unicodedata, difflib, numpy as np, soundfile as sf
ELIGE=json.load(open('voz/elige.json')) if os.path.exists('voz/elige.json') else {}
FR=[["¿Alguna vez tu laptop no pudo con un experimento?"],["A Carlos le faltan seis días de entrenamiento."],["A María se le llenó la memoria."],["Y el render de José no termina."],["Para esto está Kabré,","la supercomputadora del Cenat."],["Tiene ge pe u,","y nodos con hasta un tera de ram."],["Pedí acceso con tu correo institucional."],["Mandás el trabajo,","y cerrás la laptop."],["¿Vos qué correrías?","Seguinos en Tec Espeis."]]
PA={(4,0):.08,(5,0):.08,(7,0):.12,(8,0):.45}
lim=lambda s:''.join(c for c in unicodedata.normalize('NFD',s.lower()) if c.isalnum()); R=json.load(open('voz/doc/tomas.json',encoding='utf8')); R.update(json.load(open('voz/doc/tomas2.json',encoding='utf8'))); R.update(json.load(open('voz/doc/tomas3.json',encoding='utf8'))); R['8_1']+=json.load(open('voz/doc/tomas4.json',encoding='utf8'))['8_1']; TODO=[]
def alinea(x,P,d):                                             # tiempo por letra: lo oido -> lo escrito
    a=''; ta=[]
    for s,e,w in P:
        q=lim(w); a+=q; ta+=[(s+(e-s)*k/len(q),s+(e-s)*(k+1)/len(q)) for k in range(len(q))]
    ws=x.split(); b=''.join(map(lim,ws)); xs=[];ys=[]
    for i,j,n in difflib.SequenceMatcher(None,b,a,autojunk=False).get_matching_blocks():
        for k in range(n): xs.append(i+k);ys.append(ta[j+k][0])
    xs=[-.01]+xs+[len(b)]; ys=[ta[0][0]]+ys+[ta[-1][1]]; f=lambda k:float(np.interp(k,xs,np.maximum.accumulate(ys))); o=[];k=0
    for w in ws: n=len(lim(w)); o.append([f(k),min(f(k+n),d),w]); k+=n
    return o
for i,fs in enumerate(FR):
    y=[];pal=[];t=0
    for j,x in enumerate(fs):
        L=R[f'{i}_{j}']; q=next((z for z in L if z['k']==ELIGE.get(f'{i}_{j}',-1)),L[0]); f=1.06 if i in(1,2,3) else 1.04; b=subprocess.run(["ffmpeg","-v","error","-i",f"voz/doc/v{i}_{j}_{q['k']}.wav","-af",f"atempo={f}","-f","f32le","-ac","1","-"],capture_output=True,check=True).stdout; sr=24000; a=np.frombuffer(b,np.float32).astype(float); q=dict(q,P=[[z/f,e/f,w] for z,e,w in q["P"]]); n=int(.012*sr); a[:n]*=np.linspace(0,1,n); a[-n:]*=np.linspace(1,0,n)
        e=np.convolve(a**2,np.ones(480)/480,'same'); a*=.09/np.sqrt(e[e>e.max()*.02].mean()); d=len(a)/sr; pal+=[[s+t,e_+t,w] for s,e_,w in alinea(x,q['P'],d)]; y.append(a); p=PA.get((i,j),0); y.append(np.zeros(int(p*sr))); t+=d+p; print(i,j,f"t{q['k']}",q['d'],q['oye'])
    sf.write(f'voz/v{i}.wav',np.concatenate(y),sr); TODO.append((pal,t))
pre=[.15,.03,.05,.05,.45,.05,.05,.05,.1]; post=[.08,.12,.14,.08,.15,.2,.25,.4,.8]; C=[0.];I=[];P=[]
for (w,d),a,b in zip(TODO,pre,post): I.append(round(C[-1]+a,3)); C.append(round((I[-1]+d+b)*30)/30); P.append([[round(s+I[-1],3),round(e+I[-1],3),q] for s,e,q in w])
json.dump(dict(C=C,I=I,P=P),open('web/datos/voz.json','w',encoding='utf8'),ensure_ascii=False); print([round(c,2) for c in C])
