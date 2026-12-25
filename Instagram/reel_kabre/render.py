"""python render.py fotos t1,t2,... [muestras] [hoja]  |  video [muestras]  (tramos de 90 cuadros en partes/, reanudable)"""
import sys, os, glob, subprocess, base64, io, threading, time, functools, http.server
from playwright.sync_api import sync_playwright
from PIL import Image, ImageDraw, ImageFont
class S(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
srv=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(S,directory='web')); threading.Thread(target=srv.serve_forever,daemon=True).start()
with sync_playwright() as p:
    b=p.chromium.launch(channel='msedge',headless=True,args=['--use-angle=d3d11','--ignore-gpu-blocklist','--enable-gpu'])
    g=b.new_page(viewport=dict(width=540,height=960)); g.on('console',lambda m:print('JS',m.text[:500]) if m.type in('error','warning') else None); g.on('pageerror',lambda e:print('ERR',e))
    t0=time.time(); g.goto(f'http://127.0.0.1:{srv.server_port}/index.html'); g.wait_for_function('window.listo',timeout=60000); print('carga',round(time.time()-t0,1))
    if sys.argv[1]=='fotos':
        ts=[float(x) for x in sys.argv[2].split(',')]; n=int(sys.argv[3]) if len(sys.argv)>3 else 12; co=min(8,len(ts)); fi=-(-len(ts)//co); F=ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf',18)
        s=Image.new('RGB',(co*290,fi*530),'#0b0f18'); t0=time.time()
        for i,t in enumerate(ts):
            im=Image.open(io.BytesIO(base64.b64decode(g.evaluate('([t,n])=>window.cuadro(t,n)',[t,n])))); 0
            s.paste(im.resize((284,505),Image.LANCZOS),(i%co*290+4,i//co*530+24)); ImageDraw.Draw(s).text((i%co*290+10,i//co*530+2),f'{i+1}  ·  {t:.2f} s',fill='white',font=F)
        s.save(sys.argv[4] if len(sys.argv)>4 else 'previas/hoja.png'); print('s/cuadro',round((time.time()-t0)/len(ts),2))
    elif sys.argv[1]=='final':                                     # python render.py final <muestras> <salida> : de una vez con audio, sin tramos (poco disco)
        n=int(sys.argv[2]); T=round(g.evaluate('window.C[9]')*30); t0=time.time()
        f=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','image2pipe','-framerate','30','-c:v','mjpeg','-i','-','-i','audio_v3.wav','-vf','scale=in_range=pc:out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','medium','-crf','15','-threads','4','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:a','aac','-b:a','256k','-shortest',sys.argv[3]],stdin=subprocess.PIPE)
        for i in range(T):
            f.stdin.write(base64.b64decode(g.evaluate('([t,n])=>window.cuadro(t,n,.98)',[i/30,n])))
            if i%120==0: print(i,T,round(time.time()-t0),'s',flush=True)
        f.stdin.close(); print('codigo',f.wait(),flush=True)
    elif sys.argv[1]=='borrador':                                  # python render.py borrador <salida> : 4 cuadros/s con audio, para revisar
        f=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','image2pipe','-framerate','4','-c:v','mjpeg','-i','-','-i','audio_v3.wav','-vf','scale=720:-2:in_range=pc:out_range=tv,format=yuv420p','-r','12','-c:v','libx264','-crf','24','-c:a','aac','-b:a','160k','-shortest',sys.argv[2]],stdin=subprocess.PIPE); T=g.evaluate('window.C[9]')
        for i in range(int(T*4)): f.stdin.write(base64.b64decode(g.evaluate('([t,n])=>window.cuadro(t,n,.9)',[i/4+.1,4])))
        f.stdin.close(); f.wait()
    else:
        n=int(sys.argv[2]); T=round(g.evaluate('window.C[9]')*30); os.makedirs('partes',exist_ok=True)
        for k,a in enumerate(range(0,T,90)):
            o=f'partes/p{k:02d}.mp4'
            if os.path.exists(o): continue
            f=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','image2pipe','-framerate','30','-c:v','mjpeg','-i','-','-vf','scale=in_range=pc:out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','medium','-crf','15','-threads','4','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-f','mp4',o+'.tmp'],stdin=subprocess.PIPE); t0=time.time()
            for i in range(a,min(a+90,T)): f.stdin.write(base64.b64decode(g.evaluate('([t,n])=>window.cuadro(t,n,.98)',[i/30,n])))
            f.stdin.close(); assert f.wait()==0; os.replace(o+'.tmp',o); print(o,f'{min(a+90,T)}/{T}',round(time.time()-t0),'s',flush=True)
    b.close()
