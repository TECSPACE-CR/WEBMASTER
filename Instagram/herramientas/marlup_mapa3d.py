"""Mapa 3D de Costa Rica (unidades: km). blender ... -P marlup_mapa3d.py -- <mar|capas> <a:b|lista> <escala%>"""
import bpy,sys,math,time
from pathlib import Path
import numpy as np
from mathutils import Matrix,Vector
B=Path(__file__).resolve().parent.parent; T=B/'reel_marlup'/'_tmp'; O=T/'m3d'; OUT=T/'b'; Z=np.load(O/'geo.npz'); a=sys.argv[sys.argv.index('--')+1:]; TOMA=a[0]; ESC=int(a[2])
bpy.ops.wm.read_factory_settings(use_empty=True); S=bpy.context.scene; C=bpy.context.collection; S.render.engine='BLENDER_EEVEE'; S.render.resolution_x,S.render.resolution_y,S.render.resolution_percentage=1080,1920,ESC; S.render.image_settings.file_format='JPEG'; S.render.image_settings.quality=94
S.eevee.taa_render_samples=12; S.eevee.use_raytracing=False; S.view_settings.view_transform='Standard'
O0=np.array([480.,1100.]); EX=7.; su=lambda x:(lambda x:x*x*(3-2*x))(min(1.,max(0.,x))); ip=lambda a,b,k:a+(b-a)*k
def reb(x):  # entrada con rebote elastico
    x=min(1.,max(0.,x)); return 1-math.exp(-5.5*x)*math.cos(9*x) if x<1 else 1.
km=lambda p:np.stack([p[:,0]/1000-O0[0],p[:,1]/1000-O0[1]],1)
W=bpy.data.worlds.new('w'); S.world=W; W.use_nodes=True; bg=next(n for n in W.node_tree.nodes if n.type=='BACKGROUND'); bg.inputs[0].default_value=(.004,.016,.05,1)
def malla(h,e,paso,cr=None):
    n,m=h.shape; x=(e[0]+(np.arange(m)*paso+.5)*e[4])/1000-O0[0]; y=(e[3]-(np.arange(n)*paso+.5)*e[4])/1000-O0[1]; X,Y=np.meshgrid(x,y); ij=np.arange(n*m).reshape(n,m); F=np.stack([ij[1:,:-1],ij[1:,1:],ij[:-1,1:],ij[:-1,:-1]],-1).reshape(-1,4)
    me=bpy.data.meshes.new('m'); me.vertices.add(n*m); me.loops.add(F.size); me.polygons.add(len(F)); me.vertices.foreach_set('co',np.stack([X.ravel(),Y.ravel(),h.ravel()/1000*EX],1).astype(np.float32).ravel()); me.loops.foreach_set('vertex_index',F.ravel()); me.polygons.foreach_set('loop_start',np.arange(0,F.size,4)); me.update(calc_edges=True); me.shade_smooth()
    uv=me.uv_layers.new(name='u'); U=np.stack([(np.arange(m)*paso+.5)/(m*paso)*np.ones((n,1)),1-((np.arange(n)*paso+.5)/(n*paso))[:,None]*np.ones((1,m))],-1).reshape(-1,2); uv.data.foreach_set('uv',U[F.ravel()].astype(np.float32).ravel()); o=bpy.data.objects.new('m',me); C.objects.link(o); return o,X,Y
def tex(N,f,nc=True):
    t=N.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(str(O/f)); t.extension='EXTEND'
    if nc: t.image.colorspace_settings.name='Non-Color'
    return t
def material(base,capas,alfa=None):
    """color ya sombreado + capas (mascara, color) con intensidad animable; mitad emision y mitad luz para que el relieve responda a la camara"""
    m=bpy.data.materials.new('t'); m.use_nodes=True; N,K=m.node_tree.nodes,m.node_tree.links; [N.remove(n) for n in list(N) if n.type=='BSDF_PRINCIPLED']; o=next(n for n in N if n.type=='OUTPUT_MATERIAL'); c=tex(N,base,False).outputs[0]; F=[]
    for f,col,mul in capas:
        t=tex(N,f); k=N.new('ShaderNodeMath'); k.operation='MULTIPLY'; K.new(t.outputs[0],k.inputs[0]); F.append(k.inputs[1]); k.inputs[1].default_value=0; g=N.new('ShaderNodeMix'); g.data_type='RGBA'; g.blend_type='MIX'; K.new(k.outputs[0],g.inputs[0]); K.new(c,g.inputs[6])
        v=N.new('ShaderNodeMix'); v.data_type='RGBA'; v.blend_type='ADD' if mul else 'MULTIPLY'; v.inputs[0].default_value=1; K.new(c,v.inputs[6]); v.inputs[7].default_value=(*col,1); K.new(v.outputs[2],g.inputs[7]); c=g.outputs[2]
    e=N.new('ShaderNodeEmission'); K.new(c,e.inputs[0]); e.inputs[1].default_value=1.12
    if alfa: t=tex(N,alfa); tr=N.new('ShaderNodeBsdfTransparent'); mx=N.new('ShaderNodeMixShader'); K.new(t.outputs[0],mx.inputs[0]); K.new(tr.outputs[0],mx.inputs[1]); K.new(e.outputs[0],mx.inputs[2]); K.new(mx.outputs[0],o.inputs[0]); m.surface_render_method='DITHERED'
    else: K.new(e.outputs[0],o.inputs[0])
    return m,F
def brillo(c,f,al=1.):
    m=bpy.data.materials.new('e'); m.use_nodes=True; N,K=m.node_tree.nodes,m.node_tree.links; [N.remove(n) for n in list(N) if n.type=='BSDF_PRINCIPLED']; e=N.new('ShaderNodeEmission'); e.inputs[0].default_value=(*c,1); e.inputs[1].default_value=f; o=next(n for n in N if n.type=='OUTPUT_MATERIAL')
    if al<1: tr=N.new('ShaderNodeBsdfTransparent'); mx=N.new('ShaderNodeMixShader'); mx.inputs[0].default_value=al; K.new(tr.outputs[0],mx.inputs[1]); K.new(e.outputs[0],mx.inputs[2]); K.new(mx.outputs[0],o.inputs[0]); m.surface_render_method='BLENDED'
    else: K.new(e.outputs[0],o.inputs[0])
    return m
hl=Z['lejos'].astype(float); lej,_,_=malla(np.minimum(hl,250),Z['le'],8); mL,fz=material('lejos.png',[('zee.png',(.02,.20,.36),True)]); lej.data.materials.append(mL); lej.location.z=-3
hc=Z['cerca'].astype(float); cer,X,Y=malla(np.where(Z['cr'],np.maximum(hc,25),0),Z['ce'],3); mC,fp=material('cerca.png',[('prot.png',(.0,.26,.03),True)],'cr.png'); cer.data.materials.append(mC)
alt=lambda x,y:float(np.maximum(hc,0)[min(hc.shape[0]-1,max(0,int(np.abs(Y[:,0]-y).argmin()))),int(np.abs(X[0]-x).argmin())])/1000*EX
def tubo(p,z,r,m,cerr=True):
    cu=bpy.data.curves.new('c','CURVE'); cu.dimensions='3D'; cu.bevel_depth=r; cu.bevel_resolution=1; s=cu.splines.new('POLY'); s.points.add(len(p)-1); s.points.foreach_set('co',np.concatenate([p,np.full((len(p),1),z),np.ones((len(p),1))],1).astype(np.float32).ravel()); s.use_cyclic_u=cerr; o=bpy.data.objects.new('c',cu); C.objects.link(o); cu.materials.append(m); return o
i=0; cos=[]
for n in Z['largo']: cos.append(tubo(km(Z['costa'][i:i+n])[::3],.6,.55 if TOMA=='capas' else .8,brillo((.35,.85,1),2.2))); i+=n
def falda(p,z):  # borde vertical del bloque de Costa Rica
    n=len(p); me=bpy.data.meshes.new('f'); me.from_pydata([(*q,.4) for q in p.tolist()]+[(*q,-z) for q in p.tolist()],[],[(k,(k+1)%n,n+(k+1)%n,n+k) for k in range(n)]); o=bpy.data.objects.new('f',me); C.objects.link(o); me.materials.append(brillo((.02,.16,.30),1)); return o
fal=falda(km(Z['costa'][:Z['largo'][0]])[::3],14)
PAD=[cer,fal,*cos]
def cil(x,y,z,r,h,m,seg=28):
    bpy.ops.mesh.primitive_cylinder_add(vertices=seg,radius=r,depth=1,location=(0,0,0)); o=bpy.context.object; o.data.transform(Matrix.Translation((0,0,.5))); o.data.materials.append(m); o.location=(x,y,z); o['h']=h; PAD.append(o); return o
if TOMA=='capas':
    mr,ma,mt=brillo((1,.06,.07),1.0,.30),brillo((1,.60,.10),2.4,.85),brillo((1,.30,.30),2.2); q=km(Z['aer']); AE=[(cil(x,y,alt(x,y),4.6,15,mr),cil(x,y,alt(x,y),.55,15.6,mt,8)) for x,y in q[np.argsort(q[:,0])]]
    CI=[(cil(x,y,alt(x,y)-1,1.5+math.sqrt(p)*.17,5+math.sqrt(p)*2.0,ma),) for (x,y),p in zip(km(Z['ciu']),Z['pob'])]
zq=km(Z['zee']); zq=zq[:-1] if np.allclose(zq[0],zq[-1]) else zq
def cruce(k):  # cuantos puntos del tramo k caen en tierra de Costa Rica
    a_,b_=zq[k],zq[(k+1)%len(zq)]; m=[a_+(b_-a_)*f for f in np.linspace(0,1,60)]; return sum(X[0,0]<x<X[0,-1] and Y[-1,0]<y<Y[0,0] and bool(Z['cr'][int(np.abs(Y[:,0]-y).argmin()),int(np.abs(X[0]-x).argmin())]) for x,y in m)
kc=max(range(len(zq)),key=cruce); print('CUADRO cierre por tierra en tramo',kc,cruce(kc)); zq=np.roll(zq,-(kc+1),0)
z_=tubo(zq,1.5,1.7,brillo((.55,.92,1),2.4),False); z_.data.bevel_factor_mapping_end='SPLINE'; z_.hide_render=TOMA!='mar'
cd=bpy.data.cameras.new('c'); cam=bpy.data.objects.new('c',cd); C.objects.link(cam); S.camera=cam; cd.sensor_fit='VERTICAL'; cd.sensor_height=36; cd.clip_end=9000; cd.lens=42
def ver(p,az,el,r): az,el=math.radians(az),math.radians(el); e=Vector(p)+Vector((r*math.cos(az)*math.cos(el),r*math.sin(az)*math.cos(el),r*math.sin(el))); cam.matrix_world=Matrix.Translation(e)@(Vector(p)-e).to_track_quat('-Z','Y').to_matrix().to_4x4()
NC={'mar':92,'capas':216}[TOMA]; c2=Z['co2']-4.67; c0=Z['co0']
def cuadro(i):
    S.frame_set(i); t=i/30
    if TOMA=='mar':
        k=su((t-.15)/1.9); ver((ip(20,-215,k),ip(-15,-330,k),0),ip(-62,-90,su(t/1.8)),ip(24,84,k),ip(330,2550,k**1.35)); q_=su((t-2.12)/.85); fz[0].default_value*=1-q_; q_ and ver((ip(-215,-330,q_),ip(-330,-395,q_),0),ip(-90,-66,q_),ip(84,89,q_),math.exp(ip(math.log(2550),math.log(40),q_))); fz[0].default_value=su((t-1.0)/.6); z_.data.bevel_factor_end=max(.001,su((t-.95)/1.05)); z_.hide_render=t<.95; 
        for o in cos: o.data.bevel_depth=ip(.8,3.2,k)
        z_.data.bevel_depth=ip(1.7,4.5,k)*(1-.9*q_); return
    lev=18*reb((t-.12)/1.1); u=t/7.2; ver((ip(-4,14,su(u)),ip(-14,-4,su(u))-22,ip(6,16,u)),ip(-88,-46,su(u)*.55+u*.45),ip(38,50,math.sin(u*math.pi)),ip(800,650,su(u))+20*math.sin(t*.9))
    fp[0].default_value=su((t-c2[1])/.55)*(.82+.10*math.sin(t*4))
    for o in PAD: o.location.z=o.get('z0',0)+lev if 'z0' in o else o.location.z
    for k,(o,p) in enumerate(AE if TOMA=='capas' else []):
        a=reb((t-c2[2]-k/len(AE)*.75)/.8) if t>c2[2]+k/len(AE)*.75 else 0
        for w_ in(o,p): w_.scale=(max(.001,min(1,a*1.2)),max(.001,min(1,a*1.2)),max(.001,a*w_['h'])); w_.hide_render=a<=0
    for k,(o,) in enumerate(CI):
        a=reb((t-c2[3]-k*.03)/.9) if t>c2[3]+k*.03 else 0; o.scale=(max(.001,min(1,a)),max(.001,min(1,a)),max(.001,a*o['h']*(1+.05*math.sin(t*6+k)))); o.hide_render=a<=0
for o in PAD: o['z0']=float(o.location.z)
L=range(int(a[1].split(':')[0]),min(NC,int(a[1].split(':')[1]))) if ':' in a[1] else [int(x) for x in a[1].split(',')]; D=OUT/f'mapa_{TOMA}'; D.mkdir(exist_ok=True)
for i in L:
    f=D/f'{i:04d}.jpg'
    if f.exists(): continue
    z=time.time(); cuadro(i); S.render.filepath=str(f); bpy.ops.render.render(write_still=True); print('CUADRO',TOMA,i,round(time.time()-z,1),flush=True)
