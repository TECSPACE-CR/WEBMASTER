"""Tomas 3D de MARLUP v2 en Blender (EEVEE), movidas por la simulacion de MuJoCo (solo lectura del repo).
blender -b --factory-startup -P marlup_3d.py -- <toma> <cuadros o a:b> <escala%> ;  escribe _tmp/b/<toma>/####.jpg y _tmp/b/<toma>.npz (puntos seguidos en pantalla)"""
import bpy,sys,math,time,json
from pathlib import Path
import numpy as np
from mathutils import Matrix,Vector,Quaternion
from bpy_extras.object_utils import world_to_camera_view
B=Path(__file__).resolve().parent.parent; OUT=B/'reel_marlup'/'_tmp'/'b'; DR=Path.home()/'Desktop/SII 2026/LAB-DE-CONTROL-GR5/v2-stewart/MUJOCO/datos_render'
sys.path.insert(0,str(DR.parent)); sys.dont_write_bytecode=True; from leer_datos_render import Datos
D=Datos(DR); a=sys.argv[sys.argv.index('--')+1:]; TOMA=a[0]; ESC=int(a[2]) if len(a)>2 else 67
bpy.ops.wm.read_factory_settings(use_empty=True); S=bpy.context.scene; C=bpy.context.collection
S.render.engine='BLENDER_EEVEE'; S.render.resolution_x,S.render.resolution_y,S.render.resolution_percentage=1080,1920,ESC; S.render.image_settings.file_format='JPEG'; S.render.image_settings.quality=94
import os; E=S.eevee; E.taa_render_samples=16; E.use_raytracing=os.environ.get('RT','1')=='1'; E.use_shadows=True
for k,v in(('ray_tracing_method','SCREEN'),('use_fast_gi',False)):
    try: setattr(E,k,v)
    except Exception as x: print('aviso',x)
try: E.ray_tracing_options.resolution_scale='2'
except Exception as x: print('aviso',x)
S.view_settings.view_transform='AgX'
try: S.view_settings.look='AgX - Medium High Contrast'
except Exception: pass
S.view_settings.exposure=.15
# ---- materiales
def mat(n,c,met=0,rug=.4,emi=None,fue=0,capa=0):
    m=bpy.data.materials.new(n); m.use_nodes=True; b=next(x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value=(*c,1); b.inputs['Metallic'].default_value=met; b.inputs['Roughness'].default_value=rug
    if capa: b.inputs['Coat Weight'].default_value=capa
    if emi: b.inputs['Emission Color'].default_value=(*emi,1); b.inputs['Emission Strength'].default_value=fue
    return m
MT=dict(acero_galvanizado=mat('gal',(.46,.49,.52),.9,.42),plastico_naranja=mat('nar',(.90,.17,.02),0,.42,capa=.3),aluminio=mat('alu',(.70,.72,.75),.85,.34),inox=mat('ino',(.6,.62,.65),.95,.28),negro=mat('neg',(.018,.019,.022),.3,.38),negro_satinado=mat('ns',(.03,.03,.035),.5,.32),acero=mat('ace',(.52,.54,.57),.95,.3),cromo=mat('cro',(.82,.84,.87),1,.09),pintura_azul=mat('azu',(.012,.085,.36),.15,.26,capa=.7))
print('materiales del modelo',sorted({g['material'] for g in D.geoms}))
MALLA={}
def malla(g):
    if g['archivo'] not in MALLA:
        bpy.ops.wm.stl_import(filepath=str(D.ruta_malla(g)),global_scale=1); o=bpy.context.object; me=o.data; me.transform(Matrix.Scale(.001,4)); bpy.data.objects.remove(o); me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(32)); MALLA[g['archivo']]=me
    return MALLA[g['archivo']]
MT.update(blanco=mat('bla',(.86,.86,.84),0,.3,capa=.5),placa_mesa=mat('pla',(.62,.64,.67),.85,.35)); P=[]
for g in D.geoms:
    o=bpy.data.objects.new(g['malla'],malla(g)); C.objects.link(o); m=MT.get(g['material']) or mat(g['material'],(.8,.05,.03),0,.35,capa=.4); o.data.materials.append(m) if not o.data.materials else None; P.append((o,g))
# cohete en blanco y rojo segun su altura
mc=MT['blanco']; co=[(o,g) for o,g in P if g['archivo']=='cohete.stl'][0][0]; zz=np.empty(len(co.data.vertices)*3); co.data.vertices.foreach_get('co',zz); zz=zz.reshape(-1,3); eje=int(np.ptp(zz,0).argmax()); z0,z1=zz[:,eje].min(),zz[:,eje].max(); Nn=mc.node_tree.nodes; tc_=Nn.new('ShaderNodeTexCoord'); sp=Nn.new('ShaderNodeSeparateXYZ'); mr=Nn.new('ShaderNodeMapRange'); cr_=Nn.new('ShaderNodeValToRGB'); Lk=mc.node_tree.links
Lk.new(tc_.outputs['Object'],sp.inputs[0]); Lk.new(sp.outputs[eje],mr.inputs[0]); mr.inputs['From Min'].default_value=z0; mr.inputs['From Max'].default_value=z1; Lk.new(mr.outputs[0],cr_.inputs[0]); cr_.color_ramp.interpolation='CONSTANT'; e=cr_.color_ramp.elements; e[0].color=(.75,.03,.02,1); e[1].position=.22; e[1].color=(.86,.86,.84,1)
for p_,c_ in((.55,(.75,.03,.02,1)),(.62,(.86,.86,.84,1)),(.82,(.75,.03,.02,1))): q_=cr_.color_ramp.elements.new(p_); q_.color=c_
Lk.new(cr_.outputs[0],next(x for x in Nn if x.type=='BSDF_PRINCIPLED').inputs['Base Color']); print('puntos cohete eje',eje,z0,z1)
# luces de cubierta (detalle): una cada 30 grados sobre el borde del anillo
LUZ=[]; ml=mat('luz',(1,.6,.2),0,.4,(1,.45,.08),14)
lam=[(o,g) for o,g in P if g['archivo']=='flotador_lamina.stl'][0][0]
for k in range(18):
    q=math.radians(20*k)
    for rr in np.arange(2.2,1.0,-.03):
        ok,l_,_,_=lam.ray_cast(Vector((rr*math.cos(q),rr*math.sin(q),3)),Vector((0,0,-1)))
        if ok: break
    if not ok: continue
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=8,radius=.02); o=bpy.context.object; o.data.materials.append(ml); LUZ.append((o,Matrix.Translation(l_*(1-.08/rr)+Vector((0,0,.02+l_.z*.08/rr)))))
print('puntos luces',len(LUZ))
# ---- mar
nx=230; s=np.linspace(-1,1,nx); q=np.sign(s)*(9*np.abs(s)+1500*np.abs(s)**7); X,Y=np.meshgrid(q,q); me=bpy.data.meshes.new('mar'); ij=np.arange(nx*nx).reshape(nx,nx); F=np.stack([ij[:-1,:-1],ij[:-1,1:],ij[1:,1:],ij[1:,:-1]],-1).reshape(-1,4)
me.from_pydata(np.stack([X.ravel(),Y.ravel(),0*X.ravel()],1),[],F.tolist()); me.shade_smooth(); mar=bpy.data.objects.new('mar',me); C.objects.link(mar); me.attributes.new('esp','FLOAT','POINT')
mm=bpy.data.materials.new('mar'); mm.use_nodes=True; N=mm.node_tree.nodes; K=mm.node_tree.links; b=next(x for x in N if x.type=='BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value=(.004,.045,.075,1); b.inputs['Roughness'].default_value=.09; b.inputs['IOR'].default_value=1.33
tc=N.new('ShaderNodeNewGeometry'); n1=N.new('ShaderNodeTexNoise'); n1.noise_dimensions='4D'; n1.inputs['Scale'].default_value=1.7; n1.inputs['Detail'].default_value=7; n1.inputs['Roughness'].default_value=.62; K.new(tc.outputs['Position'],n1.inputs['Vector'])
bu=N.new('ShaderNodeBump'); bu.inputs['Strength'].default_value=.42; bu.inputs['Distance'].default_value=.16; K.new(n1.outputs[0],bu.inputs['Height']); K.new(bu.outputs[0],b.inputs['Normal'])
at=N.new('ShaderNodeAttribute'); at.attribute_name='esp'; n2=N.new('ShaderNodeTexNoise'); n2.noise_dimensions='4D'; n2.inputs['Scale'].default_value=6; n2.inputs['Detail'].default_value=9; K.new(tc.outputs['Position'],n2.inputs['Vector']); mu=N.new('ShaderNodeMath'); mu.operation='MULTIPLY'; K.new(at.outputs['Fac'],mu.inputs[0]); K.new(n2.outputs[0],mu.inputs[1])
rp=N.new('ShaderNodeMapRange'); rp.inputs['From Min'].default_value=.30; rp.inputs['From Max'].default_value=.52; K.new(mu.outputs[0],rp.inputs[0]); mx=N.new('ShaderNodeMix'); mx.data_type='RGBA'; mx.inputs[6].default_value=(.004,.045,.075,1); mx.inputs[7].default_value=(.75,.82,.85,1); K.new(rp.outputs[0],mx.inputs[0]); K.new(mx.outputs[2],b.inputs['Base Color'])
ru=N.new('ShaderNodeMapRange'); ru.inputs['To Min'].default_value=.09; ru.inputs['To Max'].default_value=.7; K.new(rp.outputs[0],ru.inputs[0]); K.new(ru.outputs[0],b.inputs['Roughness']); me.materials.append(mm)
def mover_mar(t):
    c=D.pose('base',t)[:3,3]; x=X+c[0]; y=Y+c[1]; r=np.hypot(X,Y); z=(D.eta(x,y,t)*np.clip(1.25-r/900,0,1)); gy,gx=np.gradient(z); lap=-(np.gradient(gx)[1]+np.gradient(gy)[0]); co=np.stack([x.ravel(),y.ravel(),z.ravel()],1).astype(np.float32); me.vertices.foreach_set('co',co.ravel())
    ang=np.arctan2(Y,X); esp=np.exp(-((r-1.62-.07*np.sin(5*ang+t*2))/.20)**2)*(.75+.25*np.sin(3*ang-t*1.6))+np.clip((z-.62)/.5,0,1)*.75*(r<140); me.attributes['esp'].data.foreach_set('value',esp.ravel().astype(np.float32)); me.update(); n1.inputs['W'].default_value=t*.55; n2.inputs['W'].default_value=t*.8
# ---- cielo de atardecer (degradado propio) y sol
w=bpy.data.worlds.new('w'); S.world=w; w.use_nodes=True; WN=w.node_tree.nodes; WL=w.node_tree.links; bg=next(x for x in WN if x.type=='BACKGROUND'); tg=WN.new('ShaderNodeTexCoord'); sx=WN.new('ShaderNodeSeparateXYZ'); WL.new(tg.outputs['Generated'],sx.inputs[0]); cr=WN.new('ShaderNodeValToRGB'); WL.new(sx.outputs['Z'],cr.inputs[0])
R=cr.color_ramp; R.elements[0].position=0; R.elements[0].color=(1.0,.36,.12,1); R.elements[1].position=1; R.elements[1].color=(.012,.045,.16,1)
for p,c in((.06,(.88,.30,.20,1)),(.16,(.42,.24,.36,1)),(.36,(.09,.14,.34,1))): e=R.elements.new(p); e.color=c
nu=WN.new('ShaderNodeTexNoise'); nu.inputs['Scale'].default_value=2.2; nu.inputs['Detail'].default_value=8; mp=WN.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(1,1,7); WL.new(tg.outputs['Generated'],mp.inputs[0]); WL.new(mp.outputs[0],nu.inputs['Vector']); nr=WN.new('ShaderNodeMapRange'); nr.inputs['From Min'].default_value=.52; nr.inputs['From Max'].default_value=.78; nr.inputs['To Max'].default_value=.6; WL.new(nu.outputs[0],nr.inputs[0])
wm=WN.new('ShaderNodeMix'); wm.data_type='RGBA'; WL.new(nr.outputs[0],wm.inputs[0]); WL.new(cr.outputs[0],wm.inputs[6]); wm.inputs[7].default_value=(1,.55,.38,1); WL.new(wm.outputs[2],bg.inputs[0]); bg.inputs[1].default_value=.9
SOL=math.radians(118)
def sol(az,el,f,c,ang):
    l=bpy.data.lights.new('s','SUN'); l.energy=f; l.color=c; l.angle=math.radians(ang); o=bpy.data.objects.new('s',l); C.objects.link(o); d=Vector((math.cos(az)*math.cos(el),math.sin(az)*math.cos(el),math.sin(el))); o.rotation_euler=d.to_track_quat('Z','Y').to_euler(); return o
sol(SOL,math.radians(14),5.2,(1,.55,.28),1.5); sol(SOL+math.radians(170),math.radians(40),1.3,(.45,.62,1),20)
# ---- camara por toma: u en 0..1 -> (ojo relativo, punto relativo, lente, balanceo)
cd=bpy.data.cameras.new('c'); cam=bpy.data.objects.new('c',cd); C.objects.link(cam); S.camera=cam; cd.clip_end=6000; cd.sensor_fit='VERTICAL'; cd.sensor_height=36
su=lambda x:(lambda x:x*x*(3-2*x))(min(1,max(0,x))); sal=lambda x:1-(1-min(1,max(0,x)))**3; ip=lambda a,b,k:a+(b-a)*k
def pol(az,el,r): az,el=math.radians(az),math.radians(el); return Vector((r*math.cos(az)*math.cos(el),r*math.sin(az)*math.cos(el),r*math.sin(el)))
G=math.degrees(SOL)
TOMAS={ # nombre: (t0 de simulacion, cuadros, funcion)
 'cohetes':(12.0,64,lambda u:(pol(ip(G+96,G+152,sal(u)),ip(3,12,sal(u)),ip(17,7.8,sal(u)))+Vector((0,0,.6)),Vector((0,0,1.75)),42,0)),
 'espacio':(17.0,60,lambda u:(pol(ip(G+240,G+184,sal(u)),ip(34,9,su(u)),ip(75,11,sal(u))),Vector((0,0,ip(3,1.6,su(u)))),40,0)),
 'mueve':(13.2,64,lambda u:(pol(ip(G+186,G+200,u),4.5,ip(15,5.6,su(u)))+Vector((0,0,.35)),Vector((0,0,1.6)),ip(15,5.6,su(u))*5.6,0)),
 'caida':(12.0,64,lambda u:(pol(ip(G+60,G+152,sal(u*1.15)),ip(89,11,su(u*1.45-.12)),math.exp(ip(math.log(240),math.log(7.8),su(u*1.2)**.6)))+Vector((0,0,.6)),Vector((0,0,1.75)),42,0)),
 'olas':(15.0,150,lambda u:(pol(ip(G+200,G+168,u),ip(7,15,su(u)),ip(9.6,8.4,su(u)))+Vector((0,0,.5)),Vector((0,0,1.75)),40,0)),
 'marlup':(18.2,64,lambda u:(pol(ip(G+120,G+172,su(u)),ip(26,9,su(u)),ip(8.6,6.4,su(u)))+Vector((0,0,.5)),Vector((0,0,1.35)),42,0)),
 'cilindros':(14.0,76,lambda u:(pol(ip(G+150,G+214,u),ip(7,2,u),ip(3.6,2.9,u))+Vector((0,0,1.0)),Vector((0,0,1.12)),44,0)),
 'mesa':(20.6,42,lambda u:(pol(ip(G+205,G+172,u),ip(20,9,u),ip(4.6,4.1,u))+Vector((0,0,1.9)),Vector((0,0,1.95)),46,0)),
 'cierre':(15.6,198,lambda u:(pol(ip(G+196,G+150,su(u)),ip(5,16,su(u)),ip(7.6,14.5,su(u)))+Vector((0,0,.5)),Vector((0,0,ip(1.6,2.6,su(u)))),40,0))}
T0,NC,FC=TOMAS[TOMA]; PT=dict(base=('base',(0,0,.3)),mesa=('mesa',(0,0,0)),punta=('mesa',(0,0,1.6)),**{f'cil{k}':(f'cuerpo{k}',(0,0,0)) for k in range(1,7)},**{f'vas{k}':(f'vastago{k}',(0,0,0)) for k in range(1,7)})
SU=np.linspace(max(0,T0-1.5),T0+NC/30+1.5,60); BA=np.array([D.pose('base',t)[:3,3] for t in SU]); PO=np.stack([np.polyval(np.polyfit(SU-T0,BA[:,i],2),0) *0+np.convolve(np.pad(BA[:,i],4,'edge'),np.ones(9)/9,'valid') for i in range(3)],1)
def cuadro(i):
    S.frame_set(i); t=T0+i/30; u=i/max(1,NC-1); mover_mar(t)
    for o,g in P: o.matrix_world=Matrix(D.geom_en_el_mundo(g,t))
    mb=Matrix(D.pose('base',t))
    for k,(o,l) in enumerate(LUZ): o.matrix_world=mb@l
    ml.node_tree.nodes[0]; next(x for x in ml.node_tree.nodes if x.type=='BSDF_PRINCIPLED').inputs['Emission Strength'].default_value=6+10*(math.sin(t*5)>-.2)
    c=Vector([float(np.interp(t,SU,PO[:,k])) for k in range(3)]); e,p,l,_=FC(u); ojo=c+e; mira=c+p
    ojo+=Vector((math.sin(t*2.1)*.02+math.sin(t*5.3)*.006,math.sin(t*1.7+1)*.02,math.sin(t*2.6+2)*.016))*(e.length/7)      # camara en mano, muy leve
    h=float(D.eta(ojo.x,ojo.y,t))+.35; ojo.z=max(ojo.z,h); cd.lens=l; cam.matrix_world=Matrix.Translation(ojo)@(mira-ojo).to_track_quat('-Z','Y').to_matrix().to_4x4()
    bpy.context.view_layer.update(); r={}
    for n,(cu,l0) in PT.items(): v=world_to_camera_view(S,cam,Matrix(D.pose(cu,t))@Vector(l0)); r[n]=(v.x*1080,(1-v.y)*1920,v.z)
    return r
if a[1]=='pos': L=range(NC)
elif ':' in a[1]: x,y=a[1].split(':'); L=range(int(x),min(NC,int(y)))
else: L=[min(NC-1,int(x)) for x in a[1].split(',')]
if a[1]=='pos':
    R=[cuadro(i) for i in L]; np.savez(OUT/f'{TOMA}.npz',**{n:np.array([r[n] for r in R]) for n in R[0]}); print('puntos',TOMA); sys.exit()
(OUT/TOMA).mkdir(exist_ok=True)
for i in L:
    if (OUT/TOMA/f'{i:04d}.jpg').exists(): continue
    z=time.time(); cuadro(i); S.render.filepath=str(OUT/TOMA/f'{i:04d}.jpg'); bpy.ops.render.render(write_still=True); print('CUADRO',TOMA,i,round(time.time()-z,1),flush=True)
