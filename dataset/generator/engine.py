"""Perspective rasterization with directional shadow map and per-instance masks."""
import numpy as np, math, functools
try:
 import moderngl as gl, cv2
except ImportError:
 # The Blender verification uses geometry only.
 gl = cv2 = None
def unit(q):return np.array(q)/np.linalg.norm(q)
def view(eye,aim):
 z=unit(np.subtract(eye,aim));x=unit(np.cross([0,1,0],z));y=np.cross(z,x)
 m=np.eye(4);m[:3,:3]=np.stack([x,y,z]);m[:3,3]=-m[:3,:3]@eye
 return m
def perspective(eye,aim,zoom):
 p=np.zeros((4,4));p[0,0]=zoom;p[1,1]=zoom*16/9;p[2,2]=-1.008;p[2,3]=-.602;p[3,2]=-1
 return p@view(eye,aim)
def rot(angle,axis):
 a=np.eye(3);i=(axis+1)%3;j=(axis+2)%3
 a[i,i]=a[j,j]=math.cos(angle);a[i,j]=-math.sin(angle);a[j,i]=math.sin(angle)
 return a
@functools.lru_cache(None)
def geom(kind):
 vs=[];ns=[]
 def face(a,b,c,normal):
  vs.extend([a,b,c]);ns.extend([normal]*3)
 if kind==0:
  for i in range(3):
   for j in [-1,1]:
    n=np.eye(3)[i]*j
    u=np.eye(3)[(i+1)%3];v=np.eye(3)[(i+2)%3]
    a,b,c,d=n-u-v,n+u-v,n+u+v,n-u+v
    face(a,b,c,n);face(a,c,d,n)
 else:
  n=abs(kind)
  if kind<0:
   for j in range(6):
    for i in range(n):
     def p(k,l):
      a=math.tau*k/n;b=math.pi*(l/6-.5)
      return np.array([math.cos(a)*math.cos(b),math.sin(b),math.sin(a)*math.cos(b)])
     a,b,c,d=p(i,j),p(i+1,j),p(i+1,j+1),p(i,j+1)
     face(a,b,c,unit(a+b+c));face(c,d,a,unit(c+d+a))
  else:
   v=np.array([0.,1.,0.])
   for i in range(n):
    def p(i):return np.array([math.cos(math.tau*i/n),0,math.sin(math.tau*i/n)])
    a,b=p(i),p(i+1);normal=unit(a+b)
    face(a+v,b+v,a-v,normal);face(a-v,b+v,b-v,normal)
    for s in [1,-1]:face(v*s,a+v*s,b+v*s,v*s)
 return np.array(vs),np.array(ns)
@functools.lru_cache(None)
def rgb(code):
 return (np.array(list(bytes.fromhex(code)))/255.)**2.2
class Mesh:
 def __init__(self):self.parts=[]
 def obj(self,pos,size,c,kind=0,rx=0,ry=0,rz=0):
  a,b=geom(kind)
  scale=np.array(size)*.5
  mat=rot(1.*ry,1)@rot(rx,0)@rot(rz,2)
  v=(a*scale)@mat.T+pos
  n=(b/scale)@mat.T
  n/=np.linalg.norm(n,axis=1)[:,None]
  self.parts.append(np.column_stack((v,n,np.broadcast_to(rgb(c),v.shape))).astype('f4'))
 def array(self):return np.concatenate(self.parts)
VERT="""#version 330
uniform mat4 vp;uniform mat4 light;uniform vec3 move;uniform float turn;
in vec3 pos;in vec3 normal;in vec3 color;
out vec3 N,C,P;out vec4 S;
void main(){
 vec3 signv=vec3(turn,1,turn);P=pos*signv+move;N=normal*signv;C=color;
 S=light*vec4(P,1);gl_Position=vp*vec4(P,1);
}"""
FRAG="""#version 330
in vec3 N,C,P;in vec4 S;
uniform vec3 sun,eye,tint,move;
uniform float tag;
uniform sampler2DShadow sm;
out vec4 rgba;
float noise(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
void main(){
 vec3 n=normalize(N),v=normalize(eye-P);
 vec3 st=S.xyz*.5+.5;
 float vis=0.;
 for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
 vis+=texture(sm,st+vec3(float(i)*.00086,float(j)*.00086,-.0012))/9.;
 }
 vec3 h=normalize(v+sun);
 float diff=max(0.,dot(n,sun));
 float spec=pow(max(0.,dot(n,h)),48.)*.18;
 vec3 fill=vec3(.32,.38,.48)*(.90+.35*n.y)+vec3(.10,.075,.05)*(1.-n.y);
 vec3 c=C*fill+(C*diff*1.12+spec)*vis*tint;
 c+=vec3(.04,.055,.07)*pow(1.-abs(dot(v,n)),4.);
 c*=.98+.04*noise(floor((P-move).xz*70.));
 c=mix(c,vec3(.61,.74,.85),clamp((distance(eye,P)-16.)*.008,0.,.26));
 rgba=vec4(pow(max(c,vec3(.0)),vec3(1./2.2)),tag);
}"""
class Renderer:
 def __init__(self,width=512,aa=2):
  self.w=width;self.h=width*9//16;self.aa=aa
  c=self.ctx=gl.create_standalone_context(require=330)
  self.prog=c.program(vertex_shader=VERT,fragment_shader=FRAG)
  self.depth=c.program(vertex_shader=VERT,fragment_shader='#version 330\nvoid main(){}')
  self.tex=c.depth_texture((1024,1024));self.tex.repeat_x=False;self.tex.repeat_y=False
  self.shadow=c.framebuffer(depth_attachment=self.tex)
  self.dest=c.simple_framebuffer((self.w*aa,self.h*aa),components=4)
  c.enable(gl.DEPTH_TEST)
 def setup(self,objects,sun,tint):
  self.buffers=[]
  self.vaos=[]
  s=unit(sun)
  self.light=np.diag([.079,.079,-.028,1])@view(s*21,[0,0,0])
  self.light[2,3]=-.59
  self.prog['light'].write(self.light.T.astype('f4').tobytes())
  self.prog['tint'].value=tint;self.prog['sun'].value=tuple(s)
  self.prog['sm'].value=0
  for mesh in objects:
   b=self.ctx.buffer(mesh.array().tobytes())
   self.buffers.append(b)
   self.vaos.append((self.ctx.vertex_array(self.depth,[(b,'3f 24x','pos')]),self.ctx.vertex_array(self.prog,[(b,'3f 3f 3f','pos','normal','color')])))
 def clear(self):
  for pair in self.vaos:
   for v in pair:v.release()
  for b in self.buffers:b.release()
 def render(self,cam,poses,omit=0):
  eye,aim,zoom=cam
  self.prog['eye'].value=eye
  for i,(fb,prog,vp) in enumerate([(self.shadow,self.depth,self.light),(self.dest,self.prog,perspective(eye,aim,zoom))]):
   fb.use();fb.clear(.70,.81,.9,0,depth=1)
   if i:self.tex.use(0)
   prog['vp'].write(vp.T.astype('f4').tobytes())
   for j,(move,turn) in enumerate(poses):
    if omit and j==omit:continue
    prog['move'].value=move;prog['turn'].value=turn
    if i:prog['tag'].value=j/2
    self.vaos[j][i].render()
  a=np.frombuffer(self.dest.read(components=4,alignment=1),np.uint8).reshape(self.h*self.aa,self.w*self.aa,4)[::-1]
  return cv2.resize(a[:,:,:3],(self.w,self.h),interpolation=cv2.INTER_AREA),a[self.aa//2::self.aa,self.aa//2::self.aa,3].copy()
