from engine import *
import random
from pathlib import Path
CARS='CE4334 128FA9 E39F32 DBEDE7 4755A5 4EB496 DA6434 744167 B9D849 DD6173 334866 8E9BB0'.split()
STONE='C3C2AB DFAD7B D8B096 B4C4CE D6D9C6 92B8B8 D78D72 8BB5C9'.split()
DARK='223143';GLASS='28516A';WHITE='FFF3DB';LAMP='FFD476'
def vehicle(r,kind,col):
 g=Mesh();b=g.obj
 dark=r.choice(['253448','213844','222931']);pane=r.choice(['234457','1F3857','325D6B'])
 l=r.uniform(3.2,4.0);w=r.uniform(1.34,1.58);h=r.uniform(1.15,1.50)
 if kind=='bus':l=r.uniform(4.4,5.75);h=r.uniform(1.68,2.1)
 if kind=='truck':l=r.uniform(3.6,4.55);h=r.uniform(1.8,2.32)
 if kind=='pickup':l=r.uniform(3.6,4.2);h=r.uniform(1.27,1.52)
 b((0,.325,0),(l-.13,.26,w-.12),dark)
 b((0,.54,0),(l,.4,w),col)
 b((0,.42,0),(l+.09,.12,w+.02),'C6D4D4')
 for side in (-1,1):
  z=side*w/2
  for x in [-l*.322,l*.322]:
   b((x,.327,z*.97),(.66,.22,.66),'15202A',20,rx=math.pi/2)
   b((x,.327,z*1.13),(.377,.045,.377),'B8C6C8',16,rx=math.pi/2)
   b((x,.327,z*1.16),(.216,.04,.216),dark,12,rx=math.pi/2)
   b((x,.327,z*1.184),(.098,.04,.098),'D8E3DE',12,rx=math.pi/2)
  b((l/2,.619,z*.71),(.045,.15,.293),'FFF0AF')
  b((-l/2,.596,z*.73),(.04,.185,.26),'BC201B')
 b((l/2+.011,.54,0),(.05,.111,w*.41),DARK)
 if kind in ('car','pickup'):
  x=-.12 if kind=='car' else .61
  t=l*(.56 if kind=='car' else .369)
  b((x,(.7+h)/2,0),(t,h-.7,w*.93),col)
  b((x,h,0),(t+.06,.106,w*.961),col)
  b((x+t/2+.066,(h+.74)/2,0),(.16,h-.7,w*.88),pane,rz=.24)
  b((x-t/2-.022,(h+.74)/2,0),(.082,h-.72,w*.85),pane,rz=-.12)
  for s in [-1,1]:
   for i in [-1,1]:
    b((x+i*t*.24,(h+.75)/2,s*w*.467),(t*.425,h-.87,.031),pane)
    b((x+i*t*.24-.11,.69,s*w*.505),(.158,.033,.026),dark)
   b((x+t*.43,.9,s*w*.538),(.19,.109,.18),col)
  if kind=='pickup':
   b((-l*.3,.767,0),(l*.37,.075,w*.89),dark)
   for s in [-1,1]:b((-l*.3,.84,w*.46*s),(l*.375,.22,.12),col)
   b((-l*.48,.86,0),(.13,.25,w),col)
   for j in [-1,1]:b((-l*.29,.97,w*.19*j),(.7,.43,.48),r.choice(STONE))
 elif kind=='bus':
  b((0,(h+.65)/2,0),(l,h-.65,w),col)
  b((0,h,0),(l+.03,.128,w+.03),WHITE)
  b((-.4,h+.11,0),(l*.36,.16,w*.62),'C3CBC6')
  b((0,h*.68,0),(l+.05,h*.38,w+.04),dark)
  for side in (-1,1):
   b((l*.506*side,h*.68,0),(.029,h*.312,w*.87),pane)
   b((0,.78,side*w*.505),(l,.105,.04),WHITE)
   for i in range(7):
    b(((i-3)*l/7,h*.688,side*(w/2+.027)),(l/7-.081,h*.298,.028),pane)
   b((l*.282,h*.59,side*(w/2+.047)),(.53,h*.61,.032),dark)
   for j in [-1,1]:b((l*.282+j*.129,h*.641,side*(w/2+.07)),(.195,h*.43,.02),GLASS)
 else:
  b((l*.33,h*.557,0),(l*.314,h*.517,w*.96),col)
  b((l*.33,h*.665,0),(l*.324,h*.223,w*.97),pane)
  b((l*.33,h*.83,0),(l*.34,.127,w),col)
  box=r.choice([WHITE,*CARS])
  b((-l*.17,(h+.61)/2,0),(l*.63,h-.61,w+.07),box)
  for s in [-1,1]:
   b((-l*.17,h*.604,s*(w*.5+.047)),(l*.63,.172,.028),col)
   for j in range(3):b((l*(-.39+j*.048),h*.758,s*(w*.5+.05)),(.103,.263,.031),col,rz=-.38)
 return g
def parcel(r,kind,col):
 m=Mesh();b=m.obj
 h=r.uniform(1.28,2.36);w=r.uniform(1.26,1.7);l=r.uniform(1.85,3.2)
 if kind=='drum':
  h=r.uniform(1.83,2.37)
  b((0,h*.5,0),(w,h,w),col,32)
  for y in [.042,h*.28,h*.7,h-.01]:b((0,y,0),(w+.085,.077,w+.085),DARK,32)
  b((0,h*.5,0),(w+.027,.38,w+.027),WHITE,32)
  b((0,h,0),(w*.95,.053,w*.95),col,32)
  b((.27,h+.055,.125),(.28,.067,.28),'8FA5A7',12)
 elif kind=='crate':
  b((0,h/2,0),(l-.12,h,w-.12),r.choice(['B07544','A36132']))
  for s in [-1,1]:
   for j in range(5):b(((j-2)*l/5,h/2,s*w/2),(l/5-.039,h,.13),r.choice(['C99056','E1AD68','E6B878']))
   for y in [.1,h-.1]:b((0,y,s*(w/2+.07)),(l,.2,.073),col)
   b((0,h/2,s*(w/2+.07)),(math.hypot(l-.36,h-.36),.174,.075),'FFCB8B',rz=math.atan2(h-.36,l-.36))
   for j in [-1,1]:b((s*(l/2-.084),h/2,j*(w/2+.08)),(.17,h,.109),col)
 else:
  base=r.choice(['DDA66B','E6BE94','C69068','E7CA98','DEAB6E',col])
  b((0,h/2,0),(l,h,w),base)
  for k in [-1,1]:b((k*l*.334,h/2,0),(.099,h+.045,w+.05),col)
  b((0,h/2,0),(l+.037,h+.019,.245),'F1C386')
  for k in [-1,1]:
   b((.075,h*.55,k*(w/2+.016)),(.87,.675,.029),WHITE)
   for j in range(10):
    b((-.217+j*.062,h*.55-.054,k*(w/2+.034)),(r.uniform(.012,.05),.262,.015),DARK)
   b((0,h*.55+.186,k*(w/2+.037)),(.454,.061,.02),DARK)
 return m
def foliage(g,x,z,r):
 b=g.obj;h=r.uniform(2.7,4.2)
 b((x,h*.41,z),(.21,h*.82,.21),'744532',9)
 for j in range(4):
  b((x+r.uniform(-.45,.45),h+r.uniform(-.51,.49),z+r.uniform(-.4,.4)),(1.71,r.uniform(1.49,2.65),1.69),r.choice(['538753','8CAA50','6E9A60','40835D','98AE4E']),-8)
def city(r):
 g=Mesh();b=g.obj
 b((0,-.17,0),(66,.34,31),r.choice(['555D67','555B5E','424C59','68737A']))
 for x in range(-18,20,3):b((x,.01,0),(1.38,.018,.112),'F9E6B8')
 for s in [-1,1]:
  b((0,.011,s*3.23),(48,.018,.114),WHITE)
  b((0,.076,s*5.96),(55,.152,4.72),'B6B5A9')
 return g
def sorting(r):
 g=Mesh();b=g.obj
 b((0,-1.47,0),(44,.32,30),'677F89')
 for j in range(-9,10):
  b((j*2,-1.302,0),(.032,.015,25),'314556')
  b((0,-1.3,j*2),(44,.015,.031),'314556')
 accent=r.choice(['FFBE32','EF813B','1D93AE'])
 for z in [-1.6,1.6]:
  b((0,-.196,z),(32,.247,2.52),DARK)
  for j in range(-45,46):b((j*.288,-.133,z),(.259,.26,2.35),r.choice(['AAB9C0','CFD7D1','BACACA']),10,rx=math.pi/2)
  for side in (-1,1):
   b((0,-.154,z+side*1.23),(30,.313,.13),accent)
   for j in range(-5,6):
    b((j*2.7,-.81,z+side*1.15),(.177,1.08,.186),DARK)
    b((j*2.7,-1.246,z+side*1.15),(.4,.108,.41),'AEB5BC')
 return g
def carriage(r,kind,col):
 g=Mesh();b=g.obj;h=r.uniform(1.69,2.25);l=r.uniform(3.84,5.2);w=r.uniform(1.32,1.56)
 b((0,.48,0),(l,.2,w),DARK)
 for x in [-1,1]:
  for s in [-1,1]:
   for i in [-1,1]:b((x*l*.323+i*.267,.264,.603*s),(.481,.123,.481),'213244',16,rx=math.pi/2)
   b((x*l*.323,.28,.7*s),(.94,.155,.14),'516072')
  b((x*(l/2+.033),.37,0),(.239,.139,.217),DARK)
 if kind=='tanker':
  b((0,h/2+.23,0),(h-.64,l-.31,h-.64),col,28,rz=math.pi/2)
  for s in [-1,1]:
   b(((l/2-.155)*s,h/2+.23,0),(.31,h-.64,h-.64),col,-14)
   for j in [-1,1]:b((s*l*.32+j*.145,h/2+.23,0),(h-.57,.085,h-.57),'657281',24,rz=math.pi/2)
   b((0,h/2+.23,(h-.64)*.5*s),(1.4,.285,.051),WHITE)
  b((0,h-.06,0),(.56,.23,.55),DARK,16)
  b((0,h+.075,0),(.62,.085,.62),col,16)
 elif kind=='railcar':
  b((0,h/2+.24,0),(l,h-.47,w),col)
  b((0,h,0),(l+.066,.148,w+.056),'E6E2C9')
  b((0,h/2+.056,0),(l+.012,.268,w+.012),WHITE)
  b((0,h*.73,0),(l+.032,h*.314,w+.034),DARK)
  for side in (-1,1):
   for j in range(7):
    b(((j-3)*l/7,h*.736,(w/2+.027)*side),(l/7-.081,h*.246,.028),GLASS)
   for j in [-1,1]:b((side*(l/2+.025),h*.74,j*w*.25),(.035,.489,w*.4),GLASS)
   b((side*(l/2+.025),h*.483,0),(.04,.18,.22),LAMP,10,rz=math.pi/2)
  b((0,h+.11,0),(.88,.16,.66),'718193')
 else:
  b((0,h/2+.28,0),(l-.17,h-.57,w-.12),col)
  for s in [-1,1]:
   for j in range(17):b(((j-8)*(l-.22)/17,h/2+.28,s*(w/2-.06)),(.09,h-.63,.119),col)
   for j in [-1,1]:b((s*(l/2-.085),h/2+.28,j*(w/2-.058)),(.125,h-.54,.133),DARK)
   b((0,h*.64,s*(w/2+.007)),(.78,.35,.035),WHITE)
   for j in [-1,0,1]:b((j*.16,h*.64,s*(w/2+.038)),(.083,.287,.031),col,rz=-.35)
 return g
def rail(r):
 g=Mesh();b=g.obj
 b((0,-.339,0),(53,.303,39),r.choice(['A5B974','7EAB66','A8AF85','E6ECF0']))
 for z in (-1.6,1.6):
  b((0,-.17,z),(38,.168,2.15),'817E7A')
  for j in range(-29,30):b((j*.54,-.076,z),(.23,.081,1.915),r.choice(['644738','8C6652','644B47']))
  for j in [-1,1]:b((0,-.015,z+j*.605),(38,.08,.105),'C4BDB5')
 return g
FRONT='platform shelter depot lamps embankment fence market solar tanks pedestrian_bridge'.split()
BACK='forest cliff skyline hangars wind_farm marina silos apartments pines arcades'.split()
MODE=['road','conveyor','rail']
KINDS=['car pickup bus truck ambulance fire_engine cement_mixer tow_truck delivery_van taxi'.split(),'box drum crate suitcase refrigerator spool toolbox monitor bottle flowerpot'.split(),'railcar container tanker logs hopper coils passenger locomotive doubledeck flatbed'.split()]
def surround(g,r,f,t):
 b=g.obj
 c=r.choice(CARS)
 for j in range(-4,5):
  x=j*4;z=-11+r.uniform(-1,1);h=r.uniform(3,8)
  if t==0:
   for q in range(3):foliage(g,x+q,z+r.random(),r)
  if t==1:
   for q in range(3):b((x+q,h*.2,z+r.random()),(5,h*1.6,4),r.choice(STONE),6,rz=r.uniform(-.35,.35))
  if t in [2,3,7]:
   if t==3:h=3
   b((x,h/2,z),(3.96,h,4),r.choice(STONE))
   if t==3:
    for s in [-1,1]:b((x+s,h+.42,z),(2.3,.16,4.4),c,rz=-s*.41)
    b((x,1.3,z+2.03),(3,2.6,.1),DARK)
   else:
    for k in range(int(h)):
     for a in [-1,0,1]:b((x+a,k+.56,z+2.02),(.78,.65,.1),r.choice([GLASS,WHITE,LAMP]))
     if t==7:b((x,k+.14,z+2.24),(4,.13,.69),WHITE)
  if t==4:
   b((x,2.4,z),(.22,5,.22),WHITE,8)
   for k in range(3):
    th=2.094*k+x
    b((x+math.cos(th)*1.12,4.8+math.sin(th)*1.12,z+.31),(2.35,.18,.13),WHITE,rz=th)
  if t==5:
   b((x,.2,z),(3.8,.72,1.55),c,-10);b((x,2.5,z),(.09,5,.12),WHITE)
   for k in range(9):b((x+.08*k,4.45-k*.38,z+.1),(.1+.16*k,.39,.09),WHITE)
  if t==6:
   b((x,2.7,z),(3.6,5.6,3.6),r.choice(STONE),14)
   for k in range(6):b((x,k+.29,z),(3.68,.09,3.68),DARK,14)
  if t==8:
   b((x,1,z),(.34,2,.34),'886044')
   for k in range(5):b((x,1+k*.8,z),(3.7-k*.62,1.4,3.7-k*.62),'317159',6)
  if t==9:
   for k in [-1,1]:b((x+k,2.6,z),(.39,5.6,.42),WHITE,8)
   b((x,5.2,z),(4,.6,1.5),r.choice(STONE))
   b((x,5.7,z),(4,.26,2),c)
  z=-5.6
  if f==0:
   b((x,.35,z),(4,.7,2.3),'B5ADA8');b((x,.72,z+1),(4,.05,.17),LAMP)
   b((x,1.19,z),(2,.18,.7),c);b((x,1,z),(.55,.55,.44),DARK)
  if f in [1,6]:
   for k in [-1,1]:b((x+1.6*k,1.6,z),(.15,3.2,.15),DARK)
   b((x,3.21,z),(4,.21,2.1),c if f==1 or j%2 else WHITE,rx=.22)
   if f==6:
    b((x,.61,z),(3.4,1.2,1.4),'946836')
    for k in range(9):b((x-1.42+.35*k,1.34,z),(.36,.34,.36),r.choice(CARS),-6)
  if f==2:
   for k in range(3):
    b((x,1.52*k,z),(4,.15,2),c)
    for u in [-1,1]:b((x+u,.72+1.52*k,z),(1.8,1.25,1.37),r.choice(STONE))
  if f==3:
   b((x,2,z),(.14,4,.14),DARK,8);b((x,4,z+.44),(.38,.17,1.2),LAMP)
  if f==4:
   b((x,.55,z),(4,1.34,2.4),'799458',rx=.36)
   foliage(g,x,z-.55,r)
  if f==5:
   for u in range(8):b((x+u*.5,1.11,z),(.076,2.22,.087),DARK)
   for u in [.38,1.9]:b((x,u,z),(4,.14,.12),c)
  if f==7:
   b((x,1,z),(.3,2,.3),DARK)
   for k in range(5):b((x-1.52+.76*k,2.1,z),(.7,.19,2.7),'295D85',rx=.5)
  if f==8:
   b((x,1.26,z),(2.81,2.72,2.81),'B3BCC6',18)
   b((x,1.96,z),(2.86,.36,2.86),c,18)
  if f==9:
   b((x,3.43,z),(4,.54,1.71),DARK)
   b((x,1.6,z),(.43,3.5,.51),r.choice(STONE))
   for k in range(8):b((x+.49*k,4,z+.72),(.09,.9,.09),c)
   b((x,4.44,z+.72),(4,.12,.12),c)

def target(r,k,c,mode):
 if k in KINDS[0][:4]:return vehicle(r,k,c)
 if k in KINDS[1][:3]:return parcel(r,k,c)
 if k in KINDS[2][:3]:return carriage(r,k,c)
 g=Mesh();b=g.obj
 if mode==0:
  if k=='taxi':
   g=vehicle(r,'car','F6BD2C');h=float(g.array()[:,1].max())
   g.obj((0,h+.1,0),(.54,.2,.29),WHITE);return g
  b((0,.48,0),(4.5,.36,1.56),DARK)
  b((1.44,1.27,0),(1.54,1.49,1.58),c)
  b((1.55,1.53,0),(1.38,.55,1.63),GLASS)
  for s in [-1,1]:
   b((2.26,.86,.54*s),(.14,.28,.32),LAMP)
   for x in [-1.52,-.72,1.43]:
    b((x,.4,s*.74),(.8,.33,.8),DARK,16,rx=math.pi/2)
    b((x,.4,s*.92),(.42,.05,.42),'BEC5CE',12,rx=math.pi/2)
  if k=='cement_mixer':
   b((-.86,1.46,0),(1.65,2.7,1.65),c,16,rz=1.38)
   for x in [-1.52,-.82,-.12]:b((x,1.46-(x+.86)*.19,0),(1.69,.13,1.69),WHITE,16,rz=1.38)
  elif k=='tow_truck':
   b((-.97,1.36,0),(3.1,.22,.32),LAMP,rz=-.55)
   b((-2.22,1.63,0),(.06,1.12,.06),DARK)
   b((-2.22,1.11,0),(.37,.26,.12),LAMP)
  else:
   b((-.83,1.45,0),(2.93,1.72,1.7),WHITE if k=='ambulance' else c)
   if k=='ambulance':
    for u,v in [(.22,.96),(.96,.22)]:b((-.85,1.52,0),(u,v,1.74),'CF283A')
    b((1.52,2.1,0),(.24,.24,1.14),'2488FF')
   elif k=='fire_engine':
    for x in [-1.69,-.8,.09]:b((x,1.32,0),(.71,1.04,1.72),'B4C0CC')
    for s in [-1,1]:b((-.27,2.39,s*.38),(4.1,.12,.1),DARK)
    for j in range(13):b((-2.19+.3*j,2.39,0),(.08,.08,.8),WHITE)
   else:b((-.81,1.7,0),(2,.45,1.75),LAMP)
 elif mode==1:
  if k in ['suitcase','toolbox','refrigerator']:
   h={'suitcase':1.69,'toolbox':1.21,'refrigerator':2.65}[k]
   w=2.38 if k=='toolbox' else 1.56
   b((0,h/2,0),(w,h,1.17),c)
   b((0,h*.72,0),(w+.04,.07,1.21),DARK)
   if k=='refrigerator':
    b((-.57,1.38,0),(.09,.8,1.36),WHITE)
   else:
    b((0,h+.23,0),(.83,.11,.14),DARK)
    for s in [-1,1]:
     b((s*.36,h+.11,0),(.1,.24,.14),DARK)
     b((s*.55,h*.5,0),(.13,h+.04,1.23),WHITE if k=='suitcase' else DARK)
  if k=='spool':
   b((0,.96,0),(1.35,1.89,1.35),c,18,rz=math.pi/2)
   for s in [-1,1]:b((s*.95,.96,0),(1.92,.17,1.92),'CA9565',16,rz=math.pi/2)
  if k=='monitor':
   b((0,.1,0),(1.38,.2,1.18),DARK);b((0,.45,0),(.31,.9,.36),DARK)
   b((0,1.41,0),(2.87,1.64,.34),DARK);b((0,1.41,0),(2.67,1.45,.37),c)
  if k=='bottle':
   b((0,.87,0),(1.22,1.74,1.22),c,18);b((0,1.7,0),(1.22,.84,1.22),c,-12)
   b((0,2.16,0),(.48,.47,.48),WHITE,12);b((0,.95,0),(1.25,.48,1.25),LAMP,18)
  if k=='flowerpot':
   b((0,.48,0),(1.36,.96,1.36),c,12);b((0,.93,0),(1.55,.18,1.55),c,12)
   for j in range(-3,4):b((j*.19,1.59,0),(.47,1.54,.59),r.choice(['557632','509D43','88BD34']),-8,rz=-j*.33)
 else:
  b((0,.48,0),(4.6,.24,1.57),DARK)
  for x in [-1.86,-1.23,1.23,1.86]:
   b((x,.27,0),(.54,1.52,.54),DARK,12,rx=math.pi/2)
  if k=='logs':
   for j in range(3):
    for h in range(3):b((0,.85+.48*h,.49*(j-1)),(.48,4.35,.48),r.choice(['935437','B98B55']),10,rz=math.pi/2)
   for x in [-1.57,1.57]:
    for s in [-1,1]:b((x,1.39,s*.78),(.11,1.76,.1),c)
  if k=='hopper':
   for j in range(4):b((0,.77+j*.36,0),(2.74+j*.57,.38,1.52),c)
   b((0,2.14,0),(4.31,.24,1.4),DARK)
  if k=='coils':
   for j in [-1,0,1]:
    b((j*1.41,1.28,0),(1.35,1.46,1.35),c,18,rx=math.pi/2);b((j*1.41,1.28,0),(.57,1.53,.57),DARK,16,rx=math.pi/2)
  if k in ['passenger','doubledeck']:
   h=1.59 if k=='passenger' else 2.45
   b((0,.58+h*.5,0),(4.53,h,1.53),c)
   for y in ([1.42] if h<2 else [1.32,2.42]):
    for j in range(8):b((-1.87+j*.53,y,0),(.41,.49,1.6),GLASS)
   b((0,h+.62,0),(4.45,.16,1.57),WHITE)
  if k=='locomotive':
   b((0,1.14,0),(4.52,1.08,1.54),c);b((1.29,1.94,0),(1.58,.89,1.56),c)
   b((1.29,1.96,0),(1.61,.48,1.62),GLASS)
   for j in range(6):b((-1.97+.39*j,1.18,0),(.21,.64,1.6),DARK)
  if k=='flatbed':
   for x in [-1.12,1.12]:
    b((x,1.13,0),(1.99,1.07,1.46),c)
    for u in [-.63,.63]:b((x+u,1.13,0),(.1,1.12,1.49),LAMP)
 return g

def scene(index,trial=0):
 seed=1357981+index*137+trial*3000007;r=random.Random(seed)
 env=(index//9*137+23)%300
 mode=env%3;f=env//3%10;t=env//30
 cityscene=mode==0;train=mode==2
 bg=random.Random(88833+env)
 world=[city,sorting,rail][mode](bg)
 surround(world,bg,f,t)
 kinds=r.sample(KINDS[mode],2)
 colors=r.sample(CARS,2)
 meshes=[world]+[target(r,k,c,mode) for k,c in zip(kinds,colors)]
 sx=r.uniform(-.65,.65)
 sun=[r.choice([-1,1])*r.uniform(.24,1.15),1,r.uniform(-.48,.78)]
 tint=r.choice([(1.1,.97,.8),(1.,1.,.98),(1.14,.86,.61),(.91,.97,1.12)])
 lens=r.uniform(1.82,2.3) if (cityscene or train) else r.uniform(2.07,2.6)
 camx=r.choice([-1,1])*r.uniform(1.3,6.1)
 cy=r.uniform(2.5,6.6)
 cz=r.uniform(10.3,14.2)
 pan=r.choice([-1,1])*r.uniform(0.,2.05)
 peak=r.uniform(-.29,.29)
 orient=r.choice([-1,1])
 travel=r.uniform(3.7,5.24) if (cityscene or train) else r.uniform(3.,4.28)
 traj=[]
 for t in range(33):
  u=(t-16)/16
  ex=camx+pan*u
  v=u-peak
  pos=[((0,0,0),1),((sx+orient*travel*v,0,1.6),orient),((sx-orient*travel*v,0,-1.6),-orient)]
  traj.append((((ex,cy,cz),(sx+pan*.27*u,.88,0),lens),pos))
 meta=dict(seed=seed,scene=index,setting='-'.join([MODE[mode],FRONT[f],BACK[env//30]]),environment=env,kinds=kinds,colors=colors,sun=sun,tint=tint,trajectory=traj)
 return meshes,meta
def setup(renderer,index,trial=0):
 meshes,meta=scene(index,trial)
 renderer.setup(meshes,meta['sun'],meta['tint'])
 return meta
