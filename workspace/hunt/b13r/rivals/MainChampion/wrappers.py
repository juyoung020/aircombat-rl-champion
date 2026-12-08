import math
import numpy as np

class State:
    dim=33
    def __call__(self,raw):
        r=np.asarray(raw,dtype=np.float64)
        dx,dy,dz=r[15]-r[0],r[16]-r[1],r[17]-r[2]
        distance=math.sqrt(dx*dx+dy*dy+dz*dz)+1e-9
        wrap=lambda x:(x+math.pi)%(2*math.pi)-math.pi
        los=math.atan2(dx,dy);error=wrap(los-r[11]);tof=min(distance/1050,3.)
        lead=wrap(math.atan2(dx+(r[18]-r[3])*tof,dy+(r[19]-r[4])*tof)-r[11])
        threat=wrap(math.atan2(-dx+(r[3]-r[18])*tof,-dy+(r[4]-r[19])*tof)-r[26])
        aspect=wrap(los-r[26]);speed=np.linalg.norm(r[3:6]);other_speed=np.linalg.norm(r[18:21])
        rate=(dx*(r[18]-r[3])+dy*(r[19]-r[4])+dz*(r[20]-r[5]))/distance
        clip=lambda x,a=-1,b=1:float(np.clip(x,a,b))
        state=[clip(distance/5000,0,1),clip((distance-750)/2500),clip(rate/300),
               math.sin(error),math.cos(error),math.sin(lead),math.cos(lead),
               math.sin(threat),math.cos(threat),math.sin(aspect),math.cos(aspect),
               clip((speed-225)/125),clip((other_speed-225)/125),math.sin(r[9]),math.sin(r[24]),
               clip(r[14]/math.radians(12)),clip(r[29]/math.radians(12)),r[30],r[31],
               clip(r[32],0,1),clip(r[33],0,1),r[34],r[35],clip(r[36]/50000),clip(r[38]/120,0,1)]
        h,oh=r[2]/.3048,r[17]/.3048
        extra=[(h-20000)/950,(oh-20000)/950,(oh-h)/1900,r[5]/30,r[20]/30,
               math.sin(r[10]),math.sin(r[25]),math.atan2(dz,math.hypot(dx,dy))/(math.pi/2)]
        return np.asarray(state+[clip(x,-2,2) for x in extra],dtype=np.float32)
