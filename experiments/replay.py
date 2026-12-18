"""Offline Apollo messages and vehicle model. No CyberRT connection or publishing."""
import sys,types,math,datetime,csv,time
from pathlib import Path
sys.path[:0]=['lib','apollo']
import numpy as np
from scipy.interpolate import CubicSpline
from modules.common_msgs.map_msgs import map_pb2
from modules.common_msgs.planning_msgs import planning_pb2 as pm
from modules.common_msgs.localization_msgs import localization_pb2 as lm
orig=Path('mpc_orig.py').read_text(encoding='utf8')
mod=types.ModuleType('mpc')
exec(compile('\n'.join(l for l in orig.splitlines() if not l.startswith(('sys.path.insert','from cyber.'))),'mpc_orig.py','exec'),mod.__dict__)
import threading
root=Path('mpc');root.mkdir(exist_ok=True)
hd=map_pb2.Map.FromString(Path('apollo/modules/map/data/borregas_ave/base_map.bin').read_bytes())
def ref(kind,speed):
 lanes=[19] if kind=='straight' else [13,36,15]
 points=[]
 for n in lanes:
  lane=next(x for x in hd.lane if x.id.id=='lane_'+str(n))
  for seg in lane.central_curve.segment:
   for z in seg.line_segment.point:
    v=np.array([z.x,z.y])
    if not points or np.linalg.norm(v-points[-1])>0.01:points.append(v)
 origin=points[0];points=np.array(points)-origin
 arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
 cs=CubicSpline(arc,points,bc_type='natural')
 dense=np.linspace(0,arc[-1],10001)
 length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(cs(dense),axis=0),axis=1))]
 start=5 if kind=='straight' else arc[2]-4
 size=18 if kind=='straight' else 43
 steps=int(np.ceil(size/(speed*mod.DT)))
 ss=start+np.arange(steps+30)*speed*mod.DT
 assert ss[-1]<length[-1]
 u=np.interp(ss,length,dense);xy=cs(u);dx,dy=cs(u,1).T;ddx,ddy=cs(u,2).T
 yaw=np.unwrap(np.arctan2(dy,dx));k=(dx*ddy-dy*ddx)/(dx**2+dy**2)**1.5
 table=np.column_stack([ss-start,xy,yaw,k,xy+origin])
 np.savetxt(root/f'{kind}_{speed}_path.csv',table,delimiter=',',header='s_m,x_m,y_m,yaw_rad,kappa_per_m,map_x_m,map_y_m',comments='')
 msg=pm.ADCTrajectory();msg.header.module_name='planning'
 for i,row in enumerate(table):
  p=msg.trajectory_point.add();p.path_point.s,p.path_point.x,p.path_point.y,p.path_point.theta,p.path_point.kappa=row[:5];p.v=speed;p.relative_time=i*mod.DT
 return msg,steps,table
def run(kind,speed,sign,method):
 msg,steps,r=ref(kind,speed)
 ctl=mod.MPCController.__new__(mod.MPCController);ctl.lock=threading.Lock()
 ctl.planning_callback(pm.ADCTrajectory.FromString(msg.SerializeToString()))
 assert ctl.planning_received;pts=ctl.ref_traj_points
 x,y,yaw=r[0,1:4]
 state=np.array([x-sign*.15*np.sin(yaw),y+sign*.15*np.cos(yaw),speed,yaw+np.deg2rad(sign*2)])
 rows=[];track=f'{kind}_{speed}_{sign}_{method}'
 for i in range(steps):
  x,y,v,h=state;loc=lm.LocalizationEstimate()
  loc.pose.position.x=x;loc.pose.position.y=y;loc.pose.heading=h
  loc.pose.linear_velocity.x=v*np.cos(h);loc.pose.linear_velocity.y=v*np.sin(h)
  ctl.localization_callback(lm.LocalizationEstimate.FromString(loc.SerializeToString()))
  assert ctl.localization_received
  xr,j,dr=mod.calc_ref_trajectory(ctl.ego_x,ctl.ego_y,ctl.ego_v,ctl.ego_yaw,pts)
  # v3 overwrites the measured yaw in x0. Only change this one line in the comparison.
  initial=np.array([x,y,v,xr[3,0] if method=='v3' else h])
  tic=time.perf_counter();aa,dd,status=mod.solve_mpc(xr,initial,dr);cost=1000*(time.perf_counter()-tic)
  if aa is None:
   steer,a=mod.pid_fallback(*state,pts);aa=[a];dd=[steer];status='fallback'
  states,acc,delta=mod.forward_simulate(initial,aa,dd,mod.SIM_STEPS)
  out=mod.pack_trajectory(states,acc,delta,i*mod.DT)
  check=pm.ADCTrajectory.FromString(out.SerializeToString())
  ctl.planning_callback(check)
  assert ctl.ref_traj_points is pts and len(check.trajectory_point)==51
  if i==0:(root/(track+'.pb')).write_bytes(check.SerializeToString())
  px,py,ph=r[j,1:4];ey=-(x-px)*np.sin(ph)+(y-py)*np.cos(ph)
  rows.append([i,i*mod.DT,j,x,y,h,v,px,py,ph,ey,mod.angle_mod(h-ph),v-speed,aa[0],dd[0],cost,status])
  # Plant advances from measured state with first command, no reset to reference.
  state=mod.forward_simulate(state,aa,dd,1)[0][1]
 with (root/(track+'.csv')).open('w',newline='') as f:
  writer=csv.writer(f);writer.writerow('step,time_s,nearest,x,y,yaw_rad,v,rx,ry,ryaw_rad,lateral_m,heading_rad,dv_mps,a_mps2,steer_rad,solve_ms,status'.split(','));writer.writerows(rows)
 a=np.array([v[:-1] for v in rows],float)
 v=[kind,speed,sign,method,len(a),np.mean(abs(a[:,10])),max(abs(a[:,10])),np.rad2deg(abs(a[:,11]).mean()),abs(a[:,12]).mean(),np.rad2deg(abs(a[:,14]).max()),np.median(a[:,15]),sum(v[-1]=='fallback' for v in rows),int(a[-1,2]),np.rad2deg(abs(np.diff(a[:,14]))).max()/mod.DT]
 print(datetime.datetime.now(),v,flush=True);return v
if __name__=='__main__':
 with (root/'summary.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow('road,speed,offset_sign,method,steps,mean_abs_m,max_abs_m,mean_abs_heading_deg,mae_speed,steer_peak_deg,solver_med_ms,fallback,last_idx,steer_rate_peak_deg_s'.split(','))
  for m in ['v3','measured']:
   for s in [1.2,1.5]:
    for kind in ['straight','turn']:
     for sign in [0,1,-1]:
      w.writerow(run(kind,s,sign,m));f.flush()
