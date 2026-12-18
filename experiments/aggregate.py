import numpy as np,csv,sys,math,json,hashlib
from pathlib import Path
from collections import defaultdict
p=Path('results');p.mkdir(exist_ok=True)
def save(name,columns,rows):
 with (p/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(columns.split());w.writerows(rows)
seeds=[17,29,43];raw=[];summary=[];pairs=[];distill=[];models={};stored={}
for ds,num,unit in [('LED',1408,'m'),('zara1',2253,'m'),('univ',24334,'m'),('sdd',2829,'px')]:
 d=Path('led_cuda') if ds=='LED' else Path('mo10')/('univ_all' if ds=='univ' else ds)
 if ds!='LED':
  src=Path('mo10')/ds;ix=[]
  for z in sorted(src.glob('train_*.npz')):
   with np.load(z) as a:
    assert a['y_t'].shape==(256,20,1,12,2) and np.isfinite(a['y_t']).all()
    ix.extend(a['train_indices'].tolist())
    distill.append([ds,z.name,len(a['y_t']),len(a['y_t'])*20,float(a['peak_cuda_MiB']),float(a['peak_rss_MiB']),hashlib.sha256(z.read_bytes()).hexdigest()])
  assert len(ix)==len(set(ix))==1024
 for kind in (['eval'] if ds=='LED' else ['teacher','student','continued']):
  scores=[]
  for seed in seeds:
   f=d/f'{kind}_{seed}.npz'
   if not f.exists() and 'partial' in sys.argv:break
   with np.load(f) as z:
    a=z['metrics'].astype('float64'); assert a.shape==(num,4,2) and np.isfinite(a).all()
    if ds=='LED':assert np.array_equal(z['ids'],np.sort(np.random.default_rng(2026).choice(12500,128,replace=False)))
    else:
     dist=np.linalg.norm(z['pred']-z['gt'][:,None],axis=-1)
     assert np.allclose(a[:len(dist),-1,0],dist.mean(2).min(1),rtol=1e-4,atol=2e-4)
     assert np.allclose(a[:len(dist),-1,1],dist[:,:,-1].min(1),rtol=1e-4,atol=2e-4)
    scores.append(a)
  if len(scores)!=3:continue
  scores=np.stack(scores);stored[ds,kind]=scores[:,:,-1]
  for i in range(4):
   sec=round((i+1)*(1 if ds=='LED' else 1.2),1)
   b=scores[:,:,i,:].mean(axis=1)
   for j,n in enumerate(seeds):raw.append([ds,kind,num,sec,n,unit,*b[j]])
   summary.append([ds,kind,num,sec,unit,*b.mean(0),*b.std(0,ddof=1)])
  print(*summary[-1]);models[ds+'_'+kind]=summary[-1][5:]
  if ds=='sdd':
   save('SDD_'+kind+'.csv','row_id ADE17 FDE17 ADE29 FDE29 ADE43 FDE43 ADE_mean_px FDE_mean_px',([i,*v.flatten(),*v.mean(0)] for i,v in enumerate(stored[ds,kind].transpose(1,0,2))))
 if (ds,'continued') in stored:
  for base,after in [('teacher','student'),('student','continued'),('teacher','continued')]:
   delta=(stored[ds,after]-stored[ds,base]).mean(0)
   pairs.append([ds,unit,base,after,len(delta),*delta.mean(0),*(delta<0).mean(0)])
save('seed.csv','subset model n time_s seed unit minADE20 minFDE20',raw)
save('summary.csv','subset model n time_s unit mean_ADE mean_FDE sd_ADE sd_FDE',summary)
save('pairs.csv','subset unit before after n delta_ADE delta_FDE pct_fraction_ADE_improved pct_fraction_FDE_improved',pairs)
save('distill.csv','subset file inputs candidates gpu_peak_MiB process_peak_MiB sha256',distill)
a=np.loadtxt('led_cuda/updates.csv',delimiter=',',skiprows=1);assert len(a)==24 and min(a[:,5])>0
models['LED_training']=[a[:5,1].mean(),a[-5:,1].mean(),a[:,4].min(),a[:,4].max()]
groups=defaultdict(list)
for row in csv.DictReader(open('mpc/summary.csv')):
 t,s,m,sg=[row[k] for k in ['road','speed','method','offset_sign']]
 a=np.genfromtxt('mpc/'+f'{t}_{s}_{sg}_{m}.csv',delimiter=',',skip_header=1,usecols=range(16))
 assert abs(abs(a[:,10]).mean()-float(row['mean_abs_m']))<1e-8
 groups[t,s,m].append([len(a),np.mean(abs(a[:,10])),np.max(abs(a[:,10])),np.mean(abs(a[:,11]))*180/np.pi,np.mean(abs(a[:,12])),int(row['fallback']),np.max(abs(a[:,14]))*180/np.pi,np.mean(a[:,15]>100)])
mpc=[]
for k,v in sorted(groups.items()):
 if len(v)!=3:continue
 a=np.array(v);r=[*k,int(a[:,0].sum()),a[:,1].mean(),a[:,2].max(),a[:,3].mean(),a[:,4].mean(),int(a[:,5].sum()),a[:,6].max(),a[:,7].mean()]
 mpc.append(r);models['_'.join(k)]=r[3:];print(*r)
if 'partial' not in sys.argv:assert len(mpc)==8 and len(summary)==40
save('control.csv','road speed_mps method steps mean_lateral_abs_m max_lateral_abs_m mean_heading_abs_deg speed_mae fallback max_steer_deg fraction_solve_over_100ms',mpc)
(p/'data.json').write_text(json.dumps(models,indent=2))
