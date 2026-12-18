"""After LED_DEVICE=musa python led_run.py. No backfill when a run is absent."""
from pathlib import Path
import numpy as np,csv
def main():
 rows=[]
 for seed in [17,29,43]:
  a,b=[np.load(f'led_{x}/eval_{seed}.npz') for x in ['cuda','musa']]
  assert np.array_equal(a['ids'],b['ids']) and len(a['ids'])==128
  for d in [a,b]:assert d['metrics'].shape==(1408,4,2) and np.isfinite(d['metrics']).all()
  for i in range(4):
   x,y=[z['metrics'][:,i].astype(float) for z in [a,b]]
   rows.append([seed,i+1,*x.mean(0),*y.mean(0),*(y-x).mean(0),*abs(y-x).max(0)])
 with open('led_pair.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('seed seconds cuda_ADE cuda_FDE musa_ADE musa_FDE deltaADE deltaFDE max_abs_diff_ADE max_abs_diff_FDE'.split());w.writerows(rows)
 for i in range(1,5):
  a=np.array([r[2:8] for r in rows if r[1]==i])
  print(i,'s CUDA/MUSA/delta, mean',a.mean(0),'sample sd',a.std(0,ddof=1))
if __name__=='__main__':main()
