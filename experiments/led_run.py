"""Run from the project root with the pinned LED checkout and official data folder."""
import os,sys,time,datetime,random,json,types,hashlib
from pathlib import Path
import numpy as np,torch,yaml
from easydict import EasyDict
device=os.environ.get('LED_DEVICE','cuda')
if device=='musa':import torch_musa
assert device in ('cuda','musa') and getattr(torch,device).is_available()
out=Path('led_'+device).resolve();out.mkdir(exist_ok=True)
sys.path[:0]=[str(Path('lib').resolve()),str(Path('LED').resolve())]
os.chdir('LED')
from data.dataloader_nba import NBADataset,seq_collate
from models.model_led_initializer import LEDInitializer
from models.model_diffusion import TransformerDenoisingModel
# Keep the official equations and replace explicit device transfers only.
src=Path('trainer/train_led_trajectory_augment_input.py').read_text(encoding='utf8')
mod=types.ModuleType('trainer_portable')
exec(compile(src.replace('.cuda()',".to('"+device+"')"),'trainer_portable.py','exec'),mod.__dict__)
torch.set_num_threads(3)
def seed(n):
 random.seed(n);np.random.seed(n);torch.manual_seed(n);getattr(torch,device).manual_seed_all(n)
seed(17)
t=mod.Trainer.__new__(mod.Trainer);c=EasyDict(yaml.safe_load(Path('cfg/nba/led_augment.yml').read_text()))
t.cfg=c;t.device=torch.device(device);t.traj_mean=torch.tensor(c.traj_mean,device=device).view(1,1,1,2);t.traj_scale=c.traj_scale
t.n_steps=100;t.betas=t.make_beta_schedule('linear',100,1e-4,5e-2).to(device);t.alphas=1-t.betas;t.alphas_prod=torch.cumprod(t.alphas,0);t.alphas_bar_sqrt=t.alphas_prod.sqrt();t.one_minus_alphas_bar_sqrt=(1-t.alphas_prod).sqrt()
t.model=TransformerDenoisingModel().to(device)
def load(path,key):return torch.load(path,map_location='cpu',weights_only=True)[key]
t.model.load_state_dict(load(c.pretrained_core_denoising_model,'model_dict'));t.model.requires_grad_(False);t.model.eval()
def new():return LEDInitializer(t_h=10,d_h=6,t_f=20,d_f=2,k_pred=20).to(device)
t.model_initializer=new();t.model_initializer.load_state_dict(load('results/checkpoints/led_new.p','model_initializer_dict'));t.model_initializer.eval()
N=int(os.environ.get('LED_N','128'));ids=np.sort(np.random.default_rng(2026).choice(12500,N,replace=False))
ds=NBADataset(10,20,False)
print(datetime.datetime.now(),device,getattr(torch,device).get_device_name(0),torch.__version__,N,'bs=8 eval FP32')
def forward(data):
 b,mask,x,y=t.data_preprocess(data);s,m,v=t.model_initializer(x,mask)
 s=torch.exp(v/2)[...,None,None]*s/s.std(dim=1).mean(dim=(1,2))[:,None,None,None]
 pred=t.p_sample_loop_accelerate(x,mask,s+m[:,None])
 return (pred-y[:,None]).norm(dim=-1),v
with torch.no_grad():
 for n in [17,29,43]:
  seed(n);tic=time.time();metrics=[]
  for i in range(0,N,8):
   d,v=forward(seq_collate([ds[j] for j in ids[i:i+8]]));d*=t.traj_scale
   metrics.append(torch.stack([torch.stack([d[:,:,:k].mean(-1).amin(-1),d[:,:,k-1].amin(-1)],-1) for k in (5,10,15,20)],1).cpu().numpy())
   if i==0:print('first batch sec',time.time()-tic)
  a=np.concatenate(metrics);assert len(a)==N*11 and np.isfinite(a).all()
  np.savez_compressed(out/f'eval_{n}.npz',ids=ids,metrics=a,seconds=time.time()-tic)
  print(datetime.datetime.now(),n,a.shape,a.mean(0),time.time()-tic)
if device=='cuda':
 seed(71);tr=NBADataset(10,20,True);t.model_initializer=new();t.model_initializer.train();t.model.train()
 opt=torch.optim.AdamW(t.model_initializer.parameters(),lr=0.001)
 weight=torch.arange(20,0,-1,device=device).float()[None,None,:]/10
 order=np.random.default_rng(71).permutation(len(tr))[:96].reshape(24,4)
 track=[]
 for step,ix in enumerate(order):
  d,v=forward(seq_collate([tr[j] for j in ix]))
  dist=(d*weight).mean(-1).min(1)[0].mean()
  unc=(torch.exp(-v)*d.mean(dim=(1,2))+v).mean()
  loss=50*dist+unc;opt.zero_grad();loss.backward()
  gn=torch.nn.utils.clip_grad_norm_(t.model_initializer.parameters(),1.,error_if_nonfinite=True)
  probe=t.model_initializer.var_decoder.state_dict();key=next(k for k in probe if k.endswith('weight'));before=probe[key].clone()
  opt.step();delta=(probe[key]-before).norm().item()
  track.append([step+1,loss.item(),dist.item()*50,unc.item(),float(gn),delta,*ix])
  print(datetime.datetime.now(),track[-1])
 np.savetxt(out/'updates.csv',track,delimiter=',',header='step,loss,dist50,unc,grad_norm_before_clip,probe_delta_l2,id0,id1,id2,id3',comments='')
 path=out/'initializer.pt';torch.save({'model_initializer_dict':t.model_initializer.state_dict(),'step':len(track)},path)
 restored=new();restored.load_state_dict(load(path,'model_initializer_dict'),strict=True)
 mx=max(float((x-y).abs().max()) for x,y in zip(restored.state_dict().values(),t.model_initializer.state_dict().values()))
 assert mx==0 and min(r[5] for r in track)>0
 print('restored max_abs',mx,'probe',key,'peak_MiB',torch.cuda.max_memory_allocated()/2**20)
