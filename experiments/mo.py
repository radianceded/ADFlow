import sys,time,random,logging,os,json,psutil,datetime,yaml
from pathlib import Path
import torch, numpy as np
from easydict import EasyDict
sys.path.insert(0,'MoFlow')
from data.dataloader_eth_ucy import ETHDataset,seq_collate_eth
from data.dataloader_sdd import SDDDataset,seq_collate_sdd
from models.backbone_eth_ucy import ETHMotionTransformer,ETHIMLETransformer
from models.flow_matching import FlowMatcher
from models.imle import IMLE
from utils.normalization import unnormalize_min_max
log=logging.getLogger('run')
torch.set_num_threads(4)
torch.set_float32_matmul_precision('high')
root=Path('mo10');root.mkdir(exist_ok=True)
def seed(n):
 random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
def run(ds,mode='full'):
 p=root/ds;p.mkdir(exist_ok=True)
 folder=Path('weights')/('sdd/moflow' if ds=='sdd' else 'eth_ucy/moflow/'+ds)
 c=EasyDict(yaml.safe_load((folder/'cor_fm.yml').read_text()))
 c.solver='lin_poly';c.lin_poly_p=5;c.lin_poly_long_step=1000;c.sampling_steps=10
 def dataset(train):
  if ds=='sdd':return SDDDataset(c,'MoFlow/data/sdd',training=train,rotate_time_frame=6)
  return ETHDataset(c,training=train,data_dir='MoFlow/data/eth_ucy',subset=ds,rotate_time_frame=6,type='original')
 train=dataset(True);test=dataset(False)
 if ds=='univ' and mode!='extended':
  chosen=np.sort(np.random.default_rng(2026).choice(len(test),3072,replace=False));np.save(p/'test_indices.npy',chosen);test=torch.utils.data.Subset(test,chosen)
 print(datetime.datetime.now(),ds,len(train),len(test),c.agents,c.fut_traj_min,c.fut_traj_max)
 assert c.agents==1
 collate=seq_collate_sdd if ds=='sdd' else seq_collate_eth
 def loader(d,bsize):return torch.utils.data.DataLoader(d,batch_size=bsize,shuffle=False,collate_fn=collate)
 seed(17);teacher=FlowMatcher(c,ETHMotionTransformer(c.MODEL,log,c),logger=log)
 w=torch.load(folder/'checkpoint_best.pt',map_location='cpu',weights_only=True)['model']
 teacher.load_state_dict(w,strict=True);teacher.cuda().eval()
 def scale(y):return unnormalize_min_max(y,c.fut_traj_min,c.fut_traj_max,-1,1)
 def cuda(data):return {k:v.cuda() for k,v in data.items()}
 @torch.no_grad()
 def evaluate(model,kind,n):
  target=root/'univ_all' if mode=='extended' and ds=='univ' else p
  target.mkdir(exist_ok=True)
  name=target/f'{kind}_{n}.npz'
  if name.exists():return
  torch.cuda.reset_peak_memory_stats();tic=time.time();seed(n)
  scores=[];preds=[];gts=[];hist=[]
  for i,data in enumerate(loader(test,384)):
   d=cuda(data)
   if kind=='teacher':out=model.sample(d,20)[0]
   else:out=model(d,1)[:,0]
   pred=scale(out.reshape(-1,20,12,2));gt=d['fut_traj_original_scale'][:,0]
   dist=(pred-gt[:,None]).norm(dim=-1)
   scores.append(torch.stack([torch.stack([dist[:,:,:t].mean(2).amin(1),dist[:,:,t-1].amin(1)],1) for t in [3,6,9,12]],1).cpu().numpy())
   if len(test)<10000 or i==0:
    preds.append(pred.cpu().numpy());gts.append(gt.cpu().numpy());hist.append(d['past_traj_original_scale'][:,0,:,2:4].cpu().numpy())
   if i==0:print('first batch',scores[-1].shape,scores[-1][:,-1].mean(0),time.time()-tic)
   if mode=='smoke':return
  a=np.concatenate(scores);assert len(a)==len(test) and np.isfinite(a).all()
  np.savez_compressed(name,metrics=a,gt=np.concatenate(gts),past=np.concatenate(hist),pred=np.concatenate(preds),sec=time.time()-tic,peak_mb=torch.cuda.max_memory_allocated()/2**20)
  print(datetime.datetime.now(),ds,kind,n,len(a),a[:,-1].mean(0),time.time()-tic)
 for n in [17,29,43]:
  evaluate(teacher,'teacher',n)
  if mode=='smoke':return
 # Generate distillation targets from a fixed, random subset of the training split.
 seed(2026);ids=np.random.default_rng(2026).permutation(len(train))[:min(1024,len(train))]
 batches=[];torch.cuda.reset_peak_memory_stats()
 for i,d in enumerate(loader(torch.utils.data.Subset(train,ids),256)):
  name=p/f'train_{i:02}.npz';d=cuda(d)
  if not name.exists():
   with torch.no_grad():
    out,_,ts,states,sc=teacher.sample(d,20,return_all_states=True)
    out=out.view(-1,20,1,12,2)
    np.savez_compressed(name,train_indices=ids[i*256:(i+1)*256],y_t=out.cpu().numpy(),y_pred_data=scale(out).cpu().numpy(),past_traj_original_scale=d['past_traj_original_scale'].cpu().numpy(),fut_traj_original_scale=d['fut_traj_original_scale'].cpu().numpy(),t=ts.cpu().numpy(),pred_score=sc.cpu().numpy(),peak_cuda_MiB=torch.cuda.max_memory_allocated()/2**20,peak_rss_MiB=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)/2**20)
  with np.load(name) as z:
   assert np.array_equal(z['train_indices'],ids[i*256:(i+1)*256])
   assert np.array_equal(z['past_traj_original_scale'],d['past_traj_original_scale'].cpu().numpy())
   assert np.isfinite(z['y_t']).all() and np.allclose(scale(torch.from_numpy(z['y_t'])).numpy(),z['y_pred_data'],atol=1e-4)
   batches.append({k:torch.from_numpy(z[k]) for k in ['y_t','past_traj_original_scale','fut_traj_original_scale']})
   print(ds,'readback',i,z['y_t'].shape,z['peak_cuda_MiB'],z['peak_rss_MiB'])
 del teacher
 data={k:torch.cat([b[k] for b in batches]).cuda() for k in batches[0]}
 seed(71);c.objective='set';c.num_to_gen=4;c.loss_reg_chamfer_weight=1.;c.loss_reg_gt_weight=0.;c.loss_reg_reduction='sum'
 m=ETHIMLETransformer(c.MODEL,log,c)
 for key,v in w.items():
  if ('context_encoder' in key or 'motion_decoder' in key) and 'adaLN' not in key:m.state_dict()[key.removeprefix('model.')].copy_(v)
 st=IMLE(c,m,log).cuda()
 if mode=='extended':
  st.load_state_dict(torch.load(p/'student.pt',weights_only=True),strict=True);st.eval()
  for n in [17,29,43]:evaluate(st,'student',n)
  st.train();seed(72)
 opt=torch.optim.AdamW(st.parameters(),lr=1e-4,weight_decay=0.01)
 losses=[]
 for epoch in range(8):
  st.train();each=[]
  for ix in torch.randperm(len(ids),device='cuda').split(64):
   batch={k:v[ix] for k,v in data.items()}
   loss,_,_=st(batch,4);opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(st.parameters(),1.,error_if_nonfinite=True);opt.step()
   each.append([float(loss),float(gn)])
  losses.append(each);print(datetime.datetime.now(),ds,'IMLE',epoch+1,np.mean(each,axis=0))
 tag='continued' if mode=='extended' else 'student'
 np.save(p/(tag+'_grad.npy' if mode=='extended' else 'loss_grad.npy'),np.array(losses));torch.save(st.state_dict(),p/(tag+'.pt'))
 st.load_state_dict(torch.load(p/(tag+'.pt'),weights_only=True),strict=True);st.eval()
 for n in [17,29,43]:evaluate(st,tag,n)
if __name__=='__main__':
 for ds in sys.argv[1:] or ['zara1','sdd','univ']:run(ds,os.environ.get('MO_RUN','full'))
