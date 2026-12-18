"""Validate the pinned Val14 split and run model I/O only. No closed-loop results."""
import sys,datetime,json,hashlib,os
from pathlib import Path
sys.path[:0]=['lib','Diffusion-Planner']+[str(p) for p in Path('../nu').glob('nuplan-devkit-*')]
import yaml,torch,numpy as np
from diffusion_planner.model.diffusion_planner import Diffusion_Planner
from diffusion_planner.utils.config import Config
torch.manual_seed(17)
torch.set_num_threads(3)
f=next(Path('Diffusion-Planner').rglob('val14.yaml'));v=yaml.safe_load(f.read_text())
ids=v['scenario_tokens'];assert len(set(ids))==len(ids)
out=Path('val');out.mkdir(exist_ok=True)
(out/'tokens.txt').write_text('\n'.join(ids)+'\n')
c=Config('weights/args.json',None);c.device='cpu'
model=Diffusion_Planner(c).eval()
state=torch.load('weights/model.pth',map_location='cpu',weights_only=True)['ema_state_dict']
sd={k.removeprefix('module.'):a for k,a in state.items() if k.startswith('module.')}
print(model.load_state_dict(sd,strict=True))
x={'neighbor_agents_past':torch.zeros(1,32,21,11),'static_objects':torch.zeros(1,5,10),
   'lanes':torch.zeros(1,70,20,12),'lanes_speed_limit':torch.zeros(1,70,1),'lanes_has_speed_limit':torch.zeros(1,70,1,dtype=torch.bool),
   'ego_current_state':torch.tensor([[0.,0.,1.,0.,2.,0.,0.,0.,0.,0.]]),'route_lanes':torch.zeros(1,25,20,12)}
x['lanes'][0,0,:,0]=torch.arange(20)*2.;x['lanes'][0,0,:,2]=2.
x['route_lanes'][0,0]=x['lanes'][0,0]
x['neighbor_agents_past'][0,0,:,0]=20.;x['neighbor_agents_past'][0,0,:,2]=1.;x['neighbor_agents_past'][0,0,:,8]=1.
x['static_objects'][0,0,1]=8.;x['static_objects'][0,0,2]=1.
with torch.no_grad():y=model(c.observation_normalizer(x))[1]['prediction']
assert list(y.shape)==[1,11,80,4] and torch.isfinite(y).all()
np.save(out/'synthetic_output.npy',y.numpy())
j=dict(date=datetime.datetime.now().isoformat(),test='synthetic tensor interface only',device='cpu',weights_matched=len(sd),param_count=sum(v.numel() for v in model.parameters()),shape=list(y.shape),finite=True,scenario_types=v['scenario_types'],candidate_tokens=len(ids),split_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),data_root_configured=bool(os.environ.get('NUPLAN_DATA_ROOT')),maps_root_configured=bool(os.environ.get('NUPLAN_MAPS_ROOT')),NR={'executed':False,'valid':None,'score':None},R={'executed':False,'valid':None,'score':None})
print(j);(out/'checked.json').write_text(json.dumps(j,indent=2))
