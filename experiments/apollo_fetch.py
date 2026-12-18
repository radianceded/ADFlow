from pathlib import Path
import requests,sys,re,concurrent.futures as cf,subprocess
root=Path("apollo");root.mkdir(exist_ok=True)
base='https://raw.githubusercontent.com/ApolloAuto/apollo/v9.0.0/'
def download(name):
 p=root/name;p.parent.mkdir(exist_ok=True,parents=True)
 if not p.is_file():
  r=requests.get(base+name,timeout=30)
  if r.status_code!=200:print(name,r.status_code);r.raise_for_status()
  p.write_bytes(r.content)
 if name.endswith('.proto'):return re.findall(r'^import\s+"([^"]+)";',p.read_text(encoding='utf8'),re.M)
 print(name,p.stat().st_size,p.read_bytes()[:30])
seen=set()
todo={'modules/common_msgs/'+v for v in ['planning_msgs/planning.proto','localization_msgs/localization.proto','map_msgs/map.proto']}
with cf.ThreadPoolExecutor(6) as pool:
 a=pool.submit(download,'modules/map/data/borregas_ave/base_map.bin')
 while todo:
  seen.update(todo);todo=set(sum(pool.map(download,todo),[]))-seen;todo={t for t in todo if not t.startswith('google/')}
  print(len(seen),len(todo))
 sys.path.insert(0,'lib')
 from grpc_tools import protoc
 assert not protoc.main(['protoc','-Iapollo','-Ilib/grpc_tools/_proto','--python_out=apollo']+[str(root/n) for n in sorted(seen)])
 a.result()
