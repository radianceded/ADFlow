from pathlib import Path
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9fb3bf','axes.labelcolor':'#203b4d','text.color':'#1b384a','xtick.color':'#475e6c','ytick.color':'#475e6c'})
a,b,c='#487196','#c55c29','#008572'
dst=Path('results')
def finish(fig,name):
 fig.tight_layout(pad=.8);fig.savefig(dst/(name+'.png'),dpi=173,facecolor='white');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(9.8,3.15),gridspec_kw={'width_ratios':[1,1.45]})
for ax in axs:ax.grid(True,color='#e6edf0');ax.set_axisbelow(True)
r=np.loadtxt('mpc/turn_1.2_path.csv',delimiter=',',skiprows=1)
axs[0].plot(*r[:359,1:3].T,'--',lw=2,c=a,label='参考线')
for method,col,txt in [('v3',b,'参考航向'),('measured',c,'车辆当前航向')]:
 x=np.genfromtxt('mpc/turn_1.2_0_'+method+'.csv',skip_header=1,delimiter=',',usecols=range(16))
 axs[0].plot(*x[:,3:5].T,c=col,lw=1.75,label=txt,alpha=.94)
 axs[1].plot(x[:,1],abs(x[:,10]),c=col,lw=2,label=txt)
axs[0].set(xlabel='局部横坐标（米）',ylabel='局部纵坐标（米）');axs[0].set_aspect('equal',adjustable='datalim')
axs[0].legend(frameon=False,loc='upper left',fontsize=8.5)
axs[1].set(xlabel='时间（秒）',ylabel='绝对横向误差（米）',ylim=(-.04,1.58))
axs[1].legend(frameon=False,loc='upper left',fontsize=9)
finish(fig,'MPC')
fig,axs=plt.subplots(1,3,figsize=(10.5,3.25))
x=np.load('mo10/sdd/teacher_17.npz')
score=x['metrics'][:,-1,0];ids=np.argsort(score)[[int((len(score)-1)*q) for q in [.1,.5,.9]]]
for j,(ax,i) in enumerate(zip(axs,ids)):
 h=x['past'][i];g=x['gt'][i];y=x['pred'][i]
 for one in y:ax.plot(*np.vstack(([0,0],one)).T,c='#bbc8cc',lw=.75,zorder=0)
 best=np.linalg.norm(y-g,axis=-1).mean(1).argmin()
 for pts,col,lab in [(h,a,'历史'),(np.vstack(([0,0],g)),c,'真值'),(np.vstack(([0,0],y[best])),b,'最佳候选')]:
  ax.plot(*pts.T,c=col,label=lab,ms=2.6,marker='o',lw=1.5)
 ax.set_aspect('equal',adjustable='datalim')
 ax.set_title('样本 '+str(i)+'    最小 ADE %.2f 像素'%score[i],fontsize=10.5)
 ax.set_xlabel('局部 x（像素）');ax.grid(True,color='#ebf0f1')
 if j==0:ax.set_ylabel('局部 y（像素）');ax.legend(loc='best',frameon=False,fontsize=8)
finish(fig,'SDD')
fig,axs=plt.subplots(1,2,figsize=(9.6,2.95))
loss=np.loadtxt('led_cuda/updates.csv',skiprows=1,delimiter=',')
for ax,idx,col,label in zip(axs,[1,4],[c,a],['初始化模块总损失','裁剪前梯度范数']):
 ax.plot(loss[:,0],loss[:,idx],lw=1.6,ms=4,marker='o',c=col);ax.grid(axis='y',color='#dee9ec')
 ax.set(xlabel='更新次数',ylabel=label,xticks=[1,4,8,12,16,20,24])
finish(fig,'LED')
