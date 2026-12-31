#!/usr/bin/env python3
"""PRA-Field 0.3a: learning how realities interact.

CPU-only NumPy experiment. From public events and partly observed motion, fit
shared interaction rules and individual codes; infer private spatial beliefs.
Simulator belief coordinates, trust and message contents are never training labels.
Run: python pra_realities.py --seeds 22 33 44 --out results
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

WORLD, NONE = -2, -1

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-35,35)))

# 1. SIMULATOR: independent realities and directed epistemic events

def public_events(rng, groups, steps=32):
    """Explicit event topology; a message edge reveals sender/recipient, not payload."""
    ids=np.asarray(groups); E,N=ids.shape
    x0=rng.uniform(-.85,.85,(E,2)); world=np.empty((E,steps,2)); x=x0.copy()
    initial=rng.uniform(-.9,.9,(E,N,2)); source=np.full((E,steps,N),NONE,int)
    for t in range(steps):
        move=rng.random(E)<.24
        x[move]=rng.uniform(-.9,.9,(move.sum(),2)); world[:,t]=x
        seen=rng.random((E,N))<np.where(move[:,None],.55,.09)
        msg=(rng.random((E,N))<.32)&~seen
        send=rng.integers(0,N-1,(E,N)); send += send>=np.arange(N)[None,:]
        source[:,t]=np.where(seen,WORLD,np.where(msg,send,NONE))
    return dict(ids=ids,initial=initial,x0=x0,world=world,source=source)


def simulate(public, traits, rng):
    """Private simulator law. Return evaluation-only truth and observed evidence."""
    ids=public['ids']; z=traits[ids]; E,N=ids.shape; T=public['world'].shape[1]
    trust=sigmoid(-.25 + .95*z[:,:,None,0]+.95*z[:,None,:,1]+.95*z[:,:,None,2]*z[:,None,:,2])
    p=np.empty((E,T+1,N,2)); b=np.empty_like(p); p[:,0]=public['initial']; b[:,0]=public['x0'][:,None,:]
    ii=np.arange(E)[:,None]; jj=np.arange(N)[None,:]
    for t in range(T):
        s=public['source'][:,t]; j=np.maximum(s,0)
        content=np.where((s==WORLD)[...,None],public['world'][:,t,None,:],b[:,t][ii,j])
        g=np.where(s==WORLD,.96,np.where(s>=0,trust[ii,jj,j],0.))
        b[:,t+1]=b[:,t]+g[...,None]*(content-b[:,t]); p[:,t+1]=p[:,t]+.29*(b[:,t+1]-p[:,t])
    visible=rng.random(p.shape[:-1])>.24; visible[:,0]=True
    # Independently missing intervals in the observer's motion measurements.
    for e in range(E):
        for i in range(N):
            k=rng.integers(3,T-3); visible[e,k:k+3,i]=False
    measured=np.where(visible[...,None],p+rng.normal(0,.012,p.shape),np.nan); measured[:,0]=p[:,0]
    return dict(position=p,belief=b,trust=trust), {**public,'observed':measured}


def partition(rng,n,forbidden=None):
    """Disjoint triples; optionally exclude every previously encountered pair."""
    for _ in range(20000):
        groups=rng.permutation(n).reshape(-1,3)
        if forbidden is None or all(tuple(sorted((int(a),int(b)))) not in forbidden for g in groups for a in g for b in g if a!=b):return groups
    raise RuntimeError('No valid partition found')


def pairs(groups):
    return {tuple(sorted((int(a),int(b)))) for g in groups for a in g for b in g if a!=b}


def subset(data,ix): return {k:v[ix] for k,v in data.items()}

# 2. ONE RELATIONAL UPDATE OPERATION

class Adam:
    def __init__(self,params,lr):
        self.m=[np.zeros_like(p) for p in params]; self.v=[np.zeros_like(p) for p in params]; self.t=0; self.lr=lr
    def step(self,params,grads):
        self.t+=1
        for p,g,m,v in zip(params,grads,self.m,self.v):
            m*=.9; m+=.1*g; v*=.999; v+=.001*g*g
            p-=self.lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)


class Relation:
    """g(receiver,sender) learned; same update applies to direct and social edges.

    MLP: neural shared weights and three-dimensional identity codes.
    Factorized: simple, deliberately well-specified non-neural comparator, with
    receiver/sender biases and a symmetric product of their third latent features.
    Population: learned single message gate, without any individual code.
    """
    def __init__(self,rng,mode='neural'):
        self.mode=mode; self.k=0 if mode=='population' else 3
        # Learn direct observation gain and shared motor response, not fixed to truth.
        self.params=[np.array(1.0),np.array(-1.3)]
        if mode=='neural':
            self.params += [rng.normal(0,.4,(6,16)),np.zeros(16),rng.normal(0,.15,(16,1)),np.zeros(1)]
        else: self.params += [np.array(0.)]

    def gate(self,codes,ids):
        e=codes[ids]; E,N,_=e.shape; rec=np.broadcast_to(e[:,:,None,:],(E,N,N,self.k)); snd=np.broadcast_to(e[:,None,:,:],rec.shape)
        if self.mode=='neural':
            x=np.concatenate((rec,snd),axis=-1); w,b,v,o=self.params[2:]; h=np.tanh(x@w+b); g=sigmoid((h@v+o)[...,0]); cache=(x,h)
        elif self.mode=='factorized':
            g=sigmoid(self.params[2]+rec[...,0]+snd[...,1]+rec[...,2]*snd[...,2]); cache=(rec,snd)
        else:
            g=np.full((E,N,N),sigmoid(self.params[2])); cache=None
        return g,cache

    def gate_grad(self,g,cache,dg,ids,codes):
        q=dg*g*(1-g); de=np.zeros((len(ids),ids.shape[1],self.k)); ge=np.zeros_like(codes)
        if self.mode=='neural':
            x,h=cache; w,b,v,o=self.params[2:]; q=q[...,None]; dh=(q@v.T)*(1-h*h); dx=dh@w.T
            gp=[x.reshape(-1,6).T@dh.reshape(-1,16),dh.sum((0,1,2)),h.reshape(-1,16).T@q.reshape(-1,1),q.sum((0,1,2))]
            de=dx[...,:3].sum(2)+dx[...,3:].sum(1)
        elif self.mode=='factorized':
            rec,snd=cache; gp=[np.array(q.sum())]; de[...,0]=q.sum(2); de[...,1]=q.sum(1); de[...,2]=(q*snd[...,2]).sum(2)+(q*rec[...,2]).sum(1)
        else: gp=[np.array(q.sum())]
        np.add.at(ge,ids,de)
        return gp,ge


def rollout(model,codes,data,override=None,cache=False):
    """Forward history. Never uses observed motion beyond the initial position.
    override: 'truth' (all agents move to actual resource) or 'direct' (ignore messages)
    or 'copy' (fully trust messages); baselines retain learned motor/direct gains.
    """
    ids=data['ids']; E,N=ids.shape; T=data['world'].shape[1]
    G,gcache=model.gate(codes,ids); d=float(sigmoid(model.params[0])); a=float(sigmoid(model.params[1]))
    p=np.empty((E,T+1,N,2)); b=np.empty_like(p); p[:,0]=data['initial']; b[:,0]=data['x0'][:,None,:]
    ii=np.arange(E)[:,None]; jj=np.arange(N)[None,:]; gates=[]; contents=[]
    for t in range(T):
        s=data['source'][:,t]; j=np.maximum(s,0)
        content=np.where((s==WORLD)[...,None],data['world'][:,t,None,:],b[:,t][ii,j])
        gm=G[ii,jj,j] if override is None else (1. if override=='copy' else 0.)
        g=np.where(s==WORLD,d,np.where(s>=0,gm,0.))
        if override=='truth': content=np.broadcast_to(data['world'][:,t,None,:],content.shape); g=np.ones_like(g)
        b[:,t+1]=b[:,t]+g[...,None]*(content-b[:,t]); p[:,t+1]=p[:,t]+a*(b[:,t+1]-p[:,t])
        if cache: gates.append(g); contents.append(content)
    return p,b,(G,gcache,d,a,gates,contents) if cache else None


def loss_grad(model,codes,data):
    """BPTT through private realities and through directed messages.
    Only residuals on measured public positions provide supervision.
    """
    p,b,C=rollout(model,codes,data,cache=True); G,gcache,d,a,gates,contents=C
    diff=np.nan_to_num(p-data['observed'],nan=0.); norm=np.isfinite(data['observed']).sum()
    loss=float((diff*diff).sum()/norm); dy=2*diff/norm
    E,T1,N,_=p.shape; ii=np.arange(E)[:,None]; jj=np.arange(N)[None,:]
    dp=np.zeros((E,N,2)); db=np.zeros_like(dp); GD=np.zeros_like(G); dd=da=0.
    for t in range(T1-2,-1,-1):
        s=data['source'][:,t]; j=np.maximum(s,0); g=gates[t]; content=contents[t]
        dp+=dy[:,t+1]; da+=np.sum(dp*(b[:,t+1]-p[:,t])); db+=a*dp; dp=(1-a)*dp
        dg=np.sum(db*(content-b[:,t]),axis=-1); dd+=np.sum(dg*(s==WORLD))
        np.add.at(GD,(ii,jj,j),dg*(s>=0))
        before=db*(1-g[...,None]); np.add.at(before,(ii,j),db*g[...,None]*(s>=0)[...,None]); db=before
    gp,ge=model.gate_grad(G,gcache,GD,data['ids'],codes)
    return loss,[np.array(dd*d*(1-d)),np.array(da*a*(1-a))]+gp,ge


def fit(rng,data,mode,n,steps=650):
    model=Relation(rng,mode); codes=rng.normal(0,.15,(n,model.k)); params=model.params+[codes]; opt=Adam(params,.013)
    for _ in range(steps):
        ix=rng.integers(0,len(data['ids']),min(32,len(data['ids']))); loss,g,ge=loss_grad(model,codes,subset(data,ix))
        opt.step(params,g+[ge+.00005*codes])
    return model,codes


def calibrate(rng,model,data,n,steps=400):
    """Freeze general knowledge; consolidate identity codes from prior observed motion."""
    e=rng.normal(0,.13,(n,model.k)); opt=Adam([e],.045)
    if model.k:
        for _ in range(steps):
            _,_,de=loss_grad(model,e,data); opt.step([e],[de+.00004*e])
    return e

# 3. COUNTERFACTUAL BRANCHES AND HISTORY

def probe(rng,groups,send=True):
    """A move, a direct witness, a message and a relay (all event times public)."""
    ids=np.asarray(groups); E,N=ids.shape; T=25; x0=np.tile([-0.8,0.],(E,1)); world=np.broadcast_to(x0[:,None,:],(E,T,2)).copy(); world[:,5:]=[.8,.15]
    source=np.full((E,T,N),NONE,int); source[:,5,0]=WORLD; source[:,9,1]=0 if send else NONE; source[:,15,2]=1
    initial=rng.uniform(-.65,.65,(E,N,2)); return dict(ids=ids,initial=initial,x0=x0,world=world,source=source)


def history(data,b,episode=0):
    """PiniTree-like relation instances; text is a deterministic projection.
    Observed edge occurrence is different from inferred semantic content.
    """
    out=[]; ids=data['ids'][episode]
    for t,row in enumerate(data['source'][episode]):
        for i,s in enumerate(row):
            if s==NONE: continue
            subject=f'agent_{ids[i]}'; obj='world' if s==WORLD else f'agent_{ids[s]}'
            content=data['world'][episode,t] if s==WORLD else b[episode,t,s]
            out.append(dict(edge_id=f'E{episode}:T{t}:R{i}',subject=subject,relation='witnesses' if s==WORLD else 'hears_from',object=obj,time=t,edge_status='observed',content_status='observed_world_position' if s==WORLD else 'inferred_sender_belief',content=np.round(content,3).tolist(),receiver_belief_after=np.round(b[episode,t+1,i],3).tolist()))
    return out


def error(a,b): return float(np.linalg.norm(a-b,axis=-1).mean())


def experiment(seed=22,steps=650):
    rdata,rmodel,rcal=np.random.SeedSequence(seed).spawn(3); rng=np.random.default_rng(rdata); rm=np.random.default_rng(rmodel); rc=np.random.default_rng(rcal)
    # Separate populations. Learner never receives traits, true beliefs or trust.
    train_traits=rng.uniform(-1.7,1.7,(24,3)); test_traits=rng.uniform(-1.7,1.7,(12,3))
    groups=np.vstack([partition(rng,24) for _ in range(14)])
    _,train=simulate(public_events(rng,groups),train_traits,rng)
    g1=partition(rng,12); g2=partition(rng,12,pairs(g1)); seen=pairs(g1)|pairs(g2)
    calibration_groups=np.vstack([g1,g2,g1,g2,g1,g2]); _,cal=simulate(public_events(rng,calibration_groups),test_traits,rng)
    # New partners as well as new event streams. No calibration pair is used at test.
    new_groups=np.vstack([partition(rng,12,seen) for _ in range(6)])
    assert not (pairs(new_groups)&seen)
    truth,test=simulate(public_events(rng,new_groups),test_traits,rng)
    same_truth,same=simulate(public_events(rng,np.vstack([g1,g2,g1,g2,g1,g2])),test_traits,rng)
    models={}; codes={}
    for mode in ('neural','factorized','population'):
        m,_=fit(rm,train,mode,24,steps); models[mode]=m; codes[mode]=calibrate(rc,m,cal,12)
    m=models['neural']; e=codes['neural']
    evaluators={'omniscient_world':(m,e,'truth'),'ignore_messages':(m,e,'direct'),'copy_messages':(m,e,'copy'),'population':(models['population'],codes['population'],None),'neural_familiar':(m,e,None),'wrong_identity':(m,np.roll(e,1,axis=0),None),'factorized_familiar':(models['factorized'],codes['factorized'],None)}
    scores={}
    for name,(model,code,over) in evaluators.items():
        p,b,_=rollout(model,code,test,over); p2,b2,_=rollout(model,code,same,over)
        scores[name]=dict(position=error(p[:,1:],truth['position'][:,1:]),belief=error(b[:,1:],truth['belief'][:,1:]),seen_partner_position=error(p2[:,1:],same_truth['position'][:,1:]))
    # Paired causal intervention, same world and initial positions, different message edge.
    probes=probe(rng,new_groups); absent={**probes,'source':probes['source'].copy()}; absent['source'][:,9,1]=NONE
    true_yes,yes_obs=simulate(probes,test_traits,rng); true_no,no_obs=simulate(absent,test_traits,rng)
    effects={}; recovery={}; sample={}
    for name,(model,code,over) in evaluators.items():
        yp,yb,_=rollout(model,code,probes,over); np_,nb,_=rollout(model,code,absent,over)
        # Joint intervention effect on recipient and relay agent, after the message.
        effects[name]=error((yp-np_)[:,10:,1:],(true_yes['position']-true_no['position'])[:,10:,1:])
        # Retrospective inference: which history fits noisy public motion? The event
        # at t=9 is withheld, all other supplied events are identical. Balanced cases.
        def rss(pred,obs): return np.nansum((pred[:,10:,:, :]-obs[:,10:,:,:])**2,axis=(1,2,3))
        yy=rss(yp,yes_obs['observed']); yn=rss(np_,yes_obs['observed']); ny=rss(yp,no_obs['observed']); nn=rss(np_,no_obs['observed'])
        recovery[name]=float(((yy<yn).sum()+(nn<ny).sum()+.5*((yy==yn).sum()+(nn==ny).sum()))/(2*len(new_groups)))
        if name=='neural_familiar':
            sample=dict(world=probes['world'][0].tolist(),true_belief=true_yes['belief'][0].tolist(),inferred_belief=yb[0].tolist(),true_no_belief=true_no['belief'][0].tolist(),counterfactual_belief=nb[0].tolist(),ids=probes['ids'][0].tolist(),history=history(probes,yb))
    return dict(seed=seed,training_episodes=len(groups),calibration_episodes=len(calibration_groups),test_episodes=len(new_groups),train_steps=steps,scores=scores,intervention_effect_error=effects,hidden_message_recovery=recovery,sample=sample)

# 4. CHECKS & VISUALIZATION

def self_test():
    rng=np.random.default_rng(42); groups=np.array([[0,1,2],[2,1,0]]); _,d=simulate(public_events(rng,groups,12),rng.normal(size=(3,3)),rng)
    for mode in ['neural','factorized','population']:
        m=Relation(rng,mode); e=rng.normal(0,.2,(3,m.k)); loss,gs,de=loss_grad(m,e,d)
        for arr,grad in list(zip(m.params,gs))+([(e,de)] if m.k else []):
            idx=tuple(0 for _ in arr.shape); old=arr[idx]; eps=1e-5; arr[idx]=old+eps; hi=loss_grad(m,e,d)[0]; arr[idx]=old-eps; lo=loss_grad(m,e,d)[0]; arr[idx]=old
            np.testing.assert_allclose((hi-lo)/(2*eps),grad[idx],atol=2e-7,rtol=2e-4)
        p,b,_=rollout(m,e,d); saved=d['source'].copy(); other={**d,'source':d['source'].copy()}; other['source'][:,4]=NONE; po,bo,_=rollout(m,e,other)
        np.testing.assert_array_equal(p[:,:5],po[:,:5]); assert np.array_equal(d['source'],saved)
        # Motion measurements are not used in rollout, only in training/scoring.
        altered={**d,'observed':np.zeros_like(d['observed'])}; np.testing.assert_array_equal(p,rollout(m,e,altered)[0])
    print('Self-tests passed: gradients, causal prefix, branch isolation, no observed-motion readout in rollout.',flush=True)


def summarize(runs):
    keys=runs[0]['scores']; out={}
    for name in keys:
        out[name]={k:float(np.mean([r['scores'][name][k] for r in runs])) for k in runs[0]['scores'][name]}
        out[name]['intervention_effect_error']=float(np.mean([r['intervention_effect_error'][name] for r in runs]))
        out[name]['hidden_message_recovery']=float(np.mean([r['hidden_message_recovery'][name] for r in runs]))
    return out


def plot(runs,path=None):
    import matplotlib.pyplot as plt
    s=summarize(runs); names=list(s); labels=['World truth','Ignore messages','Copy messages','Population model','PRA familiar','Wrong identity','Factorized familiar']; colors=['#97a3af']*len(names); colors[4]='#23845f'; colors[6]='#567dab'
    fig,ax=plt.subplots(1,3,figsize=(15,5.1),layout='constrained')
    for a,key,title in [(ax[0],'position','Unseen-partner movements'),(ax[1],'belief','Latent belief reconstruction')]:
        a.barh(labels,[s[n][key] for n in names],color=colors); a.invert_yaxis(); a.set_xlabel('Mean Euclidean error (lower is better)'); a.set_title(title); a.grid(axis='x',alpha=.2); a.set_axisbelow(True)
    ex=runs[0]['sample']; true=np.array(ex['true_belief']); inf=np.array(ex['inferred_belief']); no=np.array(ex['counterfactual_belief'])
    for i,c in enumerate(['#D19430','#23845f','#7758A6']):
        ax[2].plot(true[:,i,0],color=c,label=f'Agent {i}: true'); ax[2].plot(inf[:,i,0],'--',color=c,label=f'Agent {i}: inferred')
        if i>0: ax[2].plot(no[:,i,0],':',color=c,alpha=.75)
    for t,label in [(6,'Witness'),(10,'Message'),(16,'Relay')]:
        ax[2].axvline(t,color='#888',linewidth=.8,alpha=.6); ax[2].text(t+.2,.93,label,rotation=90,fontsize=8,va='top')
    ax[2].set_ylim(-.9,1.0);ax[2].set_xlabel('State time (after event update)');ax[2].set_ylabel('Believed resource x');ax[2].set_title('Fixed probe; dotted = no-message branch');ax[2].legend(fontsize=7,loc='lower right',ncol=2);ax[2].grid(alpha=.2)
    fig.suptitle('PRA-Field 0.3a — Learning how realities interact',fontsize=15)
    if path:fig.savefig(path,dpi=160,bbox_inches='tight')
    return fig


def run(seeds=(22,33,44),out='results',steps=650):
    self_test(); runs=[]
    for seed in seeds:
        r=experiment(seed,steps); runs.append(r); print('Seed',seed,json.dumps({k:v for k,v in r.items() if k!='sample'},indent=2),flush=True)
    result=dict(protocol='PRA-Field 0.3a',runs=runs,summary=summarize(runs)); folder=Path(out);folder.mkdir(parents=True,exist_ok=True)
    (folder/'results.json').write_text(json.dumps(result,indent=2));fig=plot(runs,folder/'results.png')
    print('SUMMARY',json.dumps(result['summary'],indent=2));print('HISTORY',json.dumps(runs[0]['sample']['history'],indent=2));return result,fig

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seeds',type=int,nargs='+',default=[22,33,44]);parser.add_argument('--out',default='results');parser.add_argument('--steps',type=int,default=650);args=parser.parse_args();run(args.seeds,args.out,args.steps)
