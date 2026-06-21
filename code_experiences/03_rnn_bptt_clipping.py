import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import json, os
FIG="/sessions/busy-wizardly-curie/mnt/deep_learning/Projet_DL_EMSI/figures"
os.makedirs(FIG,exist_ok=True)

text=("the cat sat on the mat . le chat est sur le tapis . "
      "the dog ran in the park . le chien court dans le parc . "
      "i love deep learning . j aime l apprentissage profond . ")*6
chars=sorted(set(text)); V=len(chars)
stoi={c:i for i,c in enumerate(chars)}; itos={i:c for c,i in stoi.items()}
data=np.array([stoi[c] for c in text])
H=64; seq=25; rng=np.random.default_rng(0)

def init():
    Wxh=rng.normal(0,0.01,(H,V)); Whh=rng.normal(0,0.01,(H,H)); Why=rng.normal(0,0.01,(V,H))
    bh=np.zeros((H,1)); by=np.zeros((V,1)); return [Wxh,Whh,Why,bh,by]

def softmax(z): z=z-z.max(0); e=np.exp(z); return e/e.sum(0)

def step(params, inputs, targets, hprev):
    Wxh,Whh,Why,bh,by=params
    xs,hs,ps={},{},{}; hs[-1]=hprev.copy(); loss=0
    for t in range(len(inputs)):
        x=np.zeros((V,1)); x[inputs[t]]=1; xs[t]=x
        hs[t]=np.tanh(Wxh@x+Whh@hs[t-1]+bh)
        ps[t]=softmax(Why@hs[t]+by)
        loss+=-np.log(ps[t][targets[t],0]+1e-9)
    dWxh=np.zeros_like(Wxh);dWhh=np.zeros_like(Whh);dWhy=np.zeros_like(Why)
    dbh=np.zeros_like(bh);dby=np.zeros_like(by);dhnext=np.zeros((H,1))
    for t in reversed(range(len(inputs))):
        dy=ps[t].copy(); dy[targets[t]]-=1
        dWhy+=dy@hs[t].T; dby+=dy
        dh=Why.T@dy+dhnext; draw=(1-hs[t]**2)*dh
        dbh+=draw; dWxh+=draw@xs[t].T; dWhh+=draw@hs[t-1].T
        dhnext=Whh.T@draw
    grads=[dWxh,dWhh,dWhy,dbh,dby]
    return loss/len(inputs), grads, hs[len(inputs)-1]

def gnorm(grads): return float(np.sqrt(sum((g**2).sum() for g in grads)))

def train(clip=None, lr=0.1, iters=1500, seed=0):
    global rng; rng=np.random.default_rng(seed)
    params=init(); mem=[np.zeros_like(p) for p in params]
    p=0; hprev=np.zeros((H,1))
    losses=[]; norms=[]
    smooth=None
    for it in range(iters):
        if p+seq+1>=len(data): p=0; hprev=np.zeros((H,1))
        inputs=data[p:p+seq]; targets=data[p+1:p+seq+1]
        loss,grads,hprev=step(params,inputs,targets,hprev)
        raw=gnorm(grads)
        if clip is not None:
            if raw>clip:
                for g in grads: g*= clip/(raw+1e-9)
        # adagrad
        for i,(prm,g,m) in enumerate(zip(params,grads,mem)):
            m+=g*g; prm+=-lr*g/np.sqrt(m+1e-8)
        smooth=loss if smooth is None else 0.999*smooth+0.001*loss
        losses.append(smooth); norms.append(raw); p+=seq
    ppl=float(np.exp(losses[-1]))
    return losses,norms,ppl,params

# entrainement principal AVEC clipping
los_c, nrm_c, ppl_c, params = train(clip=5.0, lr=0.1, iters=1500, seed=1)
# sans clipping (instable, lr plus grand pour exhiber l'explosion)
los_n, nrm_n, ppl_n, _ = train(clip=None, lr=0.3, iters=1500, seed=1)

# perplexite courbe
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(np.exp(los_c),color="C0",lw=2)
ax[0].set_title(f"Perplexite (RNN char-level, avec clipping)\nfinale = {ppl_c:.2f}")
ax[0].set_xlabel("iteration");ax[0].set_ylabel("perplexite");ax[0].grid(alpha=.3)
ax[1].plot(los_c,label="loss lissee",color="C2",lw=2)
ax[1].set_title("Perte d'entrainement (cross-entropy)")
ax[1].set_xlabel("iteration");ax[1].set_ylabel("perte");ax[1].grid(alpha=.3);ax[1].legend()
fig.suptitle("Partie III - RNN simple entraine (BPTT manuel)",fontweight="bold")
fig.tight_layout();fig.savefig(f"{FIG}/p3_rnn_loss.png",dpi=130);plt.close(fig)

# effet du gradient clipping
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(nrm_n,color="C3",alpha=.7,label="sans clipping (lr=0.3)")
ax[0].plot(nrm_c,color="C0",alpha=.9,label="avec clipping (seuil=5)")
ax[0].axhline(5,ls="--",color="k",lw=1,label="seuil")
ax[0].set_title("Norme du gradient au cours du BPTT");ax[0].set_xlabel("iteration")
ax[0].set_ylabel("||grad||");ax[0].set_yscale("log");ax[0].legend();ax[0].grid(alpha=.3)
ax[1].plot(los_n,color="C3",label=f"sans clipping (ppl={ppl_n:.1f})",lw=2)
ax[1].plot(los_c,color="C0",label=f"avec clipping (ppl={ppl_c:.1f})",lw=2)
ax[1].set_title("Perte d'entrainement");ax[1].set_xlabel("iteration");ax[1].set_ylabel("perte")
ax[1].legend();ax[1].grid(alpha=.3)
fig.suptitle("Partie III - Effet du gradient clipping sur la stabilite",fontweight="bold")
fig.tight_layout();fig.savefig(f"{FIG}/p3_clipping.png",dpi=130);plt.close(fig)

# generation (echantillonnage) pour montrer apprentissage
def sample(params,seed_ix,n=120,temp=0.7):
    Wxh,Whh,Why,bh,by=params; h=np.zeros((H,1)); x=np.zeros((V,1)); x[seed_ix]=1; out=[]
    r=np.random.default_rng(7)
    for _ in range(n):
        h=np.tanh(Wxh@x+Whh@h+bh); p=softmax((Why@h+by)/temp).ravel()
        ix=r.choice(range(V),p=p); x=np.zeros((V,1)); x[ix]=1; out.append(itos[ix])
    return "".join(out)
gen=sample(params,stoi["t"])
res={"vocab_size":V,"hidden":H,"ppl_with_clip":round(ppl_c,2),
     "ppl_no_clip":round(ppl_n,2),"max_gradnorm_noclip":round(max(nrm_n),1),
     "max_gradnorm_clip":round(max(nrm_c),2),"sample_text":gen}
json.dump(res,open(f"{FIG}/../p3_results.json","w"),indent=2)
print("PART III:",json.dumps(res)[:400])
