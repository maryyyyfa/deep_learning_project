import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json, os
FIG = "/sessions/busy-wizardly-curie/mnt/deep_learning/Projet_DL_EMSI/figures"
os.makedirs(FIG, exist_ok=True)

def make_dataset(n=569, d=30, seed=42):
    r = np.random.default_rng(seed)
    n1 = n//2; n0 = n-n1
    A = r.normal(size=(d,d))*0.6
    mean1 = r.normal(0,1,size=d); mean0 = mean1 + r.normal(0,1.2,size=d)
    X1 = r.normal(size=(n1,d))@A + mean1
    X0 = r.normal(size=(n0,d))@A + mean0
    X = np.vstack([X0,X1]); y = np.hstack([np.zeros(n0),np.ones(n1)]).astype(int)
    X[:,0] += 0.8*np.sin(X[:,1])
    idx = r.permutation(n); return X[idx], y[idx]

X,y = make_dataset(); N,D = X.shape
def split(X,y,seed=0):
    r=np.random.default_rng(seed); idx=r.permutation(len(X))
    ntr,nva=int(0.6*len(X)),int(0.2*len(X))
    tr,va,te=idx[:ntr],idx[ntr:ntr+nva],idx[ntr+nva:]
    return (X[tr],y[tr]),(X[va],y[va]),(X[te],y[te])
(Xtr,ytr),(Xva,yva),(Xte,yte)=split(X,y)
mu,sd=Xtr.mean(0),Xtr.std(0)+1e-8
Xtr=(Xtr-mu)/sd; Xva=(Xva-mu)/sd; Xte=(Xte-mu)/sd

relu=lambda z:np.maximum(0,z); drelu=lambda z:(z>0).astype(z.dtype)
sigmoid=lambda z:1/(1+np.exp(-z))
def init_params(d,h1=32,h2=16,mode="xavier",seed=0):
    r=np.random.default_rng(seed); shapes=[(d,h1),(h1,h2),(h2,1)]; W=[];b=[]
    for fin,fout in shapes:
        if mode=="xavier":
            lim=np.sqrt(6/(fin+fout)); w=r.uniform(-lim,lim,size=(fin,fout))
        elif mode=="gaussian": w=r.normal(0,0.5,size=(fin,fout))
        elif mode=="constant": w=np.full((fin,fout),0.1)
        W.append(w); b.append(np.zeros((1,fout)))
    return W,b
def forward(X,W,b):
    z1=X@W[0]+b[0];a1=relu(z1);z2=a1@W[1]+b[1];a2=relu(z2);z3=a2@W[2]+b[2];p=sigmoid(z3)
    return p,(X,z1,a1,z2,a2,z3,p)
def bce(p,y):
    p=np.clip(p,1e-7,1-1e-7); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
def backward(cache,W,y):
    X,z1,a1,z2,a2,z3,p=cache; m=len(y); yv=y.reshape(-1,1)
    dz3=(p-yv)/m; dW2=a2.T@dz3; db2=dz3.sum(0,keepdims=True)
    da2=dz3@W[2].T; dz2=da2*drelu(z2); dW1=a1.T@dz2; db1=dz2.sum(0,keepdims=True)
    da1=dz2@W[1].T; dz1=da1*drelu(z1); dW0=X.T@dz1; db0=dz1.sum(0,keepdims=True)
    return [dW0,dW1,dW2],[db0,db1,db2]
def train_mlp(mode="xavier",lr=0.05,epochs=200,seed=0):
    W,b=init_params(D,mode=mode,seed=seed)
    h={"tr_loss":[],"va_loss":[],"tr_acc":[],"va_acc":[]}
    for ep in range(epochs):
        p,cache=forward(Xtr,W,b); dW,db=backward(cache,W,ytr)
        for i in range(3): W[i]-=lr*dW[i]; b[i]-=lr*db[i]
        ptr,_=forward(Xtr,W,b); pva,_=forward(Xva,W,b)
        h["tr_loss"].append(bce(ptr,ytr)); h["va_loss"].append(bce(pva,yva))
        h["tr_acc"].append(((ptr.ravel()>0.5)==ytr).mean())
        h["va_acc"].append(((pva.ravel()>0.5)==yva).mean())
    return W,b,h

W,b,hist=train_mlp("xavier",lr=0.08,epochs=250,seed=1)
pte,_=forward(Xte,W,b); pred=(pte.ravel()>0.5).astype(int)
TP=int(((pred==1)&(yte==1)).sum());TN=int(((pred==0)&(yte==0)).sum())
FP=int(((pred==1)&(yte==0)).sum());FN=int(((pred==0)&(yte==1)).sum())
acc=(TP+TN)/len(yte); prec=TP/(TP+FP+1e-9); rec=TP/(TP+FN+1e-9); f1=2*prec*rec/(prec+rec+1e-9)
metrics={"accuracy":round(acc,4),"precision":round(prec,4),"recall":round(rec,4),"f1":round(f1,4),
         "confusion":{"TP":TP,"TN":TN,"FP":FP,"FN":FN},"n_test":int(len(yte)),
         "final_train_acc":round(hist['tr_acc'][-1],4),"final_val_acc":round(hist['va_acc'][-1],4)}

ep=np.arange(1,len(hist["tr_loss"])+1)
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(ep,hist["tr_loss"],label="train",lw=2);ax[0].plot(ep,hist["va_loss"],label="validation",lw=2)
ax[0].set_title("Perte BCE");ax[0].set_xlabel("epoque");ax[0].set_ylabel("perte");ax[0].legend();ax[0].grid(alpha=.3)
ax[1].plot(ep,hist["tr_acc"],label="train",lw=2);ax[1].plot(ep,hist["va_acc"],label="validation",lw=2)
ax[1].set_title("Exactitude");ax[1].set_xlabel("epoque");ax[1].set_ylabel("accuracy");ax[1].legend();ax[1].grid(alpha=.3)
fig.suptitle("Partie I - MLP from-scratch (init Xavier)",fontweight="bold")
fig.tight_layout();fig.savefig(f"{FIG}/p1_mlp_curves.png",dpi=130);plt.close(fig)

cm=np.array([[TN,FP],[FN,TP]])
fig,ax=plt.subplots(figsize=(4.2,3.8));im=ax.imshow(cm,cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j,i,cm[i,j],ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black",fontsize=14,fontweight="bold")
ax.set_xticks([0,1]);ax.set_xticklabels(["benin (0)","malin (1)"])
ax.set_yticks([0,1]);ax.set_yticklabels(["benin (0)","malin (1)"])
ax.set_xlabel("prediction");ax.set_ylabel("verite");ax.set_title(f"Matrice de confusion (test)\nacc={acc:.3f}  F1={f1:.3f}")
fig.tight_layout();fig.savefig(f"{FIG}/p1_confusion.png",dpi=130);plt.close(fig)

fig,ax=plt.subplots(figsize=(7.5,4.3))
for mode,c in [("xavier","C0"),("gaussian","C1"),("constant","C3")]:
    _,_,h=train_mlp(mode,lr=0.08,epochs=250,seed=1)
    ax.plot(np.arange(1,len(h["va_loss"])+1),h["va_loss"],label=mode,lw=2,color=c)
ax.set_title("Effet de l'initialisation (perte validation)",fontweight="bold")
ax.set_xlabel("epoque");ax.set_ylabel("perte BCE val");ax.legend();ax.grid(alpha=.3)
fig.tight_layout();fig.savefig(f"{FIG}/p1_init_comparison.png",dpi=130);plt.close(fig)

json.dump(metrics,open(f"{FIG}/../p1_metrics.json","w"),indent=2)
print("PART I metrics:",json.dumps(metrics))
