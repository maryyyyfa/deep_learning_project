import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import json, os
FIG="/sessions/busy-wizardly-curie/mnt/deep_learning/Projet_DL_EMSI/figures"
os.makedirs(FIG,exist_ok=True)

# ---- 1. Correlation croisee 2D from-scratch ----
def cross_correlation2d(X,K,stride=1,padding=0):
    if padding>0:
        X=np.pad(X,padding,mode="constant")
    h,w=X.shape; kh,kw=K.shape
    oh=(h-kh)//stride+1; ow=(w-kw)//stride+1
    Y=np.zeros((oh,ow))
    for i in range(oh):
        for j in range(ow):
            r,c=i*stride,j*stride
            Y[i,j]=np.sum(X[r:r+kh,c:c+kw]*K)
    return Y
def max_pool2d(X,size=2,stride=2):
    h,w=X.shape; oh=(h-size)//stride+1; ow=(w-size)//stride+1
    Y=np.zeros((oh,ow))
    for i in range(oh):
        for j in range(ow):
            r,c=i*stride,j*stride; Y[i,j]=X[r:r+size,c:c+size].max()
    return Y
def avg_pool2d(X,size=2,stride=2):
    h,w=X.shape; oh=(h-size)//stride+1; ow=(w-size)//stride+1
    Y=np.zeros((oh,ow))
    for i in range(oh):
        for j in range(ow):
            r,c=i*stride,j*stride; Y[i,j]=X[r:r+size,c:c+size].mean()
    return Y

# Exemple numerique de cours (verifiable a la main)
Xex=np.array([[0,1,2],[3,4,5],[6,7,8]],float)
Kex=np.array([[0,1],[2,3]],float)
Yex=cross_correlation2d(Xex,Kex)
# resultats attendus: [[19,25],[37,43]]
demo={"input":Xex.tolist(),"kernel":Kex.tolist(),"cross_corr":Yex.tolist(),
      "maxpool_2x2":max_pool2d(Xex,2,1).tolist(),
      "avgpool_2x2":avg_pool2d(Xex,2,1).tolist()}

# ---- 2. Image "chiffre" synthetique 28x28 + feature maps reelles ----
def make_digit_seven(sz=28):
    img=np.zeros((sz,sz))
    img[4:6,5:22]=1.0                 # barre horizontale haute
    for k,col in enumerate(range(20,7,-1)):
        r=6+k
        if r<24: img[r,col-1:col+1]=1.0   # diagonale
    return img
img=make_digit_seven()
kernels={
 "Sobel vertical":np.array([[1,0,-1],[2,0,-2],[1,0,-1]],float),
 "Sobel horizontal":np.array([[1,2,1],[0,0,0],[-1,-2,-1]],float),
 "Laplacien":np.array([[0,-1,0],[-1,4,-1],[0,-1,0]],float),
 "Flou 3x3":np.ones((3,3))/9.0,
}
fmaps={name:cross_correlation2d(img,K,padding=1) for name,K in kernels.items()}

fig,axes=plt.subplots(1,5,figsize=(15,3.2))
axes[0].imshow(img,cmap="gray");axes[0].set_title("Entree 28x28");axes[0].axis("off")
for ax,(name,fm) in zip(axes[1:],fmaps.items()):
    ax.imshow(fm,cmap="gray");ax.set_title(name,fontsize=10);ax.axis("off")
fig.suptitle("Partie II - Cartes de caracteristiques (convolution from-scratch)",fontweight="bold")
fig.tight_layout();fig.savefig(f"{FIG}/p2_feature_maps.png",dpi=130);plt.close(fig)

# ---- 3. Demonstration pooling sur une feature map ----
fm=fmaps["Sobel vertical"]
mp=max_pool2d(np.abs(fm),2,2); ap=avg_pool2d(np.abs(fm),2,2)
fig,ax=plt.subplots(1,3,figsize=(11,3.4))
ax[0].imshow(np.abs(fm),cmap="magma");ax[0].set_title(f"|feature map| {fm.shape}");ax[0].axis("off")
ax[1].imshow(mp,cmap="magma");ax[1].set_title(f"max-pool 2x2 -> {mp.shape}");ax[1].axis("off")
ax[2].imshow(ap,cmap="magma");ax[2].set_title(f"avg-pool 2x2 -> {ap.shape}");ax[2].axis("off")
fig.suptitle("Partie II - Max-pooling vs Average-pooling (reduction spatiale)",fontweight="bold")
fig.tight_layout();fig.savefig(f"{FIG}/p2_pooling.png",dpi=130);plt.close(fig)

# ---- 4. Verification vs convolution "PyTorch-like" via formule output size ----
def conv_out(n,k,p,s): return (n+2*p-k)//s+1
sizes=[]
for (n,k,p,s) in [(28,5,0,1),(28,5,2,1),(28,3,1,1),(28,3,0,2),(14,2,0,2)]:
    sizes.append({"in":n,"k":k,"pad":p,"stride":s,"out":conv_out(n,k,p,s)})
demo["output_sizes"]=sizes
# coherence cross-corr vs numpy 'manual double-loop' deja teste; valeur attendue
demo["check_Yex_equals_expected"]= bool(np.allclose(Yex,[[19,25],[37,43]]))
json.dump(demo,open(f"{FIG}/../p2_demo.json","w"),indent=2)
print("PART II demo:",json.dumps(demo))
