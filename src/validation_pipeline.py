"""Deterministic validation workflow; never alters frozen historical inputs."""
from __future__ import annotations

import argparse, csv, hashlib, json, os, pickle, platform, sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "outputs" / ".matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler, normalize
from torchvision import transforms
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50

from validation_config import *


def is_image_filename(name): return not name.startswith(".") and Path(name).suffix.lower() in IMAGE_EXTENSIONS
def color_hist_dimension(): return 3 * 16 + 3 + 3
def color_moment_dimension(): return 3 * 3
def expected_hog_dimension(): return 8 * 8 * 8
def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def mkdir(path): Path(path).mkdir(parents=True, exist_ok=True); return Path(path)
def write_json(path, obj): Path(path).write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8")

def build_manifest():
    rows=[]; paths=sorted((p for p in DATA_DIR.iterdir() if p.is_file() and is_image_filename(p.name)),key=lambda p:p.name)
    if len(paths)!=240: raise RuntimeError(f"Exactly 240 valid image files required; found {len(paths)}")
    for i,p in enumerate(paths):
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                rows.append(dict(sample_index=i,filename=p.name,relative_path=str(p.relative_to(PROJECT_ROOT)),file_size=p.stat().st_size,width=im.width,height=im.height,image_format=im.format,SHA256=sha256(p)))
        except Exception as e: raise RuntimeError(f"Unreadable image {p.name}: {e}") from e
    return pd.DataFrame(rows)

def open_rgb(path, size):
    with Image.open(path) as im: return np.asarray(im.convert("RGB").resize(size))
def feat_hist(path):
    a=open_rgb(path,(256,256)); h=[np.histogram(a[:,:,i],bins=16,range=(0,256))[0]/(256*256) for i in range(3)]
    return np.concatenate(h+[a.mean((0,1)),a.std((0,1))]).astype(np.float64)
def feat_moments(path):
    a=open_rgb(path,(256,256)).astype(np.float32)/255.; out=[]
    for i in range(3):
        x=a[:,:,i]; m=x.mean(); s=x.std(); out += [m,s,np.mean((x-m)**3)/(s**3+1e-8)]
    return np.asarray(out,dtype=np.float64)
def feat_hog(path): return hog(rgb2gray(open_rgb(path,(128,128))),orientations=8,pixels_per_cell=(16,16),cells_per_block=(1,1),visualize=False)

def load_models():
    transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    m18=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1); m50=resnet50(weights=ResNet50_Weights.IMAGEN1K_V1) if False else resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    for m in (m18,m50): m.fc=torch.nn.Identity(); m.eval(); m.to("cpu")
    return m18,m50,transform
def feat_resnet(path, model, transform):
    with Image.open(path) as im: x=transform(im.convert("RGB")).unsqueeze(0)
    with torch.no_grad(): return model(x).squeeze(0).cpu().numpy()

def metrics(x, labels, model): return dict(Silhouette=float(silhouette_score(x,labels)),Calinski_Harabasz=float(calinski_harabasz_score(x,labels)),Davies_Bouldin=float(davies_bouldin_score(x,labels)),raw_SSE=float(model.inertia_))
def cluster(x,k=BASELINE_K,seed=RANDOM_STATE):
    m=KMeans(n_clusters=k,random_state=seed,n_init=N_INIT).fit(x); return m,m.labels_,metrics(x,m.labels_,m)
def processed_and_pca(raw,name):
    proc=normalize(raw,norm="l2") if name.startswith("ResNet") else StandardScaler().fit_transform(raw)
    p=PCA(n_components=.99,random_state=RANDOM_STATE); return proc,p.fit_transform(proc),p

def extract(manifest, limit=None):
    if limit: manifest=manifest.iloc[:limit].copy()
    models=load_models(); arrays={k:[] for k in REPRESENTATIONS}
    for _,r in manifest.iterrows():
        p=PROJECT_ROOT/r.relative_path
        arrays["Color_Hist"].append(feat_hist(p)); arrays["Color_Moments"].append(feat_moments(p)); arrays["HOG"].append(feat_hog(p))
        arrays["ResNet18"].append(feat_resnet(p,models[0],models[2])); arrays["ResNet50"].append(feat_resnet(p,models[1],models[2]))
    return {k:np.asarray(v) for k,v in arrays.items()}

def smoke():
    out=mkdir(OUTPUTS/"smoke_test"); man=build_manifest().iloc[:3]; raw=extract(man,3)
    for n,a in raw.items():
        if a.shape!=(3,RAW_DIMS[n]) or not np.isfinite(a).all(): raise RuntimeError(f"Smoke failure {n}: {a.shape}")
    man[["sample_index","filename"]].to_csv(out/"smoke_filenames.csv",index=False)
    pd.DataFrame([{"representation":n,"samples":len(a),"dimension":a.shape[1],"nan":np.isnan(a).sum(),"inf":np.isinf(a).sum()} for n,a in raw.items()]).to_csv(out/"smoke_feature_dimensions.csv",index=False)
    write_json(out/"effective_defaults.json",{"Pillow_resize_resample_default":str(Image.Image.resize.__defaults__),"skimage_hog_block_norm":"L2-Hys","device":"cpu","resnet_resize":"Resize((224,224))"})
    (out/"smoke_test_report.md").write_text("# Smoke test\n\nPASS: first three lexicographically sorted manifest images were readable; all five dimensions matched 54, 9, 512, 512, 2048; no NaN/Inf; CPU used.\n",encoding="utf-8")

def full():
    out=mkdir(OUTPUTS/"recovered_features"); base=mkdir(OUTPUTS/"recovered_baseline"); man=build_manifest(); man.to_csv(out/"image_manifest.csv",index=False); man[["sample_index","filename"]].to_csv(out/"filenames.csv",index=False)
    raw=extract(man); rows=[]; labels=[]; sizes=[]; centers=[]; pca_rows=[]
    for n,a in raw.items():
        if a.shape!=(240,RAW_DIMS[n]) or not np.isfinite(a).all(): raise RuntimeError(f"Feature validation failed {n}: {a.shape}")
        np.save(out/f"raw_{n}.npy",a); proc,pc,p=processed_and_pca(a,n); np.save(out/f"processed_{n}.npy",proc); np.save(out/f"pca_{n}.npy",pc)
        with open(out/f"pca_{n}.pkl","wb") as f: pickle.dump(p,f)
        if not n.startswith("ResNet"):
            scaler=StandardScaler().fit(a)
            with open(out/f"scaler_{n}.pkl","wb") as f: pickle.dump(scaler,f)
        pd.DataFrame({"component":np.arange(1,len(p.explained_variance_ratio_)+1),"explained_variance_ratio":p.explained_variance_ratio_,"cumulative_explained_variance":np.cumsum(p.explained_variance_ratio_)}).to_csv(out/f"pca_info_{n}.csv",index=False)
        model,lab,met=cluster(pc); rows.append({"representation":n,"N":240,"raw_dimension":a.shape[1],"PCA_dimension":pc.shape[1],"cumulative_variance":float(np.cumsum(p.explained_variance_ratio_)[-1]),**met})
        labels += [{"filename":fn,"representation":n,"label":int(x)} for fn,x in zip(man.filename,lab)]
        sizes += [{"representation":n,"cluster":int(c),"size":int((lab==c).sum())} for c in range(BASELINE_K)]
        centers += [{"representation":n,"cluster":int(c),"centre":json.dumps(model.cluster_centers_[c].tolist())} for c in range(BASELINE_K)]
        pca_rows += [{"representation":n,"component":i+1,"explained_variance_ratio":v,"cumulative_explained_variance":float(np.cumsum(p.explained_variance_ratio_)[i])} for i,v in enumerate(p.explained_variance_ratio_)]
    pd.DataFrame(rows).to_csv(base/"recovered_baseline_metrics.csv",index=False); pd.DataFrame(labels).to_csv(base/"recovered_baseline_labels.csv",index=False); pd.DataFrame(sizes).to_csv(base/"recovered_baseline_cluster_sizes.csv",index=False); pd.DataFrame(centers).to_csv(base/"recovered_baseline_centres.csv",index=False)
    write_json(base/"recovered_baseline_manifest.json",{"run_type":"primary recovered compatibility run","K":5,"random_state":1,"n_init":20,"device":"cpu","filenames_sha256":sha256(out/"filenames.csv")})
    write_json(out/"feature_metadata.json",{"raw_dimensions":RAW_DIMS,"hog_block_norm":"L2-Hys","normalisation":{"handcrafted":"StandardScaler","ResNet":"sample-wise L2"},"PCA":{"n_components":.99,"random_state":1}})

def stability_and_sensitivity():
    feat=OUTPUTS/"recovered_features"; man=pd.read_csv(feat/"image_manifest.csv"); sdir=mkdir(OUTPUTS/"seed_stability"); kdir=mkdir(OUTPUTS/"k_sensitivity"); runs=[]; labs=[]; aris=[]; ks=[]; klabs=[]
    for n in REPRESENTATIONS:
        x=np.load(feat/f"pca_{n}.npy"); all_labels={}
        for seed in SEEDS:
            m,l,mt=cluster(x,5,seed); all_labels[seed]=l; runs.append({"representation":n,"seed":seed,"K":5,"n_init":20,**mt,"cluster_sizes":json.dumps(Counter(map(int,l)))})
            labs += [{"representation":n,"seed":seed,"filename":f,"label":int(z)} for f,z in zip(man.filename,l)]
        for i,a in enumerate(SEEDS):
            for b in SEEDS[i+1:]: aris.append({"representation":n,"seed_a":a,"seed_b":b,"ARI":adjusted_rand_score(all_labels[a],all_labels[b])})
        for k in K_VALUES:
            m,l,mt=cluster(x,k,1); ks.append({"representation":n,"K":k,"random_state":1,"n_init":20,**mt,"cluster_sizes":json.dumps(Counter(map(int,l)))})
            klabs += [{"representation":n,"K":k,"filename":f,"label":int(z)} for f,z in zip(man.filename,l)]
    pd.DataFrame(runs).to_csv(sdir/"seed_stability_all_runs.csv",index=False); pd.DataFrame(labs).to_csv(sdir/"seed_cluster_labels.csv",index=False); adf=pd.DataFrame(aris); adf.to_csv(sdir/"seed_pairwise_ari.csv",index=False)
    summary=pd.DataFrame(runs).groupby("representation")[["Silhouette","Calinski_Harabasz","Davies_Bouldin","raw_SSE"]].agg(["mean","std","min","max"]); summary.columns=["_".join(x) for x in summary.columns]; summary=summary.reset_index().merge(adf.groupby("representation").ARI.agg(["mean","std","min","max"]).reset_index(),on="representation"); summary.to_csv(sdir/"seed_stability_summary.csv",index=False)
    pd.DataFrame(ks).to_csv(kdir/"k_sensitivity_all_results.csv",index=False); pd.DataFrame(klabs).to_csv(kdir/"k_sensitivity_cluster_labels.csv",index=False)
    kdf=pd.DataFrame(ks); rank=[]
    for k in K_VALUES:
        z=kdf[kdf.K==k]
        for metric,asc in [("Silhouette",False),("Calinski_Harabasz",False),("Davies_Bouldin",True),("raw_SSE",True)]:
            for r,(_,row) in enumerate(z.sort_values(metric,ascending=asc).iterrows(),1): rank.append({"K":k,"metric":metric,"rank":r,"representation":row.representation,"value":row[metric]})
    pd.DataFrame(rank).to_csv(kdir/"k_sensitivity_ranking.csv",index=False)
    for metric,file in [("Silhouette","silhouette_vs_K.png"),("Calinski_Harabasz","calinski_harabasz_vs_K.png"),("Davies_Bouldin","davies_bouldin_vs_K.png"),("raw_SSE","raw_SSE_vs_K.png")]:
        fig,ax=plt.subplots(); [ax.plot(g.K,g[metric],marker="o",label=n) for n,g in kdf.groupby("representation")]; ax.set(xlabel="K",ylabel=metric); ax.legend(fontsize=7); fig.savefig(kdir/file,dpi=180,bbox_inches="tight"); plt.close(fig)
    fig,ax=plt.subplots()
    for n,g in kdf.groupby("representation"):
        y=(g.raw_SSE-g.raw_SSE.min())/(g.raw_SSE.max()-g.raw_SSE.min()) if g.raw_SSE.max()!=g.raw_SSE.min() else g.raw_SSE*0
        ax.plot(g.K,y,marker="o",label=n)
    ax.set(xlabel="K",ylabel="within-representation normalised SSE"); ax.legend(fontsize=7); fig.savefig(kdir/"normalised_SSE_vs_K.png",dpi=180,bbox_inches="tight"); plt.close(fig)
    (sdir/"seed_stability_report.md").write_text("# Seed stability\n\nAll 20 seeds and 190 pairwise ARIs per representation are in the CSV outputs. ARI is label agreement, not accuracy.\n")
    (kdir/"k_sensitivity_report.md").write_text("# K sensitivity\n\nRaw SSE is preserved; normalised SSE is within-representation curve-shape only. PCA was not refitted.\n")

def main():
    p=argparse.ArgumentParser(); p.add_argument("stage",choices=["smoke","full","robustness"]); a=p.parse_args()
    {"smoke":smoke,"full":full,"robustness":stability_and_sensitivity}[a.stage]()
if __name__=="__main__": main()
