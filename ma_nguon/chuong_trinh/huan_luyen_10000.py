"""HOG (HSV S+V, ROI 64×64, lề +15%) + PCA(256) + SVC(RBF, C=3.0); chọn ngưỡng trên Validation, không dùng Test."""
import argparse, collections, random
import numpy as np
import joblib, sklearn
from ma_nguon.du_lieu import ROOT,doc_json,doc_anh,duong_dan_anh,kiem_tra_manifest,ma_hash,luu_json
from ma_nguon.xu_ly_anh import dac_trung_hog
from ma_nguon.mo_hinh import fit_svm_rbf,du_doan
from ma_nguon.danh_gia import chi_so

def choose_train(frames,cap):
    rng=random.Random(42); groups=collections.defaultdict(list)
    for i,f in enumerate(frames):
        for j,s in enumerate(f['slots']):
            if s['y'] in (0,1): groups[(f['camera'],s['y'])].append((i,j))
    expected={(f['camera'],y) for f in frames for y in (0,1)}
    if set(groups)!=expected: raise ValueError('Mỗi camera Train cần đủ hai lớp.')
    keys=sorted(groups)
    for g in groups.values(): rng.shuffle(g)
    chosen=[]
    while keys and len(chosen)<cap:
        next_keys=[]
        for k in keys:
            if len(chosen)==cap: break
            chosen.append(groups[k].pop())
            if groups[k]: next_keys.append(k)
        keys=next_keys
    return sorted(chosen)

def chon_nguong(scores, ys):
    """Tìm ngưỡng tối ưu Macro F1 / Accuracy trên Validation."""
    sc=np.asarray(scores,np.float64); y=np.asarray(ys,np.int32)
    best_t,best_a=0.,-1.
    for t in np.linspace(-1.0,1.0,81):
        a=float(((sc>=t)==y).mean())
        if a>best_a or (a==best_a and abs(t)<abs(best_t)): best_a,best_t=a,float(t)
    return round(best_t,4)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--max-roi-train',type=int,default=24000)
    ap.add_argument('--overwrite',action='store_true')
    args=ap.parse_args()
    mf=ROOT/'du_lieu/pklot_10000/nhan.json'; out=ROOT/'mo_hinh/pklot_10000'
    if (out/'cau_hinh.json').exists() and not args.overwrite:
        raise ValueError('Mô hình 10k đã khóa; thêm --overwrite nếu muốn huấn luyện lại.')
    data=doc_json(mf); kiem_tra_manifest(data)
    train=[f for f in data['frames'] if f['split']=='train']
    val=[f for f in data['frames'] if f['split']=='validation']
    if args.max_roi_train<100: raise ValueError('Cần ít nhất 100 ROI train.')
    spec=dict(mode='hsv_sv',le=0.15,hog=dict(size=64,cell=8,nbins=9))
    pairs=choose_train(train,args.max_roi_train)
    X=np.empty((len(pairs),3528),dtype=np.float32); y=np.empty(len(pairs),dtype=np.int32)
    last=-1; a=None
    for k,(i,j) in enumerate(pairs):
        f=train[i]; s=f['slots'][j]
        if i!=last: a=doc_anh(duong_dan_anh(mf,f)); last=i
        X[k]=dac_trung_hog(a,s['poly'],spec); y[k]=s['y']
        if (k+1)%2000==0: print(f'HOG {k+1}/{len(pairs)}',flush=True)
    print('Huấn luyện StandardScaler + PCA(256) + SVC(RBF, C=3.0) ...',flush=True)
    estimator=fit_svm_rbf(X,y,c=3.0,pca=256); del X,y
    m=dict(kind='hog_svm',mode=spec['mode'],le=spec['le'],hog=spec['hog'],svm='rbf',pca=256,C=3.0,
           threshold=0.,thr_cam={},estimator=estimator,
           name='HOG(64,8,9) HSV(S,V) +15% • PCA(256) + SVC(RBF C=3.0)')
    # Thu điểm quyết định trên toàn bộ Validation để hiệu chỉnh ngưỡng (không dùng Test).
    val_raw=[]; bycam_sc=collections.defaultdict(lambda:([],[]))
    for i,f in enumerate(val,1):
        a=doc_anh(duong_dan_anh(mf,f)); truth={s['id']:s['y'] for s in f['slots']}
        preds=du_doan(a,f['slots'],m)
        for r in preds:
            yy=truth[r['id']]
            val_raw.append((f['id'],f['camera'],yy,r['score']))
            if yy in (0,1):
                bycam_sc[f['camera']][0].append(r['score']); bycam_sc[f['camera']][1].append(yy)
        if i%200==0: print(f'Validation {i}/{len(val)}',flush=True)
    all_sc=[v[3] for v in val_raw if v[2] in (0,1)]; all_y=[v[2] for v in val_raw if v[2] in (0,1)]
    m['threshold']=chon_nguong(all_sc,all_y)
    m['thr_cam']={c:chon_nguong(sc,yy) for c,(sc,yy) in sorted(bycam_sc.items())}
    print('Ngưỡng tối ưu (Validation): chung =',m['threshold'],'theo camera =',m['thr_cam'],flush=True)
    rows=[]; bycam=collections.defaultdict(list)
    for fid,cam,yy,sc in val_raw:
        pred=1 if sc>=m['thr_cam'].get(cam,m['threshold']) else 0
        row=dict(frame=fid,y=yy,pred=pred)
        rows.append(row); bycam[cam].append(row)
    metrics=chi_so(rows); out.mkdir(parents=True,exist_ok=True)
    p=out/'hog_svm.joblib'; joblib.dump(m,p,compress=3)
    luu_json(out/'roi_train.json',[{'frame':train[i]['id'],'slot':train[i]['slots'][j]['id']} for i,j in pairs])
    luu_json(out/'validation_theo_camera.json',{c:chi_so(rr) for c,rr in sorted(bycam.items())})
    cfg=dict(version=2,dataset_kind=data['kind'],manifest_sha256=ma_hash(mf),sklearn_version=sklearn.__version__,
             main='hog_svm',models={'hog_svm':dict(name=m['name'],metrics=metrics,sha256=ma_hash(p))},
             n_train=len(train),n_validation=len(val),n_train_roi=len(pairs),
             n_train_frames_used=len({i for i,j in pairs}),train_roi_limit=args.max_roi_train,
             threshold=m['threshold'],thr_cam=m['thr_cam'])
    luu_json(out/'cau_hinh.json',cfg)
    print(f"Validation accuracy: {metrics['accuracy']:.4f}, macro_f1: {metrics['macro_f1']:.4f}, mean_img_acc: {metrics['mean_img_acc']:.4f}")
    for c,rr in sorted(bycam.items()):
        mc=chi_so(rr); print(f"  {c}: acc={mc['accuracy']:.4f}, macro_f1={mc['macro_f1']:.4f}, mean_img_acc={mc['mean_img_acc']:.4f}")

if __name__=='__main__': main()
