"""HOG + LinearSVC, giới hạn ROI train để kiểm soát RAM; đánh giá toàn Validation."""
import argparse, collections, random
import numpy as np
import joblib, sklearn
from ma_nguon.du_lieu import ROOT,doc_json,doc_anh,duong_dan_anh,kiem_tra_manifest,ma_hash,luu_json
from ma_nguon.xu_ly_anh import cat_roi,tien_xu_ly,HOG
from ma_nguon.mo_hinh import fit_svm,du_doan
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

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--max-roi-train',type=int,default=24000); args=ap.parse_args()
    mf=ROOT/'du_lieu/pklot_10000/nhan.json'; out=ROOT/'mo_hinh/pklot_10000'
    if (out/'cau_hinh.json').exists(): raise ValueError('Mô hình 10k đã khóa; không ghi đè.')
    data=doc_json(mf); kiem_tra_manifest(data); train=[f for f in data['frames'] if f['split']=='train']; val=[f for f in data['frames'] if f['split']=='validation']
    if args.max_roi_train<100: raise ValueError('Cần ít nhất 100 ROI train.')
    pairs=choose_train(train,args.max_roi_train)
    X=np.empty((len(pairs),8100),dtype=np.float32); y=np.empty(len(pairs),dtype=np.int32)
    last=-1; a=None
    for k,(i,j) in enumerate(pairs):
        f=train[i]; s=f['slots'][j]
        if i!=last: a=doc_anh(duong_dan_anh(mf,f)); last=i
        X[k]=HOG.compute(tien_xu_ly(cat_roi(a,s['poly']),'gaussian')).ravel(); y[k]=s['y']
        if (k+1)%1000==0: print(f'HOG {k+1}/{len(pairs)}',flush=True)
    print('Huấn luyện LinearSVC C=0.01 ...',flush=True)
    estimator=fit_svm(X,y,.01); del X,y
    # C, tiền xử lý, threshold được chọn trước, không tối ưu trên Test.
    m=dict(kind='hog_svm',mode='gaussian',C=.01,threshold=0.,estimator=estimator,name='HOG SVM gaussian C=0.01 (PKLot 10k)')
    rows=[]; bycam=collections.defaultdict(list)
    for i,f in enumerate(val,1):
        a=doc_anh(duong_dan_anh(mf,f)); truth={s['id']:s['y'] for s in f['slots']}
        rr=[dict(frame=f['id'],y=truth[r['id']],pred=r['pred']) for r in du_doan(a,f['slots'],m)]
        rows.extend(rr); bycam[f['camera']].extend(rr)
        if i%100==0: print(f'Validation {i}/{len(val)}',flush=True)
    metrics=chi_so(rows); out.mkdir(parents=True,exist_ok=True)
    p=out/'hog_svm.joblib'; joblib.dump(m,p,compress=3)
    luu_json(out/'roi_train.json',[{'frame':train[i]['id'],'slot':train[i]['slots'][j]['id']} for i,j in pairs])
    luu_json(out/'validation_theo_camera.json',{c:chi_so(rr) for c,rr in bycam.items()})
    cfg=dict(version=1,dataset_kind=data['kind'],manifest_sha256=ma_hash(mf),sklearn_version=sklearn.__version__,main='hog_svm',models={'hog_svm':dict(name=m['name'],metrics=metrics,sha256=ma_hash(p))},n_train=len(train),n_validation=len(val),n_train_roi=len(pairs),n_train_frames_used=len({i for i,j in pairs}),train_roi_limit=args.max_roi_train)
    luu_json(out/'cau_hinh.json',cfg)
    print('Validation accuracy:',metrics['accuracy'],'(không phải Test)')

if __name__=='__main__': main()
