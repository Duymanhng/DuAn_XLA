"""Các mô hình nhẹ chạy CPU; chọn tham số bằng Validation, không dùng Test."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from .xu_ly_anh import cat_roi,dac_trung,dac_trung_hog

def fit_svm(x,y,c):
    m=make_pipeline(StandardScaler(),LinearSVC(C=c,class_weight='balanced',dual='auto',max_iter=5000,random_state=42)); m.fit(x,y); return m

def fit_svm_rbf(x,y,c=3.0,pca=256):
    """StandardScaler + PCA + SVC(kernel='rbf') tối ưu cho HOG đa góc trên CPU."""
    steps=[StandardScaler()]
    if pca: steps.append(PCA(n_components=pca,random_state=42))
    steps.append(SVC(kernel='rbf',C=c,gamma='scale',class_weight='balanced',cache_size=2000))
    m=make_pipeline(*steps); m.fit(x,y); return m

def scores(model,x,edge):
    return np.asarray(edge)*model.get('sign',1) if model['kind']=='opencv' else model['estimator'].decision_function(x)

def nguong(model,camera=None):
    """Ngưỡng quyết định: riêng theo camera nếu đã hiệu chỉnh trên Validation, ngược lại dùng ngưỡng chung."""
    return float(model.get('thr_cam',{}).get(camera,model['threshold']))

def du_doan(anh,slots,model,margin=0.,camera=None):
    if not slots: raise ValueError('Không có ô đỗ')
    if model['kind']=='opencv':
        X=[]; E=[]
        for s in slots:
            h,e=dac_trung(cat_roi(anh,s['poly']),model['mode']); X.append(h); E.append(e)
    else:
        X=[dac_trung_hog(anh,s['poly'],model) for s in slots]; E=None
    sc=scores(model,np.asarray(X),E); d=sc-nguong(model,camera); pred=np.where(d>=0,1,0); pred[np.abs(d)<margin]=-1
    return [dict(id=s['id'],poly=s['poly'],pred=int(p),score=float(v),distance=float(t)) for s,p,v,t in zip(slots,pred,sc,d)]
