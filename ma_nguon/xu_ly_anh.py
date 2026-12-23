"""ROI, hiệu chỉnh hình học, lọc, HOG và thống kê đặc trưng."""
from functools import lru_cache
import cv2
import numpy as np
from .du_lieu import hop_le

HOG=cv2.HOGDescriptor((128,128),(16,16),(8,8),(8,8),9)
CHE_DO=('goc','gaussian','clahe','clahe_gauss','eq','hsv_v','hsv_sv','ycrcb','lab')

@lru_cache(maxsize=16)
def tao_hog(size=128,cell=8,nbins=9):
    """HOG chuẩn hóa khối L2-Hys (mặc định OpenCV), block = 2×2 cell, bước trượt = 1 cell."""
    return cv2.HOGDescriptor((size,size),(2*cell,2*cell),(cell,cell),(cell,cell),nbins)

def cat_roi(anh,poly,le=0.,size=128):
    """le: mở rộng ROI quanh tâm (0.1 = thêm 10% mỗi chiều); size: cạnh ảnh ROI sau warp."""
    h,w=anh.shape[:2]
    if not hop_le(poly,w,h): raise ValueError('ROI ngoài ảnh hoặc quá nhỏ')
    pts=cv2.convexHull(np.asarray(poly,np.float32)).reshape(-1,2)
    if len(pts)!=4: pts=cv2.boxPoints(cv2.minAreaRect(pts))
    # Sắp xếp tuần hoàn; bắt đầu tại góc gần trên trái; chiều rộng cạnh đầu.
    c=pts.mean(0); pts=pts[np.argsort(np.arctan2(pts[:,1]-c[1],pts[:,0]-c[0]))]
    pts=np.roll(pts,-int(np.argmin(pts.sum(1))),axis=0)
    # Chuẩn hóa hướng cạnh dài theo chiều dọc, giảm khác biệt góc nhìn.
    if np.linalg.norm(pts[1]-pts[0])>np.linalg.norm(pts[2]-pts[1]): pts=np.roll(pts,-1,axis=0)
    if le: pts=c+(pts-c)*(1.+le)
    z=size-1; dst=np.float32([[0,0],[z,0],[z,z],[0,z]])
    return cv2.warpPerspective(anh,cv2.getPerspectiveTransform(pts.astype(np.float32),dst),(size,size),borderMode=cv2.BORDER_REPLICATE)

def kenh_anh(roi,mode='goc'):
    """Trả về danh sách kênh xám đã tiền xử lý để tính HOG."""
    if mode=='ycrcb': return list(cv2.split(cv2.cvtColor(roi,cv2.COLOR_BGR2YCrCb)))
    if mode=='lab': return list(cv2.split(cv2.cvtColor(roi,cv2.COLOR_BGR2LAB)))
    if mode=='hsv_v': return [cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)[...,2]]
    if mode=='hsv_sv': h=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV); return [h[...,1],h[...,2]]
    g=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    if mode in ('clahe','clahe_gauss'): g=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(g)
    if mode in ('gaussian','clahe_gauss'): g=cv2.GaussianBlur(g,(3,3),0)
    if mode=='eq': g=cv2.equalizeHist(g)
    if mode not in CHE_DO: raise ValueError('Phương pháp không hợp lệ')
    return [g]

def tien_xu_ly(roi,mode='goc'):
    return kenh_anh(roi,mode)[0]

def dac_trung_hog(anh,poly,model):
    """Đặc trưng HOG theo cấu hình lưu trong mô hình (mô hình cũ không có 'hog' → 128/8/9)."""
    p=model.get('hog',{}); size=p.get('size',128)
    roi=cat_roi(anh,poly,le=model.get('le',0.),size=size)
    hog=tao_hog(size,p.get('cell',8),p.get('nbins',9))
    return np.concatenate([hog.compute(c).ravel() for c in kenh_anh(roi,model['mode'])]).astype(np.float32)

def dac_trung(roi,mode='goc'):
    g=tien_xu_ly(roi,mode)
    hog=HOG.compute(cv2.resize(g,(128,128)) if g.shape[:2]!=(128,128) else g).ravel()
    # OpenCV thuần: bỏ rìa dễ chứa vạch kẻ; mật độ biên + độ biến thiên cường độ.
    mid=cv2.GaussianBlur(g[12:-12,12:-12],(3,3),0)
    edge=cv2.Canny(mid,50,150); edge=cv2.morphologyEx(edge,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    score=float(np.mean(edge>0)+np.std(mid)/255.)
    return hog.astype(np.float32),score

def ve_ket_qua(anh, rows):
    colors={0:(74,163,22),1:(38,38,220),-1:(6,119,217)}; out=anh.copy(); layer=anh.copy()
    for r in rows: cv2.fillPoly(layer,[np.rint(r['poly']).astype(np.int32)],colors[r['pred']])
    out=cv2.addWeighted(layer,.22,out,.78,0)
    for r in rows:
        p=np.rint(r['poly']).astype(np.int32); color=colors[r['pred']]; cv2.polylines(out,[p],True,color,2,cv2.LINE_AA)
        x,y=p.mean(axis=0).astype(int); text=str(r['id']); cv2.putText(out,text,(max(0,x-10),max(12,y)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA); cv2.putText(out,text,(max(0,x-10),max(12,y)),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
    return out
