"""Giao diện tiếng Việt. Chỉ phân loại trạng thái ô, không nhận dạng biển số hay người."""
import json, time, io, zipfile
import cv2, numpy as np, pandas as pd, joblib, streamlit as st
from ma_nguon.du_lieu import ROOT,doc_json,doc_anh,duong_dan_anh,hop_le,ma_hash
from ma_nguon.xu_ly_anh import ve_ket_qua,cat_roi,tien_xu_ly
from ma_nguon.mo_hinh import du_doan
from ma_nguon.danh_gia import chi_so
from giao_dien import MAU,ap_dung_giao_dien,tieu_de,chu_giai,the_kpi,tieu_de_the,bieu_do_camera,bieu_do_trang_thai
from giao_dien_hang_loat import trang_hang_loat
from trang_bao_cao import gioi_thieu,minh_hoa,ket_qua_luu,huong_dan

st.set_page_config(page_title='Smart Parking | V1.1',page_icon='🅿️',layout='wide')
ap_dung_giao_dien()
tieu_de('Quản lý chỗ đỗ xe thông minh','Camera cố định • Thuật toán HOG + SVM • Giao diện Light & Clean',chu_giai())

def show(a,caption=''): st.image(cv2.cvtColor(a,cv2.COLOR_BGR2RGB),caption=caption,use_container_width=True)

@st.cache_resource
def load_model(path,signature): return joblib.load(path)

def doc_chi_so_camera(md,cfg):
    """Trả về (dict acc theo camera, DataFrame so sánh camera để vẽ biểu đồ)."""
    rows=[]; acc_cam={}
    p_test=md/'test_theo_camera.json'
    p_val=md/'validation_theo_camera.json'
    if p_test.is_file():
        tc=doc_json(p_test)
        for c,v in tc.items():
            if isinstance(v,dict) and 'accuracy' in v:
                acc_cam[c]=v['accuracy']
                rows.append({'Camera':c,'Phiên bản':'Test sau tối ưu','Accuracy (%)':round(v['accuracy']*100,2)})
            elif isinstance(v,dict) and 'sau' in v:
                acc_cam[c]=v['sau']
                rows.append({'Camera':c,'Phiên bản':'Trước tối ưu','Accuracy (%)':round(v['truoc']*100,2)})
                rows.append({'Camera':c,'Phiên bản':'Sau tối ưu','Accuracy (%)':round(v['sau']*100,2)})
    if p_val.is_file():
        vc=doc_json(p_val)
        for c,v in vc.items():
            if c not in acc_cam: acc_cam[c]=v['accuracy']
            if not rows:
                rows.append({'Camera':c,'Phiên bản':'Validation','Accuracy (%)':round(v['accuracy']*100,2)})
    if not rows and cfg and 'hog_svm' in cfg.get('models',{}):
        acc=cfg['models']['hog_svm']['metrics']['accuracy']
        acc_cam['UFPR04']=acc
        rows.append({'Camera':'UFPR04','Phiên bản':'Validation','Accuracy (%)':round(acc*100,2)})
    return acc_cam,pd.DataFrame(rows)

labels={'pklot_10000':'PKLot – 10.000 ảnh (đa góc)','pklot_1000':'PKLot – 1.000 ảnh (UFPR04)','mo_phong':'Mô phỏng – kiểm tra chức năng'}
if (ROOT/'du_lieu/pklot/nhan.json').is_file():
    labels['pklot']='PKLot – 190 ảnh (bản cũ)'
options=list(labels)
ready=[k for k in options if (ROOT/'du_lieu'/k/'nhan.json').is_file() and (ROOT/'mo_hinh'/k/'cau_hinh.json').is_file()]
kind=st.sidebar.radio('Bộ dữ liệu / mô hình',options,format_func=lambda k:labels[k],index=options.index(ready[0]) if ready else 0)
tasks=['Giới thiệu dự án','Phân tích một ảnh','Kiểm thử hàng loạt','Minh họa thuật toán']
if kind!='pklot_10000': tasks+=['Kết quả thực nghiệm đã lưu (1.000 ảnh)','Hướng dẫn sử dụng']
task=st.sidebar.radio('Chức năng',tasks)
mf=ROOT/'du_lieu'/kind/'nhan.json'; md=ROOT/'mo_hinh'/kind
if task=='Kết quả thực nghiệm đã lưu (1.000 ảnh)':
    ket_qua_luu(); st.stop()
if task=='Hướng dẫn sử dụng':
    huong_dan(); st.stop()
if kind=='mo_phong':
    st.warning('Chế độ mô phỏng: không dùng kết quả này làm độ chính xác trên ảnh thật.')
if task=='Giới thiệu dự án' and kind!='pklot_10000':
    gioi_thieu(); st.stop()
if task=='Giới thiệu dự án':
    st.subheader('PKLot đa góc (10.000 ảnh) – Tổng quan & So sánh góc quay')
    st.markdown('Mỗi ảnh dùng ROI và nhãn XML riêng theo từng camera (`PUCPR`, `UFPR04`, `UFPR05`). Phân loại hoàn toàn bằng **HOG + SVM** tối ưu.')
    cfg=doc_json(md/'cau_hinh.json') if (md/'cau_hinh.json').is_file() else None
    if mf.is_file():
        manifest=doc_json(mf)
        stats=pd.DataFrame([dict(Camera=f['camera'],Split=f['split'],ROI=len(f['slots'])) for f in manifest['frames']])
    else:
        stats=None; st.info('Mở BAT_DAU.bat, chọn 2 để nhập bộ 10.000 ảnh trước.')
    if cfg:
        if not mf.is_file() or cfg['manifest_sha256']!=ma_hash(mf): st.error('Manifest không khớp mô hình'); st.stop()
        met=cfg['models']['hog_svm']['metrics']
        mia=met.get('mean_img_acc',met['accuracy'])
        the_kpi([
            ('Ảnh toàn bãi', f"{len(stats):,}" if stats is not None else '—', f"Train {cfg['n_train']:,} • Val {cfg['n_validation']:,}", MAU['nhan']),
            ('Accuracy Validation', f"{met['accuracy']:.2%}", f"{cfg['n_train_roi']:,} ROI huấn luyện", MAU['trong']),
            ('Macro F1 Validation', f"{met['macro_f1']:.2%}", f"Precision {met['precision']:.2%} • Recall {met['recall']:.2%}", MAU['nhan']),
            ('Đúng TB theo ảnh', f"{mia:.2%}", f"MAE chỗ trống: {met['mae_free']:.3f} ô", MAU['chuarO']),
        ])
        st.caption(f"Mô hình hiện hành: **{cfg['models']['hog_svm']['name']}**")
        _,cam_df=doc_chi_so_camera(md,cfg)
        c1,c2=st.columns([1.2,1])
        with c1:
            tieu_de_the('So sánh độ chính xác theo góc quay camera')
            bieu_do_camera(cam_df)
        with c2:
            tieu_de_the('Bảng Validation theo camera')
            vc=pd.DataFrame(doc_json(md/'validation_theo_camera.json')).T
            cols_show=[c for c in ('accuracy','macro_f1','mean_img_acc','n_slots') if c in vc.columns]
            vshow=vc[cols_show].copy()
            for c in cols_show:
                if c!='n_slots': vshow[c]=vshow[c].map(lambda x:f'{x:.2%}')
            st.dataframe(vshow.rename(columns={'accuracy':'Accuracy','macro_f1':'Macro F1','mean_img_acc':'Đúng TB/ảnh','n_slots':'Số ROI'}),use_container_width=True)
    if stats is not None:
        with st.expander('Chi tiết phân bổ ảnh & ROI theo Camera / Split'):
            st.dataframe(stats.groupby(['Camera','Split']).ROI.agg(['size','sum']).rename(columns={'size':'Ảnh','sum':'ROI'}),use_container_width=True)
    st.info('Để chạy kiểm thử trực tiếp trên tập Test, chọn **Kiểm thử hàng loạt** ở thanh bên.')
    st.stop()
if not mf.is_file() or not (md/'cau_hinh.json').is_file():
    st.error('Thiếu dữ liệu hoặc mô hình tương ứng. Kiểm tra '+str(mf)+' và '+str(md))
    if kind=='pklot_10000': st.info('Mở BAT_DAU.bat: chọn 2 để nhập ảnh/XML, rồi chọn 3 để huấn luyện.')
    elif kind=='pklot_1000': st.info('Sao chép nguyên thư mục du_lieu/pklot_1000 từ bản cũ, rồi chọn 6 để kiểm tra.')
    st.stop()
try:
    data=doc_json(mf); cfg=doc_json(md/'cau_hinh.json')
    if cfg['manifest_sha256']!=ma_hash(mf): raise ValueError('Manifest không khớp mô hình đã khóa. Không tự huấn luyện hay ghi đè.')
    counts={sp:sum(f['split']==sp for f in data['frames']) for sp in ('train','validation','test')}
    st.sidebar.caption(f"Train {counts['train']} | Validation {counts['validation']} | Test {counts['test']}")
    if task=='Minh họa thuật toán':
        minh_hoa(mf,md,data,cfg,kind,load_model); st.stop()
    if task=='Kiểm thử hàng loạt':
        trang_hang_loat(mf,md,data,cfg,kind,load_model)
        st.stop()
    method='hog_svm'
    model_path=md/f'{method}.joblib'; sign=ma_hash(model_path)
    if sign!=cfg['models'][method]['sha256']: raise ValueError('Mô hình không khớp cấu hình đã khóa.')
    m=load_model(str(model_path),sign)
except Exception as e: st.error(str(e)); st.stop()

st.sidebar.caption(f'Cấu hình: {m["name"]}')
margin=st.sidebar.number_input('Biên không chắc chắn (0 = tắt)',min_value=0.,max_value=5.,value=0.,step=.01,help='Khoảng cách tới ngưỡng quyết định, không phải xác suất.')
source=st.radio('Nguồn ảnh',['Ảnh có sẵn trong dự án','Ảnh tải từ máy'],horizontal=True)
try:
    frames=data['frames']; f=None; cam_selected=None
    if source.startswith('Ảnh có'):
        c_sp,c_cm,c_im=st.columns([1,1,2])
        split=c_sp.selectbox('Tập ảnh',['train','validation','test'],index=2)
        fs=[r for r in frames if r['split']==split]
        cameras=sorted({r['camera'] for r in fs})
        if len(cameras)>1:
            cam_selected=c_cm.selectbox('Góc quay camera',cameras); fs=[r for r in fs if r['camera']==cam_selected]
        else:
            cam_selected=cameras[0] if cameras else None
            c_cm.text_input('Góc quay camera',value=cam_selected or '—',disabled=True)
        if not fs: st.info('Tập này chưa có ảnh.'); st.stop()
        f=fs[c_im.selectbox('Chọn ảnh',range(len(fs)),format_func=lambda i:f'{fs[i]["date"]} | {fs[i]["weather"]} | {fs[i]["id"]}')]
        a=doc_anh(duong_dan_anh(mf,f)); slots=f['slots']; layout=dict(width=f['width'],height=f['height'],camera=f['camera'],slots=[{k:s[k] for k in ('id','poly')} for s in slots])
    else:
        if kind=='mo_phong': st.warning('Mô hình mô phỏng chỉ thích hợp với ảnh hình học mô phỏng.')
        uploaded=st.file_uploader('Ảnh JPG/PNG/BMP',type=['jpg','jpeg','png','bmp']);
        if not uploaded: st.stop()
        a=cv2.imdecode(np.frombuffer(uploaded.getvalue(),np.uint8),cv2.IMREAD_COLOR)
        if a is None: raise ValueError('Ảnh không hợp lệ')
        h,w=a.shape[:2]; cameras=sorted({r['camera'] for r in frames}); cam_selected=st.selectbox('Camera của ảnh tải lên',cameras) if len(cameras)>1 else cameras[0]; refs=[r for r in frames if r['camera']==cam_selected]; ref=refs[st.selectbox('Chọn ảnh tham chiếu ROI',range(len(refs)),format_func=lambda i:f"{refs[i]['date']} | {refs[i]['id']}")]; template=dict(width=ref['width'],height=ref['height'],camera=ref['camera'],slots=[{k:s[k] for k in ('id','poly')} for s in ref['slots']])
        st.download_button('Tải sơ đồ JSON mẫu để chỉnh sửa',json.dumps(template,ensure_ascii=False,indent=2),'so_do_o_do.json','application/json')
        mode=st.radio('Sơ đồ ô đỗ',['Dùng sơ đồ camera mẫu','Nạp JSON riêng','Nhập tọa độ 4 góc'],horizontal=True)
        if mode=='Dùng sơ đồ camera mẫu': layout=template; show(doc_anh(duong_dan_anh(mf,ref)),'Ảnh tham chiếu góc camera')
        elif mode=='Nạp JSON riêng':
            j=st.file_uploader('Sơ đồ JSON',type=['json']);
            if not j: st.stop()
            layout=json.loads(j.getvalue().decode('utf-8-sig'))
        else:
            st.caption('Mỗi dòng: ID,x1,y1,x2,y2,x3,y3,x4,y4. Tọa độ pixel từ góc trên trái. Ví dụ: A01,10,20,100,20,100,150,10,150')
            text=st.text_area('Các ô đỗ'); slots=[]
            for line in text.splitlines():
                if not line.strip(): continue
                v=line.split(',');
                if len(v)!=9: raise ValueError('Mỗi dòng cần ID và 8 tọa độ')
                pts=list(map(float,v[1:])); slots.append(dict(id=v[0].strip(),poly=[pts[i:i+2] for i in range(0,8,2)]))
            if not slots: st.stop()
            layout=dict(width=w,height=h,camera='tu_khai_bao',slots=slots)
        if (layout['height'],layout['width'])!=(h,w): raise ValueError('Kích thước ảnh khác sơ đồ. Không tự co giãn ROI vì có thể sai góc camera.')
        slots=layout['slots'];
        if not slots or len({s['id'] for s in slots})!=len(slots) or any(not hop_le(s['poly'],w,h) for s in slots): raise ValueError('Sơ đồ có ROI không hợp lệ hoặc ID trùng')
        st.warning('Chỉ sử dụng nếu camera và sơ đồ khớp. Camera mới cần kiểm thử riêng.')
        if not st.checkbox('Tôi đã kiểm tra ảnh đúng sơ đồ và góc camera'): st.stop()

    c_btn,c_dl=st.columns([1.2,1])
    run_now=c_btn.button('Phân tích bãi đỗ',type='primary',use_container_width=True)
    c_dl.download_button('Lưu sơ đồ hiện tại (JSON)',json.dumps(layout,ensure_ascii=False,indent=2),'so_do_o_do.json','application/json',use_container_width=True)
    if run_now:
        with st.spinner('Đang phân tích từng ô đỗ...'):
            t=time.perf_counter(); rr=du_doan(a,slots,m,margin,camera=cam_selected); ms=(time.perf_counter()-t)*1000
        st.session_state['parking_result']=(rr,ms,method,kind,margin,hash(a.tobytes()),sign,json.dumps(layout,sort_keys=True))

    res=st.session_state.get('parking_result')
    has_res=bool(res and res[2:]==(method,kind,margin,hash(a.tobytes()),sign,json.dumps(layout,sort_keys=True)))
    acc_cam,cam_df=doc_chi_so_camera(md,cfg)

    if has_res:
        rr,ms=res[:2]; cnt={k:sum(x['pred']==k for x in rr) for k in (-1,0,1)}; out=ve_ket_qua(a,rr)
        cam_acc=acc_cam.get(cam_selected,cfg['models']['hog_svm']['metrics']['accuracy'])
        cam_sub=f'Góc quay {cam_selected}' if cam_selected else 'Toàn bộ mô hình'
        if f is not None:
            gt={s['id']:s['y'] for s in slots}; met_img=chi_so([dict(x,frame=f['id'],y=gt[x['id']]) for x in rr]) if any(v in (0,1) for v in gt.values()) else None
            if met_img: cam_sub+=f' • Ảnh này: {met_img["accuracy"]:.1%}'
        kpis=[
            ('Tổng số ô', len(rr), f'Xử lý {ms:.1f} ms', MAU['nhan']),
            ('Còn trống', cnt[0], f'{cnt[0]/len(rr):.1%} tổng bãi', MAU['trong']),
            ('Đã có xe', cnt[1], f'{cnt[1]/len(rr):.1%} tổng bãi', MAU['coxe']),
            (f'Độ chính xác ({cam_selected or "chung"})', f'{cam_acc:.2%}', cam_sub, MAU['nhan']),
        ]
        if cnt[-1]>0 or margin>0:
            kpis.insert(3,('Chưa chắc chắn', cnt[-1], f'Biên = {margin:.2f}', MAU['chuarO']))
        the_kpi(kpis)

        c1,c2=st.columns(2)
        with c1:
            tieu_de_the('Ảnh gốc')
            show(a,f'{f["date"]} • {f["camera"]} • {f["weather"]}' if f else 'Ảnh đầu vào')
        with c2:
            tieu_de_the('Ảnh kết quả phân loại')
            show(out,'Xanh lá: Trống • Đỏ: Có xe • Vàng: Chưa chắc chắn')

        ch1,ch2=st.columns([1,1.3])
        with ch1:
            tieu_de_the('Phân bố trạng thái ô đỗ')
            bieu_do_trang_thai(cnt)
        with ch2:
            tieu_de_the('So sánh độ chính xác giữa các góc quay camera')
            bieu_do_camera(cam_df,camera_chon=cam_selected)

        df=pd.DataFrame([{'ID':r['id'],'Trạng thái':{0:'Trống',1:'Có xe',-1:'Chưa chắc chắn'}[r['pred']],'Điểm quyết định':round(r['score'],4),'Khoảng cách tới ngưỡng':round(r['distance'],4)} for r in rr])
        with st.expander('Bảng chi tiết từng ô đỗ',expanded=False):
            st.dataframe(df,use_container_width=True,hide_index=True)
        with st.expander('Xem ROI và ảnh tiền xử lý'):
            hp=m.get('hog',{}); sz=hp.get('size',128); le=m.get('le',0.)
            i=st.selectbox('Ô cần xem',range(len(slots)),format_func=lambda i:slots[i]['id']); roi=cat_roi(a,slots[i]['poly'],le=le,size=sz); cols=st.columns(2)
            with cols[0]: show(roi,f'ROI chuẩn hóa {sz} × {sz}')
            with cols[1]: st.image(tien_xu_ly(roi,m['mode']),caption=f'Kênh tiền xử lý ({m["mode"]})')
        csv=df.to_csv(index=False).encode('utf-8-sig'); png=cv2.imencode('.png',out)[1].tobytes(); buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z: z.writestr('ket_qua.png',png); z.writestr('thong_ke.csv',csv); z.writestr('so_do.json',json.dumps(layout,ensure_ascii=False)); z.writestr('thong_tin.json',json.dumps(dict(dataset=kind,method=m['name'],margin=margin,ms=ms)))
        c1,c2,c3=st.columns(3); c1.download_button('Tải ảnh PNG',png,'ket_qua.png','image/png',use_container_width=True); c2.download_button('Tải CSV',csv,'thong_ke.csv','text/csv',use_container_width=True); c3.download_button('Tải ZIP kết quả',buf.getvalue(),'ket_qua.zip','application/zip',use_container_width=True)
    else:
        preview=ve_ket_qua(a,[dict(id=s['id'],poly=s['poly'],pred=-1) for s in slots]); c1,c2=st.columns(2)
        with c1:
            tieu_de_the('Ảnh gốc')
            show(a,'Ảnh đầu vào')
        with c2:
            tieu_de_the('Sơ đồ ô đỗ (chưa phân loại)')
            show(preview,'Nhấn "Phân tích bãi đỗ" để nhận diện')
except Exception as e: st.error(f'Không xử lý được: {e}')
