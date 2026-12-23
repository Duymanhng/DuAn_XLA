"""Các trang trình bày V1.0; không sửa dữ liệu, tham số hay mô hình."""
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from ma_nguon.du_lieu import ROOT,doc_json,doc_anh,duong_dan_anh,ma_hash
from ma_nguon.xu_ly_anh import cat_roi,tien_xu_ly,dac_trung,dac_trung_hog,ve_ket_qua
from ma_nguon.mo_hinh import du_doan
from giao_dien import MAU,the_kpi

ARCHIVE=ROOT/'ket_qua/pklot_test_20261204_001631_248119'
HINH=ROOT/'tai_lieu/hinh'
NAMES={'hog_svm':'HOG + SVM'}


def gioi_thieu():
    st.header('Smart Parking | Kết quả tham chiếu bộ 1.000 ảnh')
    st.caption('Dự án cuối kỳ môn Xử lí ảnh số – quản lý chỗ đỗ xe từ camera cố định')
    st.markdown('**Mục tiêu:** phân loại từng ô đỗ đã định nghĩa thành trống, có xe hoặc chưa xác định; thống kê mức sử dụng bãi, kiểm thử và xuất kết quả. Không nhận diện biển số, không đếm xe ngoài ROI (vùng quan tâm).')
    the_kpi([
        ('Ảnh PKLot', '1.000', 'UFPR04 • 28 ô/ảnh', MAU['nhan']),
        ('Accuracy (toàn bộ ô)', '99,16%', '5.531/5.578 ô đúng', MAU['trong']),
        ('Đúng TB theo ảnh', '99,15%', 'Trung bình 200 ảnh Test', MAU['nhan']),
        ('MAE chỗ trống', '0,190 ô', 'Sai số đếm trung bình', MAU['chuarO']),
    ])
    st.caption('Kết quả lưu từ Test (kiểm thử) 200 ảnh UFPR04. Không phải kết quả chạy mới.')
    if (HINH/'actual.jpg').is_file(): st.image(str(HINH/'actual.jpg'),caption='Ảnh kết quả PKLot trong báo cáo đã lưu.',use_container_width=True)
    st.subheader('Quy trình xử lý')
    st.markdown('Ảnh + sơ đồ ROI → Cắt ROI, chỉnh phối cảnh → Ảnh xám và tiền xử lý → HOG → SVM → Trống / Có xe / Chưa xác định → Vẽ ROI, thống kê, xuất kết quả.')
    st.markdown('600 Train (huấn luyện) → 200 Validation (hiệu chỉnh) → 200 Test (kiểm thử). Tách theo ngày chụp. Cấu hình chính: Gaussian 3 × 3, HOG (biểu đồ phân bố hướng gradient), Linear SVM (máy vector hỗ trợ tuyến tính), C = 0.01.')
    st.info('Chọn chức năng bên trái để minh họa từng bước, xem kết quả lưu, hoặc thực hiện nhận diện trực tiếp.')


def minh_hoa(mf,md,data,cfg,kind,load_model):
    st.header('Minh họa thuật toán trên từng ô đỗ')
    if kind=='mo_phong': st.warning('Dữ liệu mô phỏng, không đại diện cho độ chính xác trên ảnh thật.')
    split=st.selectbox('Tập ảnh minh họa',['test','validation','train'],format_func=lambda x:{'test':'Test (kiểm thử)','validation':'Validation (hiệu chỉnh)','train':'Train (huấn luyện)'}[x])
    fs=[f for f in data['frames'] if f['split']==split]
    cameras=sorted({f['camera'] for f in fs})
    if len(cameras)>1:
        cam=st.selectbox('Camera minh họa',cameras)
        fs=[f for f in fs if f['camera']==cam]
    if not fs: st.info('Tập này chưa có ảnh.'); return
    f=fs[st.selectbox('Chọn ảnh',range(len(fs)),format_func=lambda i:f"{fs[i]['date']} | {fs[i]['id']}")]
    a=doc_anh(duong_dan_anh(mf,f))
    if a.shape[:2]!=(f['height'],f['width']): raise ValueError('Kích thước ảnh không khớp sơ đồ.')
    s=f['slots'][st.selectbox('Chọn ROI (ô đỗ)',range(len(f['slots'])),format_func=lambda i:str(f['slots'][i]['id']))]
    mkey='hog_svm'; p=md/f'{mkey}.joblib'; h=ma_hash(p)
    if h!=cfg['models'][mkey]['sha256']: raise ValueError('Mô hình không khớp SHA-256.')
    m=load_model(str(p),h)
    st.subheader('1. ROI (vùng quan tâm) và chỉnh phối cảnh')
    marked=ve_ket_qua(a,[dict(id=s['id'],poly=s['poly'],pred=-1)])
    hp=m.get('hog',{}); sz=hp.get('size',128); le=m.get('le',0.)
    roi=cat_roi(a,s['poly'],le=le,size=sz); c1,c2=st.columns([2,1]); c1.image(cv2.cvtColor(marked,cv2.COLOR_BGR2RGB),caption='Vị trí ROI đang xem (vàng chỉ để chọn vùng)',use_container_width=True); c2.image(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB),caption=f'ROI {sz} × {sz} pixel (lề +{int(le*100)}%)',use_container_width=True)
    st.code(f'roi = cat_roi(a, s["poly"], le={le}, size={sz})  # warpPerspective: biến đổi phối cảnh',language='python')
    st.subheader('2. Preprocessing (tiền xử lý)')
    gray=tien_xu_ly(roi,'goc'); clahe=tien_xu_ly(roi,'clahe'); gauss=tien_xu_ly(roi,'gaussian')
    for c,im,l in zip(st.columns(3),[gray,clahe,gauss],['Ảnh xám','CLAHE (cân bằng histogram cục bộ giới hạn tương phản)','Gaussian (lọc làm trơn)']): c.image(im,caption=l,use_container_width=True)
    st.caption(f"Mô hình đang dùng mode = {m['mode']}; ba ảnh trên chỉ để so sánh. Không tự đổi tiền xử lý đã khóa.")
    fig,ax=plt.subplots(figsize=(8,2.6));
    for im,l in [(gray,'Ảnh xám'),(clahe,'CLAHE'),(gauss,'Gaussian')]: ax.plot(np.bincount(im.ravel(),minlength=256),label=l)
    ax.set(xlabel='Mức xám',ylabel='Số pixel',xlim=(0,255)); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.subheader('3. HOG (biểu đồ phân bố hướng gradient)')
    g=tien_xu_ly(roi,m['mode']); hog=dac_trung_hog(a,s['poly'],m)
    gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=1); gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=1); mag=cv2.magnitude(gx,gy)
    c1,c2=st.columns(2); c1.image(cv2.normalize(mag,None,0,255,cv2.NORM_MINMAX).astype(np.uint8),caption='Minh họa độ lớn gradient, không phải vector HOG',use_container_width=True)
    with c2:
        fig,ax=plt.subplots(figsize=(5,2.5)); ax.bar(np.arange(36),hog[:36],color=MAU['nhan']); ax.set(xlabel='Chỉ số phần tử',ylabel='Giá trị',title='36 phần tử đầu của HOG thật'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    cell=hp.get('cell',8); nbins=hp.get('nbins',9)
    st.code(f'HOG = cv2.HOGDescriptor(({sz},{sz}),({2*cell},{2*cell}),({cell},{cell}),({cell},{cell}),{nbins})\nhog = dac_trung_hog(a, poly, model)',language='python'); st.write(f'Vector có {hog.size:,} phần tử (mode = {m["mode"]}).')
    st.subheader('4. Classification (phân loại)')
    r=du_doan(a,[s],m,margin=0.,camera=f.get('camera'))[0]; truth={0:'Trống',1:'Có xe',None:'Không có nhãn'}; state={0:'Trống',1:'Có xe',-1:'Chưa xác định'}
    for c,l,v in zip(st.columns(3),['Dự đoán','Nhãn chuẩn','Khoảng cách tới ngưỡng'],[state[r['pred']],truth.get(s.get('y'),'Không có nhãn'),f"{r['distance']:.4f}"]): c.metric(l,v)
    st.code('distance = score - threshold\npred = 1 if distance >= 0 else 0',language='python'); st.caption('SVM sử dụng decision_function (hàm quyết định). Điểm quyết định không phải xác suất. Nhãn chuẩn chỉ dùng để đối chiếu sau dự đoán.')


def ket_qua_luu():
    st.header('Kết quả thực nghiệm đã lưu – PKLot 1.000 ảnh')
    st.info('Đây là kết quả Test (kiểm thử) đã lưu từ lần chạy 200 ảnh, không phải một lần chạy mới.')
    raw=doc_json(ARCHIVE/'tong_hop.json'); df=pd.DataFrame(raw['results']).set_index('method'); m=df.loc['hog_svm']
    ct=pd.read_csv(ARCHIVE/'chi_tiet.csv',encoding='utf-8-sig'); ct=ct[(ct['method']=='hog_svm')&ct['y'].isin([0,1])]
    mean_img_acc=float(ct.groupby('frame').apply(lambda g:(g['y']==g['pred']).mean(),include_groups=False).mean())
    the_kpi([
        ('Accuracy (toàn bộ ô)', f'{m.accuracy:.2%}', '5.531/5.578 ô đúng', MAU['nhan']),
        ('Macro F1', f'{m.macro_f1:.2%}', f'Precision {m.precision:.2%} • Recall {m.recall:.2%}', MAU['trong']),
        ('Đúng TB theo ảnh', f'{mean_img_acc:.2%}', 'Trung bình 200 ảnh Test', MAU['nhan']),
        ('MAE chỗ trống', f'{m.mae_free:.3f} ô', 'Sai số đếm trung bình', MAU['chuarO']),
    ])
    st.caption('5.531/5.578 ô đúng; 47 ô sai; 22 ô không có nhãn xác định.')
    df.loc['hog_svm','mean_img_acc']=mean_img_acc
    fields={'accuracy':'Accuracy','precision':'Precision','recall':'Recall có xe','recall_trong':'Recall ô trống','f1':'F1','macro_f1':'Macro F1','mean_img_acc':'Đúng TB theo ảnh','exact_count':'Đếm đúng'}
    tab=df.loc[['hog_svm'],list(fields)].rename(columns=fields).rename(index=NAMES); st.dataframe(tab.map(lambda x:f'{x:.2%}'),use_container_width=True)
    fig,ax=plt.subplots(figsize=(10,4))
    fig.patch.set_facecolor('#FFFFFF'); ax.set_facecolor('#FFFFFF')
    (tab.T*100).plot.bar(ax=ax,rot=18,legend=False,color=MAU['nhan'])
    ax.set_ylim(0,105); ax.set_ylabel('Tỷ lệ (%)'); ax.set_title('HOG + SVM – Test (1.000 ảnh)'); ax.grid(axis='y',alpha=.3,color='#CBD5E1'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    st.subheader('Confusion Matrix (ma trận nhầm lẫn) – HOG + SVM')
    st.dataframe(pd.DataFrame([[int(m.tn),int(m.fp)],[int(m.fn),int(m.tp)]],index=['Thực tế trống','Thực tế có xe'],columns=['Dự đoán trống','Dự đoán có xe']))
    st.write('32 ô có xe bị báo trống; 15 ô trống bị báo có xe. Giới hạn: chỉ 28 ROI đã khai báo của camera UFPR04; không suy rộng sang mọi bãi đỗ.')
    imgs=sorted((ARCHIVE/'anh_doi_chieu').glob('hog_svm*.jpg'))
    if imgs:
        p=st.selectbox('Ảnh đối chiếu đã lưu',imgs,format_func=lambda x:x.name); st.image(str(p),caption='Ảnh đối chiếu nhãn chuẩn và dự đoán đã lưu',use_container_width=True)
    for name in ['tong_hop.csv','chi_tiet.csv','cau_hinh_da_dung.json']:
        p=ARCHIVE/name
        if name.endswith('.csv'):
            source=pd.read_csv(p,encoding='utf-8-sig')
            payload=source.loc[source['method']=='hog_svm'].to_csv(index=False).encode('utf-8-sig')
        else:
            config=doc_json(p)
            config=dict(config,models={'hog_svm':config['models']['hog_svm']})
            payload=json.dumps(config,ensure_ascii=False,indent=2).encode('utf-8')
        st.download_button(f'Tải {name}',payload,name,key='archive_'+name)


def huong_dan():
    st.header('Hướng dẫn sử dụng và bàn giao')
    st.markdown('''**Windows / Python 3.11 (64-bit), không cần GPU**\n\n1. Giải nén gói V1.1, mở `BAT_DAU.bat`, chọn 1 để cài đặt.\n2. Chọn 7 trong menu để kiểm tra cơ bản.\n3. Đặt đúng thư mục dữ liệu gốc tại `du_lieu/pklot_1000`, chọn 6 trong menu để kiểm tra dữ liệu.\n4. Chọn 4 để mở Streamlit; mở http://127.0.0.1:8503.\n5. Chọn PKLot – 1.000 ảnh → Kiểm thử hàng loạt → Test → toàn bộ 200 ảnh → HOG + SVM.\n\nNếu chưa có dữ liệu thật, dùng chế độ mô phỏng hoặc trang kết quả lưu; không báo cáo số liệu mô phỏng như thực nghiệm PKLot. Không sửa hash (mã băm), không huấn luyện lại để chạy bản đã khóa.\n\nTệp báo cáo Word nằm trong `tai_lieu`, notebook bảo vệ trong `tai_lieu/google_colab`. Xem README.md ở thư mục gốc.''')
    st.caption('Nguồn dữ liệu: PKLot, Almeida và cộng sự (2015); bản phân phối Voxel51/PKLot. Xem ghi công và liên kết trong README.')
