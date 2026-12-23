"""Nhập PKLot gốc (ảnh + XML), giữ nguyên camera, ROI và nhãn từng ảnh."""
import argparse, collections, hashlib, random, re, shutil
from pathlib import Path
from ma_nguon.du_lieu import ROOT,doc_anh,doc_xml,hop_le,luu_json,kiem_tra_manifest,tach_ngay

CAMERAS={x.lower():x for x in ('UFPR04','UFPR05','PUCPR','parking1a','parking1b','parking2')}
SPLITS=('train','validation','test')

def scan(folder):
    records=[]; rejected=[]; seen=set()
    for xml in sorted(folder.rglob('*.xml')):
        parts=xml.relative_to(folder).parts
        camera=next((CAMERAS[x.lower()] for x in parts if x.lower() in CAMERAS),None)
        if not camera: continue
        date=re.search(r'20\d{2}-\d{2}-\d{2}',xml.name)
        img=next((xml.with_suffix(ext) for ext in ('.jpg','.JPG','.jpeg','.png') if xml.with_suffix(ext).is_file()),None)
        if not img or not date:
            rejected.append({'xml':str(xml),'reason':'Thiếu ảnh hoặc ngày'}); continue
        weather=next((x.lower() for x in parts if x.lower() in ('sunny','cloudy','rainy')),'unknown')
        key=f'{camera}/{weather}/{date.group()}/{img.name}'
        if key in seen: raise ValueError('Ảnh nguồn trùng: '+key)
        seen.add(key)
        try:
            slots=doc_xml(xml)
            if not any(s['y'] in (0,1) for s in slots): raise ValueError('Thiếu nhãn trạng thái')
        except (ValueError, OSError, SyntaxError) as exc:
            rejected.append({'xml':str(xml),'reason':str(exc)}); continue
        records.append(dict(key=key,path=img,date=date.group(),camera=camera,weather=weather,slots=slots))
    return records,rejected

def select(records,n):
    if len(records)<n: raise ValueError(f'Có {len(records)} cặp ảnh/XML, cần {n}.')
    cams={r['camera'] for r in records}
    if len(cams)!=3: raise ValueError(f'Cần đúng 3 thư mục camera; tìm thấy {sorted(cams)}. Kiểm tra đường dẫn giải nén.')
    # Chọn cách chia bằng ngày và số lượng ảnh, không dựa trên nhãn/kết quả.
    for seed in range(42,142):
        rows=tach_ngay(records,seed)
        if all({r['camera'] for r in rows if r['split']==sp}==cams for sp in SPLITS): break
    else: raise ValueError('Không chia được ngày với đủ ba camera trong mỗi tập.')
    # Lấy tỷ lệ theo sức chứa thực tế của từng tập (xấp xỉ 60/20/20 ngày).
    counts=collections.Counter(r['split'] for r in rows)
    quotas={sp:n*counts[sp]//len(rows) for sp in SPLITS}
    for sp in sorted(SPLITS,key=lambda x:-(n*counts[x]%len(rows)))[:n-sum(quotas.values())]: quotas[sp]+=1
    rng=random.Random(42); chosen=[]
    for sp in SPLITS:
        groups=collections.defaultdict(list)
        for r in rows:
            if r['split']==sp: groups[(r['camera'],r['date'],r['weather'])].append(r)
        keys=sorted(groups); rng.shuffle(keys)
        for group in groups.values(): rng.shuffle(group)
        result=[]
        while len(result)<quotas[sp]:
            new=[]
            for k in keys:
                if len(result)==quotas[sp]: break
                result.append(groups[k].pop())
                if groups[k]: new.append(k)
            keys=new
            if not keys and len(result)<quotas[sp]: raise ValueError('Thiếu ảnh sau khi chia.')
        if {r['camera'] for r in result}!=cams: raise ValueError('Tập được chọn thiếu camera.')
        chosen.extend(result)
    assert len(chosen)==n
    return chosen,seed

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--thu-muc',type=Path); ap.add_argument('--so-anh',type=int,default=10000); args=ap.parse_args()
    raw=input('Dán đường dẫn thư mục PKLot đã giải nén: ').strip().strip('"') if args.thu_muc is None else str(args.thu_muc)
    if not raw: raise ValueError('Chưa nhập đường dẫn thư mục PKLot.')
    folder=Path(raw)
    if not folder.is_dir(): raise ValueError('Thư mục không tồn tại.')
    out=ROOT/'du_lieu/pklot_10000'; mf=out/'nhan.json'
    if mf.exists(): raise ValueError('Đã có bộ pklot_10000. Không ghi đè.')
    rows,rejected=scan(folder); print('Cặp ảnh/XML:',len(rows),'Loại:',len(rejected),flush=True)
    chosen,seed=select(rows,args.so_anh); frames=[]
    out.mkdir(parents=True,exist_ok=True)
    luu_json(out/'danh_sach_chon.json',[{k:r[k] for k in ('key','camera','date','weather','split')} for r in chosen])
    for i,r in enumerate(chosen,1):
        uid=hashlib.sha256(r['key'].encode()).hexdigest()[:20]
        dest=out/'anh'/f'{uid}.jpg'; dest.parent.mkdir(parents=True,exist_ok=True)
        a=doc_anh(r['path']); h,w=a.shape[:2]; slots=[s for s in r['slots'] if hop_le(s['poly'],w,h)]
        # Không tự suy đoán tọa độ/nhãn. Nếu ảnh đã chọn không dùng được, dừng.
        if not slots or not any(s['y'] in (0,1) for s in slots): raise ValueError('ROI không hợp lệ: '+r['key'])
        shutil.copyfile(r['path'],dest)
        frames.append(dict(id=uid,image=f'anh/{uid}.jpg',width=w,height=h,slots=slots,invalid_roi=len(r['slots'])-len(slots),source_key=r['key'],**{k:r[k] for k in ('camera','date','weather','split')}))
        if i%100==0: print(f'{i}/{len(chosen)} ảnh',flush=True)
    data=dict(version=1,kind='pklot_10000',source='https://web.inf.ufpr.br/vri/databases/parking-lot-database/',split_seed=seed,frames=frames)
    kiem_tra_manifest(data)
    report=[dict(camera=c,split=sp,images=sum(f['camera']==c and f['split']==sp for f in frames),roi=sum(len(f['slots']) for f in frames if f['camera']==c and f['split']==sp)) for c in sorted({f['camera'] for f in frames}) for sp in SPLITS]
    luu_json(out/'thong_ke_nhap.json',dict(total=len(frames),rejected=rejected,groups=report)); luu_json(mf,data)
    print('HOÀN THÀNH:',mf,report)

if __name__=='__main__': main()
