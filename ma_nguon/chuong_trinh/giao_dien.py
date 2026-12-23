"""Giao diện Light & Clean dùng chung: CSS, thẻ KPI, biểu đồ so sánh camera."""
import html
import altair as alt
import pandas as pd
import streamlit as st

MAU = dict(nen='#F8FAFC', the='#FFFFFF', vien='#E2E8F0', chu='#0F172A', phu='#64748B',
           nhan='#0284C7', trong='#16A34A', coxe='#DC2626', chuarO='#D97706')

CSS = f"""
<style>
:root {{ --nhan:{MAU['nhan']}; --trong:{MAU['trong']}; --coxe:{MAU['coxe']}; --vang:{MAU['chuarO']}; --vien:{MAU['vien']}; --phu:{MAU['phu']}; }}
.stApp {{ background:{MAU['nen']}; }}
.block-container {{ padding-top:1.6rem; padding-bottom:2rem; max-width:1400px; }}
h1, h2, h3 {{ color:{MAU['chu']}; letter-spacing:-.01em; }}
section[data-testid="stSidebar"] {{ background:#FFFFFF; border-right:1px solid var(--vien); }}
section[data-testid="stSidebar"] .stRadio label p {{ font-size:.93rem; }}
div[data-testid="stMetric"], div[data-testid="stExpander"], div[data-testid="stDataFrame"] {{
  background:#FFFFFF; border:1px solid var(--vien); border-radius:12px; }}
div[data-testid="stMetric"] {{ padding:.75rem 1rem; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
div[data-testid="stImage"] img {{ border-radius:10px; border:1px solid var(--vien); }}
.stButton > button[kind="primary"] {{ background:var(--nhan); border-color:var(--nhan); border-radius:10px; font-weight:600; }}
.stButton > button[kind="primary"]:hover {{ background:#0369A1; border-color:#0369A1; }}
.sp-hero {{ background:#FFFFFF; border:1px solid var(--vien); border-radius:16px; padding:1.1rem 1.4rem; margin-bottom:1rem;
  display:flex; align-items:center; justify-content:space-between; gap:1rem; box-shadow:0 1px 3px rgba(15,23,42,.05); }}
.sp-hero h1 {{ font-size:1.55rem; margin:0; padding:0; }}
.sp-hero p {{ margin:.2rem 0 0; color:var(--phu); font-size:.92rem; }}
.sp-chip {{ display:inline-flex; align-items:center; gap:.35rem; padding:.22rem .65rem; border-radius:999px; font-size:.8rem;
  font-weight:600; border:1px solid var(--vien); background:#F1F5F9; color:#334155; margin-left:.35rem; white-space:nowrap; }}
.sp-dot {{ width:.6rem; height:.6rem; border-radius:50%; display:inline-block; }}
.sp-kpi {{ background:#FFFFFF; border:1px solid var(--vien); border-radius:14px; padding:.9rem 1.1rem; height:100%;
  border-top:4px solid var(--c); box-shadow:0 1px 3px rgba(15,23,42,.05); }}
.sp-kpi .lbl {{ color:var(--phu); font-size:.8rem; font-weight:600; text-transform:uppercase; letter-spacing:.04em; }}
.sp-kpi .val {{ color:var(--c); font-size:2rem; font-weight:700; line-height:1.15; margin-top:.15rem; }}
.sp-kpi .sub {{ color:var(--phu); font-size:.8rem; margin-top:.15rem; }}
.sp-card-title {{ font-weight:650; color:{MAU['chu']}; margin:.4rem 0 .35rem; font-size:1rem; }}
</style>
"""


def ap_dung_giao_dien():
    st.markdown(CSS, unsafe_allow_html=True)


def tieu_de(ten, mo_ta, chips=()):
    c = ''.join(f'<span class="sp-chip"><span class="sp-dot" style="background:{m}"></span>{html.escape(t)}</span>' for t, m in chips)
    st.markdown(f'<div class="sp-hero"><div><h1>🅿️ {html.escape(ten)}</h1><p>{html.escape(mo_ta)}</p></div><div>{c}</div></div>', unsafe_allow_html=True)


def chu_giai():
    return [('Trống', MAU['trong']), ('Có xe', MAU['coxe']), ('Chưa chắc chắn', MAU['chuarO'])]


def the_kpi(items):
    """items: [(nhãn, giá trị, mô tả, màu)]."""
    for col, (lbl, val, sub, mau) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="sp-kpi" style="--c:{mau}"><div class="lbl">{html.escape(str(lbl))}</div>'
                     f'<div class="val">{html.escape(str(val))}</div><div class="sub">{html.escape(str(sub))}</div></div>',
                     unsafe_allow_html=True)


def tieu_de_the(text):
    st.markdown(f'<div class="sp-card-title">{html.escape(text)}</div>', unsafe_allow_html=True)


def bieu_do_camera(df, camera_chon=None, nhan='Accuracy (%)'):
    """df: cột Camera, Phiên bản, Accuracy (%). Tô đậm camera đang chọn."""
    if df.empty: return
    df = df.copy(); df['Đang chọn'] = df['Camera'].eq(camera_chon) if camera_chon else False
    lo = max(0, float(df[nhan].min()) - 3)
    base = alt.Chart(df).encode(
        x=alt.X('Camera:N', title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12)),
        xOffset=alt.XOffset('Phiên bản:N'),
        y=alt.Y(f'{nhan}:Q', scale=alt.Scale(domain=[lo, 100]), title=nhan),
        color=alt.Color('Phiên bản:N', scale=alt.Scale(range=['#94A3B8', MAU['nhan'], MAU['trong']]), legend=alt.Legend(orient='top', title=None)),
        tooltip=['Camera', 'Phiên bản', alt.Tooltip(f'{nhan}:Q', format='.2f')])
    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        opacity=alt.condition(alt.datum['Đang chọn'], alt.value(1), alt.value(.8 if camera_chon else 1)),
        stroke=alt.condition(alt.datum['Đang chọn'], alt.value(MAU['chu']), alt.value(None)))
    text = base.mark_text(dy=-8, fontSize=11, color=MAU['chu']).encode(text=alt.Text(f'{nhan}:Q', format='.2f'))
    st.altair_chart((bars + text).properties(height=300).configure_view(strokeWidth=0)
                    .configure_axis(grid=True, gridColor='#EEF2F7', domainColor=MAU['vien']), use_container_width=True)


def bieu_do_trang_thai(counts):
    df = pd.DataFrame({'Trạng thái': ['Trống', 'Có xe', 'Chưa chắc chắn'], 'Số ô': [counts[0], counts[1], counts[-1]]})
    ch = alt.Chart(df).mark_bar(cornerRadiusEnd=5, height=26).encode(
        y=alt.Y('Trạng thái:N', sort=None, title=None), x=alt.X('Số ô:Q', title=None),
        color=alt.Color('Trạng thái:N', scale=alt.Scale(domain=list(df['Trạng thái']), range=[MAU['trong'], MAU['coxe'], MAU['chuarO']]), legend=None),
        tooltip=['Trạng thái', 'Số ô'])
    st.altair_chart(ch.properties(height=140).configure_view(strokeWidth=0), use_container_width=True)
