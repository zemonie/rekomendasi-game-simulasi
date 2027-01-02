import html
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Rekomendasi Game Simulasi Steam", page_icon="🎮", layout="wide")

DATA_PATH = "data/simulation_games_clean.csv"

st.markdown("""
<style>
.stApp { background: linear-gradient(180deg, #0f172a 0%, #111827 45%, #0b1220 100%); color: #e5e7eb; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }
.hero { background: linear-gradient(135deg, #1d4ed8 0%, #0ea5e9 55%, #22c55e 130%); border-radius: 24px; padding: 34px 38px; margin-bottom: 22px; box-shadow: 0 18px 45px rgba(0,0,0,.35); }
.hero h1 { color: white; font-size: 42px; line-height: 1.1; margin: 0 0 10px 0; }
.hero p { color: #e0f2fe; font-size: 17px; margin: 0; max-width: 850px; }
.card { background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); border-radius: 18px; padding: 20px 22px; margin-bottom: 16px; }
.game-title { font-size: 28px; font-weight: 800; color: #ffffff; margin-bottom: 8px; }
.muted { color: #cbd5e1; }
.chip { display: inline-block; background: #1e3a8a; color: #dbeafe; border: 1px solid #3b82f6; padding: 4px 10px; border-radius: 999px; margin: 3px 4px 3px 0; font-size: 13px; }
.tag-chip { display: inline-block; background: rgba(34,197,94,.14); color: #bbf7d0; border: 1px solid rgba(34,197,94,.45); padding: 4px 10px; border-radius: 999px; margin: 3px 4px 3px 0; font-size: 13px; }
.rec-card { background: linear-gradient(180deg, rgba(255,255,255,.08), rgba(255,255,255,.04)); border: 1px solid rgba(255,255,255,.13); border-radius: 18px; padding: 18px; height: 100%; }
.rank { color: #38bdf8; font-weight: 800; font-size: 14px; letter-spacing: .08em; text-transform: uppercase; }
.rec-name { color: white; font-size: 21px; font-weight: 800; line-height: 1.25; margin: 6px 0 10px 0; min-height: 52px; }
.price { color: #4ade80; font-size: 22px; font-weight: 800; }
.sim { color: #facc15; font-weight: 800; }
.small { color: #cbd5e1; font-size: 14px; line-height: 1.55; }
.game-img { width: 100%; height: auto; border-radius: 12px; margin: 0 0 12px 0; display: block; }
.selected-img { width: 460px; max-width: 100%; height: auto; border-radius: 14px; margin: 0 0 16px 0; display: block; }
.card p, .rec-card p { margin: 0; padding: 0; line-height: 0; }
.card .small, .rec-card .small { line-height: 1.55; margin: 8px 0; }
div[data-testid="stMetric"] { background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); padding: 16px; border-radius: 16px; }
div[data-testid="stMetricLabel"] { color: #bfdbfe; }
div[data-testid="stMetricValue"] { color: white; }
label, .stSelectbox label, .stSlider label { color: #e5e7eb !important; font-weight: 700; }
header[data-testid="stHeader"] { background: transparent !important; }
div[data-testid="stExpander"] { background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.14); border-radius: 16px; overflow: hidden; }
div[data-testid="stExpander"] summary { background: #162033 !important; color: #ffffff !important; }
div[data-testid="stExpander"] summary p { color: #ffffff !important; font-weight: 700; }
div[data-testid="stExpander"] summary svg { fill: #ffffff !important; color: #ffffff !important; }
.stDownloadButton button { background: #2563eb !important; color: white !important; border: 1px solid #60a5fa !important; border-radius: 12px !important; font-weight: 700 !important; }
.stDownloadButton button:hover { background: #1d4ed8 !important; color: white !important; }
div[data-testid="stImage"] button { display: none !important; }
div[data-testid="stSlider"] [data-baseweb="slider"] { filter: hue-rotate(115deg) saturate(1.2); }
div[data-testid="stSlider"] [role="slider"] { background-color: #22c55e !important; border-color: #22c55e !important; }
div[data-testid="stSlider"] [data-testid="stSliderThumbValue"],
div[data-testid="stSlider"] [data-testid="stTickBarMin"],
div[data-testid="stSlider"] [data-testid="stTickBarMax"] { color: #4ade80 !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0)
    df["recommendations"] = pd.to_numeric(df["recommendations"], errors="coerce").fillna(0)
    for col in ["genres", "categories", "tags", "feature_text"]:
        df[col] = df[col].fillna("").astype(str)
    return df.reset_index(drop=True)

@st.cache_resource(show_spinner=False)
def build_model(feature_text):
    vectorizer = TfidfVectorizer(token_pattern=r"[^ ]+")
    matrix = vectorizer.fit_transform(feature_text)
    return vectorizer, matrix

def split_items(text):
    return [x.strip() for x in str(text).split(";") if x.strip()]

LABEL_DIKELUARKAN = {"simulation", "indie", "early access"}

def clean_genres(text):
    return [g for g in split_items(text) if g.lower() not in LABEL_DIKELUARKAN]

def clean_tags(text):
    return [t for t in split_items(text) if t.lower() not in LABEL_DIKELUARKAN]

def common_items(selected, candidate):
    selected_genres = {g.lower() for g in clean_genres(selected["genres"])}
    selected_tags = {t.lower() for t in clean_tags(selected["tags"])}
    common = [g for g in clean_genres(candidate["genres"]) if g.lower() in selected_genres]
    common += [t for t in clean_tags(candidate["tags"]) if t.lower() in selected_tags]
    hasil = []
    for item in common:
        if item.lower() not in [x.lower() for x in hasil]:
            hasil.append(item)
    return hasil

def chips(items, css_class="chip"):
    return "".join(f'<span class="{css_class}">{html.escape(str(item))}</span>' for item in items)

def image_url(row):
    for col in ["header_image", "image_url", "image", "capsule_image"]:
        val = row.get(col)
        if isinstance(val, str) and val.startswith("http"):
            return val
    for col in ["appid", "app_id", "steam_appid", "id"]:
        try:
            appid = int(float(row.get(col)))
        except (TypeError, ValueError):
            continue
        return f"https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/{appid}/header.jpg"
    return None

def img_tag(row, css_class):
    url = image_url(row)
    if not url:
        return ""
    return f'<img class="{css_class}" src="{url}" loading="lazy">'

try:
    df = load_data()
except FileNotFoundError:
    st.error("File data/simulation_games_clean.csv belum ditemukan.")
    st.stop()

vectorizer, tfidf_matrix = build_model(df["feature_text"])

st.markdown("""
<div class="hero">
  <h1>🎮 Sistem Rekomendasi Game Simulasi Steam</h1>
  <p>Pilih satu game simulasi favorit, atur batas harga, lalu sistem akan mencarikan game simulasi lain yang paling mirip berdasarkan genre pendamping dan tag menggunakan Cosine Similarity.</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Game Simulasi", f"{len(df):,}".replace(",", "."))
col2.metric("Harga Median", f"${df['price'].median():.2f}")
col3.metric("Harga Tertinggi", f"${df['price'].max():.2f}")
col4.metric("Precision@5", "88,8%")

st.write("")
with st.container(border=True):
    st.subheader("1. Pilih game favorit dan batas harga")
    left, middle, right = st.columns([2.2, 1.2, 1])
    game_names = sorted(df["name"].dropna().unique().tolist())
    default_game = "Euro Truck Simulator 2"
    default_index = game_names.index(default_game) if default_game in game_names else 0
    with left:
        selected_name = st.selectbox("Game simulasi favorit", game_names, index=default_index, help="Ketik nama game untuk mencari lebih cepat.")
    with middle:
        budget = st.slider("Batas harga maksimum (USD)", 0, 100, 20, 1)
    with right:
        top_n = st.selectbox("Jumlah rekomendasi", [5, 10, 15, 20, 30, 50, 75, 100], index=0)

selected_index = df.index[df["name"] == selected_name][0]
selected = df.loc[selected_index]
selected_genres = clean_genres(selected["genres"])
selected_tags = clean_tags(selected["tags"])

st.subheader("2. Game yang dipilih")
st.markdown(f"""
<div class="card">
  {img_tag(selected, 'selected-img')}
  <div class="game-title">{html.escape(str(selected['name']))}</div>
  <div class="muted"><b>Genre utama:</b> Simulation &nbsp;•&nbsp; <b>Harga:</b> ${selected['price']:.2f} &nbsp;•&nbsp; <b>Rekomendasi pengguna:</b> {int(selected['recommendations']):,}</div>
  <div style="margin-top:14px;"><b>Genre pendamping</b><br>{chips(selected_genres) if selected_genres else '<span style="color:#9fb3c8;">Tidak ada genre pendamping, kemiripan dihitung dari tag</span>'}</div>
  <div style="margin-top:10px;"><b>Tag</b><br>{chips(selected_tags, 'tag-chip')}</div>
</div>
""".replace(",", "."), unsafe_allow_html=True)

similarity = cosine_similarity(tfidf_matrix[selected_index], tfidf_matrix).flatten()
result = df.copy()
result["similarity"] = similarity
result = result.drop(index=selected_index)
result = result[result["price"] <= budget]
result = result.sort_values(["similarity", "recommendations"], ascending=[False, False]).head(top_n).copy()

st.subheader("3. Hasil rekomendasi")
st.caption(f"Menampilkan {len(result)} game simulasi paling mirip dengan {selected_name} dengan harga maksimal ${budget}.")

if result.empty:
    st.warning("Tidak ada rekomendasi pada batas harga tersebut. Naikkan batas harga untuk melihat hasil.")
else:
    result["common"] = result.apply(lambda row: common_items(selected, row), axis=1)
    rows = [result.iloc[i:i+3] for i in range(0, len(result), 3)]
    rank = 1
    for row_df in rows:
        cols = st.columns(3)
        for col, (_, row) in zip(cols, row_df.iterrows()):
            genres = clean_genres(row["genres"])
            common = row["common"][:6]
            with col:
                st.markdown(f"""
                <div class="rec-card">
                  {img_tag(row, 'game-img')}
                  <div class="rank">Rekomendasi #{rank}</div>
                  <div class="rec-name">{html.escape(str(row['name']))}</div>
                  <div><span class="price">${row['price']:.2f}</span> &nbsp; <span class="sim">Kemiripan {row['similarity']*100:.2f}%</span></div>
                  <div style="margin-top:12px;">{chips(genres)}</div>
                  <p class="small"><b>Kenapa direkomendasikan?</b><br>{html.escape(', '.join(common) if common else '-')}</p>
                  <p class="small">Rekomendasi pengguna: {int(row['recommendations']):,}</p>
                </div>
                """.replace(",", "."), unsafe_allow_html=True)
            rank += 1
        st.write("")

    with st.expander("Lihat hasil dalam bentuk tabel"):
        display_df = pd.DataFrame({
            "Nama Game": result["name"].values,
            "Genre Pendamping": [", ".join(clean_genres(x)) or "Tidak ada" for x in result["genres"]],
            "Harga (USD)": result["price"].values,
            "Kemiripan": [f"{x*100:.2f}%" for x in result["similarity"]],
            "Kesamaan Genre/Tag": [", ".join(x[:6]) if x else "-" for x in result["common"]],
        })
        st.dataframe(display_df, use_container_width=True, hide_index=True, column_config={
            "Nama Game": st.column_config.TextColumn(width="medium"),
            "Genre Pendamping": st.column_config.TextColumn(width="medium"),
            "Harga (USD)": st.column_config.NumberColumn(format="$%.2f", width="small"),
            "Kemiripan": st.column_config.TextColumn(width="small"),
            "Kesamaan Genre/Tag": st.column_config.TextColumn(width="large"),
        })
        st.download_button("Unduh hasil rekomendasi (CSV)", display_df.to_csv(index=False).encode("utf-8"), "hasil_rekomendasi.csv", "text/csv")

with st.expander("Cara kerja sistem"):
    st.write(
        "Sistem membaca genre pendamping dan tag dari game yang dipilih. Genre dan tag tersebut diubah menjadi angka menggunakan TF-IDF, "
        "kemudian kemiripannya dengan game simulasi lain dihitung menggunakan Cosine Similarity. Setelah skor kemiripan diperoleh, "
        "hasil disaring berdasarkan batas harga yang dipilih pengguna dan diurutkan dari skor tertinggi."
    )
    st.write(
        "Seluruh game pada sistem ini bergenre Simulation. Kata Simulation tidak ikut dihitung kemiripannya karena sudah dimiliki semua game, "
        "sehingga perbedaan antar game dilihat dari genre pendamping dan tag, seperti Farming Sim, City Builder, Driving, dan Management."
    )
