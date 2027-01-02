import re
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Rekomendasi Game Indie Steam", page_icon="🎮", layout="wide")

DATA_PATH = "data/indie_games_clean.csv"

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

def common_items(selected, candidate):
    selected_genres = {g.lower() for g in split_items(selected["genres"]) if g.lower() != "indie"}
    selected_tags = {t.lower() for t in split_items(selected["tags"])}
    common_genres = [g for g in split_items(candidate["genres"]) if g.lower() in selected_genres]
    common_tags = [t for t in split_items(candidate["tags"]) if t.lower() in selected_tags]
    return ", ".join(common_genres + common_tags) or "-"

try:
    df = load_data()
except FileNotFoundError:
    st.error("File data/indie_games_clean.csv belum ditemukan. Jalankan notebook Colab terlebih dahulu, lalu letakkan file hasil ekspor di folder data.")
    st.stop()

vectorizer, tfidf_matrix = build_model(df["feature_text"])

st.title("🎮 Sistem Rekomendasi Game Indie Steam")
st.caption("Berdasarkan genre, tag, dan batasan harga menggunakan Cosine Similarity berbasis Content-Based Filtering.")

col1, col2, col3 = st.columns(3)
col1.metric("Game Indie", f"{len(df):,}")
col2.metric("Harga Median", f"${df['price'].median():.2f}")
col3.metric("Game Gratis", f"{int((df['price'] == 0).sum()):,}")

st.divider()

left, right = st.columns([2, 1])
with left:
    game_names = sorted(df["name"].dropna().unique().tolist())
    default_index = 0
    most_popular = df.sort_values("recommendations", ascending=False).iloc[0]["name"]
    if most_popular in game_names:
        default_index = game_names.index(most_popular)
    selected_name = st.selectbox("Pilih game indie favorit", game_names, index=default_index)

with right:
    max_slider = max(10, min(60, int(df["price"].quantile(0.99)) + 1))
    budget = st.slider("Batas harga maksimum (USD)", 0, max_slider, min(20, max_slider), 1)
    top_n = st.selectbox("Jumlah rekomendasi", [5, 10, 15, 20], index=0)

selected_index = df.index[df["name"] == selected_name][0]
selected = df.loc[selected_index]

st.subheader("Game yang dipilih")
info1, info2, info3 = st.columns(3)
selected_genres = [g for g in split_items(selected["genres"]) if g.lower() != "indie"]
info1.write(f"**Kategori:** Indie  \n**Genre:** {', '.join(selected_genres) if selected_genres else '-'}")
info2.write(f"**Harga:** ${selected['price']:.2f}")
info3.write(f"**Rekomendasi pengguna:** {int(selected['recommendations']):,}")
st.write(f"**Tag:** {selected['tags']}")

similarity = cosine_similarity(tfidf_matrix[selected_index], tfidf_matrix).flatten()
result = df.copy()
result["similarity"] = similarity
result = result.drop(index=selected_index)
result = result[result["price"] <= budget]
result = result.sort_values(["similarity", "recommendations"], ascending=[False, False]).head(top_n).copy()

st.subheader("Hasil rekomendasi")
if result.empty:
    st.warning("Tidak ada rekomendasi pada batas harga tersebut. Naikkan batas harga untuk melihat hasil.")
else:
    result["Kemiripan"] = (result["similarity"] * 100).round(2).astype(str) + "%"
    result["Kesamaan genre/tag"] = result.apply(lambda row: common_items(selected, row), axis=1)
    result["genre_tampil"] = result["genres"].apply(lambda x: ", ".join([g for g in split_items(x) if g.lower() != "indie"]) or "-")
    display_df = result[["name", "genre_tampil", "tags", "price", "recommendations", "Kemiripan", "Kesamaan genre/tag"]].copy()
    display_df.columns = ["Nama Game", "Genre", "Tag", "Harga (USD)", "Rekomendasi Pengguna", "Kemiripan", "Kesamaan Genre/Tag"]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    csv = display_df.to_csv(index=False).encode("utf-8")
    st.download_button("Unduh hasil rekomendasi (CSV)", csv, "hasil_rekomendasi.csv", "text/csv")

with st.expander("Cara kerja sistem"):
    st.write(
        "Sistem membentuk fitur dari genre dan tag setiap game. "
        "Fitur tersebut diberi bobot menggunakan TF-IDF, kemudian kemiripan antar game dihitung dengan Cosine Similarity. "
        "Setelah skor kemiripan diperoleh, hasil disaring berdasarkan batas harga yang dipilih pengguna."
    )
