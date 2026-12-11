import os
import pandas as pd
import plotly.express as px
import streamlit as st

# Konfigurasi halaman utama
st.set_page_config(
    page_title="Analisis Fosforilasi p53 - GPS 6.0",
    page_icon="🧬",
    layout="wide",
)


# --- FUNGSI PEMUAT DATA ---
@st.cache_data
def load_data():
  df_lengkap = pd.read_csv("tabel_lengkap.csv")
  df_lolos = pd.read_csv("prediksi_lolos.csv")
  df_ringkasan = pd.read_csv("ringkasan_threshold.csv")
  df_cutoff = pd.read_csv("cutoff_panel.csv")

  for df in [df_lengkap, df_lolos, df_cutoff]:
    df["kinase_short"] = df["kinase"].str.split("/").str[-1]

  return df_lengkap, df_lolos, df_ringkasan, df_cutoff


def read_fasta(filepath):
  with open(filepath, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if not line.startswith(">")]
  return "".join(lines)


df_lengkap, df_lolos, df_ringkasan, df_cutoff = load_data()

# --- HEADER APLIKASI ---
st.title(" Analisis Fosforilasi Protein p53 (GPS 6.0)")
st.caption(
    "Dashboard Integrasi Kelompok | Acuan Sekuens: UniProt P04637-1 (393 Residu)"
    " | Panel: ATM, ATR, CHK1, CHK2, ABL1"
)

# --- SIDEBAR FILTER ---
st.sidebar.header("⚙️ Filter Eksplorasi")
selected_variant = st.sidebar.selectbox(
    "Pilih Varian p53:", ["WT", "R175H", "Y220C", "R273H"]
)
selected_threshold = st.sidebar.selectbox(
    "Pilih Level Threshold:", ["Low", "Medium", "High"], index=1
)

kinase_options = ["Semua Kinase"] + sorted(
    df_cutoff["kinase_short"].unique().tolist()
)
selected_kinase = st.sidebar.selectbox("Filter Kinase:", kinase_options)

st.sidebar.divider()
st.sidebar.markdown("**Parameter Cutoff Panel (GPS 6.0)**")
st.sidebar.dataframe(
    df_cutoff[["kinase_short", "residues", "Low", "Medium", "High"]].rename(
        columns={"kinase_short": "Kinase", "residues": "Target"}
    ),
    hide_index=True,
    use_container_width=True,
)

# --- NAVIGASI 5 MENU (TAB) ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Beranda & Mutan",
    "2. Sekuens FASTA",
    "3. Prediksi & Threshold (Anggota 4)",
    "4. Validasi Eksperimen (Anggota 3)",
    "5. Komparasi & Biologis (Anggota 5 & 6)",
])

# ==========================================
# TAB 1: BERANDA & PROFIL MUTAN (ANGGOTA 1)
# ==========================================
with tab1:
  st.subheader("Tentang Protein p53 & Varian Mutan Terpilih")
  st.write(
      "Protein **p53** (*guardian of the genome*) berperan menjaga keutuhan"
      " DNA melalui pengaturan *cell cycle arrest*, perbaikan DNA, dan"
      " apoptosis. Aktivasi p53 dipicu oleh modifikasi pasca-translasi berupa"
      " **fosforilasi** pada residu Serin (S), Treonin (T), dan Tirosin (Y)"
      " oleh kinase respons kerusakan DNA."
  )

  mutan_info = pd.DataFrame({
      "Varian": ["WT (Normal)", "R175H", "Y220C", "R273H"],
      "Perubahan Residu": [
          "Acuan normal (393 asam amino)",
          "Arginin (R) → Histidin (H) di posisi 175",
          "Tirosin (Y) → Sistein (C) di posisi 220",
          "Arginin (R) → Histidin (H) di posisi 273",
      ],
      "Kategori Kerusakan": [
          "Normal (Wild-Type)",
          "Struktural (Penopang Ion Seng Zn²⁺)",
          "Struktural (Celah Permukaan Protein)",
          "Kontak Langsung DNA",
      ],
      "Dampak Biologis Utama": [
          "Pengikatan DNA dan aktivasi transkripsi berjalan normal",
          (
              "Melepas ikatan ion seng sehingga lipatan 3D protein menjadi"
              " goyah dan tidak stabil"
          ),
          (
              "Penggantian residu besar menjadi kecil memunculkan celah"
              " (pocket) yang menurunkan stabilitas protein"
          ),
          (
              "Struktur 3D tetap utuh, tetapi kehilangan rantai samping untuk"
              " menggenggam tulang punggung DNA"
          ),
      ],
  })
  st.table(mutan_info)

# ==========================================
# TAB 2: SEKUENS FASTA INTERAKTIF
# ==========================================
with tab2:
  st.subheader(f"Visualisasi Sekuens Asam Amino: p53_{selected_variant}")
  fasta_path = os.path.join("FASTA", f"p53_{selected_variant}.fasta")

  if os.path.exists(fasta_path):
    seq = read_fasta(fasta_path)

    passed_positions = set(
        df_lolos[
            (df_lolos["variant"] == selected_variant)
            & (df_lolos["threshold"] == selected_threshold)
        ]["position"].tolist()
    )

    mut_pos = {"R175H": 175, "Y220C": 220, "R273H": 273}.get(
        selected_variant, None
    )

    c_info1, c_info2, c_info3 = st.columns(3)
    c_info1.metric("Panjang Sekuens", f"{len(seq)} aa")
    c_info2.metric(
        "Posisi Mutasi",
        f"Posisi {mut_pos}" if mut_pos else "Tidak Ada (Normal)",
    )
    c_info3.metric(
        f"Situs Fosforilasi Lolos ({selected_threshold})",
        f"{len(passed_positions)} situs",
    )

    formatted_seq = ""
    for i, aa in enumerate(seq, start=1):
      if i == mut_pos:
        formatted_seq += (
            "<span style='background-color:#ff4b4b; color:white; padding:1px"
            " 4px; border-radius:4px; font-weight:bold;' title='Lokasi"
            f" Mutasi {selected_variant}'>[{i}:{aa}]</span>"
        )
      elif i in passed_positions:
        formatted_seq += (
            "<span style='background-color:#2e7d32; color:white; padding:1px"
            " 3px; border-radius:3px; font-weight:bold;' title='Lolos"
            f" Prediksi ({selected_threshold}) at {i}'>{aa}</span>"
        )
      elif aa in ["S", "T", "Y"]:
        formatted_seq += (
            f"<span style='color:#0288d1; font-weight:bold;'>{aa}</span>"
        )
      else:
        formatted_seq += f"<span style='color:#888888;'>{aa}</span>"

      if i % 10 == 0 and i % 60 != 0:
        formatted_seq += " "
      if i % 60 == 0:
        formatted_seq += (
            f" <span style='color:#666666; font-size:12px;'>({i})</span><br>"
        )

    st.markdown(
        "<div style='font-family:monospace; font-size:15px; line-height:1.9;"
        " padding:15px; border:1px solid #444; border-radius:8px;'>"
        f"{formatted_seq}</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "🟥 Kotak Merah = Lokasi Mutasi | 🟩 Kotak Hijau = Situs Lolos"
        f" Threshold ({selected_threshold}) | 🟦 Biru = Residu S/T/Y Lainnya."
    )
  else:
    st.error(
        f"File `{fasta_path}` tidak ditemukan. Pastikan folder `FASTA` berada"
        " di direktori yang sama dengan `app.py`."
    )

# ==========================================
# TAB 3: PREDIKSI & ANALISIS THRESHOLD (ANGGOTA 4)
# ==========================================
with tab3:
  st.subheader(
      f"Hasil Prediksi GPS 6.0 — Varian {selected_variant} (Threshold:"
      f" {selected_threshold})"
  )

  row_sum = df_ringkasan[
      (df_ringkasan["variant"] == selected_variant)
      & (df_ringkasan["threshold"] == selected_threshold)
  ].iloc[0]

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Situs Unik Lolos", int(row_sum["sites"]))
  m2.metric("Pasangan Situs–Kinase", int(row_sum["pairs"]))
  m3.metric("Kinase Aktif", f"{int(row_sum['kinases'])} / 5")
  m4.metric("Total Pasangan Dinilai", int(row_sum["assessed"]))

  show_all = st.checkbox(
      "Tampilkan seluruh pasangan yang dievaluasi (termasuk skor di bawah"
      " cutoff)",
      value=False,
  )

  source_df = df_lengkap if show_all else df_lolos
  filtered_df = source_df[
      (source_df["variant"] == selected_variant)
      & (source_df["threshold"] == selected_threshold)
  ].copy()

  if selected_kinase != "Semua Kinase":
    filtered_df = filtered_df[filtered_df["kinase_short"] == selected_kinase]

  filtered_df["status"] = filtered_df.apply(
      lambda r: "Lolos" if r["score"] >= r["cutoff"] else "Di Bawah Cutoff",
      axis=1,
  )

  display_cols = [
      "position",
      "residue",
      "kinase_short",
      "score",
      "cutoff",
      "status",
  ]
  st.dataframe(
      filtered_df[display_cols].rename(
          columns={
              "position": "Posisi",
              "residue": "Residu",
              "kinase_short": "Kinase",
              "score": "Skor GPS",
              "cutoff": "Cutoff",
              "status": "Status",
          }
      ),
      hide_index=True,
      use_container_width=True,
  )

  csv_bytes = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
  st.download_button(
      label=(
          f"⬇️ Unduh Tabel {selected_variant} ({selected_threshold}) dalam"
          " Format CSV"
      ),
      data=csv_bytes,
      file_name=f"hasil_p53_{selected_variant}_{selected_threshold}.csv",
      mime="text/csv",
  )

  st.divider()
  st.subheader("Pengaruh Pengetatan Threshold (Low → Medium → High)")
  col_chart1, col_chart2 = st.columns(2)

  with col_chart1:
    fig_pairs = px.bar(
        df_ringkasan,
        x="variant",
        y="pairs",
        color="threshold",
        barmode="group",
        text="pairs",
        category_orders={"threshold": ["Low", "Medium", "High"]},
        labels={
            "variant": "Varian",
            "pairs": "Pasangan Situs–Kinase",
            "threshold": "Threshold",
        },
        title="Jumlah Pasangan Situs–Kinase Lolos",
    )
    st.plotly_chart(fig_pairs, use_container_width=True)

  with col_chart2:
    fig_sites = px.bar(
        df_ringkasan,
        x="variant",
        y="sites",
        color="threshold",
        barmode="group",
        text="sites",
        category_orders={"threshold": ["Low", "Medium", "High"]},
        labels={
            "variant": "Varian",
            "sites": "Jumlah Situs Unik",
            "threshold": "Threshold",
        },
        title="Jumlah Situs Unik Terprediksi",
    )
    st.plotly_chart(fig_sites, use_container_width=True)

# ==========================================
# TAB 4: VALIDASI EKSPERIMEN (ANGGOTA 3)
# ==========================================
with tab4:
  st.subheader(
      "Validasi Prediksi Wild-Type (WT) terhadap 13 Situs Acuan UniProt"
  )

  if (
      os.path.exists("recovery.csv")
      and os.path.exists("validasi_per_situs.csv")
      and os.path.exists("situs_eksperimental.csv")
  ):
    df_rec = pd.read_csv("recovery.csv")
    df_val_situs = pd.read_csv("validasi_per_situs.csv")
    df_eksp = pd.read_csv("situs_eksperimental.csv")

    st.markdown("**Tingkat Kecocokan (*Recovery*) Prediksi WT vs Eksperimen**")
    rec_cols = st.columns(len(df_rec))
    for idx, row in df_rec.iterrows():
      thresh_label = row.iloc[0]
      terprediksi = row.iloc[1]
      total = row.iloc[2]
      persen = row.iloc[3] if len(row) > 3 else ""
      rec_cols[idx].metric(
          label=f"Threshold {thresh_label}",
          value=f"{terprediksi} / {total} situs",
          delta=f"Recovery: {persen}%" if persen != "" else None,
          delta_color="off",
      )

    if os.path.exists("Interpretasi.txt"):
      with open("Interpretasi.txt", "r", encoding="utf-8") as f:
        st.info(f"**Ringkasan Interpretasi Validasi:**\n\n{f.read()}")

    st.divider()
    col_v1, col_v2 = st.columns([1.2, 1])

    with col_v1:
      st.markdown("**Matriks Validasi per Situs Acuan**")
      st.dataframe(df_val_situs, hide_index=True, use_container_width=True)

    with col_v2:
      if os.path.exists("validasi.png"):
        st.markdown("**Grafik Ringkasan Validasi**")
        st.image("validasi.png", use_container_width=True)

    st.divider()
    st.markdown(
        "**Daftar Lengkap 13 Situs Eksperimental Acuan UniProt & Referensi"
        " Literatur**"
    )
    st.dataframe(df_eksp, hide_index=True, use_container_width=True)

    eksp_bytes = df_eksp.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Unduh Data 13 Situs Acuan UniProt (CSV)",
        data=eksp_bytes,
        file_name="situs_eksperimental_uniprot.csv",
        mime="text/csv",
    )
  else:
    st.warning(
        "File validasi belum lengkap. Pastikan `recovery.csv`,"
        " `validasi_per_situs.csv`, dan `situs_eksperimental.csv` sudah"
        " diekstrak ke dalam folder `(PTM) Analysis`."
    )

# ==========================================
# TAB 5: KOMPARASI & BIOLOGIS (ANGGOTA 5 & 6)
# ==========================================
with tab5:
  st.subheader("Perbandingan Antar-Varian & Anotasi Biologis")

  # Bagian 1: Komparasi Mutan vs WT (Anggota 5)
  st.markdown("**1. Perbandingan Skor Mutan vs Wild-Type (Anggota 5)**")

  if os.path.exists("hasil_ringkasan_varian.csv"):
    with st.expander(
        "📊 Lihat Rekapitulasi Keseluruhan Antar-Varian"
        " (`hasil_ringkasan_varian.csv`)",
        expanded=True,
    ):
      df_ringkasan_var = pd.read_csv("hasil_ringkasan_varian.csv")
      st.dataframe(df_ringkasan_var, hide_index=True, use_container_width=True)

  if os.path.exists("hasil_perbandingan_detail.csv"):
    df_komp = pd.read_csv("hasil_perbandingan_detail.csv")

    if selected_variant == "WT":
      st.info(
          "Pilih salah satu varian mutan (**R175H**, **Y220C**, atau"
          " **R273H**) di sidebar kiri untuk melihat perbandingan spesifiknya"
          " terhadap WT, atau lihat rekap keseluruhan di bawah ini."
      )
      df_komp_view = df_komp[df_komp["threshold"] == selected_threshold]
    else:
      df_komp_view = df_komp[
          (df_komp["variant"] == selected_variant)
          & (df_komp["threshold"] == selected_threshold)
      ]

    if selected_kinase != "Semua Kinase":
      df_komp_view = df_komp_view[df_komp_view["kinase"] == selected_kinase]

    c_k1, c_k2, c_k3, c_k4 = st.columns(4)
    c_k1.metric("Retained (Tetap)", int((df_komp_view["status"] == "retained").sum()))
    c_k2.metric("Lost (Hilang)", int((df_komp_view["status"] == "lost").sum()))
    c_k3.metric("Gained (Baru)", int((df_komp_view["status"] == "gained").sum()))
    c_k4.metric(
        "Below Cutoff", int((df_komp_view["status"] == "below_cutoff").sum())
    )

    only_changed = st.checkbox(
        "Tampilkan hanya situs yang mengalami perubahan skor atau status"
        " (delta_score ≠ 0 atau status ≠ retained)",
        value=False,
    )
    if only_changed:
      df_komp_view = df_komp_view[
          (df_komp_view["status"] != "retained")
          | (df_komp_view["delta_score"].fillna(0) != 0)
      ]

    st.dataframe(
        df_komp_view[[
            "variant",
            "position",
            "residue",
            "kinase",
            "score_wt",
            "score_mut",
            "delta_score",
            "status",
            "dist_to_mutation",
        ]].rename(
            columns={
                "variant": "Varian",
                "position": "Posisi",
                "residue": "Residu",
                "kinase": "Kinase",
                "score_wt": "Skor WT",
                "score_mut": "Skor Mutan",
                "delta_score": "Selisih (Delta)",
                "status": "Status",
                "dist_to_mutation": "Jarak ke Mutasi",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    komp_bytes = df_komp_view.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Unduh Tabel Komparasi Mutan vs WT (CSV)",
        data=komp_bytes,
        file_name=f"komparasi_{selected_variant}_{selected_threshold}.csv",
        mime="text/csv",
    )
  else:
    st.info(
        "⏳ **Menunggu Kiriman Anggota 5:** Letakkan `hasil_perbandingan_detail.csv`"
        " di folder `(PTM) Analysis`."
    )

  st.divider()

  # Bagian 2: Anotasi Fungsi Biologis & Literatur (Anggota 6)
  st.markdown("**2. Anotasi Fungsi Biologis & Validasi Literatur (Anggota 6)**")
  excel_anot_path = "13 situs dan pasangan kinase.xlsx"

  if os.path.exists(excel_anot_path):
    df_anot_situs = pd.read_excel(excel_anot_path, sheet_name=" 13 Situs")
    df_anot_pasangan = pd.read_excel(
        excel_anot_path, sheet_name="Pasangan Kinase"
    )

    st.success(
        "**Kesimpulan Utama Literatur:** GPS 6.0 mendeteksi 8/13 situs pada"
        " Low (61,5%), 7/13 pada Medium (53,8%), dan 6/13 pada High (46,2%)."
        " Situs yang konsisten terdeteksi di semua threshold meliputi **S15,"
        " S20, S37, S46, S315, dan S392**, sedangkan situs yang tidak terdeteksi"
        " umumnya dikatalisis oleh kinase di luar panel GPS (seperti HIPK4,"
        " CDK7, TAF1, dan Aurora B)."
    )

    sub_tab1, sub_tab2 = st.tabs([
        "🧬 Anotasi Biologis 13 Situs Acuan",
        "🔗 Evaluasi 16 Pasangan Situs–Kinase Literatur",
    ])

    with sub_tab1:
      st.dataframe(df_anot_situs, hide_index=True, use_container_width=True)
      anot_situs_csv = df_anot_situs.to_csv(index=False).encode("utf-8")
      st.download_button(
          label="⬇️ Unduh Anotasi 13 Situs (CSV)",
          data=anot_situs_csv,
          file_name="anotasi_13_situs_p53.csv",
          mime="text/csv",
      )

    with sub_tab2:
      st.dataframe(df_anot_pasangan, hide_index=True, use_container_width=True)
      anot_pas_csv = df_anot_pasangan.to_csv(index=False).encode("utf-8")
      st.download_button(
          label="⬇️ Unduh Evaluasi 16 Pasangan Kinase (CSV)",
          data=anot_pas_csv,
          file_name="evaluasi_16_pasangan_kinase.csv",
          mime="text/csv",
      )
  else:
    st.info(
        "⏳ **Menunggu Kiriman Anggota 6:** Letakkan file `13 situs dan"
        " pasangan kinase.xlsx` di folder `(PTM) Analysis` untuk menampilkan"
        " dampak biologis dan referensi jurnal."
    )