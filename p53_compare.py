"""
p53_compare.py - Comparative Mutation Analysis & Visualization

Membandingkan prediksi GPS 6.0 protein p53 normal (WT) dengan tiap varian mutasi.

FORMAT INPUT (satu tabel panjang, satu baris = satu pasangan situs-kinase):
    variant, threshold, position, residue, kinase, score, cutoff
  - variant   : "WT", "R175H", "Y220C", "R273H", ...
  - threshold : nama threshold GPS (mis. "High", "Medium", "Low")
  - position  : posisi asam amino, mulai dari 1 (sama dengan FASTA)
  - residue   : S / T / Y (satu huruf)
  - kinase    : nama kinase hasil prediksi
  - score     : skor GPS untuk pasangan situs-kinase itu
  - cutoff    : cutoff GPS untuk pasangan itu
  Sebuah baris dianggap "lolos" bila score >= cutoff.
  Baris yang tidak lolos boleh ada (lebih bagus) atau tidak ada di tabel.

DEFINISI METRIK (kunci pasangan = position + kinase, pada threshold yang sama):
  retained      : lolos di WT dan lolos di mutan
  gained        : tidak lolos di WT (tidak ada / di bawah cutoff) tapi lolos di mutan
  lost          : lolos di WT, tidak ada sama sekali di tabel mutan
  below_cutoff  : lolos di WT, ada di mutan tetapi skor < cutoff
                  (hanya bisa terdeteksi bila tabel mutan menyimpan baris di bawah cutoff)
  delta_score   : score_mutan - score_WT, untuk pasangan yang ada di kedua tabel
  mutated_site  : True bila posisi itu adalah posisi mutasi itu sendiri

Semua fungsi menerima/mengembalikan pandas DataFrame atau matplotlib Figure,
supaya mudah dipanggil dari Streamlit (st.dataframe / st.pyplot).
"""

from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

REQUIRED_COLUMNS = ["variant", "threshold", "position", "residue", "kinase", "score", "cutoff"]
EPS = 1e-6  # |Δ score| di bawah ini dianggap identik (selisih numerik, GPS melaporkan 4 desimal)
STATUS_ORDER = ["retained", "gained", "lost", "below_cutoff"]

# Palet (kategorikal 1-4 dari palet referensi; status dipilih agar mudah dibedakan)
STATUS_COLORS = {
    "retained": "#9c9c9c",
    "gained": "#257de0",
    "lost": "#ec4647",
    "below_cutoff": "#f2a600",
}
STATUS_MARKERS = {"retained": "o", "gained": "^", "lost": "v", "below_cutoff": "s"}
STATUS_LABELS = {
    "retained": "Tetap",
    "gained": "Muncul",
    "lost": "Hilang",
    "below_cutoff": "Di bawah cutoff",
}
VARIANT_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


# Loading & validation
def load_table(path_or_df) -> pd.DataFrame:
    """Baca CSV (atau DataFrame), cek kolom, rapikan tipe data, tambah kolom 'passed'."""
    df = pd.read_csv(path_or_df) if not isinstance(path_or_df, pd.DataFrame) else path_or_df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ada: {missing}. Harus ada: {REQUIRED_COLUMNS}")
    df = df[REQUIRED_COLUMNS].copy()
    for c in ["variant", "threshold", "residue", "kinase"]:
        df[c] = df[c].astype(str).str.strip()
    df["residue"] = df["residue"].str.upper()
    # GPS menulis kinase sebagai path "Group/Family/.../NAMA"; pakai segmen terakhir (ATM, CHK1, ...)
    # agar label grafik ringkas. Path asli disimpan di kolom kinase_path.
    df["kinase_path"] = df["kinase"]
    df["kinase"] = df["kinase"].str.split("/").str[-1]
    df["position"] = df["position"].astype(int)
    df["score"] = df["score"].astype(float)
    df["cutoff"] = df["cutoff"].astype(float)
    bad = df[~df["residue"].isin(list("STY"))]
    if len(bad):
        raise ValueError(f"Residue selain S/T/Y ditemukan:\n{bad.head()}")
    if (df["position"] < 1).any():
        raise ValueError("Posisi harus mulai dari 1.")
    if "WT" not in set(df["variant"]):
        raise ValueError("Tabel tidak memuat variant 'WT'.")
    dup = df.duplicated(["variant", "threshold", "position", "kinase"])
    if dup.any():
        raise ValueError(f"Ada pasangan (variant, threshold, position, kinase) ganda:\n{df[dup].head()}")
    clash = df.groupby("kinase")["kinase_path"].nunique()
    if (clash > 1).any():
        raise ValueError(f"Nama pendek kinase bentrok untuk path berbeda: {list(clash[clash > 1].index)}")
    df["passed"] = df["score"] >= df["cutoff"]
    return df.reset_index(drop=True)


def mutation_position(variant: str) -> int | None:
    """'R175H' -> 175. 'WT' -> None."""
    m = re.fullmatch(r"[A-Z](\d+)[A-Z]", variant)
    return int(m.group(1)) if m else None


def get_variants(df: pd.DataFrame) -> list[str]:
    return [v for v in df["variant"].unique() if v != "WT"]


# Pairwise comparison WT vs satu mutan
def compare_to_wt(df: pd.DataFrame, variant: str, threshold: str) -> pd.DataFrame:
    """
    Satu baris per pasangan (position, kinase) yang relevan (lolos di WT atau di mutan).
    Kolom: position, residue, kinase, score_wt, score_mut, cutoff_wt, cutoff_mut,
           delta_score, status, mutated_site
    """
    sub = df[df["threshold"] == threshold]
    if sub.empty:
        raise ValueError(f"Threshold '{threshold}' tidak ada di tabel.")
    wt = sub[sub["variant"] == "WT"]
    mut = sub[sub["variant"] == variant]
    if mut.empty:
        raise ValueError(f"Varian '{variant}' tidak ada pada threshold '{threshold}'.")

    key = ["position", "kinase"]
    m = wt[key + ["residue", "score", "cutoff", "passed"]].merge(
        mut[key + ["residue", "score", "cutoff", "passed"]],
        on=key, how="outer", suffixes=("_wt", "_mut"),
    )
    m["residue"] = m["residue_wt"].fillna(m["residue_mut"])
    m["passed_wt"] = m["passed_wt"].eq(True)    # NaN (pasangan tidak ada) -> False
    m["passed_mut"] = m["passed_mut"].eq(True)

    def status(r):
        if r.passed_wt and r.passed_mut:
            return "retained"
        if r.passed_mut and not r.passed_wt:
            return "gained"
        if r.passed_wt and pd.isna(r.score_mut):
            return "lost"
        if r.passed_wt and not r.passed_mut:
            return "below_cutoff"
        return None  # tidak lolos di keduanya -> tidak relevan

    m["status"] = m.apply(status, axis=1)
    m = m[m["status"].notna()].copy()
    m["delta_score"] = m["score_mut"] - m["score_wt"]
    mp = mutation_position(variant)
    m["mutated_site"] = m["position"] == mp if mp else False
    m["dist_to_mutation"] = (m["position"] - mp).abs() if mp else np.nan
    m.insert(0, "threshold", threshold)
    m.insert(0, "variant", variant)
    cols = ["variant", "threshold", "position", "residue", "kinase", "score_wt", "score_mut",
            "cutoff_wt", "cutoff_mut", "delta_score", "status", "mutated_site", "dist_to_mutation"]
    return m[cols].sort_values(["position", "kinase"]).reset_index(drop=True)


def compare_all(df: pd.DataFrame, thresholds: list[str] | None = None) -> pd.DataFrame:
    """Gabungan compare_to_wt untuk semua varian x threshold."""
    thresholds = thresholds or list(df["threshold"].unique())
    parts = []
    for t in thresholds:
        have = set(df.loc[df["threshold"] == t, "variant"])
        for v in get_variants(df):
            if v in have and "WT" in have:
                parts.append(compare_to_wt(df, v, t))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# Ringkasan metrik antarjenis mutasi
def summarize_variants(df: pd.DataFrame, thresholds: list[str] | None = None) -> pd.DataFrame:
    """
    Satu baris per (variant, threshold). Metrik:
      n_wt_pairs, n_mut_pairs     : jumlah pasangan situs-kinase lolos
      retained / gained / lost / below_cutoff
      lost_at_mutated_site        : 'lost' yang terjadi di posisi mutasi (residu berubah,
                                    pasangan tidak lagi dinilai - bukan penurunan skor)
      jaccard                     : |WT ∩ mut| / |WT ∪ mut|  (1 = identik)
      impact_index                : (gained + lost + below_cutoff) / n_wt_pairs
      n_score_changed / max_abs_delta : jumlah pasangan tetap yang skornya berubah / Δ terbesar
      mean_delta_retained         : rata-rata Δ score pasangan yang tetap lolos
      mean_abs_delta_retained     : rata-rata |Δ score| (besarnya pergeseran)
      kinases_gained / lost       : kinase yang sama sekali baru / tidak lagi diprediksi
      sites_gained / lost         : posisi (bukan pasangan) yang baru / hilang
    """
    rows = []
    thresholds = thresholds or list(df["threshold"].unique())
    for t in thresholds:
        wt_pass = df[(df.variant == "WT") & (df.threshold == t) & df.passed]
        for v in get_variants(df):
            if df[(df.variant == v) & (df.threshold == t)].empty:
                continue
            c = compare_to_wt(df, v, t)
            mut_pass = df[(df.variant == v) & (df.threshold == t) & df.passed]
            n_wt, n_mut = len(wt_pass), len(mut_pass)
            cnt = c["status"].value_counts()
            ret = c[c.status == "retained"]
            wt_pairs = set(zip(wt_pass.position, wt_pass.kinase))
            mut_pairs = set(zip(mut_pass.position, mut_pass.kinase))
            union = wt_pairs | mut_pairs
            wt_sites, mut_sites = set(wt_pass.position), set(mut_pass.position)
            wt_k, mut_k = set(wt_pass.kinase), set(mut_pass.kinase)
            n_changed = int(cnt.get("gained", 0) + cnt.get("lost", 0) + cnt.get("below_cutoff", 0))
            rows.append({
                "variant": v, "threshold": t,
                "n_wt_pairs": n_wt, "n_mut_pairs": n_mut,
                "retained": int(cnt.get("retained", 0)),
                "gained": int(cnt.get("gained", 0)),
                "lost": int(cnt.get("lost", 0)),
                "below_cutoff": int(cnt.get("below_cutoff", 0)),
                "lost_at_mutated_site": int(((c.status == "lost") & c.mutated_site).sum()),
                "jaccard": round(len(wt_pairs & mut_pairs) / len(union), 3) if union else np.nan,
                "impact_index": round(n_changed / n_wt, 3) if n_wt else np.nan,
                "n_score_changed": int((ret["delta_score"].abs() > EPS).sum()),
                "max_abs_delta": float(f"{ret['delta_score'].abs().max():.4g}") if len(ret) else np.nan,
                "mean_delta_retained": round(ret["delta_score"].mean(), 6) if len(ret) else np.nan,
                "mean_abs_delta_retained": round(ret["delta_score"].abs().mean(), 6) if len(ret) else np.nan,
                "kinases_gained": ", ".join(sorted(mut_k - wt_k)) or "-",
                "kinases_lost": ", ".join(sorted(wt_k - mut_k)) or "-",
                "sites_gained": ", ".join(map(str, sorted(mut_sites - wt_sites))) or "-",
                "sites_lost": ", ".join(map(str, sorted(wt_sites - mut_sites))) or "-",
            })
    return pd.DataFrame(rows)


def kinase_change_table(df: pd.DataFrame, variant: str, threshold: str) -> pd.DataFrame:
    """Jumlah situs per kinase di WT vs mutan, plus selisihnya (pasangan yang lolos)."""
    p = df[(df.threshold == threshold) & df.passed]
    wt = p[p.variant == "WT"].groupby("kinase").size().rename("n_sites_wt")
    mu = p[p.variant == variant].groupby("kinase").size().rename("n_sites_mut")
    out = pd.concat([wt, mu], axis=1).fillna(0).astype(int)
    out["change"] = out["n_sites_mut"] - out["n_sites_wt"]
    out.insert(0, "variant", variant)
    out.insert(1, "threshold", threshold)
    return out.sort_values("change").reset_index().rename(columns={"index": "kinase"})


def impact_matrix(df: pd.DataFrame, threshold: str, by: str = "position",
                  bin_size: int = 20) -> pd.DataFrame:
    """
    Matriks untuk heatmap: baris = varian, kolom = bin posisi (by='position')
    atau kinase (by='kinase'). Nilai = jumlah pasangan yang berubah
    (gained + lost + below_cutoff). 'retained' tidak dihitung.
    """
    parts = []
    for v in get_variants(df):
        if df[(df.variant == v) & (df.threshold == threshold)].empty:
            continue
        c = compare_to_wt(df, v, threshold)
        c = c[c.status != "retained"].copy()
        parts.append(c)
    if not parts:
        return pd.DataFrame()
    c = pd.concat(parts)
    if by == "kinase":
        mat = c.pivot_table(index="variant", columns="kinase", values="position", aggfunc="count", fill_value=0)
    else:
        n = int(df["position"].max())
        n = max(n, 393)  # panjang p53 kanonik; kolom heatmap tetap sama walau data sedikit
        edges = list(range(1, n + 1, bin_size))
        c["bin"] = pd.cut(c["position"], bins=[e - 1 for e in edges] + [n],
                          labels=[f"{e}-{min(e + bin_size - 1, n)}" for e in edges], right=True)
        mat = c.pivot_table(index="variant", columns="bin", values="position", aggfunc="count",
                            fill_value=0, observed=False)
    return mat.reindex([v for v in get_variants(df) if v in mat.index])


# Visualisasi (semua mengembalikan matplotlib Figure -> st.pyplot(fig))
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_color(MUTED)


def plot_impact_heatmap(df: pd.DataFrame, threshold: str, by: str = "position", bin_size: int = 20):
    """Mutation impact heatmap: varian x (bin posisi | kinase), isi = jumlah pasangan berubah."""
    mat = impact_matrix(df, threshold, by=by, bin_size=bin_size)
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * max(len(mat.columns), 6)), 1.0 + 0.7 * max(len(mat), 1)))
    if mat.empty:
        ax.text(0.5, 0.5, "Tidak ada data", ha="center", va="center")
        ax.axis("off")
        return fig
    im = ax.imshow(mat.values, aspect="auto", cmap="Blues", vmin=0)
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=60 if by == "position" else 30, ha="right", fontsize=8)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index)
    vmax = mat.values.max() or 1
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = int(mat.values[i, j])
            if val:
                ax.text(j, i, val, ha="center", va="center", fontsize=8,
                        color="white" if val > 0.55 * vmax else TEXT)
    ax.set_xlabel("Bin posisi (aa)" if by == "position" else "Kinase")
    ax.set_title(f"Mutation impact heatmap - threshold {threshold}", loc="left", color=TEXT, fontsize=11)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Pasangan situs-kinase berubah", color=MUTED, fontsize=8)
    cb.outline.set_visible(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    return fig


def plot_score_changes(df: pd.DataFrame, variant: str, threshold: str, top_n: int = 25):
    """Grafik perubahan skor (Δ) untuk pasangan situs-kinase yang ada di WT dan mutan."""
    c = compare_to_wt(df, variant, threshold)
    n_both = int(c.delta_score.notna().sum())
    c = c[c.delta_score.abs() > EPS].copy()
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.28 * min(len(c), top_n) + 1.2)))
    if c.empty:
        ax.text(0.5, 0.5, f"{variant}: skor {n_both} pasangan bersama identik dengan WT", ha="center", va="center")
        ax.axis("off")
        return fig
    c["abs"] = c.delta_score.abs()
    c = c.sort_values("abs", ascending=False).head(top_n).sort_values("delta_score")
    labels = [f"{r.residue}{r.position} · {r.kinase}" for r in c.itertuples()]
    colors = [STATUS_COLORS["gained"] if d > 0 else STATUS_COLORS["lost"] for d in c.delta_score]
    ax.barh(labels, c.delta_score, color=colors, height=0.6)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Δ score (mutan − WT)")
    ax.set_title(f"Perubahan skor {variant} vs WT - threshold {threshold}", loc="left", color=TEXT, fontsize=11, pad=18)
    ax.text(0, 1.03, f"{len(c)} dari {n_both} pasangan bersama berubah skornya; sisanya identik",
            transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(handles=[Line2D([0], [0], marker="s", ls="", color=STATUS_COLORS["gained"], label="Naik"),
                       Line2D([0], [0], marker="s", ls="", color=STATUS_COLORS["lost"], label="Turun")],
              frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_site_map(df: pd.DataFrame, threshold: str, protein_length: int | None = None):
    """
    Phosphorylation site map: satu jalur per varian sepanjang protein.
    WT = situs lolos. Varian = status perubahan (tetap/muncul/hilang/di bawah cutoff).
    Posisi mutasi ditandai garis putus-putus.
    """
    protein_length = protein_length or int(df["position"].max())
    variants = ["WT"] + [v for v in get_variants(df) if not df[(df.variant == v) & (df.threshold == threshold)].empty]
    fig, ax = plt.subplots(figsize=(10, 0.9 + 0.8 * len(variants)))
    for i, v in enumerate(variants):
        y = len(variants) - 1 - i
        ax.hlines(y, 1, protein_length, color=GRID, lw=6, zorder=1)
        if v == "WT":
            sites = df[(df.variant == "WT") & (df.threshold == threshold) & df.passed]
            sites = sites.drop_duplicates("position")
            ax.scatter(sites.position, [y] * len(sites), s=28, c=STATUS_COLORS["retained"],
                       marker="o", edgecolors="white", linewidths=0.8, zorder=3)
        else:
            c = compare_to_wt(df, v, threshold).drop_duplicates(["position", "status"])
            for s in STATUS_ORDER:
                d = c[c.status == s]
                if len(d):
                    ax.scatter(d.position, [y] * len(d), s=34, c=STATUS_COLORS[s], marker=STATUS_MARKERS[s],
                               edgecolors="white", linewidths=0.8, zorder=3)
            mp = mutation_position(v)
            if mp:
                ax.vlines(mp, y - 0.38, y + 0.38, color=TEXT, lw=1, ls=(0, (3, 2)), zorder=2)
                ax.text(mp, y + 0.42, v, ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(variants)))
    ax.set_yticklabels(variants[::-1])
    ax.set_ylim(-0.6, len(variants) - 0.2)
    ax.set_xlim(0, protein_length + 1)
    ax.set_xlabel("Posisi asam amino")
    ax.set_title(f"Phosphorylation site map - threshold {threshold}", loc="left", color=TEXT, fontsize=11)
    handles = [Line2D([0], [0], marker=STATUS_MARKERS[s], ls="", color=STATUS_COLORS[s], label=STATUS_LABELS[s],
                      markeredgecolor="white") for s in STATUS_ORDER]
    ax.legend(handles=handles, frameon=False, ncol=4, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    _style(ax)
    fig.tight_layout()
    return fig


def plot_kinase_distribution(df: pd.DataFrame, threshold: str):
    """Distribusi kinase: jumlah situs lolos per kinase, WT vs tiap varian (grouped bar)."""
    p = df[(df.threshold == threshold) & df.passed]
    order = ["WT"] + [v for v in get_variants(df) if v in set(p.variant)]
    tab = p.groupby(["kinase", "variant"]).size().unstack(fill_value=0).reindex(columns=order, fill_value=0)
    tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(tab) + 2), 4))
    n = len(order)
    w = 0.8 / n
    x = np.arange(len(tab))
    colors = {"WT": "#9c9c9c", **{v: VARIANT_COLORS[i % len(VARIANT_COLORS)] for i, v in enumerate(order[1:])}}
    for i, v in enumerate(order):
        ax.bar(x + (i - (n - 1) / 2) * w, tab[v], width=w * 0.9, color=colors[v], label=v)
    ax.set_xticks(x)
    ax.set_xticklabels(tab.index, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Jumlah situs lolos cutoff")
    ax.set_ylim(0, max(tab.values.max() * 1.25, 1))
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_title(f"Distribusi kinase - threshold {threshold}", loc="left", color=TEXT, fontsize=11)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=n)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_variant_comparison(summary: pd.DataFrame, threshold: str):
    """Perbandingan antarjenis mutasi: tumpukan muncul/hilang/di bawah cutoff + impact_index."""
    s = summary[summary.threshold == threshold].set_index("variant")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bottom = np.zeros(len(s))
    for key in ["gained", "lost", "below_cutoff"]:
        ax.bar(s.index, s[key], bottom=bottom, color=STATUS_COLORS[key], label=STATUS_LABELS[key],
               width=0.55, edgecolor="white", linewidth=1.5)
        bottom += s[key].values
    for i, (v, row) in enumerate(s.iterrows()):
        ax.text(i, bottom[i] + 0.2, f"impact {row.impact_index:.2f}", ha="center", fontsize=8, color=MUTED)
    ax.set_ylabel("Pasangan situs-kinase berubah")
    ax.set_title(f"Dampak antarvarian - threshold {threshold}", loc="left", color=TEXT, fontsize=11)
    ax.set_ylim(0, max(bottom.max() * 1.2, 1))
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _style(ax)
    fig.tight_layout()
    return fig


# Insight otomatis (teks)
def auto_insights(df: pd.DataFrame, threshold: str) -> list[str]:
    s = summarize_variants(df, [threshold])
    out = []
    if s.empty:
        return out
    top = s.sort_values("impact_index", ascending=False).iloc[0]
    out.append(f"[{threshold}] Varian dengan perubahan prediksi terbesar: {top.variant} "
               f"(impact_index {top.impact_index}, {top.gained} muncul, {top.lost} hilang, "
               f"{top.below_cutoff} di bawah cutoff dari {top.n_wt_pairs} pasangan WT).")
    for r in s.itertuples():
        mp = mutation_position(r.variant)
        txt = f"[{threshold}] {r.variant}: Jaccard {r.jaccard}; {r.n_score_changed} pasangan tetap berubah skornya (|Δ| maks {r.max_abs_delta:.3g})."
        if r.kinases_lost != "-":
            txt += f" Kinase tidak lagi diprediksi: {r.kinases_lost}."
        if r.kinases_gained != "-":
            txt += f" Kinase baru: {r.kinases_gained}."
        if mp:
            c = compare_to_wt(df, r.variant, threshold)
            at = c[c.mutated_site]
            if len(at):
                txt += f" Di posisi mutasi ({mp}) {len(at)} pasangan berubah."
        out.append(txt)
    return out
