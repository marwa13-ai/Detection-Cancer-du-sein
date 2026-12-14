"""Analyse d'images histologiques du sein (patchs H&E) — lancer : streamlit run app.py"""
import base64
import html
import io
import tempfile
import zipfile
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit import config

for cle, val in {"base": "dark", "primaryColor": "#FF5C93", "backgroundColor": "#0D0A1C",
                 "secondaryBackgroundColor": "#1A1533", "textColor": "#ECE8F1"}.items():
    config.set_option(f"theme.{cle}", val)

st.set_page_config(page_title="HistoScan", page_icon="🔬", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@500;700&family=Outfit:wght@300;400;600&display=swap');
.stApp {background:radial-gradient(900px 600px at 85% -5%,#4a1d6b88,transparent),
  radial-gradient(700px 500px at -10% 40%,#7a1f5455,transparent),#0D0A1C}
header, footer {visibility:hidden}
.block-container {max-width:1100px;padding-top:2rem}
.stApp p, .stApp label {font-family:'Outfit',sans-serif}
h1,h2,h3,.titre {font-family:'Unbounded',sans-serif !important}
.hero {display:flex;align-items:center;justify-content:space-between;gap:30px;flex-wrap:wrap;margin-bottom:28px}
.hero h1 {font-size:clamp(2.4rem,7vw,4.6rem);padding:0;line-height:1.05;
  background:linear-gradient(100deg,#fff 25%,#FF8DB5 60%,#9D7BFF);-webkit-background-clip:text;color:transparent}
.hero p {font-size:1.15rem;color:#B9B1D6;max-width:520px}
.oculaire {width:210px;height:210px;border-radius:50%;border:10px solid #221b42;
  box-shadow:0 0 0 2px #FF5C9366,0 0 70px #FF5C9355,inset 0 0 45px #12002b;
  background:radial-gradient(circle at 30% 35%,#5b2a86 0 9%,transparent 10%),
   radial-gradient(circle at 66% 28%,#6d2f8f 0 6%,transparent 7%),
   radial-gradient(circle at 58% 66%,#4c1d72 0 12%,transparent 13%),
   radial-gradient(circle at 28% 70%,#fbe3ef 0 10%,transparent 11%),
   radial-gradient(circle at 80% 55%,#7b3b98 0 5%,transparent 6%),#e97aa8}
[data-testid="stFileUploaderDropzone"] {border:2px dashed #9D7BFF88;border-radius:28px;padding:34px;background:#1A153399}
[data-testid="stFileUploaderDropzone"]:hover {border-color:#FF5C93}
img.oculaire {width:210px;height:210px;object-fit:cover}
.verdict {display:flex;gap:28px;align-items:center;flex-wrap:wrap;padding:30px;border-radius:28px;
  background:#1A1533cc;border:1px solid var(--c);box-shadow:0 0 50px -18px var(--c)}
.anneau {width:150px;height:150px;border-radius:50%;display:grid;place-items:center;
  background:radial-gradient(#1A1533 62%,transparent 63%),conic-gradient(var(--c) var(--p),#2d2652 0)}
.anneau span {font:700 1.6rem 'Unbounded',sans-serif;color:#fff}
.titre {font-size:1.5rem;color:var(--c);margin-bottom:8px}
.grille {display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:24px;text-align:center}
.grille img {width:130px;height:130px;border-radius:50%;border:4px solid var(--c);box-shadow:0 0 26px -6px var(--c)}
.grille div {color:var(--c);margin-top:6px}
[data-testid="stMetric"] {background:#1A1533cc;border-radius:20px;padding:16px 20px}
.note {text-align:center;color:#8d85ad;font-size:.85rem;margin-top:40px}
</style>""", unsafe_allow_html=True)

TAILLE = 50
ROSE, VERT = "#FF5C93", "#48E0C0"
SEUIL_DEFAUT = 0.40      # choisi sur la validation : recall ~91 %, 192 cancers manqués
PART_MIN_LAME = 0.05     # une lame est « cancer » si >= 5 % de ses zones de tissu sont suspectes


@st.cache_resource
def charger_modele():
    # On reconstruit l'architecture puis on charge les poids : le fichier vient
    # d'un Keras plus récent (Colab) que celui disponible avec Python 3.10.
    couches = keras.layers
    modele = keras.Sequential([
        keras.Input((50, 50, 3)),
        couches.Conv2D(32, 3, activation="relu"), couches.MaxPooling2D(),
        couches.Conv2D(64, 3, activation="relu"), couches.MaxPooling2D(),
        couches.Conv2D(64, 3, activation="relu"),
        couches.Flatten(),
        couches.Dense(64, activation="relu"), couches.Dropout(0.5),
        couches.Dense(1, activation="sigmoid"),
    ])
    with zipfile.ZipFile(Path(__file__).parent / "best_model.keras") as archive:
        with tempfile.TemporaryDirectory() as dossier:
            modele.load_weights(archive.extract("model.weights.h5", dossier))
    return modele


def predire(patchs):
    # Canaux en BGR (ordre OpenCV) puis mise à l'échelle 0-1
    x = np.stack(patchs)[..., ::-1].astype("float32") / 255.0
    return charger_modele().predict(x, batch_size=256, verbose=0).ravel()


def part_tissu(a):
    """Proportion de pixels colorés (le fond de la lame est blanc ou gris)."""
    return float(((a.max(axis=-1).astype(int) - a.min(axis=-1)) > 20).mean())


def carte_verdict(valeur, titre, couleur, texte, legende):
    st.markdown(f'''<div class="verdict" style="--c:{couleur};--p:{valeur:.0%}">
<div class="anneau"><span>{valeur:.0%}</span></div>
<div style="flex:1;min-width:220px"><div class="titre">{titre}</div>{texte}<br><small>{legende}</small></div>
</div>''', unsafe_allow_html=True)


def verdict(p, seuil):
    """Verdict binaire pour un patch : cancer détecté ou tissu sain."""
    if p >= seuil:
        titre, couleur = "Cancer détecté (carcinome IDC)", ROSE
        texte = "Le modèle repère des motifs évoquant un carcinome canalaire infiltrant."
    else:
        titre, couleur = "Tissu sain", VERT
        texte = "Aucun signe de carcinome IDC détecté dans ce patch."
    carte_verdict(p, titre, couleur, texte,
                  f"Score du modèle (probabilité de cancer) : {p:.1%} · seuil de décision : {seuil:.2f}")


def verdict_lame(suspects, total):
    """Verdict global d'une lame : cancer si au moins 5 % des zones de tissu sont suspectes."""
    part = suspects / total
    if part >= PART_MIN_LAME:
        titre, couleur = "Cancer détecté sur la lame", ROSE
        texte = f"{suspects} zones sur {total} sont classées suspectes."
    else:
        titre, couleur = "Lame saine", VERT
        texte = f"Seulement {suspects} zone(s) suspecte(s) sur {total}, sous le seuil de {PART_MIN_LAME:.0%}."
    carte_verdict(part, titre, couleur, texte,
                  "Le pourcentage est la part de zones suspectes sur la lame.")


def en_base64(a):
    tampon = io.BytesIO()
    Image.fromarray(a).resize((150, 150)).save(tampon, "PNG")
    return base64.b64encode(tampon.getvalue()).decode()


def analyser_lame(a, seuil):
    cases, patchs = [], []
    for y in range(0, a.shape[0] - TAILLE + 1, TAILLE):
        for x in range(0, a.shape[1] - TAILLE + 1, TAILLE):
            p = a[y:y + TAILLE, x:x + TAILLE]
            if part_tissu(p) >= 0.25:
                cases.append((y, x))
                patchs.append(p)
    if not patchs:
        st.warning("Aucune zone de tissu exploitable dans cette image.")
        return
    scores = predire(patchs)
    intensite = st.slider("Intensité de la carte des zones suspectes", 0.0, 1.0, 0.7)
    carte = a.astype("float32")
    for (y, x), s in zip(cases, scores):
        if s >= seuil:
            alpha = intensite * (0.45 + 0.5 * (s - seuil) / max(1 - seuil, 1e-6))
            zone = carte[y:y + TAILLE, x:x + TAILLE]
            zone[:] = (1 - alpha) * zone + alpha * np.array([255, 196, 0])
    suspects = int((scores >= seuil).sum())
    verdict_lame(suspects, len(scores))
    c1, c2, c3 = st.columns(3)
    c1.metric("Zones de tissu analysées", len(scores))
    c2.metric("Zones suspectes", suspects)
    c3.metric("Part suspecte", f"{suspects / len(scores):.1%}")
    g, d = st.columns(2)
    g.image(a, caption="Lame originale", width="stretch")
    d.image(carte.astype("uint8"), caption="Carte des zones suspectes (en jaune)", width="stretch")
    tableau = pd.DataFrame([(x, y, round(float(s), 4)) for (y, x), s in zip(cases, scores)],
                           columns=["x", "y", "score"]).sort_values("score", ascending=False)
    st.download_button("Télécharger le rapport (CSV)", tableau.to_csv(index=False), "rapport.csv", "text/csv")


st.markdown("""<div class="hero"><div><h1>HistoScan</h1>
<p>Déposez une image de tissu mammaire vue au microscope. Le modèle cherche les signes d'un carcinome canalaire infiltrant.</p></div>
<div class="oculaire"></div></div>""", unsafe_allow_html=True)

fichiers = st.file_uploader("Patchs ou lame entière (PNG, JPEG)",
                            type=["png", "jpg", "jpeg"], accept_multiple_files=True)
with st.popover("Ajuster la sensibilité"):
    seuil = st.slider("Seuil de détection", 0.20, 0.80, SEUIL_DEFAUT, 0.05,
                      help="Plus bas : moins de cancers manqués, mais plus de fausses alertes.")
if not fichiers:
    st.markdown('<div class="note">Outil pédagogique : il ne remplace pas le diagnostic d\'un médecin.</div>',
                unsafe_allow_html=True)
    st.stop()

petits = []
for f in fichiers:
    img = Image.open(f).convert("RGB")
    a = np.array(img)
    if np.mean(a.max(axis=-1).astype(int) - a.min(axis=-1)) < 6 and part_tissu(a) < 0.05:
        st.error(f"{f.name} : image sans coloration (radio ou image vide). Le modèle ne peut pas l'analyser.")
    elif max(img.size) > 150:
        st.subheader(f.name)
        with st.spinner("Analyse de la lame…"):
            analyser_lame(a, seuil)
    else:
        petits.append((f.name, np.array(img.resize((TAILLE, TAILLE)))))

if petits:
    scores = predire([a for _, a in petits])
    if len(petits) == 1:
        g, d = st.columns([1, 2])
        g.markdown(f'<img class="oculaire" src="data:image/png;base64,{en_base64(petits[0][1])}">',
                   unsafe_allow_html=True)
        with d:
            verdict(float(scores[0]), seuil)
    else:
        st.subheader(f"{len(petits)} patchs analysés")
        lentilles = "".join(
            f'<figure style="--c:{ROSE if s >= seuil else VERT};margin:0" title="{html.escape(n)}">'
            f'<img src="data:image/png;base64,{en_base64(a)}">'
            f'<div>{"Cancer" if s >= seuil else "Sain"} · {s:.0%}</div></figure>'
            for (n, a), s in zip(petits, scores))
        st.markdown(f'<div class="grille">{lentilles}</div>', unsafe_allow_html=True)
        # Si les noms contiennent class0 / class1, on compare avec la vérité
        connus = [(s >= seuil) == n.rsplit(".", 1)[0].endswith("class1")
                  for (n, _), s in zip(petits, scores) if n.rsplit(".", 1)[0].endswith(("class0", "class1"))]
        if connus:
            st.metric("Réponses correctes sur les images étiquetées", f"{sum(connus)} / {len(connus)}")

st.markdown('<div class="note">Outil pédagogique : il ne remplace pas le diagnostic d\'un médecin.</div>',
            unsafe_allow_html=True)