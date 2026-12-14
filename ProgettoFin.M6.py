import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class TabularDataEngine:
    def __init__(self):
        self.num_cols = []
        self.cat_cols = []
        self.preprocessor = None
        self.original_dtypes = {}
        self.is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        self.original_dtypes = df.dtypes.to_dict()
        self.num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        transformers = []
        if self.num_cols:
            num_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", MinMaxScaler(feature_range=(0, 1)))
            ])
            transformers.append(("num", num_pipeline, self.num_cols))

        if self.cat_cols:
            cat_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
            ])
            transformers.append(("cat", cat_pipeline, self.cat_cols))

        self.preprocessor = ColumnTransformer(transformers=transformers)
        processed_data = self.preprocessor.fit_transform(df)
        self.is_fitted = True
        return processed_data.astype(np.float32)

    def inverse_transform(self, synthetic_array: np.ndarray) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("Il DataEngine non è ancora stato addestrato (fit).")

        reconstructed_parts = {}
        idx = 0

        # Ricostruzione variabili numeriche
        if self.num_cols:
            num_len = len(self.num_cols)
            num_scaled = synthetic_array[:, idx:idx + num_len]
            scaler = self.preprocessor.named_transformers_["num"].named_steps["scaler"]
            num_inv = scaler.inverse_transform(num_scaled)

            for i, col in enumerate(self.num_cols):
                col_data = num_inv[:, i]
                # Ripristina interi se la colonna originale era intera
                if pd.api.types.is_integer_dtype(self.original_dtypes[col]):
                    col_data = np.round(col_data).astype(int)
                reconstructed_parts[col] = col_data
            idx += num_len

        if self.cat_cols:
            ohe = self.preprocessor.named_transformers_["cat"].named_steps["onehot"]
            for i, col in enumerate(self.cat_cols):
                categories = ohe.categories_[i]
                cat_len = len(categories)
                cat_probs = synthetic_array[:, idx:idx + cat_len]
                chosen_indices = np.argmax(cat_probs, axis=1)
                reconstructed_parts[col] = categories[chosen_indices]
                idx += cat_len

            #Ordinecolonne
        ordered_cols = [c for c in self.original_dtypes.keys() if c in reconstructed_parts]
        return pd.DataFrame(reconstructed_parts)[ordered_cols]


    import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances


class TabularVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16, hidden_dims: list = [128, 64]):
        super(TabularVAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder
        encoder_layers = []
        in_d = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(in_d, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2)
            ])
            in_d = h_dim
        self.encoder = nn.Sequential(*encoder_layers)

        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        # Decoder
        decoder_layers = []
        in_d = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(in_d, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2)
            ])
            in_d = h_dim
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        decoder_layers.append(nn.Sigmoid())  
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x: torch.Tensor):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar


def vae_loss_function(recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = 0.05):
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction="sum") / x.size(0)
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return recon_loss + beta * kl_div, recon_loss.item(), kl_div.item()


def train_vae(
    data: np.ndarray,
    latent_dim: int = 16,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    beta: float = 0.05
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = TensorDataset(torch.tensor(data, dtype=torch.float32))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=len(data) > batch_size)

    model = TabularVAE(input_dim=data.shape[1], latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"total_loss": [], "recon_loss": [], "kl_loss": []}
    model.train()

    for epoch in range(epochs):
        ep_total, ep_recon, ep_kl = 0.0, 0.0, 0.0
        for (batch_x,) in dataloader:
            if batch_x.size(0) < 2:  
                continue
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon_x, mu, logvar = model(batch_x)
            loss, r_loss, k_loss = vae_loss_function(recon_x, batch_x, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()

            ep_total += loss.item()
            ep_recon += r_loss
            ep_kl += k_loss

        n_batches = max(1, len(dataloader))
        history["total_loss"].append(ep_total / n_batches)
        history["recon_loss"].append(ep_recon / n_batches)
        history["kl_loss"].append(ep_kl / n_batches)

    return model, history


def generate_synthetic_array(model: TabularVAE, num_samples: int) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, model.latent_dim).to(device)
        generated = model.decode(z).cpu().numpy()
    return generated


def check_privacy(real_scaled: np.ndarray, synth_scaled: np.ndarray, threshold: float = 1e-4) -> dict:
 
    r_sub = real_scaled[:2000]
    s_sub = synth_scaled[:2000]
    dists = pairwise_distances(s_sub, r_sub, metric="euclidean")
    min_dists = dists.min(axis=1)

    exact_matches = int(np.sum(min_dists < threshold))
    return {
        "exact_matches_count": exact_matches,
        "mean_min_distance": float(np.mean(min_dists)),
        "min_distance_overall": float(np.min(min_dists)),
        "privacy_passed": exact_matches == 0
    }


import io
import re
import base64
import contextlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from openai import OpenAI


class NaturalLanguageAnalyst:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def _build_system_prompt(self, df: pd.DataFrame) -> str:
        schema_lines = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            sample_vals = df[col].dropna().unique()[:4].tolist()
            schema_lines.append(f"- `{col}` (tipo: {dtype}, esempi: {sample_vals})")
        schema_str = "\n".join(schema_lines)

        return f"""Sei un Data Scientist esperto incaricato di analizzare un dataset sintetico anonimo tramite Python.
Il dataset è già caricato in memoria nella variabile `df` (un DataFrame pandas).

Struttura del dataset `df` ({len(df)} righe, {len(df.columns)} colonne):
{schema_str}

Regole:
1. Genera SOLO codice Python eseguibile racchiuso in un singolo blocco ```python ... ```.
2. Usa esclusivamente `df`, `pd`, `np`, `plt`, `sns` (già importati). Non importare `os`, `sys`, `subprocess` o moduli di rete/filesystem.
3. Usa `print(...)` per stampare i risultati numerici o testuali chiave che rispondono alla domanda dell'utente.
4. Se la richiesta riguarda distribuzioni, correlazioni, confronti o trend, crea un grafico chiaro e leggibile con `plt.figure(figsize=(8, 4.5))` e `plt.tight_layout()`. Non chiamare `plt.show()`.
"""

    def _extract_code(self, response_text: str) -> str:
        match = re.search(r"```python\s*(.*?)\s*```", response_text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return response_text.strip()

    def _is_code_safe(self, code: str) -> bool:
        forbidden = [
            "import os", "import sys", "subprocess", "eval(", "exec(",
            "open(", "__import__", "shutil", "socket", "requests"
        ]
        return not any(token in code for token in forbidden)

    def analyze(self, df: pd.DataFrame, user_question: str) -> dict:
        system_prompt = self._build_system_prompt(df)

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_question}
            ],
            temperature=0.1
        )
        raw_reply = completion.choices[0].message.content
        code = self._extract_code(raw_reply)

        if not self._is_code_safe(code):
            return {
                "success": False,
                "error": "Il codice generato contiene istruzioni non consentite per motivi di sicurezza.",
                "code": code,
                "text_output": "",
                "image_base64": None
            }
        plt.close("all")
        stdout_buffer = io.StringIO()
        safe_globals = {
            "__builtins__": {
                "print": print, "len": len, "range": range, "round": round,
                "min": min, "max": max, "sum": sum, "abs": abs, "float": float,
                "int": int, "str": str, "list": list, "dict": dict, "zip": zip,
                "enumerate": enumerate, "sorted": sorted
            },
            "df": df.copy(),
            "pd": pd,
            "np": np,
            "plt": plt,
            "sns": sns
        }

        try:
            with contextlib.redirect_stdout(stdout_buffer):
                exec(code, safe_globals, {})

            image_base64 = None
            if plt.get_fignums():
                img_buffer = io.BytesIO()
                plt.savefig(img_buffer, format="png", dpi=150, bbox_inches="tight")
                img_buffer.seek(0)
                image_base64 = base64.b64encode(img_buffer.read()).decode("utf-8")
                plt.close("all")

            return {
                "success": True,
                "code": code,
                "text_output": stdout_buffer.getvalue().strip(),
                "image_base64": image_base64,
                "error": None
            }
        except Exception as e:
            plt.close("all")
            return {
                "success": False,
                "code": code,
                "text_output": stdout_buffer.getvalue().strip(),
                "image_base64": None,
                "error": str(e)
            }


import io
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from data_engine import TabularDataEngine
from vae_model import train_vae, generate_synthetic_array, check_privacy
from llm_analyst import NaturalLanguageAnalyst

app = FastAPI(title="Synthetic Data Sandbox API (VAE Edition)")

state = {
    "real_df": None,
    "scaled_real": None,
    "engine": None,
    "vae_model": None,
    "synthetic_df": None,
    "scaled_synth": None
}


class TrainRequest(BaseModel):
    latent_dim: int = 16
    epochs: int = 80
    batch_size: int = 64
    lr: float = 0.001
    beta: float = 0.05


class GenerateRequest(BaseModel):
    num_samples: int = 500


class AnalyzeRequest(BaseModel):
    api_key: str
    question: str
    model: str = "gpt-4o-mini"


@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Caricare un file in formato CSV.")

    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    if df.empty or len(df) < 10:
        raise HTTPException(status_code=400, detail="Il dataset deve contenere almeno 10 righe.")

    engine = TabularDataEngine()
    scaled_data = engine.fit_transform(df)

    state["real_df"] = df
    state["scaled_real"] = scaled_data
    state["engine"] = engine
    state["vae_model"] = None
    state["synthetic_df"] = None

    return {
        "message": "Dataset caricato e preprocessato con successo.",
        "rows": len(df),
        "columns": list(df.columns),
        "num_cols": engine.num_cols,
        "cat_cols": engine.cat_cols,
        "encoded_dim": int(scaled_data.shape[1]),
        "preview": df.head(5).fillna("").to_dict(orient="records")
    }


@app.post("/train")
def train_model(req: TrainRequest):
    if state["scaled_real"] is None:
        raise HTTPException(status_code=400, detail="Nessun dataset caricato. Chiama prima /upload.")

    model, history = train_vae(
        data=state["scaled_real"],
        latent_dim=req.latent_dim,
        epochs=req.epochs,
        batch_size=req.batch_size,
        lr=req.lr,
        beta=req.beta
    )
    state["vae_model"] = model

    return {
        "message": "Addestramento VAE completato.",
        "final_loss": round(history["total_loss"][-1], 4),
        "history": history
    }


@app.post("/generate")
def generate_data(req: GenerateRequest):
    if state["vae_model"] is None or state["engine"] is None:
        raise HTTPException(status_code=400, detail="Modello VAE non addestrato. Chiama prima /train.")

    synth_scaled = generate_synthetic_array(state["vae_model"], num_samples=req.num_samples)
    synth_df = state["engine"].inverse_transform(synth_scaled)

    state["scaled_synth"] = synth_scaled
    state["synthetic_df"] = synth_df

    privacy_report = check_privacy(state["scaled_real"], synth_scaled)

    return {
        "message": f"Generati {req.num_samples} record sintetici.",
        "privacy_report": privacy_report,
        "synthetic_preview": synth_df.head(10).fillna("").to_dict(orient="records"),
        "synthetic_full": synth_df.fillna("").to_dict(orient="records")
    }


@app.get("/download")
def download_synthetic_csv():
    if state["synthetic_df"] is None:
        raise HTTPException(status_code=400, detail="Nessun dato sintetico generato.")

    stream = io.StringIO()
    state["synthetic_df"].to_csv(stream, index=False)
    response = StreamingResponse(iter([stream.getvalue()]), media_type="text/csv")
    response.headers["Content-Disposition"] = "attachment; filename=synthetic_dataset.csv"
    return response


@app.post("/analyze")
def analyze_synthetic(req: AnalyzeRequest):
    if state["synthetic_df"] is None:
        raise HTTPException(status_code=400, detail="Genera prima il dataset sintetico.")
    if not req.api_key:
        raise HTTPException(status_code=400, detail="Inserisci una OpenAI API Key valida.")

    analyst = NaturalLanguageAnalyst(api_key=req.api_key, model=req.model)
    result = analyst.analyze(state["synthetic_df"], req.question)
    return result

import base64
import requests
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Synthetic Data Sandbox (VAE)", layout="wide")
st.title("Synthetic Data Sandbox — VAE Edition")
st.caption("Generazione tabellare privacy-preserving con PyTorch VAE e analisi in linguaggio naturale.")

for key, default in [
    ("real_df", None),
    ("synth_df", None),
    ("privacy_report", None),
    ("train_history", None),
    ("chat_history", [])
]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("1. Caricamento Dati")
    uploaded_file = st.file_uploader("Carica dataset sensibile (.csv)", type=["csv"])

    if uploaded_file is not None and st.button("Invia al Data Engine", use_container_width=True):
        with st.spinner("Preprocessing e codifica in corso..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
            res = requests.post(f"/upload", files=files)
            if res.status_code == 200:
                uploaded_file.seek(0)
                st.session_state["real_df"] = pd.read_csv(uploaded_file)
                st.session_state["synth_df"] = None
                info = res.json()
                st.success(f"Caricato! {info['rows']} righe | Dim. codificata: {info['encoded_dim']}")
            else:
                st.error(res.json().get("detail", "Errore upload"))

   if st.button("Addestra Modello VAE", type="primary", use_container_width=True):
        if st.session_state["real_df"] is None:
            st.warning("Carica prima un file CSV.")
        else:
            with st.spinner("Addestramento PyTorch VAE in corso..."):
                payload = {
                    "latent_dim": latent_dim,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "beta": beta
                }
                res = requests.post(f"/train", json=payload)
                if res.status_code == 200:
                    data = res.json()
                    st.session_state["train_history"] = data["history"]
                    st.success(f"Training completato! Loss finale: {data['final_loss']}")
                else:
                    st.error(res.json().get("detail", "Errore training"))

    st.divider()
    st.header("3. Generazione Sintetica")
    num_samples = st.number_input("Numero record da generare", min_value=50, max_value=10000, value=500, step=50)
    if st.button("Genera Dataset Sintetico", use_container_width=True):
        with st.spinner("Campionamento dallo spazio latente..."):
            res = requests.post(f"/generate", json={"num_samples": int(num_samples)})
            if res.status_code == 200:
                data = res.json()
                st.session_state["synth_df"] = pd.DataFrame(data["synthetic_full"])
                st.session_state["privacy_report"] = data["privacy_report"]
                st.success("Dataset sintetico pronto!")
            else:
                st.error(res.json().get("detail", "Errore generazione"))

    st.divider()
    st.header("4. OpenAI API Key")
    openai_key = st.text_input("Inserisci la tua API Key", type="password", placeholder="sk-...")

tab1, tab2, tab3 = st.tabs([
    "Confronto Reale vs Sintetico",
    "Validazione Statistica & Privacy",
    "Natural Language Analyst (LLM)"
])

with tab1:
    if st.session_state["train_history"]:
        with st.expander("Curva di Apprendimento VAE (Loss)", expanded=False):
            hist_df = pd.DataFrame(st.session_state["train_history"])
            st.line_chart(hist_df)

    col_real, col_synth = st.columns(2)
    with col_real:
        st.subheader("Dataset Reale (Originale)")
        if st.session_state["real_df"] is not None:
            st.dataframe(st.session_state["real_df"].head(15), use_container_width=True)
            st.write("**Statistiche Descrittive (Reale):**")
            st.dataframe(st.session_state["real_df"].describe().round(2), use_container_width=True)
        else:
            st.info("Carica un CSV dalla barra laterale per iniziare.")

    with col_synth:
        st.subheader("Dataset Sintetico (Anonimo)")
        if st.session_state["synth_df"] is not None:
            st.dataframe(st.session_state["synth_df"].head(15), use_container_width=True)
            st.write("**Statistiche Descrittive (Sintetico):**")
            st.dataframe(st.session_state["synth_df"].describe().round(2), use_container_width=True)

            csv_bytes = st.session_state["synth_df"].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Scarica Dataset Sintetico (.csv)",
                data=csv_bytes,
                file_name="synthetic_dataset.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.info("Addestra il VAE e clicca su 'Genera Dataset Sintetico'.")

with tab2:
    if st.session_state["real_df"] is not None and st.session_state["synth_df"] is not None:
        real_df = st.session_state["real_df"]
        synth_df = st.session_state["synth_df"]

        st.subheader("Privacy Check (Verifica Anti-Overfitting)")
        priv = st.session_state["privacy_report"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Record Identici Rilevati", priv["exact_matches_count"])
        m2.metric("Distanza Euclidea Media (NN)", f"{priv['mean_min_distance']:.4f}")
        m3.metric("Stato Privacy", "SUPERATO" if priv["privacy_passed"] else "ATTENZIONE")

        st.divider()

        st.subheader("Confronto Distribuzioni per Variabile")
        num_cols = real_df.select_dtypes(include="number").columns.tolist()
        if num_cols:
            selected_col = st.selectbox("Seleziona variabile numerica da confrontare:", num_cols)
            fig_dist, ax_dist = plt.subplots(figsize=(9, 4))
            sns.kdeplot(real_df[selected_col].dropna(), label="Reale", fill=True, ax=ax_dist, color="#1f77b4")
            sns.kdeplot(synth_df[selected_col].dropna(), label="Sintetico", fill=True, ax=ax_dist, color="#ff7f0e")
            ax_dist.set_title(f"Distribuzione: {selected_col} (Reale vs Sintetico)")
            ax_dist.legend()
            st.pyplot(fig_dist)
    else:
        st.info("Genera prima i dati sintetici per visualizzare le metriche di qualità e privacy.")

with tab3:
    st.subheader("Interroga il Dataset Sintetico in Linguaggio Naturale")
    if st.session_state["synth_df"] is None:
        st.info("Genera prima il dataset sintetico per abilitare l'analista AI.")
    else:
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg.get("code"):
                    with st.expander("Codice Python eseguito"):
                        st.code(msg["code"], language="python")
                if msg.get("text_output"):
                    st.text(msg["text_output"])
                if msg.get("image_base64"):
                    st.image(base64.b64decode(msg["image_base64"]))

        prompt = st.chat_input("Es. Mostrami la distribuzione dell'età o la correlazione tra due colonne...")
        if prompt:
            if not openai_key:
                st.error("Inserisci la OpenAI API Key nella barra laterale.")
            else:
                st.session_state["chat_history"].append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.write(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("L'analista AI sta scrivendo ed eseguendo il codice..."):
                        res = requests.post(
                            f"/analyze",
                            json={"api_key": openai_key, "question": prompt}
                        )
                        if res.status_code == 200:
                            ans = res.json()
                            if ans["success"]:
                                st.write("Analisi completata sui dati sintetici:")
                                with st.expander("Codice Python eseguito"):
                                    st.code(ans["code"], language="python")
                                if ans["text_output"]:
                                    st.code(ans["text_output"], language="text")
                                if ans["image_base64"]:
                                    st.image(base64.b64decode(ans["image_base64"]))

                                st.session_state["chat_history"].append({
                                    "role": "assistant",
                                    "content": "Analisi completata sui dati sintetici:",
                                    "code": ans["code"],
                                    "text_output": ans["text_output"],
                                    "image_base64": ans["image_base64"]
                                })
                            else:
                                st.error(f"Errore durante l'esecuzione: {ans['error']}")
                                st.code(ans["code"], language="python")
                        else:
                            st.error(res.json().get("detail", "Errore API"))