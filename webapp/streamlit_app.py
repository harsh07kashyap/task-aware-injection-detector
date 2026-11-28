"""Permanent demo website on Streamlit Community Cloud (free).

The trained model is too big for the git repo, so it lives as a file
attached to a GitHub Release (tapid_model.zip, made by scripts/pack_model.py).
The app downloads it once at start-up.

Run locally:
  MODEL_DIR=outputs/quick streamlit run webapp/streamlit_app.py
"""

import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tapid.app import (ABOUT_MD, AUTHOR, EXAMPLES, GITHUB, RESULTS_MD, _card, flow_diagram,  # noqa: E402
                       render, results_table)
from tapid.guard import InjectionGuard  # noqa: E402

MODEL_URL = os.environ.get("MODEL_URL", f"{GITHUB}/releases/download/model-v1/tapid_model.zip")
CACHE = Path.home() / ".cache" / "tapid_model"


def model_dir() -> str:
    if os.environ.get("MODEL_DIR"):
        return os.environ["MODEL_DIR"]
    if not (CACHE / "detector.pt").exists():
        with urllib.request.urlopen(MODEL_URL, timeout=600) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(CACHE)
    return str(CACHE)


@st.cache_resource(show_spinner="Loading the model (only on the first visit, about a minute)…")
def load_guard():
    return InjectionGuard(model_dir(), device="cpu")


def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


st.set_page_config(page_title="Prompt Injection Guard", page_icon="🛡️", layout="wide")
html("<h1 style='margin-bottom:0'>🛡️ Prompt Injection Guard</h1>"
     "<p style='font-size:17px;opacity:.75;margin-top:4px'>Finds instructions hidden inside documents "
     "before an AI chatbot reads them.</p>")

guard = load_guard()
try_tab, how_tab, res_tab = st.tabs(["Try it", "How it works", "Results"])

with try_tab:
    st.write("Type a **question** a user might ask and paste a **document** the chatbot would read "
             "(a web page, email, review…), then press **Check**. Or start from an example.")
    labels = ["(write my own)"] + [label for label, _, _ in EXAMPLES]
    pick = st.selectbox("Examples", labels, index=1)
    q0, d0 = ("", "") if pick == labels[0] else next((q, d) for label, q, d in EXAMPLES if label == pick)

    left, right = st.columns([5, 6], gap="large")
    with left:
        task = st.text_area("User's question", q0, height=80, key=f"q-{pick}",
                            placeholder="e.g. What is the refund window?")
        chunk = st.text_area("Document the chatbot will read (untrusted)", d0, height=220, key=f"d-{pick}",
                             placeholder="Paste any text here…")
        go = st.button("Check", type="primary", use_container_width=True)
    with right:
        if go and chunk.strip():
            res = guard.check(task, chunk)
            html(render(res, chunk))
            seen = ("(nothing: the document was blocked)" if res.action == "block"
                    else res.text or "(nothing left after removing the hidden instruction)")
            st.text_area("What the AI assistant will actually see", seen, height=130, disabled=True)
        elif go:
            html(_card("<i>Paste a document first.</i>"))
        else:
            html(_card("<span style='color:#57606a'>Press <b>Check</b> to see the result here.</span>"))

with how_tab:
    html(flow_diagram())
    st.markdown(ABOUT_MD)

with res_tab:
    st.write("Tested on data the model **never saw during training**.")
    html(results_table())
    st.markdown(RESULTS_MD)

html(f"<div style='text-align:center;opacity:.6;font-size:13px;margin-top:24px'>{AUTHOR} · IIIT Ranchi · "
     f"<a href='{GITHUB}'>source code</a> · thresholds τ₁ = {guard.tau1:.3f}, τ₂ = {guard.tau2:.3f}</div>")
