from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
from streamlit_drawable_canvas import st_canvas

from mnist_binary_experiment import load_model, predict_digit


MODEL_PATH = Path("artifacts/best_mnist_5_model.joblib")


st.set_page_config(
    page_title="MNIST 5-or-Not 5",
    page_icon="5",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
      :root {
        --bg: #081018;
        --panel: rgba(12, 19, 31, 0.88);
        --panel-strong: rgba(17, 27, 41, 0.98);
        --text: #eef2f7;
        --muted: #9fb0c4;
        --accent: #59d6a7;
        --accent-2: #f5b84d;
        --border: rgba(255, 255, 255, 0.10);
      }

      .stApp {
        background:
          radial-gradient(circle at top left, rgba(89, 214, 167, 0.12), transparent 28%),
          radial-gradient(circle at right, rgba(245, 184, 77, 0.11), transparent 24%),
          linear-gradient(135deg, #050a10 0%, #0c1320 48%, #101a2c 100%);
        color: var(--text);
      }

      .hero {
        padding: 1.4rem 1.5rem;
        border: 1px solid var(--border);
        border-radius: 22px;
        background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03));
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.28);
      }

      .hero h1 {
        margin: 0;
        font-size: 2.4rem;
        letter-spacing: -0.04em;
        color: var(--text);
      }

      .hero p {
        margin-top: 0.55rem;
        color: var(--muted);
        font-size: 1.02rem;
        line-height: 1.55;
      }

      .metric-card {
        padding: 1rem 1.05rem;
        border-radius: 18px;
        border: 1px solid var(--border);
        background: var(--panel);
      }

      .metric-card .label {
        color: var(--muted);
        font-size: 0.84rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
      }

      .metric-card .value {
        margin-top: 0.35rem;
        font-size: 1.35rem;
        font-weight: 700;
        color: var(--text);
      }

      .hint {
        color: var(--muted);
        font-size: 0.95rem;
      }

      .prediction-box {
        padding: 1.2rem;
        border-radius: 22px;
        border: 1px solid var(--border);
        background: var(--panel-strong);
      }

      .prediction-box .headline {
        font-size: 0.82rem;
        color: var(--muted);
        letter-spacing: 0.12em;
        text-transform: uppercase;
      }

      .prediction-box .answer {
        margin-top: 0.3rem;
        font-size: 2rem;
        line-height: 1.1;
        font-weight: 800;
      }

      .prediction-box .score {
        margin-top: 0.55rem;
        color: var(--accent);
        font-weight: 600;
      }

      div[data-testid="stAlert"] {
        border-radius: 16px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="hero">
      <h1>MNIST 5-or-Not 5</h1>
      <p>Desenhe um dígito no quadro preto. A aplicação usa a melhor pipeline exportada no notebook para decidir se a imagem representa um 5.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


col_left, col_right = st.columns([1.05, 1.15], gap="large")

with col_left:
    st.markdown(
        """
        <div class="metric-card">
          <div class="label">Modo de uso</div>
          <div class="value">Canvas interativo</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(
        """
        <div class="hint">
        1. Trace o número com a caneta branca.<br/>
        2. Clique em <b>Predict</b> para classificar.<br/>
        3. Use <b>Clear</b> para apagar e desenhar de novo.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.info(
        "A entrada é redimensionada e centralizada em 28x28 antes da predição, no mesmo formato usado no MNIST.",
        icon="ℹ️",
    )

    st.markdown(
        """
        <div class="metric-card">
          <div class="label">Modelo carregado</div>
          <div class="value">{}</div>
        </div>
        """.format(MODEL_PATH.name if MODEL_PATH.exists() else "arquivo ausente"),
        unsafe_allow_html=True,
    )

with col_right:
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 1)",
        stroke_width=18,
        stroke_color="#ffffff",
        background_color="#000000",
        height=320,
        width=320,
        drawing_mode="freedraw",
        key="mnist-canvas",
        display_toolbar=True,
    )

    button_col1, button_col2 = st.columns(2)
    predict_clicked = button_col1.button("Predict", use_container_width=True)
    clear_clicked = button_col2.button("Clear", use_container_width=True)

    if clear_clicked:
        st.rerun()

    if predict_clicked:
        if not MODEL_PATH.exists():
            st.error(f"Modelo não encontrado em {MODEL_PATH}. Execute o notebook para exportar o melhor modelo primeiro.")
        elif canvas_result.image_data is None:
            st.warning("Desenhe um dígito antes de pedir a predição.")
        else:
            model = load_model(MODEL_PATH)
            image_array = np.array(canvas_result.image_data)
            is_five, score = predict_digit(model, image_array)

            label = "É 5" if is_five else "Não é 5"
            st.markdown(
                f"""
                <div class="prediction-box">
                  <div class="headline">Resultado</div>
                  <div class="answer">{label}</div>
                  <div class="score">Score: {score:.4f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            st.caption("Se o desenho estiver muito deslocado ou muito fino, a centralização pode afetar a confiança.")
