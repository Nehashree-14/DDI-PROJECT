

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import networkx as nx
from predict import predict_interaction, get_top_dangerous_drugs

# ---------------- CONFIG ----------------
st.set_page_config(page_title="DDI Intelligence", layout="wide", page_icon="⬡")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background-color: #050812 !important;
    color: #E8EDF5;
    font-family: 'Syne', sans-serif;
}

[data-testid="stSidebar"] { display: none; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }

/* ---- HERO HEADER ---- */
.hero-wrap {
    position: relative;
    text-align: center;
    padding: 60px 20px 40px;
    overflow: hidden;
}
.hero-wrap::before {
    content: '';
    position: absolute;
    inset: 0;
    background:
        radial-gradient(ellipse 60% 50% at 50% 0%, rgba(0,212,255,0.12) 0%, transparent 70%),
        radial-gradient(ellipse 40% 30% at 20% 80%, rgba(120,40,255,0.08) 0%, transparent 60%);
    pointer-events: none;
}
.hero-badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #00D4FF;
    border: 1px solid rgba(0,212,255,0.3);
    padding: 5px 14px;
    border-radius: 20px;
    margin-bottom: 18px;
    background: rgba(0,212,255,0.05);
}
.hero-title {
    font-size: clamp(32px, 5vw, 58px);
    font-weight: 800;
    letter-spacing: -1px;
    line-height: 1.1;
    margin: 0 0 12px;
    background: linear-gradient(135deg, #FFFFFF 30%, #00D4FF 70%, #7828FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub {
    font-size: 15px;
    color: rgba(232,237,245,0.5);
    letter-spacing: 0.3px;
    margin: 0;
    font-family: 'Space Mono', monospace;
}
 
/* ---- NAV ---- */
.nav-bar {
    display: flex;
    justify-content: center;
    gap: 8px;
    margin: 24px 0 40px;
}
 
/* ---- SECTION TITLE ---- */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: #00D4FF;
    margin-bottom: 6px;
}
.section-title {
    font-size: 26px;
    font-weight: 800;
    color: #FFFFFF;
    margin: 0 0 28px;
}
 
/* ---- DANGER CARD ---- */
.danger-card {
    position: relative;
    padding: 20px 22px;
    border-radius: 14px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    margin-bottom: 10px;
    transition: border-color 0.25s, background 0.25s;
    overflow: hidden;
}
.danger-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    background: linear-gradient(180deg, #FF4D6D, #FF9A3C);
    border-radius: 3px 0 0 3px;
}
.danger-card:hover {
    border-color: rgba(255,77,109,0.3);
    background: rgba(255,77,109,0.04);
}
.danger-drugs {
    font-size: 16px;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 4px;
}
.danger-drugs span {
    color: #FF4D6D;
}
.danger-score {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: rgba(232,237,245,0.45);
    letter-spacing: 1px;
}
.rank-pill {
    position: absolute;
    right: 18px;
    top: 50%;
    transform: translateY(-50%);
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: rgba(255,77,109,0.7);
    border: 1px solid rgba(255,77,109,0.2);
    padding: 3px 10px;
    border-radius: 20px;
}
 
/* ---- METRIC CARD ---- */
.metric-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 22px 20px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.metric-card::after {
    content: '';
    position: absolute;
    top: 0; left: 20%; right: 20%;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,212,255,0.4), transparent);
}
.metric-label {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: rgba(232,237,245,0.4);
    margin-bottom: 8px;
}
.metric-value {
    font-size: 30px;
    font-weight: 800;
    background: linear-gradient(135deg, #00D4FF, #7828FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
 
/* ---- RESULT BOX ---- */
.result-box {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 28px;
    margin: 20px 0;
}
.reasoning-box {
    background: rgba(0,212,255,0.04);
    border: 1px solid rgba(0,212,255,0.12);
    border-radius: 14px;
    padding: 22px;
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    color: rgba(232,237,245,0.75);
    line-height: 1.7;
}
 
/* ---- HISTORY CARD ---- */
.hist-card {
    padding: 18px 22px;
    border-radius: 14px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 14px;
}
.hist-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
}
.hist-drugs { font-weight: 700; font-size: 15px; color: #FFF; }
.hist-meta {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: rgba(232,237,245,0.4);
    margin-top: 3px;
}
.risk-pill {
    margin-left: auto;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 1px;
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 700;
    flex-shrink: 0;
}
 
/* ---- STREAMLIT OVERRIDES ---- */
div[data-testid="stSelectbox"] label,
div[data-testid="stSelectbox"] > div { color: #E8EDF5 !important; }
 
.stSelectbox > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #E8EDF5 !important;
}
 
button[data-testid="baseButton-secondary"],
button[data-testid="baseButton-primary"] {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #E8EDF5 !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    transition: all 0.2s !important;
}
button[data-testid="baseButton-secondary"]:hover,
button[data-testid="baseButton-primary"]:hover {
    background: rgba(0,212,255,0.1) !important;
    border-color: rgba(0,212,255,0.3) !important;
    color: #00D4FF !important;
}

.stAlert { border-radius: 12px !important; }

footer { visibility: hidden; }

div[data-testid="stSpinner"] > div {
    border-top-color: #00D4FF !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------
for key, default in [("page","home"),("drug1",""),("drug2",""),("history",[])]:
    if key not in st.session_state:
        st.session_state[key] = default

# ---------------- HERO HEADER ----------------
st.markdown("""
<div class="hero-wrap">
    <div class="hero-badge">⬡ AI-Powered Analysis</div>
    <h1 class="hero-title">Drug Interaction<br>Intelligence</h1>
    <p class="hero-sub">GNN + GAT · Molecular Feature Analysis · Real-time Risk Scoring</p>
</div>
""", unsafe_allow_html=True)

# ---------------- NAV ----------------
c1, c2, c3, c4, c5 = st.columns([2,1,1,1,2])
with c2:
    if st.button("⬡  Home"):
        st.session_state.page = "home"; st.rerun()
with c3:
    if st.button("◈  Predict"):
        st.session_state.page = "predict"; st.rerun()
with c4:
    if st.button("◷  History"):
        st.session_state.page = "history"; st.rerun()

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

# ===================== HOME =====================
if st.session_state.page == "home":
    st.markdown("""
    <div class="section-label">Risk Intelligence</div>
    <div class="section-title">Top Dangerous Combinations</div>
    """, unsafe_allow_html=True)

    with st.spinner("Scanning drug network..."):
        top = get_top_dangerous_drugs()

    left, right = st.columns([3, 2], gap="large")

    with left:
        for i, (d1, d2, score) in enumerate(top):
            rank = ["①","②","③","④","⑤","⑥","⑦","⑧","⑨","⑩"][i] if i < 10 else f"#{i+1}"
            st.markdown(f"""
            <div class="danger-card">
                <div class="danger-drugs">{d1} <span>+</span> {d2}</div>
                <div class="danger-score">RISK INDEX · {round(score,4)}</div>
                <div class="rank-pill">{rank}</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"Analyze →", key=f"btn_{i}"):
                st.session_state.drug1 = d1
                st.session_state.drug2 = d2
                st.session_state.page = "predict"
                st.rerun()
 
    with right:
        # Professional horizontal bar chart of top dangers
        if top:
            labels = [f"{d1[:12]}…+{d2[:10]}…" if len(d1)+len(d2) > 22 else f"{d1} + {d2}" for d1, d2, _ in top]
            scores = [round(s, 4) for _, _, s in top]
 
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=scores,
                y=labels,
                orientation='h',
                marker=dict(
                    color=scores,
                    colorscale=[[0, '#FF9A3C'], [0.5, '#FF4D6D'], [1, '#9B1DFF']],
                    showscale=False,
                    line=dict(width=0),
                ),
                text=[f"{s:.4f}" for s in scores],
                textposition='outside',
                textfont=dict(family='Space Mono', size=10, color='rgba(232,237,245,0.6)'),
                hovertemplate='<b>%{y}</b><br>Risk: %{x:.4f}<extra></extra>',
            ))
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(family='Syne, sans-serif', color='rgba(232,237,245,0.7)'),
                margin=dict(l=0, r=60, t=10, b=10),
                height=420,
                xaxis=dict(
                    showgrid=True,
                    gridcolor='rgba(255,255,255,0.05)',
                    zeroline=False,
                    showline=False,
                    tickfont=dict(family='Space Mono', size=9),
                    range=[0, max(scores)*1.2],
                ),
                yaxis=dict(
                    showgrid=False,
                    zeroline=False,
                    showline=False,
                    tickfont=dict(family='Space Mono', size=9),
                    autorange='reversed',
                ),
                bargap=0.35,
            )
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
 
# ===================== PREDICTION =====================
elif st.session_state.page == "predict":
    st.markdown("""
    <div class="section-label">Analysis Engine</div>
    <div class="section-title">Predict Drug Interaction</div>
    """, unsafe_allow_html=True)
 
    df = pd.read_csv("final_drug_data_clean.csv")
    drug_list = df["Drug_Name_x"].dropna().unique().tolist() if "Drug_Name_x" in df.columns else df["drug_name"].dropna().unique().tolist()
 
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("<div style='font-family:Space Mono;font-size:11px;letter-spacing:2px;color:rgba(232,237,245,0.4);margin-bottom:6px;'>COMPOUND A</div>", unsafe_allow_html=True)
        d1 = st.selectbox("Drug 1", drug_list, label_visibility="collapsed",
                          index=drug_list.index(st.session_state.drug1) if st.session_state.drug1 in drug_list else 0)
    with col2:
        st.markdown("<div style='font-family:Space Mono;font-size:11px;letter-spacing:2px;color:rgba(232,237,245,0.4);margin-bottom:6px;'>COMPOUND B</div>", unsafe_allow_html=True)
        d2 = st.selectbox("Drug 2", drug_list, label_visibility="collapsed",
                          index=drug_list.index(st.session_state.drug2) if st.session_state.drug2 in drug_list else 1)
 
    st.session_state.drug1 = d1
    st.session_state.drug2 = d2
 
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
 
    _, btn_col, _ = st.columns([1,1,1])
    with btn_col:
        run = st.button("⬡ Run Interaction Analysis", use_container_width=True)
 
    if run:
        score, risk, msg, influence = predict_interaction(d1, d2)
 
        if score is None:
            st.error("⚠ Invalid drug selection — please try different compounds.")
        else:
            safety = round((1 - score) * 100, 2)
            confidence = round(abs(score - 0.5) * 2 * 100, 2)
 
            # Metrics row
            st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3, gap="medium")
            with m1:
                st.markdown(f"""<div class="metric-card">
                    <div class="metric-label">Risk Score</div>
                    <div class="metric-value">{round(score,4)}</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                st.markdown(f"""<div class="metric-card">
                    <div class="metric-label">Safety Index</div>
                    <div class="metric-value">{safety}%</div>
                </div>""", unsafe_allow_html=True)
            with m3:
                st.markdown(f"""<div class="metric-card">
                    <div class="metric-label">Confidence</div>
                    <div class="metric-value">{confidence}%</div>
                </div>""", unsafe_allow_html=True)
 
            st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
 
            # --- PROFESSIONAL GAUGE + NETWORK side by side ---
            g_col, n_col = st.columns([1, 1], gap="large")
 
            with g_col:
                st.markdown("<div class='section-label' style='margin-bottom:12px'>RISK GAUGE</div>", unsafe_allow_html=True)
 
                risk_color = "#22C55E" if risk == "Low" else ("#F59E0B" if risk == "Medium" else "#EF4444")
                bar_color  = "#22C55E" if risk == "Low" else ("#F59E0B" if risk == "Medium" else "#EF4444")
 
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=round(score, 4),
                    delta={'reference': 0.5, 'increasing': {'color': '#EF4444'}, 'decreasing': {'color': '#22C55E'}},
                    number={
                        'font': {'size': 40, 'family': 'Space Mono', 'color': risk_color},
                        'suffix': ""
                    },
                    gauge={
                        'axis': {
                            'range': [0, 1],
                            'tickwidth': 1,
                            'tickcolor': 'rgba(255,255,255,0.15)',
                            'tickfont': {'family': 'Space Mono', 'size': 9, 'color': 'rgba(232,237,245,0.4)'},
                            'nticks': 6,
                        },
                        'bar': {'color': bar_color, 'thickness': 0.25},
                        'bgcolor': 'rgba(0,0,0,0)',
                        'borderwidth': 0,
                        'steps': [
                            {'range': [0.0, 0.4], 'color': 'rgba(34,197,94,0.08)'},
                            {'range': [0.4, 0.7], 'color': 'rgba(245,158,11,0.08)'},
                            {'range': [0.7, 1.0], 'color': 'rgba(239,68,68,0.08)'},
                        ],
                        'threshold': {
                            'line': {'color': risk_color, 'width': 3},
                            'thickness': 0.85,
                            'value': score
                        }
                    },
                    title={
                        'text': f"<span style='font-family:Space Mono;font-size:11px;letter-spacing:2px;color:rgba(232,237,245,0.4)'>{risk.upper()} RISK</span>",
                        'font': {'size': 12}
                    }
                ))
                fig_gauge.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(family='Syne'),
                    height=290,
                    margin=dict(l=20, r=20, t=20, b=10),
                )
                st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
 
            with n_col:
                st.markdown("<div class='section-label' style='margin-bottom:12px'>INTERACTION NETWORK</div>", unsafe_allow_html=True)
 
                # Build network with history context
                G = nx.Graph()
                G.add_node(d1, type='drug')
                G.add_node(d2, type='drug')
                G.add_edge(d1, d2, weight=score)
 
                # Add recent history nodes for context
                recent = st.session_state.history[-4:] if len(st.session_state.history) >= 1 else []
                for h_d1, h_d2, h_s, _ in recent:
                    if h_d1 not in G.nodes: G.add_node(h_d1, type='history')
                    if h_d2 not in G.nodes: G.add_node(h_d2, type='history')
                    G.add_edge(h_d1, h_d2, weight=h_s)
 
                pos = nx.spring_layout(G, seed=42, k=2.5)
 
                edge_x, edge_y = [], []
                for u, v in G.edges():
                    x0, y0 = pos[u]; x1, y1 = pos[v]
                    edge_x += [x0, x1, None]; edge_y += [y0, y1, None]
 
                # Color edges by weight
                edge_colors = []
                edge_widths = []
                for u, v, d in G.edges(data=True):
                    w = d.get('weight', 0.5)
                    if u in [d1, d2] and v in [d1, d2]:
                        edge_colors.append(risk_color)
                        edge_widths.append(3)
                    else:
                        edge_colors.append('rgba(255,255,255,0.1)')
                        edge_widths.append(1)
 
                fig_net = go.Figure()
 
                # Draw each edge individually for color control
                for (u, v, ed), ec, ew in zip(G.edges(data=True), edge_colors, edge_widths):
                    x0, y0 = pos[u]; x1, y1 = pos[v]
                    fig_net.add_trace(go.Scatter(
                        x=[x0, x1], y=[y0, y1], mode='lines',
                        line=dict(color=ec, width=ew),
                        hoverinfo='none', showlegend=False
                    ))
 
                # Node styling
                node_x = [pos[n][0] for n in G.nodes()]
                node_y = [pos[n][1] for n in G.nodes()]
                node_labels = list(G.nodes())
                node_colors = []
                node_sizes = []
                for n in G.nodes():
                    if n in [d1, d2]:
                        node_colors.append(risk_color)
                        node_sizes.append(22)
                    else:
                        node_colors.append('rgba(232,237,245,0.25)')
                        node_sizes.append(12)
 
                fig_net.add_trace(go.Scatter(
                    x=node_x, y=node_y, mode='markers+text',
                    marker=dict(
                        size=node_sizes, color=node_colors,
                        line=dict(width=2, color='rgba(255,255,255,0.15)'),
                    ),
                    text=node_labels,
                    textposition='top center',
                    textfont=dict(family='Space Mono', size=9, color='rgba(232,237,245,0.7)'),
                    hovertemplate='<b>%{text}</b><extra></extra>',
                    showlegend=False
                ))
 
                # Edge weight annotation on main edge
                mid_x = (pos[d1][0] + pos[d2][0]) / 2
                mid_y = (pos[d1][1] + pos[d2][1]) / 2
                fig_net.add_annotation(
                    x=mid_x, y=mid_y,
                    text=f"<span style='font-family:Space Mono;font-size:10px'>{round(score,3)}</span>",
                    showarrow=False,
                    bgcolor='rgba(5,8,18,0.8)',
                    bordercolor=risk_color,
                    borderwidth=1,
                    borderpad=5,
                    font=dict(color=risk_color, size=11, family='Space Mono'),
                )
 
                fig_net.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    height=290,
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                )
                st.plotly_chart(fig_net, use_container_width=True, config={'displayModeBar': False})
 
            # Influence factors
            st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
            st.markdown("<div class='section-label'>INFLUENCE FACTORS</div>", unsafe_allow_html=True)
            st.write(influence)
 
            # Risk alert
            st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
            if risk == "Low":
                st.success(f"✓  {msg}")
            elif risk == "Medium":
                st.warning(f"⚠  {msg}")
            else:
                st.error(f"✕  {msg}")
 
            # Reasoning box
            st.markdown(f"""
            <div class="reasoning-box" style="margin-top:20px;">
                <div style="font-size:10px;letter-spacing:3px;color:rgba(0,212,255,0.6);margin-bottom:12px;">MODEL REASONING</div>
                ◈ &nbsp;Molecular feature similarity analysis<br>
                ◈ &nbsp;Graph structure relationship mapping<br>
                ◈ &nbsp;GNN-based learned embeddings<br><br>
                <span style="color:rgba(232,237,245,0.6);">Final verdict →</span>&nbsp;
                <span style="color:#FFFFFF;font-weight:700;">{msg}</span>
            </div>
            """, unsafe_allow_html=True)
 
            st.session_state.history.append((d1, d2, score, risk))
 
# ===================== HISTORY =====================
elif st.session_state.page == "history":
    st.markdown("""
    <div class="section-label">Session Log</div>
    <div class="section-title">Recent Predictions</div>
    """, unsafe_allow_html=True)
 
    if not st.session_state.history:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;color:rgba(232,237,245,0.3);font-family:Space Mono;font-size:13px;letter-spacing:1px;">
            NO PREDICTIONS YET<br><br>
            <span style="font-size:11px;">Run an interaction analysis to see results here</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        for d1, d2, s, r in reversed(st.session_state.history[-8:]):
            dot_color = "#22C55E" if r == "Low" else ("#F59E0B" if r == "Medium" else "#EF4444")
            pill_bg   = "rgba(34,197,94,0.1)" if r == "Low" else ("rgba(245,158,11,0.1)" if r == "Medium" else "rgba(239,68,68,0.1)")
            pill_border = dot_color
            st.markdown(f"""
            <div class="hist-card">
                <div class="hist-dot" style="background:{dot_color};box-shadow:0 0 6px {dot_color}"></div>
                <div>
                    <div class="hist-drugs">{d1} + {d2}</div>
                    <div class="hist-meta">SCORE · {round(s,4)}</div>
                </div>
                <div class="risk-pill" style="background:{pill_bg};color:{dot_color};border:1px solid {pill_border}40">{r.upper()}</div>
            </div>
            """, unsafe_allow_html=True)
 
        # Mini summary chart
        if len(st.session_state.history) > 1:
            st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
            st.markdown("<div class='section-label'>SCORE TREND</div>", unsafe_allow_html=True)
 
            hist_data = st.session_state.history[-10:]
            x_labels = [f"{h[0][:8]}…+{h[1][:8]}…" for h in hist_data]
            y_vals   = [h[2] for h in hist_data]
            colors   = ["#22C55E" if h[3]=="Low" else ("#F59E0B" if h[3]=="Medium" else "#EF4444") for h in hist_data]
 
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Scatter(
                x=list(range(len(y_vals))), y=y_vals,
                mode='lines+markers',
                line=dict(color='rgba(0,212,255,0.4)', width=2, dash='dot'),
                marker=dict(size=10, color=colors, line=dict(width=2, color='rgba(5,8,18,0.8)')),
                text=x_labels,
                hovertemplate='<b>%{text}</b><br>Score: %{y:.4f}<extra></extra>',
                showlegend=False
            ))
            fig_hist.add_hline(y=0.4, line=dict(color='rgba(245,158,11,0.3)', dash='dot', width=1))
            fig_hist.add_hline(y=0.7, line=dict(color='rgba(239,68,68,0.3)', dash='dot', width=1))
            fig_hist.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=220,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(
                    showgrid=True, gridcolor='rgba(255,255,255,0.05)',
                    zeroline=False, range=[0,1],
                    tickfont=dict(family='Space Mono', size=9, color='rgba(232,237,245,0.4)')
                ),
            )
            st.plotly_chart(fig_hist, use_container_width=True, config={'displayModeBar': False})
 
# ---------------- FOOTER ----------------
st.markdown("""
<div style="margin-top:60px;padding:24px 0 10px;border-top:1px solid rgba(255,255,255,0.06);text-align:center;">
    <span style="font-family:Space Mono;font-size:10px;letter-spacing:3px;color:rgba(232,237,245,0.25);">
        ⬡ DDI INTELLIGENCE · GNN + GAT · MOLECULAR ANALYSIS
    </span>
</div>
""", unsafe_allow_html=True)