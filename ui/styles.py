"""Inline CSS for the Betting Edge Streamlit UI."""

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;}

/* Header */
.be-header{font-size:2.6rem;font-weight:800;background:linear-gradient(135deg,#00D2FF,#7B2FFF,#FF0080);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;text-align:center;
  letter-spacing:-0.5px;margin-bottom:4px;}
.be-subtitle{text-align:center;color:#8B8F97;font-size:.9rem;margin-bottom:1.4rem;}

/* Gradient card */
.gc-wrapper{padding:2px;border-radius:14px;margin-bottom:1.1rem;
  display:flex;flex-direction:column;}
.gc-inner{background:rgba(14,17,23,.97);border-radius:12px;padding:22px 26px;
  flex:1;display:flex;flex-direction:column;}
.card-title{font-size:.7rem;font-weight:700;text-transform:uppercase;letter-spacing:1.3px;
  color:#8B8F97;margin-bottom:14px;border-bottom:1px solid rgba(255,255,255,.07);padding-bottom:10px;}

/* Equal-height cards inside Streamlit column rows */
div[data-testid="stHorizontalBlock"]{align-items:stretch!important;}
div[data-testid="column"]{display:flex!important;flex-direction:column!important;}
div[data-testid="column"]>div[data-testid="stVerticalBlock"]{flex:1!important;display:flex!important;flex-direction:column!important;}
div[data-testid="column"] .gc-wrapper{flex:1!important;}

/* Metric rows */
.card-metric-row{display:flex;flex-wrap:wrap;gap:14px;margin-bottom:10px;}
.card-metric{flex:1;min-width:110px;}
.cm-label{font-size:.68rem;color:#8B8F97;text-transform:uppercase;letter-spacing:.8px;margin-bottom:4px;}
.cm-value{font-size:1.75rem;font-weight:700;color:#fff;line-height:1.05;}
.cm-value.xl{font-size:2.1rem;}
.cm-value.pos{color:#00E676;}
.cm-value.neg{color:#FF5252;}
.cm-value.warn{color:#FFB300;}
.cm-value.mute{color:#8B8F97;}
.cm-sub{font-size:.7rem;color:#8B8F97;margin-top:3px;}

/* Tags */
.ctag{display:inline-block;padding:3px 11px;border-radius:100px;font-size:.7rem;font-weight:600;letter-spacing:.4px;}
.ctag-safe{background:rgba(0,230,118,.13);color:#00E676;}
.ctag-value{background:rgba(255,179,0,.13);color:#FFB300;}
.ctag-high{background:rgba(255,82,82,.13);color:#FF5252;}
.ctag-blocked{background:rgba(255,82,82,.18);color:#FF5252;}
.ctag-pass{background:rgba(0,230,118,.13);color:#00E676;}
.ctag-fail{background:rgba(255,82,82,.13);color:#FF5252;}
.ctag-neutral{background:rgba(139,143,151,.13);color:#8B8F97;}
.ctag-info{background:rgba(0,210,255,.13);color:#00D2FF;}

/* Recommendation text */
.rec-text{font-size:.95rem;line-height:1.7;color:#E8EAED;}
.info-strip{background:rgba(0,210,255,.07);border-left:3px solid #00D2FF;
  padding:10px 16px;border-radius:0 8px 8px 0;color:#8B8F97;font-size:.83rem;margin:8px 0;}

/* VS badge */
.vs-badge{font-size:1.5rem;font-weight:800;text-align:center;
  background:linear-gradient(135deg,#00D2FF,#7B2FFF);-webkit-background-clip:text;
  -webkit-text-fill-color:transparent;}

/* Stat strip */
.stat-strip{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:8px;}
.stat-item{flex:1;min-width:110px;padding:14px 18px;background:rgba(255,255,255,.04);
  border-radius:10px;border:1px solid rgba(255,255,255,.07);}
.stat-num{font-size:1.9rem;font-weight:700;color:#fff;}
.stat-lbl{font-size:.68rem;color:#8B8F97;text-transform:uppercase;letter-spacing:.8px;}

/* Buttons */
.stButton>button{border-radius:10px!important;font-weight:600!important;
  letter-spacing:.3px!important;transition:opacity .2s!important;}
.stButton>button:hover{opacity:.85!important;}

/* Metric widget tweak */
div[data-testid="stMetric"]{background:rgba(255,255,255,.03);border-radius:10px;
  padding:12px 16px;border:1px solid rgba(255,255,255,.06);}

/* Hide hamburger menu and Streamlit footer for clean public-facing UI */
#MainMenu{visibility:hidden;}
footer{visibility:hidden;}
</style>
"""


def apply_styles() -> None:
    import streamlit as st

    st.markdown(APP_CSS, unsafe_allow_html=True)
