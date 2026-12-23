from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from assignment1_data import (
    CACHE_DIR,
    DEFAULT_SEED_PROTEIN,
    REFERENCE_SPECIES,
    SEED_PROTEIN_MAP,
    load_task1_cache,
    run_task1_pipeline,
)
from assignment1_msa import (
    format_msa_block_view,
    load_task2_cache,
    run_task2_pipeline,
)
from assignment1_network import (
    CENTRALITY_COLUMNS,
    load_task3_cache,
    run_task3_pipeline,
)
from assignment1_stats import load_task5_analysis
from lab1 import render_lab1
from lab2 import render_lab2
from sequence_matching import render_sequence_matching


st.set_page_config(page_title="Protein Lab Dashboard", page_icon="🧬", layout="wide")


def load_dashboard_style():
    """Apply the shared cream-light dashboard styles once for all labs.

    The CSS pins text, surface and accent colours explicitly so nothing blends
    into the background. It is paired with .streamlit/config.toml, which feeds
    the same palette to widgets that draw themselves on a canvas (dataframe
    headers, chart scales, alerts). Run the app from this folder:
        streamlit run lab1-TEYXINYI.py
    """
    st.markdown(
        """
        <style>
        :root {
          --canvas: #FBF3DC;
          --surface: #FFFCF2;
          --surface-2: #FFF7E4;
          --ink: #2E2519;
          --body: #4A3F2F;
          --muted: #7A6A57;
          --line: rgba(146, 112, 40, 0.22);
          --cyan: #007C8C;
          --magenta: #C4146A;
          --violet: #5F35C4;
          --lime: #5E7C00;
          --mint: #0E7B4A;
          --amber: #A97500;
          --deep: #FFFCF2;
          --radius: 18px;
        }

        /* Base page canvas: cream paper with warm sunlit washes */
        .stApp {
          background-color: var(--canvas) !important;
          color: var(--ink) !important;
        }
        [data-testid="stAppViewContainer"] {
          background-color: var(--canvas) !important;
          background-image:
            radial-gradient(900px 520px at 6% -12%, rgba(255, 196, 92, 0.30), transparent 62%),
            radial-gradient(820px 480px at 98% -4%, rgba(255, 150, 199, 0.22), transparent 64%),
            radial-gradient(1000px 720px at 50% 112%, rgba(150, 120, 255, 0.14), transparent 62%);
          background-attachment: fixed !important;
        }
        [data-testid="stHeader"] {
          background: transparent !important;
        }
        #MainMenu, footer {
          visibility: hidden !important;
        }
        [data-testid="stAppDeployButton"], .stAppDeployButton {
          display: none !important;
        }
        .block-container {
          max-width: 1400px !important;
        }

        /* Typography */
        h1, h2, h3, h4, h5, h6 {
          color: var(--ink) !important;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI Variable Display", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
          letter-spacing: -0.025em !important;
        }
        h1 {
          font-weight: 800 !important;
          font-size: 2.3rem !important;
          line-height: 1.12 !important;
          padding-bottom: 0.15rem !important;
          background: linear-gradient(95deg, #007C8C 0%, #5F35C4 48%, #C4146A 100%) !important;
          -webkit-background-clip: text !important;
          background-clip: text !important;
          -webkit-text-fill-color: transparent !important;
          color: #00505C !important;
        }
        h2 { font-weight: 750 !important; font-size: 1.55rem !important; }
        h3 { font-weight: 700 !important; font-size: 1.3rem !important; margin-bottom: 0 !important; }
        h4 {
          font-weight: 700 !important;
          font-size: 1.04rem !important;
          letter-spacing: 0.005em !important;
          color: #241D13 !important;
        }
        p, [data-testid="stMarkdownContainer"] p, li, [data-testid="stMarkdownContainer"] li {
          color: var(--body) !important;
        }
        [data-testid="stMarkdownContainer"] strong, [data-testid="stMarkdownContainer"] b {
          color: #1F1911 !important;
        }
        [data-testid="stMarkdownContainer"] a {
          color: #00606E !important;
          text-decoration-color: rgba(0, 96, 110, 0.45) !important;
        }
        label, [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {
          color: #3A2F21 !important;
          font-weight: 650 !important;
          font-size: 0.9rem !important;
        }
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
          color: var(--muted) !important;
          font-size: 0.86rem !important;
        }
        [data-testid="stSpinner"] p, [data-testid="stSpinner"] div {
          color: #0B5D50 !important;
        }
        [data-testid="stTooltipIcon"] svg {
          fill: #8A7A62 !important;
          color: #8A7A62 !important;
        }

        /* Paper bento cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
          background: linear-gradient(160deg, #FFFDF6 0%, #FFF9EA 100%) !important;
          border: 1px solid var(--line) !important;
          border-radius: var(--radius) !important;
          padding: 1.25rem 1.4rem !important;
          box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.95),
            0 10px 24px rgba(146, 112, 40, 0.10) !important;
          margin-bottom: 1rem !important;
        }

        /* Accent metric cards: coloured shadow on hover */
        [data-testid="stMetric"] {
          --accent: #007C8C;
          background: linear-gradient(165deg, #FFFDF7 0%, #FFF8E8 100%) !important;
          border: 1px solid rgba(146, 112, 40, 0.18) !important;
          border-top: 3px solid var(--accent) !important;
          border-radius: 16px !important;
          padding: 1.15rem 1.3rem !important;
          min-height: 116px !important;
          display: flex !important;
          flex-direction: column !important;
          justify-content: center !important;
          box-shadow: 0 6px 16px -10px rgba(146, 112, 40, 0.55) !important;
          transition: transform 0.16s ease, box-shadow 0.16s ease !important;
        }
        [data-testid="stMetric"]:hover {
          transform: translateY(-3px) !important;
          box-shadow:
            0 16px 28px -12px color-mix(in srgb, var(--accent) 70%, transparent),
            0 6px 14px rgba(146, 112, 40, 0.14) !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"],
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(1) [data-testid="stMetric"] { --accent: #007C8C; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"],
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(2) [data-testid="stMetric"] { --accent: #C4146A; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"],
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(3) [data-testid="stMetric"] { --accent: #5E7C00; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"],
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(4) [data-testid="stMetric"] { --accent: #5F35C4; }
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
          color: #6B5A44 !important;
          -webkit-text-fill-color: #6B5A44 !important;
          font-size: 0.74rem !important;
          font-weight: 700 !important;
          text-transform: uppercase !important;
          letter-spacing: 0.09em !important;
          opacity: 1 !important;
        }
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
          color: var(--accent) !important;
          -webkit-text-fill-color: var(--accent) !important;
          font-size: 1.72rem !important;
          font-weight: 800 !important;
          letter-spacing: -0.03em !important;
        }

        /* Inputs: crisp black text on light-yellow surface across all labs & tabs */
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stNumberInput"] input,
        [data-baseweb="input"] input,
        [data-baseweb="base-input"] input {
          background-color: #FFF9E4 !important;
          color: #111111 !important;
          -webkit-text-fill-color: #111111 !important;
          caret-color: #111111 !important;
          opacity: 1 !important;
          font-family: inherit !important;
        }
        div[data-testid="stTextArea"] textarea {
          font-family: "JetBrains Mono", Consolas, Monaco, "Courier New", monospace !important;
          font-size: 0.86rem !important;
          line-height: 1.55 !important;
          color: #111111 !important;
          -webkit-text-fill-color: #111111 !important;
        }
        [data-baseweb="input"],
        [data-baseweb="base-input"],
        [data-baseweb="textarea"] {
          background-color: #FFF9E4 !important;
          color: #111111 !important;
          border: 1.5px solid #4A3F2F !important;
          border-radius: 12px !important;
          transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
        }
        [data-baseweb="input"]:focus-within,
        [data-baseweb="textarea"]:focus-within,
        div[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
          border-color: var(--cyan) !important;
          box-shadow: 0 0 0 3px rgba(0, 124, 140, 0.20) !important;
        }
        input::placeholder,
        textarea::placeholder,
        [data-baseweb="input"] input::placeholder,
        [data-baseweb="textarea"] textarea::placeholder {
          color: #6E5F49 !important;
          -webkit-text-fill-color: #6E5F49 !important;
          opacity: 1 !important;
        }

        /* Selectbox surface + popover: transparent inner wrappers so selected text is always visible black */
        div[data-testid="stSelectbox"] [data-baseweb="select"],
        [data-baseweb="select"] {
          background-color: transparent !important;
        }
        div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-baseweb="select"] > div {
          background-color: #FFF9E4 !important;
          border: 1.5px solid #4A3F2F !important;
          border-radius: 12px !important;
          color: #111111 !important;
        }
        div[data-testid="stSelectbox"] [data-baseweb="select"] > div div,
        div[data-testid="stSelectbox"] [data-baseweb="select"] input,
        [data-baseweb="select"] > div div,
        [data-baseweb="select"] input {
          background-color: transparent !important;
        }
        div[data-testid="stSelectbox"] [data-baseweb="select"] *,
        [data-baseweb="select"] *,
        [data-baseweb="select"] input,
        [data-baseweb="select"] span,
        [data-baseweb="select"] div {
          color: #111111 !important;
          -webkit-text-fill-color: #111111 !important;
          caret-color: #111111 !important;
          opacity: 1 !important;
        }
        [data-baseweb="select"] svg {
          fill: #111111 !important;
          color: #111111 !important;
        }
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        ul[data-baseweb="menu"],
        [data-testid="stSelectboxVirtualDropdown"] {
          background-color: #FFF9E4 !important;
          border: 1.5px solid #4A3F2F !important;
          border-radius: 12px !important;
          box-shadow: 0 14px 28px rgba(46, 37, 25, 0.22) !important;
        }
        ul[data-baseweb="menu"] li,
        ul[data-baseweb="menu"] li *,
        [role="option"],
        [role="option"] * {
          background-color: transparent !important;
          color: #111111 !important;
          -webkit-text-fill-color: #111111 !important;
          opacity: 1 !important;
        }
        ul[data-baseweb="menu"] li:hover,
        ul[data-baseweb="menu"] li[aria-selected="true"],
        [role="option"]:hover,
        [role="option"][aria-selected="true"] {
          background-color: #F0DD9E !important;
          color: #111111 !important;
        }
        [data-testid="stCheckbox"] label,
        [data-testid="stCheckbox"] label *,
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stSlider"] [data-testid="stThumbValue"] {
          color: #111111 !important;
          -webkit-text-fill-color: #111111 !important;
        }

        /* Buttons: teal outline by default, deep fill for primary */
        div.stButton > button,
        div.stDownloadButton > button,
        div.stFormSubmitButton > button,
        [data-testid="stBaseButton-secondary"] {
          background: #FFFDF6 !important;
          color: #00606E !important;
          -webkit-text-fill-color: #00606E !important;
          border: 1.5px solid rgba(0, 124, 140, 0.45) !important;
          border-radius: 999px !important;
          padding: 0.5rem 1.4rem !important;
          font-weight: 700 !important;
          font-size: 0.92rem !important;
          line-height: 1.4 !important;
          cursor: pointer !important;
          transition: all 0.15s ease-in-out !important;
          box-shadow: 0 2px 6px rgba(146, 112, 40, 0.10) !important;
        }
        div.stButton > button *,
        div.stDownloadButton > button *,
        div.stFormSubmitButton > button *,
        [data-testid="stBaseButton-secondary"] * {
          color: #00606E !important;
          -webkit-text-fill-color: #00606E !important;
          font-weight: 700 !important;
        }
        div.stButton > button:hover,
        div.stDownloadButton > button:hover,
        div.stFormSubmitButton > button:hover,
        [data-testid="stBaseButton-secondary"]:hover {
          background: #EFF7F8 !important;
          border-color: var(--cyan) !important;
          color: #00454F !important;
          -webkit-text-fill-color: #00454F !important;
          transform: translateY(-1px) !important;
          box-shadow: 0 10px 20px -10px rgba(0, 124, 140, 0.75) !important;
        }
        div.stButton > button:hover *,
        div.stDownloadButton > button:hover *,
        div.stFormSubmitButton > button:hover *,
        [data-testid="stBaseButton-secondary"]:hover * {
          color: #00454F !important;
          -webkit-text-fill-color: #00454F !important;
        }
        div.stButton > button:active,
        div.stDownloadButton > button:active,
        div.stFormSubmitButton > button:active {
          transform: translateY(0) !important;
        }
        div.stButton > button:focus,
        div.stDownloadButton > button:focus,
        div.stFormSubmitButton > button:focus {
          outline: none !important;
          box-shadow: 0 0 0 3px rgba(0, 124, 140, 0.28) !important;
        }

        /* Primary action: deep teal fill with cream text (highest contrast) */
        div.stButton > button[data-testid="stBaseButton-primary"],
        div.stDownloadButton > button[data-testid="stBaseButton-primary"],
        div.stFormSubmitButton > button[data-testid="stBaseButton-primary"],
        [data-testid="stBaseButton-primary"] {
          background: linear-gradient(100deg, #0B7F92 0%, #0E6E80 100%) !important;
          border: 1.5px solid transparent !important;
          box-shadow: 0 8px 18px -10px rgba(11, 127, 146, 0.85) !important;
        }
        div.stButton > button[data-testid="stBaseButton-primary"] *,
        div.stDownloadButton > button[data-testid="stBaseButton-primary"] *,
        div.stFormSubmitButton > button[data-testid="stBaseButton-primary"] *,
        [data-testid="stBaseButton-primary"] *,
        div.stButton > button[data-testid="stBaseButton-primary"],
        div.stDownloadButton > button[data-testid="stBaseButton-primary"],
        div.stFormSubmitButton > button[data-testid="stBaseButton-primary"],
        [data-testid="stBaseButton-primary"] {
          color: var(--deep) !important;
          -webkit-text-fill-color: var(--deep) !important;
          font-weight: 800 !important;
        }
        div.stButton > button[data-testid="stBaseButton-primary"]:hover,
        div.stDownloadButton > button[data-testid="stBaseButton-primary"]:hover,
        div.stFormSubmitButton > button[data-testid="stBaseButton-primary"]:hover,
        [data-testid="stBaseButton-primary"]:hover {
          background: linear-gradient(100deg, #0A7284 0%, #0C5F6F 100%) !important;
          box-shadow: 0 14px 26px -10px rgba(11, 127, 146, 0.90) !important;
          transform: translateY(-1px) !important;
        }
        div.stButton > button[data-testid="stBaseButton-primary"]:hover *,
        div.stDownloadButton > button[data-testid="stBaseButton-primary"]:hover *,
        div.stFormSubmitButton > button[data-testid="stBaseButton-primary"]:hover *,
        [data-testid="stBaseButton-primary"]:hover * {
          color: var(--deep) !important;
          -webkit-text-fill-color: var(--deep) !important;
        }

        /* File uploader dropzone: cream surface with dark border & readable ink */
        [data-testid="stFileUploaderDropzone"] {
          background-color: #FFF9E4 !important;
          border: 1.5px dashed #4A3F2F !important;
          border-radius: 14px !important;
          color: #111111 !important;
        }
        [data-testid="stFileUploaderDropzone"] *,
        [data-testid="stFileUploaderFile"] * {
          color: #2E2519 !important;
          -webkit-text-fill-color: #2E2519 !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
          background: #FFFDF6 !important;
          color: #00606E !important;
          -webkit-text-fill-color: #00606E !important;
          border: 1.5px solid rgba(0, 124, 140, 0.45) !important;
          border-radius: 999px !important;
          font-weight: 700 !important;
        }

        /* Radio pills (top navigator + alignment mode) */
        [data-testid="stRadioGroup"],
        div[role="radiogroup"] {
          display: flex !important;
          flex-direction: row !important;
          flex-wrap: wrap !important;
          align-items: center !important;
          gap: 0.4rem !important;
          padding: 0.3rem !important;
          border: 1px solid rgba(146, 112, 40, 0.22) !important;
          background: rgba(255, 253, 246, 0.85) !important;
          border-radius: 999px !important;
          width: fit-content !important;
          max-width: 100% !important;
        }
        [data-testid="stRadioGroup"] > div,
        [data-testid="stRadioGroup"] > div > label {
          margin: 0 !important;
          padding: 0 !important;
          background: transparent !important;
        }
        [data-testid="stRadioGroup"] label[data-testid="stRadioOption"],
        div[role="radiogroup"] label {
          background: transparent !important;
          border: 1px solid transparent !important;
          border-radius: 999px !important;
          padding: 0.4rem 1.1rem !important;
          color: #6B5A44 !important;
          font-weight: 650 !important;
          font-size: 0.9rem !important;
          cursor: pointer !important;
          display: flex !important;
          align-items: center !important;
          justify-content: center !important;
          line-height: 1.3 !important;
          transition: background 0.15s ease, color 0.15s ease, box-shadow 0.15s ease !important;
        }
        [data-testid="stRadioGroup"] label[data-testid="stRadioOption"]:hover,
        div[role="radiogroup"] label:hover {
          background: #F5E7C6 !important;
          color: #2E2519 !important;
        }
        /* Hide the radio dot, keep the label */
        [data-testid="stRadioGroup"] label > div > div:first-child:not(:only-child),
        div[role="radiogroup"] label > div > div:first-child:not(:only-child) {
          display: none !important;
        }
        [data-testid="stRadioGroup"] label > div,
        div[role="radiogroup"] label > div {
          display: flex !important;
          align-items: center !important;
          gap: 0 !important;
          padding: 0 !important;
          margin: 0 !important;
        }
        [data-testid="stRadioGroup"] label p,
        div[role="radiogroup"] label p {
          color: inherit !important;
          -webkit-text-fill-color: currentColor !important;
          margin: 0 !important;
          padding: 0 !important;
          font-weight: inherit !important;
          font-size: inherit !important;
          line-height: 1.3 !important;
        }
        [data-testid="stRadioGroup"] label[data-selected="true"],
        [data-testid="stRadioGroup"] label:has(input:checked),
        div[role="radiogroup"] label:has(input:checked) {
          background: linear-gradient(100deg, #0B7F92 0%, #0E6E80 100%) !important;
          border-color: transparent !important;
          box-shadow: 0 8px 16px -10px rgba(11, 127, 146, 0.95) !important;
        }
        [data-testid="stRadioGroup"] label[data-selected="true"] *,
        [data-testid="stRadioGroup"] label[data-selected="true"] p,
        [data-testid="stRadioGroup"] label:has(input:checked) *,
        div[role="radiogroup"] label:has(input:checked) * {
          color: var(--deep) !important;
          -webkit-text-fill-color: var(--deep) !important;
          font-weight: 800 !important;
        }

        /* Pill tabs */
        [data-testid="stTabs"] [role="tablist"] {
          gap: 0.5rem !important;
          background-color: transparent !important;
          border-bottom: 1px solid rgba(146, 112, 40, 0.22) !important;
          padding-bottom: 0.4rem !important;
          margin-bottom: 1.1rem !important;
        }
        [data-testid="stTab"] {
          border-radius: 999px !important;
          padding: 0.42rem 1.15rem !important;
          font-weight: 650 !important;
          font-size: 0.9rem !important;
          color: #6B5A44 !important;
          background: #FFF8E7 !important;
          border: 1px solid rgba(146, 112, 40, 0.14) !important;
          cursor: pointer !important;
          transition: all 0.15s ease !important;
        }
        [data-testid="stTab"] p {
          color: inherit !important;
          -webkit-text-fill-color: currentColor !important;
          margin: 0 !important;
          font-weight: inherit !important;
          font-size: inherit !important;
        }
        [data-testid="stTab"]:hover {
          color: #2E2519 !important;
          background: #F5E7C6 !important;
          box-shadow: 0 8px 18px -12px rgba(146, 112, 40, 0.9) !important;
        }
        [data-testid="stTab"][aria-selected="true"] {
          color: var(--deep) !important;
          background: linear-gradient(100deg, #0B7F92 0%, #5F35C4 100%) !important;
          box-shadow: 0 12px 22px -12px rgba(95, 53, 196, 0.85) !important;
        }
        [data-testid="stTab"][aria-selected="true"] p {
          color: var(--deep) !important;
          -webkit-text-fill-color: var(--deep) !important;
          font-weight: 800 !important;
        }
        [data-testid="stTab"] .react-aria-SelectionIndicator,
        [data-testid="stTabs"] [role="tablist"] > div:last-child:not([data-testid="stTab"]) {
          display: none !important;
        }

        /* Code blocks: soft parchment with deep teal text */
        [data-testid="stCode"], [data-testid="stCode"] pre {
          background-color: #F7ECD2 !important;
          border: 1px solid rgba(11, 93, 80, 0.30) !important;
          border-radius: 14px !important;
          box-shadow: inset 0 1px 3px rgba(146, 112, 40, 0.10) !important;
        }
        [data-testid="stCode"] code {
          color: #0B5D50 !important;
          -webkit-text-fill-color: #0B5D50 !important;
          font-family: "JetBrains Mono", Consolas, Monaco, monospace !important;
          font-size: 0.85rem !important;
          line-height: 1.55 !important;
        }

        /* Dataframe & chart surfaces: light yellow with dark outline & black text */
        [data-testid="stDataFrame"] {
          background-color: #FFF8DF !important;
          border: 1.5px solid #4A3F2F !important;
          border-radius: 14px !important;
          width: 100% !important;
          max-width: 100% !important;
          box-sizing: border-box !important;
          overflow: hidden !important;
          box-shadow: 0 8px 18px -14px rgba(46, 37, 25, 0.55) !important;
        }
        [data-testid="stVegaLiteChart"] {
          background-color: #FFF8DF !important;
          border: 1.5px solid #4A3F2F !important;
          border-radius: 14px !important;
          width: 100% !important;
          max-width: 100% !important;
          box-sizing: border-box !important;
          padding: 0.4rem 0.5rem !important;
          overflow: hidden !important;
        }
        [data-testid="stVegaLiteChart"] > div,
        [data-testid="stVegaLiteChart"] canvas,
        [data-testid="stVegaLiteChart"] svg {
          max-width: 100% !important;
          box-sizing: border-box !important;
        }

        /* Number input step buttons */
        [data-testid="stNumberInput"] button {
          background-color: #F5E6B8 !important;
          color: #111111 !important;
          border: 1px solid #4A3F2F !important;
        }
        [data-testid="stNumberInput"] button:hover {
          background-color: #EAD492 !important;
          color: #111111 !important;
        }
        [data-testid="stNumberInput"] button * {
          color: #111111 !important;
          fill: #111111 !important;
        }

        /* Slider, expander, alerts */
        [data-testid="stSlider"] [role="slider"] {
          background-color: var(--cyan) !important;
          border-color: var(--cyan) !important;
          box-shadow: 0 3px 8px rgba(0, 124, 140, 0.45) !important;
        }
        [data-testid="stExpander"] {
          background: #FFF8DF !important;
          border: 1.5px solid #4A3F2F !important;
          border-radius: 14px !important;
          overflow: hidden !important;
          max-width: 100% !important;
          box-sizing: border-box !important;
          box-shadow: 0 4px 12px rgba(46, 37, 25, 0.08) !important;
          margin-bottom: 0.75rem !important;
        }
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
          max-width: 100% !important;
          box-sizing: border-box !important;
          overflow-x: auto !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary * {
          color: #111111 !important;
          -webkit-text-fill-color: #111111 !important;
          font-weight: 700 !important;
        }
        [data-testid="stExpander"] summary:hover {
          background-color: #F5E8BE !important;
          color: #111111 !important;
        }
        [data-testid="stExpander"] summary svg {
          fill: #111111 !important;
          color: #111111 !important;
        }
        [data-testid="stAlert"] {
          background: transparent !important;
        }
        [data-testid="stAlertContainer"] {
          background: #FFFCF2 !important;
          border: 1px solid rgba(146, 112, 40, 0.26) !important;
          border-left: 4px solid #A97500 !important;
          border-radius: 14px !important;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
          background: #FDF2D6 !important;
          border-color: rgba(169, 117, 0, 0.28) !important;
          border-left-color: #A97500 !important;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
          background: #E9F5E8 !important;
          border-color: rgba(30, 123, 60, 0.24) !important;
          border-left-color: #1E7B3C !important;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
          background: #FBE8E5 !important;
          border-color: rgba(179, 38, 30, 0.24) !important;
          border-left-color: #B3261E !important;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
          background: #E6F2F5 !important;
          border-color: rgba(0, 124, 140, 0.22) !important;
          border-left-color: #007C8C !important;
        }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] div,
        [data-testid="stAlert"] span {
          color: #3A2F21 !important;
          -webkit-text-fill-color: #3A2F21 !important;
        }

        /* Brand mark in the navigation card */
        .lab-brand {
          font-size: 1.4rem;
          font-weight: 800;
          letter-spacing: -0.03em;
          line-height: 1.2;
          background: linear-gradient(95deg, #007C8C 0%, #5F35C4 52%, #C4146A 100%);
          -webkit-background-clip: text;
          background-clip: text;
          -webkit-text-fill-color: transparent;
        }

        /* Scrollbars */
        ::-webkit-scrollbar { width: 10px; height: 10px; }
        ::-webkit-scrollbar-track { background: #F5E8CB; }
        ::-webkit-scrollbar-thumb { background: #D8C39A; border-radius: 999px; }
        ::-webkit-scrollbar-thumb:hover { background: #C9B489; }

        hr {
          border-color: var(--line) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


CHART_BG = "#FFF8DF"
CHART_TEXT = "#111111"
CHART_GRID = "rgba(46, 37, 25, 0.20)"
CHART_STROKE = "#4A3F2F"


def _build_selected_proteins_chart(selected_df: pd.DataFrame) -> alt.LayerChart | alt.FacetChart:
    """Build a bar chart of human sequence lengths (aa) for the 21 selected proteins."""
    chart_df = selected_df.copy()
    chart_df["Colour"] = chart_df["role"].map(lambda r: "#C4146A" if r == "Seed" else "#007C8C")
    max_len = float(chart_df["human_length"].max()) if not chart_df.empty else 1000.0
    x_upper = max(1120.0, max_len * 1.18)
    base = alt.Chart(chart_df)
    bars = base.mark_bar(cornerRadius=3).encode(
        y=alt.Y(
            "gene:N",
            sort="-x",
            title=None,
            axis=alt.Axis(
                labelColor=CHART_TEXT,
                labelFontSize=11,
                labelFontWeight="bold",
                labelLimit=90,
                ticks=False,
                domainColor=CHART_STROKE,
            ),
        ),
        x=alt.X(
            "human_length:Q",
            title="Human sequence length (aa, limit ≤ 1,000)",
            scale=alt.Scale(domain=[0, x_upper], nice=False),
            axis=alt.Axis(
                gridColor=CHART_GRID,
                labelColor=CHART_TEXT,
                titleColor=CHART_TEXT,
                domainColor=CHART_STROKE,
                tickColor=CHART_STROKE,
                tickCount=5,
            ),
        ),
        color=alt.Color("Colour:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("gene:N", title="Protein"),
            alt.Tooltip("role:N", title="Role"),
            alt.Tooltip("human_length:Q", title="Human length (aa)"),
            alt.Tooltip("species_count:Q", title="Species (of 8)"),
            alt.Tooltip("human_accession:N", title="Human UniProt"),
        ],
    )
    labels = base.mark_text(
        align="left", baseline="middle", dx=5, fontSize=10, fontWeight="bold", color=CHART_TEXT
    ).encode(
        y=alt.Y("gene:N", sort="-x"),
        x="human_length:Q",
        text=alt.Text("human_length:Q", format="d"),
    )
    return (
        (bars + labels)
        .properties(
            height=max(420, 22 * len(chart_df)),
            padding={"left": 10, "right": 18, "top": 10, "bottom": 12},
            autosize=alt.AutoSizeParams(type="fit", contains="padding"),
        )
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )


def _build_subnetwork_scores_chart(subnetwork_df: pd.DataFrame) -> alt.LayerChart | alt.FacetChart:
    """Build a binned bar chart of STRING combined scores across the 76 edges."""
    bin_edges = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.001]
    bin_labels = ["0.70–0.75", "0.75–0.80", "0.80–0.85", "0.85–0.90", "0.90–0.95", "0.95–1.00"]
    binned = pd.cut(subnetwork_df["score"], bins=bin_edges, labels=bin_labels, include_lowest=True, right=False)
    counts = binned.value_counts().reindex(bin_labels, fill_value=0)
    hist_df = pd.DataFrame({"Score range": bin_labels, "Edges": counts.to_numpy()})
    max_edges = int(hist_df["Edges"].max()) if not hist_df.empty else 10
    y_upper = max(max_edges * 1.24, 5.0)

    base = alt.Chart(hist_df)
    bars = base.mark_bar(
        color="#007C8C",
        stroke=CHART_STROKE,
        strokeWidth=0.8,
        cornerRadiusTopLeft=4,
        cornerRadiusTopRight=4,
    ).encode(
        x=alt.X(
            "Score range:N",
            sort=bin_labels,
            title="STRING combined interaction score (≥ 0.70)",
            axis=alt.Axis(
                labelColor=CHART_TEXT,
                labelAngle=0,
                labelFontSize=11,
                labelFontWeight="bold",
                titleColor=CHART_TEXT,
                domainColor=CHART_STROKE,
                tickColor=CHART_STROKE,
            ),
        ),
        y=alt.Y(
            "Edges:Q",
            title="Number of edges",
            scale=alt.Scale(domain=[0, y_upper], nice=False),
            axis=alt.Axis(
                gridColor=CHART_GRID,
                labelColor=CHART_TEXT,
                titleColor=CHART_TEXT,
                domainColor=CHART_STROKE,
                tickColor=CHART_STROKE,
            ),
        ),
        tooltip=[
            alt.Tooltip("Score range:N", title="STRING score range"),
            alt.Tooltip("Edges:Q", title="Interaction count"),
        ],
    )
    labels = base.mark_text(
        dy=-8, fontSize=11, fontWeight="bold", color=CHART_TEXT
    ).encode(
        x=alt.X("Score range:N", sort=bin_labels),
        y="Edges:Q",
        text=alt.Text("Edges:Q", format="d"),
    )
    return (
        (bars + labels)
        .properties(
            height=260,
            padding={"left": 10, "right": 14, "top": 14, "bottom": 12},
            autosize=alt.AutoSizeParams(type="fit", contains="padding"),
        )
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )


def _build_family_conservation_chart(summary_df: pd.DataFrame) -> alt.LayerChart | alt.FacetChart:
    """Build a horizontal bar chart comparing conservation across all 21 families."""
    chart_df = summary_df.copy()
    chart_df["Colour"] = chart_df["role"].map(lambda r: "#C4146A" if r == "Seed" else "#007C8C")
    base = alt.Chart(chart_df)
    bars = base.mark_bar(cornerRadius=3).encode(
        y=alt.Y(
            "gene:N",
            sort="-x",
            title=None,
            axis=alt.Axis(
                labelColor=CHART_TEXT,
                labelFontSize=11,
                labelFontWeight="bold",
                ticks=False,
                domainColor=CHART_STROKE,
            ),
        ),
        x=alt.X(
            "conservation_score:Q",
            title="Family conservation score (normalized log2(20) entropy)",
            scale=alt.Scale(domain=[0, 1.06]),
            axis=alt.Axis(
                gridColor=CHART_GRID,
                labelColor=CHART_TEXT,
                titleColor=CHART_TEXT,
                domainColor=CHART_STROKE,
                tickColor=CHART_STROKE,
            ),
        ),
        color=alt.Color("Colour:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("gene:N", title="Protein"),
            alt.Tooltip("role:N", title="Role"),
            alt.Tooltip("conservation_score:Q", title="Conservation", format=".4f"),
            alt.Tooltip("sp_score:Q", title="SP score", format=","),
            alt.Tooltip("num_species:Q", title="Species"),
            alt.Tooltip("qualifying_columns:Q", title="Qualifying cols"),
        ],
    )
    labels = base.mark_text(
        align="left", baseline="middle", dx=5, fontSize=10, fontWeight="bold", color=CHART_TEXT
    ).encode(
        y=alt.Y("gene:N", sort="-x"),
        x="conservation_score:Q",
        text=alt.Text("conservation_score:Q", format=".3f"),
    )
    return (
        (bars + labels)
        .properties(height=max(420, 23 * len(chart_df)))
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )


def _build_column_conservation_chart(column_profile: list[dict[str, object]]) -> alt.Chart:
    """Build a per-column conservation profile chart for qualifying columns."""
    profile_df = pd.DataFrame([row for row in column_profile if row["qualifies"]])
    if profile_df.empty:
        return alt.Chart(pd.DataFrame({"position": [], "conservation": []})).mark_line()

    area = (
        alt.Chart(profile_df)
        .mark_area(
            line={"color": "#007C8C", "strokeWidth": 1.6},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(0, 124, 140, 0.30)", offset=0),
                    alt.GradientStop(color="rgba(0, 124, 140, 0.03)", offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
        )
        .encode(
            x=alt.X(
                "position:Q",
                title="Alignment column position",
                axis=alt.Axis(
                    gridColor=CHART_GRID,
                    labelColor=CHART_TEXT,
                    titleColor=CHART_TEXT,
                    domainColor=CHART_STROKE,
                    tickColor=CHART_STROKE,
                ),
            ),
            y=alt.Y(
                "conservation:Q",
                title="Normalized conservation",
                scale=alt.Scale(domain=[0, 1.02]),
                axis=alt.Axis(
                    gridColor=CHART_GRID,
                    labelColor=CHART_TEXT,
                    titleColor=CHART_TEXT,
                    domainColor=CHART_STROKE,
                    tickColor=CHART_STROKE,
                ),
            ),
            tooltip=[
                alt.Tooltip("position:Q", title="Column"),
                alt.Tooltip("consensus:N", title="Consensus"),
                alt.Tooltip("conservation:Q", title="Conservation", format=".4f"),
                alt.Tooltip("entropy_bits:Q", title="Shannon entropy (bits)", format=".4f"),
                alt.Tooltip("gap_fraction:Q", title="Gap fraction", format=".1%"),
            ],
        )
        .properties(height=280)
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )
    return area


def _build_ppi_network_chart(
    centralities_df: pd.DataFrame,
    layout: dict[str, dict[str, float]],
    edges: list[dict[str, Any]],
    size_metric: str,
) -> alt.LayerChart | alt.FacetChart:
    """Build an interactive Altair network graph sized by a chosen centrality metric."""
    metric_label = CENTRALITY_COLUMNS[size_metric]["label"]

    node_rows: list[dict[str, object]] = []
    top_partners = set(
        centralities_df[centralities_df["role"] != "Seed"]
        .sort_values(by=[size_metric, "degree"], ascending=[False, False])
        .head(4)["gene"]
        .tolist()
    )
    for _, row in centralities_df.iterrows():
        gene = str(row["gene"])
        coords = layout.get(gene, {"x": 0.0, "y": 0.0})
        role = str(row["role"])
        if role == "Seed":
            tier = "Seed protein"
            colour = "#C4146A"
        elif gene in top_partners:
            tier = f"Top {metric_label.lower()} partner"
            colour = "#5F35C4"
        else:
            tier = "Partner protein"
            colour = "#007C8C"
        node_rows.append(
            {
                "gene": gene,
                "role": role,
                "tier": tier,
                "colour": colour,
                "x": coords["x"],
                "y": coords["y"],
                "degree": int(row["degree"]),
                "degree_centrality": float(row["degree_centrality"]),
                "betweenness_centrality": float(row["betweenness_centrality"]),
                "closeness_centrality": float(row["closeness_centrality"]),
                "eigenvector_centrality": float(row["eigenvector_centrality"]),
                "pagerank": float(row["pagerank"]),
                "metric_val": float(row[size_metric]),
            }
        )
    nodes_df = pd.DataFrame(node_rows)

    edge_rows: list[dict[str, object]] = []
    for edge in edges:
        src = str(edge["source"])
        tgt = str(edge["target"])
        if src in layout and tgt in layout:
            edge_rows.append(
                {
                    "x": layout[src]["x"],
                    "y": layout[src]["y"],
                    "x2": layout[tgt]["x"],
                    "y2": layout[tgt]["y"],
                    "pair": f"{src} — {tgt}",
                    "score": float(edge["score"]),
                }
            )
    edges_df = pd.DataFrame(edge_rows)

    x_min, x_max = float(nodes_df["x"].min()), float(nodes_df["x"].max())
    y_min, y_max = float(nodes_df["y"].min()), float(nodes_df["y"].max())
    x_pad = max((x_max - x_min) * 0.18, 0.25)
    y_pad = max((y_max - y_min) * 0.18, 0.25)
    x_scale = alt.Scale(domain=[x_min - x_pad, x_max + x_pad], nice=False)
    y_scale = alt.Scale(domain=[y_min - y_pad, y_max + y_pad * 1.25], nice=False)

    edge_layer = (
        alt.Chart(edges_df)
        .mark_rule(color="#A98C55")
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            x2="x2:Q",
            y2="y2:Q",
            opacity=alt.Opacity("score:Q", scale=alt.Scale(domain=[0.7, 1.0], range=[0.22, 0.55]), legend=None),
            strokeWidth=alt.StrokeWidth("score:Q", scale=alt.Scale(domain=[0.7, 1.0], range=[0.7, 1.9]), legend=None),
            tooltip=[
                alt.Tooltip("pair:N", title="Interaction"),
                alt.Tooltip("score:Q", title="STRING score", format=".3f"),
            ],
        )
    )

    node_layer = (
        alt.Chart(nodes_df)
        .mark_circle(stroke="#FFFDF6", strokeWidth=1.8, opacity=0.95)
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            size=alt.Size(
                "metric_val:Q",
                scale=alt.Scale(range=[160, 880]),
                legend=None,
            ),
            color=alt.Color("colour:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("gene:N", title="Protein"),
                alt.Tooltip("tier:N", title="Group"),
                alt.Tooltip("degree:Q", title="Direct partners"),
                alt.Tooltip("degree_centrality:Q", title="Degree", format=".4f"),
                alt.Tooltip("betweenness_centrality:Q", title="Betweenness", format=".4f"),
                alt.Tooltip("closeness_centrality:Q", title="Closeness", format=".4f"),
                alt.Tooltip("eigenvector_centrality:Q", title="Eigenvector", format=".4f"),
                alt.Tooltip("pagerank:Q", title="PageRank", format=".4f"),
            ],
        )
    )

    label_layer = (
        alt.Chart(nodes_df)
        .mark_text(dy=-15, fontSize=10.5, fontWeight="bold", color=CHART_TEXT)
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            text="gene:N",
        )
    )

    return (
        (edge_layer + node_layer + label_layer)
        .properties(height=440)
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )


def _build_centrality_bar_chart(
    centralities_df: pd.DataFrame,
    metric_col: str,
) -> alt.LayerChart | alt.FacetChart:
    """Build a horizontal bar chart ranking all 21 proteins for one centrality metric."""
    metric_label = CENTRALITY_COLUMNS[metric_col]["label"]
    chart_df = centralities_df.copy()
    chart_df["Colour"] = chart_df["role"].map(lambda r: "#C4146A" if r == "Seed" else "#5F35C4")
    base = alt.Chart(chart_df)
    bars = base.mark_bar(cornerRadius=3).encode(
        y=alt.Y(
            "gene:N",
            sort="-x",
            title=None,
            axis=alt.Axis(labelColor=CHART_TEXT, labelFontSize=11, labelFontWeight="bold", ticks=False, domainColor=CHART_STROKE),
        ),
        x=alt.X(
            f"{metric_col}:Q",
            title=f"{metric_label} centrality",
            axis=alt.Axis(
                gridColor=CHART_GRID,
                labelColor=CHART_TEXT,
                titleColor=CHART_TEXT,
                domainColor=CHART_STROKE,
                tickColor=CHART_STROKE,
            ),
        ),
        color=alt.Color("Colour:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("gene:N", title="Protein"),
            alt.Tooltip("role:N", title="Role"),
            alt.Tooltip("degree:Q", title="Direct partners"),
            alt.Tooltip(f"{metric_col}:Q", title=metric_label, format=".4f"),
        ],
    )
    labels = base.mark_text(
        align="left", baseline="middle", dx=5, fontSize=10, fontWeight="bold", color=CHART_TEXT
    ).encode(
        y=alt.Y("gene:N", sort="-x"),
        x=f"{metric_col}:Q",
        text=alt.Text(f"{metric_col}:Q", format=".3f"),
    )
    return (
        (bars + labels)
        .properties(height=max(420, 23 * len(chart_df)))
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )


def _build_top_hubs_mini_chart(
    items: list[dict[str, Any]],
    metric_label: str,
    partner_colour: str,
    value_format: str = ".3f",
) -> alt.LayerChart | alt.FacetChart:
    """Build a compact horizontal bar chart for the top 5 proteins on one centrality."""
    mini_df = pd.DataFrame(items)
    mini_df["Colour"] = mini_df["role"].map(
        lambda r: "#C4146A" if r == "Seed" else partner_colour
    )
    max_val = float(mini_df["value"].max()) if not mini_df.empty else 1.0
    x_upper = max_val * 1.35 if max_val > 0.0 else 1.0

    base = alt.Chart(mini_df)
    bars = base.mark_bar(cornerRadiusEnd=4, size=18).encode(
        y=alt.Y(
            "gene:N",
            sort=mini_df["gene"].tolist(),
            title=None,
            axis=alt.Axis(
                labelColor=CHART_TEXT,
                labelFontSize=11,
                labelFontWeight="bold",
                ticks=False,
                domainColor=CHART_STROKE,
            ),
        ),
        x=alt.X(
            "value:Q",
            title=None,
            scale=alt.Scale(domain=[0.0, x_upper], nice=False),
            axis=alt.Axis(
                gridColor=CHART_GRID,
                labelColor=CHART_TEXT,
                labelFontSize=9.5,
                tickCount=4,
                domainColor=CHART_STROKE,
                ticks=False,
            ),
        ),
        color=alt.Color("Colour:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("gene:N", title="Protein"),
            alt.Tooltip("role:N", title="Role"),
            alt.Tooltip("degree:Q", title="Direct partners"),
            alt.Tooltip("value:Q", title=metric_label, format=".4f"),
        ],
    )
    labels = base.mark_text(
        align="left",
        baseline="middle",
        dx=6,
        fontSize=10.5,
        fontWeight="bold",
        color=CHART_TEXT,
    ).encode(
        y=alt.Y("gene:N", sort=mini_df["gene"].tolist()),
        x="value:Q",
        text=alt.Text("value:Q", format=value_format),
    )
    return (
        (bars + labels)
        .properties(
            height=172,
            padding={"left": 6, "right": 14, "top": 8, "bottom": 8},
            autosize=alt.AutoSizeParams(type="fit", contains="padding"),
        )
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )


def _build_conservation_scatter_chart(
    merged_df: pd.DataFrame,
    metric_col: str,
) -> alt.LayerChart | alt.FacetChart:
    """Build a scatter plot of family conservation (y) vs. selected centrality (x)."""
    metric_label = CENTRALITY_COLUMNS[metric_col]["label"]
    plot_df = merged_df.copy()
    plot_df["Colour"] = plot_df["role"].map(lambda r: "#C4146A" if r == "Seed" else "#007C8C")

    x_min, x_max = float(plot_df[metric_col].min()), float(plot_df[metric_col].max())
    x_span = x_max - x_min
    x_pad = max(x_span * 0.12, 0.02)
    y_min = max(0.0, float(plot_df["conservation_score"].min()) - 0.04)
    y_max = min(1.03, float(plot_df["conservation_score"].max()) + 0.03)

    x_enc = alt.X(
        f"{metric_col}:Q",
        title=f"{metric_label} centrality",
        scale=alt.Scale(domain=[max(0.0, x_min - x_pad), x_max + x_pad], nice=False),
        axis=alt.Axis(
            gridColor=CHART_GRID,
            labelColor=CHART_TEXT,
            titleColor=CHART_TEXT,
            domainColor=CHART_STROKE,
            tickColor=CHART_STROKE,
        ),
    )
    y_enc = alt.Y(
        "conservation_score:Q",
        title="Family conservation score (normalized log2(20) entropy)",
        scale=alt.Scale(domain=[y_min, y_max], nice=False),
        axis=alt.Axis(
            gridColor=CHART_GRID,
            labelColor=CHART_TEXT,
            titleColor=CHART_TEXT,
            domainColor=CHART_STROKE,
            tickColor=CHART_STROKE,
        ),
    )

    base = alt.Chart(plot_df)
    trend = (
        base.transform_regression(metric_col, "conservation_score")
        .mark_line(strokeDash=[6, 4], color="#A97500", strokeWidth=1.8, opacity=0.90)
        .encode(x=x_enc, y=y_enc)
    )
    points = base.mark_circle(size=125, stroke="#FFF8DF", strokeWidth=1.8, opacity=0.95).encode(
        x=x_enc,
        y=y_enc,
        color=alt.Color("Colour:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("gene:N", title="Protein"),
            alt.Tooltip("role:N", title="Role"),
            alt.Tooltip("conservation_score:Q", title="Conservation", format=".4f"),
            alt.Tooltip(f"{metric_col}:Q", title=metric_label, format=".4f"),
            alt.Tooltip("degree:Q", title="Direct partners"),
            alt.Tooltip("num_species:Q", title="Species (of 8)"),
            alt.Tooltip("aligned_length:Q", title="Aligned length"),
        ],
    )
    labels = base.mark_text(
        dy=-11,
        fontSize=10,
        fontWeight="bold",
        color=CHART_TEXT,
    ).encode(
        x=x_enc,
        y=y_enc,
        text="gene:N",
    )
    return (
        (trend + points + labels)
        .properties(height=390)
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )


def render_assignment1():
    """Render Assignment 1 offline dashboard, data, MSA, and network explorer."""
    st.title("Assignment 1 · Conservation vs. Connectivity")
    st.caption(
        "Complete offline dashboard for the 21-protein human PCNA PPI network: "
        "STRING & UniProt data, own-code MSA & conservation, NetworkX centralities, "
        "and Spearman correlation analysis."
    )

    cached = load_task1_cache(CACHE_DIR)
    if cached is None:
        st.warning(
            "No local Task 1 cache found yet. Click the button below to query STRING and "
            "UniProt once and save all datasets locally for offline use."
        )
        seed_choice = st.selectbox(
            "Seed protein (Step 0 — last digit of matric number)",
            [f"{digit} · {gene}" for digit, gene in SEED_PROTEIN_MAP.items()],
            index=list(SEED_PROTEIN_MAP.values()).index(DEFAULT_SEED_PROTEIN),
            key="a1_initial_seed",
        )
        chosen_gene = seed_choice.split(" · ")[1]
        if st.button("Fetch & cache Task 1 data", type="primary", key="a1_initial_fetch"):
            with st.status(f"Running Task 1 pipeline for {chosen_gene}...", expanded=True) as status:
                try:
                    run_task1_pipeline(
                        seed_protein=chosen_gene,
                        cache_dir=CACHE_DIR,
                        progress_callback=lambda msg: st.write(msg),
                    )
                    status.update(label="Task 1 data cached locally.", state="complete")
                    st.rerun()
                except Exception as error:
                    status.update(label="Data retrieval failed.", state="error")
                    st.error(f"Could not complete Task 1 data retrieval: {error}")
        return

    metadata = cached["metadata"]
    summary = metadata["summary"]
    params = metadata["parameters"]
    selected_df = cached["selected_proteins_df"]
    subnetwork_df = cached["subnetwork_df"]
    families = cached["families"]
    fasta_texts = cached["fasta_texts"]

    with st.container(border=True):
        info_col1, info_col2, info_col3 = st.columns([1.4, 1.4, 1.2])
        with info_col1:
            digit_text = (
                f" (matric last digit {metadata['matric_last_digit']})"
                if metadata.get("matric_last_digit") is not None
                else ""
            )
            st.markdown(f"**Seed protein:** `{metadata['seed_protein']}`{digit_text}")
            st.caption(
                f"STRING score ≥ {params['required_score']} · Human length ≤ {params['max_human_length']} aa · "
                f"≥ {params['min_species_count']}/8 reference species"
            )
        with info_col2:
            st.markdown(f"**Retrieval date:** {metadata['retrieval_date_display']}")
            st.caption(f"STRING caller identity: `{params['caller_identity']}`")
        with info_col3:
            st.markdown("**Mode:** Offline disk cache")
            st.caption("Zero live API calls during viewing")

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("Selected proteins", f"{summary['selected_proteins_count']}")
    metric_col2.metric("Subnetwork edges", f"{summary['subnetwork_edges_count']}")
    metric_col3.metric("Family sequences", f"{summary['total_family_sequences']}")
    metric_col4.metric("Candidates checked", f"{summary['candidates_evaluated']}")

    tab_dashboard, tab_task1, tab_msa, tab_network, tab_cache = st.tabs(
        [
            "Dashboard",
            "Task 1 · STRING & UniProt Data Retrieval",
            "Task 2 · MSA & conservation",
            "Task 3 · Network & centralities",
            "Offline cache & refresh",
        ]
    )

    with tab_dashboard:
        dash_t2 = load_task2_cache(CACHE_DIR)
        dash_t3 = load_task3_cache(CACHE_DIR)
        dash_t5 = load_task5_analysis(CACHE_DIR)

        if dash_t2 is None or dash_t3 is None or dash_t5 is None:
            st.warning(
                "Task 2 and Task 3 local caches must be present to render the full Dashboard. "
                "Generate them from the Task 2 and Task 3 tabs."
            )
        else:
            dash_cent_df = dash_t3["centralities_df"]
            dash_net = dash_t3["analysis"]
            dash_gsum = dash_net["graph_summary"]
            dash_top = dash_net["top_rankings"]
            dash_t2_fams = dash_t2["results"]["families"]
            dash_merged = dash_t5["merged_df"]
            dash_corr = dash_t5["correlation_df"]

            # 1. PPI Data Overview
            with st.container(border=True):
                st.markdown("### 1. PPI Data Overview")
                st.caption(
                    f"Seed protein: `{metadata['seed_protein']}` (matric last digit `{metadata['matric_last_digit']}`) · "
                    f"Retrieved: **{metadata['retrieval_date_display']}** · "
                    f"Nodes: **{dash_gsum['node_count']}** · Edges: **{dash_gsum['edge_count']}** · "
                    f"Density: **{dash_gsum['density']:.3f}** · Diameter: **{dash_gsum['diameter']}**"
                )
                dash_net_metric = st.selectbox(
                    "Scale network node size by centrality metric",
                    list(CENTRALITY_COLUMNS.keys()),
                    format_func=lambda key: f"{CENTRALITY_COLUMNS[key]['label']} ({CENTRALITY_COLUMNS[key]['nx_function']})",
                    key="a1_dash_net_metric",
                )
                st.altair_chart(
                    _build_ppi_network_chart(
                        dash_cent_df,
                        dash_net["layout"],
                        dash_net["edges"],
                        dash_net_metric,
                    ),
                    width="stretch",
                    theme=None,
                )
                with st.expander(
                    f"Cached 21-protein STRING interaction table ({len(subnetwork_df)} edges)",
                    expanded=False,
                ):
                    dash_edge_cols = [
                        col
                        for col in ["preferredName_A", "preferredName_B", "score", "escore", "dscore", "tscore", "ascore"]
                        if col in subnetwork_df.columns
                    ]
                    st.dataframe(subnetwork_df[dash_edge_cols], hide_index=True, height=300, width="stretch")

            # 2. Centrality Measures & Top Hubs / Bottlenecks
            with st.container(border=True):
                st.markdown("### 2. Centrality Measures & Top Hubs / Bottlenecks")
                st.caption(
                    "All five NetworkX centrality metrics for the 21 proteins alongside sequence conservation. "
                    "Magenta bars highlight `PCNA` (seed); colored bars show the top-ranked interaction partners."
                )
                d_r1c1, d_r1c2, d_r1c3 = st.columns(3)
                with d_r1c1:
                    st.markdown("**Local Hubs · Degree**")
                    st.altair_chart(
                        _build_top_hubs_mini_chart(dash_top["degree_centrality"], "Degree", "#007C8C", ".2f"),
                        width="stretch",
                        theme=None,
                    )
                    st.caption("`PCNA` connects to all 20 partners; top partners (`CDT1`, `CDK2`, `EXO1`, `LIG1`) have 11.")
                with d_r1c2:
                    st.markdown("**Bottlenecks · Betweenness**")
                    st.altair_chart(
                        _build_top_hubs_mini_chart(dash_top["betweenness_centrality"], "Betweenness", "#5F35C4", ".3f"),
                        width="stretch",
                        theme=None,
                    )
                    st.caption("`CDT1` and `CDK2` bridge cell-cycle cyclin/CDK regulators with DNA replication/repair.")
                with d_r1c3:
                    st.markdown("**Core Hubs · Eigenvector**")
                    st.altair_chart(
                        _build_top_hubs_mini_chart(dash_top["eigenvector_centrality"], "Eigenvector", "#5E7C00", ".3f"),
                        width="stretch",
                        theme=None,
                    )
                    st.caption("`LIG1`, `EXO1`, and `FEN1` sit inside the densely connected DNA replication core.")

                d_r2c1, d_r2c2 = st.columns(2)
                with d_r2c1:
                    st.markdown("**Recursive Influence · PageRank**")
                    st.altair_chart(
                        _build_top_hubs_mini_chart(dash_top["pagerank"], "PageRank", "#A97500", ".3f"),
                        width="stretch",
                        theme=None,
                    )
                    st.caption("`CDK2` leads partner PageRank by linking both cell-cycle and replication clusters.")
                with d_r2c2:
                    st.markdown("**Signaling Reach · Closeness**")
                    st.altair_chart(
                        _build_top_hubs_mini_chart(dash_top["closeness_centrality"], "Closeness", "#0E7B4A", ".3f"),
                        width="stretch",
                        theme=None,
                    )
                    st.caption("All nodes sit within distance ≤ 2 via `PCNA`; `GADD45A` is the most peripheral (0.513).")

                st.markdown("##### All five centrality measures (21 proteins)")
                dash_cent_table = dash_merged[
                    [
                        "gene",
                        "role",
                        "degree",
                        "degree_centrality",
                        "betweenness_centrality",
                        "closeness_centrality",
                        "eigenvector_centrality",
                        "pagerank",
                        "conservation_score",
                    ]
                ].rename(
                    columns={
                        "gene": "Protein",
                        "role": "Role",
                        "degree": "Partners",
                        "degree_centrality": "Degree",
                        "betweenness_centrality": "Betweenness",
                        "closeness_centrality": "Closeness",
                        "eigenvector_centrality": "Eigenvector",
                        "pagerank": "PageRank",
                        "conservation_score": "Conservation",
                    }
                )
                st.dataframe(dash_cent_table, hide_index=True, width="stretch")

            # 3. Interactive Conservation Explorer
            with st.container(border=True):
                st.markdown("### 3. Interactive Conservation Explorer")
                dash_msa_gene = st.selectbox(
                    "Select any of the 21 proteins to inspect its MSA and conservation profile",
                    selected_df["gene"].tolist(),
                    key="a1_dash_msa_gene",
                )
                dash_fam = dash_t2_fams[dash_msa_gene]
                dm1, dm2, dm3, dm4 = st.columns(4)
                dm1.metric("Conservation score", f"{dash_fam['conservation_score']:.4f}")
                dm2.metric("Sum-of-pairs score", f"{dash_fam['sp_score']:,}")
                dm3.metric("Qualifying cols (≤50% gaps)", f"{dash_fam['qualifying_columns']} / {dash_fam['aligned_length']}")
                dm4.metric("Mean entropy", f"{dash_fam['mean_entropy_bits']:.4f} bits")

                st.markdown("##### Per-column conservation profile")
                st.altair_chart(
                    _build_column_conservation_chart(dash_fam["column_profile"]),
                    width="stretch",
                    theme=None,
                )
                with st.expander(f"Multiple sequence alignment — {dash_msa_gene}", expanded=False):
                    st.caption(
                        f"Star centre: {dash_fam['centre_species']} (`{dash_fam['centre_accession']}`) · "
                        "Ruler: `*` 100% identical · `:` ≥ 75% · `.` ≥ 50%."
                    )
                    dash_seq_items = dash_fam["sequences"]
                    dash_labels = [f"{item['common_name']} ({item['accession']})" for item in dash_seq_items]
                    dash_aligned = [item["aligned_sequence"] for item in dash_seq_items]
                    st.code(format_msa_block_view(dash_labels, dash_aligned, block_width=80), language="text")

            # 4. Statistical Analysis & Written Conclusion
            with st.container(border=True):
                st.markdown("### 4. Statistical Analysis & Written Conclusion")
                dash_scatter_metric = st.selectbox(
                    "Select centrality metric for x-axis",
                    list(CENTRALITY_COLUMNS.keys()),
                    format_func=lambda key: f"{CENTRALITY_COLUMNS[key]['label']} ({CENTRALITY_COLUMNS[key]['nx_function']})",
                    key="a1_dash_scatter_metric",
                )
                chosen_corr_row = dash_corr[dash_corr["metric_key"] == dash_scatter_metric].iloc[0]
                st.caption(
                    f"**Spearman rank correlation ({chosen_corr_row['centrality']} vs. Conservation):** "
                    f"ρ = `{chosen_corr_row['spearman_rho']:+.4f}`, p = `{chosen_corr_row['p_value']:.4f}` "
                    f"({chosen_corr_row['interpretation']}). Dashed amber line shows linear visual trend; "
                    "magenta point marks seed `PCNA`."
                )
                st.altair_chart(
                    _build_conservation_scatter_chart(dash_merged, dash_scatter_metric),
                    width="stretch",
                    theme=None,
                )

                st.markdown("##### Spearman rank correlation summary across all five centralities")
                display_corr = dash_corr[
                    ["centrality", "nx_function", "spearman_rho", "p_value", "interpretation"]
                ].rename(
                    columns={
                        "centrality": "Centrality metric",
                        "nx_function": "NetworkX function",
                        "spearman_rho": "Spearman ρ",
                        "p_value": "p-value",
                        "interpretation": "Statistical conclusion",
                    }
                )
                st.dataframe(display_corr, hide_index=True, width="stretch")

                st.markdown("##### Written Interpretation")
                st.markdown(dash_t5["conclusion"])
                st.caption(f"Concise interpretation length: {dash_t5['conclusion_word_count']} / 200 words maximum.")

    with tab_task1:
        with st.container(border=True):
            st.markdown("#### 21 selected proteins — Seed + 20 qualifying partners")
            st.caption(
                f"Seed `{metadata['seed_protein']}` + 20 qualifying partners · {len(subnetwork_df)} STRING subnetwork edges · "
                f"{summary['total_family_sequences']} reviewed Swiss-Prot sequences across 8 reference species. "
                "Partners are selected in STRING descending score order (preserving STRING's tie order) "
                "subject to all three UniProt Swiss-Prot rules (exact gene match, ≥ 3/8 species, human length ≤ 1,000 aa)."
            )
            st.altair_chart(
                _build_selected_proteins_chart(selected_df),
                width="stretch",
                theme=None,
            )
            display_selected = selected_df.rename(
                columns={
                    "role": "Role",
                    "gene": "Gene",
                    "string_score_with_seed": "STRING score",
                    "human_accession": "Human UniProt",
                    "human_uniprot_id": "Entry ID",
                    "human_length": "Human length (aa)",
                    "species_count": "Species (of 8)",
                    "species_list": "Qualifying species",
                    "human_protein_name": "Protein name",
                }
            )
            st.dataframe(display_selected, hide_index=True, width="stretch")

        unique_nodes = sorted(
            set(subnetwork_df["preferredName_A"].dropna().tolist())
            | set(subnetwork_df["preferredName_B"].dropna().tolist())
        )
        with st.expander(
            f"21-protein STRING subnetwork — {len(unique_nodes)} nodes, {len(subnetwork_df)} edges",
            expanded=False,
        ):
            st.caption(
                f"Retrieved from STRING `/api/json/network` (`species={params['species']}`, "
                f"`required_score={params['required_score']}`) · Score range: "
                f"{subnetwork_df['score'].min():.3f} – {subnetwork_df['score'].max():.3f}."
            )
            st.altair_chart(
                _build_subnetwork_scores_chart(subnetwork_df),
                width="stretch",
                theme=None,
            )
            preferred_cols = [
                col
                for col in [
                    "preferredName_A",
                    "preferredName_B",
                    "score",
                    "escore",
                    "dscore",
                    "tscore",
                    "ascore",
                    "fscore",
                    "nscore",
                    "pscore",
                ]
                if col in subnetwork_df.columns
            ]
            st.dataframe(subnetwork_df[preferred_cols], hide_index=True, width="stretch")

        with st.expander(
            f"UniProt multi-species protein families ({summary['total_family_sequences']} sequences across 21 families)",
            expanded=False,
        ):
            protein_options = selected_df["gene"].tolist()
            selected_gene = st.selectbox(
                "Select one of the 21 protein families",
                protein_options,
                key="a1_selected_family",
            )
            family_entries = families.get(selected_gene, [])
            fam_col1, fam_col2, fam_col3 = st.columns(3)
            fam_col1.metric("Protein family", selected_gene)
            fam_col2.metric("Species available", f"{len(family_entries)} / 8")
            lengths = [entry["length"] for entry in family_entries]
            fam_col3.metric(
                "Length range",
                f"{min(lengths)} – {max(lengths)} aa" if lengths else "N/A",
            )

            family_table = pd.DataFrame(
                [
                    {
                        "Species": entry["common_name"],
                        "Scientific name": entry["scientific_name"],
                        "Taxon ID": entry["taxon_id"],
                        "Accession": entry["accession"],
                        "Entry ID": entry["uniprot_id"],
                        "Primary gene": entry["gene_primary"],
                        "Match type": entry["matched_as"],
                        "Length (aa)": entry["length"],
                    }
                    for entry in family_entries
                ]
            )
            st.dataframe(family_table, hide_index=True, width="stretch")

            st.markdown("##### Cached multi-FASTA sequences")
            st.code(fasta_texts.get(selected_gene, ""), language="text")

    with tab_msa:
        task2_cached = load_task2_cache(CACHE_DIR)
        if task2_cached is None:
            st.warning(
                "No local Task 2 MSA cache found yet. Run the batch alignment across all 21 families once to cache it."
            )
            if st.button("Run Task 2 batch MSA & cache", type="primary", key="a1_run_task2"):
                with st.status("Running Task 2 alignment & conservation...", expanded=True) as status:
                    try:
                        run_task2_pipeline(
                            cache_dir=CACHE_DIR,
                            progress_callback=lambda msg: st.write(msg),
                        )
                        status.update(label="Task 2 results cached locally.", state="complete")
                        st.rerun()
                    except Exception as error:
                        status.update(label="Task 2 execution failed.", state="error")
                        st.error(f"Could not complete Task 2: {error}")
        else:
            t2_summary_df = task2_cached["summary_df"]
            t2_results = task2_cached["results"]
            t2_families = t2_results["families"]

            with st.container(border=True):
                st.markdown("**Algorithm:** Own-code Needleman–Wunsch (+2 / −1 / −2) + Centre-star MSA")
                st.caption(
                    f"Computed: {t2_results['computed_date_display']} · "
                    f"Total batch runtime: {t2_results['total_runtime_seconds']:.2f} s · "
                    "Gap filter: columns with ≤ 50% gaps · "
                    "Normalized conservation per qualifying column: 1 − H / log₂(20)"
                )

            ranked_df = t2_summary_df.sort_values(by="conservation_score", ascending=False).reset_index(drop=True)
            top_row = ranked_df.iloc[0]
            low_row = ranked_df.iloc[-1]

            t2_m1, t2_m2, t2_m3, t2_m4 = st.columns(4)
            t2_m1.metric("Families aligned", f"{len(t2_summary_df)}")
            t2_m2.metric("Mean conservation", f"{t2_summary_df['conservation_score'].mean():.4f}")
            t2_m3.metric("Most conserved", f"{top_row['gene']} ({top_row['conservation_score']:.3f})")
            t2_m4.metric("Least conserved", f"{low_row['gene']} ({low_row['conservation_score']:.3f})")

            with st.container(border=True):
                st.markdown("#### Family conservation scores (all 21 proteins)")
                st.caption("Seed protein (`PCNA`) is highlighted in magenta; interaction partners are shown in teal.")
                st.altair_chart(
                    _build_family_conservation_chart(ranked_df),
                    width="stretch",
                    theme=None,
                )
                display_t2 = ranked_df.rename(
                    columns={
                        "gene": "Protein",
                        "role": "Role",
                        "num_species": "Species",
                        "centre_species": "Star centre",
                        "aligned_length": "Aligned len",
                        "qualifying_columns": "Cols (≤50% gaps)",
                        "filtered_gap_columns": "Filtered cols",
                        "sp_score": "SP score",
                        "mean_entropy_bits": "Mean entropy (bits)",
                        "conservation_score": "Conservation score",
                        "runtime_seconds": "Runtime (s)",
                    }
                )[
                    [
                        "Protein",
                        "Role",
                        "Species",
                        "Star centre",
                        "Aligned len",
                        "Cols (≤50% gaps)",
                        "Filtered cols",
                        "SP score",
                        "Mean entropy (bits)",
                        "Conservation score",
                        "Runtime (s)",
                    ]
                ]
                st.dataframe(display_t2, hide_index=True, width="stretch")

            with st.container(border=True):
                st.markdown("#### Interactive MSA & per-column conservation explorer")
                msa_gene = st.selectbox(
                    "Inspect alignment and conservation profile for protein family",
                    selected_df["gene"].tolist(),
                    key="a1_msa_explorer_gene",
                )
                fam_res = t2_families[msa_gene]
                exp_m1, exp_m2, exp_m3, exp_m4 = st.columns(4)
                exp_m1.metric("Conservation score", f"{fam_res['conservation_score']:.4f}")
                exp_m2.metric("Sum-of-pairs score", f"{fam_res['sp_score']:,}")
                exp_m3.metric(
                    "Qualifying columns",
                    f"{fam_res['qualifying_columns']} / {fam_res['aligned_length']}",
                )
                exp_m4.metric("Mean entropy", f"{fam_res['mean_entropy_bits']:.4f} bits")
                st.caption(
                    f"Star centre: {fam_res['centre_species']} (`{fam_res['centre_accession']}`) · "
                    f"{fam_res['num_species']} species · {fam_res['filtered_gap_columns']} high-gap columns excluded (>50% gaps)"
                )

                st.markdown("##### Per-column conservation profile (≤ 50% gap columns)")
                st.altair_chart(
                    _build_column_conservation_chart(fam_res["column_profile"]),
                    width="stretch",
                    theme=None,
                )

                st.markdown("##### Multiple sequence alignment")
                st.caption("Ruler symbols: `*` 100% identical · `:` ≥ 75% identical · `.` ≥ 50% identical.")
                seq_items = fam_res["sequences"]
                msa_labels = [f"{item['common_name']} ({item['accession']})" for item in seq_items]
                msa_aligned = [item["aligned_sequence"] for item in seq_items]
                st.code(format_msa_block_view(msa_labels, msa_aligned, block_width=80), language="text")

                aligned_fasta_path = Path(CACHE_DIR) / fam_res["aligned_fasta_file"]
                if aligned_fasta_path.exists():
                    with st.expander(f"Show cached aligned FASTA (`{fam_res['aligned_fasta_file']}`)"):
                        st.code(aligned_fasta_path.read_text(encoding="utf-8"), language="text")

    with tab_network:
        task3_cached = load_task3_cache(CACHE_DIR)
        if task3_cached is None:
            st.warning(
                "No local Task 3 network cache found yet. Click below to construct the NetworkX graph and compute all five centralities."
            )
            if st.button("Run Task 3 network analysis & cache", type="primary", key="a1_run_task3"):
                with st.status("Running Task 3 NetworkX analysis...", expanded=True) as status:
                    try:
                        run_task3_pipeline(cache_dir=CACHE_DIR)
                        status.update(label="Task 3 centralities cached locally.", state="complete")
                        st.rerun()
                    except Exception as error:
                        status.update(label="Task 3 execution failed.", state="error")
                        st.error(f"Could not complete Task 3: {error}")
        else:
            cent_df = task3_cached["centralities_df"]
            net_analysis = task3_cached["analysis"]
            g_sum = net_analysis["graph_summary"]

            net_m1, net_m2, net_m3, net_m4 = st.columns(4)
            net_m1.metric("Nodes / Edges", f"{g_sum['node_count']} / {g_sum['edge_count']}")
            net_m2.metric("Network density", f"{g_sum['density']:.3f}")
            net_m3.metric("Avg clustering", f"{g_sum['average_clustering']:.3f}")
            net_m4.metric(
                "Diameter / Avg path",
                f"{g_sum['diameter']} / {g_sum['average_shortest_path_length']:.2f}"
                if g_sum["diameter"] is not None
                else "Disconnected",
            )

            metric_keys = list(CENTRALITY_COLUMNS.keys())
            with st.container(border=True):
                st.markdown("#### 21-protein human PPI network visualization")
                chosen_metric = st.selectbox(
                    "Scale node size & ranking chart by centrality metric",
                    metric_keys,
                    format_func=lambda key: f"{CENTRALITY_COLUMNS[key]['label']} ({CENTRALITY_COLUMNS[key]['nx_function']})",
                    key="a1_network_metric",
                )
                st.caption(
                    f"Undirected NetworkX graph (`required_score ≥ {params['required_score']}`). "
                    "Magenta = seed (`PCNA`), violet = top 4 partners for the selected metric, teal = other partners. "
                    "Hover over any node or edge to inspect exact metrics."
                )
                st.altair_chart(
                    _build_ppi_network_chart(
                        cent_df,
                        net_analysis["layout"],
                        net_analysis["edges"],
                        chosen_metric,
                    ),
                    width="stretch",
                    theme=None,
                )

            with st.container(border=True):
                st.markdown("#### All five centrality measures (21 proteins)")
                chart_tab, table_tab, ref_tab = st.tabs(
                    ["Selected metric chart", "Full centrality table", "Metric definitions"]
                )
                with chart_tab:
                    st.altair_chart(
                        _build_centrality_bar_chart(cent_df, chosen_metric),
                        width="stretch",
                        theme=None,
                    )
                with table_tab:
                    display_cent = cent_df.rename(
                        columns={
                            "gene": "Protein",
                            "role": "Role",
                            "degree": "Partners",
                            "degree_centrality": "Degree",
                            "betweenness_centrality": "Betweenness",
                            "closeness_centrality": "Closeness",
                            "eigenvector_centrality": "Eigenvector",
                            "pagerank": "PageRank",
                        }
                    )
                    st.dataframe(display_cent, hide_index=True, width="stretch")
                with ref_tab:
                    ref_rows = [
                        {
                            "Centrality measure": info["label"],
                            "NetworkX function": info["nx_function"],
                            "Biological interpretation": info["interpretation"],
                        }
                        for info in CENTRALITY_COLUMNS.values()
                    ]
                    st.dataframe(pd.DataFrame(ref_rows), hide_index=True, width="stretch")

    with tab_cache:
        with st.container(border=True):
            st.markdown("#### Local disk cache files")
            st.caption(f"Cache directory: `{cached['cache_dir']}`")
            files_info = [
                {"Artifact": "Metadata & filtering log", "Relative path": metadata["files"]["metadata"]},
                {"Artifact": "Raw STRING seed partners", "Relative path": metadata["files"]["seed_partners_raw"]},
                {"Artifact": "Selected 21 proteins summary", "Relative path": metadata["files"]["selected_proteins"]},
                {"Artifact": "21-protein STRING subnetwork", "Relative path": metadata["files"]["subnetwork_21"]},
                {"Artifact": "All 21 UniProt families (JSON)", "Relative path": metadata["files"]["families_json"]},
                {
                    "Artifact": "Per-family FASTA sequences",
                    "Relative path": f"fasta/*.fasta ({len(metadata['files']['fasta_files'])} files)",
                },
                {"Artifact": "Task 2 conservation summary", "Relative path": "conservation_summary.csv"},
                {"Artifact": "Task 2 MSA & column profiles (JSON)", "Relative path": "msa_results.json"},
                {"Artifact": "Task 2 aligned FASTA files", "Relative path": "msa_fasta/*_aligned.fasta (21 files)"},
                {"Artifact": "Task 3 centrality metrics table", "Relative path": "centralities.csv"},
                {"Artifact": "Task 3 network topology & layout (JSON)", "Relative path": "network_analysis.json"},
                {"Artifact": "Task 5 Spearman correlation summary", "Relative path": "correlation_summary.csv"},
            ]
            st.dataframe(pd.DataFrame(files_info), hide_index=True, width="stretch")

            species_table = pd.DataFrame(
                [
                    {
                        "Taxon ID": taxid,
                        "Common name": info["common_name"],
                        "Scientific name": info["scientific_name"],
                    }
                    for taxid, info in REFERENCE_SPECIES.items()
                ]
            )
            st.markdown("##### 8 Reference Animal Species")
            st.dataframe(species_table, hide_index=True, width="stretch")

        with st.expander("Re-fetch Task 1 data online (optional)"):
            st.caption(
                "Only needed if you want to refresh the local cache or switch to another seed protein. "
                "API requests wait at least 1 second each."
            )
            seed_labels = [f"{digit} · {gene}" for digit, gene in SEED_PROTEIN_MAP.items()]
            current_idx = (
                list(SEED_PROTEIN_MAP.values()).index(metadata["seed_protein"])
                if metadata["seed_protein"] in SEED_PROTEIN_MAP.values()
                else 1
            )
            refresh_choice = st.selectbox(
                "Seed protein",
                seed_labels,
                index=current_idx,
                key="a1_refresh_seed",
            )
            refresh_gene = refresh_choice.split(" · ")[1]
            if st.button("Re-fetch & overwrite cache", key="a1_refresh_button"):
                with st.status(f"Refreshing Task 1 cache for {refresh_gene}...", expanded=True) as status:
                    try:
                        run_task1_pipeline(
                            seed_protein=refresh_gene,
                            cache_dir=CACHE_DIR,
                            progress_callback=lambda msg: st.write(msg),
                        )
                        status.update(label="Cache refreshed successfully.", state="complete")
                        st.rerun()
                    except Exception as error:
                        status.update(label="Refresh failed.", state="error")
                        st.error(f"Could not refresh Task 1 cache: {error}")

        with st.expander("Recompute Task 2 MSA & conservation cache (offline)"):
            st.caption("Re-runs own-code Needleman–Wunsch + Centre-star MSA across all 21 cached families.")
            if st.button("Recompute Task 2 cache", key="a1_recompute_task2"):
                with st.status("Recomputing Task 2 alignments...", expanded=True) as status:
                    try:
                        run_task2_pipeline(
                            cache_dir=CACHE_DIR,
                            progress_callback=lambda msg: st.write(msg),
                        )
                        status.update(label="Task 2 cache recomputed.", state="complete")
                        st.rerun()
                    except Exception as error:
                        status.update(label="Recomputation failed.", state="error")
                        st.error(f"Could not recompute Task 2 cache: {error}")

        with st.expander("Recompute Task 3 network & centralities cache (offline)"):
            st.caption("Rebuilds the 21-protein NetworkX graph and recalculates all five centrality metrics.")
            if st.button("Recompute Task 3 cache", key="a1_recompute_task3"):
                with st.status("Recomputing Task 3 network centralities...", expanded=True) as status:
                    try:
                        run_task3_pipeline(cache_dir=CACHE_DIR)
                        status.update(label="Task 3 cache recomputed.", state="complete")
                        st.rerun()
                    except Exception as error:
                        status.update(label="Recomputation failed.", state="error")
                        st.error(f"Could not recompute Task 3 cache: {error}")


LABS = {
    "Lab 1 · Protein retrieval": render_lab1,
    "Lab 2 · Pairwise alignment": render_lab2,
    "Assignment 1": render_assignment1,
    "Sequence Matching": render_sequence_matching,
}


def main():
    load_dashboard_style()
    with st.container(border=True):
        nav_col1, nav_col2 = st.columns([1, 3], vertical_alignment="center")
        with nav_col1:
            st.markdown('<div class="lab-brand">🧬 Protein Lab</div>', unsafe_allow_html=True)
        with nav_col2:
            selected_lab = st.radio(
                "Choose a lab",
                list(LABS),
                horizontal=True,
                label_visibility="collapsed",
                key="active_lab",
            )
    LABS[selected_lab]()


main()
