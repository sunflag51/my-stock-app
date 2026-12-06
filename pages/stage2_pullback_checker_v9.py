import subprocess
import sys

# 【魔法のコード】matplotlibがない場合は、プログラム自身が自動でインストールする
try:
    import matplotlib.pyplot as plt
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "matplotlib"])
    import matplotlib.pyplot as plt

import streamlit as st
import yfinance as yf
import pandas as pd

# --- ページ全体の基本設定 ---
st.set_page_config(page_title="株価分析ダッシュボード", layout="wide")

st.markdown("**📈 株価テクニカル＆ファンダメンタル分析**")
st.markdown("ボリンジャーバンド、一目均衡表などの判定に加え、配当利回りなどの基本情報も確認できます。")

# --- UIウィジェットの作成（4列に配置） ---
col1, col2, col3, col4 = st.columns(4)

with col1:
    sheet_link = "https://docs.google.com/spreadsheets/d/1XZwIJaNVQG-q5SMVJQOXsvcsexTU0eVUCbaH7zscMnU/edit?usp=drivesdk"
    
    base_options = ["KO (コカ・コーラ)", "V (ビザ)", "AAPL (アップル)", "ISRG (インテュイティブ)", "COST (コストコ)"]
    sheet_options = []
    
    if sheet_link.startswith("http"):
        try:
            csv_url = sheet_link.split("/edit")[0] + "/export?format=csv"
            df_meigara = pd.read_csv(csv_url, header=None)
            for _, row in df_meigara.iterrows():
                name = str(row.iloc[0]).strip()
                code = str(row.iloc[1]).strip()
