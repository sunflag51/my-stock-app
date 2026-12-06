from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import json
import math
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    import altair as alt

    HAS_ALTAIR = True
except ImportError:
    HAS_ALTAIR = False


@dataclass
class CheckerConfig:
    """第2ステージ押し目チェッカー（v9：ステージ判定厳格化・RR比・日本株注文目安・視認性改善チャート版）の設定値"""
    box_lookback: int = 35                # ボックス・谷線/山線算出の参照期間（営業日）
    valley_tolerance_pct: float = 5.0     # 谷線からの許容乖離率（%）
    near_pullback_pct: float = 8.0        # 「押し目に近い」とみなす谷線乖離上限（%）
    stop_buffer_pct: float = 1.5          # 谷線割れ逆指値の余裕幅（%）
    cmf_period: int = 20                  # CMF期間
    mfi_period: int = 14                  # MFI期間
    rs_period: int = 20                   # RSライン比較期間
    rs_rebound_min_pct: float = 1.0       # RS押し目反発とみなす直近安値からの戻し幅（%）

    # 高値圏圧縮・売り抜け精度向上パラメータ
    high_zone_pct: float = 5.0            # 直近高値から何%以内を「高値圏」とみなすか
    squeeze_range_pct: float = 4.5        # 直近5日の高安値幅が何%以内なら「高値圏圧縮（スクイーズ）」とみなすか
    upper_wick_ratio: float = 3.0         # 長い上ヒゲ陰線判定（上ヒゲ長 / 実体長）
    vol_spike_mult: float = 1.5           # 売り抜け陰線とみなす出来高倍率（20日平均出来高比）
    upper_wick_count_th: int = 2          # 直近10日で「高値圏＋出来高増＋長い上ヒゲ陰線」が何回出たら警戒するか

    # ステージ理論（ウェインスタイン＆ミネルヴィニ準拠）パラメータ
    stage2_slope_days: int = 20           # 150日線・200日線の上向き判定期間（約1か月＝20営業日）
    stage2_min_from_52w_low_pct: float = 25.0   # 個別株：52週安値からの最低上昇率（%）
    stage2_etf_min_from_52w_low_pct: float = 15.0  # セクターETF：52週安値からの最低上昇率（%）
    stage2_max_from_52w_high_pct: float = 25.0  # 52週高値からの最大下落幅（%）


# 米国11セクター（S&P500全11セクターETF・代表ETFティッカー付き）
ALL_US_SECTORS: List[str] = [
    "XLK（テクノロジー・IT）",
    "XLP（生活必需品）",
    "XLY（一般消費財・小売）",
    "XLV（ヘルスケア・医療）",
    "XLF（金融）",
    "XLI（資本財・インフラ）",
    "XLC（通信・メディア）",
    "XLE（エネルギー）",
    "XLB（素材）",
    "XLRE（不動産）",
    "XLU（公益事業）",
]

US_SECTOR_ETF_MAP: Dict[str, str] = {
    "XLK（テクノロジー・IT）": "XLK",
    "XLP（生活必需品）": "XLP",
    "XLY（一般消費財・小売）": "XLY",
    "XLV（ヘルスケア・医療）": "XLV",
    "XLF（金融）": "XLF",
    "XLI（資本財・インフラ）": "XLI",
    "XLC（通信・メディア）": "XLC",
    "XLE（エネルギー）": "XLE",
    "XLB（素材）": "XLB",
    "XLRE（不動産）": "XLRE",
    "XLU（公益事業）": "XLU",
}

ALL_JP_SECTORS: List[str] = [
    "電機・精密・半導体",
    "自動車・輸送機器",
    "ゲーム・エンタメ・メディア",
    "情報通信・ITサービス",
    "食品・日用品・小売",
    "医薬品・ヘルスケア",
    "銀行・証券・保険",
    "総合商社・卸売",
    "機械・重工・建設",
    "化学・鉄鋼・素材",
    "不動産",
    "電力・ガス・エネルギー",
]

JP_SECTOR_PROXY_MAP: Dict[str, List[str]] = {
    "電機・精密・半導体": ["1613.T", "6758.T", "8035.T"],
    "自動車・輸送機器": ["1622.T", "7203.T", "7267.T"],
    "ゲーム・エンタメ・メディア": ["7974.T", "7832.T", "9697.T"],
    "情報通信・ITサービス": ["1626.T", "9432.T", "9984.T"],
    "食品・日用品・小売": ["1617.T", "9983.T", "2914.T"],
    "医薬品・ヘルスケア": ["1621.T", "4568.T", "4519.T"],
    "銀行・証券・保険": ["1615.T", "8306.T", "8766.T"],
    "総合商社・卸売": ["1629.T", "8058.T", "8001.T"],
    "機械・重工・建設": ["1624.T", "7011.T", "6367.T"],
    "化学・鉄鋼・素材": ["1620.T", "4063.T", "5401.T"],
    "不動産": ["1633.T", "8801.T", "8802.T"],
    "電力・ガス・エネルギー": ["1618.T", "1627.T", "5020.T"],
}

SECTOR_ETF_TICKERS = set(US_SECTOR_ETF_MAP.values()) | {
    "1613.T", "1622.T", "1626.T", "1617.T", "1621.T", "1615.T",
    "1629.T", "1624.T", "1620.T", "1633.T", "1618.T", "1627.T",
    "SPY", "QQQ", "DIA", "IWM", "VOO", "VTI", "1306.T", "1321.T",
}

US_SECTOR_MAP: Dict[str, str] = {
    "Technology": "XLK（テクノロジー・IT）",
    "Consumer Defensive": "XLP（生活必需品）",
    "Consumer Cyclical": "XLY（一般消費財・小売）",
    "Healthcare": "XLV（ヘルスケア・医療）",
    "Financial Services": "XLF（金融）",
    "Industrials": "XLI（資本財・インフラ）",
    "Communication Services": "XLC（通信・メディア）",
    "Energy": "XLE（エネルギー）",
    "Basic Materials": "XLB（素材）",
    "Real Estate": "XLRE（不動産）",
    "Utilities": "XLU（公益事業）",
}

JP_SECTOR_MAP: Dict[str, str] = {
    "Technology": "電機・精密・半導体",
    "Consumer Cyclical": "自動車・輸送機器",
    "Consumer Defensive": "食品・日用品・小売",
    "Healthcare": "医薬品・ヘルスケア",
    "Financial Services": "銀行・証券・保険",
    "Industrials": "機械・重工・建設",
    "Communication Services": "情報通信・ITサービス",
    "Energy": "電力・ガス・エネルギー",
    "Basic Materials": "化学・鉄鋼・素材",
    "Real Estate": "不動産",
    "Utilities": "電力・ガス・エネルギー",
}

US_ETF_HOLDINGS: Dict[str, Dict[str, Tuple[str, str, float]]] = {
    "XLK（テクノロジー・IT）": {
        "AAPL": ("アップル", "XLK（テクノロジー・IT）", 21.5),
        "NVDA": ("エヌビディア", "XLK（テクノロジー・IT）", 20.5),
        "MSFT": ("マイクロソフト", "XLK（テクノロジー・IT）", 19.5),
        "AVGO": ("ブロードコム", "XLK（テクノロジー・IT）", 5.0),
        "CRM": ("セールスフォース", "XLK（テクノロジー・IT）", 2.8),
        "ORCL": ("オラクル", "XLK（テクノロジー・IT）", 2.6),
        "AMD": ("AMD", "XLK（テクノロジー・IT）", 2.4),
        "ADBE": ("アドビ", "XLK（テクノロジー・IT）", 2.1),
        "CSCO": ("シスコシステムズ", "XLK（テクノロジー・IT）", 1.9),
        "ACN": ("アクセンチュア", "XLK（テクノロジー・IT）", 1.8),
        "QCOM": ("クアルコム", "XLK（テクノロジー・IT）", 1.7),
        "INTU": ("インテュイット", "XLK（テクノロジー・IT）", 1.6),
        "TXN": ("テキサス・インスツルメンツ", "XLK（テクノロジー・IT）", 1.5),
        "NOW": ("サービスナウ", "XLK（テクノロジー・IT）", 1.5),
        "AMAT": ("アプライド・マテリアルズ", "XLK（テクノロジー・IT）", 1.4),
        "PANW": ("パロアルトネットワークス", "XLK（テクノロジー・IT）", 1.2),
        "MU": ("マイクロン・テクノロジー", "XLK（テクノロジー・IT）", 1.1),
        "LRCX": ("ラムリサーチ", "XLK（テクノロジー・IT）", 1.0),
        "KLAC": ("KLA", "XLK（テクノロジー・IT）", 1.0),
        "INTC": ("インテル", "XLK（テクノロジー・IT）", 0.9),
    },
    "XLP（生活必需品）": {
        "WMT": ("ウォルマート", "XLP（生活必需品）", 14.5),
        "COST": ("コストコ", "XLP（生活必需品）", 13.8),
        "PG": ("P&G（プロクター＆ギャンブル）", "XLP（生活必需品）", 13.2),
        "KO": ("コカ・コーラ", "XLP（生活必需品）", 8.8),
        "PEP": ("ペプシコ", "XLP（生活必需品）", 7.6),
        "PM": ("フィリップ・モリス", "XLP（生活必需品）", 5.8),
        "MDLZ": ("モンデリーズ", "XLP（生活必需品）", 3.6),
        "CL": ("コルゲート・パルモリーブ", "XLP（生活必需品）", 3.2),
        "MO": ("アルトリア・グループ", "XLP（生活必需品）", 3.1),
        "TGT": ("ターゲット", "XLP（生活必需品）", 2.8),
        "KR": ("クローガー", "XLP（生活必需品）", 1.8),
        "KMB": ("キンバリー・クラーク", "XLP（生活必需品）", 1.7),
        "GIS": ("ゼネラル・ミルズ", "XLP（生活必需品）", 1.6),
        "SYY": ("シスコ", "XLP（生活必需品）", 1.5),
        "KHC": ("クラフト・ハインツ", "XLP（生活必需品）", 1.4),
        "HSY": ("ハーシー", "XLP（生活必需品）", 1.2),
    },
    "XLY（一般消費財・小売）": {
        "AMZN": ("アマゾン", "XLY（一般消費財・小売）", 23.0),
        "TSLA": ("テスラ", "XLY（一般消費財・小売）", 15.5),
        "HD": ("ホーム・デポ", "XLY（一般消費財・小売）", 9.2),
        "MCD": ("マクドナルド", "XLY（一般消費財・小売）", 5.2),
        "LOW": ("ロウズ", "XLY（一般消費財・小売）", 3.6),
        "BKNG": ("ブッキング・ホールディングス", "XLY（一般消費財・小売）", 3.5),
        "TJX": ("TJXカンパニーズ", "XLY（一般消費財・小売）", 3.3),
        "NKE": ("ナイキ", "XLY（一般消費財・小売）", 2.8),
        "SBUX": ("スターバックス", "XLY（一般消費財・小売）", 2.7),
        "CMG": ("チポトレ", "XLY（一般消費財・小売）", 2.1),
    },
    "XLV（ヘルスケア・医療）": {
        "LLY": ("イーライリリー", "XLV（ヘルスケア・医療）", 14.2),
        "UNH": ("ユナイテッドヘルス", "XLV（ヘルスケア・医療）", 10.5),
        "JNJ": ("ジョンソン・エンド・ジョンソン", "XLV（ヘルスケア・医療）", 7.4),
        "ABBV": ("アッヴィ", "XLV（ヘルスケア・医療）", 6.2),
        "MRK": ("メルク", "XLV（ヘルスケア・医療）", 5.5),
        "TMO": ("サーモフィッシャー", "XLV（ヘルスケア・医療）", 4.3),
        "ABT": ("アボット・ラボラトリーズ", "XLV（ヘルスケア・医療）", 3.9),
        "ISRG": ("インテュイティブサージカル", "XLV（ヘルスケア・医療）", 3.5),
        "AMGN": ("アムジェン", "XLV（ヘルスケア・医療）", 3.2),
        "PFE": ("ファイザー", "XLV（ヘルスケア・医療）", 3.0),
    },
    "XLF（金融）": {
        "BRK-B": ("バークシャー・ハサウェイ", "XLF（金融）", 13.5),
        "JPM": ("JPモルガン・チェース", "XLF（金融）", 10.2),
        "V": ("ビザ", "XLF（金融）", 7.8),
        "MA": ("マスターカード", "XLF（金融）", 6.5),
        "BAC": ("バンク・オブ・アメリカ", "XLF（金融）", 4.6),
        "WFC": ("ウェルズ・ファーゴ", "XLF（金融）", 3.8),
        "GS": ("ゴールドマン・サックス", "XLF（金融）", 3.1),
        "MS": ("モルガン・スタンレー", "XLF（金融）", 2.8),
        "BLK": ("ブラックロック", "XLF（金融）", 2.5),
        "AXP": ("アメリカン・エキスプレス", "XLF（金融）", 2.4),
    },
    "XLI（資本財・インフラ）": {
        "GE": ("GEエアロスペース", "XLI（資本財・インフラ）", 5.4),
        "CAT": ("キャタピラー", "XLI（資本財・インフラ）", 4.8),
        "RTX": ("RTX（レイセオン）", "XLI（資本財・インフラ）", 4.2),
        "UNP": ("ユニオン・パシフィック", "XLI（資本財・インフラ）", 3.8),
        "HON": ("ハネウェル", "XLI（資本財・インフラ）", 3.6),
        "ETN": ("イートン", "XLI（資本財・インフラ）", 3.5),
        "BA": ("ボーイング", "XLI（資本財・インフラ）", 3.1),
        "DE": ("ディア・アンド・カンパニー", "XLI（資本財・インフラ）", 2.9),
        "LMT": ("ロッキード・マーティン", "XLI（資本財・インフラ）", 2.8),
    },
    "XLC（通信・メディア）": {
        "META": ("メタ・プラットフォームズ", "XLC（通信・メディア）", 22.5),
        "GOOGL": ("アルファベット（Google）", "XLC（通信・メディア）", 13.0),
        "GOOG": ("アルファベット（Google C）", "XLC（通信・メディア）", 11.0),
        "NFLX": ("ネットフリックス", "XLC（通信・メディア）", 6.8),
        "DIS": ("ウォルト・ディズニー", "XLC（通信・メディア）", 4.5),
        "TMUS": ("TモバイルUS", "XLC（通信・メディア）", 4.4),
        "VZ": ("ベライゾン", "XLC（通信・メディア）", 4.1),
        "T": ("AT&T", "XLC（通信・メディア）", 3.8),
        "CMCSA": ("コムキャスト", "XLC（通信・メディア）", 3.7),
    },
    "XLE（エネルギー）": {
        "XOM": ("エクソンモービル", "XLE（エネルギー）", 23.5),
        "CVX": ("シェブロン", "XLE（エネルギー）", 16.5),
        "COP": ("コノコフィリップス", "XLE（エネルギー）", 7.8),
        "EOG": ("EOGリソーシズ", "XLE（エネルギー）", 4.8),
        "SLB": ("シュルンベルジェ", "XLE（エネルギー）", 4.5),
        "MPC": ("マラソン・ペトロリアム", "XLE（エネルギー）", 4.0),
        "PSX": ("フィリップス66", "XLE（エネルギー）", 3.8),
    },
    "XLB（素材）": {
        "LIN": ("リンデ", "XLB（素材）", 21.0),
        "SHW": ("シャーウィン・ウィリアムズ", "XLB（素材）", 9.5),
        "APD": ("エアープロダクツ", "XLB（素材）", 7.8),
        "ECL": ("エコラボ", "XLB（素材）", 7.2),
        "NEM": ("ニューモント", "XLB（素材）", 6.5),
        "FCX": ("フリーポート・マクモラン", "XLB（素材）", 6.2),
        "NUE": ("ニューコア", "XLB（素材）", 4.1),
    },
    "XLRE（不動産）": {
        "PLD": ("プロロジス", "XLRE（不動産）", 12.5),
        "AMT": ("アメリカン・タワー", "XLRE（不動産）", 10.8),
        "EQIX": ("エクイニクス", "XLRE（不動産）", 9.5),
        "WELL": ("ウェルタワー", "XLRE（不動産）", 7.4),
        "SPG": ("サイモン・プロパティ", "XLRE（不動産）", 5.8),
        "O": ("リアルティ・インカム", "XLRE（不動産）", 5.5),
        "DLR": ("デジタル・リアルティ", "XLRE（不動産）", 5.2),
    },
    "XLU（公益事業）": {
        "NEE": ("ネクステラ・エナジー", "XLU（公益事業）", 14.8),
        "SO": ("サザン", "XLU（公益事業）", 8.6),
        "DUK": ("デューク・エナジー", "XLU（公益事業）", 8.2),
        "CEG": ("コンステレーション・エナジー", "XLU（公益事業）", 7.5),
        "SRE": ("センプラ", "XLU（公益事業）", 5.1),
        "AEP": ("アメリカン・エレクトリック", "XLU（公益事業）", 4.9),
        "D": ("ドミニオン・エナジー", "XLU（公益事業）", 4.5),
    },
}

JP_STOCK_MASTER: Dict[str, Tuple[str, str, float]] = {
    "7974.T": ("任天堂", "ゲーム・エンタメ・メディア", 22.0),
    "9697.T": ("カプコン", "ゲーム・エンタメ・メディア", 8.5),
    "7832.T": ("バンダイナムコHD", "ゲーム・エンタメ・メディア", 11.0),
    "9766.T": ("コナミグループ", "ゲーム・エンタメ・メディア", 9.0),
    "6758.T": ("ソニーグループ", "電機・精密・半導体", 14.5),
    "6861.T": ("キーエンス", "電機・精密・半導体", 12.0),
    "8035.T": ("東京エレクトロン", "電機・精密・半導体", 13.5),
    "6857.T": ("アドバンテスト", "電機・精密・半導体", 9.0),
    "6501.T": ("日立製作所", "電機・精密・半導体", 11.0),
    "6981.T": ("村田製作所", "電機・精密・半導体", 6.5),
    "7203.T": ("トヨタ自動車", "自動車・輸送機器", 28.0),
    "7267.T": ("ホンダ", "自動車・輸送機器", 11.5),
    "6902.T": ("デンソー", "自動車・輸送機器", 8.5),
    "9984.T": ("ソフトバンクグループ", "情報通信・ITサービス", 18.5),
    "9432.T": ("NTT", "情報通信・ITサービス", 15.0),
    "9433.T": ("KDDI", "情報通信・ITサービス", 12.5),
    "6098.T": ("リクルートHD", "情報通信・ITサービス", 15.5),
    "9983.T": ("ファーストリテイリング", "食品・日用品・小売", 18.0),
    "2914.T": ("JT（日本たばこ産業）", "食品・日用品・小売", 12.0),
    "3382.T": ("セブン＆アイHD", "食品・日用品・小売", 10.5),
    "4452.T": ("花王", "食品・日用品・小売", 7.5),
    "2802.T": ("味の素", "食品・日用品・小売", 6.5),
    "8306.T": ("三菱UFJフィナンシャルG", "銀行・証券・保険", 22.0),
    "8316.T": ("三井住友フィナンシャルG", "銀行・証券・保険", 15.0),
    "8411.T": ("みずほフィナンシャルG", "銀行・証券・保険", 10.0),
    "8766.T": ("東京海上HD", "銀行・証券・保険", 11.5),
    "8058.T": ("三菱商事", "総合商社・卸売", 22.0),
    "8001.T": ("伊藤忠商事", "総合商社・卸売", 20.5),
    "8031.T": ("三井物産", "総合商社・卸売", 18.5),
    "8053.T": ("住友商事", "総合商社・卸売", 11.0),
    "8002.T": ("丸紅", "総合商社・卸売", 10.5),
    "7011.T": ("三菱重工業", "機械・重工・建設", 16.0),
    "6367.T": ("ダイキン工業", "機械・重工・建設", 14.5),
    "6301.T": ("コマツ", "機械・重工・建設", 11.5),
    "7012.T": ("川崎重工業", "機械・重工・建設", 6.5),
    "4519.T": ("中外製薬", "医薬品・ヘルスケア", 16.0),
    "4568.T": ("第一三共", "医薬品・ヘルスケア", 17.5),
    "4502.T": ("武田薬品工業", "医薬品・ヘルスケア", 14.5),
    "4578.T": ("大塚HD", "医薬品・ヘルスケア", 8.5),
    "4063.T": ("信越化学工業", "化学・鉄鋼・素材", 20.0),
    "5401.T": ("日本製鉄", "化学・鉄鋼・素材", 10.5),
    "4188.T": ("三菱ケミカルG", "化学・鉄鋼・素材", 6.5),
    "8801.T": ("三井不動産", "不動産", 22.0),
    "8802.T": ("三菱地所", "不動産", 19.0),
    "8830.T": ("住友不動産", "不動産", 14.0),
    "5020.T": ("ENEOSホールディングス", "電力・ガス・エネルギー", 18.0),
    "1605.T": ("INPEX", "電力・ガス・エネルギー", 16.5),
    "9501.T": ("東京電力HD", "電力・ガス・エネルギー", 11.0),
    "9503.T": ("関西電力", "電力・ガス・エネルギー", 12.5),
}

FLAT_US_HOLDINGS: Dict[str, Tuple[str, str, float]] = {}
for _sec_label, _stocks in US_ETF_HOLDINGS.items():
    for _tk, _meta in _stocks.items():
        FLAT_US_HOLDINGS[_tk] = _meta


def format_price(value: float, market: str, order_round: Optional[str] = None) -> str:
    """
    市場ごとの価格表示フォーマット。
    日本株で order_round="floor" を指定すると、実注文向けに1円未満を安全側へ切り捨てた整数円を返す。
    """
    if value is None or np.isnan(value):
        return "N/A"
    if market == "日本株":
        if order_round == "floor":
            return f"{int(math.floor(value)):,}円"
        if order_round == "ceil":
            return f"{int(math.ceil(value)):,}円"
        return f"{value:,.1f}円" if abs(value - round(value)) >= 0.05 else f"{int(round(value)):,}円"
    if market == "米国株":
        return f"${value:,.2f}"
    return f"{value:,.2f}"


def normalize_ohlcv_df(df: pd.DataFrame, ticker: Optional[str] = None) -> pd.DataFrame:
    """yfinanceのバージョン差異（MultiIndexの並び順など）を吸収して標準OHLCVデータフレームに整形する"""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        lvl0 = set(out.columns.get_level_values(0))
        lvl1 = set(out.columns.get_level_values(1))
        price_cols = {"Open", "High", "Low", "Close", "Volume"}

        if ticker and ticker in lvl0:
            out = out[ticker].copy()
        elif ticker and ticker in lvl1:
            out = out.xs(ticker, axis=1, level=1).copy()
        elif len(lvl0 & price_cols) >= 3:
            out.columns = out.columns.get_level_values(0)
        elif len(lvl1 & price_cols) >= 3:
            out.columns = out.columns.get_level_values(1)

    if out.columns.duplicated().any():
        out = out.loc[:, ~out.columns.duplicated()]

    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in out.columns for col in required):
        return pd.DataFrame()

    return out[required].dropna(subset=["Open", "High", "Low", "Close", "Volume"])


def get_sector_tickers(market: str, sector: str) -> List[str]:
    if market == "米国株":
        holdings = US_ETF_HOLDINGS.get(sector, {})
        return list(holdings.keys())
    if market == "日本株":
        return [tk for tk, (_, sec, _) in JP_STOCK_MASTER.items() if sec == sector]
    return []


def detect_market(ticker: str) -> str:
    t = ticker.strip().upper()
    if t.endswith(".T"):
        return "日本株"
    if t.endswith((".HK", ".L", ".DE", ".TO", "-USD")):
        return "その他市場"
    return "米国株"


def resolve_benchmark_auto(ticker: str, override_bench: str = "") -> Tuple[str, str]:
    manual = override_bench.strip().upper()
    if manual:
        return manual, f"{manual}（手動指定）"

    t = ticker.strip().upper()
    if t.endswith(".T"):
        return "^N225", "日経平均株価 (^N225) [自動判定]"
    if t.endswith(".HK"):
        return "^HSI", "ハンセン指数 (^HSI) [自動判定]"
    if t.endswith(".L"):
        return "^FTSE", "FTSE 100 (^FTSE) [自動判定]"
    if t.endswith(".DE"):
        return "^GDAXI", "DAX (^GDAXI) [自動判定]"
    if t.endswith(".TO"):
        return "^GSPTSE", "S&P/TSX (^GSPTSE) [自動判定]"
    if t.endswith("-USD"):
        return "BTC-USD", "ビットコイン (BTC-USD) [自動判定]"
    return "^GSPC", "S&P 500 (^GSPC) [自動判定]"


def fetch_ticker_metadata(ticker: str) -> Dict:
    t = ticker.strip().upper()
    market = detect_market(t)

    for sec_name, etf_tk in US_SECTOR_ETF_MAP.items():
        if t == etf_tk:
            return {
                "stock_name": f"米国セクターETF（{sec_name}）",
                "market": "米国株",
                "sector": sec_name,
                "sector_weight_pct": 100.0,
                "weight_source": "米国セクター全体ETF",
                "market_cap": None,
            }

    if market == "米国株" and t in FLAT_US_HOLDINGS:
        name, sector, weight_pct = FLAT_US_HOLDINGS[t]
        return {
            "stock_name": name,
            "market": market,
            "sector": sector,
            "sector_weight_pct": weight_pct,
            "weight_source": "米国セクターETF代表構成比目安",
            "market_cap": None,
        }

    if market == "日本株" and t in JP_STOCK_MASTER:
        name, sector, weight_pct = JP_STOCK_MASTER[t]
        return {
            "stock_name": name,
            "market": market,
            "sector": sector,
            "sector_weight_pct": weight_pct,
            "weight_source": "アプリ内蔵・東証業種内代表ウェイト目安",
            "market_cap": None,
        }

    name = t
    sector = "その他（米国株）" if market == "米国株" else ("その他（日本株）" if market == "日本株" else "その他")
    mcap: Optional[float] = None

    try:
        tk_obj = yf.Ticker(t)
        info = tk_obj.info or {}
        raw_name = info.get("shortName") or info.get("longName")
        if raw_name:
            name = str(raw_name)

        raw_sector = info.get("sector") or ""
        if raw_sector:
            if market == "日本株":
                sector = JP_SECTOR_MAP.get(str(raw_sector), str(raw_sector))
            else:
                sector = US_SECTOR_MAP.get(str(raw_sector), str(raw_sector))

        raw_mcap = info.get("marketCap")
        if raw_mcap and float(raw_mcap) > 0:
            mcap = float(raw_mcap)
    except Exception:
        pass

    if mcap is None:
        try:
            fi = yf.Ticker(t).fast_info
            if fi and getattr(fi, "market_cap", None):
                mcap = float(fi.market_cap)
        except Exception:
            pass

    return {
        "stock_name": name,
        "market": market,
        "sector": sector,
        "sector_weight_pct": None,
        "weight_source": "ウォッチリスト内時価総額比",
        "market_cap": mcap,
    }


def format_importance_badge(weight_pct: float) -> str:
    if weight_pct >= 99.0:
        return "🌐 100%（セクター全体ETF）"
    if weight_pct >= 15.0:
        return f"👑 約{weight_pct:.1f}%（超主力・セクターの顔）"
    if weight_pct >= 8.0:
        return f"⭐ 約{weight_pct:.1f}%（主力・重要銘柄）"
    if weight_pct >= 3.0:
        return f"📌 約{weight_pct:.1f}%（中核銘柄）"
    return f"🔹 約{weight_pct:.1f}%（準主力・分散枠）"


def calc_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def calc_cmf(df: pd.DataFrame, period: int = 20) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    vol = df["Volume"].astype(float)

    hl_range = (high - low).replace(0, np.nan)
    mf_multiplier = (((close - low) - (high - close)) / hl_range).fillna(0.0)
    mf_volume = mf_multiplier * vol
    vol_sum = vol.rolling(period, min_periods=period).sum().replace(0, np.nan)
    cmf = mf_volume.rolling(period, min_periods=period).sum() / vol_sum
    return cmf.fillna(0.0)


def calc_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    rmf = tp * df["Volume"].astype(float)
    tp_diff = tp.diff()

    pos_mf = np.where(tp_diff > 0, rmf, 0.0)
    neg_mf = np.where(tp_diff < 0, rmf, 0.0)

    pos_sum = pd.Series(pos_mf, index=df.index).rolling(period, min_periods=period).sum()
    neg_sum = pd.Series(neg_mf, index=df.index).rolling(period, min_periods=period).sum()

    mfi = pd.Series(50.0, index=df.index, dtype=float)
    both_valid = pos_sum.notna() & neg_sum.notna()
    only_pos = both_valid & (neg_sum == 0) & (pos_sum > 0)
    only_neg = both_valid & (pos_sum == 0) & (neg_sum > 0)
    normal = both_valid & (pos_sum > 0) & (neg_sum > 0)

    mfi.loc[only_pos] = 100.0
    mfi.loc[only_neg] = 0.0
    mfi.loc[normal] = 100.0 - (100.0 / (1.0 + (pos_sum.loc[normal] / neg_sum.loc[normal])))
    return mfi.fillna(50.0)


def calc_obv_normalized(df: pd.DataFrame, lookback: int = 60) -> pd.Series:
    direction = np.sign(df["Close"].diff().fillna(0.0))
    obv = (direction * df["Volume"].astype(float)).cumsum()
    rolling_min = obv.rolling(lookback, min_periods=10).min()
    rolling_max = obv.rolling(lookback, min_periods=10).max()
    denom = (rolling_max - rolling_min).replace(0, np.nan)
    norm = ((obv - rolling_min) / denom) * 100.0
    return norm.fillna(50.0)


def analyze_stage_theory(
    df: pd.DataFrame,
    is_etf: bool = False,
    cfg: CheckerConfig = CheckerConfig(),
) -> Dict:
    """
    ウェインスタイン＆ミネルヴィニ理論準拠の精密ステージ判定。
    ・条件⑤に200日線との比較を明記
    ・移行期を「直前（6/7条件以上等）」と「移行初期（4〜5/7条件）」に細分化し楽観バイアスを抑制
    """
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)

    sma20 = calc_sma(close, 20)
    sma50 = calc_sma(close, 50)
    sma150 = calc_sma(close, 150)
    sma200 = calc_sma(close, 200)

    c = float(close.iloc[-1])
    s20 = float(sma20.iloc[-1]) if not np.isnan(sma20.iloc[-1]) else np.nan
    s50 = float(sma50.iloc[-1]) if not np.isnan(sma50.iloc[-1]) else np.nan
    s150 = float(sma150.iloc[-1]) if not np.isnan(sma150.iloc[-1]) else np.nan
    s200 = float(sma200.iloc[-1]) if not np.isnan(sma200.iloc[-1]) else np.nan

    slope_n = cfg.stage2_slope_days
    has_200_history = (len(sma200.dropna()) > slope_n) and (len(sma150.dropna()) > slope_n)

    def _slope_pct(series: pd.Series, step: int) -> Optional[float]:
        valid = series.dropna()
        if len(valid) <= step:
            return None
        prev_val = float(valid.iloc[-1 - step])
        curr_val = float(valid.iloc[-1])
        if prev_val <= 0:
            return None
        return ((curr_val - prev_val) / prev_val) * 100.0

    s20_slope_pct = _slope_pct(sma20, 5)
    s50_slope_pct = _slope_pct(sma50, 10)
    s150_slope_pct = _slope_pct(sma150, slope_n)
    s200_slope_pct = _slope_pct(sma200, slope_n)

    win_52w = min(len(df), 252)
    high_52w = float(high.iloc[-win_52w:].max())
    low_52w = float(low.iloc[-win_52w:].min())
    pct_above_52w_low = ((c - low_52w) / max(low_52w, 1e-9)) * 100.0
    pct_from_52w_high = ((c - high_52w) / max(high_52w, 1e-9)) * 100.0

    min_low_th = cfg.stage2_etf_min_from_52w_low_pct if is_etf else cfg.stage2_min_from_52w_low_pct
    max_high_dd_th = cfg.stage2_max_from_52w_high_pct

    if not has_200_history or np.isnan(s50) or np.isnan(s150) or np.isnan(s200):
        checklist = [
            ("長期データ充足（200日線＋1か月推移）", False, f"データ数 {len(df)}営業日（約220営業日以上が必要）"),
        ]
        return {
            "stage_code": "insufficient",
            "stage_num": 0,
            "is_stage2": False,
            "is_emerging_stage2": False,
            "stage_label": "判定保留（上場期間・長期データ不足）",
            "badge": "⏸️ 長期データ不足（判定保留）",
            "priority": 4,
            "detail": "200日移動平均線の傾きを確認できるデータ期間（約220営業日以上）が不足しています",
            "passed_count": 0,
            "total_checks": 7,
            "checklist": checklist,
            "sma20": s20,
            "sma50": s50,
            "sma150": s150,
            "sma200": s200,
            "sma20_rising": bool(s20_slope_pct is not None and s20_slope_pct > 0),
            "sma50_rising": bool(s50_slope_pct is not None and s50_slope_pct > 0),
            "sma150_rising": bool(s150_slope_pct is not None and s150_slope_pct > 0),
            "sma200_rising": bool(s200_slope_pct is not None and s200_slope_pct > 0),
            "sma150_slope_pct": s150_slope_pct,
            "sma200_slope_pct": s200_slope_pct,
            "high_52w": high_52w,
            "low_52w": low_52w,
            "pct_above_52w_low": pct_above_52w_low,
            "pct_from_52w_high": pct_from_52w_high,
        }

    chk1_above_long = (c > s150) and (c > s200)
    chk2_150_above_200 = s150 > s200
    chk3_150_rising = (s150_slope_pct is not None) and (s150_slope_pct > 0.0)
    chk4_200_rising = (s200_slope_pct is not None) and (s200_slope_pct > 0.0)
    chk5_50_above_long = (s50 > s150) and (s50 > s200)
    chk6_above_50 = c > s50
    chk7_52w_position = (pct_above_52w_low >= min_low_th) and (pct_from_52w_high >= -max_high_dd_th)

    # 修正：条件⑤に200日線との比較も明記
    checklist = [
        ("① 終値 ＞ 150日線・200日線", chk1_above_long, f"終値 {c:.2f} / 150日 {s150:.2f} / 200日 {s200:.2f}"),
        ("② 150日線 ＞ 200日線", chk2_150_above_200, f"150日 {s150:.2f} vs 200日 {s200:.2f}"),
        ("③ 150日線（30週線相当）が上向き", chk3_150_rising, f"20日比 {s150_slope_pct:+.2f}%"),
        ("④ 200日線が1か月以上上向き", chk4_200_rising, f"20日比 {s200_slope_pct:+.2f}%"),
        ("⑤ 50日線 ＞ 150日線・200日線", chk5_50_above_long, f"50日 {s50:.2f} vs 150日 {s150:.2f} / 200日 {s200:.2f}"),
        ("⑥ 終値 ＞ 50日線（上昇基調維持）", chk6_above_50, f"50日線比 {((c - s50) / max(s50, 1e-9)) * 100.0:+.2f}%"),
        (
            f"⑦ 52週位置（安値+{min_low_th:.0f}%以上・高値-{max_high_dd_th:.0f}%以内）",
            chk7_52w_position,
            f"52週安値比 {pct_above_52w_low:+.1f}% / 52週高値比 {pct_from_52w_high:+.1f}%",
        ),
    ]

    passed_count = sum(1 for _, ok, _ in checklist if ok)
    is_stage2 = (passed_count == 7)

    dist_s50_pct = ((c - s50) / max(s50, 1e-9)) * 100.0
    dist_s150_pct = ((c - s150) / max(s150, 1e-9)) * 100.0
    s20_rising = bool(s20_slope_pct is not None and s20_slope_pct > 0.0)
    s50_rising = bool(s50_slope_pct is not None and s50_slope_pct > 0.0)

    # 修正：移行期を「直前（near）」と「移行初期（early）」に分離して過度な楽観表示を防止
    is_emerging_stage2 = False
    if is_stage2:
        stage_code = "stage2"
        stage_num = 2
        stage_label = "第2ステージ【上昇トレンド定着・押し目待ちゾーン】"
        badge = "🚀 第2ステージ定着中（7/7条件クリア）"
        priority = 1
        detail = (
            f"50日線({dist_s50_pct:+.1f}%)・150日線・200日線の全ての上で長期線も上向き"
            f"（52週高値比 {pct_from_52w_high:+.1f}%）"
        )
    elif (c < s150) and (s150_slope_pct < -0.5) and (c < s50):
        stage_code = "stage4"
        stage_num = 4
        stage_label = "第4ステージ【下降トレンド・手出し無用ゾーン】"
        badge = "🔻 第4ステージ（下降トレンド・見送り）"
        priority = 4
        detail = f"終値が下向きの150日線（{dist_s150_pct:+.1f}%）と50日線の下にあり下落基調"
    elif (
        chk1_above_long
        and (s150_slope_pct >= 0.0)
        and (dist_s50_pct >= -1.5)
        and (
            passed_count >= 6
            or (passed_count == 5 and (chk2_150_above_200 or chk4_200_rising))
        )
    ):
        stage_code = "stage1_to_2_near"
        stage_num = 1
        is_emerging_stage2 = True
        stage_label = f"第1→第2ステージ移行期【入り直前・あと一歩（{passed_count}/7条件達成）】"
        badge = f"🌱 第2ステージ入り直前（{passed_count}/7条件）"
        priority = 2
        detail = f"長期トレンド転換まであと一歩（50日線比 {dist_s50_pct:+.1f}% / 200日線傾き {s200_slope_pct:+.2f}%）"
    elif (
        chk1_above_long
        and (s150_slope_pct >= -0.5)
        and (dist_s50_pct >= -2.5)
        and (pct_above_52w_low >= min_low_th * 0.6)
        and (passed_count >= 4 and chk5_50_above_long)
        and (s20_rising or s50_rising or c > s50)
    ):
        stage_code = "stage1_to_2_early"
        stage_num = 1
        is_emerging_stage2 = True
        stage_label = f"第1→第2ステージ移行初期【長期線の向き・並び順待ち（{passed_count}/7条件達成）】"
        badge = f"🌿 第1→第2移行初期（{passed_count}/7条件・定着待ち）"
        priority = 3
        detail = f"底打ち反発の初期段階（200日線傾き {s200_slope_pct:+.2f}% / 52週高値比 {pct_from_52w_high:+.1f}%）"
    elif (
        (s150 >= s200 or pct_above_52w_low >= min_low_th)
        and (
            (c < s50 and dist_s150_pct > -5.0)
            or (abs(s150_slope_pct) <= 1.2 and c >= s200 * 0.95 and not chk6_above_50)
        )
    ):
        stage_code = "stage3"
        stage_num = 3
        stage_label = "第3ステージ【天井圏・保ち合い／分配警戒ゾーン】"
        badge = "⚠️ 第3ステージ警戒（天井圏・勢い鈍化）"
        priority = 3
        detail = f"長期上昇後の勢い鈍化・50日線割れ（50日線比 {dist_s50_pct:+.1f}% / 150日線傾き {s150_slope_pct:+.2f}%）"
    else:
        stage_code = "stage1"
        stage_num = 1
        stage_label = "第1ステージ【底練り・蓄積ゾーン（上抜け待ち）】"
        badge = "⏸️ 第1ステージ（底練り・様子見）"
        priority = 3
        detail = f"長期移動平均線付近での底固め中（150日線比 {dist_s150_pct:+.1f}% / {passed_count}/7条件）"

    return {
        "stage_code": stage_code,
        "stage_num": stage_num,
        "is_stage2": is_stage2,
        "is_emerging_stage2": is_emerging_stage2,
        "stage_label": stage_label,
        "badge": badge,
        "priority": priority,
        "detail": detail,
        "passed_count": passed_count,
        "total_checks": 7,
        "checklist": checklist,
        "sma20": s20,
        "sma50": s50,
        "sma150": s150,
        "sma200": s200,
        "sma20_rising": s20_rising,
        "sma50_rising": s50_rising,
        "sma150_rising": chk3_150_rising,
        "sma200_rising": chk4_200_rising,
        "sma150_slope_pct": s150_slope_pct,
        "sma200_slope_pct": s200_slope_pct,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "pct_above_52w_low": pct_above_52w_low,
        "pct_from_52w_high": pct_from_52w_high,
    }


def detect_stage2(
    df: pd.DataFrame,
    is_etf: bool = False,
    cfg: CheckerConfig = CheckerConfig(),
) -> Tuple[bool, str]:
    info = analyze_stage_theory(df, is_etf=is_etf, cfg=cfg)
    return info["is_stage2"], info["stage_label"]


def classify_stage2_readiness(
    df: pd.DataFrame,
    is_etf: bool = True,
    cfg: CheckerConfig = CheckerConfig(),
) -> Dict:
    info = analyze_stage_theory(df, is_etf=is_etf, cfg=cfg)
    return {
        "status_code": info["stage_code"],
        "badge": info["badge"],
        "priority": info["priority"],
        "detail": info["detail"],
        "passed_count": info["passed_count"],
        "total_checks": info["total_checks"],
    }


@st.cache_data(ttl=1800, show_spinner=False)
def scan_market_sectors_stage2(market: str) -> List[Dict]:
    if market == "米国株":
        sectors = ALL_US_SECTORS
        proxy_tickers = [US_SECTOR_ETF_MAP[s] for s in sectors]
    else:
        sectors = ALL_JP_SECTORS
        proxy_tickers = [JP_SECTOR_PROXY_MAP[s][0] for s in sectors]

    try:
        raw_data = yf.download(
            tickers=list(set(proxy_tickers)),
            period="2y",
            group_by="ticker",
            progress=False,
            auto_adjust=True,
        )
    except Exception:
        raw_data = pd.DataFrame()

    sector_summary_list: List[Dict] = []
    for sec in sectors:
        candidates = [US_SECTOR_ETF_MAP[sec]] if market == "米国株" else JP_SECTOR_PROXY_MAP[sec]
        chosen_df: Optional[pd.DataFrame] = None
        used_proxy = candidates[0]

        for tk in candidates:
            try:
                sub_df = normalize_ohlcv_df(raw_data, ticker=tk)
                if len(sub_df) >= 220:
                    chosen_df = sub_df
                    used_proxy = tk
                    break
            except Exception:
                continue

        if chosen_df is None:
            for tk in candidates:
                try:
                    fb_raw = yf.download(tk, period="2y", progress=False, auto_adjust=True)
                    fb = normalize_ohlcv_df(fb_raw, ticker=tk)
                    if len(fb) >= 220:
                        chosen_df = fb
                        used_proxy = tk
                        break
                except Exception:
                    continue

        if chosen_df is not None and len(chosen_df) >= 220:
            is_etf_proxy = used_proxy in SECTOR_ETF_TICKERS
            readiness = classify_stage2_readiness(chosen_df, is_etf=is_etf_proxy)
            last_c = float(chosen_df["Close"].iloc[-1])
            ret_20d = ((last_c / float(chosen_df["Close"].iloc[-21])) - 1.0) * 100.0 if len(chosen_df) >= 21 else 0.0
            sector_summary_list.append({
                "market": market,
                "sector": sec,
                "proxy_ticker": used_proxy,
                "status_code": readiness["status_code"],
                "badge": readiness["badge"],
                "priority": readiness["priority"],
                "detail": readiness["detail"],
                "ret_20d_pct": round(ret_20d, 2),
                "passed_count": readiness["passed_count"],
            })
        else:
            sector_summary_list.append({
                "market": market,
                "sector": sec,
                "proxy_ticker": used_proxy,
                "status_code": "insufficient",
                "badge": "⏸️ データ取得待ち",
                "priority": 5,
                "detail": "代表指数データ不足（200日線算出に約1年超のデータが必要）",
                "ret_20d_pct": 0.0,
                "passed_count": 0,
            })

    return sorted(sector_summary_list, key=lambda x: (x["priority"], -x["passed_count"], -x["ret_20d_pct"]))


def detect_rebound_sign(df: pd.DataFrame) -> Tuple[bool, str]:
    if len(df) < 2:
        return False, "データ不足"

    last = df.iloc[-1]
    prev = df.iloc[-2]

    o, h, l, c = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    prev_c = float(prev["Close"])
    prev_h = float(prev["High"])

    full_range = max(h - l, 1e-9)
    lower_shadow = min(o, c) - l
    lower_shadow_ratio = lower_shadow / full_range
    close_pos_in_bar = (c - l) / full_range

    has_lower_wick = (lower_shadow_ratio >= 0.35) and (close_pos_in_bar >= 0.50)
    bullish_reversal = (c > o) and (c > prev_c)
    broke_prev_high = c > prev_h

    ok = has_lower_wick or bullish_reversal or broke_prev_high
    reasons = []
    if has_lower_wick:
        reasons.append(f"下ヒゲ比率{lower_shadow_ratio*100:.0f}%")
    if bullish_reversal:
        reasons.append("前日超え陽線")
    if broke_prev_high:
        reasons.append("前日高値突破")

    detail = " / ".join(reasons) if reasons else "明確な反発足まだ未確認"
    return ok, detail


def analyze_high_zone_and_distribution(
    df: pd.DataFrame,
    box_df: pd.DataFrame,
    cmf_series: pd.Series,
    obv_norm_series: pd.Series,
    cfg: CheckerConfig,
) -> Dict:
    last_close = float(df["Close"].iloc[-1])
    box_high = float(box_df["High"].max())
    dist_from_high_pct = ((box_high - last_close) / max(box_high, 1e-9)) * 100.0
    in_high_zone = dist_from_high_pct <= cfg.high_zone_pct

    recent_5 = df.iloc[-5:]
    range_5d_pct = ((float(recent_5["High"].max()) - float(recent_5["Low"].min())) / max(last_close, 1e-9)) * 100.0
    vol_20_avg_raw = float(df["Volume"].rolling(20, min_periods=5).mean().iloc[-1])
    vol_20_avg = vol_20_avg_raw if (not np.isnan(vol_20_avg_raw) and vol_20_avg_raw > 0) else 1.0
    vol_5_avg = float(recent_5["Volume"].mean())
    vol_contracting = vol_5_avg <= vol_20_avg * 1.05

    is_high_squeeze = in_high_zone and (range_5d_pct <= cfg.squeeze_range_pct) and vol_contracting

    recent_10 = df.iloc[-10:].copy()
    recent_10["vol_ma20"] = df["Volume"].rolling(20, min_periods=5).mean().iloc[-10:]

    heavy_dist_bars = 0
    light_upper_wicks = 0

    for _, row in recent_10.iterrows():
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        v = float(row["Volume"])
        v_avg = float(row["vol_ma20"]) if (not np.isnan(row["vol_ma20"]) and row["vol_ma20"] > 0) else vol_20_avg

        bar_in_high = ((box_high - h) / max(box_high, 1e-9)) * 100.0 <= cfg.high_zone_pct
        if not bar_in_high:
            continue

        body = abs(c - o)
        upper_wick = h - max(o, c)
        is_bearish = c < o
        is_long_upper_wick = is_bearish and (upper_wick > max(body, 1e-6) * cfg.upper_wick_ratio)
        is_vol_spike = v >= v_avg * cfg.vol_spike_mult

        if is_long_upper_wick and is_vol_spike:
            heavy_dist_bars += 1
        elif is_long_upper_wick:
            light_upper_wicks += 1

    cmf_now = float(cmf_series.iloc[-1])
    cmf_prev = float(cmf_series.iloc[-10]) if len(cmf_series) >= 10 else cmf_now
    cmf_deteriorating = (cmf_now < -0.05) or (in_high_zone and (cmf_now - cmf_prev) < -0.12 and cmf_now < 0.02)

    obv_deteriorating = False
    if len(obv_norm_series) >= 15:
        first_obv_max = float(obv_norm_series.iloc[-15:-5].max())
        last_obv_max = float(obv_norm_series.iloc[-5:].max())
        if in_high_zone and (last_obv_max < first_obv_max - 18.0):
            obv_deteriorating = True

    danger_factors: List[str] = []
    minor_notes: List[str] = []

    if heavy_dist_bars >= cfg.upper_wick_count_th:
        danger_factors.append(
            f"高値圏で出来高急増（{cfg.vol_spike_mult}倍超）を伴う長い上ヒゲ陰線が{heavy_dist_bars}回出現"
        )
    elif heavy_dist_bars == 1:
        minor_notes.append("高値圏で出来高増の上ヒゲ陰線が1回あり（単発のため即DANGER除外・経過観察）")

    if light_upper_wicks >= 2 and not is_high_squeeze:
        minor_notes.append(f"出来高を伴わない上ヒゲ陰線が{light_upper_wicks}回（含み益の自然な利確消化の範囲）")

    if cmf_deteriorating:
        danger_factors.append(f"資金流入指標CMFが悪化（現在値 {cmf_now:+.3f} / 10日前比 {cmf_now - cmf_prev:+.3f}）")
    if obv_deteriorating:
        danger_factors.append("高値圏維持に対してOBV正規化ピークが明確に切り下がり（大口売り抜け示唆）")

    is_confirmed_danger = (
        (heavy_dist_bars >= cfg.upper_wick_count_th)
        or (heavy_dist_bars >= 1 and (cmf_deteriorating or obv_deteriorating))
        or (cmf_deteriorating and obv_deteriorating)
    )

    if is_high_squeeze and not is_confirmed_danger:
        minor_notes.insert(
            0,
            f"高値圏圧縮中（直近5日値幅 {range_5d_pct:.1f}%・出来高収縮）：含み益をこなしながらエネルギー溜め",
        )

    return {
        "in_high_zone": in_high_zone,
        "dist_from_high_pct": dist_from_high_pct,
        "is_high_squeeze": is_high_squeeze,
        "range_5d_pct": range_5d_pct,
        "is_confirmed_danger": is_confirmed_danger,
        "danger_factors": danger_factors,
        "minor_notes": minor_notes,
    }


def analyze_rs_vs_benchmark(
    stock_close: pd.Series,
    bench_close: pd.Series,
    period: int = 20,
    rebound_min_pct: float = 1.0,
) -> Dict:
    if bench_close is None or bench_close.empty:
        return {
            "rs_change_pct": 0.0,
            "is_strong": False,
            "is_rebounding": False,
            "status_text": "ベンチマーク取得不可（データ不足）",
        }

    aligned = pd.DataFrame({"s": stock_close, "b": bench_close}).dropna()
    if len(aligned) < period + 5:
        return {
            "rs_change_pct": 0.0,
            "is_strong": False,
            "is_rebounding": False,
            "status_text": "データ不足",
        }

    rs = (aligned["s"] / aligned["b"].replace(0, np.nan)).dropna() * 100.0
    if len(rs) < period + 5:
        return {
            "rs_change_pct": 0.0,
            "is_strong": False,
            "is_rebounding": False,
            "status_text": "データ不足",
        }

    rs_now = float(rs.iloc[-1])
    rs_past = float(rs.iloc[-1 - period])
    rs_change_pct = ((rs_now - rs_past) / max(rs_past, 1e-9)) * 100.0

    recent_rs = rs.iloc[-10:]
    rs_min = float(recent_rs.min())
    rebound_from_low_pct = ((rs_now - rs_min) / max(rs_min, 1e-9)) * 100.0

    is_strong = rs_change_pct > 0.0 and rs_now >= float(rs.rolling(10).mean().iloc[-1])
    is_rebounding = (rebound_from_low_pct >= rebound_min_pct) and (rs_now > float(rs.iloc[-2]))

    if is_rebounding and rs_change_pct > 0:
        status_text = f"⤴️ 押し目圏から反発（{period}日比 {rs_change_pct:+.2f}%）"
    elif is_strong:
        status_text = f"↗ 指数より強い（{period}日比 {rs_change_pct:+.2f}%）"
    else:
        status_text = f"→ 指数並み・様子見（{period}日比 {rs_change_pct:+.2f}%）"

    return {
        "rs_change_pct": rs_change_pct,
        "is_strong": is_strong,
        "is_rebounding": is_rebounding,
        "status_text": status_text,
    }


def evaluate_pullback(
    ticker: str,
    override_bench: str = "",
    period: str = "2y",
    cfg: CheckerConfig = CheckerConfig(),
    bench_cache: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict:
    """ステージ理論＋押し目ルールに基づく総合評価（20日線抵抗・RR比・日本株注文目安を統合）"""
    tk_upper = ticker.strip().upper()
    bench_ticker, bench_label = resolve_benchmark_auto(tk_upper, override_bench)
    meta = fetch_ticker_metadata(tk_upper)

    raw_stock = yf.download(tk_upper, period=period, progress=False, auto_adjust=True)
    stock_df = normalize_ohlcv_df(raw_stock, ticker=tk_upper)

    if bench_cache is not None and bench_ticker in bench_cache:
        bench_df = bench_cache[bench_ticker]
    else:
        raw_bench = yf.download(bench_ticker, period=period, progress=False, auto_adjust=True)
        bench_df = normalize_ohlcv_df(raw_bench, ticker=bench_ticker)
        if bench_cache is not None:
            bench_cache[bench_ticker] = bench_df

    if len(stock_df) < 60:
        raise ValueError(f"{tk_upper} の取得データが不足しています（{len(stock_df)}営業日）。")

    close = stock_df["Close"]
    sma20 = calc_sma(close, 20)
    cmf_series = calc_cmf(stock_df, cfg.cmf_period)
    mfi_series = calc_mfi(stock_df, cfg.mfi_period)
    obv_norm_series = calc_obv_normalized(stock_df, lookback=60)

    lookback_n = min(cfg.box_lookback, len(stock_df))
    box_df = stock_df.iloc[-lookback_n:]
    box_start_date = box_df.index[0].strftime("%Y-%m-%d")
    box_end_date = box_df.index[-1].strftime("%Y-%m-%d")

    valley_line = float(box_df["Low"].min())
    mountain_line = float(box_df["High"].max())
    if float(box_df["Volume"].sum()) > 0:
        poc_price = float(box_df.loc[box_df["Volume"].idxmax(), "Close"])
    else:
        poc_price = float(box_df["Close"].iloc[-1])

    last_close = float(close.iloc[-1])
    last_sma20 = float(sma20.iloc[-1])
    sma20_rising = bool(len(sma20.dropna()) >= 6 and float(sma20.iloc[-1]) > float(sma20.iloc[-6]))
    above_sma20 = last_close >= last_sma20
    dist_sma20_pct = ((last_close - last_sma20) / max(last_sma20, 1e-9)) * 100.0

    dist_valley_pct = ((last_close - valley_line) / max(valley_line, 1e-9)) * 100.0
    pullback_target_price = valley_line * (1.0 + cfg.valley_tolerance_pct / 100.0)
    pct_to_pullback_zone = ((pullback_target_price - last_close) / max(last_close, 1e-9)) * 100.0

    stop_loss_price = valley_line * (1.0 - cfg.stop_buffer_pct / 100.0)
    risk_pct = ((stop_loss_price - last_close) / max(last_close, 1e-9)) * 100.0

    # 新規：自動山線までの上値余地とリスクリワード比（RR比）
    upside_to_mountain_pct = ((mountain_line - last_close) / max(last_close, 1e-9)) * 100.0
    risk_abs = last_close - stop_loss_price
    reward_abs = mountain_line - last_close
    rr_ratio = (reward_abs / risk_abs) if (risk_abs > 0 and reward_abs > 0) else 0.0

    total_box_vol = float(box_df["Volume"].sum())
    above_vol_ratio = float(
        (box_df.loc[box_df["Close"] > last_close, "Volume"].sum() / total_box_vol) * 100.0
    ) if total_box_vol > 0 else 0.0

    is_etf_flag = (tk_upper in SECTOR_ETF_TICKERS) or (meta.get("weight_source") == "米国セクター全体ETF")
    stage_info = analyze_stage_theory(stock_df, is_etf=is_etf_flag, cfg=cfg)
    is_stage2 = stage_info["is_stage2"]
    stage_label = stage_info["stage_label"]
    stage_code = stage_info["stage_code"]

    has_rebound, rebound_detail = detect_rebound_sign(stock_df)
    cmf_val = float(cmf_series.iloc[-1])
    mfi_val = float(mfi_series.iloc[-1])
    obv_norm_val = float(obv_norm_series.iloc[-1])

    dist_analysis = analyze_high_zone_and_distribution(stock_df, box_df, cmf_series, obv_norm_series, cfg)
    bench_close_series = bench_df["Close"] if (not bench_df.empty and "Close" in bench_df.columns) else pd.Series(dtype=float)
    rs_info = analyze_rs_vs_benchmark(
        close,
        bench_close_series,
        period=cfg.rs_period,
        rebound_min_pct=cfg.rs_rebound_min_pct,
    )

    in_mid_air = dist_valley_pct > cfg.valley_tolerance_pct
    broken_valley = last_close < valley_line

    if broken_valley or dist_analysis["is_confirmed_danger"] or stage_code == "stage4":
        signal = "🔴 DANGER"
        if stage_code == "stage4":
            signal_reason = "第4ステージ（下降トレンド：下向き150日線・50日線の下）のため見送り"
        elif broken_valley:
            signal_reason = "自動谷線（支持線）を割り込んでいるため見送り"
        else:
            signal_reason = "高値圏で出来高を伴う売り抜け・需給悪化が複合確認されたため見送り"
    elif (not is_stage2) or in_mid_air or (not has_rebound):
        signal = "🟡 WAIT"
        wait_reasons = []
        if not is_stage2:
            if stage_code == "stage3":
                wait_reasons.append("第3ステージ警戒（天井圏・勢い鈍化）")
            elif stage_code == "stage1_to_2_near":
                wait_reasons.append(f"第2ステージ入り直前（{stage_info['passed_count']}/7条件・あと一歩）")
            elif stage_code == "stage1_to_2_early":
                wait_reasons.append(f"第1→第2移行初期（{stage_info['passed_count']}/7条件・長期線定着待ち）")
            elif stage_code == "stage1":
                wait_reasons.append(f"第1ステージ（底練り中・{stage_info['passed_count']}/7条件）")
            else:
                wait_reasons.append("第2ステージ未定着（長期データ不足）")
        if dist_analysis["is_high_squeeze"]:
            wait_reasons.append(f"高値圏圧縮中（直近5日値幅 {dist_analysis['range_5d_pct']:.1f}%：上抜けまたは押し目待ち）")
        elif in_mid_air:
            wait_reasons.append(f"谷線から+{dist_valley_pct:.1f}%離れ（許容+{cfg.valley_tolerance_pct:.1f}%超の途中の空間）")
        if not above_sma20:
            wait_reasons.append(f"20日線の下（{dist_sma20_pct:+.1f}%・短期抵抗あり）")
        if not has_rebound:
            wait_reasons.append("明確な反発足待ち")
        signal_reason = " / ".join(wait_reasons) if wait_reasons else "条件待ち"
    else:
        signal = "🟢 GO"
        if above_sma20:
            signal_reason = "第2ステージ（7/7条件定着）・谷線引きつけ・20日線上・反発サインが揃い、売り抜け警戒なし"
        else:
            signal_reason = (
                f"第2ステージ定着・谷線引きつけ・反発確認（※終値は20日線比 {dist_sma20_pct:+.1f}% のため、"
                "20日線突破確認または分割エントリー推奨）"
            )

    score = 0
    if is_stage2:
        score += 25
    elif stage_code == "stage1_to_2_near":
        score += 15
    elif stage_code == "stage1_to_2_early":
        score += 10
    if above_sma20 and sma20_rising:
        score += 15
    elif above_sma20 or sma20_rising:
        score += 7
    if 0.0 <= dist_valley_pct <= cfg.valley_tolerance_pct:
        score += 20
    elif dist_valley_pct <= cfg.valley_tolerance_pct * 2:
        score += 10
    if has_rebound:
        score += 15
    if cmf_val >= 0.05 and obv_norm_val >= 40.0:
        score += 10
    if 35.0 <= mfi_val <= 70.0:
        score += 5
    if rs_info["is_strong"] or rs_info["is_rebounding"]:
        score += 10
    if dist_analysis["is_confirmed_danger"]:
        score = max(0, score - 25)
    elif dist_analysis["minor_notes"] and not dist_analysis["is_high_squeeze"]:
        score = max(0, score - 5)

    if stage_code == "stage4":
        score = min(score, 30)
    elif stage_code in ("stage1", "stage3", "insufficient"):
        score = min(score, 50)
    elif stage_code == "stage1_to_2_early":
        score = min(score, 58)
    elif stage_code == "stage1_to_2_near":
        score = min(score, 68)

    score = min(100, max(0, score))

    # チャート表示用に直近260営業日（約1年）を保持し、出来高20日平均も付与
    hist_df = stock_df.copy()
    hist_df["SMA20"] = sma20
    hist_df["SMA50"] = calc_sma(close, 50)
    hist_df["SMA150"] = calc_sma(close, 150)
    hist_df["SMA200"] = calc_sma(close, 200)
    hist_df["VolMA20"] = hist_df["Volume"].rolling(20, min_periods=5).mean()

    return {
        "ticker": tk_upper,
        "stock_name": meta["stock_name"],
        "market": meta["market"],
        "sector": meta["sector"],
        "sector_weight_pct": meta["sector_weight_pct"],
        "weight_source": meta["weight_source"],
        "market_cap": meta["market_cap"],
        "bench_ticker": bench_ticker,
        "bench_label": bench_label,
        "last_date": stock_df.index[-1].strftime("%Y-%m-%d"),
        "box_start_date": box_start_date,
        "box_end_date": box_end_date,
        "box_period": f"{box_start_date} 〜 {box_end_date}",
        "box_lookback": lookback_n,
        "signal": signal,
        "signal_reason": signal_reason,
        "score": score,
        "is_stage2": is_stage2,
        "stage_code": stage_code,
        "stage_label": stage_label,
        "stage_info": stage_info,
        "last_close": last_close,
        "sma20": last_sma20,
        "sma20_rising": sma20_rising,
        "above_sma20": above_sma20,
        "dist_sma20_pct": dist_sma20_pct,
        "valley_line": valley_line,
        "mountain_line": mountain_line,
        "dist_valley_pct": dist_valley_pct,
        "pullback_target_price": pullback_target_price,
        "pct_to_pullback_zone": pct_to_pullback_zone,
        "stop_loss_price": stop_loss_price,
        "risk_pct": risk_pct,
        "upside_to_mountain_pct": upside_to_mountain_pct,
        "rr_ratio": rr_ratio,
        "cmf": cmf_val,
        "mfi": mfi_val,
        "obv_norm": obv_norm_val,
        "rebound_detail": rebound_detail,
        "has_rebound": has_rebound,
        "rs_change_pct": rs_info["rs_change_pct"],
        "rs_is_strong": rs_info["is_strong"],
        "rs_is_rebounding": rs_info["is_rebounding"],
        "rs_status": rs_info["status_text"],
        "above_vol_ratio": above_vol_ratio,
        "poc_price": poc_price,
        "dist_analysis": dist_analysis,
        "history": hist_df.tail(260),
    }


def enrich_beginner_classifications(results: List[Dict], cfg: CheckerConfig) -> List[Dict]:
    sector_groups: Dict[str, List[Dict]] = {}
    for r in results:
        sec_key = f"{r['market']}_{r['sector']}"
        sector_groups.setdefault(sec_key, []).append(r)

    rank_map: Dict[str, Tuple[int, int]] = {}
    for sec_key, items in sector_groups.items():
        valid_sorted = sorted(
            items,
            key=lambda x: (
                0 if (x["is_stage2"] and x["dist_valley_pct"] >= 0 and not x["dist_analysis"]["is_confirmed_danger"]) else 1,
                abs(x["dist_valley_pct"]),
            ),
        )
        total_in_sec = len(items)
        for idx, item in enumerate(valid_sorted, start=1):
            rank_map[item["ticker"]] = (idx, total_in_sec)

        total_mcap = sum((it["market_cap"] or 0.0) for it in items)
        for item in items:
            if item["sector_weight_pct"] is None:
                if total_mcap > 0 and item["market_cap"]:
                    item["sector_weight_pct"] = round((item["market_cap"] / total_mcap) * 100.0, 1)
                else:
                    item["sector_weight_pct"] = round(100.0 / max(total_in_sec, 1), 1)

    for r in results:
        sec_rank, sec_total = rank_map.get(r["ticker"], (1, 1))
        r["sector_pullback_rank"] = sec_rank
        r["sector_total_count"] = sec_total

        w_pct = float(r.get("sector_weight_pct") or 0.0)
        r["importance_badge"] = format_importance_badge(w_pct)

        mkt = r["market"]
        da = r["dist_analysis"]
        is_stage2 = r["is_stage2"]
        stage_code = r["stage_code"]
        si = r["stage_info"]
        dist_v = r["dist_valley_pct"]
        has_reb = r["has_rebound"]
        cmf = r["cmf"]
        rs_strong = r["rs_is_strong"] or r["rs_is_rebounding"]
        above_20 = r["above_sma20"]

        valley_disp = format_price(r["valley_line"], mkt)
        pb_disp = format_price(r["pullback_target_price"], mkt, order_round="floor")
        stop_disp = format_price(r["stop_loss_price"], mkt, order_round="floor")
        mtn_disp = format_price(r["mountain_line"], mkt)
        sma20_disp = format_price(r["sma20"], mkt)

        in_pullback_zone = (0.0 <= dist_v <= cfg.valley_tolerance_pct)
        near_pullback_zone = (cfg.valley_tolerance_pct < dist_v <= cfg.near_pullback_pct)

        if dist_v < 0.0 or da["is_confirmed_danger"] or stage_code == "stage4":
            b_status = "⚠️ 警戒・見送り（下降トレンド／支持線割れ／売り抜け注意）"
            b_priority = 5
            if stage_code == "stage4":
                b_advice = "第4ステージ（下降トレンド：下向きの150日線・50日線の下）です。逆張りは避けて完全に見送りましょう。"
            elif dist_v < 0.0:
                b_advice = f"支持線（谷線 {valley_disp}）を割っています。底打ち確認まで手を出さず見送りです。"
            else:
                b_advice = "高値圏で売り抜けサインが出ています。新規買いは控えて様子見が安全です。"
            b_next_step = "見送り（トレンド回復待ち）"

        elif is_stage2 and in_pullback_zone and (has_reb or above_20) and (cmf > 0 or rs_strong):
            b_status = "🚀 押し目で強くて上昇中（最有力候補）"
            b_priority = 1
            sma20_note = "" if above_20 else f"（※現在20日線 {sma20_disp} の下にあるため分割エントリーまたは上抜け確認がより安全）"
            b_advice = (
                f"ステージ理論7/7条件クリアの第2ステージ定着銘柄で、理想の押し目ゾーン（谷線+{dist_v:.1f}%）にて反発と資金流入（CMF {cmf:+.2f}）を確認。"
                f"想定リスクリワード比は {r['rr_ratio']:.2f}:1、逆指値目安 {stop_disp} を守れるならエントリー最有力です。{sma20_note}"
            )
            b_next_step = f"買い検討OK（逆指値目安: {stop_disp}）"

        elif is_stage2 and in_pullback_zone and (cmf >= 0.03 or rs_strong or r["obv_norm"] >= 50.0):
            b_status = "💪 押し目で尚且つ強い（反発サイン待ち）"
            b_priority = 2
            b_advice = (
                f"第2ステージ定着かつ絶好の買いゾーン（谷線+{dist_v:.1f}%）まで引きつけ済みで、需給・指数比の強さも良好です。"
                f"陽線や下ヒゲ、または20日線（{sma20_disp}）回復が出たら買い出動の好機です。"
            )
            b_next_step = f"反発足が出たら買い（上限目安: {pb_disp}）"

        elif is_stage2 and (near_pullback_zone or (sec_total >= 2 and sec_rank == 1 and dist_v <= cfg.near_pullback_pct + 2.0)):
            b_status = "👀 セクター内で押し目に近い（待機・アラート）"
            b_priority = 3
            diff_to_zone = abs(r["pct_to_pullback_zone"])
            b_advice = (
                f"第2ステージ定着中で「{r['sector']}」セクター内 {sec_rank}/{sec_total}位 の押し目近接銘柄です。"
                f"買いゾーン上限（{pb_disp}）まであと約 {diff_to_zone:.1f}% 下がるのを待ちましょう。"
            )
            b_next_step = f"{pb_disp} 付近への押し待ち"

        elif da["is_high_squeeze"] and is_stage2:
            b_status = "🔥 高値圏でパワー蓄積中（ブレイク待ち）"
            b_priority = 3
            b_advice = (
                f"第2ステージ定着かつ高値圏で値幅がギュッと縮まっています（5日値幅 {da['range_5d_pct']:.1f}%）。"
                f"抵抗線（山線 {mtn_disp}）を出来高増で上抜けるか、押し目を作るのを待ちます。"
            )
            b_next_step = f"山線 {mtn_disp} 突破待ち"

        elif is_stage2:
            b_status = "⏸️ 上昇トレンド中・まだ高い位置（様子見）"
            b_priority = 4
            diff_to_zone = abs(r["pct_to_pullback_zone"])
            b_advice = (
                f"第2ステージ定着は良好ですが、谷線から +{dist_v:.1f}% 離れており今は割高な位置です（RR比 {r['rr_ratio']:.2f}:1）。"
                f"買いゾーン（{pb_disp} 以下、あと約 {diff_to_zone:.1f}% 下落）まで引きつけるのが安全です。"
            )
            b_next_step = f"{pb_disp} 以下まで引きつけ待ち"

        elif stage_code == "stage1_to_2_near":
            b_status = f"🌱 第2ステージ入り直前（{si['passed_count']}/7条件・あと一歩）"
            b_priority = 3
            b_advice = (
                f"第2ステージ定着まであと1〜2条件です（{si['passed_count']}/7条件達成）。"
                f"未達成項目のクリア、または押し目ゾーン（{pb_disp} 以下）への引きつけを待ちましょう。"
            )
            b_next_step = f"7/7条件達成 または {pb_disp} 押し待ち"

        elif stage_code == "stage1_to_2_early":
            b_status = f"🌿 第1→第2移行初期（{si['passed_count']}/7条件・定着待ち）"
            b_priority = 4
            sma20_caution = f"短期でも20日線（{sma20_disp}）の下にあり戻り売りに注意が必要です。" if not above_20 else ""
            b_advice = (
                f"底打ち反発の初期段階ですが、200日線の傾きや52週高値からの距離など長期条件がまだ整っていません（{si['passed_count']}/7条件）。"
                f"{sma20_caution}無理に飛び乗らず、{pb_disp} 以下の押し目か、山線（{mtn_disp}）上抜け＋第2ステージ定着を待ちましょう。"
            )
            b_next_step = f"定着待ち（押し目目安: {pb_disp} 以下）"

        elif stage_code == "stage3":
            b_status = "⚠️ 第3ステージ警戒（天井圏・勢い鈍化）"
            b_priority = 5
            b_advice = (
                "長期上昇のあとに50日線を割り込むなど勢いが鈍化している第3ステージ警戒ゾーンです。"
                "再上昇して第2ステージに復帰するまで無理に買わず様子見しましょう。"
            )
            b_next_step = "見送り（第2ステージ復帰待ち）"

        else:
            b_status = "⏸️ 第1ステージ・トレンド未定着（様子見）"
            b_priority = 5
            b_advice = (
                f"まだ底練り・調整フェーズです（第2ステージ条件 {si['passed_count']}/7項目達成）。"
                "50日・150日・200日線が上向きに揃うのを待ちます。"
            )
            b_next_step = "第2ステージ入り待ち"

        r["beginner_status"] = b_status
        r["beginner_priority"] = b_priority
        r["beginner_advice"] = b_advice
        r["beginner_next_step"] = b_next_step

    return results


def build_gemini_prompt(r: Dict) -> str:
    """Gemini相談用の整形済みテキストを生成（20日線抵抗・RR比・日本株注文目安・出典も明記）"""
    da = r["dist_analysis"]
    si = r["stage_info"]
    mkt = r["market"]
    nl = chr(10)
    danger_lines = nl.join([f"  - [本格警戒] {w}" for w in da["danger_factors"]]) if da["danger_factors"] else "  - なし"
    note_lines = nl.join([f"  - [経過観察メモ] {n}" for n in da["minor_notes"]]) if da["minor_notes"] else "  - なし"
    stage_chk_lines = nl.join([
        f"  - {'✅' if ok else '❌'} {name}（{memo}）"
        for name, ok, memo in si["checklist"]
    ])
    squeeze_text = f"はい（直近5日値幅 {da['range_5d_pct']:.1f}%）" if da["is_high_squeeze"] else "いいえ"
    sma20_dir = "上向き" if r["sma20_rising"] else "横ばい・下向き"
    sma20_pos = f"終値は20日線比 {r['dist_sma20_pct']:+.2f}%" + ("（短期抵抗あり）" if not r["above_sma20"] else "（上回り維持）")

    s50_str = f"{si['sma50']:.2f}" if not np.isnan(si["sma50"]) else "データ不足"
    s150_str = f"{si['sma150']:.2f}" if not np.isnan(si["sma150"]) else "データ不足"
    s200_str = f"{si['sma200']:.2f}" if not np.isnan(si["sma200"]) else "データ不足"
    s150_slp = f"{si['sma150_slope_pct']:+.2f}%" if si["sma150_slope_pct"] is not None else "N/A"
    s200_slp = f"{si['sma200_slope_pct']:+.2f}%" if si["sma200_slope_pct"] is not None else "N/A"

    pb_order = format_price(r["pullback_target_price"], mkt, order_round="floor")
    stop_order = format_price(r["stop_loss_price"], mkt, order_round="floor")

    lines = [
        f"【チェッカー分析結果共有：{r['ticker']}（{r['stock_name']}）】",
        f"基準日：{r['last_date']}（ボックス期間：{r['box_period']} / {r['box_lookback']}営業日）",
        f"市場・セクター：{r['market']} ／ {r['sector']}（セクター内重要度：{r['importance_badge']}［出典：{r['weight_source']}］・押し目順位 {r['sector_pullback_rank']}/{r['sector_total_count']}位）",
        f"初心者向け状態判定：{r['beginner_status']}",
        f"総合判定：{r['signal']}（{r['signal_reason']}） ｜ 押し目スコア：{r['score']} / 100",
        f"ステージ（ウェインスタイン＆ミネルヴィニ理論準拠）：{r['stage_label']}（達成 {si['passed_count']}/{si['total_checks']}項目）",
        f"・最新終値：{r['last_close']:.2f}（表示：{format_price(r['last_close'], mkt)}）",
        f"・移動平均線：20日 {r['sma20']:.2f}（{sma20_dir}・{sma20_pos}） ／ 50日 {s50_str} ／ 150日 {s150_str}（20日比 {s150_slp}） ／ 200日 {s200_str}（20日比 {s200_slp}）",
        f"・52週位置：52週高値 {si['high_52w']:.2f}（高値比 {si['pct_from_52w_high']:+.1f}%） ／ 52週安値 {si['low_52w']:.2f}（安値比 {si['pct_above_52w_low']:+.1f}%）",
        "【第2ステージ理論チェック内訳】",
        stage_chk_lines,
        f"・自動谷線（支持線）：{r['valley_line']:.2f}（乖離 {r['dist_valley_pct']:+.2f}% ／ 押し目上限目安 {r['pullback_target_price']:.2f}［実注文目安 {pb_order}］）",
        f"・自動山線（抵抗線）：{r['mountain_line']:.2f}（上値余地 {r['upside_to_mountain_pct']:+.2f}% / 高値からの距離 -{da['dist_from_high_pct']:.2f}%）",
        f"・逆指値目安（谷線下）：{r['stop_loss_price']:.2f}［実注文目安 {stop_order}］（想定損切り幅 {r['risk_pct']:+.2f}% ／ 山線比リスクリワード比 {r['rr_ratio']:.2f}:1）",
        f"・需給指標：CMF 20 = {r['cmf']:+.3f} ／ MFI 14 = {r['mfi']:.1f} ／ OBV正規化(0-100) = {r['obv_norm']:.1f}",
        f"・反発サイン：{r['rebound_detail']}",
        f"・RSライン（補助）：{r['rs_status']}（対 {r['bench_label']}）",
        f"・上値出来高比率：現在値超 {r['above_vol_ratio']:.1f}%（POC {r['poc_price']:.2f}）",
        "【高値圏圧縮・売り抜け判定】",
        f"・高値圏圧縮状態：{squeeze_text}",
        "・本格売り抜け警戒（DANGER要因）：",
        danger_lines,
        "・含み益消化・軽度メモ：",
        note_lines,
        "→ ステージ理論（ウェインスタイン＆ミネルヴィニ準拠）および第2ステージの押し目ルールに照らして、今エントリーすべきか・待つべきか、またどの価格帯・条件を待つべきか初心者向けに分かりやすくアドバイスをお願いします。",
    ]
    return nl.join(lines)


def render_price_chart(
    r: Dict,
    view_days: int = 120,
    chart_style: str = "ローソク足",
    show_ma: bool = True,
    show_levels: bool = True,
) -> None:
    """
    視認性を大幅に改善した2段構成チャート（上段：価格＋押し目ゾーン＋移動平均線＋重要水準、下段：出来高＋20日平均）。
    Plotly優先、未インストール時はStreamlit標準のAltairで描画する。
    """
    df = r["history"].tail(view_days).copy()
    if df.empty:
        st.warning("チャート表示用の履歴データがありません。")
        return

    mkt = r["market"]
    currency_unit = "円" if mkt == "日本株" else ("USD" if mkt == "米国株" else "")
    dates_str = df.index.strftime("%Y-%m-%d").tolist()
    df["DateStr"] = dates_str

    valley = r["valley_line"]
    pb_upper = r["pullback_target_price"]
    mountain = r["mountain_line"]
    stop_loss = r["stop_loss_price"]
    poc = r["poc_price"]

    # 価格Y軸レンジを表示期間内＋重要水準に合わせて自動調整（潰れ防止）
    price_candidates = [
        float(df["Low"].min()),
        float(df["High"].max()),
        valley,
        pb_upper,
        mountain,
        stop_loss,
    ]
    if show_ma:
        for col in ("SMA20", "SMA50", "SMA150", "SMA200"):
            valid_col = df[col].dropna()
            if not valid_col.empty:
                price_candidates.extend([float(valid_col.min()), float(valid_col.max())])
    y_min_raw = min(price_candidates)
    y_max_raw = max(price_candidates)
    y_pad = max((y_max_raw - y_min_raw) * 0.06, 1e-6)
    y_min = max(0.0, y_min_raw - y_pad)
    y_max = y_max_raw + y_pad

    # ボックス算出期間が現在の表示範囲内にあるか判定
    box_start = r["box_start_date"]
    box_end = r["box_end_date"]
    box_x0 = box_start if box_start in dates_str else dates_str[0]
    box_x1 = box_end if box_end in dates_str else dates_str[-1]

    if HAS_PLOTLY:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.74, 0.26],
        )

        # ボックス期間の背景ハイライト（淡いブルーグレー）
        fig.add_vrect(
            x0=box_x0,
            x1=box_x1,
            fillcolor="rgba(100, 116, 139, 0.08)",
            line_width=0,
            row=1,
            col=1,
        )

        # 押し目許容ゾーン（谷線〜押し目上限）を半透明グリーン帯で強調
        if show_levels:
            fig.add_hrect(
                y0=valley,
                y1=pb_upper,
                fillcolor="rgba(16, 185, 129, 0.14)",
                line_width=0,
                annotation_text=f"押し目ゾーン ({format_price(valley, mkt)}〜{format_price(pb_upper, mkt, 'floor')})",
                annotation_position="top left",
                annotation_font=dict(size=11, color="#047857"),
                row=1,
                col=1,
            )

        # ローソク足 または 終値ライン
        if chart_style == "ローソク足":
            fig.add_trace(
                go.Candlestick(
                    x=dates_str,
                    open=df["Open"],
                    high=df["High"],
                    low=df["Low"],
                    close=df["Close"],
                    name="株価（ローソク足）",
                    increasing_line_color="#16a34a",
                    increasing_fillcolor="#22c55e",
                    decreasing_line_color="#dc2626",
                    decreasing_fillcolor="#ef4444",
                ),
                row=1,
                col=1,
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=dates_str,
                    y=df["Close"],
                    mode="lines",
                    name="終値",
                    line=dict(color="#111827", width=2.2),
                ),
                row=1,
                col=1,
            )

        # 移動平均線（太さと色を明確に区別）
        if show_ma:
            ma_specs = [
                ("SMA20", "20日線（短期）", "#f59e0b", 1.4, "solid"),
                ("SMA50", "50日線（中期）", "#2563eb", 1.8, "solid"),
                ("SMA150", "150日線（30週相当）", "#7c3aed", 2.0, "solid"),
                ("SMA200", "200日線（長期基準）", "#db2777", 2.4, "solid"),
            ]
            for col, label, color, width, dash in ma_specs:
                if df[col].notna().any():
                    fig.add_trace(
                        go.Scatter(
                            x=dates_str,
                            y=df[col],
                            mode="lines",
                            name=label,
                            line=dict(color=color, width=width, dash=dash),
                            hovertemplate=f"{label}: %{{y:,.2f}}<extra></extra>",
                        ),
                        row=1,
                        col=1,
                    )

        # 重要水平線（端から端へのトレースにすることでラベル重なりを完全防止し、凡例＆ホバーで自在に確認）
        if show_levels:
            level_specs = [
                (mountain, f"自動山線（抵抗） {format_price(mountain, mkt)}", "#dc2626", "dash", 1.5),
                (pb_upper, f"押し目上限 {format_price(pb_upper, mkt, 'floor')}", "#059669", "dot", 1.4),
                (poc, f"POC（最大出来高） {format_price(poc, mkt)}", "#6366f1", "dashdot", 1.2),
                (valley, f"自動谷線（支持） {format_price(valley, mkt)}", "#0284c7", "dash", 1.6),
                (stop_loss, f"逆指値目安 {format_price(stop_loss, mkt, 'floor')}", "#991b1b", "dot", 1.4),
            ]
            for lvl_val, lvl_name, lvl_color, lvl_dash, lvl_width in level_specs:
                fig.add_trace(
                    go.Scatter(
                        x=[dates_str[0], dates_str[-1]],
                        y=[lvl_val, lvl_val],
                        mode="lines",
                        name=lvl_name,
                        line=dict(color=lvl_color, width=lvl_width, dash=lvl_dash),
                        hovertemplate=f"{lvl_name}<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )

        # 下段：出来高バー（陽線＝緑、陰線＝赤）＋ 20日平均出来高ライン
        vol_colors = [
            "rgba(34, 197, 94, 0.55)" if float(c) >= float(o) else "rgba(239, 68, 68, 0.55)"
            for o, c in zip(df["Open"], df["Close"])
        ]
        fig.add_trace(
            go.Bar(
                x=dates_str,
                y=df["Volume"],
                name="出来高",
                marker_color=vol_colors,
                showlegend=False,
                hovertemplate="出来高: %{y:,.0f}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        if df["VolMA20"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=dates_str,
                    y=df["VolMA20"],
                    mode="lines",
                    name="出来高20日平均",
                    line=dict(color="#334155", width=1.4),
                    hovertemplate="出来高20日平均: %{y:,.0f}<extra></extra>",
                ),
                row=2,
                col=1,
            )

        fig.update_layout(
            height=560,
            margin=dict(l=12, r=18, t=36, b=16),
            hovermode="x unified",
            xaxis_rangeslider_visible=False,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0.0,
                font=dict(size=11),
            ),
            plot_bgcolor="white",
            paper_bgcolor="white",
        )

        # 休日ギャップをなくすためカテゴリ軸を使用し、目盛りを間引いて見やすくする
        fig.update_xaxes(type="category", nticks=8, showgrid=True, gridcolor="rgba(148, 163, 184, 0.2)")
        fig.update_yaxes(
            title_text=f"株価 ({currency_unit})" if currency_unit else "株価",
            range=[y_min, y_max],
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.2)",
            tickformat=",",
            row=1,
            col=1,
        )
        fig.update_yaxes(
            title_text="出来高",
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.2)",
            row=2,
            col=1,
        )

        st.plotly_chart(fig, use_container_width=True)
        return

    # フォールバック：Altair（Streamlit標準同梱）による2段チャート
    if HAS_ALTAIR:
        st.caption("※ `plotly` 未導入のため Altair モードで描画しています（`pip install plotly` でローソク足操作がさらに快適になります）。")
        alt_df = df.reset_index()
        alt_df["Date"] = pd.to_datetime(alt_df.iloc[:, 0])
        alt_df["IsUp"] = np.where(alt_df["Close"] >= alt_df["Open"], "陽線", "陰線")

        base = alt.Chart(alt_df).encode(x=alt.X("Date:T", title="日付"))
        layers = []

        if show_levels:
            zone_df = pd.DataFrame({"y1": [valley], "y2": [pb_upper]})
            zone_layer = (
                alt.Chart(zone_df)
                .mark_rect(color="#10b981", opacity=0.14)
                .encode(y=alt.Y("y1:Q", scale=alt.Scale(domain=[y_min, y_max])), y2="y2:Q")
            )
            layers.append(zone_layer)

        if chart_style == "ローソク足":
            wick = base.mark_rule().encode(
                y=alt.Y("Low:Q", title="株価", scale=alt.Scale(domain=[y_min, y_max])),
                y2="High:Q",
                color=alt.Color("IsUp:N", scale=alt.Scale(domain=["陽線", "陰線"], range=["#16a34a", "#dc2626"]), legend=None),
            )
            body = base.mark_bar(size=4).encode(
                y="Open:Q",
                y2="Close:Q",
                color=alt.Color("IsUp:N", scale=alt.Scale(domain=["陽線", "陰線"], range=["#22c55e", "#ef4444"]), legend=None),
                tooltip=["Date:T", "Open:Q", "High:Q", "Low:Q", "Close:Q", "Volume:Q"],
            )
            layers.extend([wick, body])
        else:
            price_line = base.mark_line(color="#111827", strokeWidth=2).encode(
                y=alt.Y("Close:Q", title="株価", scale=alt.Scale(domain=[y_min, y_max])),
                tooltip=["Date:T", "Close:Q", "Volume:Q"],
            )
            layers.append(price_line)

        if show_ma:
            ma_long = alt_df[["Date", "SMA20", "SMA50", "SMA150", "SMA200"]].melt("Date", var_name="線種", value_name="価格").dropna()
            ma_chart = (
                alt.Chart(ma_long)
                .mark_line(strokeWidth=1.6)
                .encode(
                    x="Date:T",
                    y=alt.Y("価格:Q", scale=alt.Scale(domain=[y_min, y_max])),
                    color=alt.Color(
                        "線種:N",
                        scale=alt.Scale(
                            domain=["SMA20", "SMA50", "SMA150", "SMA200"],
                            range=["#f59e0b", "#2563eb", "#7c3aed", "#db2777"],
                        ),
                    ),
                )
            )
            layers.append(ma_chart)

        if show_levels:
            rules_df = pd.DataFrame([
                {"水準": "山線（抵抗）", "価格": mountain},
                {"水準": "押し目上限", "価格": pb_upper},
                {"水準": "谷線（支持）", "価格": valley},
                {"水準": "逆指値目安", "価格": stop_loss},
            ])
            rule_chart = (
                alt.Chart(rules_df)
                .mark_rule(strokeDash=[5, 4], strokeWidth=1.4)
                .encode(
                    y=alt.Y("価格:Q", scale=alt.Scale(domain=[y_min, y_max])),
                    color=alt.Color(
                        "水準:N",
                        scale=alt.Scale(
                            domain=["山線（抵抗）", "押し目上限", "谷線（支持）", "逆指値目安"],
                            range=["#dc2626", "#059669", "#0284c7", "#991b1b"],
                        ),
                    ),
                    tooltip=["水準:N", "価格:Q"],
                )
            )
            layers.append(rule_chart)

        upper = alt.layer(*layers).properties(height=360)
        vol_bar = base.mark_bar(opacity=0.65).encode(
            y=alt.Y("Volume:Q", title="出来高"),
            color=alt.Color("IsUp:N", scale=alt.Scale(domain=["陽線", "陰線"], range=["#22c55e", "#ef4444"]), legend=None),
        ).properties(height=110)

        st.altair_chart(alt.vconcat(upper, vol_bar).resolve_scale(x="shared"), use_container_width=True)
        return

    # 最終フォールバック
    fallback_df = df[["Close", "SMA20", "SMA50", "SMA150", "SMA200"]].copy()
    fallback_df["押し目上限"] = pb_upper
    fallback_df["谷線"] = valley
    st.line_chart(fallback_df)


def render_copy_button(text_to_copy: str, button_id: str) -> None:
    escaped_text = json.dumps(text_to_copy)
    nl = chr(10)
    html_lines = [
        '<div style="margin: 6px 0 12px 0;">',
        f'  <button id="btn_{button_id}" onclick="copyText_{button_id}()" style="background-color: #1f77b4; color: white; border: none; padding: 8px 16px; border-radius: 6px; font-size: 14px; font-weight: 600; cursor: pointer;">📋 Gemini相談用テキストをコピー</button>',
        f'  <span id="msg_{button_id}" style="margin-left: 10px; font-size: 13px; color: #2e7d32; font-weight: 600;"></span>',
        '</div>',
        '<script>',
        f'function copyText_{button_id}() {{',
        f'  const text = {escaped_text};',
        '  navigator.clipboard.writeText(text).then(function() {',
        f'    document.getElementById("msg_{button_id}").innerText = "✅ コピーしました！そのままGeminiに貼り付けて相談できます";',
        '  }, function(err) {',
        f'    document.getElementById("msg_{button_id}").innerText = "⚠️ コピーに失敗しました（下のテキスト枠から手動コピーしてください）";',
        '  });',
        '}}',
        '</script>',
    ]
    components.html(nl.join(html_lines), height=48)


def main() -> None:
    st.set_page_config(page_title="第2ステージ押し目チェッカー v9（ステージ理論準拠・見やすいチャート版）", layout="wide")
    st.title("📈 第2ステージ押し目チェッカー v9（ステージ理論準拠・注目セクター自動発掘版）")
    st.caption(
        "ウェインスタインの4ステージ理論（150日線≒30週線）とミネルヴィニの第2ステージ・トレンドテンプレート（50/150/200日線・傾き・52週位置）に準拠。"
        "① 市場を選ぶ → ② 本格第2ステージ・直前セクターを自動発掘 → ③ 個別株の押し目とリスクリワード比を判定します。"
    )

    default_tickers = "AAPL, NVDA, MSFT, WMT, COST, PG, AMZN, LLY, JPM, META, XOM"

    if "ticker_text_box" not in st.session_state:
        st.session_state["ticker_text_box"] = default_tickers

    st.subheader("🧭 ステップ1：市場と「第2ステージ中・入り直前セクター」から選ぶ")

    top_c1, top_c2, top_c3 = st.columns([1.2, 1.8, 1.5])
    with top_c1:
        selected_market = st.radio(
            "① 市場を選択",
            options=["🇺🇸 米国株", "🇯🇵 日本株"],
            horizontal=True,
        )
    market_key = "米国株" if "米国株" in selected_market else "日本株"

    with st.spinner(f"{market_key}の全セクターをステージ理論（2年分データ）で自動スキャン中..."):
        sector_scan_results = scan_market_sectors_stage2(market_key)

    hot_sectors = [s for s in sector_scan_results if s["priority"] <= 2]
    all_scanned_map = {s["sector"]: s for s in sector_scan_results}

    if hot_sectors:
        st.success(
            f"✨ **{market_key}で現在「第2ステージ定着中」または「入り直前（あと一歩）」の注目セクター（{len(hot_sectors)}セクター）をピックアップしました！**"
        )
        badge_cols = st.columns(min(len(hot_sectors), 4))
        for idx, hs in enumerate(hot_sectors[:4]):
            with badge_cols[idx]:
                st.info(
                    f"**{hs['sector']}**\n\n"
                    f"{hs['badge']}\n\n"
                    f"20日騰落: `{hs['ret_20d_pct']:+.1f}%`（指標: `{hs['proxy_ticker']}`）"
                )
    else:
        st.warning(f"現在、{market_key}で明確な第2ステージ基準を満たすセクターは少なめです。下の全セクター一覧から条件達成数や20日騰落率を確認できます。")

    with top_c2:
        sector_options_labels: List[str] = []
        label_to_sector_name: Dict[str, str] = {}
        for s in sector_scan_results:
            lbl = f"{s['badge']} ｜ {s['sector']}（20日 {s['ret_20d_pct']:+.1f}%）"
            sector_options_labels.append(lbl)
            label_to_sector_name[lbl] = s["sector"]

        chosen_sector_label = st.selectbox(
            "② セクターを選択（第2ステージ順・全セクター対応）",
            options=sector_options_labels,
            index=0,
        )
        chosen_sector = label_to_sector_name[chosen_sector_label]
        chosen_sector_info = all_scanned_map[chosen_sector]

    with top_c3:
        search_mode = st.radio(
            "③ 検索対象を選択",
            options=[
                "🏢 セクターの個別銘柄を一括チェック",
                "🌐 セクター全体（代表ETF/指数）＋主力株をチェック",
                "🎯 ピンポイントで1銘柄だけ選ぶ",
            ],
            index=0,
        )

    sector_member_tickers = get_sector_tickers(market_key, chosen_sector)

    action_col1, action_col2 = st.columns([2.2, 1.0])
    target_tickers_to_load: List[str] = []

    with action_col1:
        if search_mode == "🏢 セクターの個別銘柄を一括チェック":
            target_tickers_to_load = sector_member_tickers
            st.caption(f"対象（{chosen_sector}の主要個別株 {len(target_tickers_to_load)}銘柄）：`{', '.join(target_tickers_to_load)}`")
        elif search_mode == "🌐 セクター全体（代表ETF/指数）＋主力株をチェック":
            proxy_tk = chosen_sector_info["proxy_ticker"]
            combined = [proxy_tk] + [t for t in sector_member_tickers[:5] if t != proxy_tk]
            target_tickers_to_load = combined
            st.caption(f"対象（セクター代表 `{proxy_tk}` ＋ 主力個別株）：`{', '.join(target_tickers_to_load)}`")
        else:
            single_options = []
            single_map = {}
            for tk in sector_member_tickers:
                meta_preview = fetch_ticker_metadata(tk)
                w_str = f"約{meta_preview['sector_weight_pct']:.1f}%" if meta_preview["sector_weight_pct"] else "-"
                s_lbl = f"{tk}｜{meta_preview['stock_name']}（セクター内重要度: {w_str}）"
                single_options.append(s_lbl)
                single_map[s_lbl] = tk
            chosen_single_lbl = st.selectbox("個別銘柄を選択", options=single_options, index=0)
            target_tickers_to_load = [single_map[chosen_single_lbl]]

    with action_col2:
        st.write("")
        load_sector_btn = st.button(
            "🔍 この条件で分析を実行する",
            type="primary",
            use_container_width=True,
        )

    if load_sector_btn and target_tickers_to_load:
        st.session_state["ticker_text_box"] = ", ".join(target_tickers_to_load)

    # サイドバー（手動追加・パラメータ微調整・チャート表示設定）
    with st.sidebar:
        st.header("カスタム入力・詳細パラメータ")
        tickers_input = st.text_area(
            "現在の分析対象ティッカー（自由編集・追加OK）",
            key="ticker_text_box",
            height=95,
        )
        run_sidebar_btn = st.button("入力欄のティッカーで再計算", use_container_width=True)

        st.divider()
        st.subheader("📊 チャート表示設定")
        chart_view_label = st.radio(
            "表示期間",
            options=["直近3か月（65日・押し目詳細）", "直近6か月（130日・標準）", "直近1年（250日・長期確認）"],
            index=1,
        )
        chart_view_days = 65 if "65日" in chart_view_label else (130 if "130日" in chart_view_label else 250)
        chart_style = st.radio("価格表示スタイル", options=["ローソク足", "終値ライン"], horizontal=True)
        chart_show_ma = st.checkbox("移動平均線（20/50/150/200日）を表示", value=True)
        chart_show_levels = st.checkbox("押し目ゾーン・山線・谷線・POC・逆指値を表示", value=True)

        st.divider()
        box_lookback = st.slider("ボックス算出期間（営業日）", min_value=20, max_value=120, value=35, step=5)
        valley_tol = st.slider("押し目ゾーン上限（谷線乖離 %）", min_value=1.0, max_value=15.0, value=5.0, step=0.5)
        near_tol = st.slider("「押し目に近い」判定上限（谷線乖離 %）", min_value=5.0, max_value=20.0, value=8.5, step=0.5)
        stop_buf = st.slider("谷線下の逆指値バッファ（%）", min_value=0.5, max_value=5.0, value=1.5, step=0.5)

        with st.expander("詳細設定（ベンチマーク上書き・高値圏判定・ステージ理論）"):
            override_bench = st.text_input("比較ベンチマーク手動上書き（空欄で自動判定）", value="")
            high_zone_pct = st.slider("高値圏とみなす距離（直近高値から%）", min_value=2.0, max_value=10.0, value=5.0, step=0.5)
            squeeze_range_pct = st.slider("高値圏圧縮（スクイーズ）値幅上限（%）", min_value=2.0, max_value=8.0, value=4.5, step=0.5)
            vol_spike_mult = st.slider("売り抜け陰線の出来高倍率（20日平均比）", min_value=1.1, max_value=2.5, value=1.5, step=0.1)
            wick_th = st.slider("出来高増・上ヒゲ陰線の警戒回数（直近10日）", min_value=1, max_value=5, value=2, step=1)
            min_from_52w_low = st.slider("第2ステージ：52週安値からの最低上昇率（個別株 %）", min_value=15.0, max_value=40.0, value=25.0, step=5.0)
            max_from_52w_high = st.slider("第2ステージ：52週高値からの最大下落幅（%）", min_value=15.0, max_value=35.0, value=25.0, step=5.0)

    cfg = CheckerConfig(
        box_lookback=box_lookback,
        valley_tolerance_pct=valley_tol,
        near_pullback_pct=max(near_tol, valley_tol + 1.0),
        stop_buffer_pct=stop_buf,
        high_zone_pct=high_zone_pct,
        squeeze_range_pct=squeeze_range_pct,
        vol_spike_mult=vol_spike_mult,
        upper_wick_count_th=wick_th,
        stage2_min_from_52w_low_pct=min_from_52w_low,
        stage2_max_from_52w_high_pct=max_from_52w_high,
    )

    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    if not tickers:
        st.warning("ティッカーを入力してください。")
        return

    current_sig = (tuple(tickers), override_bench.strip().upper(), cfg)
    prev_sig = st.session_state.get("last_run_sig")

    if load_sector_btn or run_sidebar_btn or "results" not in st.session_state or current_sig != prev_sig:
        results = []
        bench_cache: Dict[str, pd.DataFrame] = {}
        with st.spinner("2年分の株価データとステージ理論・セクター情報を分析中..."):
            for t in tickers:
                try:
                    results.append(evaluate_pullback(t, override_bench=override_bench, cfg=cfg, bench_cache=bench_cache))
                except Exception as exc:
                    st.error(f"{t} の分析中にエラーが発生しました: {exc}")
        results = enrich_beginner_classifications(results, cfg)
        st.session_state["results"] = results
        st.session_state["last_run_sig"] = current_sig

    results = st.session_state.get("results", [])
    if not results:
        return

    st.divider()

    st.subheader("🎯 初心者向け：今日の注目ピックアップ（優先度順）")
    sorted_by_priority = sorted(
        results,
        key=lambda x: (x["beginner_priority"], -(x["sector_weight_pct"] or 0.0), -x["score"]),
    )
    top_candidates = [r for r in sorted_by_priority if r["beginner_priority"] <= 3]

    if top_candidates:
        cols = st.columns(min(len(top_candidates), 3))
        for i, item in enumerate(top_candidates[:3]):
            with cols[i]:
                pickup_md = "\n\n".join([
                    f"**{item['ticker']}（{item['stock_name']}）**",
                    f"**市場 / セクター：** {item['market']} ｜ {item['sector']}",
                    f"**ステージ：** {item['stage_info']['badge']}",
                    f"**セクター内重要度：** {item['importance_badge']}",
                    f"**状態：** {item['beginner_status']}",
                    f"**リスクリワード比（山線比）：** `{item['rr_ratio']:.2f} : 1`",
                    f"**次のアクション：** {item['beginner_next_step']}",
                ])
                st.info(pickup_md)
    else:
        st.info("現在、第2ステージ定着かつ「押し目ゾーン」「押し目近接」に入っている銘柄はありません。下の比較表でステージ達成数や押し目上限価格までの距離を確認しましょう。")

    st.subheader("📊 分析結果一覧（ステージ理論達成度・RR比・押し目順位つき）")
    status_filter = st.selectbox(
        "結果の絞り込みフィルター",
        options=[
            "すべて表示",
            "第2ステージ定着銘柄のみ（7/7条件クリア）",
            "注目銘柄のみ（押し目・押し目近接・圧縮・直前）",
            "最有力・強い押し目のみ",
            "👑⭐ セクター主力銘柄のみ（ウェイト8%以上）",
        ],
        index=0,
    )

    filtered_results = sorted_by_priority
    if status_filter == "第2ステージ定着銘柄のみ（7/7条件クリア）":
        filtered_results = [r for r in filtered_results if r["is_stage2"]]
    elif status_filter == "注目銘柄のみ（押し目・押し目近接・圧縮・直前）":
        filtered_results = [r for r in filtered_results if r["beginner_priority"] <= 3]
    elif status_filter == "最有力・強い押し目のみ":
        filtered_results = [r for r in filtered_results if r["beginner_priority"] <= 2]
    elif status_filter == "👑⭐ セクター主力銘柄のみ（ウェイト8%以上）":
        filtered_results = [r for r in filtered_results if (r["sector_weight_pct"] or 0.0) >= 8.0]

    if not filtered_results:
        st.warning("選択した絞り込み条件に一致する銘柄がありません。フィルターを「すべて表示」に戻して確認してください。")
        return

    summary_rows = []
    for r in filtered_results:
        si = r["stage_info"]
        mkt = r["market"]
        summary_rows.append({
            "市場": mkt,
            "銘柄": r["ticker"],
            "銘柄名": r["stock_name"],
            "セクター": r["sector"],
            "ステージ判定": si["badge"],
            "第2条件": f"{si['passed_count']}/{si['total_checks']}",
            "重要度目安": r["importance_badge"],
            "セクター押し目順": f"{r['sector_pullback_rank']}/{r['sector_total_count']}位",
            "初心者向け状態": r["beginner_status"],
            "次のアクション": r["beginner_next_step"],
            "終値": format_price(r["last_close"], mkt),
            "押し目上限目安": format_price(r["pullback_target_price"], mkt, order_round="floor"),
            "谷線乖離(%)": round(r["dist_valley_pct"], 2),
            "20日線比(%)": round(r["dist_sma20_pct"], 2),
            "RR比(山線)": round(r["rr_ratio"], 2),
            "スコア": r["score"],
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    for idx, r in enumerate(filtered_results):
        st.divider()
        si = r["stage_info"]
        mkt = r["market"]
        st.subheader(
            f"[{mkt}] {r['ticker']}（{r['stock_name']}）— {r['beginner_status']}"
        )
        st.caption(
            f"基準日: {r['last_date']} ｜ ボックス期間: {r['box_period']}（{r['box_lookback']}営業日） ｜ "
            f"セクター: {r['sector']} ｜ 重要度: {r['importance_badge']}（出典: {r['weight_source']}） ｜ スコア: {r['score']} / 100"
        )

        if r["beginner_priority"] <= 2:
            st.success(f"**💡 初心者向けガイド：** {r['beginner_advice']}")
        elif r["beginner_priority"] == 3:
            st.info(f"**💡 初心者向けガイド：** {r['beginner_advice']}")
        elif r["beginner_priority"] == 4:
            st.warning(f"**💡 初心者向けガイド：** {r['beginner_advice']}")
        else:
            st.error(f"**💡 初心者向けガイド：** {r['beginner_advice']}")

        gemini_text = build_gemini_prompt(r)
        render_copy_button(gemini_text, button_id=f"{r['ticker'].replace('.', '_').replace('-', '_')}_{idx}")
        with st.expander("📋 Gemini相談用テキストを確認・手動コピーする"):
            st.code(gemini_text, language="text")

        # 5列メトリクス（リスクリワード比・20日線乖離を追加）
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "最新終値 / 押し目上限",
            format_price(r["last_close"], mkt),
            f"上限 {format_price(r['pullback_target_price'], mkt, 'floor')}（谷線 {r['dist_valley_pct']:+.1f}%）",
        )
        c2.metric(
            "20日線（短期目安）",
            format_price(r["sma20"], mkt),
            f"終値比 {r['dist_sma20_pct']:+.2f}% / {'上向き' if r['sma20_rising'] else '横ばい・下向き'}",
        )
        c3.metric(
            "逆指値目安 / 損切り幅",
            format_price(r["stop_loss_price"], mkt, "floor"),
            f"{r['risk_pct']:+.2f}%",
        )
        c4.metric(
            "山線比 RR比 / 上値余地",
            f"{r['rr_ratio']:.2f} : 1",
            f"山線まで {r['upside_to_mountain_pct']:+.2f}%",
        )
        c5.metric(
            "ステージ理論達成度",
            f"{si['passed_count']} / {si['total_checks']} 項目",
            "第2ステージ定着" if r["is_stage2"] else si["badge"],
        )

        if mkt == "日本株":
            st.caption("※ 日本株の注文目安は1円未満を切り捨て表示しています。東証の呼値単位は銘柄区分・価格帯により異なるため、実発注時は証券会社の刻みに合わせて調整してください。")

        da = r["dist_analysis"]
        col_left, col_mid, col_right = st.columns([1.2, 1.35, 1.05])
        with col_left:
            st.markdown("**押し目・需給・補助指標**")
            st.write(f"- **総合判定：** {r['signal']}（{r['signal_reason']}）")
            st.write(f"- **反発サイン：** {r['rebound_detail']}")
            st.write(f"- **需給指標：** CMF20 = `{r['cmf']:+.3f}` / MFI14 = `{r['mfi']:.1f}` / OBV正規化 = `{r['obv_norm']:.1f}`")
            st.write(f"- **RSライン（補助）：** {r['rs_status']}（対 {r['bench_label']}）")
            st.write(f"- **上値出来高比率：** 現在値超 `{r['above_vol_ratio']:.1f}%`（POC `{format_price(r['poc_price'], mkt)}`）")

        with col_mid:
            st.markdown("**ステージ理論チェック（ウェインスタイン＆ミネルヴィニ）**")
            for chk_name, ok, memo in si["checklist"]:
                icon = "✅" if ok else "❌"
                st.write(f"- {icon} **{chk_name}**：`{memo}`")

        with col_right:
            st.markdown("**高値圏圧縮・売り抜け切り分け結果**")
            if da["danger_factors"]:
                for w in da["danger_factors"]:
                    st.error(f"【本格警戒】{w}")
            if da["minor_notes"]:
                for n in da["minor_notes"]:
                    st.info(f"【経過観察】{n}")
            if not da["danger_factors"] and not da["minor_notes"]:
                st.success("高値圏での売り抜け警戒・特殊メモはありません。")

        # 見やすい2段構成チャート描画
        render_price_chart(
            r,
            view_days=chart_view_days,
            chart_style=chart_style,
            show_ma=chart_show_ma,
            show_levels=chart_show_levels,
        )


if __name__ == "__main__":
    main()
