from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf


@dataclass
class CheckerConfig:
    """第2ステージ押し目チェッカー（ベンチマーク自動判定・高値圏圧縮・売り抜け精度向上・初心者ステータス対応版）の設定値"""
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

# 米国各セクターの代表ETF（セクター全体の第2ステージ判定用）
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

# 日本株主要セクター一覧（東証業種を初心者向けに整理した全12区分）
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

# 日本各セクターの代表ベンチマークETF/中核銘柄（セクター全体の第2ステージ判定用）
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

# 米国全11セクターETFの代表構成銘柄と概算ウェイト（%）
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

# 日本主要銘柄の内蔵辞書（全12セクター対応）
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


def get_sector_tickers(market: str, sector: str) -> List[str]:
    """指定された市場とセクターに属する代表ティッカー一覧を返す"""
    if market == "米国株":
        holdings = US_ETF_HOLDINGS.get(sector, {})
        return list(holdings.keys())
    if market == "日本株":
        return [tk for tk, (_, sec, _) in JP_STOCK_MASTER.items() if sec == sector]
    return []


def detect_market(ticker: str) -> str:
    """ティッカーから市場区分（日本株 / 米国株 / その他）を判定"""
    t = ticker.strip().upper()
    if t.endswith(".T"):
        return "日本株"
    if t.endswith((".HK", ".L", ".DE", ".TO", "-USD")):
        return "その他市場"
    return "米国株"


def resolve_benchmark_auto(ticker: str, override_bench: str = "") -> Tuple[str, str]:
    """銘柄ティッカーから比較ベンチマーク（指数）を自動判定する"""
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
    """銘柄名・市場区分・セクター・セクター内重要度(%)を取得する"""
    t = ticker.strip().upper()
    market = detect_market(t)

    # セクターETF自体の判定
    for sec_name, etf_tk in US_SECTOR_ETF_MAP.items():
        if t == etf_tk:
            return {
                "stock_name": f"米国セクターETF（{sec_name}）",
                "market": "米国株",
                "sector": sec_name,
                "sector_weight_pct": 100.0,
                "weight_source": "セクター全体ETF",
                "market_cap": None,
            }

    if market == "米国株" and t in FLAT_US_HOLDINGS:
        name, sector, weight_pct = FLAT_US_HOLDINGS[t]
        return {
            "stock_name": name,
            "market": market,
            "sector": sector,
            "sector_weight_pct": weight_pct,
            "weight_source": "セクターETF代表構成比目安",
            "market_cap": None,
        }

    if market == "日本株" and t in JP_STOCK_MASTER:
        name, sector, weight_pct = JP_STOCK_MASTER[t]
        return {
            "stock_name": name,
            "market": market,
            "sector": sector,
            "sector_weight_pct": weight_pct,
            "weight_source": "業種内代表ウェイト目安",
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
    """セクター内の保有・重要度パーセントを素人でも直感的にわかる表現に変換"""
    if weight_pct >= 99.0:
        return "🌐 100%（セクター全体ETF）"
    if weight_pct >= 15.0:
        return f"👑 約{weight_pct:.1f}%保有（超主力・セクターの顔）"
    if weight_pct >= 8.0:
        return f"⭐ 約{weight_pct:.1f}%保有（主力・重要銘柄）"
    if weight_pct >= 3.0:
        return f"📌 約{weight_pct:.1f}%保有（中核銘柄）"
    return f"🔹 約{weight_pct:.1f}%保有（準主力・分散枠）"


def calc_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def calc_cmf(df: pd.DataFrame, period: int = 20) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    vol = df["Volume"].replace(0, np.nan)

    hl_range = (high - low).replace(0, np.nan)
    mf_multiplier = ((close - low) - (high - close)) / hl_range
    mf_volume = mf_multiplier.fillna(0.0) * vol
    cmf = mf_volume.rolling(period, min_periods=period).sum() / vol.rolling(period, min_periods=period).sum()
    return cmf.fillna(0.0)


def calc_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    rmf = tp * df["Volume"]
    tp_diff = tp.diff()

    pos_mf = np.where(tp_diff > 0, rmf, 0.0)
    neg_mf = np.where(tp_diff < 0, rmf, 0.0)

    pos_sum = pd.Series(pos_mf, index=df.index).rolling(period, min_periods=period).sum()
    neg_sum = pd.Series(neg_mf, index=df.index).rolling(period, min_periods=period).sum().replace(0, np.nan)

    mfi = 100.0 - (100.0 / (1.0 + (pos_sum / neg_sum)))
    return mfi.fillna(50.0)


def calc_obv_normalized(df: pd.DataFrame, lookback: int = 60) -> pd.Series:
    direction = np.sign(df["Close"].diff().fillna(0.0))
    obv = (direction * df["Volume"]).cumsum()
    rolling_min = obv.rolling(lookback, min_periods=10).min()
    rolling_max = obv.rolling(lookback, min_periods=10).max()
    denom = (rolling_max - rolling_min).replace(0, np.nan)
    norm = ((obv - rolling_min) / denom) * 100.0
    return norm.fillna(50.0)


def detect_stage2(df: pd.DataFrame) -> Tuple[bool, str]:
    """第2ステージ（上昇定着・押し目待ちゾーン）判定"""
    close = df["Close"]
    sma20 = calc_sma(close, 20)
    sma50 = calc_sma(close, 50)
    sma200 = calc_sma(close, 200)

    c = float(close.iloc[-1])
    s50 = float(sma50.iloc[-1])
    s200 = float(sma200.iloc[-1]) if not np.isnan(sma200.iloc[-1]) else s50

    s20_rising = float(sma20.iloc[-1]) > float(sma20.iloc[-5]) if len(sma20.dropna()) >= 5 else False
    s50_rising = float(sma50.iloc[-1]) > float(sma50.iloc[-10]) if len(sma50.dropna()) >= 10 else True

    is_stage2 = (c > s50) and (s50 >= s200) and s20_rising and s50_rising
    label = "第2ステージ【上昇定着・押し目待ちゾーン】" if is_stage2 else "第2ステージ外（様子見・要確認）"
    return is_stage2, label


def classify_stage2_readiness(df: pd.DataFrame) -> Dict:
    """
    セクター全体の第2ステージ判定・第2ステージ入り予備軍（なりかけ）を精密判定する。
    """
    close = df["Close"]
    sma20 = calc_sma(close, 20)
    sma50 = calc_sma(close, 50)
    sma200 = calc_sma(close, 200)

    c = float(close.iloc[-1])
    s20 = float(sma20.iloc[-1])
    s50 = float(sma50.iloc[-1])
    s200 = float(sma200.iloc[-1]) if not np.isnan(sma200.iloc[-1]) else s50

    s20_rising = float(sma20.iloc[-1]) > float(sma20.iloc[-5]) if len(sma20.dropna()) >= 5 else False
    s50_rising = float(sma50.iloc[-1]) > float(sma50.iloc[-10]) if len(sma50.dropna()) >= 10 else True

    dist_s50_pct = ((c - s50) / max(s50, 1e-9)) * 100.0
    dist_s20_pct = ((c - s20) / max(s20, 1e-9)) * 100.0

    # 本格第2ステージ
    if (c > s50) and (s50 >= s200) and s20_rising and s50_rising:
        return {
            "status_code": "stage2",
            "badge": "🚀 第2ステージ定着中（上昇トレンド）",
            "priority": 1,
            "detail": f"終値が50日線(+{dist_s50_pct:.1f}%)・200日線の上で、移動平均線も上向き",
        }

    # 第2ステージ入り直前（予備軍）：50日線付近（-2.5%以内〜上抜け）＋20日線が上向き転換、または50日線＞200日線で再上昇開始
    if (dist_s50_pct >= -2.5) and (s50 >= s200 * 0.97) and (s20_rising or c > s20):
        return {
            "status_code": "emerging",
            "badge": "🌱 第2ステージ入り直前（上昇転換予備軍）",
            "priority": 2,
            "detail": f"50日線比 {dist_s50_pct:+.1f}%・20日線比 {dist_s20_pct:+.1f}%（トレンド転換の初動圏）",
        }

    # 調整・様子見
    return {
        "status_code": "other",
        "badge": "⏸️ 調整・様子見圏",
        "priority": 3,
        "detail": f"50日線比 {dist_s50_pct:+.1f}%（まだ本格的な第2ステージ条件未達）",
    }


@st.cache_data(ttl=1800, show_spinner=False)
def scan_market_sectors_stage2(market: str) -> List[Dict]:
    """
    選択された市場（米国株 / 日本株）の全セクターについて、
    代表ETF/中核銘柄の最新株価データを一括取得し、
    「第2ステージ定着中」「第2ステージ入り直前（予備軍）」のセクターを自動ピックアップする。
    """
    if market == "米国株":
        sectors = ALL_US_SECTORS
        proxy_tickers = [US_SECTOR_ETF_MAP[s] for s in sectors]
    else:
        sectors = ALL_JP_SECTORS
        # 各セクターの第1候補ティッカーを集める
        proxy_tickers = [JP_SECTOR_PROXY_MAP[s][0] for s in sectors]

    # 一括ダウンロードで高速取得
    raw_data = yf.download(
        tickers=list(set(proxy_tickers)),
        period="1y",
        group_by="ticker",
        progress=False,
        auto_adjust=True,
    )

    sector_summary_list: List[Dict] = []
    for sec in sectors:
        candidates = [US_SECTOR_ETF_MAP[sec]] if market == "米国株" else JP_SECTOR_PROXY_MAP[sec]
        chosen_df: Optional[pd.DataFrame] = None
        used_proxy = candidates[0]

        for tk in candidates:
            try:
                if isinstance(raw_data.columns, pd.MultiIndex):
                    if tk in raw_data.columns.get_level_values(0):
                        sub_df = raw_data[tk].dropna(subset=["Close"])
                        if len(sub_df) >= 60:
                            chosen_df = sub_df
                            used_proxy = tk
                            break
                else:
                    sub_df = raw_data.dropna(subset=["Close"])
                    if len(sub_df) >= 60:
                        chosen_df = sub_df
                        used_proxy = tk
                        break
            except Exception:
                continue

        # 一括取得で取れなかった場合のみ個別フォールバック
        if chosen_df is None:
            for tk in candidates:
                try:
                    fb = yf.download(tk, period="1y", progress=False, auto_adjust=True)
                    if isinstance(fb.columns, pd.MultiIndex):
                        fb.columns = fb.columns.get_level_values(0)
                    fb = fb.dropna(subset=["Close"])
                    if len(fb) >= 60:
                        chosen_df = fb
                        used_proxy = tk
                        break
                except Exception:
                    continue

        if chosen_df is not None and len(chosen_df) >= 60:
            readiness = classify_stage2_readiness(chosen_df)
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
            })
        else:
            sector_summary_list.append({
                "market": market,
                "sector": sec,
                "proxy_ticker": used_proxy,
                "status_code": "other",
                "badge": "⏸️ データ取得待ち",
                "priority": 4,
                "detail": "代表指数データ不足",
                "ret_20d_pct": 0.0,
            })

    return sorted(sector_summary_list, key=lambda x: (x["priority"], -x["ret_20d_pct"]))


def detect_rebound_sign(df: pd.DataFrame) -> Tuple[bool, str]:
    """押し目での反発・下げ止まりサイン判定（下ヒゲ / 前日高値超え / 陽線切り返し）"""
    last = df.iloc[-1]
    prev = df.iloc[-2]

    o, h, l, c = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    prev_c = float(prev["Close"])
    prev_h = float(prev["High"])

    full_range = max(h - l, 1e-9)
    lower_shadow = min(o, c) - l
    lower_shadow_ratio = lower_shadow / full_range

    has_lower_wick = lower_shadow_ratio >= 0.35 and c >= l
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
    """高値圏圧縮（スクイーズ）と本格売り抜け（ディストリビューション）を切り分けて判定する。"""
    last_close = float(df["Close"].iloc[-1])
    box_high = float(box_df["High"].max())
    dist_from_high_pct = ((box_high - last_close) / max(box_high, 1e-9)) * 100.0
    in_high_zone = dist_from_high_pct <= cfg.high_zone_pct

    recent_5 = df.iloc[-5:]
    range_5d_pct = ((float(recent_5["High"].max()) - float(recent_5["Low"].min())) / max(last_close, 1e-9)) * 100.0
    vol_20_avg = float(df["Volume"].rolling(20, min_periods=5).mean().iloc[-1])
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
        v_avg = float(row["vol_ma20"]) if not np.isnan(row["vol_ma20"]) else vol_20_avg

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
    """対ベンチマーク（自動判定指数）のRSラインと押し目反発判定"""
    aligned = pd.DataFrame({"s": stock_close, "b": bench_close}).dropna()
    if len(aligned) < period + 5:
        return {
            "rs_change_pct": 0.0,
            "is_strong": False,
            "is_rebounding": False,
            "status_text": "データ不足",
        }

    rs = (aligned["s"] / aligned["b"]) * 100.0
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
    period: str = "1y",
    cfg: CheckerConfig = CheckerConfig(),
    bench_cache: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict:
    """押し目ルールに基づく総合評価（ベンチマークは銘柄コードから自動判定）"""
    bench_ticker, bench_label = resolve_benchmark_auto(ticker, override_bench)
    meta = fetch_ticker_metadata(ticker)

    stock_df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if isinstance(stock_df.columns, pd.MultiIndex):
        stock_df.columns = stock_df.columns.get_level_values(0)

    if bench_cache is not None and bench_ticker in bench_cache:
        bench_df = bench_cache[bench_ticker]
    else:
        bench_df = yf.download(bench_ticker, period=period, progress=False, auto_adjust=True)
        if isinstance(bench_df.columns, pd.MultiIndex):
            bench_df.columns = bench_df.columns.get_level_values(0)
        if bench_cache is not None:
            bench_cache[bench_ticker] = bench_df

    stock_df = stock_df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(stock_df) < 60:
        raise ValueError(f"{ticker} の取得データが不足しています。")

    close = stock_df["Close"]
    sma20 = calc_sma(close, 20)
    cmf_series = calc_cmf(stock_df, cfg.cmf_period)
    mfi_series = calc_mfi(stock_df, cfg.mfi_period)
    obv_norm_series = calc_obv_normalized(stock_df, lookback=60)

    box_df = stock_df.iloc[-cfg.box_lookback:]
    box_start_date = box_df.index[0].strftime("%Y-%m-%d")
    box_end_date = box_df.index[-1].strftime("%Y-%m-%d")

    valley_line = float(box_df["Low"].min())
    mountain_line = float(box_df["High"].max())
    poc_price = float(box_df.loc[box_df["Volume"].idxmax(), "Close"])

    last_close = float(close.iloc[-1])
    last_sma20 = float(sma20.iloc[-1])
    sma20_rising = float(sma20.iloc[-1]) > float(sma20.iloc[-5])
    above_sma20 = last_close >= last_sma20

    dist_valley_pct = ((last_close - valley_line) / max(valley_line, 1e-9)) * 100.0
    pullback_target_price = valley_line * (1.0 + cfg.valley_tolerance_pct / 100.0)
    pct_to_pullback_zone = ((pullback_target_price - last_close) / max(last_close, 1e-9)) * 100.0

    stop_loss_price = valley_line * (1.0 - cfg.stop_buffer_pct / 100.0)
    risk_pct = ((stop_loss_price - last_close) / max(last_close, 1e-9)) * 100.0

    above_vol_ratio = float(
        (box_df.loc[box_df["Close"] > last_close, "Volume"].sum() / max(box_df["Volume"].sum(), 1)) * 100.0
    )

    is_stage2, stage_label = detect_stage2(stock_df)
    has_rebound, rebound_detail = detect_rebound_sign(stock_df)
    cmf_val = float(cmf_series.iloc[-1])
    mfi_val = float(mfi_series.iloc[-1])
    obv_norm_val = float(obv_norm_series.iloc[-1])

    dist_analysis = analyze_high_zone_and_distribution(stock_df, box_df, cmf_series, obv_norm_series, cfg)
    rs_info = analyze_rs_vs_benchmark(
        close,
        bench_df["Close"],
        period=cfg.rs_period,
        rebound_min_pct=cfg.rs_rebound_min_pct,
    )

    in_mid_air = dist_valley_pct > cfg.valley_tolerance_pct
    broken_valley = last_close < valley_line

    if broken_valley or dist_analysis["is_confirmed_danger"]:
        signal = "🔴 DANGER"
        if broken_valley:
            signal_reason = "自動谷線（支持線）を割り込んでいるため見送り"
        else:
            signal_reason = "高値圏で出来高を伴う売り抜け・需給悪化が複合確認されたため見送り"
    elif (not is_stage2) or in_mid_air or (not has_rebound):
        signal = "🟡 WAIT"
        wait_reasons = []
        if not is_stage2:
            wait_reasons.append("第2ステージ未定着")
        if dist_analysis["is_high_squeeze"]:
            wait_reasons.append(f"高値圏圧縮中（直近5日値幅 {dist_analysis['range_5d_pct']:.1f}%：上抜けまたは押し目待ち）")
        elif in_mid_air:
            wait_reasons.append(f"谷線から+{dist_valley_pct:.1f}%離れ（許容+{cfg.valley_tolerance_pct:.1f}%超の途中の空間）")
        if not has_rebound:
            wait_reasons.append("明確な反発足待ち")
        signal_reason = " / ".join(wait_reasons) if wait_reasons else "条件待ち"
    else:
        signal = "🟢 GO"
        signal_reason = "第2ステージ・谷線引きつけ・反発サインが揃い、本格売り抜け警戒なし"

    score = 0
    if is_stage2:
        score += 25
    if above_sma20 and sma20_rising:
        score += 15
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

    score = min(100, max(0, score))

    return {
        "ticker": ticker.upper(),
        "stock_name": meta["stock_name"],
        "market": meta["market"],
        "sector": meta["sector"],
        "sector_weight_pct": meta["sector_weight_pct"],
        "weight_source": meta["weight_source"],
        "market_cap": meta["market_cap"],
        "bench_ticker": bench_ticker,
        "bench_label": bench_label,
        "last_date": stock_df.index[-1].strftime("%Y-%m-%d"),
        "box_period": f"{box_start_date} 〜 {box_end_date}",
        "signal": signal,
        "signal_reason": signal_reason,
        "score": score,
        "is_stage2": is_stage2,
        "stage_label": stage_label,
        "last_close": last_close,
        "sma20": last_sma20,
        "sma20_rising": sma20_rising,
        "above_sma20": above_sma20,
        "valley_line": valley_line,
        "mountain_line": mountain_line,
        "dist_valley_pct": dist_valley_pct,
        "pullback_target_price": pullback_target_price,
        "pct_to_pullback_zone": pct_to_pullback_zone,
        "stop_loss_price": stop_loss_price,
        "risk_pct": risk_pct,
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
        "history": stock_df.tail(120),
    }


def enrich_beginner_classifications(results: List[Dict], cfg: CheckerConfig) -> List[Dict]:
    """セクター内の押し目順位・重要度バッジ・初心者向けステータスを付与する"""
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

        da = r["dist_analysis"]
        is_stage2 = r["is_stage2"]
        dist_v = r["dist_valley_pct"]
        has_reb = r["has_rebound"]
        cmf = r["cmf"]
        rs_strong = r["rs_is_strong"] or r["rs_is_rebounding"]
        above_20 = r["above_sma20"]

        in_pullback_zone = (0.0 <= dist_v <= cfg.valley_tolerance_pct)
        near_pullback_zone = (cfg.valley_tolerance_pct < dist_v <= cfg.near_pullback_pct)

        if dist_v < 0.0 or da["is_confirmed_danger"]:
            b_status = "⚠️ 警戒・見送り（支持線割れ／売り抜け注意）"
            b_priority = 5
            if dist_v < 0.0:
                b_advice = f"支持線（谷線 {r['valley_line']:.2f}）を割っています。底打ち確認まで手を出さず見送りです。"
            else:
                b_advice = "高値圏で売り抜けサインが出ています。新規買いは控えて様子見が安全です。"
            b_next_step = "見送り（トレンド回復待ち）"

        elif is_stage2 and in_pullback_zone and (has_reb or above_20) and (cmf > 0 or rs_strong):
            b_status = "🚀 押し目で強くて上昇中（最有力候補）"
            b_priority = 1
            b_advice = (
                f"理想の押し目ゾーン（谷線+{dist_v:.1f}%）で反発の勢いと資金流入（CMF {cmf:+.2f}）が確認できています。"
                f"セクター内でも重要度「{r['importance_badge']}」の銘柄で、損切り目安 {r['stop_loss_price']:.2f} を守れるならエントリー最有力です。"
            )
            b_next_step = f"買い検討OK（逆指値目安: {r['stop_loss_price']:.2f}）"

        elif is_stage2 and in_pullback_zone and (cmf >= 0.03 or rs_strong or r["obv_norm"] >= 50.0):
            b_status = "💪 押し目で尚且つ強い（反発サイン待ち）"
            b_priority = 2
            b_advice = (
                f"絶好の買いゾーン（谷線+{dist_v:.1f}%）まで引きつけ済みで、需給・指数比の強さも良好です。"
                "陽線や下ヒゲなどの反発サインが出たら買い出動の好機です。"
            )
            b_next_step = f"反発足が出たら買い（上限目安: {r['pullback_target_price']:.2f}）"

        elif is_stage2 and (near_pullback_zone or (sec_total >= 2 and sec_rank == 1 and dist_v <= cfg.near_pullback_pct + 2.0)):
            b_status = "👀 セクター内で押し目に近い（待機・アラート）"
            b_priority = 3
            diff_to_zone = abs(r["pct_to_pullback_zone"])
            b_advice = (
                f"「{r['sector']}」セクター内 {sec_rank}/{sec_total}位 の押し目近接銘柄（{r['importance_badge']}）です。"
                f"買いゾーン上限（{r['pullback_target_price']:.2f}）まであと約 {diff_to_zone:.1f}% 下がるか、"
                f"20日線（{r['sma20']:.2f}）を明確に上抜けるのを待ちましょう。"
            )
            b_next_step = f"{r['pullback_target_price']:.2f} 付近への押し待ち"

        elif da["is_high_squeeze"] and is_stage2:
            b_status = "🔥 高値圏でパワー蓄積中（ブレイク待ち）"
            b_priority = 3
            b_advice = (
                f"高値圏で値幅がギュッと縮まっています（5日値幅 {da['range_5d_pct']:.1f}%）。"
                f"抵抗線（山線 {r['mountain_line']:.2f}）を出来高増で上抜けるか、押し目を作るのを待ちます。"
            )
            b_next_step = f"山線 {r['mountain_line']:.2f} 突破待ち"

        elif is_stage2:
            b_status = "⏸️ 上昇トレンド中・まだ高い位置（様子見）"
            b_priority = 4
            diff_to_zone = abs(r["pct_to_pullback_zone"])
            b_advice = (
                f"上昇トレンドは良好ですが、谷線から +{dist_v:.1f}% 離れており今は割高な位置です。"
                f"買いゾーン（{r['pullback_target_price']:.2f} 以下、あと約 {diff_to_zone:.1f}% 下落）まで引きつけるのが安全です。"
            )
            b_next_step = f"{r['pullback_target_price']:.2f} 以下まで引きつけ待ち"

        else:
            b_status = "⏸️ トレンド未定着（様子見）"
            b_priority = 5
            b_advice = "まだ安定した上昇トレンド（第2ステージ）に入っていません。移動平均線が上向きに揃うのを待ちます。"
            b_next_step = "第2ステージ入り待ち"

        r["beginner_status"] = b_status
        r["beginner_priority"] = b_priority
        r["beginner_advice"] = b_advice
        r["beginner_next_step"] = b_next_step

    return results


def build_gemini_prompt(r: Dict) -> str:
    """Gemini相談用の整形済みテキストを生成"""
    da = r["dist_analysis"]
    nl = chr(10)
    danger_lines = nl.join([f"  - [本格警戒] {w}" for w in da["danger_factors"]]) if da["danger_factors"] else "  - なし"
    note_lines = nl.join([f"  - [経過観察メモ] {n}" for n in da["minor_notes"]]) if da["minor_notes"] else "  - なし"
    squeeze_text = f"はい（直近5日値幅 {da['range_5d_pct']:.1f}%）" if da["is_high_squeeze"] else "いいえ"
    sma20_dir = "上向き" if r["sma20_rising"] else "横ばい・下向き"
    lines = [
        f"【チェッカー分析結果共有：{r['ticker']}（{r['stock_name']}）】",
        f"基準日：{r['last_date']}（ボックス期間：{r['box_period']}）",
        f"市場・セクター：{r['market']} ／ {r['sector']}（セクター内重要度：{r['importance_badge']}・押し目順位 {r['sector_pullback_rank']}/{r['sector_total_count']}位）",
        f"初心者向け状態判定：{r['beginner_status']}",
        f"総合判定：{r['signal']}（{r['signal_reason']}） ｜ 押し目スコア：{r['score']} / 100",
        f"ステージ：📈 {r['stage_label']}",
        f"・最新終値：{r['last_close']:.2f}",
        f"・20日線 (SMA20)：{r['sma20']:.2f}（{sma20_dir}）",
        f"・自動谷線（支持線）：{r['valley_line']:.2f}（乖離 {r['dist_valley_pct']:+.2f}% ／ 押し目上限目安 {r['pullback_target_price']:.2f}）",
        f"・自動山線（抵抗線）：{r['mountain_line']:.2f}（高値からの距離 -{da['dist_from_high_pct']:.2f}%）",
        f"・逆指値目安（谷線下）：{r['stop_loss_price']:.2f}（想定損切り幅 {r['risk_pct']:+.2f}%）",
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
        "→ 第2ステージの押し目ルール（および高値圏圧縮・売り抜け切り分け）に照らして、今エントリーすべきか・待つべきか、またどの価格帯・条件を待つべきか初心者向けに分かりやすくアドバイスをお願いします。",
    ]
    return nl.join(lines)


def render_copy_button(text_to_copy: str, button_id: str) -> None:
    """ワンクリックでクリップボードにコピーできるHTMLボタンを描画"""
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
    st.set_page_config(page_title="第2ステージ押し目チェッカー（第2ステージセクター自動探索・個別/ETF選択版）", layout="wide")
    st.title("📈 第2ステージ押し目チェッカー（注目セクター自動発掘・個別/全体検索版）")
    st.caption("① 市場（米国株 / 日本株）を選ぶ → ② 今「第2ステージ中・なりかけ」の強いセクターを自動ピックアップ → ③ セクター全体または個別株を一発検索できます。")

    default_tickers = "AAPL, NVDA, MSFT, WMT, COST, PG, AMZN, LLY, JPM, META, XOM"

    if "ticker_text_box" not in st.session_state:
        st.session_state["ticker_text_box"] = default_tickers

    # =========================================================
    # ステップ1 & 2：市場選択 → 第2ステージセクター自動ピックアップ → 検索実行
    # =========================================================
    st.subheader("🧭 ステップ1：市場と「第2ステージ中・なりかけセクター」から選ぶ")

    top_c1, top_c2, top_c3 = st.columns([1.2, 1.8, 1.5])
    with top_c1:
        selected_market = st.radio(
            "① 市場を選択",
            options=["🇺🇸 米国株", "🇯🇵 日本株"],
            horizontal=True,
        )
    market_key = "米国株" if "米国株" in selected_market else "日本株"

    with st.spinner(f"{market_key}の全セクターの第2ステージ状況を自動スキャン中..."):
        sector_scan_results = scan_market_sectors_stage2(market_key)

    hot_sectors = [s for s in sector_scan_results if s["priority"] <= 2]
    all_scanned_map = {s["sector"]: s for s in sector_scan_results}

    # 第2ステージ中・なりかけセクターのピックアップカード表示
    if hot_sectors:
        st.success(
            f"✨ **{market_key}で現在「第2ステージ定着中」または「入り直前（予備軍）」の注目セクター（{len(hot_sectors)}セクター）をピックアップしました！**"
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
        st.warning(f"現在、{market_key}で明確な第2ステージ基準を満たすセクターは少なめです。下の全セクター一覧から20日騰落率が高いセクターを確認できます。")

    with top_c2:
        # セクター選択肢（第2ステージ中・なりかけセクターを上位に優先表示）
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

    # モードに応じた銘柄リスト生成とワンクリック検索実行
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
            # ピンポイント1銘柄選択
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
            f"🔍 この条件で分析を実行する",
            type="primary",
            use_container_width=True,
        )

    if load_sector_btn and target_tickers_to_load:
        st.session_state["ticker_text_box"] = ", ".join(target_tickers_to_load)

    # サイドバー（手動追加・パラメータ微調整用）
    with st.sidebar:
        st.header("カスタム入力・詳細パラメータ")
        tickers_input = st.text_area(
            "現在の分析対象ティッカー（自由編集・追加OK）",
            key="ticker_text_box",
            height=95,
        )
        run_sidebar_btn = st.button("入力欄のティッカーで再計算", use_container_width=True)

        st.divider()
        valley_tol = st.slider("押し目ゾーン上限（谷線乖離 %）", min_value=1.0, max_value=15.0, value=5.0, step=0.5)
        near_tol = st.slider("「押し目に近い」判定上限（谷線乖離 %）", min_value=5.0, max_value=20.0, value=8.5, step=0.5)
        stop_buf = st.slider("谷線下の逆指値バッファ（%）", min_value=0.5, max_value=5.0, value=1.5, step=0.5)

        with st.expander("詳細設定（ベンチマーク上書き・高値圏判定）"):
            override_bench = st.text_input("比較ベンチマーク手動上書き（空欄で自動判定）", value="")
            high_zone_pct = st.slider("高値圏とみなす距離（直近高値から%）", min_value=2.0, max_value=10.0, value=5.0, step=0.5)
            squeeze_range_pct = st.slider("高値圏圧縮（スクイーズ）値幅上限（%）", min_value=2.0, max_value=8.0, value=4.5, step=0.5)
            vol_spike_mult = st.slider("売り抜け陰線の出来高倍率（20日平均比）", min_value=1.1, max_value=2.5, value=1.5, step=0.1)
            wick_th = st.slider("出来高増・上ヒゲ陰線の警戒回数（直近10日）", min_value=1, max_value=5, value=2, step=1)

    cfg = CheckerConfig(
        valley_tolerance_pct=valley_tol,
        near_pullback_pct=max(near_tol, valley_tol + 1.0),
        stop_buffer_pct=stop_buf,
        high_zone_pct=high_zone_pct,
        squeeze_range_pct=squeeze_range_pct,
        vol_spike_mult=vol_spike_mult,
        upper_wick_count_th=wick_th,
    )

    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    if not tickers:
        st.warning("ティッカーを入力してください。")
        return

    prev_tickers = st.session_state.get("last_tickers", [])
    if load_sector_btn or run_sidebar_btn or "results" not in st.session_state or tickers != prev_tickers:
        results = []
        bench_cache: Dict[str, pd.DataFrame] = {}
        with st.spinner("株価データとセクター・構成比情報を分析中..."):
            for t in tickers:
                try:
                    results.append(evaluate_pullback(t, override_bench=override_bench, cfg=cfg, bench_cache=bench_cache))
                except Exception as exc:
                    st.error(f"{t} の分析中にエラーが発生しました: {exc}")
        results = enrich_beginner_classifications(results, cfg)
        st.session_state["results"] = results
        st.session_state["last_tickers"] = tickers

    results = st.session_state.get("results", [])
    if not results:
        return

    st.divider()

    # =========================================================
    # 分析結果表示（注目ピックアップ → 比較表 → 個別詳細カード）
    # =========================================================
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
                    f"**セクター内重要度：** {item['importance_badge']}",
                    f"**状態：** {item['beginner_status']}",
                    f"**次のアクション：** {item['beginner_next_step']}",
                ])
                st.info(pickup_md)
    else:
        st.info("現在「押し目ゾーン」や「押し目近接」に入っている銘柄はありません。下の比較表で押し目上限価格までの距離を確認しましょう。")

    st.subheader("📊 分析結果一覧（重要度・押し目順位つき）")
    status_filter = st.selectbox(
        "結果の絞り込みフィルター",
        options=[
            "すべて表示",
            "注目銘柄のみ（押し目・押し目近接・圧縮）",
            "最有力・強い押し目のみ",
            "👑⭐ セクター主力銘柄のみ（保有8%以上）",
        ],
        index=0,
    )

    filtered_results = sorted_by_priority
    if status_filter == "注目銘柄のみ（押し目・押し目近接・圧縮）":
        filtered_results = [r for r in filtered_results if r["beginner_priority"] <= 3]
    elif status_filter == "最有力・強い押し目のみ":
        filtered_results = [r for r in filtered_results if r["beginner_priority"] <= 2]
    elif status_filter == "👑⭐ セクター主力銘柄のみ（保有8%以上）":
        filtered_results = [r for r in filtered_results if (r["sector_weight_pct"] or 0.0) >= 8.0]

    if not filtered_results:
        st.warning("選択した絞り込み条件に一致する銘柄がありません。フィルターを「すべて表示」に戻して確認してください。")
        return

    summary_rows = []
    for r in filtered_results:
        summary_rows.append({
            "市場": r["market"],
            "銘柄": r["ticker"],
            "銘柄名": r["stock_name"],
            "セクター": r["sector"],
            "セクター内重要度（保有目安）": r["importance_badge"],
            "セクター内押し目順": f"{r['sector_pullback_rank']} / {r['sector_total_count']}位",
            "初心者向け状態": r["beginner_status"],
            "次のアクション": r["beginner_next_step"],
            "終値": round(r["last_close"], 2),
            "押し目上限目安": round(r["pullback_target_price"], 2),
            "谷線乖離(%)": round(r["dist_valley_pct"], 2),
            "スコア": r["score"],
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    for idx, r in enumerate(filtered_results):
        st.divider()
        st.subheader(
            f"[{r['market']}] {r['ticker']}（{r['stock_name']}）— {r['beginner_status']}"
        )
        st.caption(
            f"基準日: {r['last_date']} ｜ セクター: {r['sector']} ｜ 重要度: {r['importance_badge']}（{r['weight_source']}） ｜ スコア: {r['score']} / 100"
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
        render_copy_button(gemini_text, button_id=f"{r['ticker'].replace('.', '_')}_{idx}")
        with st.expander("📋 Gemini相談用テキストを確認・手動コピーする"):
            st.code(gemini_text, language="text")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "最新終値 / 押し目上限",
            f"{r['last_close']:.2f}",
            f"谷線 {r['valley_line']:.2f}（乖離 {r['dist_valley_pct']:+.2f}%）",
        )
        c2.metric("20日線（SMA20）", f"{r['sma20']:.2f}", "上向き" if r["sma20_rising"] else "横ばい・下向き")
        c3.metric("逆指値目安 / リスク", f"{r['stop_loss_price']:.2f}", f"{r['risk_pct']:+.2f}%")
        c4.metric("セクター内重要度", f"約 {r['sector_weight_pct']:.1f}%", f"セクター内押し目 {r['sector_pullback_rank']}/{r['sector_total_count']}位")

        da = r["dist_analysis"]
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**押し目・需給・補助指標**")
            st.write(f"- **ステージ：** {r['stage_label']}")
            st.write(f"- **反発サイン：** {r['rebound_detail']}")
            st.write(f"- **需給指標：** CMF20 = `{r['cmf']:+.3f}` / MFI14 = `{r['mfi']:.1f}` / OBV正規化 = `{r['obv_norm']:.1f}`")
            st.write(f"- **RSライン（補助）：** {r['rs_status']}（対 {r['bench_label']}）")
            st.write(f"- **上値出来高比率：** 現在値超 `{r['above_vol_ratio']:.1f}%`（POC `{r['poc_price']:.2f}`）")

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

        chart_df = r["history"][["Close"]].copy()
        chart_df["SMA20"] = calc_sma(r["history"]["Close"], 20)
        chart_df["PullbackUpper"] = r["pullback_target_price"]
        chart_df["Valley"] = r["valley_line"]
        st.line_chart(chart_df)


if __name__ == "__main__":
    main()
