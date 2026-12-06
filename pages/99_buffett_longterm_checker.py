import streamlit as st
import yfinance as yf
import pandas as pd


def fetch_stock_analysis(ticker_symbol: str):
    stock = yf.Ticker(ticker_symbol)

    try:
        info = stock.info or {}
    except Exception:
        info = {}

    hist = stock.history(period="6y")
    if hist is None or hist.empty:
        return None

    close_series = hist["Close"].dropna()
    if close_series.empty:
        return None

    current_price = float(close_series.iloc[-1])
    currency = info.get("currency", "JPY" if ticker_symbol.endswith(".T") else "USD")
    company_name = info.get("longName") or info.get("shortName") or ticker_symbol

    # 配当計算（直近365日実績）
    dividends = stock.dividends
    annual_div = 0.0
    div_yield_pct = 0.0
    div_years_count = 0

    if dividends is not None and not dividends.empty:
        div_series = dividends.copy()
        if div_series.index.tz is not None:
            div_series.index = div_series.index.tz_convert("UTC").tz_localize(None)

        latest_date = div_series.index.max()
        one_year_ago = latest_date - pd.Timedelta(days=365)
        recent_1y_div = float(div_series[div_series.index > one_year_ago].sum())

        if recent_1y_div > 0 and current_price > 0:
            annual_div = recent_1y_div
            div_yield_pct = (annual_div / current_price) * 100

        yearly_div = div_series.groupby(div_series.index.year).sum()
        recent_years = yearly_div[yearly_div.index >= (latest_date.year - 5)]
        div_years_count = int((recent_years > 0).sum())

    # 過去5年 CAGR（年率上昇率）
    five_years_ago_date = close_series.index.max() - pd.Timedelta(days=365 * 5)
    past_slice = close_series[close_series.index <= five_years_ago_date]

    cagr_pct = None
    total_growth_pct = None
    past_price = None
    actual_years = None
    proj_5y = None
    proj_10y = None

    if not past_slice.empty:
        past_price = float(past_slice.iloc[-1])
        actual_years = (close_series.index.max() - past_slice.index[-1]).days / 365.25
        if past_price > 0 and actual_years > 0:
            cagr_pct = ((current_price / past_price) ** (1 / actual_years) - 1) * 100
            total_growth_pct = ((current_price / past_price) - 1) * 100
            proj_5y = current_price * ((1 + cagr_pct / 100) ** 5)
            proj_10y = current_price * ((1 + cagr_pct / 100) ** 10)

    pe_ratio = info.get("trailingPE")
    pb_ratio = info.get("priceToBook")

    return {
        "ticker": ticker_symbol,
        "company_name": company_name,
        "current_price": current_price,
        "currency": currency,
        "annual_div": annual_div,
        "div_yield_pct": div_yield_pct,
        "div_years_count": div_years_count,
        "past_price": past_price,
        "actual_years": actual_years,
        "total_growth_pct": total_growth_pct,
        "cagr_pct": cagr_pct,
        "proj_5y": proj_5y,
        "proj_10y": proj_10y,
        "pe_ratio": pe_ratio if isinstance(pe_ratio, (int, float)) else None,
        "pb_ratio": pb_ratio if isinstance(pb_ratio, (int, float)) else None,
        "close_series": close_series,
    }


def render_buffett_longterm_page():
    st.title("📈 バフェット流・長期保有＆配当チェッカー")
    st.caption("マルチページ（pages フォルダー）対応版")

    st.info(
        "💡 **このページの見方**：短期の値動きではなく、①配当（持っているだけで入る現金）、"
        "②過去5年の年率上昇ペース（CAGR）、③割安さ（PER・PBR）を初心者向けに確認します。"
    )

    default_tickers = "8058.T, 7974.T, KO, NVDA"
    ticker_input = st.text_input(
        "調べたい銘柄コードをカンマ区切りで入力（日本株は末尾に .T）",
        value=default_tickers,
        key="buffett_longterm_ticker_input",
    )

    run_btn = st.button(
        "長期・配当分析を実行する",
        type="primary",
        use_container_width=True,
        key="buffett_longterm_run_btn",
    )

    if run_btn or ticker_input:
        tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
        if not tickers:
            st.warning("銘柄コードを1つ以上入力してください（例: 8058.T, KO）。")
        else:
            for symbol in tickers:
                with st.spinner(f"{symbol} のデータを取得中..."):
                    data = fetch_stock_analysis(symbol)

                st.divider()
                if data is None:
                    st.error(f"「{symbol}」の株価データを取得できませんでした。コードをご確認ください。")
                    continue

                st.subheader(f"{data['company_name']} ({data['ticker']})")

                col1, col2 = st.columns(2)
                col1.metric("現在株価", f"{data['current_price']:,.2f} {data['currency']}")
                if data["annual_div"] > 0:
                    col2.metric("配当利回り（実績）", f"{data['div_yield_pct']:.2f}%")
                else:
                    col2.metric("配当利回り（実績）", "無配 / データなし")

                # ① 配当セクション
                st.markdown("#### ① 配当（インカム：持っているだけで入るお金）")
                if data["annual_div"] > 0:
                    st.write(f"- **直近1年間の年間配当金（目安）**: {data['annual_div']:,.2f} {data['currency']}")
                    st.write(f"- **直近6年間のうち配当が出た年数**: {data['div_years_count']} 年分")
                    if data["div_yield_pct"] >= 3.5:
                        st.success("利回り水準は高めです。減配していないか業績の安定性もあわせて確認しましょう。")
                    elif data["div_yield_pct"] >= 1.5:
                        st.info("ほどよい配当水準です。増配の継続や事業成長とのバランスがポイントです。")
                    else:
                        st.write("配当は控えめです。配当よりも事業そのものの成長（再投資）重視型です。")
                else:
                    st.write("- 配当データが見つからないか、無配銘柄です。")

                # ② 年率上昇率（CAGR）セクション
                st.markdown("#### ② 株価の年率上昇率（過去5年実績のCAGR）")
                if data["cagr_pct"] is not None:
                    c1, c2 = st.columns(2)
                    c1.metric("年率上昇率（CAGR）", f"{data['cagr_pct']:+.2f}% / 年")
                    c2.metric(f"約{data['actual_years']:.1f}年間の累計変化", f"{data['total_growth_pct']:+.1f}%")

                    st.write(
                        f"- **約{data['actual_years']:.1f}年前の株価**: "
                        f"{data['past_price']:,.2f} {data['currency']} → **現在**: {data['current_price']:,.2f} {data['currency']}"
                    )
                    st.write(
                        f"- **[参考] 仮に過去ペースが続いた場合**: "
                        f"5年後 `{data['proj_5y']:,.2f} {data['currency']}` ／ 10年後 `{data['proj_10y']:,.2f} {data['currency']}`"
                    )
                    st.caption("※ 過去の年率ペースは将来の値上がりを保証するものではありません。")
                else:
                    st.write("- 上場期間が5年未満などのため、5年CAGRは算出できませんでした。")

                # ③ 割安さ（PER / PBR）セクション
                st.markdown("#### ③ 割安さ（バリュエーション）の参考数値")
                p1, p2 = st.columns(2)
                p1.metric(
                    "PER（株価収益率）",
                    f"{data['pe_ratio']:.1f} 倍" if data["pe_ratio"] is not None else "取得できず",
                )
                p2.metric(
                    "PBR（株価純資産倍率）",
                    f"{data['pb_ratio']:.2f} 倍" if data["pb_ratio"] is not None else "取得できず",
                )

                # ④ 過去5年の株価推移グラフ
                with st.expander(f"{data['ticker']} の株価推移チャートを見る"):
                    st.line_chart(data["close_series"])

    st.divider()
    st.markdown(
        """
**【バフェット流・初心者向け3つのチェックポイント】**
1. **10年後も必要とされる強い事業（経済的な堀）があるか？**
2. **過去の年率成長は一過性のブームではなく、利益の伸びに伴うものか？**
3. **過去の成績は未来を保証しないため、買う値段（割安さ・利回り）に無理がないか？**
"""
    )


render_buffett_longterm_page()
