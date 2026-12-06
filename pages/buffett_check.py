import yfinance as yf
import pandas as pd


def analyze_buffett_style(ticker_symbol: str):
    print("=" * 60)
    print(f"銘柄コード: {ticker_symbol} のバフェット流・長期チェック")
    print("=" * 60)

    stock = yf.Ticker(ticker_symbol)

    # 1. 基本情報と現在株価の取得
    try:
        info = stock.info or {}
    except Exception:
        info = {}

    hist = stock.history(period="6y")
    if hist is None or hist.empty:
        print("株価データを取得できませんでした。銘柄コードを確認してください。")
        return

    current_price = float(hist["Close"].dropna().iloc[-1])
    currency = info.get("currency", "JPY" if ticker_symbol.endswith(".T") else "USD")
    company_name = info.get("longName") or info.get("shortName") or ticker_symbol

    print(f"企業名: {company_name}")
    print(f"現在株価: {current_price:,.2f} {currency}")

    # 2. 配当実績と配当利回り（直近1年分）の計算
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

    print("\n【① 配当（インカム：持っているだけで入ってくるお金）】")
    if annual_div > 0:
        print(f"  ・直近1年間の年間配当金（目安）: {annual_div:,.2f} {currency}")
        print(f"  ・現在の配当利回り（実績ベース） : {div_yield_pct:.2f}%")
        print(f"  ・直近6年間のうち配当が出た年数 : {div_years_count} 年分")
        if div_yield_pct >= 3.5:
            print("  ・ひとこと評価: 利回り水準は高めです。減配していないか業績も要確認！")
        elif div_yield_pct >= 1.5:
            print("  ・ひとこと評価: ほどよい配当水準。増配や事業成長とのバランスが鍵です。")
        else:
            print("  ・ひとこと評価: 配当は控えめ。事業そのものの成長（再投資）重視型です。")
    else:
        print("  ・配当データが見つからないか、無配銘柄です。")

    # 3. 過去5年間の「年率上昇率（CAGR）」の計算
    print("\n【② 株価の年率上昇率（過去5年実績のCAGR）】")
    close_series = hist["Close"].dropna()
    five_years_ago_date = close_series.index.max() - pd.Timedelta(days=365 * 5)
    past_slice = close_series[close_series.index <= five_years_ago_date]

    if not past_slice.empty:
        past_price = float(past_slice.iloc[-1])
        actual_years = (close_series.index.max() - past_slice.index[-1]).days / 365.25
        if past_price > 0 and actual_years > 0:
            cagr_pct = ((current_price / past_price) ** (1 / actual_years) - 1) * 100
            total_growth_pct = ((current_price / past_price) - 1) * 100
            print(f"  ・約{actual_years:.1f}年前の株価: {past_price:,.2f} {currency} → 現在: {current_price:,.2f} {currency}")
            print(f"  ・期間中の累計変化 : {total_growth_pct:+.1f}%")
            print(f"  ・年率上昇率（CAGR）: {cagr_pct:+.2f}% / 年")

            proj_5y = current_price * ((1 + cagr_pct / 100) ** 5)
            proj_10y = current_price * ((1 + cagr_pct / 100) ** 10)
            print(f"  ・[参考※過去ペースが仮に続いた場合] 5年後: {proj_5y:,.2f} {currency} / 10年後: {proj_10y:,.2f} {currency}")
        else:
            print("  ・年率計算に必要なデータが不足しています。")
    else:
        print("  ・上場から5年未満などのため、5年CAGRは算出できませんでした。")

    # 4. バフェット流でよく見る「割安さ（PER / PBR）」の目安
    pe_ratio = info.get("trailingPE")
    pb_ratio = info.get("priceToBook")

    print("\n【③ 割安さ（バリュエーション）の参考数値】")
    if isinstance(pe_ratio, (int, float)):
        print(f"  ・PER（株価収益率・実績）: {pe_ratio:.1f} 倍")
    else:
        print("  ・PER（株価収益率・実績）: 取得できず")

    if isinstance(pb_ratio, (int, float)):
        print(f"  ・PBR（株価純資産倍率）  : {pb_ratio:.2f} 倍")
    else:
        print("  ・PBR（株価純資産倍率）  : 取得できず")

    print("\n【バフェット流・初心者向けチェックポイント】")
    print("  1. 10年後も人々に必要とされる『強い事業（経済的な堀）』があるか？")
    print("  2. 過去の年率成長は『一過性のブーム』ではなく『利益の伸び』に伴うものか？")
    print("  3. 過去の成績は未来を保証しないため、買う値段（割安さ・利回り）も無理がないか？")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # 調べたい銘柄コードをここに追加して動かしてみてください！
    # 日本株の例: "8058.T"（三菱商事）, "7974.T"（任天堂）
    # 米国株の例: "KO"（コカ・コーラ）, "AAPL"（アップル）, "NVDA"（エヌビディア）
    target_tickers = ["8058.T", "KO", "NVDA"]

    for symbol in target_tickers:
        analyze_buffett_style(symbol)
