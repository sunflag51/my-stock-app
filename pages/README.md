# バフェット流・長期保有＆配当チェッカー（GitHub + Streamlit / iPhone対応版）

GitHub と Streamlit Community Cloud にアップロードすることで、iPhone 17 の Safari からそのまま画面表示・操作できるようにした完全版プログラムです。
既存のプログラムには一切手を加えず、このフォルダー単体で動作します。

## フォルダーの中身
- `app.py` : Streamlit 画面表示に対応したメインプログラム（iPhone 17 ブラウザ対応）
- `requirements.txt` : Streamlit Cloud が自動で読み込むライブラリ一覧（`streamlit`, `yfinance`, `pandas`）
- `README.md` : GitHub + Streamlit での公開手順ガイド

## GitHub + Streamlit で iPhone 17 に表示する手順

1. **ZIPを解凍する**
   `buffett_longterm_streamlit_v2.zip` を解凍します。

2. **GitHub にアップロードする**
   GitHub のリポジトリ（新規リポジトリでも可）に、フォルダー内の **3ファイルすべて**（`app.py`、`requirements.txt`、`README.md`）をアップロード（コミット）します。
   ※ フォルダーごとではなく、`app.py` と `requirements.txt` がリポジトリの一番上の階層（ルート）に並ぶように置くとスムーズです。

3. **Streamlit Community Cloud でアプリをデプロイ（または Reboot）する**
   - Main file path に `app.py` を指定して Deploy します。
   - すでに連携済みのリポジトリに上書きした場合は、画面右下の「Manage app」から **Reboot app** を押します。

4. **iPhone 17 の Safari で開く**
   発行された Streamlit の URL を iPhone 17 の Safari で開くと、銘柄入力欄と分析結果・グラフが表示されます。
