import time
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier

TOKEN = "9252644317:AAEJ1E8-BOzvOHaywtjIAp1QazJKVDsQu4A"
CHAT_ID = "8880655869"

# Modo agressivo: limiar mais baixo para disparar mais sinais
LIMIAR_CONFIANCA = 0.51

ultimo_alerta_candle = {}
bot_bloqueado = False


def enviar_telegram(mensagem):
    global bot_bloqueado
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": mensagem}
    try:
        resp = requests.post(url, data=payload, timeout=10)
        if resp.status_code == 403:
            if not bot_bloqueado:
                print(
                    "Bloqueio Telegram (403): o usuário bloqueou o bot ou não iniciou conversa com ele."
                )
                bot_bloqueado = True
            return False
        if resp.status_code != 200:
            print(f"Aviso Telegram (status {resp.status_code}): {resp.text}")
            return False
        bot_bloqueado = False
        return True
    except Exception as e:
        print(f"Erro ao enviar para o Telegram: {e}")
        return False


def preparar_e_treinar(ticker):
    df = yf.download(ticker, period="5d", interval="5m", progress=False)
    if df is None or df.empty:
        raise ValueError("Sem dados retornados pelo yfinance.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["SMA_21"] = df["Close"].rolling(window=21).mean()
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["Retorno"] = df["Close"].pct_change()
    df["Vol"] = df["Retorno"].rolling(window=20).std()

    delta = df["Close"].diff()
    ganho = delta.where(delta > 0, 0).rolling(window=14).mean()
    perda = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = ganho / perda.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # Alvo: próximo candle fecha acima do atual
    df["Alvo"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    df = df.dropna()

    if len(df) < 10:
        raise ValueError("Poucos dados válidos após limpeza.")

    features = ["SMA_21", "EMA_9", "Retorno", "Vol", "RSI"]
    X = df[features]
    y = df["Alvo"]

    modelo = RandomForestClassifier(
        n_estimators=200, max_depth=6, random_state=42
    )
    modelo.fit(X, y)

    dado_avaliacao = X.tail(1)
    timestamp_candle = str(dado_avaliacao.index[0])
    rsi_atual = float(df["RSI"].iloc[-1])
    close_atual = float(df["Close"].iloc[-1])
    open_atual = float(df["Open"].iloc[-1])
    ema_9_atual = float(df["EMA_9"].iloc[-1])
    sma_21_atual = float(df["SMA_21"].iloc[-1])

    # Candle verde: fechamento acima da abertura e tendência de alta na EMA/SMA
    candle_verde = (close_atual >= open_atual) and (ema_9_atual >= sma_21_atual)
    # Candle vermelho: fechamento abaixo da abertura e tendência de baixa na EMA/SMA
    candle_vermelho = (close_atual <= open_atual) and (ema_9_atual <= sma_21_atual)

    sinal = int(modelo.predict(dado_avaliacao)[0])
    probs = modelo.predict_proba(dado_avaliacao)[0]
    prob_venda = float(probs[0])
    prob_compra = float(probs[1])

    return (
        ticker,
        sinal,
        prob_compra,
        prob_venda,
        rsi_atual,
        timestamp_candle,
        candle_verde,
        candle_vermelho,
    )


if __name__ == "__main__":
    ativos = ["EURUSD=X"]
    print("--- INICIANDO ROBÔ NETO TRADER PRO (EUR/USD M5 - AGRESSIVO) ---")

    while True:
        print("Nova checagem de mercado iniciada...")
        for ativo in ativos:
            try:
                (
                    ticker,
                    sinal,
                    prob_compra,
                    prob_venda,
                    rsi_atual,
                    ts_candle,
                    candle_verde,
                    candle_vermelho,
                ) = preparar_e_treinar(ativo)

                if ultimo_alerta_candle.get(ticker) == ts_candle:
                    print(f"[{ts_candle}] Candle já analisado. Aguardando próximo...")
                    continue

                if sinal == 1 and prob_compra > LIMIAR_CONFIANCA and candle_verde:
                    acao = f"COMPRAR ({prob_compra:.2%} de confiança | Verde)"
                    if enviar_telegram(
                        f"🟢 COMPRA - NETO TRADER PRO\nAtivo: {ticker} (M5)\nSinal: {acao}\nRSI(14): {rsi_atual:.1f}\n[AVISO: Confirme no gráfico antes de entrar!]"
                    ):
                        ultimo_alerta_candle[ticker] = ts_candle

                elif sinal == 0 and prob_venda > LIMIAR_CONFIANCA and candle_vermelho:
                    acao = f"VENDER ({prob_venda:.2%} de confiança | Vermelha)"
                    if enviar_telegram(
                        f"🔴 VENDA - NETO TRADER PRO\nAtivo: {ticker} (M5)\nSinal: {acao}\nRSI(14): {rsi_atual:.1f}\n[AVISO: Confirme no gráfico antes de entrar!]"
                    ):
                        ultimo_alerta_candle[ticker] = ts_candle

                else:
                    acao = f"AGUARDAR (Compra: {prob_compra:.2%} | Venda: {prob_venda:.2%} | RSI: {rsi_atual:.1f})"

                print(f"Ativo: {ticker} -> {acao}")

            except Exception as e:
                print(f"Erro ao processar {ativo}: {e}")

        print("Aguardando próximo ciclo (60s)...")
        time.sleep(60)
