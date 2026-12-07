import os
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
import yfinance as yf

TOKEN = os.getenv("TELEGRAM_TOKEN", "9252644317:AAEJ1E8-BOzvOHaywtjIAp1QazJKVDsQu4A")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "8880655869")
FUSO_HORARIO = ZoneInfo("America/Sao_Paulo")

VALOR_ENTRADA_EUR = 100.0
LIMIAR_CONFIANCA = 0.55
DURACAO_OPERACAO_MINUTOS = 5
INTERVALO_SEGUNDOS = 60
COOLDOWN_CICLOS = 2

ultimo_alerta_candle = {}
ultimo_ciclo_alerta = {}


def calcular_horarios_operacao(ts_candle_raw, duracao_minutos=DURACAO_OPERACAO_MINUTOS):
    ts = pd.Timestamp(ts_candle_raw)
    if ts.tzinfo is None:
        ts = ts.tz_localize(timezone.utc)
    dt_base = ts.to_pydatetime()
    fechamento_candle = dt_base.astimezone(FUSO_HORARIO) + timedelta(minutes=duracao_minutos)
    agora = datetime.now(FUSO_HORARIO)
    hora_entrada = fechamento_candle
    while hora_entrada <= agora:
        hora_entrada += timedelta(minutes=duracao_minutos)
    hora_saida = hora_entrada + timedelta(minutes=duracao_minutos)
    return hora_entrada, hora_saida


def enviar_telegram(mensagem):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": mensagem}
    try:
        resp = requests.post(url, data=payload, timeout=10)
        if resp.status_code != 200:
            print(f"⚠️ Aviso Telegram (status {resp.status_code}): {resp.text}")
            return False
        print("✅ Mensagem enviada ao Telegram.")
        return True
    except Exception as e:
        print(f"❌ Erro ao enviar para o Telegram: {e}")
        return False


def preparar_e_treinar(ticker):
    df = yf.download(ticker, period="5d", interval="5m", progress=False)
    if df is None or df.empty:
        raise ValueError(f"Sem dados retornados para {ticker}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.copy()
    df["SMA_21"] = df["Close"].rolling(window=21).mean()
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["Retorno"] = df["Close"].pct_change()
    df["Vol"] = df["Retorno"].rolling(window=20).std()

    delta = df["Close"].diff()
    ganho = delta.clip(lower=0).rolling(window=14).mean()
    perda = (-delta.clip(upper=0)).rolling(window=14).mean()
    rs = ganho / perda.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50.0)

    # Direção do candle atual (verde = 1, vermelha = 0)
    candle_verde = bool(df["Close"].iloc[-1] >= df["Open"].iloc[-1])

    features = ["SMA_21", "EMA_9", "Retorno", "Vol", "RSI"]
    df_validos = df.dropna(subset=features + ["Close", "Open"]).copy()
    if len(df_validos) < 30:
        raise ValueError(f"Dados insuficientes para treinar {ticker}.")

    ultimo_dado = df_validos[features].tail(1)
    ts_raw = ultimo_dado.index[0]
    timestamp_candle = str(ts_raw)
    rsi_atual = float(ultimo_dado["RSI"].iloc[0])

    df_treino = df_validos.iloc[:-1].copy()
    df_treino["Alvo"] = (df_treino["Close"].shift(-1) > df_treino["Close"]).astype(int)
    df_treino = df_treino.dropna(subset=["Alvo"]).copy()
    df_treino["Alvo"] = df_treino["Alvo"].astype(int)

    X_train = df_treino[features]
    y_train = df_treino["Alvo"]

    modelo = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
    )
    modelo.fit(X_train, y_train)

    prob_classes = modelo.predict_proba(ultimo_dado)[0]
    classes = list(modelo.classes_)

    prob_venda = float(prob_classes[classes.index(0)]) if 0 in classes else 0.0
    prob_compra = float(prob_classes[classes.index(1)]) if 1 in classes else 0.0

    # Só dispara COMPRA se o candle for verde e VENDA se o candle for vermelho
    if sinal_bruto := (1 if prob_compra > prob_venda else 0):
        sinal = 1 if candle_verde else -1
    else:
        sinal = 0 if not candle_verde else -1

    return (
        ticker,
        sinal,
        prob_compra,
        prob_venda,
        rsi_atual,
        timestamp_candle,
        ts_raw,
        candle_verde,
    )


if __name__ == "__main__":
    ativos = ["EURUSD=X"]
    ciclo = 0
    print("--- INICIANDO ROBÔ NETO TRADER PRO (EUR/USD M5) ---")
    enviar_telegram("🤖 Robô NETO TRADER PRO iniciado e monitorando EUR/USD (M5).")

    while True:
        ciclo += 1
        print(f"\n🔄 Ciclo #{ciclo} - Nova checagem de mercado iniciada...")
        for ativo in ativos:
            try:
                (
                    ticker,
                    sinal,
                    prob_compra,
                    prob_venda,
                    rsi_atual,
                    ts_candle,
                    ts_raw,
                    candle_verde,
                ) = preparar_e_treinar(ativo)

                em_cooldown = (ciclo - ultimo_ciclo_alerta.get(ticker, -999)) < COOLDOWN_CICLOS
                mesmo_candle_alertado = ultimo_alerta_candle.get(ticker) == ts_candle and em_cooldown

                if mesmo_candle_alertado:
                    print(f"⏳ [{ts_candle}] Candle já alertado no cooldown. Aguardando...")
                    continue

                hora_entrada, hora_saida = calcular_horarios_operacao(ts_raw, DURACAO_OPERACAO_MINUTOS)
                cor_vela = "VERDE" if candle_verde else "VERMELHA"

                if sinal == 1 and prob_compra >= LIMIAR_CONFIANCA:
                    acao = f"COMPRAR ({prob_compra:.2%} de confiança)"
                    print(
                        f"📊 Ativo: {ticker} [{cor_vela}] -> {acao} | "
                        f"Entrada: {hora_entrada:%H:%M} | Saída: {hora_saida:%H:%M}"
                    )
                    enviou = enviar_telegram(
                        f"📈 NETO TRADER PRO\n"
                        f"Ativo: {ticker} (M5)\n"
                        f"Vela: {cor_vela}\n"
                        f"Sinal: {acao}\n"
                        f"Entrada: {hora_entrada:%H:%M} | Saída: {hora_saida:%H:%M}\n"
                        f"Valor: {VALOR_ENTRADA_EUR:.2f} €\n"
                        f"RSI(14): {rsi_atual:.1f}\n"
                        f"[AVISO: Confirme no gráfico antes de entrar!]"
                    )
                    if enviou:
                        ultimo_alerta_candle[ticker] = ts_candle
                        ultimo_ciclo_alerta[ticker] = ciclo

                elif sinal == 0 and prob_venda >= LIMIAR_CONFIANCA:
                    acao = f"VENDER ({prob_venda:.2%} de confiança)"
                    print(
                        f"📊 Ativo: {ticker} [{cor_vela}] -> {acao} | "
                        f"Entrada: {hora_entrada:%H:%M} | Saída: {hora_saida:%H:%M}"
                    )
                    enviou = enviar_telegram(
                        f"📉 NETO TRADER PRO\n"
                        f"Ativo: {ticker} (M5)\n"
                        f"Vela: {cor_vela}\n"
                        f"Sinal: {acao}\n"
                        f"Entrada: {hora_entrada:%H:%M} | Saída: {hora_saida:%H:%M}\n"
                        f"Valor: {VALOR_ENTRADA_EUR:.2f} €\n"
                        f"RSI(14): {rsi_atual:.1f}\n"
                        f"[AVISO: Confirme no gráfico antes de entrar!]"
                    )
                    if enviou:
                        ultimo_alerta_candle[ticker] = ts_candle
                        ultimo_ciclo_alerta[ticker] = ciclo

                else:
                    acao = (
                        f"AGUARDAR [{cor_vela}] (Compra: {prob_compra:.2%} | "
                        f"Venda: {prob_venda:.2%} | RSI: {rsi_atual:.1f})"
                    )
                    print(f"📊 Ativo: {ticker} -> {acao}")

            except Exception as e:
                print(f"❌ Erro ao processar {ativo}: {e}")

        print(f"⏰ Aguardando próximo ciclo ({INTERVALO_SEGUNDOS}s)...")
        time.sleep(INTERVALO_SEGUNDOS)
