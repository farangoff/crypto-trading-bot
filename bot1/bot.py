import os
import time
import json
import requests
import pandas as pd
import numpy as np
import warnings
import datetime
from dotenv import load_dotenv
from binance.client import Client
from ta.trend import EMAIndicator, MACD, ADXIndicator, SMAIndicator
from ta.momentum import RSIIndicator, StochRSIIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator

# === CHARGEMENT DES VARIABLES D'ENVIRONNEMENT ===
load_dotenv()
api_key = os.getenv("BINANCE_API_KEY")
api_secret = os.getenv("BINANCE_API_SECRET")
webhook_url = os.getenv("DISCORD_WEBHOOK_URL")

client = Client(api_key, api_secret)

positions_file = "positions.json"
interval = '5m'
limit = 200
warnings.filterwarnings("ignore")

# === UTILITAIRES ===
def load_positions():
    try:
        with open(positions_file, "r") as f:
            return json.load(f)
    except:
        return {}

def save_positions(data):
    with open(positions_file, "w") as f:
        json.dump(data, f)

def send_discord(msg):
    try:
        requests.post(webhook_url, json={"content": msg})
    except:
        print("❌ Erreur d'envoi Discord")

def get_klines(symbol, interval='5m', limit=200):
    try:
        klines = client.get_klines(symbol=symbol, interval=interval, limit=limit)
        df = pd.DataFrame(klines, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'number_of_trades',
            'taker_buy_base_volume', 'taker_buy_quote_volume', 'ignore'
        ])
        df[['open', 'high', 'low', 'close', 'volume']] = df[['open', 'high', 'low', 'close', 'volume']].apply(pd.to_numeric)
        return df.dropna()
    except:
        return None

# === ANALYSE DE TENDANCE ÉQUILIBRÉE ===
def is_good_uptrend(df):
    """Détecte une vraie tendance haussière (ni trop strict, ni trop laxiste)"""
    try:
        close = df['close']
        high = df['high']
        low = df['low']
        
        # EMAs principales
        ema9 = EMAIndicator(close, window=9).ema_indicator()
        ema21 = EMAIndicator(close, window=21).ema_indicator()
        ema50 = EMAIndicator(close, window=50).ema_indicator()
        ema100 = EMAIndicator(close, window=100).ema_indicator()
        
        # Structure haussière claire
        ema_structure = (
            ema9.iloc[-1] > ema21.iloc[-1] > ema50.iloc[-1] and  # Alignement principal
            close.iloc[-1] > ema100.iloc[-1]  # Prix au-dessus tendance long terme
        )
        
        # EMAs en pente haussière (pas juste alignées)
        ema_momentum = (
            ema21.iloc[-1] > ema21.iloc[-5] and  # EMA21 monte sur 5 périodes
            ema50.iloc[-1] > ema50.iloc[-15]     # EMA50 monte sur 15 périodes
        )
        
        # Prix en progression claire
        price_momentum = (
            close.iloc[-1] > close.iloc[-5] and  # Prix > il y a 5 périodes
            close.iloc[-3:].mean() > close.iloc[-8:-3].mean()  # Moyenne récente > ancienne
        )
        
        return ema_structure and ema_momentum and price_momentum
        
    except Exception as e:
        print(f"[UPTREND] Erreur : {e}")
        return False

# === CORRÉLATION BTC ÉQUILIBRÉE ===
def is_correlated_with_btc(df_asset, df_btc, threshold=0.6):
    """Corrélation modérée avec BTC"""
    try:
        returns_asset = df_asset['close'].pct_change().dropna()
        returns_btc = df_btc['close'].pct_change().dropna()
        min_len = min(len(returns_asset), len(returns_btc))
        if min_len < 20:
            return False
        
        # Corrélation sur période moyenne
        corr_medium = returns_asset[-20:].corr(returns_btc[-20:])
        
        # BTC doit avoir une tendance positive ou neutre
        btc_trend_ok = (
            is_good_uptrend(df_btc) or  # BTC en tendance haussière OU
            df_btc['close'].iloc[-1] > df_btc['close'].iloc[-10] * 0.98  # Pas de chute > 2% sur 10 périodes
        )
        
        return (corr_medium >= threshold and btc_trend_ok)
    except Exception as e:
        print(f"[Corrélation BTC] Erreur : {e}")
        return False

# === CONDITIONS D'ACHAT ÉQUILIBRÉES ===
def is_quality_buy(df):
    try:
        if df is None or len(df) < 150:
            return False

        close = df['close']
        volume = df['volume']
        high = df['high']
        low = df['low']

        # Indicateurs techniques
        ema9 = EMAIndicator(close, window=9).ema_indicator()
        ema21 = EMAIndicator(close, window=21).ema_indicator()
        ema50 = EMAIndicator(close, window=50).ema_indicator()
        
        rsi = RSIIndicator(close, window=14).rsi()
        stoch_rsi = StochRSIIndicator(close, window=14).stochrsi_k()
        macd = MACD(close)
        macd_line = macd.macd()
        macd_signal = macd.macd_signal()
        macd_hist = macd.macd_diff()
        adx = ADXIndicator(high, low, close, window=14).adx()
        
        bb = BollingerBands(close)
        
        # Volume significatif mais pas excessif
        vol_sma = volume.rolling(window=20).mean()
        volume_good = vol_sma.iloc[-1] * 1.5 < volume.iloc[-1] < vol_sma.iloc[-1] * 3
        
        # === CONDITIONS ÉQUILIBRÉES ===
        
        # 1. Tendance haussière confirmée
        trend_condition = is_good_uptrend(df)
        
        # 2. Momentum favorable (ni survendu ni surachat)
        momentum_condition = (
            40 < rsi.iloc[-1] < 68 and  # RSI dans zone saine
            rsi.iloc[-1] > rsi.iloc[-3] and  # RSI en amélioration
            stoch_rsi.iloc[-1] > 0.4 and stoch_rsi.iloc[-1] < 0.85  # StochRSI équilibré
        )
        
        # 3. MACD confirme la tendance
        macd_condition = (
            macd_line.iloc[-1] > macd_signal.iloc[-1] and  # Signal haussier
            macd_hist.iloc[-1] > macd_hist.iloc[-2] and   # Momentum croissant
            macd_line.iloc[-1] > macd_line.iloc[-5]       # MACD en progression
        )
        
        # 4. Structure de prix saine
        price_structure = (
            close.iloc[-1] > ema9.iloc[-1] > ema21.iloc[-1] and  # Prix > EMAs
            close.iloc[-1] > ema50.iloc[-1] and  # Au-dessus tendance moyen terme
            adx.iloc[-1] > 20  # Tendance assez forte
        )
        
        # 5. Pas en zone dangereuse
        safe_entry = (
            close.iloc[-1] < bb.bollinger_hband().iloc[-1] * 0.95 and  # Pas trop près bande haute
            rsi.iloc[-1] < 72  # Éviter surachat proche
        )
        
        # TOUTES les conditions doivent être réunies
        return (trend_condition and momentum_condition and macd_condition and 
                price_structure and safe_entry and volume_good)
        
    except Exception as e:
        print(f"[BUY] Erreur : {e}")
        return False

# === CONDITIONS DE VENTE ÉQUILIBRÉES ===
def is_sell_signal(df, entry_price=None):
    try:
        if df is None or len(df) < 60:
            return False, None

        close = df['close']
        
        rsi = RSIIndicator(close, window=14).rsi()
        stoch_rsi = StochRSIIndicator(close, window=14).stochrsi_k()
        macd = MACD(close)
        macd_hist = macd.macd_diff()
        macd_line = macd.macd()
        macd_signal = macd.macd_signal()
        
        ema9 = EMAIndicator(close, window=9).ema_indicator()
        ema21 = EMAIndicator(close, window=21).ema_indicator()
        
        # Gestion position avec entry_price
        if entry_price:
            pnl_percent = ((close.iloc[-1] - entry_price) / entry_price) * 100
            
            # Stop-loss à -3%
            if pnl_percent <= -3:
                return True, "Stop-loss -3%"
            
            # Take profit à +6%
            if pnl_percent >= 6:
                return True, "Take profit +6%"
        
        # Conditions techniques de vente
        strong_reversal = (
            close.iloc[-1] < ema9.iloc[-1] < ema21.iloc[-1] and  # Prix sous EMAs qui se croisent
            macd_line.iloc[-1] < macd_signal.iloc[-1] and  # MACD bearish
            rsi.iloc[-1] < rsi.iloc[-3]  # RSI en baisse
        )
        
        extreme_overbought = (
            rsi.iloc[-1] > 78 and 
            stoch_rsi.iloc[-1] > 0.9 and
            rsi.iloc[-1] < rsi.iloc[-2]  # RSI commence à baisser
        )
        
        if strong_reversal:
            return True, "Retournement confirmé"
        elif extreme_overbought:
            return True, "Surachat extrême"
            
        return False, None
        
    except Exception as e:
        print(f"[SELL] Erreur : {e}")
        return False, None

# === FILTRAGE QUALITÉ ===
def filter_quality_pairs(tickers):
    """Filtre pour paires de vraie qualité"""
    try:
        stats_24h = client.get_ticker()
        stats_dict = {s['symbol']: s for s in stats_24h}
        
        quality_pairs = []
        
        for ticker in tickers:
            symbol = ticker['symbol']
            if not symbol.endswith('USDC'):
                continue
                
            if symbol in stats_dict:
                stats = stats_dict[symbol]
                volume_24h = float(stats['quoteVolume'])
                price_change = abs(float(stats['priceChangePercent']))
                
                # Critères de qualité équilibrés
                if (volume_24h > 800000 and      # Volume > 800K USDC
                    price_change < 18 and        # Volatilité < 18%
                    symbol not in ['USDCUSDC', 'BUSDUSDC', 'TUSDUSDC']):
                    quality_pairs.append((symbol, volume_24h))
        
        # Trier par volume décroissant et prendre les meilleures
        quality_pairs.sort(key=lambda x: x[1], reverse=True)
        return [pair[0] for pair in quality_pairs[:60]]  # 60 meilleures paires
        
    except Exception as e:
        print(f"[FILTER] Erreur : {e}")
        return []

# === GESTIONNAIRE DE POSITIONS ===
def should_limit_new_positions(positions, signals_this_cycle):
    """Évite la sur-exposition"""
    
    # Limite absolue de positions
    if len(positions) >= 15:
        return True, "Limite 15 positions atteinte"
    
    # Limite par cycle (éviter les achats en masse)
    if signals_this_cycle >= 3:
        return True, "Max 3 achats par cycle"
    
    # Si déjà 10+ positions, être plus sélectif
    if len(positions) >= 10:
        # Ne prendre que les très bons signaux (on pourrait ajouter un score ici)
        return True, "10+ positions - sélectivité accrue"
    
    return False, None

# === BOUCLE PRINCIPALE ÉQUILIBRÉE ===
def main():
    print("🎯 Bot Trading Équilibré - Juste Milieu")
    consecutive_errors = 0
    
    while True:
        positions = load_positions()
        try:
            tickers = client.get_all_tickers()
            quality_pairs = filter_quality_pairs(tickers)
            
            df_btc = get_klines("BTCUSDC", interval=interval, limit=limit)
            if df_btc is None:
                print("[!] Données BTC indisponibles")
                time.sleep(300)
                continue

            signals_detected = 0
            pairs_analyzed = 0
            buy_signals_this_cycle = 0

            for pair in quality_pairs:
                df = get_klines(pair, interval=interval, limit=limit)
                if df is None:
                    continue
                    
                pairs_analyzed += 1
                current_price = df['close'].iloc[-1]

                # === LOGIQUE D'ACHAT ===
                if pair not in positions:
                    # Vérifier si on doit limiter les nouvelles positions
                    should_limit, limit_reason = should_limit_new_positions(positions, buy_signals_this_cycle)
                    
                    if not should_limit:
                        if (is_correlated_with_btc(df, df_btc, threshold=0.6) and 
                            is_quality_buy(df)):
                            
                            positions[pair] = {
                                "entry": float(current_price),
                                "timestamp": datetime.datetime.now().isoformat()
                            }
                            save_positions(positions)
                            send_discord(f"🟢 ACHAT {pair} à {current_price:.4f}")
                            signals_detected += 1
                            buy_signals_this_cycle += 1

                # === LOGIQUE DE VENTE ===
                elif pair in positions:
                    entry_price = float(positions[pair]['entry'])
                    should_sell, reason = is_sell_signal(df, entry_price)
                    
                    if should_sell:
                        exit_price = float(current_price)
                        pnl = ((exit_price - entry_price) / entry_price) * 100
                        
                        emoji = "🔴" if pnl < 0 else "🟢"
                        send_discord(f"{emoji} VENTE {pair} à {exit_price:.4f} "
                                   f"(Entry: {entry_price:.4f}, P&L: {pnl:.2f}%) - {reason}")
                        
                        del positions[pair]
                        save_positions(positions)
                        signals_detected += 1

            now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            print(f"[{now}] 📊 Analyse: {pairs_analyzed} paires, {signals_detected} signaux, "
                  f"{len(positions)} positions ({buy_signals_this_cycle} achats ce cycle)")
            
            consecutive_errors = 0

        except Exception as e:
            consecutive_errors += 1
            print(f"❌ Erreur ({consecutive_errors}/3): {e}")
            
            if consecutive_errors >= 3:
                send_discord("⚠️ Bot en erreur - Pause 15min")
                time.sleep(900)
                consecutive_errors = 0

        time.sleep(300)

if __name__ == "__main__":
    main()