# XAU/USD AI Neural Trading System

An open neural architecture for gold (XAU/USD) trading with real-time online learning. The system learns from every trade it makes and continuously adapts to market conditions.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    MARKET DATA FEED                         │
│              (MT5 / CSV / Simulated)                        │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              FEATURE ENGINE (30 features)                    │
│  SMA/EMA • RSI • MACD • Bollinger • ATR • Stochastic       │
│  ADX • Momentum • Volatility • Candlestick Patterns         │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│           FEATURE EXTRACTION NETWORK                        │
│      Dense(30→64, Swish) → Dense(64→64, LeakyReLU)         │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│             TEMPORAL NETWORK (LSTM)                          │
│        LSTM Cell(64→128) with gated memory                  │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│           ATTENTION NETWORK (4-head)                         │
│     Multi-Head Self-Attention for pattern matching           │
└──────────┬───────────┼───────────┬──────────────────────────┘
           │           │           │
           ▼           ▼           ▼
     ┌──────────┐┌──────────┐┌──────────┐
     │  POLICY  ││  VALUE   ││   RISK   │
     │ NETWORK  ││ NETWORK  ││ NETWORK  │
     │          ││          ││          │
     │ BUY/SELL ││ Expected ││ Lot Size │
     │  /HOLD   ││ Return   ││ SL / TP  │
     └──────────┘└──────────┘└──────────┘
           │           │           │
           └───────────┼───────────┘
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              RISK MANAGER                                    │
│  Position sizing • Daily limits • Max drawdown control       │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│           ONLINE LEARNING ENGINE                             │
│  Prioritized Experience Replay • Adam Optimizer              │
│  Policy Gradient • Value Updates • Epsilon Decay             │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Simulation (no broker needed)
```bash
python main.py --mode sim --ticks 5000 --balance 10000
```

### 2. Backtest on Historical Data
```bash
# CSV format: timestamp,open,high,low,close,volume
python main.py --mode backtest --csv data/xauusd_m1.csv
```

### 3. Live Trading (MetaTrader 5)
```bash
pip install MetaTrader5
python main.py --mode live --mt5-login 12345678 --mt5-password "pass" --mt5-server "Broker-Server"
```

### 4. Load a Pre-Trained Model
```bash
python main.py --mode sim --model models/xau_usd_final.json
```

## Key Features

### Open Neural Architecture
- **Modular design**: Each sub-network can be modified, replaced, or extended independently
- **Custom layers**: Dense, LSTM, Multi-Head Attention — all implemented from scratch with NumPy
- **No framework lock-in**: Pure NumPy, no PyTorch/TensorFlow dependency

### Real-Time Online Learning
- Learns from every trade outcome using **policy gradient** updates
- **Prioritized Experience Replay** focuses learning on impactful trades
- **Adam optimizer** with learning rate scheduling
- **Epsilon-greedy exploration** that decays over time

### Risk Management
- Position sizing based on account risk percentage
- Stop-loss and take-profit from the Risk Network (ATR-based)
- Daily loss limits and max position caps
- Portfolio-level exposure control

### Technical Indicators (30 features)
- SMA/EMA (5, 10, 20, 50 periods)
- RSI (7 and 14 periods)
- MACD (12/26/9)
- Bollinger Bands (20, 2σ)
- ATR (14)
- Stochastic Oscillator (14/3)
- ADX (14)
- Price momentum (1, 3, 5, 10, 20 periods)
- Volatility, skewness, candlestick patterns
- Support/resistance proximity

## Extending the Architecture

### Add a New Layer Type
```python
class TransformerBlock:
    def __init__(self, dim, heads):
        self.attention = AttentionLayer(dim, heads)
        self.ffn = DenseLayer(dim, dim * 4, 'swish')
        self.ffn2 = DenseLayer(dim * 4, dim, 'linear')

    def forward(self, x):
        attn_out = self.attention.forward(x) + x  # residual
        ffn_out = self.ffn2.forward(self.ffn.forward(attn_out)) + attn_out
        return ffn_out
```

### Add a New Indicator
```python
# In FeatureEngine.compute_features():
vwap = self.compute_vwap()
features.append((current_price - vwap) / current_price * 100)
```

### Add a New Broker
```python
class BinanceAdapter(BrokerAdapter):
    def connect(self):
        # Your connection logic
        pass
    def get_tick(self):
        # Return {open, high, low, close, volume}
        pass
    # ... implement remaining methods
```

## File Structure
```
xau_usd_ai_trader/
├── main.py                  # Entry point
├── core/
│   ├── __init__.py
│   ├── neural_architecture.py  # Neural network & feature engine
│   ├── trading_engine.py       # Trade orchestration & risk management
│   └── broker_adapters.py      # MT5, CSV backtest, simulated adapters
├── models/                  # Saved model weights (auto-created)
├── reports/                 # Trade reports (auto-created)
└── README.md
```

## Configuration

All configuration is passed via dicts. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `learning_rate` | 0.0005 | Initial learning rate |
| `lstm_hidden` | 128 | LSTM hidden dimensions |
| `attention_heads` | 4 | Number of attention heads |
| `epsilon_start` | 0.3 | Initial exploration rate |
| `risk_per_trade` | 0.02 | 2% risk per trade |
| `max_open_positions` | 3 | Max simultaneous positions |
| `max_daily_loss` | -500 | Daily loss circuit breaker |
| `replay_capacity` | 50000 | Experience replay buffer size |
| `gamma` | 0.99 | Reward discount factor |

## ⚠️ Disclaimer

This is an educational/research system. Trading gold carries significant financial risk. Always test thoroughly in simulation before using real money. Past performance does not guarantee future results.
#   t r a d e r b o l t  
 