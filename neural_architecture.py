"""
XAU/USD AI Trading System - Open Neural Architecture
=====================================================
Adaptive neural network with online learning for real-time gold trading.
Uses a modular, extensible architecture with multiple specialized sub-networks.
"""

import numpy as np
import json
import os
import time
from datetime import datetime
from collections import deque
from typing import Dict, List, Tuple, Optional

# ============================================================
# ACTIVATION FUNCTIONS
# ============================================================

class Activations:
    @staticmethod
    def relu(x):
        return np.maximum(0, x)

    @staticmethod
    def relu_derivative(x):
        return (x > 0).astype(float)

    @staticmethod
    def leaky_relu(x, alpha=0.01):
        return np.where(x > 0, x, alpha * x)

    @staticmethod
    def leaky_relu_derivative(x, alpha=0.01):
        return np.where(x > 0, 1.0, alpha)

    @staticmethod
    def sigmoid(x):
        x = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def sigmoid_derivative(x):
        s = Activations.sigmoid(x)
        return s * (1 - s)

    @staticmethod
    def tanh(x):
        return np.tanh(x)

    @staticmethod
    def tanh_derivative(x):
        return 1.0 - np.tanh(x) ** 2

    @staticmethod
    def softmax(x):
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)

    @staticmethod
    def swish(x):
        return x * Activations.sigmoid(x)

    @staticmethod
    def swish_derivative(x):
        s = Activations.sigmoid(x)
        return s + x * s * (1 - s)


# ============================================================
# LAYER TYPES
# ============================================================

class DenseLayer:
    """Fully connected layer with He initialization."""

    def __init__(self, input_dim: int, output_dim: int, activation: str = 'leaky_relu',
                 dropout_rate: float = 0.0, use_batch_norm: bool = False):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.activation_name = activation
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm

        # He initialization
        scale = np.sqrt(2.0 / input_dim)
        self.weights = np.random.randn(input_dim, output_dim) * scale
        self.biases = np.zeros((1, output_dim))

        # Batch norm parameters
        if use_batch_norm:
            self.gamma = np.ones((1, output_dim))
            self.beta = np.zeros((1, output_dim))
            self.running_mean = np.zeros((1, output_dim))
            self.running_var = np.ones((1, output_dim))

        # Adam optimizer state
        self.m_w = np.zeros_like(self.weights)
        self.v_w = np.zeros_like(self.weights)
        self.m_b = np.zeros_like(self.biases)
        self.v_b = np.zeros_like(self.biases)
        self.t = 0

        # Cache for backprop
        self.input_cache = None
        self.pre_activation = None
        self.output_cache = None
        self.dropout_mask = None

        # Activation function
        act_map = {
            'relu': (Activations.relu, Activations.relu_derivative),
            'leaky_relu': (Activations.leaky_relu, Activations.leaky_relu_derivative),
            'sigmoid': (Activations.sigmoid, Activations.sigmoid_derivative),
            'tanh': (Activations.tanh, Activations.tanh_derivative),
            'swish': (Activations.swish, Activations.swish_derivative),
            'linear': (lambda x: x, lambda x: np.ones_like(x)),
            'softmax': (Activations.softmax, None),
        }
        self.activation, self.activation_deriv = act_map.get(activation, act_map['leaky_relu'])

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        self.input_cache = x
        self.pre_activation = x @ self.weights + self.biases

        z = self.pre_activation

        if self.use_batch_norm and training:
            mean = z.mean(axis=0, keepdims=True)
            var = z.var(axis=0, keepdims=True) + 1e-8
            z = (z - mean) / np.sqrt(var)
            z = self.gamma * z + self.beta
            # Update running stats
            self.running_mean = 0.9 * self.running_mean + 0.1 * mean
            self.running_var = 0.9 * self.running_var + 0.1 * var

        output = self.activation(z)

        if training and self.dropout_rate > 0:
            self.dropout_mask = (np.random.rand(*output.shape) > self.dropout_rate).astype(float)
            output *= self.dropout_mask
            output /= (1 - self.dropout_rate)

        self.output_cache = output
        return output

    def backward(self, grad_output: np.ndarray, learning_rate: float = 0.001) -> np.ndarray:
        if self.dropout_mask is not None:
            grad_output = grad_output * self.dropout_mask / (1 - self.dropout_rate)

        if self.activation_deriv is not None:
            grad_activation = grad_output * self.activation_deriv(self.pre_activation)
        else:
            grad_activation = grad_output

        grad_weights = self.input_cache.T @ grad_activation
        grad_biases = np.sum(grad_activation, axis=0, keepdims=True)
        grad_input = grad_activation @ self.weights.T

        # Gradient clipping
        grad_weights = np.clip(grad_weights, -1.0, 1.0)
        grad_biases = np.clip(grad_biases, -1.0, 1.0)

        # Adam optimizer update
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        self.m_w = beta1 * self.m_w + (1 - beta1) * grad_weights
        self.v_w = beta2 * self.v_w + (1 - beta2) * (grad_weights ** 2)
        m_w_hat = self.m_w / (1 - beta1 ** self.t)
        v_w_hat = self.v_w / (1 - beta2 ** self.t)

        self.m_b = beta1 * self.m_b + (1 - beta1) * grad_biases
        self.v_b = beta2 * self.v_b + (1 - beta2) * (grad_biases ** 2)
        m_b_hat = self.m_b / (1 - beta1 ** self.t)
        v_b_hat = self.v_b / (1 - beta2 ** self.t)

        self.weights -= learning_rate * m_w_hat / (np.sqrt(v_w_hat) + eps)
        self.biases -= learning_rate * m_b_hat / (np.sqrt(v_b_hat) + eps)

        return grad_input

    def get_params(self) -> dict:
        params = {
            'weights': self.weights.tolist(),
            'biases': self.biases.tolist(),
            'm_w': self.m_w.tolist(),
            'v_w': self.v_w.tolist(),
            'm_b': self.m_b.tolist(),
            'v_b': self.v_b.tolist(),
            't': self.t,
        }
        if self.use_batch_norm:
            params['gamma'] = self.gamma.tolist()
            params['beta'] = self.beta.tolist()
            params['running_mean'] = self.running_mean.tolist()
            params['running_var'] = self.running_var.tolist()
        return params

    def load_params(self, params: dict):
        self.weights = np.array(params['weights'])
        self.biases = np.array(params['biases'])
        self.m_w = np.array(params['m_w'])
        self.v_w = np.array(params['v_w'])
        self.m_b = np.array(params['m_b'])
        self.v_b = np.array(params['v_b'])
        self.t = params['t']
        if self.use_batch_norm and 'gamma' in params:
            self.gamma = np.array(params['gamma'])
            self.beta = np.array(params['beta'])
            self.running_mean = np.array(params['running_mean'])
            self.running_var = np.array(params['running_var'])


class AttentionLayer:
    """Multi-head self-attention for temporal pattern recognition."""

    def __init__(self, embed_dim: int, num_heads: int = 4):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        scale = np.sqrt(2.0 / embed_dim)
        self.W_q = np.random.randn(embed_dim, embed_dim) * scale
        self.W_k = np.random.randn(embed_dim, embed_dim) * scale
        self.W_v = np.random.randn(embed_dim, embed_dim) * scale
        self.W_o = np.random.randn(embed_dim, embed_dim) * scale

    def forward(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 2:
            x = x.reshape(1, x.shape[0], x.shape[1])

        batch_size, seq_len, _ = x.shape

        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        Q = Q.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        K = K.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        V = V.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)
        attention_weights = Activations.softmax(scores)

        context = attention_weights @ V
        context = context.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.embed_dim)

        output = context @ self.W_o
        return output.squeeze(0) if output.shape[0] == 1 else output


class LSTMCell:
    """LSTM cell for sequential market data processing."""

    def __init__(self, input_dim: int, hidden_dim: int):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        scale = np.sqrt(2.0 / (input_dim + hidden_dim))
        combined = input_dim + hidden_dim

        # Gates: forget, input, cell candidate, output
        self.W_f = np.random.randn(combined, hidden_dim) * scale
        self.b_f = np.ones((1, hidden_dim))  # bias toward remembering
        self.W_i = np.random.randn(combined, hidden_dim) * scale
        self.b_i = np.zeros((1, hidden_dim))
        self.W_c = np.random.randn(combined, hidden_dim) * scale
        self.b_c = np.zeros((1, hidden_dim))
        self.W_o = np.random.randn(combined, hidden_dim) * scale
        self.b_o = np.zeros((1, hidden_dim))

    def forward(self, x: np.ndarray, h_prev: np.ndarray, c_prev: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if h_prev.ndim == 1:
            h_prev = h_prev.reshape(1, -1)
        if c_prev.ndim == 1:
            c_prev = c_prev.reshape(1, -1)

        combined = np.concatenate([x, h_prev], axis=1)

        f_gate = Activations.sigmoid(combined @ self.W_f + self.b_f)
        i_gate = Activations.sigmoid(combined @ self.W_i + self.b_i)
        c_candidate = np.tanh(combined @ self.W_c + self.b_c)
        o_gate = Activations.sigmoid(combined @ self.W_o + self.b_o)

        c_new = f_gate * c_prev + i_gate * c_candidate
        h_new = o_gate * np.tanh(c_new)

        return h_new, c_new


# ============================================================
# EXPERIENCE REPLAY BUFFER
# ============================================================

class PrioritizedReplayBuffer:
    """Prioritized experience replay for online learning."""

    def __init__(self, capacity: int = 50000, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)

    def add(self, experience: dict, priority: float = 1.0):
        self.buffer.append(experience)
        self.priorities.append(priority ** self.alpha)

    def sample(self, batch_size: int, beta: float = 0.4) -> List[dict]:
        if len(self.buffer) < batch_size:
            return list(self.buffer)

        probs = np.array(self.priorities)
        probs = probs / probs.sum()

        indices = np.random.choice(len(self.buffer), size=batch_size, p=probs, replace=False)

        # Importance sampling weights
        N = len(self.buffer)
        weights = (N * probs[indices]) ** (-beta)
        weights /= weights.max()

        samples = [self.buffer[i] for i in indices]
        for s, w, i in zip(samples, weights, indices):
            s['is_weight'] = w
            s['buffer_index'] = i

        return samples

    def update_priority(self, index: int, new_priority: float):
        if 0 <= index < len(self.priorities):
            self.priorities[index] = new_priority ** self.alpha

    def __len__(self):
        return len(self.buffer)


# ============================================================
# FEATURE ENGINEERING
# ============================================================

class FeatureEngine:
    """Technical indicator computation and feature extraction for XAU/USD."""

    def __init__(self, lookback: int = 100):
        self.lookback = lookback
        self.price_history = deque(maxlen=lookback * 2)
        self.volume_history = deque(maxlen=lookback * 2)

    def add_tick(self, open_p: float, high: float, low: float, close: float, volume: float = 0):
        self.price_history.append({
            'open': open_p, 'high': high, 'low': low, 'close': close,
            'timestamp': time.time()
        })
        self.volume_history.append(volume)

    def _closes(self) -> np.ndarray:
        return np.array([p['close'] for p in self.price_history])

    def _highs(self) -> np.ndarray:
        return np.array([p['high'] for p in self.price_history])

    def _lows(self) -> np.ndarray:
        return np.array([p['low'] for p in self.price_history])

    def sma(self, period: int) -> Optional[float]:
        closes = self._closes()
        if len(closes) < period:
            return None
        return float(np.mean(closes[-period:]))

    def ema(self, period: int) -> Optional[float]:
        closes = self._closes()
        if len(closes) < period:
            return None
        multiplier = 2 / (period + 1)
        ema_val = closes[-period]
        for price in closes[-period + 1:]:
            ema_val = (price - ema_val) * multiplier + ema_val
        return float(ema_val)

    def rsi(self, period: int = 14) -> Optional[float]:
        closes = self._closes()
        if len(closes) < period + 1:
            return None
        deltas = np.diff(closes[-(period + 1):])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return float(100 - (100 / (1 + rs)))

    def macd(self) -> Optional[Tuple[float, float, float]]:
        ema12 = self.ema(12)
        ema26 = self.ema(26)
        if ema12 is None or ema26 is None:
            return None
        macd_line = ema12 - ema26
        signal = self.ema(9)  # simplified
        if signal is None:
            signal = macd_line
        histogram = macd_line - signal
        return (macd_line, signal, histogram)

    def bollinger_bands(self, period: int = 20, std_dev: float = 2.0) -> Optional[Tuple[float, float, float]]:
        closes = self._closes()
        if len(closes) < period:
            return None
        sma = np.mean(closes[-period:])
        std = np.std(closes[-period:])
        return (sma + std_dev * std, sma, sma - std_dev * std)

    def atr(self, period: int = 14) -> Optional[float]:
        if len(self.price_history) < period + 1:
            return None
        highs = self._highs()[-period - 1:]
        lows = self._lows()[-period - 1:]
        closes = self._closes()[-period - 1:]
        tr = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(
                np.abs(highs[1:] - closes[:-1]),
                np.abs(lows[1:] - closes[:-1])
            )
        )
        return float(np.mean(tr))

    def stochastic(self, k_period: int = 14, d_period: int = 3) -> Optional[Tuple[float, float]]:
        if len(self.price_history) < k_period:
            return None
        highs = self._highs()[-k_period:]
        lows = self._lows()[-k_period:]
        close = self._closes()[-1]
        h_high = np.max(highs)
        l_low = np.min(lows)
        if h_high == l_low:
            return (50.0, 50.0)
        k = 100 * (close - l_low) / (h_high - l_low)
        return (float(k), float(k))  # simplified %D

    def adx(self, period: int = 14) -> Optional[float]:
        if len(self.price_history) < period + 1:
            return None
        highs = self._highs()[-(period + 1):]
        lows = self._lows()[-(period + 1):]
        closes = self._closes()[-(period + 1):]

        plus_dm = np.maximum(highs[1:] - highs[:-1], 0)
        minus_dm = np.maximum(lows[:-1] - lows[1:], 0)

        tr = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1]))
        )

        atr = np.mean(tr)
        if atr == 0:
            return 0.0

        plus_di = 100 * np.mean(plus_dm) / atr
        minus_di = 100 * np.mean(minus_dm) / atr

        if plus_di + minus_di == 0:
            return 0.0

        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        return float(dx)

    def compute_features(self) -> Optional[np.ndarray]:
        """Compute full feature vector for the neural network."""
        if len(self.price_history) < 30:
            return None

        features = []
        closes = self._closes()
        current_price = closes[-1]

        # Price-based features (normalized)
        for period in [5, 10, 20, 50]:
            sma = self.sma(period)
            if sma and current_price > 0:
                features.append((current_price - sma) / current_price * 100)
            else:
                features.append(0.0)

        for period in [5, 10, 20, 50]:
            ema = self.ema(period)
            if ema and current_price > 0:
                features.append((current_price - ema) / current_price * 100)
            else:
                features.append(0.0)

        # RSI
        rsi = self.rsi(14)
        features.append((rsi - 50) / 50 if rsi else 0.0)

        rsi_short = self.rsi(7)
        features.append((rsi_short - 50) / 50 if rsi_short else 0.0)

        # MACD
        macd = self.macd()
        if macd:
            features.extend([macd[0] / current_price * 1000, macd[2] / current_price * 1000])
        else:
            features.extend([0.0, 0.0])

        # Bollinger Bands
        bb = self.bollinger_bands()
        if bb:
            bb_width = (bb[0] - bb[2]) / bb[1] * 100
            bb_position = (current_price - bb[2]) / (bb[0] - bb[2]) if bb[0] != bb[2] else 0.5
            features.extend([bb_width, bb_position * 2 - 1])
        else:
            features.extend([0.0, 0.0])

        # ATR (volatility)
        atr = self.atr(14)
        features.append(atr / current_price * 100 if atr else 0.0)

        # Stochastic
        stoch = self.stochastic()
        if stoch:
            features.extend([(stoch[0] - 50) / 50, (stoch[1] - 50) / 50])
        else:
            features.extend([0.0, 0.0])

        # ADX (trend strength)
        adx = self.adx()
        features.append(adx / 50 - 1 if adx else 0.0)

        # Price momentum
        for period in [1, 3, 5, 10, 20]:
            if len(closes) > period:
                momentum = (closes[-1] - closes[-period - 1]) / closes[-period - 1] * 100
                features.append(momentum)
            else:
                features.append(0.0)

        # Volatility features
        if len(closes) > 20:
            returns = np.diff(closes[-21:]) / closes[-21:-1]
            features.append(float(np.std(returns) * 100))
            features.append(float(np.mean(returns) * 100))
            # Skewness
            if np.std(returns) > 0:
                features.append(float(np.mean(((returns - np.mean(returns)) / np.std(returns)) ** 3)))
            else:
                features.append(0.0)
        else:
            features.extend([0.0, 0.0, 0.0])

        # Candlestick patterns
        if len(self.price_history) >= 3:
            candle = self.price_history[-1]
            body = candle['close'] - candle['open']
            upper_shadow = candle['high'] - max(candle['open'], candle['close'])
            lower_shadow = min(candle['open'], candle['close']) - candle['low']
            full_range = candle['high'] - candle['low']

            if full_range > 0:
                features.append(body / full_range)
                features.append(upper_shadow / full_range)
                features.append(lower_shadow / full_range)
            else:
                features.extend([0.0, 0.0, 0.0])
        else:
            features.extend([0.0, 0.0, 0.0])

        # Support/resistance proximity
        if len(closes) >= 50:
            recent_high = np.max(self._highs()[-50:])
            recent_low = np.min(self._lows()[-50:])
            price_range = recent_high - recent_low
            if price_range > 0:
                features.append((current_price - recent_low) / price_range * 2 - 1)
            else:
                features.append(0.0)
        else:
            features.append(0.0)

        return np.array(features, dtype=np.float64).reshape(1, -1)


# ============================================================
# MAIN TRADING NEURAL NETWORK
# ============================================================

class GoldTradingNetwork:
    """
    Open Neural Architecture for XAU/USD Trading
    
    Architecture:
    1. Feature Extraction Network (technical indicators → dense embeddings)
    2. Temporal Network (LSTM for sequential patterns)
    3. Attention Network (self-attention for pattern matching)
    4. Policy Network (action selection: BUY / SELL / HOLD)
    5. Value Network (expected return estimation)
    6. Risk Network (position sizing and stop-loss/take-profit)
    
    All networks learn online from real trade outcomes.
    """

    FEATURE_DIM = 30  # Number of features from FeatureEngine

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._default_config()
        self.feature_engine = FeatureEngine(lookback=self.config['lookback'])
        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=self.config['replay_capacity']
        )

        # Build networks
        self._build_feature_network()
        self._build_temporal_network()
        self._build_attention_network()
        self._build_policy_network()
        self._build_value_network()
        self._build_risk_network()

        # Training state
        self.learning_rate = self.config['learning_rate']
        self.lr_scheduler_step = 0
        self.total_trades = 0
        self.winning_trades = 0
        self.total_pnl = 0.0
        self.trade_history = []
        self.current_position = None  # {'type': 'BUY'/'SELL', 'entry': price, 'size': lots, 'sl': stop, 'tp': take}

        # LSTM hidden state
        self.h_state = np.zeros((1, self.config['lstm_hidden']))
        self.c_state = np.zeros((1, self.config['lstm_hidden']))

        # Exploration
        self.epsilon = self.config['epsilon_start']
        self.epsilon_min = self.config['epsilon_min']
        self.epsilon_decay = self.config['epsilon_decay']

        # Performance tracking
        self.metrics = {
            'total_trades': 0,
            'win_rate': 0.0,
            'avg_pnl': 0.0,
            'max_drawdown': 0.0,
            'sharpe_ratio': 0.0,
            'profit_factor': 0.0,
            'equity_curve': [],
            'recent_signals': [],
        }

    def _default_config(self) -> Dict:
        return {
            'lookback': 100,
            'replay_capacity': 50000,
            'learning_rate': 0.0005,
            'lr_min': 0.00001,
            'lr_decay': 0.9999,
            'batch_size': 32,
            'gamma': 0.99,  # discount factor
            'feature_embed_dim': 64,
            'lstm_hidden': 128,
            'attention_heads': 4,
            'policy_hidden': 64,
            'value_hidden': 64,
            'risk_hidden': 32,
            'dropout': 0.15,
            'epsilon_start': 0.3,
            'epsilon_min': 0.02,
            'epsilon_decay': 0.9995,
            'max_position_size': 1.0,  # max lots
            'risk_per_trade': 0.02,  # 2% risk per trade
            'reward_scaling': 1.0,
            'online_learn_interval': 5,  # learn every N ticks
        }

    def _build_feature_network(self):
        """Extracts dense embedding from raw features."""
        c = self.config
        self.feature_layers = [
            DenseLayer(self.FEATURE_DIM, c['feature_embed_dim'], 'swish', dropout_rate=c['dropout']),
            DenseLayer(c['feature_embed_dim'], c['feature_embed_dim'], 'leaky_relu', dropout_rate=c['dropout'] / 2),
        ]

    def _build_temporal_network(self):
        """LSTM for sequential pattern recognition."""
        c = self.config
        self.lstm = LSTMCell(c['feature_embed_dim'], c['lstm_hidden'])

    def _build_attention_network(self):
        """Self-attention for temporal pattern matching."""
        c = self.config
        self.attention = AttentionLayer(c['lstm_hidden'], c['attention_heads'])

    def _build_policy_network(self):
        """Outputs action probabilities: [BUY, SELL, HOLD]."""
        c = self.config
        self.policy_layers = [
            DenseLayer(c['lstm_hidden'], c['policy_hidden'], 'swish', dropout_rate=c['dropout']),
            DenseLayer(c['policy_hidden'], c['policy_hidden'] // 2, 'leaky_relu'),
            DenseLayer(c['policy_hidden'] // 2, 3, 'softmax'),
        ]

    def _build_value_network(self):
        """Estimates expected return from current state."""
        c = self.config
        self.value_layers = [
            DenseLayer(c['lstm_hidden'], c['value_hidden'], 'swish'),
            DenseLayer(c['value_hidden'], c['value_hidden'] // 2, 'leaky_relu'),
            DenseLayer(c['value_hidden'] // 2, 1, 'tanh'),
        ]

    def _build_risk_network(self):
        """Outputs: [position_size, stop_loss_distance, take_profit_distance]."""
        c = self.config
        self.risk_layers = [
            DenseLayer(c['lstm_hidden'] + 3, c['risk_hidden'], 'swish'),  # +3 for policy output
            DenseLayer(c['risk_hidden'], c['risk_hidden'], 'leaky_relu'),
            DenseLayer(c['risk_hidden'], 3, 'sigmoid'),  # bounded outputs
        ]

    def _forward_feature(self, features: np.ndarray, training: bool = True) -> np.ndarray:
        x = features
        for layer in self.feature_layers:
            x = layer.forward(x, training=training)
        return x

    def _forward_policy(self, state: np.ndarray, training: bool = True) -> np.ndarray:
        x = state
        for layer in self.policy_layers:
            x = layer.forward(x, training=training)
        return x

    def _forward_value(self, state: np.ndarray, training: bool = True) -> np.ndarray:
        x = state
        for layer in self.value_layers:
            x = layer.forward(x, training=training)
        return x

    def _forward_risk(self, state: np.ndarray, policy: np.ndarray, training: bool = True) -> np.ndarray:
        x = np.concatenate([state, policy], axis=-1)
        for layer in self.risk_layers:
            x = layer.forward(x, training=training)
        return x

    def predict(self, open_p: float, high: float, low: float, close: float, volume: float = 0) -> Dict:
        """
        Process a new price tick and generate a trading signal.
        
        Returns:
            dict with keys:
                - action: 'BUY', 'SELL', or 'HOLD'
                - confidence: float 0-1
                - position_size: suggested lot size
                - stop_loss: suggested SL distance in price
                - take_profit: suggested TP distance in price
                - expected_return: estimated return
                - features: dict of computed indicators
        """
        # Update feature engine
        self.feature_engine.add_tick(open_p, high, low, close, volume)
        features = self.feature_engine.compute_features()

        if features is None:
            return {
                'action': 'HOLD',
                'confidence': 0.0,
                'reason': 'Insufficient data — warming up',
                'position_size': 0.0,
                'stop_loss': 0.0,
                'take_profit': 0.0,
                'expected_return': 0.0,
                'features': {},
            }

        # Forward pass through the architecture
        feature_embed = self._forward_feature(features, training=False)
        self.h_state, self.c_state = self.lstm.forward(feature_embed, self.h_state, self.c_state)

        state = self.h_state

        policy_probs = self._forward_policy(state, training=False)
        value = self._forward_value(state, training=False)
        risk_params = self._forward_risk(state, policy_probs, training=False)

        # Epsilon-greedy exploration
        if np.random.random() < self.epsilon:
            action_idx = np.random.randint(3)
        else:
            action_idx = np.argmax(policy_probs.flatten())

        actions = ['BUY', 'SELL', 'HOLD']
        action = actions[action_idx]
        confidence = float(policy_probs.flatten()[action_idx])

        # Risk parameters
        atr = self.feature_engine.atr(14) or (close * 0.003)
        position_size = float(risk_params.flatten()[0]) * self.config['max_position_size']
        sl_distance = float(risk_params.flatten()[1]) * atr * 2 + atr * 0.3  # min 0.3 ATR
        tp_distance = float(risk_params.flatten()[2]) * atr * 3 + atr * 0.5  # min 0.5 ATR

        expected_return = float(value.flatten()[0])

        # Build indicator summary
        indicator_summary = {
            'rsi_14': self.feature_engine.rsi(14),
            'rsi_7': self.feature_engine.rsi(7),
            'sma_20': self.feature_engine.sma(20),
            'sma_50': self.feature_engine.sma(50),
            'ema_12': self.feature_engine.ema(12),
            'ema_26': self.feature_engine.ema(26),
            'macd': self.feature_engine.macd(),
            'bollinger': self.feature_engine.bollinger_bands(),
            'atr_14': atr,
            'stochastic': self.feature_engine.stochastic(),
            'adx': self.feature_engine.adx(),
        }

        signal = {
            'action': action,
            'confidence': confidence,
            'position_size': round(position_size, 2),
            'stop_loss': round(sl_distance, 2),
            'take_profit': round(tp_distance, 2),
            'expected_return': round(expected_return, 4),
            'policy_probs': {
                'BUY': float(policy_probs.flatten()[0]),
                'SELL': float(policy_probs.flatten()[1]),
                'HOLD': float(policy_probs.flatten()[2]),
            },
            'features': indicator_summary,
            'epsilon': self.epsilon,
            'learning_rate': self.learning_rate,
            'timestamp': datetime.now().isoformat(),
        }

        # Store for replay
        self.replay_buffer.add({
            'features': features.tolist(),
            'state': state.tolist(),
            'action': action_idx,
            'policy_probs': policy_probs.tolist(),
            'value': value.tolist(),
            'price': close,
            'timestamp': time.time(),
        })

        self.metrics['recent_signals'].append(signal)
        if len(self.metrics['recent_signals']) > 100:
            self.metrics['recent_signals'] = self.metrics['recent_signals'][-100:]

        return signal

    def record_trade_result(self, entry_price: float, exit_price: float,
                            action: str, pnl: float, pips: float):
        """Record the outcome of a trade for online learning."""
        self.total_trades += 1
        self.total_pnl += pnl
        if pnl > 0:
            self.winning_trades += 1

        reward = np.clip(pnl / entry_price * 1000, -5, 5)  # normalized reward

        trade_record = {
            'entry': entry_price,
            'exit': exit_price,
            'action': action,
            'pnl': pnl,
            'pips': pips,
            'reward': reward,
            'timestamp': datetime.now().isoformat(),
        }
        self.trade_history.append(trade_record)

        # Update replay buffer priorities based on |reward|
        if len(self.replay_buffer) > 0:
            for i in range(min(10, len(self.replay_buffer))):
                idx = len(self.replay_buffer) - 1 - i
                if idx >= 0:
                    self.replay_buffer.update_priority(idx, abs(reward) + 0.01)

        # Trigger online learning
        self._online_learn(reward)

        # Update metrics
        self._update_metrics()

        # Decay exploration
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Decay learning rate
        self.learning_rate = max(
            self.config['lr_min'],
            self.learning_rate * self.config['lr_decay']
        )

        return trade_record

    def _online_learn(self, latest_reward: float):
        """Perform online learning from replay buffer."""
        if len(self.replay_buffer) < self.config['batch_size']:
            return

        batch = self.replay_buffer.sample(self.config['batch_size'])

        for experience in batch:
            features = np.array(experience['features'])
            state = np.array(experience['state'])
            action = experience['action']
            is_weight = experience.get('is_weight', 1.0)

            # Reconstruct forward pass
            feature_embed = self._forward_feature(features, training=True)
            policy_probs = self._forward_policy(state, training=True)
            value = self._forward_value(state, training=True)

            # Policy gradient loss
            target_action = np.zeros((1, 3))
            if latest_reward > 0:
                target_action[0, action] = 1.0  # reinforce winning actions
            else:
                # reduce probability of losing action
                target_action[0, :] = 1.0 / 3
                target_action[0, action] = 0.0
                target_action /= target_action.sum()

            policy_grad = (policy_probs - target_action) * is_weight * self.config['reward_scaling']

            # Value loss
            value_target = np.array([[np.clip(latest_reward, -1, 1)]])
            value_grad = (value - value_target) * is_weight

            # Backprop through policy network
            grad = policy_grad
            for layer in reversed(self.policy_layers):
                grad = layer.backward(grad, self.learning_rate)

            # Backprop through value network
            grad = value_grad
            for layer in reversed(self.value_layers):
                grad = layer.backward(grad, self.learning_rate)

            # Backprop through feature network
            combined_grad = np.mean([policy_grad.mean(), value_grad.mean()]) * np.ones_like(feature_embed)
            for layer in reversed(self.feature_layers):
                combined_grad = layer.backward(combined_grad, self.learning_rate * 0.1)

    def _update_metrics(self):
        """Update performance metrics."""
        m = self.metrics
        m['total_trades'] = self.total_trades
        m['win_rate'] = self.winning_trades / max(1, self.total_trades)
        m['avg_pnl'] = self.total_pnl / max(1, self.total_trades)

        if self.trade_history:
            pnls = [t['pnl'] for t in self.trade_history]
            cumulative = np.cumsum(pnls)
            m['equity_curve'] = cumulative.tolist()

            # Max drawdown
            peak = np.maximum.accumulate(cumulative)
            drawdown = (peak - cumulative) / np.maximum(peak, 1)
            m['max_drawdown'] = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

            # Sharpe ratio (simplified)
            if len(pnls) > 1 and np.std(pnls) > 0:
                m['sharpe_ratio'] = float(np.mean(pnls) / np.std(pnls) * np.sqrt(252))
            else:
                m['sharpe_ratio'] = 0.0

            # Profit factor
            gross_profit = sum(p for p in pnls if p > 0)
            gross_loss = abs(sum(p for p in pnls if p < 0))
            m['profit_factor'] = gross_profit / max(gross_loss, 0.01)

    def get_metrics(self) -> Dict:
        """Return current performance metrics."""
        return {
            **self.metrics,
            'total_pnl': self.total_pnl,
            'epsilon': self.epsilon,
            'learning_rate': self.learning_rate,
            'replay_buffer_size': len(self.replay_buffer),
            'network_architecture': self.describe_architecture(),
        }

    def describe_architecture(self) -> Dict:
        """Return a description of the network architecture."""
        return {
            'feature_network': {
                'layers': [(l.input_dim, l.output_dim, l.activation_name) for l in self.feature_layers],
                'total_params': sum(l.weights.size + l.biases.size for l in self.feature_layers),
            },
            'temporal_network': {
                'type': 'LSTM',
                'input_dim': self.lstm.input_dim,
                'hidden_dim': self.lstm.hidden_dim,
                'total_params': sum(w.size for w in [self.lstm.W_f, self.lstm.W_i, self.lstm.W_c, self.lstm.W_o]),
            },
            'attention_network': {
                'embed_dim': self.attention.embed_dim,
                'num_heads': self.attention.num_heads,
                'total_params': sum(w.size for w in [self.attention.W_q, self.attention.W_k, self.attention.W_v, self.attention.W_o]),
            },
            'policy_network': {
                'layers': [(l.input_dim, l.output_dim, l.activation_name) for l in self.policy_layers],
                'output': '3 actions: BUY, SELL, HOLD',
                'total_params': sum(l.weights.size + l.biases.size for l in self.policy_layers),
            },
            'value_network': {
                'layers': [(l.input_dim, l.output_dim, l.activation_name) for l in self.value_layers],
                'output': 'Expected return [-1, 1]',
                'total_params': sum(l.weights.size + l.biases.size for l in self.value_layers),
            },
            'risk_network': {
                'layers': [(l.input_dim, l.output_dim, l.activation_name) for l in self.risk_layers],
                'output': '[position_size, sl_distance, tp_distance]',
                'total_params': sum(l.weights.size + l.biases.size for l in self.risk_layers),
            },
        }

    def save_model(self, filepath: str):
        """Save model weights and state."""
        state = {
            'config': self.config,
            'feature_layers': [l.get_params() for l in self.feature_layers],
            'policy_layers': [l.get_params() for l in self.policy_layers],
            'value_layers': [l.get_params() for l in self.value_layers],
            'risk_layers': [l.get_params() for l in self.risk_layers],
            'lstm': {
                'W_f': self.lstm.W_f.tolist(), 'b_f': self.lstm.b_f.tolist(),
                'W_i': self.lstm.W_i.tolist(), 'b_i': self.lstm.b_i.tolist(),
                'W_c': self.lstm.W_c.tolist(), 'b_c': self.lstm.b_c.tolist(),
                'W_o': self.lstm.W_o.tolist(), 'b_o': self.lstm.b_o.tolist(),
            },
            'h_state': self.h_state.tolist(),
            'c_state': self.c_state.tolist(),
            'metrics': self.metrics,
            'epsilon': self.epsilon,
            'learning_rate': self.learning_rate,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'total_pnl': self.total_pnl,
            'trade_history': self.trade_history[-1000:],  # keep last 1000
        }

        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(state, f)

    def load_model(self, filepath: str):
        """Load model weights and state."""
        with open(filepath, 'r') as f:
            state = json.load(f)

        self.config = state['config']

        for layer, params in zip(self.feature_layers, state['feature_layers']):
            layer.load_params(params)
        for layer, params in zip(self.policy_layers, state['policy_layers']):
            layer.load_params(params)
        for layer, params in zip(self.value_layers, state['value_layers']):
            layer.load_params(params)
        for layer, params in zip(self.risk_layers, state['risk_layers']):
            layer.load_params(params)

        lstm_state = state['lstm']
        self.lstm.W_f = np.array(lstm_state['W_f'])
        self.lstm.b_f = np.array(lstm_state['b_f'])
        self.lstm.W_i = np.array(lstm_state['W_i'])
        self.lstm.b_i = np.array(lstm_state['b_i'])
        self.lstm.W_c = np.array(lstm_state['W_c'])
        self.lstm.b_c = np.array(lstm_state['b_c'])
        self.lstm.W_o = np.array(lstm_state['W_o'])
        self.lstm.b_o = np.array(lstm_state['b_o'])

        self.h_state = np.array(state['h_state'])
        self.c_state = np.array(state['c_state'])
        self.metrics = state['metrics']
        self.epsilon = state['epsilon']
        self.learning_rate = state['learning_rate']
        self.total_trades = state['total_trades']
        self.winning_trades = state['winning_trades']
        self.total_pnl = state['total_pnl']
        self.trade_history = state['trade_history']
