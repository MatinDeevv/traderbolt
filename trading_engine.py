"""
XAU/USD Trading Engine
======================
Orchestrates the neural network, manages positions, and interfaces with brokers.
"""

import json
import time
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Callable, Tuple

from core.neural_architecture import GoldTradingNetwork

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('TradingEngine')


class Position:
    """Represents an open trading position."""

    def __init__(self, trade_id: str, action: str, entry_price: float,
                 lot_size: float, stop_loss: float, take_profit: float):
        self.trade_id = trade_id
        self.action = action  # 'BUY' or 'SELL'
        self.entry_price = entry_price
        self.lot_size = lot_size
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.open_time = datetime.now()
        self.unrealized_pnl = 0.0

    def update_pnl(self, current_price: float):
        if self.action == 'BUY':
            self.unrealized_pnl = (current_price - self.entry_price) * self.lot_size * 100
        else:
            self.unrealized_pnl = (self.entry_price - current_price) * self.lot_size * 100

    def check_exit(self, current_price: float) -> Optional[str]:
        if self.action == 'BUY':
            if current_price <= self.stop_loss:
                return 'stop_loss'
            if current_price >= self.take_profit:
                return 'take_profit'
        elif self.action == 'SELL':
            if current_price >= self.stop_loss:
                return 'stop_loss'
            if current_price <= self.take_profit:
                return 'take_profit'
        return None

    def to_dict(self) -> dict:
        return {
            'trade_id': self.trade_id,
            'action': self.action,
            'entry_price': self.entry_price,
            'lot_size': self.lot_size,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'open_time': self.open_time.isoformat(),
            'unrealized_pnl': round(self.unrealized_pnl, 2),
        }


class RiskManager:
    """Portfolio-level risk management."""

    def __init__(self, config: Dict):
        self.max_open_positions = config.get('max_open_positions', 3)
        self.max_daily_loss = config.get('max_daily_loss', -500.0)
        self.max_daily_trades = config.get('max_daily_trades', 20)
        self.max_correlation_exposure = config.get('max_correlation_exposure', 2.0)
        self.account_balance = config.get('initial_balance', 10000.0)
        self.risk_per_trade = config.get('risk_per_trade', 0.02)

        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.last_reset_date = datetime.now().date()

    def reset_daily(self):
        today = datetime.now().date()
        if today != self.last_reset_date:
            self.daily_pnl = 0.0
            self.daily_trades = 0
            self.last_reset_date = today

    def can_trade(self, open_positions: List[Position]) -> Tuple[bool, str]:
        self.reset_daily()

        if len(open_positions) >= self.max_open_positions:
            return False, f'Max open positions ({self.max_open_positions}) reached'

        if self.daily_pnl <= self.max_daily_loss:
            return False, f'Daily loss limit (${self.max_daily_loss}) hit'

        if self.daily_trades >= self.max_daily_trades:
            return False, f'Max daily trades ({self.max_daily_trades}) reached'

        return True, 'OK'

    def calculate_position_size(self, entry_price: float, stop_loss_distance: float,
                                suggested_size: float) -> float:
        """Calculate safe position size based on risk parameters."""
        if stop_loss_distance <= 0:
            return 0.01

        risk_amount = self.account_balance * self.risk_per_trade
        pip_value = 0.01  # approximate for XAU/USD per 0.01 lot
        max_size_by_risk = risk_amount / (stop_loss_distance * 100 * pip_value)

        final_size = min(suggested_size, max_size_by_risk, 1.0)
        return max(0.01, round(final_size, 2))

    def update_balance(self, pnl: float):
        self.account_balance += pnl
        self.daily_pnl += pnl
        self.daily_trades += 1


class TradingEngine:
    """
    Main trading engine that connects the neural network to live market data.
    
    Workflow:
    1. Receive price ticks
    2. Feed to neural network for signal generation
    3. Apply risk management
    4. Execute trades (via broker adapter)
    5. Monitor positions
    6. Record results for online learning
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._default_config()

        # Core components
        self.network = GoldTradingNetwork(self.config.get('network_config'))
        self.risk_manager = RiskManager(self.config.get('risk_config', {}))

        # State
        self.open_positions: List[Position] = []
        self.closed_positions: List[Dict] = []
        self.trade_counter = 0
        self.tick_counter = 0
        self.is_running = False

        # Callbacks for broker integration
        self.on_signal: Optional[Callable] = None
        self.on_trade_open: Optional[Callable] = None
        self.on_trade_close: Optional[Callable] = None
        self.on_metrics_update: Optional[Callable] = None

        # Model persistence
        self.model_path = self.config.get('model_path', 'models/xau_usd_model.json')
        self.auto_save_interval = self.config.get('auto_save_interval', 100)

        logger.info("Trading Engine initialized")
        logger.info(f"Architecture:\n{json.dumps(self.network.describe_architecture(), indent=2, default=str)}")

    def _default_config(self) -> Dict:
        return {
            'network_config': None,  # use network defaults
            'risk_config': {
                'max_open_positions': 3,
                'max_daily_loss': -500.0,
                'max_daily_trades': 20,
                'initial_balance': 10000.0,
                'risk_per_trade': 0.02,
            },
            'model_path': 'models/xau_usd_model.json',
            'auto_save_interval': 100,
            'min_confidence': 0.4,
            'enable_auto_trade': True,
        }

    def process_tick(self, open_p: float, high: float, low: float,
                     close: float, volume: float = 0) -> Dict:
        """
        Process a single price tick. This is the main entry point.
        
        Args:
            open_p: Open price
            high: High price  
            low: Low price
            close: Close/current price
            volume: Volume (optional)
            
        Returns:
            dict with signal info and engine state
        """
        self.tick_counter += 1

        # Get neural network prediction
        signal = self.network.predict(open_p, high, low, close, volume)

        # Check existing positions for exit
        self._check_positions(close)

        # Process new signal
        trade_executed = None
        if signal['action'] != 'HOLD' and signal['confidence'] >= self.config.get('min_confidence', 0.4):
            can_trade, reason = self.risk_manager.can_trade(self.open_positions)

            if can_trade and self.config.get('enable_auto_trade', True):
                trade_executed = self._execute_signal(signal, close)

            if not can_trade:
                signal['blocked_reason'] = reason

        # Auto-save model periodically
        if self.tick_counter % self.auto_save_interval == 0:
            self._auto_save()

        # Build response
        result = {
            'tick': self.tick_counter,
            'price': close,
            'signal': signal,
            'trade_executed': trade_executed,
            'open_positions': [p.to_dict() for p in self.open_positions],
            'metrics': self.network.get_metrics(),
            'risk_state': {
                'account_balance': self.risk_manager.account_balance,
                'daily_pnl': self.risk_manager.daily_pnl,
                'daily_trades': self.risk_manager.daily_trades,
                'open_position_count': len(self.open_positions),
            },
        }

        if self.on_signal:
            self.on_signal(result)

        return result

    def _execute_signal(self, signal: Dict, current_price: float) -> Optional[Dict]:
        """Execute a trading signal."""
        action = signal['action']
        sl_dist = signal['stop_loss']
        tp_dist = signal['take_profit']

        if action == 'BUY':
            stop_loss = current_price - sl_dist
            take_profit = current_price + tp_dist
        elif action == 'SELL':
            stop_loss = current_price + sl_dist
            take_profit = current_price - tp_dist
        else:
            return None

        # Calculate position size with risk management
        lot_size = self.risk_manager.calculate_position_size(
            current_price, sl_dist, signal['position_size']
        )

        self.trade_counter += 1
        trade_id = f"XAU_{self.trade_counter:06d}"

        position = Position(
            trade_id=trade_id,
            action=action,
            entry_price=current_price,
            lot_size=lot_size,
            stop_loss=round(stop_loss, 2),
            take_profit=round(take_profit, 2),
        )

        self.open_positions.append(position)

        trade_info = {
            'trade_id': trade_id,
            'action': action,
            'entry_price': current_price,
            'lot_size': lot_size,
            'stop_loss': round(stop_loss, 2),
            'take_profit': round(take_profit, 2),
            'confidence': signal['confidence'],
            'timestamp': datetime.now().isoformat(),
        }

        logger.info(f"TRADE OPENED: {trade_info}")

        if self.on_trade_open:
            self.on_trade_open(trade_info)

        return trade_info

    def _check_positions(self, current_price: float):
        """Check all open positions for exit conditions."""
        positions_to_close = []

        for pos in self.open_positions:
            pos.update_pnl(current_price)
            exit_reason = pos.check_exit(current_price)
            if exit_reason:
                positions_to_close.append((pos, current_price, exit_reason))

        for pos, exit_price, reason in positions_to_close:
            self._close_position(pos, exit_price, reason)

    def _close_position(self, position: Position, exit_price: float, reason: str):
        """Close a position and record results."""
        if position.action == 'BUY':
            pnl = (exit_price - position.entry_price) * position.lot_size * 100
            pips = (exit_price - position.entry_price) * 10
        else:
            pnl = (position.entry_price - exit_price) * position.lot_size * 100
            pips = (position.entry_price - exit_price) * 10

        pnl = round(pnl, 2)
        pips = round(pips, 1)

        # Record for online learning
        trade_record = self.network.record_trade_result(
            position.entry_price, exit_price, position.action, pnl, pips
        )

        # Update risk manager
        self.risk_manager.update_balance(pnl)

        closed_trade = {
            **position.to_dict(),
            'exit_price': exit_price,
            'exit_reason': reason,
            'pnl': pnl,
            'pips': pips,
            'close_time': datetime.now().isoformat(),
        }

        self.closed_positions.append(closed_trade)
        self.open_positions.remove(position)

        logger.info(f"TRADE CLOSED [{reason}]: PnL=${pnl}, Pips={pips}")

        if self.on_trade_close:
            self.on_trade_close(closed_trade)

    def force_close_all(self, current_price: float):
        """Emergency close all positions."""
        for pos in list(self.open_positions):
            self._close_position(pos, current_price, 'force_close')

    def get_full_state(self) -> Dict:
        """Get complete engine state for dashboard/API."""
        return {
            'engine_state': {
                'is_running': self.is_running,
                'tick_counter': self.tick_counter,
                'trade_counter': self.trade_counter,
            },
            'open_positions': [p.to_dict() for p in self.open_positions],
            'closed_positions': self.closed_positions[-50:],
            'metrics': self.network.get_metrics(),
            'risk_state': {
                'account_balance': self.risk_manager.account_balance,
                'daily_pnl': self.risk_manager.daily_pnl,
                'daily_trades': self.risk_manager.daily_trades,
            },
            'architecture': self.network.describe_architecture(),
        }

    def _auto_save(self):
        try:
            self.network.save_model(self.model_path)
            logger.debug(f"Model auto-saved to {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to auto-save model: {e}")

    def load_model(self, filepath: Optional[str] = None):
        path = filepath or self.model_path
        if os.path.exists(path):
            self.network.load_model(path)
            logger.info(f"Model loaded from {path}")
        else:
            logger.warning(f"No model found at {path}")
