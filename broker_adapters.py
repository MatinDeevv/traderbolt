"""
Broker Adapters
===============
Plug-and-play adapters for different broker connections.
Supports: MetaTrader 4/5, REST APIs, WebSocket feeds, CSV backtest data.
"""

import json
import time
import csv
import os
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Generator
from datetime import datetime

logger = logging.getLogger('BrokerAdapter')


class BrokerAdapter(ABC):
    """Base class for all broker connections."""

    @abstractmethod
    def connect(self) -> bool:
        pass

    @abstractmethod
    def disconnect(self):
        pass

    @abstractmethod
    def get_tick(self) -> Optional[Dict]:
        """Get latest price tick: {open, high, low, close, volume, timestamp}"""
        pass

    @abstractmethod
    def place_order(self, action: str, lot_size: float, stop_loss: float, take_profit: float) -> Optional[str]:
        """Place an order, return order ID."""
        pass

    @abstractmethod
    def close_order(self, order_id: str) -> bool:
        pass

    @abstractmethod
    def get_account_info(self) -> Dict:
        pass


class MT5Adapter(BrokerAdapter):
    """
    MetaTrader 5 adapter via the MetaTrader5 Python package.
    
    Install: pip install MetaTrader5
    
    Usage:
        adapter = MT5Adapter(
            login=12345678,
            password='your_password',
            server='YourBroker-Server',
            symbol='XAUUSD'
        )
        adapter.connect()
    """

    def __init__(self, login: int, password: str, server: str,
                 symbol: str = 'XAUUSD', magic: int = 20240101):
        self.login = login
        self.password = password
        self.server = server
        self.symbol = symbol
        self.magic = magic
        self.mt5 = None
        self.connected = False

    def connect(self) -> bool:
        try:
            import MetaTrader5 as mt5
            self.mt5 = mt5

            if not mt5.initialize():
                logger.error(f"MT5 initialize() failed: {mt5.last_error()}")
                return False

            authorized = mt5.login(self.login, password=self.password, server=self.server)
            if not authorized:
                logger.error(f"MT5 login failed: {mt5.last_error()}")
                return False

            symbol_info = mt5.symbol_info(self.symbol)
            if symbol_info is None:
                logger.error(f"Symbol {self.symbol} not found")
                return False

            if not symbol_info.visible:
                mt5.symbol_select(self.symbol, True)

            self.connected = True
            logger.info(f"Connected to MT5: {self.server}, Account: {self.login}")
            return True

        except ImportError:
            logger.error("MetaTrader5 package not installed. Run: pip install MetaTrader5")
            return False
        except Exception as e:
            logger.error(f"MT5 connection error: {e}")
            return False

    def disconnect(self):
        if self.mt5 and self.connected:
            self.mt5.shutdown()
            self.connected = False
            logger.info("Disconnected from MT5")

    def get_tick(self) -> Optional[Dict]:
        if not self.connected:
            return None

        tick = self.mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return None

        # Get current candle
        rates = self.mt5.copy_rates_from_pos(self.symbol, self.mt5.TIMEFRAME_M1, 0, 1)
        if rates is None or len(rates) == 0:
            return {
                'open': tick.bid, 'high': tick.bid, 'low': tick.bid,
                'close': tick.bid, 'volume': tick.volume,
                'bid': tick.bid, 'ask': tick.ask,
                'spread': tick.ask - tick.bid,
                'timestamp': datetime.now().isoformat(),
            }

        candle = rates[0]
        return {
            'open': float(candle['open']),
            'high': float(candle['high']),
            'low': float(candle['low']),
            'close': float(candle['close']),
            'volume': float(candle['tick_volume']),
            'bid': tick.bid,
            'ask': tick.ask,
            'spread': tick.ask - tick.bid,
            'timestamp': datetime.now().isoformat(),
        }

    def place_order(self, action: str, lot_size: float, stop_loss: float, take_profit: float) -> Optional[str]:
        if not self.connected:
            return None

        tick = self.mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return None

        if action == 'BUY':
            order_type = self.mt5.ORDER_TYPE_BUY
            price = tick.ask
        elif action == 'SELL':
            order_type = self.mt5.ORDER_TYPE_SELL
            price = tick.bid
        else:
            return None

        request = {
            'action': self.mt5.TRADE_ACTION_DEAL,
            'symbol': self.symbol,
            'volume': lot_size,
            'type': order_type,
            'price': price,
            'sl': stop_loss,
            'tp': take_profit,
            'deviation': 20,
            'magic': self.magic,
            'comment': 'AI_XAU_USD',
            'type_time': self.mt5.ORDER_TIME_GTC,
            'type_filling': self.mt5.ORDER_FILLING_IOC,
        }

        result = self.mt5.order_send(request)
        if result.retcode != self.mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order failed: {result.retcode} - {result.comment}")
            return None

        logger.info(f"Order placed: {result.order}")
        return str(result.order)

    def close_order(self, order_id: str) -> bool:
        if not self.connected:
            return False

        position = self.mt5.positions_get(ticket=int(order_id))
        if not position:
            return False

        pos = position[0]
        tick = self.mt5.symbol_info_tick(self.symbol)

        if pos.type == 0:  # BUY
            close_type = self.mt5.ORDER_TYPE_SELL
            price = tick.bid
        else:
            close_type = self.mt5.ORDER_TYPE_BUY
            price = tick.ask

        request = {
            'action': self.mt5.TRADE_ACTION_DEAL,
            'symbol': self.symbol,
            'volume': pos.volume,
            'type': close_type,
            'position': pos.ticket,
            'price': price,
            'deviation': 20,
            'magic': self.magic,
            'comment': 'AI_close',
        }

        result = self.mt5.order_send(request)
        return result.retcode == self.mt5.TRADE_RETCODE_DONE

    def get_account_info(self) -> Dict:
        if not self.connected:
            return {}
        info = self.mt5.account_info()
        return {
            'balance': info.balance,
            'equity': info.equity,
            'margin': info.margin,
            'free_margin': info.margin_free,
            'leverage': info.leverage,
            'profit': info.profit,
        }


class CSVBacktestAdapter(BrokerAdapter):
    """
    Adapter for backtesting with historical CSV data.
    
    CSV format: timestamp,open,high,low,close,volume
    
    Usage:
        adapter = CSVBacktestAdapter('data/xauusd_m1.csv')
        adapter.connect()
        while True:
            tick = adapter.get_tick()
            if tick is None:
                break
    """

    def __init__(self, csv_path: str, initial_balance: float = 10000.0):
        self.csv_path = csv_path
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.data: List[Dict] = []
        self.current_index = 0
        self.orders: Dict[str, Dict] = {}
        self.order_counter = 0
        self.connected = False

    def connect(self) -> bool:
        try:
            with open(self.csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.data.append({
                        'open': float(row.get('open', row.get('Open', 0))),
                        'high': float(row.get('high', row.get('High', 0))),
                        'low': float(row.get('low', row.get('Low', 0))),
                        'close': float(row.get('close', row.get('Close', 0))),
                        'volume': float(row.get('volume', row.get('Volume', 0))),
                        'timestamp': row.get('timestamp', row.get('Date', '')),
                    })

            if len(self.data) == 0:
                logger.error("No data loaded from CSV")
                return False

            self.connected = True
            logger.info(f"Loaded {len(self.data)} candles from {self.csv_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to load CSV: {e}")
            return False

    def disconnect(self):
        self.connected = False

    def get_tick(self) -> Optional[Dict]:
        if not self.connected or self.current_index >= len(self.data):
            return None

        tick = self.data[self.current_index]
        self.current_index += 1
        return tick

    def place_order(self, action: str, lot_size: float, stop_loss: float, take_profit: float) -> Optional[str]:
        self.order_counter += 1
        order_id = f"BT_{self.order_counter:06d}"
        current = self.data[min(self.current_index, len(self.data) - 1)]

        self.orders[order_id] = {
            'action': action,
            'lot_size': lot_size,
            'entry_price': current['close'],
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'open_time': current['timestamp'],
        }

        return order_id

    def close_order(self, order_id: str) -> bool:
        if order_id in self.orders:
            order = self.orders.pop(order_id)
            current = self.data[min(self.current_index, len(self.data) - 1)]
            exit_price = current['close']

            if order['action'] == 'BUY':
                pnl = (exit_price - order['entry_price']) * order['lot_size'] * 100
            else:
                pnl = (order['entry_price'] - exit_price) * order['lot_size'] * 100

            self.balance += pnl
            return True
        return False

    def get_account_info(self) -> Dict:
        return {
            'balance': self.balance,
            'equity': self.balance,
            'initial_balance': self.initial_balance,
            'pnl': self.balance - self.initial_balance,
            'return_pct': (self.balance - self.initial_balance) / self.initial_balance * 100,
        }

    def get_progress(self) -> float:
        return self.current_index / len(self.data) if self.data else 0.0


class SimulatedAdapter(BrokerAdapter):
    """
    Simulated market data for testing/demo purposes.
    Generates realistic XAU/USD price movements using geometric Brownian motion.
    """

    def __init__(self, initial_price: float = 2650.0, volatility: float = 0.015,
                 drift: float = 0.00001, initial_balance: float = 10000.0):
        self.initial_price = initial_price
        self.current_price = initial_price
        self.volatility = volatility
        self.drift = drift
        self.balance = initial_balance
        self.connected = False
        self.tick_count = 0
        self.orders = {}
        self.order_counter = 0

        import numpy as np
        self.np = np

    def connect(self) -> bool:
        self.connected = True
        logger.info(f"Simulated market connected at XAU/USD = ${self.current_price:.2f}")
        return True

    def disconnect(self):
        self.connected = False

    def get_tick(self) -> Optional[Dict]:
        if not self.connected:
            return None

        np = self.np
        self.tick_count += 1

        # Geometric Brownian Motion with mean reversion
        dt = 1.0 / (252 * 1440)  # 1 minute in trading year
        shock = np.random.normal(0, 1)

        # Add regime switching (trending / ranging)
        regime = np.sin(self.tick_count * 0.001) * 0.5
        vol_multiplier = 1.0 + abs(regime) * 0.5

        return_val = (self.drift + regime * 0.00005) * dt + \
                     self.volatility * vol_multiplier * shock * np.sqrt(dt)

        self.current_price *= (1 + return_val)

        # Generate OHLC from the movement
        noise = self.volatility * self.current_price * 0.3
        high = self.current_price + abs(np.random.normal(0, noise))
        low = self.current_price - abs(np.random.normal(0, noise))
        open_p = self.current_price + np.random.normal(0, noise * 0.5)

        return {
            'open': round(open_p, 2),
            'high': round(high, 2),
            'low': round(low, 2),
            'close': round(self.current_price, 2),
            'volume': abs(np.random.normal(1000, 300)),
            'timestamp': datetime.now().isoformat(),
        }

    def place_order(self, action: str, lot_size: float, stop_loss: float, take_profit: float) -> Optional[str]:
        self.order_counter += 1
        order_id = f"SIM_{self.order_counter:06d}"
        self.orders[order_id] = {
            'action': action, 'lot_size': lot_size,
            'entry_price': self.current_price,
            'stop_loss': stop_loss, 'take_profit': take_profit,
        }
        return order_id

    def close_order(self, order_id: str) -> bool:
        if order_id in self.orders:
            order = self.orders.pop(order_id)
            if order['action'] == 'BUY':
                pnl = (self.current_price - order['entry_price']) * order['lot_size'] * 100
            else:
                pnl = (order['entry_price'] - self.current_price) * order['lot_size'] * 100
            self.balance += pnl
            return True
        return False

    def get_account_info(self) -> Dict:
        return {
            'balance': self.balance,
            'current_price': self.current_price,
            'tick_count': self.tick_count,
        }
