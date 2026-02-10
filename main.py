#!/usr/bin/env python3
"""
XAU/USD AI Trading System — Main Runner
========================================

Usage:
    python main.py --mode sim --ticks 5000
    python main.py --mode backtest --csv data/xauusd_m1.csv
    python main.py --mode live --mt5-login 12345678 --mt5-password "pass" --mt5-server "Broker"
"""

import argparse
import json
import time
import sys
import os
import signal
import logging
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.trading_engine import TradingEngine
from core.broker_adapters import SimulatedAdapter, CSVBacktestAdapter, MT5Adapter

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger('Main')


def print_banner():
    print("""
╔═══════════════════════════════════════════════════════════════╗
║       XAU/USD AI Neural Trading System v1.0                   ║
║       Open Architecture • Real-Time Learning                  ║
╚═══════════════════════════════════════════════════════════════╝
    """)


def run_simulation(engine, adapter, num_ticks):
    logger.info(f"Starting simulation for {num_ticks} ticks...")
    for i in range(num_ticks):
        tick = adapter.get_tick()
        if tick is None:
            break
        result = engine.process_tick(tick['open'], tick['high'], tick['low'], tick['close'], tick['volume'])
        if i % 100 == 0 and i > 0:
            m = result['metrics']
            r = result['risk_state']
            print(f"  Tick {i:,} | ${tick['close']:.2f} | {result['signal']['action']} "
                  f"({result['signal']['confidence']:.0%}) | Bal: ${r['account_balance']:.2f} | "
                  f"Trades: {m['total_trades']} Win: {m['win_rate']:.0%}")
    print_final_report(engine)


def run_backtest(engine, adapter):
    logger.info("Starting backtest...")
    tick_count = 0
    while True:
        tick = adapter.get_tick()
        if tick is None:
            break
        engine.process_tick(tick['open'], tick['high'], tick['low'], tick['close'], tick['volume'])
        tick_count += 1
        if tick_count % 500 == 0:
            m = engine.network.get_metrics()
            print(f"  {adapter.get_progress():.0%} | Trades: {m['total_trades']} | Win: {m['win_rate']:.0%}")
    print_final_report(engine)


def run_live(engine, adapter):
    logger.info("Starting LIVE trading — Ctrl+C to stop")
    running = True
    def stop(s, f):
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, stop)

    while running:
        tick = adapter.get_tick()
        if tick is None:
            time.sleep(0.5)
            continue
        result = engine.process_tick(tick['open'], tick['high'], tick['low'], tick['close'], tick['volume'])
        if result['signal']['action'] != 'HOLD':
            logger.info(f"Signal: {result['signal']['action']} conf={result['signal']['confidence']:.0%} @ ${tick['close']:.2f}")
        time.sleep(1)

    tick = adapter.get_tick()
    if tick:
        engine.force_close_all(tick['close'])
    adapter.disconnect()
    print_final_report(engine)


def print_final_report(engine):
    state = engine.get_full_state()
    m = state['metrics']
    print("\n" + "=" * 55)
    print("         FINAL PERFORMANCE REPORT")
    print("=" * 55)
    print(f"  Ticks:         {state['engine_state']['tick_counter']:,}")
    print(f"  Trades:        {m['total_trades']}")
    print(f"  Win Rate:      {m['win_rate']:.1%}")
    print(f"  Total PnL:     ${engine.network.total_pnl:.2f}")
    print(f"  Sharpe:        {m['sharpe_ratio']:.2f}")
    print(f"  Profit Factor: {m['profit_factor']:.2f}")
    print(f"  Max Drawdown:  {m['max_drawdown']:.1%}")
    print(f"  Balance:       ${state['risk_state']['account_balance']:.2f}")
    arch = state['architecture']
    total_params = sum(n.get('total_params', 0) for n in arch.values())
    print(f"  Parameters:    {total_params:,}")
    print("=" * 55)

    os.makedirs('models', exist_ok=True)
    engine.network.save_model('models/xau_usd_final.json')
    os.makedirs('reports', exist_ok=True)
    rpath = f"reports/report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(rpath, 'w') as f:
        json.dump({'metrics': m, 'trades': state['closed_positions'], 'architecture': arch}, f, indent=2, default=str)
    print(f"  Model: models/xau_usd_final.json")
    print(f"  Report: {rpath}")


def main():
    parser = argparse.ArgumentParser(description='XAU/USD AI Trading System')
    parser.add_argument('--mode', choices=['sim', 'backtest', 'live'], default='sim')
    parser.add_argument('--ticks', type=int, default=5000)
    parser.add_argument('--csv', type=str)
    parser.add_argument('--mt5-login', type=int)
    parser.add_argument('--mt5-password', type=str)
    parser.add_argument('--mt5-server', type=str)
    parser.add_argument('--balance', type=float, default=10000.0)
    parser.add_argument('--model', type=str)
    args = parser.parse_args()

    print_banner()

    config = {
        'risk_config': {
            'max_open_positions': 3,
            'max_daily_loss': -500.0,
            'max_daily_trades': 20,
            'initial_balance': args.balance,
            'risk_per_trade': 0.02,
        },
        'model_path': 'models/xau_usd_model.json',
        'min_confidence': 0.4,
        'enable_auto_trade': True,
    }

    engine = TradingEngine(config)
    if args.model and os.path.exists(args.model):
        engine.load_model(args.model)

    if args.mode == 'sim':
        adapter = SimulatedAdapter(initial_price=2650.0, initial_balance=args.balance)
        adapter.connect()
        run_simulation(engine, adapter, args.ticks)
    elif args.mode == 'backtest':
        if not args.csv:
            print("ERROR: --csv required for backtest mode")
            sys.exit(1)
        adapter = CSVBacktestAdapter(args.csv, initial_balance=args.balance)
        if not adapter.connect():
            sys.exit(1)
        run_backtest(engine, adapter)
    elif args.mode == 'live':
        if not all([args.mt5_login, args.mt5_password, args.mt5_server]):
            print("ERROR: --mt5-login, --mt5-password, --mt5-server required for live mode")
            sys.exit(1)
        adapter = MT5Adapter(args.mt5_login, args.mt5_password, args.mt5_server)
        if not adapter.connect():
            sys.exit(1)
        run_live(engine, adapter)


if __name__ == '__main__':
    main()
