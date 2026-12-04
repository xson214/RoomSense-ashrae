# -*- coding: utf-8 -*-
"""Ket hop PMV ASHRAE v4 + MPC 30 phut voi thoi tiet NGOAI TROI.

Su dung model MPC 9 features: ac_mpc30m_full.pt + scaler_mpc30m_full.pkl.
Khong can train lai neu da co artifacts_v4/pmv va hai file MPC tren.

Chay de NHAP TAY:
  python ket_hop_pmv_mpc_ngoai_troi.py --pmv-dir artifacts_v4/pmv

Chay khong can nhap tay:
  python ket_hop_pmv_mpc_ngoai_troi.py --pmv-dir artifacts_v4/pmv \
    --room-temp 30 --room-humid 60 --outdoor-temp 35 --outdoor-humid 70 \
    --occupancy 2 --climate Aw --season Summer --cooling "Air Conditioned" \
    --met 1.2 --clo 0.5 --air-velocity 0.15 --hour 15 --json-only

Ket qua chi la MUC CAI THU NGHIEM, KHONG chung minh phong se dat muc tieu
sau 30 phut; khong tu dong gui lenh dieu hoa.
Chi load .joblib/.pkl tu nguon ban tin cay vi chung co the chay code khi doc.
"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


class PMVNet(nn.Module):
    """Dung kien truc PMV trong ac_pipeline_v4.py."""
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class InverseThermalMPCNet(nn.Module):
    """Kien truc tu predict_mpc_30m.py, mo rong len 9 dau vao."""
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return 24.0 + self.net(x)


PMV_NUM = [
    'Air temperature (C)', 'Relative humidity (%)', 'Clo', 'Met',
    'Air velocity (m/s)'
]
PMV_CAT = [
    'Koppen climate classification', 'Season',
    'Cooling startegy_building level'
]
MPC_COLS = [
    'room_temp_now', 'room_humid_now', 'desired_temp_30m',
    'delta_temp_30m', 'occupancy_now',
    'outdoor_temp_now', 'outdoor_humid_now', 'hour_sin', 'hour_cos'
]
MPC_HORIZON_MINUTES = 30
MPC_SETPOINT_RANGE_C = (18, 28)


def read_number(prompt, default, low, high):
    while True:
        text = input(f'{prompt} [{default}]: ').strip().replace(',', '.')
        try:
            val = float(text) if text else float(default)
            if math.isfinite(val) and low <= val <= high:
                return val
        except ValueError:
            pass
        print(f'Vui long nhap gia tri trong [{low}, {high}].')


def read_occupancy(default=2):
    while True:
        s = input(f'Muc hien dien (0-3, KHONG phai so nguoi) [{default}]: ').strip()
        if not s:
            return default
        if s in ('0', '1', '2', '3'):
            return int(s)
        print('Chi nhap 0, 1, 2 hoac 3.')


def choose(prompt, options, default):
    print('\n' + prompt)
    for i, val in enumerate(options, 1):
        note = ' (mac dinh)' if val == default else ''
        print(f'  {i}. {val}{note}')
    while True:
        s = input('Nhap so thu tu (Enter = mac dinh): ').strip()
        if not s:
            return default
        if s.isdigit() and 1 <= int(s) <= len(options):
            return options[int(s) - 1]
        if s in options:
            return s
        print('Lua chon khong hop le.')


def current_hour_vietnam():
    # Khong phu thuoc timezone cua may tinh/server. Viet Nam la UTC+7.
    now = datetime.now(timezone(timedelta(hours=7)))
    return now.hour + now.minute / 60.0


def load_pmv(pmv_dir):
    pmv_dir = Path(pmv_dir)
    meta = json.loads((pmv_dir / 'metadata.json').read_text(encoding='utf-8'))
    preprocessor = joblib.load(pmv_dir / 'preprocessor.joblib')
    ck = torch.load(pmv_dir / 'pmv_model.pt', map_location='cpu', weights_only=True)
    net = PMVNet(int(ck['input_dim']))
    net.load_state_dict(ck['state_dict'])
    net.eval()
    return meta, preprocessor, net


def get_pmv_target(pmv_data, cfg):
    meta, pre, net = pmv_data
    mapped = {
        'Koppen climate classification': cfg['climate'],
        'Season': cfg['season'],
        'Cooling startegy_building level': cfg['cooling_strategy'],
        'Relative humidity (%)': cfg['room_humid'],
        'Clo': cfg['clo'],
        'Met': cfg['met'],
        'Air velocity (m/s)': cfg['air_velocity'],
    }
    for key in PMV_CAT:
        allowed = meta['categories'][key]
        if mapped[key] not in allowed:
            raise ValueError(f'PMV khong ho tro {key}={mapped[key]!r}; cac gia tri: {allowed}')
    for key in PMV_NUM[1:]:
        low, high = meta['numeric_support'][key]
        if not (float(low) <= mapped[key] <= float(high)):
            raise ValueError(f'PMV: {key}={mapped[key]} nam ngoai pham vi [{low}, {high}]')

    group = f"{cfg['climate']}||{cfg['cooling_strategy']}"
    if group not in meta['climate_building_support']:
        raise ValueError(f'PMV khong co du lieu cho nhom {group}')
    group_low, group_high, count = meta['climate_building_support'][group]
    limit_low, limit_high = meta.get('air_temp_range_limit_c', [18, 32])
    lower = max(float(limit_low), math.ceil(float(group_low) * 2) / 2)
    upper = min(float(limit_high), math.floor(float(group_high) * 2) / 2)
    if upper < lower:
        raise ValueError('Khong co khoang nhiet do PMV duoc ho tro.')

    candidates = np.arange(lower, upper + 1e-6, 0.5)
    frame = pd.DataFrame([{**mapped, 'Air temperature (C)': float(t)} for t in candidates])
    inp = torch.as_tensor(np.asarray(pre.transform(frame[PMV_NUM + PMV_CAT]), dtype=np.float32))
    with torch.no_grad():
        pmvs = net(inp).cpu().numpy().reshape(-1)
    ix = int(np.argmin(np.abs(pmvs)))
    neutral = [float(t) for t, p in zip(candidates, pmvs) if abs(float(p)) <= 0.5]
    return {
        'target_room_temperature_c': float(candidates[ix]),
        'predicted_pmv': round(float(pmvs[ix]), 3),
        'neutral_range_c': [min(neutral), max(neutral)] if neutral else None,
        'at_search_boundary': ix == 0 or ix == len(candidates) - 1,
        'neutral_target_found': bool(neutral),
        'pmv_group_training_rows': int(count),
    }


def load_mpc(model_file, scaler_file):
    data = joblib.load(scaler_file)
    if not isinstance(data, dict) or 'scaler' not in data or 'feature_cols' not in data:
        raise ValueError('File scaler MPC phai co scaler va feature_cols.')
    columns = list(data['feature_cols'])
    if columns != MPC_COLS:
        raise ValueError(
            f'MPC full co thu tu dau vao khac mong doi.\n'
            f'Mong doi: {MPC_COLS}\nTim thay: {columns}'
        )
    scaler = data['scaler']
    if int(scaler.n_features_in_) != len(MPC_COLS):
        raise ValueError('So cot scaler MPC khong khop 9 dau vao.')
    net = InverseThermalMPCNet(len(MPC_COLS))
    weights = torch.load(model_file, map_location='cpu', weights_only=True)
    net.load_state_dict(weights)
    net.eval()
    return scaler, net


def get_mpc_setpoint(mpc_data, cfg, target):
    scaler, net = mpc_data
    delta = float(target) - cfg['room_temp']
    angle = 2 * math.pi * cfg['hour'] / 24.0
    features = {
        'room_temp_now': cfg['room_temp'],
        'room_humid_now': cfg['room_humid'],
        'desired_temp_30m': target,
        'delta_temp_30m': delta,
        'occupancy_now': cfg['occupancy_level'],
        'outdoor_temp_now': cfg['outdoor_temp'],
        'outdoor_humid_now': cfg['outdoor_humid'],
        'hour_sin': math.sin(angle),
        'hour_cos': math.cos(angle),
    }
    # Thu tu cot PHẢI khop scaler huan luyen; khong duoc chen thu tu tuy y.
    raw = np.asarray([[features[key] for key in MPC_COLS]], dtype=np.float32)
    norm = scaler.transform(raw)
    with torch.no_grad():
        predicted = float(net(torch.tensor(norm, dtype=torch.float32)).item())
    if not math.isfinite(predicted):
        raise ValueError('MPC tra ve gia tri khong hop le.')
    # Giu heuristic cua predict_mpc_30m.py: khi muon lam lanh tren 0.5C,
    # khong de muc cai cao hon muc tieu; day khong phai chung minh vat ly.
    adjusted = min(predicted, float(target)) if delta < -0.5 else predicted
    setpoint = int(np.clip(np.rint(adjusted), *MPC_SETPOINT_RANGE_C))
    outliers = [
        {'feature': name, 'standard_deviations': round(float(abs(z)), 2)}
        for name, z in zip(MPC_COLS, np.asarray(norm).reshape(-1))
        if abs(float(z)) > 3.0
    ]
    return {
        'experimental_ac_setpoint_c': setpoint,
        'raw_mpc_prediction_c': round(predicted, 2),
        'constrained_prediction_c': round(adjusted, 2),
        'outside_training_distribution': bool(outliers),
        'out_of_distribution_features': outliers,
    }


def mpc_status(pmv_info, mpc_info):
    if mpc_info['outside_training_distribution']:
        return 'experimental_outside_training_distribution'
    if pmv_info['at_search_boundary'] or not pmv_info['neutral_target_found']:
        return 'experimental_pmv_target_limited'
    return 'experimental_unvalidated'


def run(cfg, pmv_dir, mpc_model, mpc_scaler):
    numeric_ranges = {
        'room_temp': (10, 45), 'room_humid': (0, 100),
        'outdoor_temp': (-15, 55), 'outdoor_humid': (0, 100),
        'met': (0.5, 3), 'clo': (0.05, 3), 'air_velocity': (0, 3),
        'hour': (0, 23.999999),
    }
    for key, (lo, hi) in numeric_ranges.items():
        value = float(cfg[key])
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'{key} phai nam trong [{lo}, {hi}].')
    if cfg['occupancy_level'] not in (0, 1, 2, 3):
        raise ValueError('occupancy_level phai la ma nguyen 0..3.')

    pmv_info = get_pmv_target(load_pmv(pmv_dir), cfg)
    mpc_info = get_mpc_setpoint(load_mpc(mpc_model, mpc_scaler), cfg, pmv_info['target_room_temperature_c'])
    return {
        'target_room_temperature_c': pmv_info['target_room_temperature_c'],
        'predicted_pmv': pmv_info['predicted_pmv'],
        'experimental_ac_setpoint_c': mpc_info['experimental_ac_setpoint_c'],
        'forecast_horizon_minutes': MPC_HORIZON_MINUTES,
        'allowed_setpoint_range_c': list(MPC_SETPOINT_RANGE_C),
        'status': mpc_status(pmv_info, mpc_info),
        'automatic_ir_control_allowed': False,
        'notice': (
            'MPC tra ve mot muc cai thu nghiem, chua duoc kiem chung se dua phong '
            've nhiet do PMV trong 30 phut. Du bao ngoai pham vi train co the sai lon.'
        ),
        'diagnostics': {
            'pmv': pmv_info,
            'mpc': mpc_info,
            'outdoor_temp_c': cfg['outdoor_temp'],
            'outdoor_humid_pct': cfg['outdoor_humid'],
            'local_hour_vietnam': round(cfg['hour'], 4),
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description='PMV ASHRAE -> muc tieu -> MPC 30 phut day du thoi tiet ngoai troi'
    )
    parser.add_argument('--pmv-dir', default='artifacts_v4/pmv')
    parser.add_argument('--mpc-model', default='ac_mpc30m_full.pt')
    parser.add_argument('--mpc-scaler', default='scaler_mpc30m_full.pkl')
    parser.add_argument('--output', default=None)
    parser.add_argument('--json-only', action='store_true')
    parser.add_argument('--room-temp', type=float)
    parser.add_argument('--room-humid', type=float)
    parser.add_argument('--outdoor-temp', type=float)
    parser.add_argument('--outdoor-humid', type=float)
    parser.add_argument('--occupancy', type=int)
    parser.add_argument('--climate', default='Aw')
    parser.add_argument('--season', default='Summer')
    parser.add_argument('--cooling', default='Air Conditioned')
    parser.add_argument('--met', type=float, default=1.2)
    parser.add_argument('--clo', type=float, default=0.5)
    parser.add_argument('--air-velocity', type=float, default=0.15)
    parser.add_argument('--hour', type=float, default=None,
                        help='Gio dia phuong VN (VD 14.5=14:30). Mac dinh lay gio hien tai UTC+7.')
    args = parser.parse_args()

    hour = current_hour_vietnam() if args.hour is None else args.hour
    if any(x is None for x in [args.room_temp, args.room_humid, args.outdoor_temp,
                               args.outdoor_humid, args.occupancy]):
        print('=== PMV ASHRAE + MPC 30 PHUT (CO THOI TIET NGOAI TROI) ===')
        print('Nhap thong so mot lan. Nhiet do mong muon duoc PMV tu dong tinh.')
        cfg = {
            'room_temp': read_number('Nhiet do PHONG hien tai (C)', 30.0, 10, 45),
            'room_humid': read_number('Do am PHONG (%)', 60.0, 0, 100),
            'outdoor_temp': read_number('Nhiet do NGOAI TROI (C)', 35.0, -15, 55),
            'outdoor_humid': read_number('Do am NGOAI TROI (%)', 70.0, 0, 100),
            'occupancy_level': read_occupancy(2),
            'climate': choose('Khi hau Koppen', ['Aw', 'Cfa', 'Cwa'], 'Aw'),
            'season': choose('Mua', ['Autumn', 'Spring', 'Summer', 'Winter'], 'Summer'),
            'cooling_strategy': choose('Kieu lam mat', ['Air Conditioned', 'Mixed Mode', 'Naturally Ventilated'], 'Air Conditioned'),
            'air_velocity': read_number('Toc do gio trong phong (m/s)', 0.15, 0, 3),
            'met': read_number('Met - hoat dong', 1.2, .5, 3),
            'clo': read_number('Clo - trang phuc', 0.5, .05, 3),
            'hour': hour,
        }
    else:
        cfg = {
            'room_temp': args.room_temp,
            'room_humid': args.room_humid,
            'outdoor_temp': args.outdoor_temp,
            'outdoor_humid': args.outdoor_humid,
            'occupancy_level': args.occupancy,
            'climate': args.climate,
            'season': args.season,
            'cooling_strategy': args.cooling,
            'met': args.met,
            'clo': args.clo,
            'air_velocity': args.air_velocity,
            'hour': hour,
        }
    try:
        result = run(cfg, args.pmv_dir, args.mpc_model, args.mpc_scaler)
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
        return

    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.json_only:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print('\n=== KET QUA KET HOP PMV + MPC ===')
        print(f"Nhiet do phong muc tieu PMV: {result['target_room_temperature_c']:.1f} C")
        print(f"PMV du doan: {result['predicted_pmv']:+.3f}")
        print(f"Mot muc cai dieu hoa THU NGHIEM: {result['experimental_ac_setpoint_c']} C")
        
        if args.output:
            print('Da luu JSON:', args.output)


if __name__ == '__main__':
    main()
