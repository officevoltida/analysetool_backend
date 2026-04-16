"""
FastAPI backend for VoltidaAnalysis.
Run with:  uvicorn main:app --reload --port 8000
Then expose via ngrok:  ngrok http 8000
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import json
import tempfile
import os
import traceback
import pandas as pd
import numpy as np

from analysis import VoltidaAnalysis

app = FastAPI(title="Voltida Analysis API")

import os

allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# KEY MAPPING: Backend internal mode names → Frontend keys
# ============================================================
# analysis.py uses internal mode names that differ from what
# the frontend expects. This mapping normalizes them.
# IMPORTANT: Every key that analysis.py stores in results_dict,
# results_overview, energy_movement_totals, or energy_movement_max
# MUST appear here — otherwise the frontend won't find the data.
MODE_KEY_MAP = {
    # mode_no_battery  →  mode = "Ist_Zustand"
    "Ist_Zustand": "Keine Batterie",
    # mode_only_cons  →  mode = "Nur Verbrauch"
    "Nur Verbrauch": "Keine Batterie",
    # mode_only_prod  →  mode = "Nur Erzeugung (PV)"
    "Nur Erzeugung (PV)": "Keine Batterie",
    # mode_battery_selfconsumption  →  mode = "Eigenverbrauchsoptimierung"
    "Eigenverbrauchsoptimierung": "Batterie mit Eigenverbrauchsoptimierung",
    # energy_movement_totals key written by selfconsumption
    "Batterie Eigenverbrauchsoptimierung": "Batterie mit Eigenverbrauchsoptimierung",
    # energy_movement_totals key for EV battery charging
    "EV-battery": "Batterie mit Eigenverbrauchsoptimierung",
    # mode_battery_charge_management_thomas  →  mode = "Feed_shifting"
    "Feed_shifting": "Batterie mit Lademanagement",
    # energy_movement_totals key written by charge management
    "Batterie Feed-Shifting": "Batterie mit Lademanagement",
    # mode_battery_charge_management_only_prod  →  mode = "Only_Production_Feed_Shifting"
    "Only_Production_Feed_Shifting": "Batterie mit Lademanagement",
    # mode_battery_peak_shaving  →  mode = "mode_battery_peak_shaving"
    "mode_battery_peak_shaving": "Batterie mit Peak Shaving",
    # energy_movement_totals key written by peak shaving
    "Peak Shaving": "Batterie mit Peak Shaving",
    # mode_battery_arbitrage  →  mode = "mode_battery_arbitrage"
    "mode_battery_arbitrage": "Batterie mit Lademanagement",
    # EV sub-results (append suffixes)
    "mode_charge_ev_from_battery_current_version": "Batterie mit Eigenverbrauchsoptimierung",
    "mode_charge_ev_from_battery_load_shift": "Batterie mit Eigenverbrauchsoptimierung",
    "mode_charge_ev_from_battery_load_battery": "Batterie mit Eigenverbrauchsoptimierung",
}


def normalize_mode_key(key: str) -> str:
    """Map backend internal mode name to frontend-expected name."""
    return MODE_KEY_MAP.get(key, key)


def normalize_energy_totals(totals: dict) -> dict:
    """
    Standardize energy_movement_totals keys to match frontend expectations.
    Backend uses German names like 'Restbezug vom Netz', frontend expects 'Netzbezug'.
    Also adds computed totals (Gesamtverbrauch, PV-Erzeugung) if missing.
    """
    KEY_MAP = {
        # Ist_Zustand / mode_only_cons / mode_only_prod / peak_shaving keys
        "Restbezug vom Netz": "Netzbezug",
        "Überschusseinspeißung aus PV": "Überschusseinspeisung",
        "Überschusseinspeisung aus PV": "Überschusseinspeisung",
        "Direktverbrauch aus PV": "Eigenverbrauch",
        # Selfconsumption keys
        "Verbrauch aus der Batterie": "Batterieentladung",
        "Batterie laden mit PV": "Batterieladung",
        "Batterie laden aus dem Netz": "Batterieladung Netz",
        # Peak shaving additional keys
        "Batterie laden aus Netz": "Batterieladung Netz",
        "Batterie laden aus PV": "Batterieladung",
        "Batterie Entladung": "Batterieentladung",
        # Feed-shifting / charge management keys (kwh_* prefix)
        "kwh_grid_import_total": "Netzbezug",
        "kwh_grid_export_total": "Überschusseinspeisung",
        "kwh_grid_to_load": "Netzbezug Last",
        "kwh_grid_to_battery_cheap_charge": "Batterieladung Netz",
        "kwh_pv_to_load": "Eigenverbrauch PV",
        "kwh_pv_to_battery": "Batterieladung",
        "kwh_pv_to_grid": "Überschusseinspeisung PV",
        "kwh_battery_to_load": "Batterieentladung",
        "kwh_battery_to_grid_high_discharge": "Batterieentladung Netz",
    }

    normalized = {}
    for k, v in totals.items():
        new_key = KEY_MAP.get(k, k)
        # If the normalized key already exists, prefer existing (avoid overwrite)
        if new_key not in normalized:
            normalized[new_key] = v

    def parse_kwh(s):
        if not s:
            return 0.0
        try:
            return float(str(s).replace(" kWh", "").replace(",", ".").strip())
        except (ValueError, AttributeError):
            return 0.0

    netzbezug = parse_kwh(normalized.get("Netzbezug", "0 kWh"))
    eigenverbrauch = parse_kwh(normalized.get("Eigenverbrauch", "0 kWh"))
    einspeisung = parse_kwh(normalized.get("Überschusseinspeisung", "0 kWh"))
    batterie_entladung = parse_kwh(normalized.get("Batterieentladung", "0 kWh"))

    # Gesamtverbrauch = Netzbezug + Eigenverbrauch + Batterieentladung
    if "Gesamtverbrauch" not in normalized:
        gesamt = netzbezug + eigenverbrauch + batterie_entladung
        normalized["Gesamtverbrauch"] = f"{gesamt:.0f} kWh"

    # PV-Erzeugung = Eigenverbrauch + Einspeisung + Batterieladung aus PV
    batterie_laden_pv = parse_kwh(normalized.get("Batterieladung", "0 kWh"))
    if "PV-Erzeugung" not in normalized:
        pv = eigenverbrauch + einspeisung + batterie_laden_pv
        if pv > 0:
            normalized["PV-Erzeugung"] = f"{pv:.0f} kWh"

    return normalized


@app.get("/health")
def health():
    return {"status": "ok"}


def build_monthly_energy(analysis, mode_key):
    """
    Extract monthly energy flows (kWh) from results_dict for a given mode.
    Returns list of 12 dicts with keys the frontend expects.
    """
    MONTH_LABELS = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun",
                    "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]

    if mode_key not in analysis.results_dict:
        return []

    rd = analysis.results_dict[mode_key]
    df = rd.get("15min") if isinstance(rd, dict) else None
    if df is None or df.empty:
        return []

    # Ensure datetime index
    if isinstance(df.index, pd.MultiIndex):
        idx = pd.DatetimeIndex(df.index.get_level_values(0))
    else:
        idx = pd.DatetimeIndex(df.index)

    df_tmp = df.copy()
    df_tmp.index = idx

    monthly = df_tmp.groupby(pd.Grouper(freq="ME"))

    result = []
    for dt, group in monthly:
        month_idx = dt.month - 1
        if month_idx < 0 or month_idx >= 12:
            continue

        row = {"month": MONTH_LABELS[month_idx]}

        # Netzbezug
        if "consumption_grid_kwh" in group.columns:
            row["netzbezug"] = round(float(group["consumption_grid_kwh"].sum()))
        elif "grid_to_load_kwh" in group.columns:
            row["netzbezug"] = round(float(group["grid_to_load_kwh"].sum()))
        else:
            row["netzbezug"] = 0

        # Einspeisung
        if "production_grid_kwh" in group.columns:
            row["einspeisung"] = round(float(group["production_grid_kwh"].sum()))
        elif "pv_to_grid_kwh" in group.columns:
            row["einspeisung"] = round(float(group["pv_to_grid_kwh"].sum()))
        else:
            row["einspeisung"] = 0

        # Eigenverbrauch
        if "consumption_pv_kwh" in group.columns:
            row["eigenverbrauch"] = round(float(group["consumption_pv_kwh"].sum()))
        elif "pv_to_load_kwh" in group.columns:
            pv_to_load = float(group["pv_to_load_kwh"].sum())
            batt_to_load = float(group["battery_to_load_kwh"].sum()) if "battery_to_load_kwh" in group.columns else 0
            row["eigenverbrauch"] = round(pv_to_load + batt_to_load)
        else:
            row["eigenverbrauch"] = 0

        # PV total
        pv_to_battery = float(group["pv_to_battery_kwh"].sum()) if "pv_to_battery_kwh" in group.columns else 0
        row["pv"] = round(row["eigenverbrauch"] + row["einspeisung"] + pv_to_battery)

        # Battery-specific
        if "battery_to_load_kwh" in group.columns:
            row["batterie_entladung"] = round(float(group["battery_to_load_kwh"].sum()))
        if "pv_to_battery_kwh" in group.columns:
            row["batterie_laden_pv"] = round(float(group["pv_to_battery_kwh"].sum()))
        if "grid_to_battery_kwh" in group.columns:
            row["batterie_laden_netz"] = round(float(group["grid_to_battery_kwh"].sum()))

        result.append(row)

    return result


def build_timeseries_sample(analysis, mode_key, max_points=2016):
    """
    Extract 15-min timeseries data, sampled down to max_points.
    """
    if mode_key not in analysis.results_dict:
        return []

    rd = analysis.results_dict[mode_key]
    df = rd.get("15min") if isinstance(rd, dict) else None
    if df is None or df.empty:
        return []

    if isinstance(df.index, pd.MultiIndex):
        idx = pd.DatetimeIndex(df.index.get_level_values(0))
    else:
        idx = pd.DatetimeIndex(df.index)

    df_tmp = df.copy()
    df_tmp.index = idx

    if len(df_tmp) > max_points:
        step = len(df_tmp) // max_points
        df_tmp = df_tmp.iloc[::step]

    result = []
    for ts, row in df_tmp.iterrows():
        entry = {"timestamp": ts.strftime("%Y-%m-%d %H:%M")}

        if "consumption_grid_kwh" in row.index:
            entry["netzlast"] = round(float(row["consumption_grid_kwh"]) * 4, 1)
        elif "grid_to_load_kwh" in row.index:
            entry["netzlast"] = round(float(row["grid_to_load_kwh"]) * 4, 1)

        if "production_grid_kwh" in row.index:
            entry["pvUeberschuss"] = round(float(row["production_grid_kwh"]) * 4, 1)
        elif "pv_to_grid_kwh" in row.index:
            entry["pvUeberschuss"] = round(float(row["pv_to_grid_kwh"]) * 4, 1)

        if "battery_to_load_kwh" in row.index:
            entry["batterieLast"] = round(float(row["battery_to_load_kwh"]) * 4, 1)

        if "consumption_total_kwh" in row.index:
            entry["nettolast"] = round(float(row["consumption_total_kwh"]) * 4, 1)
        elif "load_kwh" in row.index:
            entry["nettolast"] = round(float(row["load_kwh"]) * 4, 1)

        if "soc_kwh" in row.index:
            entry["soc"] = round(float(row["soc_kwh"]), 1)
        elif "capacity_kwh" in row.index:
            entry["soc"] = round(float(row["capacity_kwh"]), 1)

        if "cost_energy_dayahead" in row.index and "consumption_grid_kwh" in row.index:
            cons = float(row["consumption_grid_kwh"])
            if cons > 0:
                entry["spotpreis"] = round(float(row["cost_energy_dayahead"]) / cons, 4)

        result.append(entry)

    return result


def safe_serialize(val):
    """Convert pandas objects to JSON-safe dicts, handling NaN/Inf."""
    if hasattr(val, "to_dict"):
        d = val.to_dict() if not hasattr(val, "index") else val.copy()
        if hasattr(d, "index"):
            d.index = d.index.astype(str)
            d = d.to_dict()
        # Replace NaN/Inf with None
        return {k: (None if isinstance(v, float) and (np.isnan(v) or np.isinf(v)) else v)
                for k, v in d.items()}
    if isinstance(val, dict):
        return {k: (None if isinstance(v, float) and (np.isnan(v) or np.isinf(v)) else v)
                for k, v in val.items()}
    return val


@app.post("/run")
async def run_analysis(
    # BESS Config
    site_power: float = Form(...),
    standort: str = Form(...),
    netzebene: float = Form(...),
    batterie_kapazitaet: float = Form(...),
    batterie_leistung: float = Form(...),
    ladegrenzen: float = Form(10),
    # Profiles
    profil_verbrauch: str = Form("Hochladen"),
    profil_produktion: str = Form("Hochladen"),
    gesamt_jahresverbrauch: float = Form(0),
    gesamt_jahresproduktion: float = Form(0),
    timefilter_start: Optional[str] = Form(None),
    timefilter_end: Optional[str] = Form(None),
    apply_timefilter: bool = Form(False),
    # Prices
    arbeitspreis_netzbezug: float = Form(...),
    arbeitspreis_ueberschusseinspeisung: float = Form(...),
    electricity_price_sell_gea: float = Form(0),
    # Billing
    berechnungsgrundlage: str = Form("Fixpreis"),
    jahresleistungsvereinbarung: Optional[float] = Form(None),
    neue_winter_leistungsobergrenze: Optional[float] = Form(None),
    neue_sommer_leistungsobergrenze: Optional[float] = Form(None),
    # Modes
    modes: str = Form('["Keine Batterie"]'),
    # Mode-specific params
    battery_charge_management_lower: float = Form(0),
    battery_charge_management_upper: float = Form(0),
    # File uploads
    cons_file: Optional[UploadFile] = File(None),
    prod_file: Optional[UploadFile] = File(None),
):
    try:
        selected_modes = json.loads(modes)
    except json.JSONDecodeError:
        selected_modes = ["Keine Batterie"]

    try:
        # Write uploaded files to temp directory
        tmp_dir = tempfile.mkdtemp()
        cons_path = None
        prod_path = None

        if cons_file:
            cons_path = os.path.join(tmp_dir, cons_file.filename)
            content = await cons_file.read()
            with open(cons_path, "wb") as f:
                f.write(content)

        if prod_file:
            prod_path = os.path.join(tmp_dir, prod_file.filename)
            content = await prod_file.read()
            with open(prod_path, "wb") as f:
                f.write(content)

        timeframe = None
        if apply_timefilter and timefilter_start and timefilter_end:
            timeframe = (timefilter_start, timefilter_end)

        analysis = VoltidaAnalysis()
        analysis.create_bess(
            site_power,
            standort,
            netzebene,
            batterie_kapazitaet,
            batterie_leistung,
            ladegrenzen,
        )

        analysis.load_profiles(
            profil_verbrauch,
            profil_produktion,
            cons_path if profil_verbrauch == "Hochladen" else None,
            prod_path if profil_produktion == "Hochladen" else None,
            gesamt_jahresverbrauch,
            gesamt_jahresproduktion,
            timeframe,
            apply_timefilter,
        )

        analysis.add_prices(
            arbeitspreis_netzbezug,
            arbeitspreis_ueberschusseinspeisung,
            electricity_price_sell_gea,
            berechnungsgrundlage,
            jahresleistungsvereinbarung,
            neue_winter_leistungsobergrenze,
            neue_sommer_leistungsobergrenze,
        )

        # Run selected modes
        for mode in selected_modes:
            if mode == "Keine Batterie":
                analysis.call_mode("Keine Batterie")
            elif mode == "Nur Verbrauch":
                analysis.call_mode("Nur Verbrauch")
            elif mode == "Nur Erzeugung":
                analysis.call_mode("Nur Erzeugung")
            elif mode == "Batterie mit Eigenverbrauchsoptimierung":
                analysis.call_mode("Batterie mit Eigenverbrauchsoptimierung")
            elif mode == "Batterie mit Lademanagement":
                analysis.call_mode(
                    "Batterie mit Lademanagement",
                    battery_charge_management_lower,
                    battery_charge_management_upper,
                )
            elif mode == "Feed shifting only prod":
                analysis.call_mode(
                    "Feed shifting only prod",
                    battery_charge_management_lower,
                    battery_charge_management_upper,
                )
            elif mode == "Batterie mit Peak Shaving":
                analysis.call_mode(
                    "Batterie mit Peak Shaving",
                    neue_winter_leistungsobergrenze,
                    neue_sommer_leistungsobergrenze,
                )

        # ============================================================
        # BUILD RESPONSE — normalize all keys for the frontend
        # ============================================================

        info_messages = []

        if electricity_price_sell_gea == 0:
            info_messages.append(
                "GEA-Preis ist 0 €/kWh — Einspeiseerlöse aus GEA werden nicht berücksichtigt. "
                "Setzen Sie einen GEA-Preis (z.B. 0,10 €/kWh) um GEA-Erlöse zu berechnen."
            )

        if profil_produktion == "Keine Produktion":
            info_messages.append(
                "Keine PV-Produktion konfiguriert — Ergebnisse zeigen nur Verbrauchskosten."
            )

        # results_overview
        results_overview = {}
        for key, val in analysis.results_overview.items():
            norm_key = normalize_mode_key(key)
            results_overview[norm_key] = safe_serialize(val)

        # energy_movement_totals
        energy_totals = {}
        for key, val in analysis.energy_movement_totals.items():
            norm_key = normalize_mode_key(key)
            raw = val.to_dict() if hasattr(val, "to_dict") else val
            energy_totals[norm_key] = normalize_energy_totals(raw)

        # energy_movement_max
        energy_max = {}
        for key, val in analysis.energy_movement_max.items():
            norm_key = normalize_mode_key(key)
            if hasattr(val, "to_dict"):
                s = val.copy()
                s.index = s.index.astype(str)
                energy_max[norm_key] = safe_serialize(s)
            else:
                energy_max[norm_key] = safe_serialize(val)

        # monthly_energy
        monthly_energy = {}
        for mode_key in analysis.results_dict.keys():
            norm_key = normalize_mode_key(mode_key)
            monthly_energy[norm_key] = build_monthly_energy(analysis, mode_key)

        # timeseries
        timeseries = {}
        for mode_key in analysis.results_dict.keys():
            norm_key = normalize_mode_key(mode_key)
            timeseries[norm_key] = build_timeseries_sample(analysis, mode_key, max_points=2016)

        # Time range
        start_date = str(analysis.start_date.date()) if hasattr(analysis, "start_date") else None
        end_date = str(analysis.end_date.date()) if hasattr(analysis, "end_date") else None

        return {
            "status": "success",
            "start_date": start_date,
            "end_date": end_date,
            "results_overview": results_overview,
            "energy_movement_totals": energy_totals,
            "energy_movement_max": energy_max,
            "monthly_energy": monthly_energy,
            "timeseries": timeseries,
            "info_messages": info_messages,
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if "tmp_dir" in locals():
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
