import pandas as pd
import requests
from io import StringIO
from datetime import datetime, timedelta, time
import calendar
import numpy as np

import matplotlib.pyplot as plt
from pathlib import Path

# Resolve all data file paths relative to THIS file's directory,
# so the code works regardless of the current working directory.
_BASE_DIR = Path(__file__).resolve().parent


def _resolve(rel_path: str) -> str:
    """Return absolute path for a file relative to this script's directory."""
    return str(_BASE_DIR / rel_path)


class VoltidaAnalysis:
    def __init__(self):
        # Netzkosten
        self.grid_summer_months = [range(4, 9 + 1)]
        self.grid_high_hours = [range(6, 22 + 1)]

        self.grid_cost_dict = pd.read_excel(_resolve("netzkosten_roh.xlsx"), sheet_name=None)
        self.grid_cost_dict_after_2026 = pd.read_excel(_resolve("netzkosten_2026.xlsx"), sheet_name=None)

        self.timeline = pd.read_csv(_resolve("Timestamps.csv"))
        self.timeline["from"] = pd.to_datetime(
            self.timeline["from"],
            format="%d.%m.%Y %H:%M"
        )

        self.timeline = self.timeline.sort_values("from").reset_index(drop=True)

        self.dayahead_fee_sell = 0.0349  # 1,49ct/kWh Gebühr + 2ct/kWh Ausgleichsenergiebeitrag
        self.dayahead_fee_buy = 0.0149

        self.results_dict = {}
        self.results_overview = {}
        self.energy_movement_totals = {}
        self.energy_movement_max = {}

    def get_period(self, month, hour):
        period = ""
        if month in self.grid_summer_months:
            period += "S"
        else:
            period += "W"

        if hour in self.grid_high_hours:
            period += "H"
        else:
            period += "N"
        return period + "T"

    def get_grid_costs(self, fee_type, grid_level, location=None, period=None, ts=None):
        # ts: pd.Timestamp oder datetime-like; entscheidet welche Excel-Datei
        if ts is not None:
            ts = pd.Timestamp(ts)
            cost_book = self.grid_cost_dict_after_2026 if ts >= pd.Timestamp("2026-01-01") else self.grid_cost_dict
        else:
            cost_book = self.grid_cost_dict  # Default: "alt"

        index = cost_book["Index"]
        sheet_id = str(index.loc[index["Name"] == fee_type, "Blattnummer"].iloc[0])
        df = cost_book[sheet_id]

        mask = df["Netzebene"] == grid_level
        if location is not None and "Standort" in df.columns:
            mask &= df["Standort"] == location
        if period is not None and "Periode" in df.columns:
            mask &= df["Periode"] == period

        return df.loc[mask, "Preis"].iloc[0]

    def get_grid_costs_only_2025(self, fee_type, grid_level, location=None, period=None):
        index = self.grid_cost_dict["Index"]
        sheet_id = str(index.loc[index["Name"] == fee_type, "Blattnummer"].iloc[0])
        df = self.grid_cost_dict[sheet_id]

        mask = df["Netzebene"] == grid_level

        if location is not None and "Standort" in df.columns:
            mask &= df["Standort"] == location
        if period is not None and "Periode" in df.columns:
            mask &= df["Periode"] == period

        return df.loc[mask, "Preis"].iloc[0]

    def create_bess(self, site_power, location, grid_level, bess_capacity, bess_power, ladegrenzen):
        self.site_power = site_power
        self.location = location
        self.grid_level = grid_level
        self.bess_capacity = bess_capacity
        self.bess_power = bess_power
        self.ladegrenze_unten = bess_capacity * (ladegrenzen / 100)
        self.ladegrenze_oben = bess_capacity * ((100 - ladegrenzen) / 100)

    def _reindex_from_master_start(self, df_target: pd.DataFrame) -> pd.DataFrame:
        """
        Replace df_target's index with timestamps from master timeline,
        starting at the position where df_target.index[0] occurs.
        PURE positional slicing. No expansion. No timezone logic.
        """

        master = self.timeline["from"]

        # ensure comparable types
        master = pd.to_datetime(master)
        df_target = df_target.copy()
        df_target.index = pd.to_datetime(df_target.index)

        start_ts = df_target.index[0]
        n = len(df_target)

        # IMPORTANT: equality match, NOT searchsorted (DST-safe)
        matches = master.index[master == start_ts]

        if len(matches) == 0:
            raise ValueError(f"Start timestamp {start_ts} not found in master timeline.")

        # Timeline contains duplicate 02:00 in October → take FIRST occurrence
        pos = matches[0]

        if pos + n > len(master):
            raise ValueError("Not enough timestamps in master timeline to cover dataframe length.")

        df_target.index = master.iloc[pos: pos + n].to_numpy()
        return df_target

    def _reindex_to_master_prefix(self, df_target: pd.DataFrame) -> pd.DataFrame:
        """
        Replace df_target's index with the first len(df_target) timestamps
        from the master timeline.
        """

        master = pd.to_datetime(self.timeline["from"])
        n = len(df_target)

        if n > len(master):
            raise ValueError("Target longer than master timeline.")

        df_target = df_target.copy()
        df_target.index = master.iloc[:n].to_numpy()
        return df_target

    def apply_timefilter_profiles(self, timeframe, do_timefilter):
        # Pick dates: prefer timeframe if valid, otherwise use self.start_date/end_date
        if timeframe and len(timeframe) == 2 and timeframe[0] and timeframe[1]:
            start_ts = pd.Timestamp(timeframe[0])
            end_ts = pd.Timestamp(timeframe[1])
        else:
            start_ts = pd.Timestamp(self.start_date)
            end_ts = pd.Timestamp(self.end_date)

        # Safety: ensure correct order
        if end_ts < start_ts:
            start_ts, end_ts = end_ts, start_ts

        # Inclusive month span (Jan -> May == 5)
        self.timespan = (end_ts.year - start_ts.year) * 12 + (end_ts.month - start_ts.month) + 1

        # Only filter if requested
        if do_timefilter:
            start = start_ts
            end = end_ts + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)

            time_index = pd.to_datetime(self.df_consumption.index.get_level_values(0))
            mask = (time_index >= start) & (time_index <= end)

            self.df_consumption = self.df_consumption.loc[mask]
            self.df_production = self.df_production.loc[mask]

        # Keep this consistent regardless of filtering
        self.time_index = self.df_consumption.index

    def load_profiles(
            self,
            load_profile_type,
            production_profile_type,
            consumption_profile,
            production_profile,
            yearly_consumption,
            yearly_production,
            timeframe,
            do_timefilter,
    ):
        assert not (load_profile_type == "Kein Verbrauch" and production_profile_type == "Keine Produktion")
        synth_data = None

        def add_occurrence_level(obj: pd.DataFrame, time_name="time") -> pd.DataFrame:
            """
            Make duplicate timestamps unique via MultiIndex (time, occ),
            without sorting (keeps original order).
            """
            idx = obj.index
            if not isinstance(idx, pd.DatetimeIndex):
                idx = pd.to_datetime(idx)

            occ = (
                pd.Series(np.arange(len(idx)), index=idx)
                .groupby(level=0)
                .cumcount()
                .to_numpy()
            )

            out = obj.copy()
            out.index = pd.MultiIndex.from_arrays([idx, occ], names=[idx.name or time_name, "occ"])
            return out

        # ======================
        # CONSUMPTION
        # ======================
        if load_profile_type == "Hochladen":
            df_consumption = pd.read_csv(consumption_profile, sep=";", index_col=0)
            df_consumption.index = pd.to_datetime(df_consumption.index, format="%d.%m.%Y %H:%M")

            start_ts = df_consumption.index[0]
            n = len(df_consumption)

            matches = self.timeline.index[self.timeline["from"] == start_ts]
            if len(matches) == 0:
                raise ValueError(
                    f"Start timestamp {start_ts} not found exactly in timeline.\n"
                    "Notify Thomas for help!"
                )

            pos = matches[0]
            if pos + n > len(self.timeline):
                raise ValueError(
                    "Not enough timestamps in timeline to cover df_consumption length.\n"
                    "Notify Thomas for help!"
                )

            df_consumption.index = self.timeline["from"].iloc[pos: pos + n].to_numpy()
            df_consumption["consumption_kwh"] = df_consumption.sum(axis=1)

        elif load_profile_type == "Kein Verbrauch":
            df_consumption = pd.DataFrame(
                {"consumption_kwh": 0.0},
                index=self.timeline["from"].to_numpy()
            )

        else:
            if synth_data is None:
                synth_data = pd.read_csv(_resolve("data/synth.csv"), index_col=0, parse_dates=[0])
                synth_data.index = (
                    pd.to_datetime(synth_data.index, utc=True)
                    .tz_convert("Europe/Vienna")
                    .tz_localize(None)
                )

                h0 = pd.read_csv(_resolve("data/synth_H0.csv"), decimal=",")

                synth_data["H0"] = h0["H0"].values

            col_cons = load_profile_type[:2]
            df_consumption = synth_data[[col_cons]].copy()

            start_ts = df_consumption.index[0]
            n = len(df_consumption)

            matches = self.timeline.index[self.timeline["from"] == start_ts]
            if len(matches) == 0:
                raise ValueError(f"Start timestamp {start_ts} not found in timeline.\n Notify Thomas for help!")

            pos = matches[0]
            if pos + n > len(self.timeline):
                raise ValueError(
                    "Not enough timestamps in timeline to cover synthetic consumption length.\n Notify Thomas for help!")

            df_consumption.index = self.timeline["from"].iloc[pos: pos + n].to_numpy()

        # ======================
        # PRODUCTION
        # ======================
        if production_profile_type == "Hochladen":
            df_production = pd.read_csv(production_profile, sep=";", index_col=0)
            df_production.index = pd.to_datetime(df_production.index, format="%d.%m.%Y %H:%M")

            start_ts = df_production.index[0]
            n = len(df_production)

            matches = self.timeline.index[self.timeline["from"] == start_ts]
            if len(matches) == 0:
                raise ValueError(f"Start timestamp {start_ts} not found exactly in timeline.\n Notify Thomas for help!")

            pos = matches[0]
            if pos + n > len(self.timeline):
                raise ValueError(
                    "Not enough timestamps in timeline to cover df_production length.\n Notify Thomas for help!")

            df_production.index = self.timeline["from"].iloc[pos: pos + n].to_numpy()
            df_production["production_kwh"] = df_production.sum(axis=1)

        elif production_profile_type == "Keine Produktion":
            df_production = pd.DataFrame(
                {"production_kwh": 0.0},
                index=self.timeline["from"].to_numpy()
            )

        else:
            if synth_data is None:
                synth_data = pd.read_csv(_resolve("data/synth.csv"), index_col=0, parse_dates=[0])
                synth_data.index = (
                    pd.to_datetime(synth_data.index, utc=True)
                    .tz_convert("Europe/Vienna")
                    .tz_localize(None)
                )

                h0 = pd.read_csv(_resolve("data/synth_H0.csv"), decimal=",")

                synth_data["H0"] = h0["H0"].values

            col_prod = production_profile_type[:2]
            df_production = synth_data[[col_prod]].copy()

            start_ts = df_production.index[0]
            n = len(df_production)

            matches = self.timeline.index[self.timeline["from"] == start_ts]
            if len(matches) == 0:
                raise ValueError(f"Start timestamp {start_ts} not found in timeline.\n Notify Thomas for help!")

            pos = matches[0]
            if pos + n > len(self.timeline):
                raise ValueError(
                    "Not enough timestamps in timeline to cover synthetic production length.\n Notify Thomas for help!")

            df_production.index = self.timeline["from"].iloc[pos: pos + n].to_numpy()

        # ======================
        # ALIGN SYNTHETIC SIDE TO UPLOADED SIDE (BEFORE (time, occ))
        # ======================
        # Case A: consumption synthetic, production uploaded -> trim consumption to production
        if (load_profile_type not in ("Hochladen", "Kein Verbrauch")) and (production_profile_type == "Hochladen"):
            df_consumption = df_consumption.loc[df_production.index]
            df_consumption = df_consumption.iloc[:len(df_production)]

        # Case B: production synthetic, consumption uploaded -> trim production to consumption
        if (production_profile_type not in ("Hochladen", "Keine Produktion")) and (load_profile_type == "Hochladen"):
            df_production = df_production.loc[df_consumption.index]
            df_production = df_production.iloc[:len(df_consumption)]

        # ======================
        # RUNTIME (years_runtime) + SCALING (NO DATA DELETION)
        # ======================
        cons_time = pd.DatetimeIndex(df_consumption.index)
        prod_time = pd.DatetimeIndex(df_production.index)
        common_time = cons_time.intersection(prod_time)  # unique timestamps only for runtime computation

        if len(common_time) == 0:
            raise ValueError("No overlapping timestamps between consumption and production after alignment.")

        self.start_date = common_time[0]
        self.end_date = common_time[-1]

        days_runtime = (self.end_date - self.start_date).days
        years_runtime = days_runtime / 365.2425

        # ---- Guarded block around your "buggy line" idea ----
        # (But corrected: we never access [:2] columns when type is Hochladen/Kein Verbrauch)
        if load_profile_type not in ("Hochladen", "Kein Verbrauch"):
            col_cons = load_profile_type[:2]
            if col_cons not in df_consumption.columns:
                raise ValueError(f"Expected synthetic consumption column '{col_cons}' not found.")
            df_cons_sum = float(df_consumption[col_cons].sum())
            if df_cons_sum == 0.0:
                raise ValueError("Synthetic consumption column sum is 0; cannot scale.")
            df_consumption["consumption_kwh"] = df_consumption[col_cons] * (
                        float(yearly_consumption) / df_cons_sum) * years_runtime
        # else: Hochladen/Kein Verbrauch already have consumption_kwh

        if production_profile_type not in ("Hochladen", "Keine Produktion"):
            col_prod = production_profile_type[:2]
            if col_prod not in df_production.columns:
                raise ValueError(f"Expected synthetic production column '{col_prod}' not found.")
            df_prod_sum = float(df_production[col_prod].sum())
            if df_prod_sum == 0.0:
                raise ValueError("Synthetic production column sum is 0; cannot scale.")
            df_production["production_kwh"] = df_production[col_prod] * (
                        float(yearly_production) / df_prod_sum) * years_runtime
        # else: Hochladen/Keine Produktion already have production_kwh

        # ======================
        # MAKE INDEX UNIQUE (time, occ) AND ALIGN (NO LOSS)
        # ======================
        df_consumption = df_consumption.copy()
        df_production = df_production.copy()

        df_consumption["consumption_kwh"] = (
            df_consumption["consumption_kwh"].astype(str).str.replace(",", ".", regex=False).astype(float)
        )
        df_production["production_kwh"] = (
            df_production["production_kwh"].astype(str).str.replace(",", ".", regex=False).astype(float)
        )

        # Store "all" versions before cutting
        self.df_consumption_all = df_consumption.copy()
        self.df_production_all = df_production.copy()

        df_consumption_mi = add_occurrence_level(df_consumption[["consumption_kwh"]])
        df_production_mi = add_occurrence_level(df_production[["production_kwh"]])

        # Correct: intersection on (time, occ)
        self.time_index = df_consumption_mi.index.intersection(df_production_mi.index)

        self.df_consumption = df_consumption_mi.loc[self.time_index, ["consumption_kwh"]].copy()
        self.df_production = df_production_mi.loc[self.time_index, ["production_kwh"]].copy()

        self.apply_timefilter_profiles(timeframe, do_timefilter)
        if self.df_consumption.empty:
            raise ValueError(
                f"No data after time filter. start={self.start_date}, end={self.end_date} "
                f"(rows before/after filter should be checked)."
            )

    def add_prices(self, fixed_buy, fixed_sell, sell_gea, berechnungsgrundlage, Jahresleistungsvereinbarung,
                   Neue_Winter_Leistungsobergrenze, Neue_Sommer_Leistungsobergrenze):
        self.price_fixed_buy = fixed_buy
        self.price_fixed_sell = fixed_sell
        self.price_sell_gea = sell_gea
        if berechnungsgrundlage == "Monatsmaximum":
            self.berechnungsgrundlage = 1
        elif berechnungsgrundlage == "Jahresvereinbarung":
            self.berechnungsgrundlage = 2
        else:
            self.berechnungsgrundlage = 3

        self.Neue_Winter_Leistungsobergrenze = Neue_Winter_Leistungsobergrenze
        self.Neue_Sommer_Leistungsobergrenze = Neue_Sommer_Leistungsobergrenze
        self.Jahresleistungsvereinbarung = Jahresleistungsvereinbarung

        day_ahead_df = pd.read_csv(_resolve("data/day_ahead.csv"), sep=";", index_col="from")
        day_ahead_df.index = pd.to_datetime(day_ahead_df.index, format="%d.%m.%Y %H:%M")

        start_ts = day_ahead_df.index[0]
        n = len(day_ahead_df)

        matches = self.timeline.index[self.timeline["from"] == start_ts]
        if len(matches) == 0:
            raise ValueError(
                f"Start timestamp {start_ts} not found in timeline for day_ahead_df.\n Notify Thomas for help!")

        pos = matches[0]
        if pos + n > len(self.timeline):
            raise ValueError(
                "Not enough timestamps in timeline to cover day_ahead_df length.\n Notify Thomas for help!")

        # Reindex day-ahead to master timeline slice (keeps duplicate local timestamps)
        day_ahead_df.index = self.timeline["from"].iloc[pos: pos + n].to_numpy()

        # Convert price column to float (comma->dot)
        day_ahead_df["price"] = day_ahead_df["price"].astype(str).str.replace(",", ".", regex=False).astype(float)

        # Build buy/sell columns (keep your fee logic as-is: currently commented in your code)
        day_ahead_df["price_sell"] = day_ahead_df["price"]
        day_ahead_df["price_buy"] = day_ahead_df["price"]

        # ------------------------------------------------------------
        # Align to consumption index
        # If consumption uses MultiIndex(time, occ), then we must
        # also add (time, occ) to day_ahead_df and reindex on that.
        # ------------------------------------------------------------
        def add_occurrence_level(obj: pd.DataFrame, time_name="time") -> pd.DataFrame:
            idx = obj.index
            if not isinstance(idx, pd.DatetimeIndex):
                idx = pd.to_datetime(idx)

            occ = (
                pd.Series(np.arange(len(idx)), index=idx)
                .groupby(level=0)
                .cumcount()
                .to_numpy()
            )

            out = obj.copy()
            out.index = pd.MultiIndex.from_arrays([idx, occ], names=[idx.name or time_name, "occ"])
            return out

        try:
            cons_idx = self.df_consumption.index

            if isinstance(cons_idx, pd.MultiIndex):
                # Make day-ahead MultiIndex too and align on (time, occ)
                da_mi = add_occurrence_level(day_ahead_df[["price_buy", "price_sell"]])
                self.day_ahead_price = da_mi.reindex(cons_idx)

            else:
                # Old behavior (DatetimeIndex)
                self.day_ahead_price = day_ahead_df.loc[cons_idx, ["price_buy", "price_sell"]].copy()

        except Exception:
            # Keep your existing error message (but now it might also cover alignment issues)
            raise ValueError(
                "Data must not be newer then July 2025. Remove newer data or consult Thomas to update Day-Ahead data."
            )

    def add_prices_prev_version(self, fixed_buy, fixed_sell, sell_gea):
        self.price_fixed_buy = fixed_buy
        self.price_fixed_sell = fixed_sell
        self.price_sell_gea = sell_gea

        day_ahead_df = pd.read_csv(_resolve("data/day_ahead.csv"), sep=";", index_col="from")
        day_ahead_df.index = pd.to_datetime(
            day_ahead_df.index,
            format="%d.%m.%Y %H:%M"
        )
        start_ts = day_ahead_df.index[0]
        n = len(day_ahead_df)

        matches = self.timeline.index[self.timeline["from"] == start_ts]
        if len(matches) == 0:
            raise ValueError(
                f"Start timestamp {start_ts} not found in timeline for day_ahead_df.\n Notify Thomas for help!")

        pos = matches[0]

        if pos + n > len(self.timeline):
            raise ValueError(
                "Not enough timestamps in timeline to cover day_ahead_df length.\n Notify Thomas for help!")

        day_ahead_df.index = self.timeline["from"].iloc[pos: pos + n].to_numpy()

        try:
            self.df_consumption.index = self.df_consumption.index.tz_localize(None)
            self.day_ahead_price = day_ahead_df.loc[self.df_consumption.index, :]
            self.day_ahead_price["price_sell"] = (
                self.day_ahead_price["price"].str.replace(",", ".", regex=False).astype(
                    float))  # - self.dayahead_fee_sell)
            self.day_ahead_price["price_buy"] = (
                self.day_ahead_price["price"].str.replace(",", ".", regex=False).astype(
                    float))  # + self.dayahead_fee_buy)
        except:
            raise ValueError(
                "Data must not be newer then July 2025. Remove newer data or consult Thomas to update Day-Ahead data.")

    def _float_hour_to_time(self, float_time: float) -> pd.Timestamp:
        """
        Convert float hours to (hour, minute). Supports quarter hours.
        Examples: 20 -> 20:00, 20.5 -> 20:30, 20.25 -> 20:15
        """
        if float_time is None:
            raise ValueError("float_time must be a float (e.g., 20 for 20:00)")

        # Work in minutes to avoid float issues
        total_minutes = int(round(float(float_time) * 60))

        if total_minutes < 0 or total_minutes >= 24 * 60:
            raise ValueError("float_time must be within [0, 24) hours")

        hour = total_minutes // 60
        minute = total_minutes % 60

        # If your df is strictly 15-min steps, enforce that alignment:
        if minute % 15 != 0:
            raise ValueError("ev_start must align to 15-minute steps (e.g., 20.25, 20.5, 20.75)")

        return pd.Timestamp(year=2000, month=1, day=1, hour=hour, minute=minute).time()

    def call_mode(self, mode, *args, **kwargs):
        if mode == "Keine Batterie":
            self.analysis_mode = "no_battery"
            print(f'Case "{mode}"', end=" ")
            print()
            self.mode_no_battery(*args, **kwargs)
            print("abgeschlossen.")
        if mode == "Nur Verbrauch":
            self.analysis_mode = "only_cons"
            print(f'Case "{mode}"', end=" ")
            print()
            self.mode_only_cons(*args, **kwargs)
            print("abgeschlossen.")
        if mode == "Nur Erzeugung":
            self.analysis_mode = "only_prod"
            print(f'Case "{mode}"', end=" ")
            print()
            self.mode_fullpv(*args, **kwargs)
            print("abgeschlossen.")
        if mode == "Batterie mit Eigenverbrauchsoptimierung":
            self.analysis_mode = "battery_selfconsumption"
            print(f'Case "{mode}"', end=" ")
            print()
            self.mode_battery_selfconsumption(*args, **kwargs)
            print("abgeschlossen.")
        if mode == "Batterie mit Lademanagement":
            self.analysis_mode = "battery_charge_management_thomas"
            print(f'Case "{mode}"', end=" ")
            print()
            self.mode_battery_charge_management_thomas(*args, **kwargs)
            print("abgeschlossen.")
        if mode == "Feed shifting only prod":
            self.analysis_mode = "battery_charge_management_only_prod"
            print(f'Case "{mode}"', end=" ")
            print()
            self.mode_battery_charge_management_only_prod(*args, **kwargs)
            print("abgeschlossen.")
        if mode == "Batterie mit Peak Shaving":
            self.analysis_mode = "battery_peak_shaving"
            print(f'Case "{mode}"', end=" ")
            print()
            self.mode_battery_peak_shaving(*args, **kwargs)
            print("abgeschlossen.")
        if mode == "Adrian":
            self.analysis_mode = "Adrian"
            print(f'Case "{mode}"', end=" ")
            print()
            self.adrian(*args, **kwargs)
            print("abgeschlossen.")

    def adrian(self):
        print("BIN DA")

    def mode_no_battery(self):
        mode = "Ist_Zustand"

        df_calc = pd.DataFrame(index=self.df_production.index)

        production = self.df_production["production_kwh"]
        consumption = self.df_consumption["consumption_kwh"]


        df_calc["production_grid_kwh"] = (production.to_numpy() - consumption.to_numpy()).clip(min=0)
        df_calc["consumption_grid_kwh"] = (consumption.to_numpy() - production.to_numpy()).clip(min=0)

        df_calc["consumption_pv_kwh"] = np.minimum(production, consumption)

        df_calc["profit_energy_fixed"] = df_calc["production_grid_kwh"].to_numpy() * self.price_fixed_sell

        sell_prices = self.day_ahead_price["price_sell"].to_numpy()[:len(df_calc)]
        df_calc["profit_energy_dayahead"] = df_calc["production_grid_kwh"].to_numpy() * sell_prices

        print("costs_profits")
        self.costs_profits_15min(df_calc)

        print("fees_15min")
        df_calc = self.fees_15min(df_calc)
        print("fees_1m")
        fees_1m = self.fees_1m(df_calc)
        print("fees_1y")
        fees_1y = self.fees_1y(df_calc)

        print("Fees")

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}

        total_grid_import = float(df_calc["consumption_grid_kwh"].sum())
        total_grid_export = float(df_calc["production_grid_kwh"].sum())
        total_pv_self = float(df_calc["consumption_pv_kwh"].sum())

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_max_kw = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .max()
                * 4  # kWh/15min -> kW
        )

        totals = {
            "Restbezug vom Netz": f"{total_grid_import:.0f} kWh",
            "Überschusseinspeißung aus PV": f"{total_grid_export:.0f} kWh",
            "Direktverbrauch aus PV": f"{total_pv_self:.0f} kWh",
        }

        col = "profit_Verkauf_am_Standort_(GEA)"
        df_calc[col] = np.nan

        if not df_calc.empty:
            df_calc.at[df_calc.index[0], col] = total_pv_self * self.price_sell_gea
        else:
            # optional: make it explicit why it's empty
            print("WARN: df_calc is empty (likely time filter removed all rows). Skipping profit assignment.")

        self.energy_movement_totals[mode] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def mode_only_cons(self):
        mode = "Nur Verbrauch"

        df_calc = pd.DataFrame()

        df_calc["production_grid_kwh"] = (-self.df_consumption["consumption_kwh"]).clip(lower=0)
        df_calc["consumption_grid_kwh"] = (self.df_consumption["consumption_kwh"]).clip(lower=0)

        self.costs_profits_15min(df_calc)

        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_max_kw = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .max()
                * 4  # kWh/15min -> kW
        )

        totals = {
            "Restbezug vom Netz": f'{float(df_calc["consumption_grid_kwh"].sum()):.0f} kWh',
            "Überschusseinspeißung aus PV": f'{float(df_calc["production_grid_kwh"].sum()):.0f} kWh',
        }

        self.energy_movement_totals[mode] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}

        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def mode_fullpv(self, min_price=None, with_battery=False, start_soc=0.5):
        """
        Volleinspeisung – LP-Optimierung mit perfekter Voraussicht über das gesamte Jahresprofil.

        Bildet vier Cases ab je nach Parameterkombination:

        1. Alles einspeisen, egal welcher Preis:
               mode_fullpv(min_price=None, with_battery=False)

        2. Bei Negativpreis abregeln, sonst alles einspeisen:
               mode_fullpv(min_price=0, with_battery=False)

        3. Nur einspeisen wenn Preis >= min_price, sonst Energie verloren:
               mode_fullpv(min_price=X, with_battery=False)

        4. Batterie als Puffer: laden wenn Preis unter min_price,
           einspeisen (PV direkt + Batterie) wenn Preis >= min_price,
           bei Negativpreis und voller Batterie → abregeln:
               mode_fullpv(min_price=X, with_battery=True, start_soc=0.5)

        Parameter:
            min_price:    Minimalpreis in €/MWh für Einspeisung.
                          None = kein Schwellwert (immer einspeisen).
                          0    = nur bei Negativpreis abregeln.
                          X    = nur einspeisen wenn price_sell >= X €/MWh.
            with_battery: True = Batterie als Puffer verwenden.
            start_soc:    Start-SOC als Anteil [0..1] der Kapazität (nur relevant wenn with_battery=True).

        Tracking-Spalten im df_calc:
            pv_to_grid_kwh          direkte PV-Einspeisung ins Netz
            battery_to_grid_kwh     Batterieentladung ins Netz
            pv_to_battery_kwh       PV lädt Batterie
            production_grid_kwh     Gesamteinspeisung (pv_to_grid + battery_to_grid)
            consumption_grid_kwh    Netzbezug (bei Volleinspeisung immer 0)
            curtailed_kwh           abgeregelte Energie (Produktion die weder eingespeist noch gespeichert wird)
            capacity_kwh            SOC der Batterie je Slot (nur wenn with_battery=True)
        """

        # Mode-Name für results_dict
        if with_battery and min_price is not None:
            mode = f"mode_fullpv"
            mode_label = f"Volleinspeisung mit Batterie (ab {min_price} €/MWh)"
        elif with_battery:
            mode = "mode_fullpv"
            mode_label = "Volleinspeisung mit Batterie"
        elif min_price is not None and min_price > 0:
            mode = f"mode_fullpv"
            mode_label = f"Volleinspeisung ab {min_price} €/MWh"
        elif min_price == 0:
            mode = "mode_fullpv"
            mode_label = "Volleinspeisung (kein Negativpreis)"
        else:
            mode = "mode_fullpv"
            mode_label = "Volleinspeisung Day-Ahead"

        # ------------------------------------------------------------------
        # Daten vorbereiten
        # ------------------------------------------------------------------
        idx = self.df_production.index
        df_calc = pd.DataFrame(index=idx)

        if isinstance(idx, pd.MultiIndex):
            times = pd.DatetimeIndex(idx.get_level_values(0))
        else:
            times = pd.DatetimeIndex(idx)

        prod = self.df_production["production_kwh"].to_numpy(dtype=float)
        n = len(prod)

        # Day-Ahead Verkaufspreise (€/MWh → €/kWh: durch 1000)
        da = self.day_ahead_price[["price_buy", "price_sell"]].copy()
        if len(da) < n:
            raise ValueError(f"Day-Ahead Daten kürzer als Profil: {len(da)} < {n}")
        if len(da) != n:
            da = da.iloc[:n].copy()

        price_sell = da["price_sell"].to_numpy(dtype=float)   # €/kWh

        # Schwellwert von €/MWh in €/kWh umrechnen
        min_price_kwh = float(min_price) / 1000.0 if min_price is not None else None

        # ------------------------------------------------------------------
        # CASE 1: Ohne Batterie – kein LP nötig, direkte Berechnung
        # ------------------------------------------------------------------
        if not with_battery:

            # Export-Maske: in welchen Slots darf eingespeist werden?
            if min_price_kwh is None:
                # Alles einspeisen, egal welcher Preis
                can_export = np.ones(n, dtype=bool)
            else:
                # Nur einspeisen wenn Preis >= Schwellwert
                can_export = price_sell >= min_price_kwh

            pv_to_grid   = np.where(can_export, prod, 0.0)
            curtailed    = np.where(~can_export, prod, 0.0)

            df_calc["production_grid_kwh"]   = pv_to_grid
            df_calc["consumption_grid_kwh"]  = 0.0
            df_calc["pv_to_grid_kwh"]        = pv_to_grid
            df_calc["battery_to_grid_kwh"]   = 0.0
            df_calc["pv_to_battery_kwh"]     = 0.0
            df_calc["capacity_kwh"]          = 0.0
            df_calc["curtailed_kwh"]         = curtailed

        # ------------------------------------------------------------------
        # CASE 2: Mit Batterie – LP-Optimierung
        # ------------------------------------------------------------------
        else:
            try:
                import cvxpy as cp
            except Exception as e:
                raise ImportError("cvxpy required: pip install cvxpy") from e

            cap_max   = float(self.bess_capacity)
            pmax_slot = float(self.bess_power) / 4.0   # kW → kWh/15min
            if cap_max <= 0 or pmax_slot <= 0:
                raise ValueError("Batteriekapazität und -leistung müssen > 0 sein.")

            soc0 = float(start_soc) * cap_max if start_soc <= 1.0 else float(start_soc)
            soc0 = min(max(soc0, 0.0), cap_max)

            # Export-Maske: in welchen Slots ist Einspeisung erlaubt?
            if min_price_kwh is None:
                can_export = np.ones(n, dtype=bool)
            else:
                can_export = price_sell >= min_price_kwh

            # Laden erlaubt wenn Preis nicht negativ (bei Negativpreis nur laden wenn Platz)
            # → das regelt der Solver automatisch über die Zielfunktion

            # CVXPY Variablen
            pv_to_grid_v    = cp.Variable(n, nonneg=True)   # PV direkt ins Netz
            pv_to_batt_v    = cp.Variable(n, nonneg=True)   # PV → Batterie
            batt_to_grid_v  = cp.Variable(n, nonneg=True)   # Batterie → Netz
            curtailed_v     = cp.Variable(n, nonneg=True)   # abgeregelte Energie
            socv            = cp.Variable(n + 1)             # SOC-Verlauf

            constraints = []

            # SOC-Dynamik
            constraints += [socv[0] == soc0]
            constraints += [socv >= 0, socv <= cap_max]
            constraints += [socv[1:] == socv[:-1] + pv_to_batt_v - batt_to_grid_v]

            # PV-Energiebilanz je Slot: prod = pv_to_grid + pv_to_batt + curtailed
            constraints += [pv_to_grid_v + pv_to_batt_v + curtailed_v == prod]

            # Leistungsgrenzen Batterie
            constraints += [pv_to_batt_v   <= pmax_slot]
            constraints += [batt_to_grid_v <= pmax_slot]

            # Schwellwert: kein Export in gesperrten Slots
            # → pv_to_grid und batt_to_grid = 0 wenn can_export = False
            blocked = ~can_export
            if blocked.any():
                constraints += [pv_to_grid_v[blocked]   == 0]
                constraints += [batt_to_grid_v[blocked] == 0]

            # Bei Negativpreis: Abregeln nur wenn Batterie voll
            # → der Solver regelt das automatisch: er wird bei Negativpreis
            #   nie freiwillig einspeisen (kostet Geld), lädt lieber die Batterie.
            #   Wenn die Batterie voll ist kann er nicht mehr laden → curtailed steigt.
            #   Curtailed hat keinen Preis in der Zielfunktion → wird nur genutzt wenn nötig.

            # Zielfunktion: Erlös aus Einspeisung maximieren
            # price_sell in €/kWh, bereits mit negativen Werten wenn Negativpreis
            export_total    = pv_to_grid_v + batt_to_grid_v
            erloes          = cp.sum(cp.multiply(price_sell, export_total))
            cycling_penalty = 1e-4 * cp.sum(pv_to_batt_v + batt_to_grid_v)

            obj = cp.Maximize(erloes - cycling_penalty)
            prob = cp.Problem(obj, constraints)

            print(f"  Starte LP-Optimierung Volleinspeisung ({mode_label})...", end=" ", flush=True)
            try:
                prob.solve(solver=cp.ECOS, verbose=False, max_iters=5000)
            except Exception:
                prob.solve(verbose=False)

            if prob.status not in ("optimal", "optimal_inaccurate"):
                raise ValueError(
                    f"Volleinspeisung Optimierung fehlgeschlagen. Status: {prob.status}"
                )
            print(f"fertig (Status: {prob.status})")

            # Ergebnisse extrahieren
            pv_to_grid_val   = np.maximum(pv_to_grid_v.value,   0.0)
            pv_to_batt_val   = np.maximum(pv_to_batt_v.value,   0.0)
            batt_to_grid_val = np.maximum(batt_to_grid_v.value, 0.0)
            curtailed_val    = np.maximum(curtailed_v.value,     0.0)
            soc_val          = np.clip(socv.value, 0.0, cap_max)

            df_calc["production_grid_kwh"]   = pv_to_grid_val + batt_to_grid_val
            df_calc["consumption_grid_kwh"]  = 0.0
            df_calc["pv_to_grid_kwh"]        = pv_to_grid_val
            df_calc["battery_to_grid_kwh"]   = batt_to_grid_val
            df_calc["pv_to_battery_kwh"]     = pv_to_batt_val
            df_calc["capacity_kwh"]          = soc_val[1:]
            df_calc["curtailed_kwh"]         = curtailed_val
            df_calc["battery_charge_kwh"]    = pv_to_batt_val - batt_to_grid_val

        # ------------------------------------------------------------------
        # Downstream: Kosten & Gebühren
        # ------------------------------------------------------------------
        # consumption_pv_kwh = 0 bei Volleinspeisung (kein Eigenverbrauch)
        df_calc["consumption_pv_kwh"]    = 0.0
        df_calc["pv_to_load_kwh"]        = 0.0
        df_calc["battery_to_load_kwh"]   = 0.0
        df_calc["grid_to_load_kwh"]      = 0.0
        df_calc["grid_to_battery_kwh"]   = 0.0

        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        # ------------------------------------------------------------------
        # Monatliche Peaks & Totals für Reporting
        # ------------------------------------------------------------------
        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_max_kw = (
            df_tmp["production_grid_kwh"]
            .groupby(pd.Grouper(freq="M"))
            .max() * 4
        )

        total_pv_grid    = float(df_calc["pv_to_grid_kwh"].sum())
        total_batt_grid  = float(df_calc["battery_to_grid_kwh"].sum())
        total_pv_batt    = float(df_calc["pv_to_battery_kwh"].sum())
        total_curtailed  = float(df_calc["curtailed_kwh"].sum())
        total_production = float(prod.sum())

        totals = {
            "Gesamtproduktion PV":              f"{total_production:.0f} kWh",
            "Direkte Einspeisung aus PV":        f"{total_pv_grid:.0f} kWh",
            "Einspeisung aus Batterie":          f"{total_batt_grid:.0f} kWh",
            "Gesamteinspeisung":                 f"{total_pv_grid + total_batt_grid:.0f} kWh",
            "Batterie geladen aus PV":           f"{total_pv_batt:.0f} kWh",
            "Abgeregelte Energie":               f"{total_curtailed:.0f} kWh",
            "Abregelungsanteil":                 f"{(total_curtailed / total_production * 100) if total_production > 0 else 0:.1f} %",
        }

        if min_price is not None:
            totals["Einspeisung Schwellwert"] = f"{min_price:.1f} €/MWh"

        df_calc["profit_Verkauf_am_Standort_(GEA)"] = np.nan

        self.energy_movement_totals[mode_label] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def mode_only_prod(self):
        mode = "Nur Erzeugung (PV)"

        df_calc = pd.DataFrame()

        df_calc["consumption_grid_kwh"] = (-self.df_production["production_kwh"]).clip(lower=0)
        df_calc["production_grid_kwh"] = (self.df_production["production_kwh"]).clip(lower=0)

        self.costs_profits_15min(df_calc)

        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_max_kw = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .max()
                * 4  # kWh/15min -> kW
        )

        totals = {
            "Restbezug vom Netz": f'{float(df_calc["consumption_grid_kwh"].sum()):.0f} kWh',
            "Überschusseinspeißung aus PV": f'{float(df_calc["production_grid_kwh"].sum()):.0f} kWh',
        }

        self.energy_movement_totals[mode] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}

        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def mode_battery_selfconsumption(self, start_soc=0.5):
        mode = "Eigenverbrauchsoptimierung"

        # Use the production index as the calculation index (can contain duplicate timestamps)
        df_calc = pd.DataFrame(index=self.df_production.index)

        prod = self.df_production["production_kwh"]
        load = self.df_consumption["consumption_kwh"]

        if len(prod) != len(load):
            raise ValueError(f"Production and consumption length mismatch: {len(prod)} vs {len(load)}")

        # Work with numpy arrays (positional, DST-duplicate safe)
        prod_arr = prod.to_numpy(dtype=float)
        load_arr = load.to_numpy(dtype=float)

        # Pre-create columns
        df_calc["production_surplus_kwh"] = prod_arr - load_arr

        df_calc["production_grid_kwh"] = 0.0
        df_calc["consumption_grid_kwh"] = 0.0
        df_calc["battery_charge_kwh"] = 0.0
        df_calc["capacity_kwh"] = 0.0

        df_calc["pv_to_load_kwh"] = 0.0
        df_calc["pv_to_battery_kwh"] = 0.0
        df_calc["pv_to_grid_kwh"] = 0.0
        df_calc["battery_to_load_kwh"] = 0.0
        df_calc["grid_to_load_kwh"] = 0.0
        df_calc["grid_to_battery_kwh"] = 0.0

        # Cache column positions for fast + unambiguous writes
        c_prod_grid = df_calc.columns.get_loc("production_grid_kwh")
        c_cons_grid = df_calc.columns.get_loc("consumption_grid_kwh")
        c_batt_chg = df_calc.columns.get_loc("battery_charge_kwh")
        c_cap = df_calc.columns.get_loc("capacity_kwh")

        c_pv_load = df_calc.columns.get_loc("pv_to_load_kwh")
        c_pv_batt = df_calc.columns.get_loc("pv_to_battery_kwh")
        c_pv_grid = df_calc.columns.get_loc("pv_to_grid_kwh")
        c_batt_load = df_calc.columns.get_loc("battery_to_load_kwh")
        c_grid_load = df_calc.columns.get_loc("grid_to_load_kwh")
        c_grid_batt = df_calc.columns.get_loc("grid_to_battery_kwh")

        last_capacity = float(self.bess_capacity) * float(start_soc)
        max_kwh_15min = float(self.bess_power) / 4.0

        for i in range(len(df_calc)):
            production_kwh = prod_arr[i]
            consumption_kwh = load_arr[i]
            production_surplus_kwh = production_kwh - consumption_kwh

            charge_capability_kwh = max(
                0.0,
                min(max_kwh_15min, float(self.ladegrenze_oben) - last_capacity)
            )
            discharge_capability_kwh = -max(
                0.0,
                min(max_kwh_15min, last_capacity - float(self.ladegrenze_unten))
            )

            if production_surplus_kwh > 0.0:
                charge_kwh = min(production_surplus_kwh, charge_capability_kwh)

                df_calc.iat[i, c_batt_chg] = charge_kwh
                last_capacity += charge_kwh

                df_calc.iat[i, c_prod_grid] = production_surplus_kwh - charge_kwh

                df_calc.iat[i, c_pv_load] = consumption_kwh
                df_calc.iat[i, c_pv_batt] = charge_kwh
                df_calc.iat[i, c_pv_grid] = production_surplus_kwh - charge_kwh
                df_calc.iat[i, c_batt_load] = 0.0
                df_calc.iat[i, c_grid_load] = 0.0
                df_calc.iat[i, c_grid_batt] = 0.0
                df_calc.iat[i, c_cons_grid] = 0.0

            elif production_surplus_kwh < 0.0:
                discharge_kwh = max(production_surplus_kwh, discharge_capability_kwh)  # negative or 0

                df_calc.iat[i, c_batt_chg] = discharge_kwh
                last_capacity += discharge_kwh

                missing_kwh = -production_surplus_kwh
                batt_to_load = -discharge_kwh
                grid_to_load = max(0.0, missing_kwh - batt_to_load)

                df_calc.iat[i, c_cons_grid] = grid_to_load

                df_calc.iat[i, c_pv_load] = production_kwh
                df_calc.iat[i, c_batt_load] = batt_to_load
                df_calc.iat[i, c_grid_load] = grid_to_load
                df_calc.iat[i, c_pv_batt] = 0.0
                df_calc.iat[i, c_pv_grid] = 0.0
                df_calc.iat[i, c_grid_batt] = 0.0
                df_calc.iat[i, c_prod_grid] = 0.0

            else:
                df_calc.iat[i, c_batt_chg] = 0.0

                df_calc.iat[i, c_pv_load] = consumption_kwh
                df_calc.iat[i, c_pv_batt] = 0.0
                df_calc.iat[i, c_pv_grid] = 0.0
                df_calc.iat[i, c_batt_load] = 0.0
                df_calc.iat[i, c_grid_load] = 0.0
                df_calc.iat[i, c_grid_batt] = 0.0
                df_calc.iat[i, c_prod_grid] = 0.0
                df_calc.iat[i, c_cons_grid] = 0.0

            df_calc.iat[i, c_cap] = last_capacity

        # downstream calculations
        self.costs_profits_15min(df_calc)

        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_max_kw = (
                df_tmp["grid_to_load_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .max()
                * 4  # kWh/15min -> kW
        )

        totals = {
            "Restbezug vom Netz": f'{float(df_calc["grid_to_load_kwh"].sum()):.0f} kWh',
            "Überschusseinspeißung aus PV": f'{float(df_calc["pv_to_grid_kwh"].sum()):.0f} kWh',
            "Verbrauch aus der Batterie": f'{float(df_calc["battery_to_load_kwh"].sum()):.0f} kWh',
            "Batterie laden mit PV": f'{float(df_calc["pv_to_battery_kwh"].sum()):.0f} kWh',
            "Direktverbrauch aus PV": f'{float(df_calc["pv_to_load_kwh"].sum()):.0f} kWh',
        }

        df_calc["profit_Verkauf_am_Standort_(GEA)"] = np.nan
        df_calc.iloc[0, df_calc.columns.get_loc("profit_Verkauf_am_Standort_(GEA)")] = (
                (float(df_calc["pv_to_load_kwh"].sum()) + float(df_calc["battery_to_load_kwh"].sum()))
                * self.price_sell_gea
        )

        self.energy_movement_totals["Batterie Eigenverbrauchsoptimierung"] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}

        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def mode_charge_ev_from_battery(
            self,
            ev_number,
            ev_size_n,  # kWh per EV for night charging demand
            ev_size_d,  # kWh per EV for day charging demand
            ev_start,  # float hour, e.g. 20.0
            ev_stop,  # float hour, e.g. 7.0 (next day for night window; same day for day window)
            station_power_kw,
            bess_capacity,
            load_profile_type,
            production_profile_type,
            start_soc=1.0
    ):
        """
        EV charging:
        - Night demand: ev_size_n per EV, window [ev_start -> next day ev_stop)
        - Day demand:   ev_size_d per EV, window [ev_stop  -> ev_start) same day
        """

        mode = "mode_charge_ev_from_battery"
        out_col = "consumption_grid_kwh"

        # ---------- base df_calc ----------
        df_calc = pd.DataFrame(index=self.df_consumption.index)

        if production_profile_type == "Keine Produktion":
            df_calc[out_col] = (self.df_consumption["consumption_kwh"])
        else:
            df_calc[out_col] = (self.df_consumption["consumption_kwh"].to_numpy()
                                - self.df_production["production_kwh"].to_numpy())

        df_charge = df_calc[out_col].copy()

        if load_profile_type == "Kein Verbrauch" and production_profile_type == "Keine Produktion":
            df_charge.loc[:] = 0.0

        if not isinstance(df_charge.index, pd.DatetimeIndex):
            df_charge.index = pd.to_datetime(df_charge.index)

        df_charge = df_charge.sort_index()
        tz = df_charge.index.tz

        step_hours = 0.25  # 15 minutes
        step_energy_kwh_full = float(station_power_kw) * step_hours

        daily_energy_kwh_n = float(ev_size_n) * int(ev_number)  # night energy per day (kWh)
        daily_energy_kwh_d = float(ev_size_d) * int(ev_number)  # day energy per day (kWh)

        # --- helper: float hour -> time ---
        def _float_hour_to_time(ev_start_float: float):
            total_minutes = int(round(float(ev_start_float) * 60))
            if total_minutes < 0 or total_minutes >= 24 * 60:
                raise ValueError("time must be within [0, 24)")
            hour = total_minutes // 60
            minute = total_minutes % 60
            if minute % 15 != 0:
                raise ValueError("time must align to 15-minute steps")
            return pd.Timestamp(year=2000, month=1, day=1, hour=hour, minute=minute).time()

        ev_start_time = _float_hour_to_time(ev_start)
        ev_stop_time = _float_hour_to_time(ev_stop)

        days = df_charge.index.normalize().unique().sort_values()
        idx = df_charge.index

        # ============================================================
        # CASE 1: "current version" - queue two daily requests, no deadline
        # ============================================================
        if load_profile_type == "Kein Verbrauch":
            # Build request list (timestamp, energy_kwh).
            # For each day D:
            #   - day request at D@ev_stop for daily_energy_kwh_d
            #   - night request at D@ev_start for daily_energy_kwh_n
            requests = []
            for day_midnight in days:
                ts_stop = pd.Timestamp.combine(day_midnight.date(), ev_stop_time)
                ts_start = pd.Timestamp.combine(day_midnight.date(), ev_start_time)

                if tz is not None and ts_stop.tzinfo is None:
                    ts_stop = ts_stop.tz_localize(tz)
                if tz is not None and ts_start.tzinfo is None:
                    ts_start = ts_start.tz_localize(tz)

                if daily_energy_kwh_d > 0:
                    requests.append((ts_stop, daily_energy_kwh_d))
                if daily_energy_kwh_n > 0:
                    requests.append((ts_start, daily_energy_kwh_n))

            # Sort requests chronologically
            requests.sort(key=lambda x: x[0])

            charger_free_ts = idx.min()

            for request_ts, energy_kwh in requests:
                start_ts = max(request_ts, charger_free_ts)
                if start_ts > idx.max():
                    break

                remaining_kwh = float(energy_kwh)
                pos = idx.searchsorted(start_ts, side="left")

                while remaining_kwh > 0.0:
                    if pos >= len(idx):
                        print(
                            f"Ran out of data while charging. Still missing {remaining_kwh:.2f} kWh. "
                            f"Last timestamp in data: {idx.max()}."
                        )
                        break

                    if remaining_kwh >= step_energy_kwh_full:
                        df_charge.iloc[pos] += step_energy_kwh_full
                        remaining_kwh -= step_energy_kwh_full
                    else:
                        df_charge.iloc[pos] += remaining_kwh
                        remaining_kwh = 0.0

                    pos += 1

                charger_free_ts = idx[pos] if pos < len(idx) else idx.max() + pd.Timedelta(minutes=15)

        # store current version results
        df_calc[out_col].values[:] = df_charge.values

        if production_profile_type == "Keine Produktion":
            df_calc["production_grid_kwh"] = (-self.df_consumption["consumption_kwh"]).clip(lower=0)
        else:
            df_calc["production_grid_kwh"] = (self.df_production["production_kwh"].to_numpy()
                                              - self.df_consumption["consumption_kwh"].to_numpy()).clip(min=0)

        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode + "_current_version"] = dict_results
        self.results_overview[mode + "_current_version"] = self.costs_profits_fees_overview(dict_results)

        # ============================================================
        # DST-safe helpers (your robust localize + occurrence level)
        # ============================================================

        def localize_vienna_robust(idx_: pd.DatetimeIndex) -> pd.DatetimeIndex:
            if not isinstance(idx_, pd.DatetimeIndex):
                idx_ = pd.to_datetime(idx_)

            if idx_.tz is not None:
                return idx_

            idx_sorted = idx_.sort_values()

            ambiguous = np.zeros(len(idx_sorted), dtype=bool)
            dup_mask = idx_sorted.duplicated(keep=False)
            if dup_mask.any():
                dup_vals = idx_sorted[dup_mask]
                for ts in dup_vals.unique():
                    pos_ = np.where(idx_sorted == ts)[0]
                    if len(pos_) >= 2:
                        ambiguous[pos_[0]] = True

            localized_sorted = idx_sorted.tz_localize("Europe/Vienna", ambiguous=ambiguous, nonexistent="shift_forward")

            # map back to original order
            # easiest: create a Series keyed by sorted index positions, then reindex by original positions
            # But we must preserve duplicates reliably -> use positional mapping:
            order = np.argsort(np.arange(len(idx_)))  # identity; keep original
            # We’ll rebuild by matching sorted positions:
            # create mapping from sorted positions to localized
            # then rebuild to original by sorting indices and placing back
            # simpler: just localize without changing original order by localizing on original,
            # but pandas needs ambiguity; we can compute ambiguous on original without sorting:
            idx_orig = idx_
            ambiguous_orig = np.zeros(len(idx_orig), dtype=bool)
            dup_mask_o = idx_orig.duplicated(keep=False)
            if dup_mask_o.any():
                dup_vals_o = idx_orig[dup_mask_o]
                for ts in dup_vals_o.unique():
                    pos_o = np.where(idx_orig == ts)[0]
                    if len(pos_o) >= 2:
                        ambiguous_orig[pos_o[0]] = True
            return idx_orig.tz_localize("Europe/Vienna", ambiguous=ambiguous_orig, nonexistent="shift_forward")

        def add_occurrence_level(obj: pd.DataFrame | pd.Series, time_name="time"):
            idx_ = obj.index
            if not isinstance(idx_, pd.DatetimeIndex):
                idx_ = pd.to_datetime(idx_)

            occ = pd.Series(np.arange(len(idx_)), index=idx_).groupby(level=0).cumcount().to_numpy()
            out = obj.copy()
            out.index = pd.MultiIndex.from_arrays([idx_, occ], names=[idx_.name or time_name, "occ"])
            return out

        def _get_time_index(obj):
            idx_ = obj.index
            if isinstance(idx_, pd.MultiIndex):
                return pd.DatetimeIndex(idx_.get_level_values(0))
            return pd.DatetimeIndex(idx_)

        # ============================================================
        # Prepare charge series + prices on (UTC,time)+(occ) MultiIndex
        # ============================================================
        charge_shift = df_charge.copy()
        charge_shift.index = localize_vienna_robust(charge_shift.index).tz_convert("UTC")

        prices_df_utc = self.day_ahead_price[["price_buy", "price_sell"]].copy()
        prices_df_utc.index = localize_vienna_robust(prices_df_utc.index).tz_convert("UTC")

        charge_mi = add_occurrence_level(charge_shift)
        prices_mi = add_occurrence_level(prices_df_utc)

        prices = prices_mi.reindex(charge_mi.index)

        # ============================================================
        # CASE 2: shift EV charging to cheapest slots within day+night windows
        # ============================================================
        def shift_ev_charging_to_cheapest_day_night(
                charge_shift_mi,  # Series (kWh or kW placeholder); index MultiIndex(time,occ)
                prices_mi_aligned,  # DataFrame aligned to same index
                ev_start: float,
                ev_stop: float,
                e_day_n: float,  # kWh night energy per day
                e_day_d: float,  # kWh day energy per day
                station_power_kw: float,
                price_col: str = "price_buy",
                local_tz: str = "Europe/Vienna",
        ):
            if price_col not in prices_mi_aligned.columns:
                raise ValueError(f"prices must contain column '{price_col}'")

            idx_time = _get_time_index(charge_shift_mi)
            if idx_time.tz is None:
                raise ValueError("charge_shift timestamps must be tz-aware (UTC).")

            if not charge_shift_mi.index.equals(prices_mi_aligned.index):
                raise ValueError("charge_shift and prices must have identical indexes.")

            # output is kW profile (we’ll convert to kWh outside by * step_hours)
            shifted_kw = charge_shift_mi.copy()
            shifted_kw.loc[:] = 0.0

            e_slot_max = station_power_kw * step_hours  # kWh per slot at full power

            local_times = idx_time.tz_convert(local_tz)
            local_days = pd.DatetimeIndex(local_times.normalize().unique()).sort_values()

            def float_hour_to_hm(x):
                total_minutes = int(round(float(x) * 60))
                h = total_minutes // 60
                m = total_minutes % 60
                if m % 15 != 0:
                    raise ValueError("ev_start/ev_stop must align to 15-min steps")
                return h, m

            start_h, start_m = float_hour_to_hm(ev_start)
            stop_h, stop_m = float_hour_to_hm(ev_stop)

            # helper to schedule kWh demand inside [start_utc, stop_utc)
            def schedule_window(start_utc, stop_utc, demand_kwh):
                if demand_kwh <= 0:
                    return

                in_window = (idx_time >= start_utc) & (idx_time < stop_utc)
                if not in_window.any():
                    return

                window_idx = shifted_kw.index[in_window]
                window_prices = prices_mi_aligned.loc[window_idx, price_col]

                max_deliverable = len(window_idx) * e_slot_max
                if max_deliverable + 1e-9 < demand_kwh:
                    print("There is not enough time to charge all EVs in this window.")
                    return

                sorted_idx = window_prices.sort_values(kind="mergesort").index

                remaining = float(demand_kwh)
                for ix in sorted_idx:
                    if remaining <= 1e-12:
                        break
                    if remaining >= e_slot_max:
                        shifted_kw.loc[ix] = station_power_kw
                        remaining -= e_slot_max
                    else:
                        shifted_kw.loc[ix] = remaining / step_hours
                        remaining = 0.0

            # for each local day:
            #   day window:   [D@ev_stop -> D@ev_start)
            #   night window: [D@ev_start -> (D+1)@ev_stop)
            for d in local_days:
                d0 = pd.Timestamp(d.date()).tz_localize(local_tz)

                stop_local = d0 + pd.Timedelta(hours=stop_h, minutes=stop_m)
                start_local = d0 + pd.Timedelta(hours=start_h, minutes=start_m)

                # Day window is same day, but only meaningful if stop < start
                if stop_local < start_local:
                    schedule_window(stop_local.tz_convert("UTC"), start_local.tz_convert("UTC"), e_day_d)
                else:
                    # if user configured stop >= start, day window would wrap; treat it as spanning midnight
                    schedule_window(stop_local.tz_convert("UTC"),
                                    (start_local + pd.Timedelta(days=1)).tz_convert("UTC"), e_day_d)

                # Night window always from start_local to next day's stop_local
                stop_local_next = stop_local + pd.Timedelta(days=1)
                schedule_window(start_local.tz_convert("UTC"), stop_local_next.tz_convert("UTC"), e_day_n)

            return shifted_kw

        shifted_kw = shift_ev_charging_to_cheapest_day_night(
            charge_shift_mi=charge_mi,
            prices_mi_aligned=prices,
            ev_start=ev_start,
            ev_stop=ev_stop,
            e_day_n=daily_energy_kwh_n,
            e_day_d=daily_energy_kwh_d,
            station_power_kw=station_power_kw,
            price_col="price_buy",
        )

        shifted_kwh = shifted_kw * step_hours  # convert kW profile to kWh per slot

        df_calc[out_col].values[:] = shifted_kwh.values
        df_calc["capacity_kwh"] = shifted_kwh.values
        df_calc["capacity_kwh_current_state"] = df_charge.values

        if production_profile_type == "Keine Produktion":
            df_calc["production_grid_kwh"] = (-self.df_consumption["consumption_kwh"]).clip(lower=0)
        else:
            df_calc["production_grid_kwh"] = (self.df_production["production_kwh"].to_numpy()
                                              - self.df_consumption["consumption_kwh"].to_numpy()).clip(min=0)

        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode + "_load_shift"] = dict_results
        self.results_overview[mode + "_load_shift"] = self.costs_profits_fees_overview(dict_results)

        daily_energy_kwh_total = (float(ev_size_n) + float(ev_size_d)) * int(ev_number)

        # ============================================================
        # CASE 3: BESS charging cheapest so EV profile (current version) is supplied by BESS
        # with SOC targets at BOTH ev_stop and ev_start
        # ============================================================
        charge_battery = df_charge.copy()
        charge_battery.index = localize_vienna_robust(charge_battery.index).tz_convert("UTC")
        charge_battery_mi = add_occurrence_level(charge_battery)

        # This is the EV load to be supplied by the battery (kWh per 15-min)
        discharge_kwh = charge_battery_mi

        def _float_hour_to_hm(x: float):
            total_minutes = int(round(float(x) * 60))
            h = total_minutes // 60
            m = total_minutes % 60
            if m % 15 != 0:
                raise ValueError("time must align to 15-minute steps")
            return h, m

        def plan_bess_charging_to_target_at_ev_start(
                discharge_kwh: pd.Series,  # kWh per slot, >=0 (EV load drawn from BESS)
                prices: pd.DataFrame,  # aligned, contains price_buy
                ev_start: float,  # checkpoint time
                daily_energy_kwh_total: float,  # total daily energy target
                bess_capacity_kwh: float,
                bess_charge_power_kw: float,
                start_soc_kwh: float,
                safety_factor: float,
                price_col: str,
                step_hours: float,
                local_tz: str = "Europe/Vienna",
        ):
            if not discharge_kwh.index.equals(prices.index):
                raise ValueError("discharge_kwh and prices must have identical index (including MultiIndex levels).")
            if price_col not in prices.columns:
                raise ValueError(f"prices must contain '{price_col}'")

            idx = discharge_kwh.index
            if not isinstance(idx, pd.MultiIndex):
                raise ValueError("Expected MultiIndex (time, occ). Use add_occurrence_level first.")

            time_utc = pd.DatetimeIndex(idx.get_level_values(0))
            if time_utc.tz is None:
                raise ValueError("Timestamps must be tz-aware (UTC).")

            # Local days
            time_local = time_utc.tz_convert(local_tz)
            local_days = pd.DatetimeIndex(time_local.normalize().unique()).sort_values()

            # helper (you already have _float_hour_to_hm in your code)
            start_h, start_m = _float_hour_to_hm(ev_start)

            target_kwh = float(daily_energy_kwh_total) * float(safety_factor)
            slot_max_kwh = float(bess_charge_power_kw) * float(step_hours)

            charge_grid = pd.Series(0.0, index=idx)  # kWh per slot
            soc = pd.Series(0.0, index=idx)

            # Build checkpoints: each day at ev_start (UTC)
            checkpoints = []
            for d in local_days:
                d0 = pd.Timestamp(d.date()).tz_localize(local_tz)
                cp_start_utc = (d0 + pd.Timedelta(hours=start_h, minutes=start_m)).tz_convert("UTC")
                checkpoints.append(cp_start_utc)

            # Keep only checkpoints inside data range
            tmin = time_utc.min()
            tmax = time_utc.max()
            checkpoints = [t for t in checkpoints if (t > tmin and t <= tmax)]
            checkpoints.sort()

            def window_positions(t0_utc, t1_utc):
                mask = (time_utc >= t0_utc) & (time_utc < t1_utc)
                return np.where(mask)[0]

            soc_now = float(start_soc_kwh)
            if soc_now < 0 or soc_now > bess_capacity_kwh:
                raise ValueError("start_soc_kwh must be within [0, bess_capacity_kwh].")

            prev_cp = tmin

            for cp_utc in checkpoints:
                pos = window_positions(prev_cp, cp_utc)
                if pos.size == 0:
                    prev_cp = cp_utc
                    continue

                dis = discharge_kwh.iloc[pos].to_numpy(dtype=float)
                prc = prices[price_col].iloc[pos].to_numpy(dtype=float)

                # Baseline SOC without charging over this window
                base = np.empty(len(pos), dtype=float)
                s = soc_now
                for i in range(len(pos)):
                    s = s - dis[i]
                    base[i] = s

                # If baseline already goes negative, that means: even with "perfect" planning earlier,
                # you ran out of SOC inside the window. We'll still try to charge as much as allowed,
                # but you'll see SOC clamp/violations depending on your loads.
                soc_at_cp_baseline = base[-1]
                need = max(0.0, target_kwh - soc_at_cp_baseline)

                if need > 0:
                    added = np.zeros(len(pos), dtype=float)
                    order = np.argsort(prc, kind="mergesort")

                    while need > 1e-9:
                        progressed = False

                        tail_added = np.cumsum(added)
                        future_soc = base + tail_added  # SOC at each step with current plan

                        for k in order:
                            if need <= 1e-9:
                                break

                            max_here = slot_max_kwh - added[k]
                            if max_here <= 1e-12:
                                continue

                            # Adding x at slot k increases SOC for all j>=k by x
                            headroom = (bess_capacity_kwh - future_soc[k:]).min()
                            if headroom <= 1e-12:
                                continue

                            x = min(need, max_here, headroom)
                            if x <= 1e-12:
                                continue

                            added[k] += x
                            need -= x
                            progressed = True

                            # update cached future_soc tail quickly
                            future_soc[k:] += x

                            if need <= 1e-9:
                                break

                        if not progressed:
                            print(f"Unable to reach target at checkpoint {cp_utc}. Missing {need:.2f} kWh.")
                            break

                    charge_grid.iloc[pos] = added
                    soc_now = soc_at_cp_baseline + added.sum()
                else:
                    soc_now = soc_at_cp_baseline

                soc_now = min(max(soc_now, 0.0), bess_capacity_kwh)
                prev_cp = cp_utc

            # Full SOC trace for output
            s = float(start_soc_kwh)
            for i in range(len(idx)):
                s = s + float(charge_grid.iat[i]) - float(discharge_kwh.iat[i])
                # clamp for output (if you prefer raising on violation, replace with raise)
                soc.iat[i] = min(max(s, 0.0), bess_capacity_kwh)

            return charge_grid, soc

        # Start SOC in kWh: interpret start_soc as fraction if <=1.0, else assume already kWh
        if start_soc <= 1.0:
            start_soc_kwh = float(start_soc) * float(bess_capacity)
        else:
            start_soc_kwh = float(start_soc)

        daily_energy_kwh_total = (float(ev_size_n) + float(ev_size_d)) * int(ev_number)

        charge_grid_kwh, soc_kwh = plan_bess_charging_to_target_at_ev_start(
            discharge_kwh=discharge_kwh,
            prices=prices,
            ev_start=ev_start,
            daily_energy_kwh_total=daily_energy_kwh_total,
            bess_capacity_kwh=bess_capacity,
            bess_charge_power_kw=station_power_kw,
            start_soc_kwh=min(bess_capacity, max(start_soc_kwh, daily_energy_kwh_total * 1.1)),
            safety_factor=1.1,
            price_col="price_buy",
            step_hours=step_hours,
        )

        df_calc[out_col].values[:] = charge_grid_kwh.values
        df_calc["capacity_kwh_load_from_battery"] = charge_grid_kwh.values
        df_calc["capacity_kwh_load_from_battery_soc"] = soc_kwh.values

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_max_kw = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .max()
                * 4  # kWh/15min -> kW
        )

        totals = {
            "kwh_grid_import_total": f'{float(df_calc["consumption_grid_kwh"].sum()):.0f} kWh',
        }

        self.energy_movement_totals['EV-battery'] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode + "_load_battery"] = dict_results
        self.results_overview[mode + "_load_battery"] = self.costs_profits_fees_overview(dict_results)

        return

    def mode_charge_ev_from_battery_only_night(self, ev_number, ev_size_n, ev_size_d, ev_start, ev_stop,
                                               station_power_kw, bess_capacity, load_profile_type,
                                               production_profile_type, start_soc=1.0):
        """
        EV charging
        """

        mode = "mode_charge_ev_from_battery"
        out_col = "consumption_grid_kwh"

        df_calc = pd.DataFrame(index=self.df_consumption.index)
        if production_profile_type == "Keine Produktion":
            df_calc[out_col] = (self.df_consumption["consumption_kwh"])
        else:
            df_calc[out_col] = (self.df_consumption["consumption_kwh"].to_numpy() - self.df_production[
                "production_kwh"].to_numpy())

        df_charge = df_calc[out_col].copy()
        if load_profile_type == "Kein Verbrauch" and production_profile_type == "Keine Produktion":
            df_charge.loc[:] = 0.0

        if not isinstance(df_charge.index, pd.DatetimeIndex):
            df_charge.index = pd.to_datetime(df_charge.index)

        df_charge = df_charge.sort_index()

        tz = df_charge.index.tz

        ev_start_time = self._float_hour_to_time(ev_start)

        step_hours = 0.25  # 15 minutes

        step_energy_kwh_full = float(station_power_kw) * step_hours
        daily_energy_kwh = (float(ev_size_n) + float(ev_size_d)) * int(ev_number)

        days = df_charge.index.normalize().unique().sort_values()

        charger_free_ts = df_charge.index.min()

        idx = df_charge.index
        if load_profile_type == "Kein Verbrauch":
            for day_midnight in days:
                request_ts = pd.Timestamp.combine(day_midnight.date(), ev_start_time)
                if tz is not None and request_ts.tzinfo is None:
                    request_ts = request_ts.tz_localize(tz)

                start_ts = max(request_ts, charger_free_ts)

                if start_ts > idx.max():
                    break

                remaining_kwh = daily_energy_kwh

                pos = idx.searchsorted(start_ts, side="left")

                while remaining_kwh > 0.0:
                    if pos >= len(idx):
                        print(
                            f"Ran out of data while charging. Still missing {remaining_kwh:.2f} kWh. "
                            f"Last timestamp in data: {idx.max()}."
                        )
                        remaining_kwh = 0.0
                        break

                    t = idx[pos]

                    if remaining_kwh >= step_energy_kwh_full:
                        df_charge.iloc[pos] += step_energy_kwh_full
                        remaining_kwh -= step_energy_kwh_full
                    else:
                        df_charge.iloc[pos] += remaining_kwh
                        remaining_kwh = 0.0

                    pos += 1
                charger_free_ts = idx[pos] if pos < len(idx) else idx.max() + pd.Timedelta(minutes=15)

        df_calc[out_col].values[:] = df_charge.values
        if production_profile_type == "Keine Produktion":
            df_calc["production_grid_kwh"] = (-self.df_consumption["consumption_kwh"]).clip(lower=0)
        else:
            df_calc["production_grid_kwh"] = (self.df_production["production_kwh"].to_numpy() - self.df_consumption[
                "consumption_kwh"].to_numpy()).clip(lower=0)

        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode + "_current_version"] = dict_results
        self.results_overview[mode + "_current_version"] = self.costs_profits_fees_overview(dict_results)

        def localize_vienna_robust(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
            # Ensure naive datetime index
            if not isinstance(idx, pd.DatetimeIndex):
                idx = pd.to_datetime(idx)

            if idx.tz is not None:
                # already tz-aware
                return idx

            # Sort to make "first/second occurrence" meaningful
            idx = idx.sort_values()

            # Build ambiguous flags for tz_localize:
            # True = DST, False = standard time
            ambiguous = np.zeros(len(idx), dtype=bool)

            # Find duplicated local times (these are the fall-back hour duplicates)
            dup_mask = idx.duplicated(keep=False)
            if dup_mask.any():
                # For each duplicated timestamp value, mark first as DST=True, rest False
                dup_vals = idx[dup_mask]
                # group positions by value
                for ts in dup_vals.unique():
                    pos = np.where(idx == ts)[0]
                    if len(pos) >= 2:
                        ambiguous[pos[0]] = True  # first occurrence -> DST
                        # others remain False (standard time)

            # Localize with explicit ambiguity handling and handle spring-forward gaps
            return idx.tz_localize("Europe/Vienna", ambiguous=ambiguous, nonexistent="shift_forward")

        def add_occurrence_level(obj: pd.DataFrame | pd.Series, time_name="time"):
            idx = obj.index
            if not isinstance(idx, pd.DatetimeIndex):
                idx = pd.to_datetime(idx)

            # IMPORTANT: preserve original order; do NOT sort here
            occ = pd.Series(np.arange(len(idx)), index=idx).groupby(level=0).cumcount().to_numpy()

            out = obj.copy()
            out.index = pd.MultiIndex.from_arrays([idx, occ], names=[idx.name or time_name, "occ"])
            return out

        charge_shift = df_charge.copy()
        charge_shift.index = localize_vienna_robust(charge_shift.index).tz_convert("UTC")

        prices_df_utc = self.day_ahead_price[["price_buy", "price_sell"]].copy()
        prices_df_utc.index = localize_vienna_robust(prices_df_utc.index).tz_convert("UTC")

        # --- build MultiIndex versions (keeps both DST occurrences, no dropping) ---
        charge_mi = add_occurrence_level(charge_shift)
        prices_mi = add_occurrence_level(prices_df_utc)

        # --- align prices to charging index (now unique because of (time, occ)) ---
        prices = prices_mi.reindex(charge_mi.index)

        def _get_time_index(obj):
            """Return a DatetimeIndex of timestamps even if obj has a MultiIndex (time, occ)."""
            idx = obj.index
            if isinstance(idx, pd.MultiIndex):
                return pd.DatetimeIndex(idx.get_level_values(0))
            return pd.DatetimeIndex(idx)

        def shift_ev_charging_to_cheapest(
                charge_shift,  # Series (kW) with 15-min steps; can be MultiIndex (time, occ)
                prices,  # DataFrame with columns price_buy/price_sell; same index structure as charge_shift
                ev_start: float,  # e.g. 20.0
                ev_stop: float,  # e.g. 8.0 (means next day 08:00)
                ev_number: int,
                ev_size_n: float,  # kWh per EV
                station_power_kw: float = station_power_kw,
                price_col: str = "price_buy",
                local_tz: str = "Europe/Vienna",
        ):
            """
            For each local day D:
            - schedule E_day = ev_number*ev_size_n kWh within [D@ev_start, (D+1)@ev_stop)
            - choose cheapest slots by price_col
            Returns a new Series with same index as charge_shift, containing kW per 15-min slot.
            """

            # --- prep / checks ---
            if price_col not in prices.columns:
                raise ValueError(f"prices must contain column '{price_col}'")

            idx_time = _get_time_index(charge_shift)
            if idx_time.tz is None:
                raise ValueError("charge_shift timestamps must be tz-aware (you converted to UTC earlier).")

            # Ensure aligned index structures (important)
            if not charge_shift.index.equals(prices.index):
                raise ValueError(
                    "charge_shift and prices must have identical indexes (including MultiIndex structure).")

            step_hours = 0.25
            e_slot_max = station_power_kw * step_hours  # kWh per slot at full power
            e_day = float(ev_size_n) * int(ev_number)

            # output (kW profile)
            shifted = charge_shift.copy()
            shifted.loc[:] = 0.0

            # --- build a working table for sorting within windows ---
            work = pd.DataFrame({
                "kw": 0.0,
                "price": prices[price_col].to_numpy()
            }, index=charge_shift.index)

            # local day labels (based on timestamp level)
            local_times = idx_time.tz_convert(local_tz)
            local_days = pd.DatetimeIndex(local_times.normalize().unique()).sort_values()

            # helper: convert float hour to (hour, minute)
            def float_hour_to_hm(x):
                total_minutes = int(round(float(x) * 60))
                h = total_minutes // 60
                m = total_minutes % 60
                if m % 15 != 0:
                    raise ValueError("ev_start/ev_stop must align to 15-min steps (e.g. 20, 20.25, 20.5, 20.75)")
                return h, m

            start_h, start_m = float_hour_to_hm(ev_start)
            stop_h, stop_m = float_hour_to_hm(ev_stop)

            # --- schedule day by day ---
            for d in local_days:
                # window is always from day D start to day D+1 stop (as you requested)
                start_local = pd.Timestamp(d.date()).tz_localize(local_tz) + pd.Timedelta(hours=start_h,
                                                                                          minutes=start_m)
                stop_local = (pd.Timestamp(d.date()).tz_localize(local_tz) + pd.Timedelta(days=1)
                              + pd.Timedelta(hours=stop_h, minutes=stop_m))

                start_utc = start_local.tz_convert("UTC")
                stop_utc = stop_local.tz_convert("UTC")

                # select rows whose UTC timestamp (level0) is within window
                in_window = (idx_time >= start_utc) & (idx_time < stop_utc)
                if not in_window.any():
                    continue

                window_idx = work.index[in_window]
                window_prices = work.loc[window_idx, "price"]

                # capacity check: do we have enough time to deliver energy?
                max_deliverable = len(window_idx) * e_slot_max
                if max_deliverable + 1e-9 < e_day:
                    print("There is not enough time to charge all EVs")
                    return shifted

                # pick cheapest slots
                sorted_idx = window_prices.sort_values(kind="mergesort").index  # stable sort

                remaining = e_day
                for ix in sorted_idx:
                    if remaining <= 1e-12:
                        break
                    if remaining >= e_slot_max:
                        shifted.loc[ix] = station_power_kw
                        remaining -= e_slot_max
                    else:
                        shifted.loc[ix] = remaining / step_hours  # partial kW in last slot
                        remaining = 0.0

            return shifted

        shifted = shift_ev_charging_to_cheapest(
            charge_shift=charge_mi,  # or charge_shift if you didn't MultiIndex it
            prices=prices,  # aligned to same index already
            ev_start=ev_start,
            ev_stop=ev_stop,
            ev_number=ev_number,
            ev_size_n=ev_size_n + ev_size_d,
            station_power_kw=station_power_kw,
            price_col="price_buy",
        )

        shifted *= step_hours

        df_calc[out_col].values[:] = shifted.values
        df_calc["capacity_kwh"] = shifted.values
        df_calc["capacity_kwh_current_state"] = df_charge.values
        if production_profile_type == "Keine Produktion":
            df_calc["production_grid_kwh"] = (-self.df_consumption["consumption_kwh"]).clip(lower=0)
        else:
            df_calc["production_grid_kwh"] = (self.df_production["production_kwh"].to_numpy() - self.df_consumption[
                "consumption_kwh"].to_numpy()).clip(lower=0)

        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode + "_load_shift"] = dict_results
        self.results_overview[mode + "_load_shift"] = self.costs_profits_fees_overview(dict_results)

        charge_battery = df_charge.copy()
        charge_battery.index = localize_vienna_robust(charge_battery.index).tz_convert("UTC")
        charge_mi = add_occurrence_level(charge_battery)

        discharge_kwh = charge_mi

        def _float_hour_to_hm(x: float):
            total_minutes = int(round(float(x) * 60))
            h = total_minutes // 60
            m = total_minutes % 60
            if m % 15 != 0:
                raise ValueError("ev_start must align to 15-minute steps (e.g. 20, 20.25, 20.5, 20.75)")
            return h, m

        def plan_bess_charging_to_target(
                discharge_kwh: pd.Series,  # EV discharge from BESS, kWh per 15-min slot (>=0)
                prices: pd.DataFrame,  # must align exactly to discharge_kwh.index; use price_buy
                ev_start: float,  # e.g. 20.0
                daily_energy_kwh: float,  # ev_number * ev_size_n
                bess_capacity_kwh: float,  # total capacity
                bess_charge_power_kw: float,  # max grid->BESS charging power
                start_soc_kwh: float,  # initial SOC at series start
                safety_factor: float,  # target = daily_energy_kwh * safety_factor
                price_col: str,
                step_hours: float,
                local_tz: str = "Europe/Vienna",
        ):
            """
            Returns:
            charge_grid_kwh: Series (kWh per 15-min) with same index as discharge_kwh
            soc_kwh: Series (SOC after applying charge/discharge for each step) same index

            Guarantees (if feasible):
            SOC at each local-day ev_start >= daily_energy_kwh * safety_factor
            0 <= SOC <= bess_capacity_kwh always
            """

            if not discharge_kwh.index.equals(prices.index):
                raise ValueError("discharge_kwh and prices must have identical index (including MultiIndex levels).")
            if price_col not in prices.columns:
                raise ValueError(f"prices must contain '{price_col}'")

            idx = discharge_kwh.index
            if not isinstance(idx, pd.MultiIndex):
                raise ValueError("Expected MultiIndex (time, occ). Use add_occurrence_level first.")
            time_utc = pd.DatetimeIndex(idx.get_level_values(0))
            if time_utc.tz is None:
                raise ValueError("Timestamps must be tz-aware (UTC).")

            # daily checkpoints in local time (Vienna)
            time_local = time_utc.tz_convert(local_tz)
            local_days = pd.DatetimeIndex(time_local.normalize().unique()).sort_values()

            start_h, start_m = _float_hour_to_hm(ev_start)
            target_kwh = float(daily_energy_kwh) * float(safety_factor)
            slot_max_kwh = float(bess_charge_power_kw) * float(step_hours)

            # outputs
            charge_grid = pd.Series(0.0, index=idx)  # kWh per slot
            soc = pd.Series(0.0, index=idx)

            # We'll process day-by-day windows: [prev_ev_start, this_ev_start)
            # First checkpoint is the first day in the data.
            # For the first day, we just ensure target at its ev_start using the window from data start -> ev_start.
            # After that, each day uses prev_ev_start -> current ev_start.
            def local_checkpoint_ts(day_local_midnight: pd.Timestamp) -> pd.Timestamp:
                return (pd.Timestamp(day_local_midnight.date()).tz_localize(local_tz) +
                        pd.Timedelta(hours=start_h, minutes=start_m)).tz_convert("UTC")

            checkpoints_utc = [local_checkpoint_ts(d) for d in local_days]

            # Helper: slice index positions by UTC time range on the time level (keeping occ)
            def window_positions(t0_utc, t1_utc):
                mask = (time_utc >= t0_utc) & (time_utc < t1_utc)
                return np.where(mask)[0]

            # start SOC
            soc_now = float(start_soc_kwh)
            if soc_now < 0 or soc_now > bess_capacity_kwh:
                raise ValueError("start_soc_kwh must be within [0, bess_capacity_kwh].")

            # We'll run through the whole index sequentially, but decide charging per window.
            data_start_utc = time_utc.min()

            prev_cp = data_start_utc
            for cp in checkpoints_utc:
                # define window [prev_cp, cp)
                pos = window_positions(prev_cp, cp)
                if pos.size == 0:
                    prev_cp = cp
                    continue

                # Pull window arrays
                dis = discharge_kwh.iloc[pos].to_numpy(dtype=float)
                prc = prices[price_col].iloc[pos].to_numpy(dtype=float)

                # Baseline SOC trajectory across the window if we do NO extra charging:
                # soc_t = soc_now - cumulative_discharge
                base = np.empty(len(pos), dtype=float)
                s = soc_now
                for i in range(len(pos)):
                    s = s - dis[i]
                    base[i] = s

                # If baseline already violates SOC >= 0, your discharge profile itself is infeasible
                if base.min() < -1e-6:
                    print("Batterie ist leer")
                    pass
                soc_at_cp_baseline = base[-1]
                need = max(0.0, target_kwh - soc_at_cp_baseline)

                if need > 0:
                    # We add charging energy into selected slots.
                    # Adding x at slot i effectively increases SOC for that slot and all later slots in the window by x.
                    # Capacity constraint: for all j>=i, base[j] + added_tail[j] <= bess_capacity_kwh
                    # We'll maintain an "added" array per slot (kWh), and a running tail-add using prefix sums.

                    added = np.zeros(len(pos), dtype=float)

                    # Sort slots by price ascending (cheapest first)
                    order = np.argsort(prc, kind="mergesort")

                    # To compute headroom efficiently, we will recompute tail headroom with current added each iteration.
                    # Window is small (<= 96 slots typically), so O(n^2) is fine and stable.
                    while need > 1e-9:
                        progressed = False

                        for k in order:
                            if need <= 1e-9:
                                break

                            # max we can add in this slot due to power limit
                            max_here = slot_max_kwh - added[k]
                            if max_here <= 1e-12:
                                continue

                            # compute tightest capacity headroom for all future times j>=k
                            # current soc at j is base[j] + sum_{i<=j} added_effect(i) but since added at i affects tail,
                            # equivalently: soc_j = base[j] + tail_added_at_j, where tail_added_at_j = sum_{i<=j} added[i].
                            # Here we need the incremental headroom if we increase added[k] by x: it increases soc_j for all j>=k by x.
                            # So x <= min_{j>=k} (bess_capacity - (base[j] + tail_added[j]))
                            # We'll compute tail_added[j] from added via cumulative sum.
                            tail_added = np.cumsum(added)
                            future_soc = base + tail_added
                            headroom = (bess_capacity_kwh - future_soc[k:]).min()

                            if headroom <= 1e-12:
                                continue

                            x = min(need, max_here, headroom)
                            if x <= 1e-12:
                                continue

                            added[k] += x
                            need -= x
                            progressed = True

                            if need <= 1e-9:
                                break

                        if not progressed:
                            # No slot can accept more energy without breaking constraints
                            raise RuntimeError(
                                f"Unable to reach target at checkpoint {cp}. Missing {need:.2f} kWh. "
                                f"Likely: bess_capacity too small or bess_charge_power too low."
                            )

                    # write scheduled charging back to global series
                    charge_grid.iloc[pos] = added

                    # update soc_now at checkpoint including added and discharge
                    soc_now = soc_at_cp_baseline + added.sum()

                else:
                    # no charging needed in this window; update SOC by baseline
                    soc_now = soc_at_cp_baseline

                # clamp tiny numeric noise
                soc_now = min(max(soc_now, 0.0), bess_capacity_kwh)

                prev_cp = cp

            # After planning, produce full SOC trace across the entire timeline
            # SOC_{t} = SOC_{t-1} + charge_grid[t] - discharge_kwh[t]
            s = float(start_soc_kwh)
            for i in range(len(idx)):
                s = s + float(charge_grid.iat[i]) - float(discharge_kwh.iat[i])
                if s < -1e-6 or s > bess_capacity_kwh + 1e-6:
                    raise RuntimeError(f"SOC violated bounds at position {i}: {s:.2f} kWh")
                soc.iat[i] = min(max(s, 0.0), bess_capacity_kwh)

            return charge_grid, soc

        daily_energy_kwh = float(ev_size_n) * int(ev_number)

        charge_grid_kwh, soc_kwh = plan_bess_charging_to_target(
            discharge_kwh=discharge_kwh,
            prices=prices,  # already aligned to charge_mi.index
            ev_start=ev_start,
            daily_energy_kwh=daily_energy_kwh,
            bess_capacity_kwh=bess_capacity,
            bess_charge_power_kw=station_power_kw,  # or separate bess power if you have it
            start_soc_kwh=min(bess_capacity, daily_energy_kwh * 1.1),  # pick something sensible
            safety_factor=1.1,
            price_col="price_buy",
            step_hours=step_hours,
        )

        # print(charge_grid_kwh)

        # for idx, row in charge_grid_kwh.items():
        #    print(idx, row)

        df_calc[out_col].values[:] = charge_grid_kwh.values
        df_calc["capacity_kwh_load_from_battery"] = charge_grid_kwh.values
        df_calc["capacity_kwh_load_from_battery_soc"] = soc_kwh.values

        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode + "_load_battery"] = dict_results
        self.results_overview[mode + "_load_battery"] = self.costs_profits_fees_overview(dict_results)

    def mode_battery_charge_management_only_prod(
            self,
            charge_soc_threshold,
            discharge_soc_threshold,
            start_soc: float = 0.0,
    ):
        mode = "Only_Production_Feed_Shifting"

        # ============================================================
        # Base frame
        # ============================================================
        idx = self.df_production.index
        df_calc = pd.DataFrame(index=idx)

        prod_arr = self.df_production["production_kwh"].to_numpy(dtype=float)
        load_arr = np.zeros(len(prod_arr), dtype=float)  # no consumption in this mode

        df_calc["production_kwh"] = prod_arr
        df_calc["consumption_kwh"] = load_arr

        surplus_prod = prod_arr.copy()
        surplus_cons = -prod_arr.copy()

        df_calc["production_surplus_kwh"] = surplus_prod
        df_calc["consumption_surplus_kwh"] = surplus_cons

        if isinstance(df_calc.index, pd.MultiIndex):
            times = pd.DatetimeIndex(df_calc.index.get_level_values(0))
        else:
            times = pd.DatetimeIndex(df_calc.index)

        # ============================================================
        # Day-ahead prices: assign by position
        # ============================================================
        da = self.day_ahead_price[["price_buy", "price_sell"]].copy()

        if len(da) < len(df_calc):
            raise ValueError(f"day_ahead_price shorter than df_calc: {len(da)} < {len(df_calc)}")
        if len(da) != len(df_calc):
            da = da.iloc[: len(df_calc)].copy()

        df_calc["price_buy"] = da["price_buy"].to_numpy(dtype=float)
        df_calc["price_sell"] = da["price_sell"].to_numpy(dtype=float)

        price_sell_arr = df_calc["price_sell"].to_numpy(dtype=float)

        # ============================================================
        # Limits
        # ============================================================
        max_kwh_15min_house = float(self.bess_power) / 4.0
        max_kwh_15min_grid = min(float(self.bess_power), float(self.site_power)) / 4.0

        ladegrenze_oben = float(self.ladegrenze_oben)
        ladegrenze_unten = float(self.ladegrenze_unten)
        bess_capacity = float(self.bess_capacity)

        # "0%" for this mode means lower battery boundary
        start_capacity = max(ladegrenze_unten, min(ladegrenze_oben, bess_capacity * float(start_soc)))

        # ============================================================
        # Output columns init
        # ============================================================
        df_calc["plan_grid_charge_kwh"] = 0.0
        df_calc["plan_grid_discharge_kwh"] = 0.0

        df_calc["production_grid_kwh"] = 0.0
        df_calc["consumption_grid_kwh"] = 0.0
        df_calc["battery_charge_kwh"] = 0.0
        df_calc["grid_charge_kwh"] = 0.0
        df_calc["grid_discharge_kwh"] = 0.0
        df_calc["capacity_kwh"] = 0.0

        df_calc["pv_to_load_kwh"] = 0.0
        df_calc["pv_to_battery_kwh"] = 0.0
        df_calc["pv_to_grid_kwh"] = 0.0
        df_calc["battery_to_load_kwh"] = 0.0
        df_calc["battery_to_grid_kwh"] = 0.0
        df_calc["grid_to_load_kwh"] = 0.0
        df_calc["grid_to_battery_kwh"] = 0.0
        df_calc["pv_curtailed_kwh"] = 0.0

        # cache columns
        c_prod_grid = df_calc.columns.get_loc("production_grid_kwh")
        c_cons_grid = df_calc.columns.get_loc("consumption_grid_kwh")
        c_batt_chg = df_calc.columns.get_loc("battery_charge_kwh")
        c_grid_chg = df_calc.columns.get_loc("grid_charge_kwh")
        c_grid_dis = df_calc.columns.get_loc("grid_discharge_kwh")
        c_cap = df_calc.columns.get_loc("capacity_kwh")

        c_pv_load = df_calc.columns.get_loc("pv_to_load_kwh")
        c_pv_batt = df_calc.columns.get_loc("pv_to_battery_kwh")
        c_pv_grid = df_calc.columns.get_loc("pv_to_grid_kwh")
        c_batt_load = df_calc.columns.get_loc("battery_to_load_kwh")
        c_batt_grid = df_calc.columns.get_loc("battery_to_grid_kwh")
        c_grid_load = df_calc.columns.get_loc("grid_to_load_kwh")
        c_grid_batt = df_calc.columns.get_loc("grid_to_battery_kwh")
        c_plan_dis = df_calc.columns.get_loc("plan_grid_discharge_kwh")
        c_pv_curtailed = df_calc.columns.get_loc("pv_curtailed_kwh")

        # ============================================================
        # Helper functions
        # ============================================================
        def get_cap_headroom(last_capacity):
            return max(0.0, ladegrenze_oben - last_capacity)

        def get_cap_available(last_capacity):
            return max(0.0, last_capacity - ladegrenze_unten)

        def get_can_charge_house(last_capacity):
            return min(max_kwh_15min_house, get_cap_headroom(last_capacity))

        def get_can_discharge_grid(last_capacity):
            return min(max_kwh_15min_grid, get_cap_available(last_capacity))

        # ============================================================
        # Operational day definition:
        # every day from 04:00 to next day 04:00
        # battery should be empty (= lower bound) at each 04:00
        # ============================================================
        cycle_key = np.array(
            [
                (ts.normalize() - pd.Timedelta(days=1)) if ts.time() < time(4, 0) else ts.normalize()
                for ts in times
            ],
            dtype="datetime64[ns]",
        )

        unique_cycles = pd.unique(cycle_key)

        # For every cycle we precompute:
        # - future charge potential from PV
        # - future better-price discharge capacity
        # - future total discharge capacity (to guarantee empty by 04:00)
        cycle_meta = {}

        for cyc in unique_cycles:
            pos = np.flatnonzero(cycle_key == cyc)
            if len(pos) == 0:
                continue

            prod_cycle = prod_arr[pos]
            sell_cycle = price_sell_arr[pos]

            # theoretical future PV charge potential after each slot
            # only limited by charge power, not by remaining capacity
            charge_potential = np.minimum(np.maximum(prod_cycle, 0.0), max_kwh_15min_house)
            future_charge_potential = np.zeros(len(pos), dtype=float)

            running = 0.0
            for j in range(len(pos) - 1, -1, -1):
                future_charge_potential[j] = running
                running += charge_potential[j]

            # future capacity in slots with strictly better price than current slot
            future_better_cap = np.zeros(len(pos), dtype=float)
            future_total_cap = np.zeros(len(pos), dtype=float)

            for j in range(len(pos)):
                future_prices = sell_cycle[j + 1:]
                better_count = int(np.sum(future_prices > sell_cycle[j]))
                remaining_count = len(pos) - j - 1

                future_better_cap[j] = better_count * max_kwh_15min_grid
                future_total_cap[j] = remaining_count * max_kwh_15min_grid

            cycle_meta[pd.Timestamp(cyc)] = {
                "positions": pos,
                "future_charge_potential": future_charge_potential,
                "future_better_cap": future_better_cap,
                "future_total_cap": future_total_cap,
                "local_index": {int(p): j for j, p in enumerate(pos)},
            }

        # ============================================================
        # Main simulation
        # Strategy:
        # 1) battery is charged only by PV
        # 2) discharge to grid when current price is good relative to remaining future prices
        # 3) always enforce empty battery by 04:00 through future_total_cap constraint
        # 4) if battery is full and price <= 0, curtail remaining PV instead of exporting
        # ============================================================
        last_capacity = start_capacity

        for i in range(len(df_calc)):
            ts = times[i]
            cyc = pd.Timestamp(cycle_key[i])
            meta = cycle_meta[cyc]
            local_j = meta["local_index"][int(i)]

            production_kwh = prod_arr[i]
            price_sell = price_sell_arr[i]

            future_charge_potential = float(meta["future_charge_potential"][local_j])
            future_better_cap = float(meta["future_better_cap"][local_j])
            future_total_cap = float(meta["future_total_cap"][local_j])

            # no load in this mode
            df_calc.iat[i, c_pv_load] = 0.0

            # --------------------------------------------------------
            # STEP 1: charge battery from PV
            # --------------------------------------------------------
            can_charge_house = get_can_charge_house(last_capacity)
            charge_from_pv = min(max(production_kwh, 0.0), can_charge_house)

            if charge_from_pv > 0:
                last_capacity += charge_from_pv
                df_calc.iat[i, c_batt_chg] += charge_from_pv
                df_calc.iat[i, c_pv_batt] += charge_from_pv

            rem_prod = max(production_kwh - charge_from_pv, 0.0)

            # --------------------------------------------------------
            # STEP 2: remaining PV goes either to grid or is curtailed
            # If battery is full and price <= 0 => curtail
            # --------------------------------------------------------
            is_full = get_cap_headroom(last_capacity) <= 1e-12

            if rem_prod > 0:
                if is_full and price_sell <= 0:
                    df_calc.iat[i, c_pv_curtailed] += rem_prod
                else:
                    df_calc.iat[i, c_prod_grid] += rem_prod
                    df_calc.iat[i, c_pv_grid] += rem_prod

            # --------------------------------------------------------
            # STEP 3: decide battery discharge into grid
            #
            # economic rule:
            # sell now if current battery + expected future PV exceeds
            # discharge capacity of future better-price slots
            #
            # hard deadline rule:
            # sell now if current battery + expected future PV exceeds
            # total remaining discharge capacity until next 04:00
            # --------------------------------------------------------
            battery_available = get_cap_available(last_capacity)

            economic_discharge_need = max(
                0.0,
                battery_available + future_charge_potential - future_better_cap,
            )

            deadline_discharge_need = max(
                0.0,
                battery_available + future_charge_potential - future_total_cap,
            )

            desired_discharge = max(economic_discharge_need, deadline_discharge_need)

            can_discharge_grid = get_can_discharge_grid(last_capacity)
            grid_discharge = min(desired_discharge, can_discharge_grid)

            if grid_discharge > 0:
                last_capacity -= grid_discharge
                df_calc.iat[i, c_batt_chg] -= grid_discharge

                df_calc.iat[i, c_prod_grid] += grid_discharge
                df_calc.iat[i, c_grid_dis] += grid_discharge
                df_calc.iat[i, c_batt_grid] += grid_discharge
                df_calc.iat[i, c_plan_dis] += grid_discharge

            # numerical safety clamp
            last_capacity = min(ladegrenze_oben, max(ladegrenze_unten, last_capacity))
            df_calc.iat[i, c_cap] = last_capacity

        # ============================================================
        # Debug checks
        # ============================================================
        df_calc["debug_capacity_above_upper"] = df_calc["capacity_kwh"] > ladegrenze_oben + 1e-9
        df_calc["debug_capacity_below_lower"] = df_calc["capacity_kwh"] < ladegrenze_unten - 1e-9

        # battery should be empty at 04:00
        mask_0400 = np.array([t.time() == time(4, 0) for t in times])
        df_calc["debug_not_empty_at_0400"] = False
        if np.any(mask_0400):
            df_calc.loc[mask_0400, "debug_not_empty_at_0400"] = (
                    df_calc.loc[mask_0400, "capacity_kwh"] > ladegrenze_unten + 1e-9
            )

        # ============================================================
        # downstream
        # ============================================================
        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_max_kw = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .max()
                * 4
        )

        totals = {
            "Gesamte Einspeisung ins Netz": f'{float(df_calc["production_grid_kwh"].sum()):.0f} kWh',
            "PV in Batterie": f'{float(df_calc["pv_to_battery_kwh"].sum()):.0f} kWh',
            "PV direkt ins Netz": f'{float(df_calc["pv_to_grid_kwh"].sum()):.0f} kWh',
            "Batterie ins Netz": f'{float(df_calc["battery_to_grid_kwh"].sum()):.0f} kWh',
            "Abgeregelte PV": f'{float(df_calc["pv_curtailed_kwh"].sum()):.0f} kWh',
        }

        self.energy_movement_totals[mode] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def mode_battery_charge_management_thomas(
            self,
            charge_soc_threshold,
            discharge_soc_threshold,
            start_soc: float = 0.5,
    ):
        mode = "Feed_shifting"

        idx = self.df_production.index
        df_calc = pd.DataFrame(index=idx)

        prod_arr = self.df_production["production_kwh"].to_numpy(dtype=float)
        load_arr = self.df_consumption["consumption_kwh"].to_numpy(dtype=float)

        if len(prod_arr) != len(load_arr):
            raise ValueError(f"Production and consumption length mismatch: {len(prod_arr)} vs {len(load_arr)}")

        df_calc["production_kwh"] = prod_arr
        df_calc["consumption_kwh"] = load_arr

        surplus_prod = prod_arr - load_arr
        surplus_cons = load_arr - prod_arr

        df_calc["production_surplus_kwh"] = surplus_prod
        df_calc["consumption_surplus_kwh"] = surplus_cons

        turn_off_value = abs(float(np.mean(surplus_cons)) * 0.33)

        if isinstance(df_calc.index, pd.MultiIndex):
            times = pd.DatetimeIndex(df_calc.index.get_level_values(0))
        else:
            times = pd.DatetimeIndex(df_calc.index)

        # --- turn_off calculation (first slot per day after 18:00 AND small deficit) ---
        day_arr = times.date
        time_arr = times.time

        cond = (np.array(time_arr) >= time(18, 0)) & (surplus_cons < turn_off_value)
        turn_off = np.zeros(len(df_calc), dtype=int)

        unique_days = pd.unique(day_arr)
        for d in unique_days:
            mask_d = (day_arr == d)
            pos_candidates = np.flatnonzero(mask_d & cond)
            if len(pos_candidates) > 0:
                turn_off[pos_candidates[0]] = 1

        df_calc["turn_off"] = turn_off

        # --- Day-ahead prices ---
        da = self.day_ahead_price[["price_buy", "price_sell"]].copy()

        if len(da) < len(df_calc):
            raise ValueError(f"day_ahead_price shorter than df_calc: {len(da)} < {len(df_calc)}")
        if len(da) != len(df_calc):
            da = da.iloc[: len(df_calc)].copy()

        df_calc["price_buy"] = da["price_buy"].to_numpy()
        df_calc["price_sell"] = da["price_sell"].to_numpy()

        # ============================================================
        # POWER LIMITS (kWh per 15-min)
        #   - house side uses full BESS power
        #   - grid <-> battery uses min(bess_power, site_power)
        # ============================================================
        max_kwh_15min_house = float(self.bess_power) / 4.0
        max_kwh_15min_grid = min(float(self.bess_power), float(self.site_power)) / 4.0

        ladegrenze_oben = float(self.ladegrenze_oben)
        ladegrenze_unten = float(self.ladegrenze_unten)
        bess_capacity = float(self.bess_capacity)

        def next_morning_0700(ts):
            next_day = (ts + pd.Timedelta(days=1)).date()
            return pd.Timestamp(datetime.combine(next_day, time(7, 0)))

        turn_off_pos = np.flatnonzero(df_calc["turn_off"].to_numpy(dtype=int) == 1)
        idx_values = times.to_numpy()

        # ------------------------------------------------------------------
        # FALLBACK: not enough intervals -> basic self-consumption behavior
        # ------------------------------------------------------------------
        if len(turn_off_pos) < 2:
            df_calc["plan_grid_charge_kwh"] = 0.0
            df_calc["plan_grid_discharge_kwh"] = 0.0
            df_calc["production_grid_kwh"] = 0.0
            df_calc["consumption_grid_kwh"] = 0.0
            df_calc["battery_charge_kwh"] = 0.0
            df_calc["grid_charge_kwh"] = 0.0
            df_calc["grid_discharge_kwh"] = 0.0
            df_calc["capacity_kwh"] = 0.0
            df_calc["pv_to_load_kwh"] = 0.0
            df_calc["pv_to_battery_kwh"] = 0.0
            df_calc["pv_to_grid_kwh"] = 0.0
            df_calc["battery_to_load_kwh"] = 0.0
            df_calc["battery_to_grid_kwh"] = 0.0
            df_calc["grid_to_load_kwh"] = 0.0
            df_calc["grid_to_battery_kwh"] = 0.0

            c_prod_grid = df_calc.columns.get_loc("production_grid_kwh")
            c_cons_grid = df_calc.columns.get_loc("consumption_grid_kwh")
            c_batt_chg = df_calc.columns.get_loc("battery_charge_kwh")
            c_cap = df_calc.columns.get_loc("capacity_kwh")
            c_pv_load = df_calc.columns.get_loc("pv_to_load_kwh")
            c_pv_batt = df_calc.columns.get_loc("pv_to_battery_kwh")
            c_pv_grid = df_calc.columns.get_loc("pv_to_grid_kwh")
            c_batt_load = df_calc.columns.get_loc("battery_to_load_kwh")
            c_grid_load = df_calc.columns.get_loc("grid_to_load_kwh")
            c_grid_batt = df_calc.columns.get_loc("grid_to_battery_kwh")

            last_capacity = bess_capacity * float(start_soc)

            for i in range(len(df_calc)):
                production_kwh = prod_arr[i]
                consumption_kwh = load_arr[i]
                surplus = surplus_prod[i]

                cap_headroom = ladegrenze_oben - last_capacity
                cap_available = last_capacity - ladegrenze_unten

                can_charge_house = max(0.0, min(max_kwh_15min_house, cap_headroom))
                can_discharge_house = max(0.0, min(max_kwh_15min_house, cap_available))

                if surplus > 0:
                    df_calc.iat[i, c_pv_load] = consumption_kwh
                    charge_from_pv = min(surplus, can_charge_house)
                    if charge_from_pv > 0:
                        last_capacity += charge_from_pv
                        df_calc.iat[i, c_batt_chg] += charge_from_pv
                        df_calc.iat[i, c_pv_batt] += charge_from_pv
                    rem_surplus = surplus - charge_from_pv
                    if rem_surplus > 0:
                        df_calc.iat[i, c_prod_grid] += rem_surplus
                        df_calc.iat[i, c_pv_grid] += rem_surplus
                elif surplus < 0:
                    df_calc.iat[i, c_pv_load] = production_kwh
                    deficit = -surplus
                    discharge_to_load = min(deficit, can_discharge_house)
                    if discharge_to_load > 0:
                        last_capacity -= discharge_to_load
                        df_calc.iat[i, c_batt_chg] -= discharge_to_load
                        df_calc.iat[i, c_batt_load] += discharge_to_load
                    rem_deficit = deficit - discharge_to_load
                    if rem_deficit > 0:
                        df_calc.iat[i, c_cons_grid] += rem_deficit
                        df_calc.iat[i, c_grid_load] += rem_deficit
                else:
                    df_calc.iat[i, c_pv_load] = consumption_kwh

                df_calc.iat[i, c_cap] = last_capacity

            self.costs_profits_15min(df_calc)
            df_calc = self.fees_15min(df_calc)
            fees_1m = self.fees_1m(df_calc)
            fees_1y = self.fees_1y(df_calc)

            if isinstance(df_calc.index, pd.MultiIndex):
                df_tmp = df_calc.copy()
                df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
            else:
                df_tmp = df_calc
            monthly_max_kw = (
                    df_tmp["consumption_grid_kwh"]
                    .groupby(pd.Grouper(freq="ME"))
                    .max() * 4
            )

            totals = {
                "kwh_grid_import_total": f'{float(df_calc["consumption_grid_kwh"].sum()):.0f} kWh',
                "kwh_grid_export_total": f'{float(df_calc["production_grid_kwh"].sum()):.0f} kWh',
                "kwh_grid_to_load": f'{float(df_calc["grid_to_load_kwh"].sum()):.0f} kWh',
                "kwh_grid_to_battery_cheap_charge": f'{float(df_calc["grid_to_battery_kwh"].sum()):.0f} kWh',
                "kwh_pv_to_load": f'{float(df_calc["pv_to_load_kwh"].sum()):.0f} kWh',
                "kwh_pv_to_battery": f'{float(df_calc["pv_to_battery_kwh"].sum()):.0f} kWh',
                "kwh_pv_to_grid": f'{float(df_calc["pv_to_grid_kwh"].sum()):.0f} kWh',
                "kwh_battery_to_load": f'{float(df_calc["battery_to_load_kwh"].sum()):.0f} kWh',
                "kwh_battery_to_grid_high_discharge": f'{float(df_calc["battery_to_grid_kwh"].sum()):.0f} kWh',
            }

            self.energy_movement_totals["Batterie Feed-Shifting"] = totals
            self.energy_movement_max[mode] = monthly_max_kw

            dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
            self.results_dict[mode] = dict_results
            self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)
            return

        # ------------------------------------------------------------------
        # INTERVALS
        # ------------------------------------------------------------------
        interval_starts_pos = turn_off_pos[:-1]
        interval_ends_pos = turn_off_pos[1:]

        interval_sum = []
        for s_pos, e_pos in zip(interval_starts_pos, interval_ends_pos):
            interval_sum.append(float(np.sum(surplus_cons[s_pos:e_pos])))

        # --- Planning arrays ---
        plan_grid_charge = np.zeros(len(df_calc), dtype=float)
        plan_grid_discharge = np.zeros(len(df_calc), dtype=float)

        price_buy_arr = df_calc["price_buy"].to_numpy(dtype=float)
        price_sell_arr = df_calc["price_sell"].to_numpy(dtype=float)

        # ------------------------------------------------------------------
        # Monats-Maximum aus Ist-Zustand: harte Obergrenze Netzbezug pro Slot
        # MUSS vor den Planungsschleifen stehen!
        # ------------------------------------------------------------------
        if "Ist_Zustand" not in self.energy_movement_max:
            raise ValueError("mode_no_battery() muss vor Feed-Shifting ausgeführt werden.")
        _monthly_max_kw = self.energy_movement_max["Ist_Zustand"]
        _slot_periods = times.to_period("M")
        _fallback = float(_monthly_max_kw.max())
        monthly_thresh_kwh = np.array([
            _monthly_max_kw.get(p, _fallback) / 4.0
            for p in _slot_periods
        ], dtype=float)

        # ------------------------------------------------------------------
        # PLAN GRID CHARGE
        # Cheap slots between turn_off and next 07:00 — but only where
        # Standortlast + Batterieladung <= Monatsmaximum (slot_headroom)
        # ------------------------------------------------------------------
        for i in range(1, len(interval_starts_pos)):
            start_pos = interval_starts_pos[i]
            start_ts = times[start_pos]
            end_0700_ts = next_morning_0700(start_ts)

            need_kwh = float(interval_sum[i - 1])
            if need_kwh <= 0:
                continue

            mask_window = (idx_values >= np.datetime64(start_ts)) & (idx_values < np.datetime64(end_0700_ts))
            window_pos = np.flatnonzero(mask_window)
            if len(window_pos) == 0:
                continue

            pb = price_buy_arr[window_pos]
            order = np.argsort(np.nan_to_num(pb, nan=np.inf))
            sorted_pos = window_pos[order]

            remaining = need_kwh
            for p in sorted_pos:
                if remaining <= 0:
                    break
                # Headroom: wie viel darf noch über den Zählpunkt fließen?
                slot_headroom = max(0.0, monthly_thresh_kwh[p] - surplus_cons[p])
                alloc = min(max_kwh_15min_grid, remaining, slot_headroom)
                if alloc <= 0:
                    continue  # Slot zu voll — überspringen
                plan_grid_charge[p] += alloc
                remaining -= alloc

        # ------------------------------------------------------------------
        # PLAN GRID DISCHARGE
        # ------------------------------------------------------------------
        for i in range(len(interval_starts_pos)):
            this_sum = float(interval_sum[i])
            if this_sum >= 0:
                continue
            if i == 0:
                continue

            prev_sum = float(interval_sum[i - 1])
            if prev_sum >= 0:
                continue
            need_discharge_kwh = abs(prev_sum)

            prev_start = interval_starts_pos[i - 1]
            prev_end = interval_ends_pos[i - 1]
            prev_slice = slice(prev_start, prev_end)

            prev_neg_mask = surplus_cons[prev_slice] < 0
            if np.any(prev_neg_mask):
                first_neg_rel = int(np.argmax(prev_neg_mask))
                first_neg_pos = prev_start + first_neg_rel
                cutoff_clock = times[first_neg_pos].time()
                use_cutoff = True
            else:
                cutoff_clock = None
                use_cutoff = False

            cur_start = interval_starts_pos[i]
            cur_end = interval_ends_pos[i]
            cur_positions = np.arange(cur_start, cur_end, dtype=int)
            if len(cur_positions) == 0:
                continue

            if use_cutoff:
                cur_positions = np.array(
                    [p for p in cur_positions if times[p].time() <= cutoff_clock], dtype=int
                )
                if len(cur_positions) == 0:
                    continue

            cur_positions = cur_positions[plan_grid_charge[cur_positions] <= 0]
            if len(cur_positions) == 0:
                continue

            ps = price_sell_arr[cur_positions]
            order = np.argsort(np.nan_to_num(ps, nan=-np.inf))[::-1]
            sorted_pos = cur_positions[order]

            remaining = need_discharge_kwh
            for p in sorted_pos:
                if remaining <= 0:
                    break
                alloc = min(max_kwh_15min_grid, remaining)
                plan_grid_discharge[p] += alloc
                remaining -= alloc

        df_calc["plan_grid_charge_kwh"] = plan_grid_charge
        df_calc["plan_grid_discharge_kwh"] = plan_grid_discharge

        # --- Output columns init ---
        df_calc["production_grid_kwh"] = 0.0
        df_calc["consumption_grid_kwh"] = 0.0
        df_calc["battery_charge_kwh"] = 0.0
        df_calc["grid_charge_kwh"] = 0.0
        df_calc["grid_discharge_kwh"] = 0.0
        df_calc["capacity_kwh"] = 0.0
        df_calc["pv_to_load_kwh"] = 0.0
        df_calc["pv_to_battery_kwh"] = 0.0
        df_calc["pv_to_grid_kwh"] = 0.0
        df_calc["battery_to_load_kwh"] = 0.0
        df_calc["battery_to_grid_kwh"] = 0.0
        df_calc["grid_to_load_kwh"] = 0.0
        df_calc["grid_to_battery_kwh"] = 0.0

        c_prod_grid = df_calc.columns.get_loc("production_grid_kwh")
        c_cons_grid = df_calc.columns.get_loc("consumption_grid_kwh")
        c_batt_chg = df_calc.columns.get_loc("battery_charge_kwh")
        c_grid_chg = df_calc.columns.get_loc("grid_charge_kwh")
        c_grid_dis = df_calc.columns.get_loc("grid_discharge_kwh")
        c_cap = df_calc.columns.get_loc("capacity_kwh")
        c_pv_load = df_calc.columns.get_loc("pv_to_load_kwh")
        c_pv_batt = df_calc.columns.get_loc("pv_to_battery_kwh")
        c_pv_grid = df_calc.columns.get_loc("pv_to_grid_kwh")
        c_batt_load = df_calc.columns.get_loc("battery_to_load_kwh")
        c_batt_grid = df_calc.columns.get_loc("battery_to_grid_kwh")
        c_grid_load = df_calc.columns.get_loc("grid_to_load_kwh")
        c_grid_batt = df_calc.columns.get_loc("grid_to_battery_kwh")
        c_plan_chg = df_calc.columns.get_loc("plan_grid_charge_kwh")
        c_plan_dis = df_calc.columns.get_loc("plan_grid_discharge_kwh")

        last_capacity = bess_capacity * float(start_soc)

        # ------------------------------------------------------------------
        # MAIN SIMULATION LOOP
        # ------------------------------------------------------------------
        for i in range(len(df_calc)):
            consumption_kwh = load_arr[i]
            surplus = surplus_prod[i]

            cap_headroom = ladegrenze_oben - last_capacity
            cap_available = last_capacity - ladegrenze_unten

            can_charge_house = max(0.0, min(max_kwh_15min_house, cap_headroom))
            can_discharge_house = max(0.0, min(max_kwh_15min_house, cap_available))
            can_charge_grid = max(0.0, min(max_kwh_15min_grid, cap_headroom))
            can_discharge_grid = max(0.0, min(max_kwh_15min_grid, cap_available))

            # 1) PV -> Load
            if surplus > 0:
                df_calc.iat[i, c_pv_load] = consumption_kwh
                charge_from_pv = min(surplus, can_charge_house)
                if charge_from_pv > 0:
                    last_capacity += charge_from_pv
                    df_calc.iat[i, c_batt_chg] += charge_from_pv
                    df_calc.iat[i, c_pv_batt] += charge_from_pv
                rem_surplus = surplus - charge_from_pv
                if rem_surplus > 0:
                    df_calc.iat[i, c_prod_grid] += rem_surplus
                    df_calc.iat[i, c_pv_grid] += rem_surplus

            elif surplus < 0:
                production_kwh = prod_arr[i]
                df_calc.iat[i, c_pv_load] = production_kwh
                deficit = -surplus
                discharge_to_load = min(deficit, can_discharge_house)
                if discharge_to_load > 0:
                    last_capacity -= discharge_to_load
                    df_calc.iat[i, c_batt_chg] -= discharge_to_load
                    df_calc.iat[i, c_batt_load] += discharge_to_load
                rem_deficit = deficit - discharge_to_load
                if rem_deficit > 0:
                    df_calc.iat[i, c_cons_grid] += rem_deficit
                    df_calc.iat[i, c_grid_load] += rem_deficit

            else:
                df_calc.iat[i, c_pv_load] = consumption_kwh

            # 2) Planned grid charge (GRID LIMIT + HEADROOM)
            planned_grid_charge = float(df_calc.iat[i, c_plan_chg])
            if planned_grid_charge > 0 and can_charge_grid > 0:
                current_grid_draw = df_calc.iat[i, c_cons_grid]
                headroom_kwh = max(0.0, monthly_thresh_kwh[i] - current_grid_draw)
                grid_charge = min(planned_grid_charge, can_charge_grid, headroom_kwh)
                if grid_charge > 0:
                    last_capacity += grid_charge
                    df_calc.iat[i, c_batt_chg] += grid_charge
                    df_calc.iat[i, c_cons_grid] += grid_charge
                    df_calc.iat[i, c_grid_chg] += grid_charge
                    df_calc.iat[i, c_grid_batt] += grid_charge

            # 3) Planned grid discharge (GRID LIMIT)
            planned_grid_discharge = float(df_calc.iat[i, c_plan_dis])
            if planned_grid_discharge > 0 and can_discharge_grid > 0:
                grid_discharge = min(planned_grid_discharge, can_discharge_grid)
                if grid_discharge > 0:
                    last_capacity -= grid_discharge
                    df_calc.iat[i, c_batt_chg] -= grid_discharge
                    df_calc.iat[i, c_prod_grid] += grid_discharge
                    df_calc.iat[i, c_grid_dis] += grid_discharge
                    df_calc.iat[i, c_batt_grid] += grid_discharge

            df_calc.iat[i, c_cap] = last_capacity

        # --- downstream ---
        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_max_kw = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .max() * 4
        )

        totals = {
            "Gesamter Verbrauch vom Netz": f'{float(df_calc["consumption_grid_kwh"].sum()):.0f} kWh',
            "Gesamte Einspeisung ins Netz": f'{float(df_calc["production_grid_kwh"].sum()):.0f} kWh',
            "Restbezug vom Netz": f'{float(df_calc["grid_to_load_kwh"].sum()):.0f} kWh',
            "Verbrauch der Batterie aus dem Netz": f'{float(df_calc["grid_to_battery_kwh"].sum()):.0f} kWh',
            "Direktverbrauch aus PV": f'{float(df_calc["pv_to_load_kwh"].sum()):.0f} kWh',
            "Batterie laden mit PV": f'{float(df_calc["pv_to_battery_kwh"].sum()):.0f} kWh',
            "Überschusseinspeißung aus PV": f'{float(df_calc["pv_to_grid_kwh"].sum()):.0f} kWh',
            "Verbrauch aus der Batterie": f'{float(df_calc["battery_to_load_kwh"].sum()):.0f} kWh',
            "Entladung der Batterie ins Netz": f'{float(df_calc["battery_to_grid_kwh"].sum()):.0f} kWh',
        }

        df_calc["profit_Verkauf_am_Standort_(GEA)"] = np.nan
        df_calc.iloc[0, df_calc.columns.get_loc("profit_Verkauf_am_Standort_(GEA)")] = (
                (float(df_calc["pv_to_load_kwh"].sum()) + float(df_calc["battery_to_load_kwh"].sum()))
                * self.price_sell_gea
        )

        self.energy_movement_totals["Batterie Feed-Shifting"] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def mode_battery_charge_management_thomas_all_batterie_power(
            self,
            charge_soc_threshold,
            discharge_soc_threshold,
            start_soc: float = 0.5,
    ):
        mode = "Feed_shifting"

        idx = self.df_production.index
        df_calc = pd.DataFrame(index=idx)

        prod_arr = self.df_production["production_kwh"].to_numpy(dtype=float)
        load_arr = self.df_consumption["consumption_kwh"].to_numpy(dtype=float)

        if len(prod_arr) != len(load_arr):
            raise ValueError(f"Production and consumption length mismatch: {len(prod_arr)} vs {len(load_arr)}")

        df_calc["production_kwh"] = prod_arr
        df_calc["consumption_kwh"] = load_arr

        surplus_prod = prod_arr - load_arr
        surplus_cons = load_arr - prod_arr

        df_calc["production_surplus_kwh"] = surplus_prod
        df_calc["consumption_surplus_kwh"] = surplus_cons

        turn_off_value = abs(float(np.mean(surplus_cons)) * 0.33)

        if isinstance(df_calc.index, pd.MultiIndex):
            times = pd.DatetimeIndex(df_calc.index.get_level_values(0))
        else:
            times = pd.DatetimeIndex(df_calc.index)

        # --- turn_off calculation (first slot per day after 18:00 AND small deficit) ---
        day_arr = times.date
        time_arr = times.time

        cond = (np.array(time_arr) >= time(18, 0)) & (surplus_cons < turn_off_value)
        turn_off = np.zeros(len(df_calc), dtype=int)

        unique_days = pd.unique(day_arr)
        for d in unique_days:
            mask_d = (day_arr == d)
            pos_candidates = np.flatnonzero(mask_d & cond)
            if len(pos_candidates) > 0:
                turn_off[pos_candidates[0]] = 1

        df_calc["turn_off"] = turn_off

        # --- Day-ahead prices ---
        da = self.day_ahead_price[["price_buy", "price_sell"]].copy()

        if len(da) < len(df_calc):
            raise ValueError(f"day_ahead_price shorter than df_calc: {len(da)} < {len(df_calc)}")
        if len(da) != len(df_calc):
            da = da.iloc[: len(df_calc)].copy()

        df_calc["price_buy"] = da["price_buy"].to_numpy()
        df_calc["price_sell"] = da["price_sell"].to_numpy()

        # ============================================================
        # POWER LIMITS (kWh per 15-min)
        #   - house side uses full BESS power
        #   - grid <-> battery uses min(bess_power, site_power)
        # ============================================================
        max_kwh_15min_house = float(self.bess_power) / 4.0
        max_kwh_15min_grid = min(float(self.bess_power), float(self.site_power)) / 4.0

        ladegrenze_oben = float(self.ladegrenze_oben)
        ladegrenze_unten = float(self.ladegrenze_unten)
        bess_capacity = float(self.bess_capacity)

        def next_morning_0700(ts):
            next_day = (ts + pd.Timedelta(days=1)).date()
            return pd.Timestamp(datetime.combine(next_day, time(7, 0)))

        turn_off_pos = np.flatnonzero(df_calc["turn_off"].to_numpy(dtype=int) == 1)
        idx_values = times.to_numpy()

        # ------------------------------------------------------------------
        # FALLBACK: not enough intervals -> basic self-consumption behavior
        # ------------------------------------------------------------------
        if len(turn_off_pos) < 2:
            df_calc["plan_grid_charge_kwh"] = 0.0
            df_calc["plan_grid_discharge_kwh"] = 0.0
            df_calc["production_grid_kwh"] = 0.0
            df_calc["consumption_grid_kwh"] = 0.0
            df_calc["battery_charge_kwh"] = 0.0
            df_calc["grid_charge_kwh"] = 0.0
            df_calc["grid_discharge_kwh"] = 0.0
            df_calc["capacity_kwh"] = 0.0
            df_calc["pv_to_load_kwh"] = 0.0
            df_calc["pv_to_battery_kwh"] = 0.0
            df_calc["pv_to_grid_kwh"] = 0.0
            df_calc["battery_to_load_kwh"] = 0.0
            df_calc["battery_to_grid_kwh"] = 0.0
            df_calc["grid_to_load_kwh"] = 0.0
            df_calc["grid_to_battery_kwh"] = 0.0

            c_prod_grid = df_calc.columns.get_loc("production_grid_kwh")
            c_cons_grid = df_calc.columns.get_loc("consumption_grid_kwh")
            c_batt_chg = df_calc.columns.get_loc("battery_charge_kwh")
            c_cap = df_calc.columns.get_loc("capacity_kwh")
            c_pv_load = df_calc.columns.get_loc("pv_to_load_kwh")
            c_pv_batt = df_calc.columns.get_loc("pv_to_battery_kwh")
            c_pv_grid = df_calc.columns.get_loc("pv_to_grid_kwh")
            c_batt_load = df_calc.columns.get_loc("battery_to_load_kwh")
            c_grid_load = df_calc.columns.get_loc("grid_to_load_kwh")
            c_grid_batt = df_calc.columns.get_loc("grid_to_battery_kwh")

            last_capacity = bess_capacity * float(start_soc)

            for i in range(len(df_calc)):
                production_kwh = prod_arr[i]
                consumption_kwh = load_arr[i]
                surplus = surplus_prod[i]

                cap_headroom = ladegrenze_oben - last_capacity
                cap_available = last_capacity - ladegrenze_unten

                can_charge_house = max(0.0, min(max_kwh_15min_house, cap_headroom))
                can_discharge_house = max(0.0, min(max_kwh_15min_house, cap_available))

                if surplus > 0:
                    df_calc.iat[i, c_pv_load] = consumption_kwh
                    charge_from_pv = min(surplus, can_charge_house)
                    if charge_from_pv > 0:
                        last_capacity += charge_from_pv
                        df_calc.iat[i, c_batt_chg] += charge_from_pv
                        df_calc.iat[i, c_pv_batt] += charge_from_pv
                    rem_surplus = surplus - charge_from_pv
                    if rem_surplus > 0:
                        df_calc.iat[i, c_prod_grid] += rem_surplus
                        df_calc.iat[i, c_pv_grid] += rem_surplus
                elif surplus < 0:
                    df_calc.iat[i, c_pv_load] = production_kwh
                    deficit = -surplus
                    discharge_to_load = min(deficit, can_discharge_house)
                    if discharge_to_load > 0:
                        last_capacity -= discharge_to_load
                        df_calc.iat[i, c_batt_chg] -= discharge_to_load
                        df_calc.iat[i, c_batt_load] += discharge_to_load
                    rem_deficit = deficit - discharge_to_load
                    if rem_deficit > 0:
                        df_calc.iat[i, c_cons_grid] += rem_deficit
                        df_calc.iat[i, c_grid_load] += rem_deficit
                else:
                    df_calc.iat[i, c_pv_load] = consumption_kwh

                df_calc.iat[i, c_cap] = last_capacity

            self.costs_profits_15min(df_calc)
            df_calc = self.fees_15min(df_calc)
            fees_1m = self.fees_1m(df_calc)
            fees_1y = self.fees_1y(df_calc)

            if isinstance(df_calc.index, pd.MultiIndex):
                df_tmp = df_calc.copy()
                df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
            else:
                df_tmp = df_calc
            monthly_max_kw = (
                    df_tmp["consumption_grid_kwh"]
                    .groupby(pd.Grouper(freq="ME"))
                    .max() * 4
            )

            totals = {
                "kwh_grid_import_total": f'{float(df_calc["consumption_grid_kwh"].sum()):.0f} kWh',
                "kwh_grid_export_total": f'{float(df_calc["production_grid_kwh"].sum()):.0f} kWh',
                "kwh_grid_to_load": f'{float(df_calc["grid_to_load_kwh"].sum()):.0f} kWh',
                "kwh_grid_to_battery_cheap_charge": f'{float(df_calc["grid_to_battery_kwh"].sum()):.0f} kWh',
                "kwh_pv_to_load": f'{float(df_calc["pv_to_load_kwh"].sum()):.0f} kWh',
                "kwh_pv_to_battery": f'{float(df_calc["pv_to_battery_kwh"].sum()):.0f} kWh',
                "kwh_pv_to_grid": f'{float(df_calc["pv_to_grid_kwh"].sum()):.0f} kWh',
                "kwh_battery_to_load": f'{float(df_calc["battery_to_load_kwh"].sum()):.0f} kWh',
                "kwh_battery_to_grid_high_discharge": f'{float(df_calc["battery_to_grid_kwh"].sum()):.0f} kWh',
            }

            self.energy_movement_totals["Batterie Feed-Shifting"] = totals
            self.energy_movement_max[mode] = monthly_max_kw

            dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
            self.results_dict[mode] = dict_results
            self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)
            return

        # ------------------------------------------------------------------
        # INTERVALS
        # ------------------------------------------------------------------
        interval_starts_pos = turn_off_pos[:-1]
        interval_ends_pos = turn_off_pos[1:]

        interval_sum = []
        for s_pos, e_pos in zip(interval_starts_pos, interval_ends_pos):
            interval_sum.append(float(np.sum(surplus_cons[s_pos:e_pos])))

        # --- Planning arrays ---
        plan_grid_charge = np.zeros(len(df_calc), dtype=float)
        plan_grid_discharge = np.zeros(len(df_calc), dtype=float)

        price_buy_arr = df_calc["price_buy"].to_numpy(dtype=float)
        price_sell_arr = df_calc["price_sell"].to_numpy(dtype=float)

        # ------------------------------------------------------------------
        # Monats-Maximum aus Ist-Zustand: harte Obergrenze Netzbezug pro Slot
        # MUSS vor den Planungsschleifen stehen!
        # ------------------------------------------------------------------
        if "Ist_Zustand" not in self.energy_movement_max:
            raise ValueError("mode_no_battery() muss vor Feed-Shifting ausgeführt werden.")
        _monthly_max_kw = self.energy_movement_max["Ist_Zustand"]
        _slot_periods = times.to_period("M")
        _fallback = float(_monthly_max_kw.max())
        monthly_thresh_kwh = np.array([
            _monthly_max_kw.get(p, _fallback) / 4.0
            for p in _slot_periods
        ], dtype=float)

        # ------------------------------------------------------------------
        # PLAN GRID CHARGE
        # Cheap slots between turn_off and next 07:00 — but only where
        # Standortlast + Batterieladung <= Monatsmaximum (slot_headroom)
        # ------------------------------------------------------------------
        for i in range(1, len(interval_starts_pos)):
            start_pos = interval_starts_pos[i]
            start_ts = times[start_pos]
            end_0700_ts = next_morning_0700(start_ts)

            need_kwh = float(interval_sum[i - 1])
            if need_kwh <= 0:
                continue

            mask_window = (idx_values >= np.datetime64(start_ts)) & (idx_values < np.datetime64(end_0700_ts))
            window_pos = np.flatnonzero(mask_window)
            if len(window_pos) == 0:
                continue

            pb = price_buy_arr[window_pos]
            order = np.argsort(np.nan_to_num(pb, nan=np.inf))
            sorted_pos = window_pos[order]

            remaining = need_kwh
            for p in sorted_pos:
                if remaining <= 0:
                    break
                # Headroom: wie viel darf noch über den Zählpunkt fließen?
                slot_headroom = max(0.0, monthly_thresh_kwh[p] - surplus_cons[p])
                alloc = min(max_kwh_15min_grid, remaining, slot_headroom)
                if alloc <= 0:
                    continue  # Slot zu voll — überspringen
                plan_grid_charge[p] += alloc
                remaining -= alloc

        # ------------------------------------------------------------------
        # PLAN GRID DISCHARGE
        # ------------------------------------------------------------------
        for i in range(len(interval_starts_pos)):
            this_sum = float(interval_sum[i])
            if this_sum >= 0:
                continue
            if i == 0:
                continue

            prev_sum = float(interval_sum[i - 1])
            if prev_sum >= 0:
                continue
            need_discharge_kwh = abs(prev_sum)

            prev_start = interval_starts_pos[i - 1]
            prev_end = interval_ends_pos[i - 1]
            prev_slice = slice(prev_start, prev_end)

            prev_neg_mask = surplus_cons[prev_slice] < 0
            if np.any(prev_neg_mask):
                first_neg_rel = int(np.argmax(prev_neg_mask))
                first_neg_pos = prev_start + first_neg_rel
                cutoff_clock = times[first_neg_pos].time()
                use_cutoff = True
            else:
                cutoff_clock = None
                use_cutoff = False

            cur_start = interval_starts_pos[i]
            cur_end = interval_ends_pos[i]
            cur_positions = np.arange(cur_start, cur_end, dtype=int)
            if len(cur_positions) == 0:
                continue

            if use_cutoff:
                cur_positions = np.array(
                    [p for p in cur_positions if times[p].time() <= cutoff_clock], dtype=int
                )
                if len(cur_positions) == 0:
                    continue

            cur_positions = cur_positions[plan_grid_charge[cur_positions] <= 0]
            if len(cur_positions) == 0:
                continue

            ps = price_sell_arr[cur_positions]
            order = np.argsort(np.nan_to_num(ps, nan=-np.inf))[::-1]
            sorted_pos = cur_positions[order]

            remaining = need_discharge_kwh
            for p in sorted_pos:
                if remaining <= 0:
                    break
                alloc = min(max_kwh_15min_grid, remaining)
                plan_grid_discharge[p] += alloc
                remaining -= alloc

        df_calc["plan_grid_charge_kwh"] = plan_grid_charge
        df_calc["plan_grid_discharge_kwh"] = plan_grid_discharge

        # --- Output columns init ---
        df_calc["production_grid_kwh"] = 0.0
        df_calc["consumption_grid_kwh"] = 0.0
        df_calc["battery_charge_kwh"] = 0.0
        df_calc["grid_charge_kwh"] = 0.0
        df_calc["grid_discharge_kwh"] = 0.0
        df_calc["capacity_kwh"] = 0.0
        df_calc["pv_to_load_kwh"] = 0.0
        df_calc["pv_to_battery_kwh"] = 0.0
        df_calc["pv_to_grid_kwh"] = 0.0
        df_calc["battery_to_load_kwh"] = 0.0
        df_calc["battery_to_grid_kwh"] = 0.0
        df_calc["grid_to_load_kwh"] = 0.0
        df_calc["grid_to_battery_kwh"] = 0.0

        c_prod_grid = df_calc.columns.get_loc("production_grid_kwh")
        c_cons_grid = df_calc.columns.get_loc("consumption_grid_kwh")
        c_batt_chg = df_calc.columns.get_loc("battery_charge_kwh")
        c_grid_chg = df_calc.columns.get_loc("grid_charge_kwh")
        c_grid_dis = df_calc.columns.get_loc("grid_discharge_kwh")
        c_cap = df_calc.columns.get_loc("capacity_kwh")
        c_pv_load = df_calc.columns.get_loc("pv_to_load_kwh")
        c_pv_batt = df_calc.columns.get_loc("pv_to_battery_kwh")
        c_pv_grid = df_calc.columns.get_loc("pv_to_grid_kwh")
        c_batt_load = df_calc.columns.get_loc("battery_to_load_kwh")
        c_batt_grid = df_calc.columns.get_loc("battery_to_grid_kwh")
        c_grid_load = df_calc.columns.get_loc("grid_to_load_kwh")
        c_grid_batt = df_calc.columns.get_loc("grid_to_battery_kwh")
        c_plan_chg = df_calc.columns.get_loc("plan_grid_charge_kwh")
        c_plan_dis = df_calc.columns.get_loc("plan_grid_discharge_kwh")

        last_capacity = bess_capacity * float(start_soc)

        # ------------------------------------------------------------------
        # MAIN SIMULATION LOOP
        # ------------------------------------------------------------------
        for i in range(len(df_calc)):
            consumption_kwh = load_arr[i]
            surplus = surplus_prod[i]

            cap_headroom = ladegrenze_oben - last_capacity
            cap_available = last_capacity - ladegrenze_unten

            can_charge_house = max(0.0, min(max_kwh_15min_house, cap_headroom))
            can_discharge_house = max(0.0, min(max_kwh_15min_house, cap_available))
            can_charge_grid = max(0.0, min(max_kwh_15min_grid, cap_headroom))
            can_discharge_grid = max(0.0, min(max_kwh_15min_grid, cap_available))

            # 1) PV -> Load
            if surplus > 0:
                df_calc.iat[i, c_pv_load] = consumption_kwh
                charge_from_pv = min(surplus, can_charge_house)
                if charge_from_pv > 0:
                    last_capacity += charge_from_pv
                    df_calc.iat[i, c_batt_chg] += charge_from_pv
                    df_calc.iat[i, c_pv_batt] += charge_from_pv
                rem_surplus = surplus - charge_from_pv
                if rem_surplus > 0:
                    df_calc.iat[i, c_prod_grid] += rem_surplus
                    df_calc.iat[i, c_pv_grid] += rem_surplus

            elif surplus < 0:
                production_kwh = prod_arr[i]
                df_calc.iat[i, c_pv_load] = production_kwh
                deficit = -surplus
                discharge_to_load = min(deficit, can_discharge_house)
                if discharge_to_load > 0:
                    last_capacity -= discharge_to_load
                    df_calc.iat[i, c_batt_chg] -= discharge_to_load
                    df_calc.iat[i, c_batt_load] += discharge_to_load
                rem_deficit = deficit - discharge_to_load
                if rem_deficit > 0:
                    df_calc.iat[i, c_cons_grid] += rem_deficit
                    df_calc.iat[i, c_grid_load] += rem_deficit

            else:
                df_calc.iat[i, c_pv_load] = consumption_kwh

            # 2) Planned grid charge (GRID LIMIT + HEADROOM)
            planned_grid_charge = float(df_calc.iat[i, c_plan_chg])
            if planned_grid_charge > 0 and can_charge_grid > 0:
                current_grid_draw = df_calc.iat[i, c_cons_grid]
                headroom_kwh = max(0.0, monthly_thresh_kwh[i] - current_grid_draw)
                grid_charge = min(planned_grid_charge, can_charge_grid, headroom_kwh)
                if grid_charge > 0:
                    last_capacity += grid_charge
                    df_calc.iat[i, c_batt_chg] += grid_charge
                    df_calc.iat[i, c_cons_grid] += grid_charge
                    df_calc.iat[i, c_grid_chg] += grid_charge
                    df_calc.iat[i, c_grid_batt] += grid_charge

            # 3) Planned grid discharge (GRID LIMIT)
            planned_grid_discharge = float(df_calc.iat[i, c_plan_dis])
            if planned_grid_discharge > 0 and can_discharge_grid > 0:
                grid_discharge = min(planned_grid_discharge, can_discharge_grid)
                if grid_discharge > 0:
                    last_capacity -= grid_discharge
                    df_calc.iat[i, c_batt_chg] -= grid_discharge
                    df_calc.iat[i, c_prod_grid] += grid_discharge
                    df_calc.iat[i, c_grid_dis] += grid_discharge
                    df_calc.iat[i, c_batt_grid] += grid_discharge

            df_calc.iat[i, c_cap] = last_capacity

        # --- downstream ---
        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_max_kw = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .max() * 4
        )

        totals = {
            "Gesamter Verbrauch vom Netz": f'{float(df_calc["consumption_grid_kwh"].sum()):.0f} kWh',
            "Gesamte Einspeisung ins Netz": f'{float(df_calc["production_grid_kwh"].sum()):.0f} kWh',
            "Restbezug vom Netz": f'{float(df_calc["grid_to_load_kwh"].sum()):.0f} kWh',
            "Verbrauch der Batterie aus dem Netz": f'{float(df_calc["grid_to_battery_kwh"].sum()):.0f} kWh',
            "Direktverbrauch aus PV": f'{float(df_calc["pv_to_load_kwh"].sum()):.0f} kWh',
            "Batterie laden mit PV": f'{float(df_calc["pv_to_battery_kwh"].sum()):.0f} kWh',
            "Überschusseinspeißung aus PV": f'{float(df_calc["pv_to_grid_kwh"].sum()):.0f} kWh',
            "Verbrauch aus der Batterie": f'{float(df_calc["battery_to_load_kwh"].sum()):.0f} kWh',
            "Entladung der Batterie ins Netz": f'{float(df_calc["battery_to_grid_kwh"].sum()):.0f} kWh',
        }

        df_calc["profit_Verkauf_am_Standort_(GEA)"] = np.nan
        df_calc.iloc[0, df_calc.columns.get_loc("profit_Verkauf_am_Standort_(GEA)")] = (
                (float(df_calc["pv_to_load_kwh"].sum()) + float(df_calc["battery_to_load_kwh"].sum()))
                * self.price_sell_gea
        )

        self.energy_movement_totals["Batterie Feed-Shifting"] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def mode_battery_arbitrage(self):
        mode = "mode_battery_arbitrage"

    def mode_battery_peak_shaving(self, start_soc: float = 0.5):
        """
        Peak Shaving – vollständige Jahresoptimierung mit perfekter Voraussicht.

        Keine Schwellwert-Eingabe mehr. Der Solver findet selbst das wirtschaftlich
        optimale Peak-Niveau, indem er Leistungskosten und Energiekosten gemeinsam
        minimiert (Option B).

        Zielfunktion:
            minimize: Leistungskosten (monatlich) + Energiekosten (Day-Ahead) + Cycling-Penalty

        Leistungskosten je nach berechnungsgrundlage:
            1 → Σ_m  peak_m              × (nnlp_m + fb_l_m) / 12
            3 → Σ_m  top3_avg_m          × (nnlp_m + fb_l_m) / 12

        Batterie-Modell (15-min Slots, 100% Wirkungsgrad):
            g[t]   = base_import[t] + c_grid[t] - d[t]     tatsächlicher Netzimport
            c_pv[t]                                          PV-Überschuss → Batterie
            soc[t+1] = soc[t] + c_grid[t] + c_pv[t] - d[t]
            0 ≤ soc[t] ≤ bess_capacity
            0 ≤ c_grid[t] ≤ pmax_slot
            0 ≤ c_pv[t]   ≤ base_export[t]
            c_grid[t] + c_pv[t] ≤ pmax_slot
            0 ≤ d[t]      ≤ pmax_slot
            d[t] ≤ base_import[t] + c_grid[t]              kein Export ins Netz

        start_soc: Startzustand [0..1] als Anteil der Kapazität (default 0.5)
        """

        mode = "mode_battery_peak_shaving"

        if self.berechnungsgrundlage == 2:
            raise ValueError(
                "Peak Shaving Optimierung ist bei Berechnungsgrundlage 'Jahresvereinbarung' "
                "nicht sinnvoll – die Leistungskosten sind fix und unabhängig vom tatsächlichen Peak. "
                "Bitte Berechnungsgrundlage 1 (Monatsmaximum) oder 3 (Top-3-Mittel) wählen."
            )

        try:
            import cvxpy as cp
        except Exception as e:
            raise ImportError("cvxpy required: pip install cvxpy") from e

        # ------------------------------------------------------------------
        # Daten vorbereiten
        # ------------------------------------------------------------------
        idx = self.df_production.index
        df_calc = pd.DataFrame(index=idx)

        if isinstance(idx, pd.MultiIndex):
            times = pd.DatetimeIndex(idx.get_level_values(0))
        else:
            times = pd.DatetimeIndex(idx)

        prod = self.df_production["production_kwh"].to_numpy(dtype=float)
        cons = self.df_consumption["consumption_kwh"].to_numpy(dtype=float)
        n = len(prod)

        if len(cons) != n:
            raise ValueError(f"Längenunterschied Produktion/Verbrauch: {n} vs {len(cons)}")

        base_import = np.maximum(cons - prod, 0.0)   # kWh/Slot ohne Batterie
        base_export = np.maximum(prod - cons, 0.0)   # PV-Überschuss ohne Batterie

        # Day-Ahead Preise
        da = self.day_ahead_price[["price_buy", "price_sell"]].copy()
        if len(da) < n:
            raise ValueError(f"Day-Ahead Daten kürzer als Profil: {len(da)} < {n}")
        if len(da) != n:
            da = da.iloc[:n].copy()
        price_buy = da["price_buy"].to_numpy(dtype=float)

        # Batterie-Parameter
        cap_max  = float(self.bess_capacity)
        pmax_slot = float(self.bess_power) / 4.0   # kW → kWh/15min
        if cap_max <= 0 or pmax_slot <= 0:
            raise ValueError("Batteriekapazität und -leistung müssen > 0 sein.")

        # Start-SOC
        soc0 = float(start_soc) * cap_max if start_soc <= 1.0 else float(start_soc)
        soc0 = min(max(soc0, 0.0), cap_max)

        # ------------------------------------------------------------------
        # Monatsstruktur aufbauen
        # ------------------------------------------------------------------
        # Wir brauchen für jede Zeitstempel-Position den zugehörigen Monat
        month_labels = times.to_period("M")
        unique_months = month_labels.unique()
        M = len(unique_months)

        # Maske: welche Slots gehören zu welchem Monat (Liste von numpy Index-Arrays)
        month_masks = [np.where(month_labels == m)[0] for m in unique_months]

        # Netzkosten pro Monat aus Excel holen (zeitabhängig wegen 2026-Tarif)
        month_ts = [pd.Timestamp(m.to_timestamp()) for m in unique_months]
        nnlp_arr = np.array([
            float(self.get_grid_costs("Netznutzungsleistungspreis", self.grid_level, self.location, ts=ts))
            for ts in month_ts
        ])
        fb_l_arr = np.array([
            float(self.get_grid_costs("Förderbeitrag-Leistung", self.grid_level, ts=ts))
            for ts in month_ts
        ])

        # Kombinierter Leistungspreis pro Monat in €/kW (bereits /12 für Monatsanteil)
        lp_arr = (nnlp_arr + fb_l_arr) / 12.0   # €/(kW·Monat)

        # ------------------------------------------------------------------
        # CVXPY Variablen
        # ------------------------------------------------------------------
        c_grid = cp.Variable(n, nonneg=True)   # Netz → Batterie
        c_pv   = cp.Variable(n, nonneg=True)   # PV   → Batterie
        d      = cp.Variable(n, nonneg=True)   # Batterie → Last
        g      = cp.Variable(n, nonneg=True)   # tatsächlicher Netzimport
        socv   = cp.Variable(n + 1)            # SOC-Verlauf

        constraints = []

        # SOC-Dynamik
        constraints += [socv[0] == soc0]
        constraints += [socv >= 0, socv <= cap_max]
        constraints += [socv[1:] == socv[:-1] + c_grid + c_pv - d]

        # Leistungsgrenzen
        constraints += [c_grid <= pmax_slot]
        constraints += [c_pv   <= base_export]
        constraints += [c_grid + c_pv <= pmax_slot]
        constraints += [d      <= pmax_slot]

        # Netzimport-Bilanz
        constraints += [g == base_import + c_grid - d]

        # Kein Export ins Netz aus der Batterie
        constraints += [d <= base_import + c_grid]

        # ------------------------------------------------------------------
        # Leistungskosten-Term je nach Berechnungsgrundlage
        # ------------------------------------------------------------------
        leistungskosten_terme = []

        if self.berechnungsgrundlage == 1:
            # Monatsmaximum: peak_m = max(g[t]) für t in Monat m
            # Linearisierung: peak_m >= g[t] für alle t in Monat m
            peak_vars = []
            for mi, mask in enumerate(month_masks):
                peak_m = cp.Variable(nonneg=True)
                constraints += [g[mask] <= peak_m]
                # peak_m in kWh/Slot → kW: × 4
                leistungskosten_terme.append(peak_m * 4.0 * lp_arr[mi])
                peak_vars.append(peak_m)

        elif self.berechnungsgrundlage == 3:
            # Top-3-Mittel: (s1 + s2 + s3) / 3 pro Monat
            # LP-Formulierung via Threshold-Trick:
            #   top3_avg = threshold + (1/3) * Σ_t max(g[t] - threshold, 0)
            # äquivalent mit Hilfsvariablen u[t] >= 0:
            #   top3_avg = threshold_m + (1/3) * Σ_t u[t]
            #   u[t] >= g[t] - threshold_m
            #   u[t] >= 0
            peak_vars = []
            for mi, mask in enumerate(month_masks):
                nm = len(mask)
                threshold_m = cp.Variable(nonneg=True)
                u_m = cp.Variable(nm, nonneg=True)
                constraints += [u_m >= g[mask] - threshold_m]
                top3_avg_m = threshold_m + (1.0 / 3.0) * cp.sum(u_m)
                # top3_avg_m in kWh/Slot → kW: × 4
                leistungskosten_terme.append(top3_avg_m * 4.0 * lp_arr[mi])
                peak_vars.append(top3_avg_m)

        # ------------------------------------------------------------------
        # Zielfunktion
        # ------------------------------------------------------------------
        energiekosten   = cp.sum(cp.multiply(price_buy, g))
        leistungskosten = cp.sum(leistungskosten_terme)
        cycling_penalty = 1e-4 * cp.sum(c_grid + c_pv + d)   # verhindert sinnlose Zyklen

        obj = cp.Minimize(energiekosten + leistungskosten + cycling_penalty)
        prob = cp.Problem(obj, constraints)

        # ------------------------------------------------------------------
        # Lösen
        # ------------------------------------------------------------------
        print("  Starte LP-Optimierung (ganzes Jahr)...", end=" ", flush=True)
        try:
            prob.solve(solver=cp.ECOS, verbose=False, max_iters=5000)
        except Exception:
            prob.solve(verbose=False)

        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise ValueError(
                f"Peak Shaving Optimierung fehlgeschlagen. Status: {prob.status}\n"
                "Mögliche Ursache: Batterieleistung oder -kapazität zu niedrig."
            )
        print(f"fertig (Status: {prob.status})")

        # ------------------------------------------------------------------
        # Ergebnisse extrahieren
        # ------------------------------------------------------------------
        g_val      = np.maximum(g.value, 0.0)
        cg_val     = np.maximum(c_grid.value, 0.0)
        cpv_val    = np.maximum(c_pv.value, 0.0)
        d_val      = np.maximum(d.value, 0.0)
        soc_val    = np.clip(socv.value, 0.0, cap_max)

        pv_to_load  = np.minimum(prod, cons)
        pv_to_grid  = np.maximum(base_export - cpv_val, 0.0)

        # ------------------------------------------------------------------
        # df_calc befüllen
        # ------------------------------------------------------------------
        df_calc["production_kwh"]           = prod
        df_calc["consumption_kwh"]          = cons
        df_calc["consumption_surplus_kwh"]  = cons - prod

        df_calc["pv_to_load_kwh"]           = pv_to_load
        df_calc["pv_to_battery_kwh"]        = cpv_val
        df_calc["pv_to_grid_kwh"]           = pv_to_grid
        df_calc["production_grid_kwh"]      = pv_to_grid

        df_calc["grid_to_battery_kwh"]      = cg_val
        df_calc["grid_to_load_kwh"]         = np.maximum(g_val - cg_val, 0.0)
        df_calc["battery_to_load_kwh"]      = d_val

        df_calc["consumption_grid_kwh"]     = g_val
        df_calc["battery_charge_kwh"]       = (cg_val + cpv_val) - d_val
        df_calc["capacity_kwh"]             = soc_val[1:]

        # Verletzungen (sollten bei optimal ~0 sein, zur Kontrolle)
        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        # ------------------------------------------------------------------
        # Peak-Werte für Reporting berechnen
        # ------------------------------------------------------------------
        monthly_max_kw = (
            df_tmp["consumption_grid_kwh"]
            .groupby(pd.Grouper(freq="M"))
            .max() * 4
        )

        if self.berechnungsgrundlage == 3:
            monthly_peak_reporting_kw = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="M"))
                .apply(lambda x: x.nlargest(3).mean()) * 4
            )
        else:
            monthly_peak_reporting_kw = monthly_max_kw

        # ------------------------------------------------------------------
        # Downstream: Kosten & Gebühren
        # ------------------------------------------------------------------
        df_calc["consumption_pv_kwh"] = pv_to_load   # Kompatibilität

        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        # ------------------------------------------------------------------
        # Totals & Reporting
        # ------------------------------------------------------------------
        total_grid_import = float(df_calc["consumption_grid_kwh"].sum())
        total_grid_export = float(df_calc["production_grid_kwh"].sum())
        total_pv_self     = float(df_calc["consumption_pv_kwh"].sum())
        total_grid_batt   = float(df_calc["grid_to_battery_kwh"].sum())
        total_pv_batt     = float(df_calc["pv_to_battery_kwh"].sum())
        total_batt_load   = float(df_calc["battery_to_load_kwh"].sum())

        max_grid_kw    = float(df_calc["consumption_grid_kwh"].max()) * 4
        avg_peak_kw    = float(monthly_peak_reporting_kw.mean())

        totals = {
            "Restbezug vom Netz":          f"{total_grid_import:.0f} kWh",
            "Überschusseinspeisung PV":    f"{total_grid_export:.0f} kWh",
            "Direktverbrauch aus PV":      f"{total_pv_self:.0f} kWh",
            "Batterie laden aus Netz":     f"{total_grid_batt:.0f} kWh",
            "Batterie laden aus PV":       f"{total_pv_batt:.0f} kWh",
            "Batterie Entladung":          f"{total_batt_load:.0f} kWh",
            "Max. Netzimport (kW)":        f"{max_grid_kw:.1f} kW",
            "Ø monatl. Peak (kW)":         f"{avg_peak_kw:.1f} kW",
            "Berechnungsgrundlage":        f"{'Monatsmaximum' if self.berechnungsgrundlage == 1 else 'Top-3-Mittel'}",
        }

        df_calc["profit_Verkauf_am_Standort_(GEA)"] = np.nan
        df_calc.iloc[0, df_calc.columns.get_loc("profit_Verkauf_am_Standort_(GEA)")] = (
            total_pv_self * self.price_sell_gea
        )

        self.energy_movement_totals["Peak Shaving"] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}
        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)


    def mode_battery_peak_shaving_prev_adrian(self, peak_thresh_winter, peak_thresh_summer, start_soc: float = 0.0,
                                  horizon_days: int = 2):
        """
        Peak shaving with day-ahead price optimized charging.
        Works on long horizons by rolling optimization (default 2-day horizon, apply 1 day).

        peak_thresh_winter / peak_thresh_summer: kWh per 15-min slot
        start_soc: fraction [0..1] or absolute kWh (>1 => treated as kWh)
        horizon_days: optimization horizon (>=1). 2 is a good default.

        Summer months: April..August (4..8) -> peak_thresh_summer
        Other months -> peak_thresh_winter
        """

        mode = "mode_battery_peak_shaving"

        try:
            import cvxpy as cp
        except Exception as e:
            raise ImportError("cvxpy required: pip install cvxpy") from e

        idx = self.df_production.index
        df_calc = pd.DataFrame(index=idx)

        if isinstance(idx, pd.MultiIndex):
            times = pd.DatetimeIndex(idx.get_level_values(0))
        else:
            times = pd.DatetimeIndex(idx)

        prod = self.df_production["production_kwh"].to_numpy(dtype=float)
        cons = self.df_consumption["consumption_kwh"].to_numpy(dtype=float)
        n = len(prod)
        if len(cons) != n:
            raise ValueError(f"Production and consumption length mismatch: {n} vs {len(cons)}")

        base_import = np.maximum(cons - prod, 0.0)  # kWh/slot
        base_export = np.maximum(prod - cons, 0.0)  # kWh/slot

        peak_thresh_winter = float(peak_thresh_winter)
        peak_thresh_summer = float(peak_thresh_summer)

        if peak_thresh_winter < 0:
            raise ValueError("peak_thresh_winter must be >= 0 (kWh per 15-min).")
        if peak_thresh_summer < 0:
            raise ValueError("peak_thresh_summer must be >= 0 (kWh per 15-min).")

        da = self.day_ahead_price[["price_buy", "price_sell"]].copy()
        if len(da) < n:
            raise ValueError(f"day_ahead_price shorter than horizon: {len(da)} < {n}")
        if len(da) != n:
            da = da.iloc[:n].copy()
        price_buy = da["price_buy"].to_numpy(dtype=float)

        cap_max = float(self.bess_capacity)
        pmax = float(self.bess_power) / 4.0  # kWh/slot
        if cap_max <= 0 or pmax <= 0:
            raise ValueError("Battery capacity and power must be > 0.")

        # ---------------------------------------------------------
        # Threshold per timestep:
        # April..August => summer
        # else => winter
        # ---------------------------------------------------------
        months = times.month.to_numpy()
        is_summer = (months >= 4) & (months <= 9)

        thresh_arr = np.where(is_summer, peak_thresh_summer, peak_thresh_winter).astype(float)

        # grid <-> battery limit per timestep
        p_grid_arr = np.minimum(pmax, thresh_arr)

        # start SOC
        if start_soc <= 1.0:
            soc0 = float(start_soc) * cap_max
        else:
            soc0 = float(start_soc)
        soc0 = min(max(soc0, 0.0), cap_max)

        # ------- output columns init -------
        df_calc["production_kwh"] = prod
        df_calc["consumption_kwh"] = cons
        df_calc["consumption_surplus_kwh"] = cons - prod

        for c in [
            "production_grid_kwh", "consumption_grid_kwh",
            "pv_to_load_kwh", "pv_to_grid_kwh", "grid_to_load_kwh",
            "pv_to_battery_kwh", "grid_to_battery_kwh", "battery_to_load_kwh",
            "battery_charge_kwh", "capacity_kwh",
            "peak_violation_kwh"
        ]:
            df_calc[c] = 0.0

        pv_to_load_all = np.minimum(prod, cons)

        # ------- rolling horizon setup -------
        slots_per_day = 96
        H = int(max(1, horizon_days)) * slots_per_day
        apply_len = slots_per_day  # apply only first day of each solve

        soc = soc0

        # helper to solve one window
        def solve_window(t0, t1, soc_start, hard: bool):
            m = t1 - t0
            bi = base_import[t0:t1]
            be = base_export[t0:t1]
            pb = price_buy[t0:t1]
            th = thresh_arr[t0:t1]
            pg = p_grid_arr[t0:t1]

            c_grid = cp.Variable(m, nonneg=True)
            c_pv = cp.Variable(m, nonneg=True)
            d = cp.Variable(m, nonneg=True)
            g = cp.Variable(m, nonneg=True)
            socv = cp.Variable(m + 1)

            constraints = []
            constraints += [socv[0] == soc_start]
            constraints += [socv >= 0, socv <= cap_max]

            constraints += [c_grid <= pg]
            constraints += [d <= pmax]
            constraints += [c_pv <= be]
            constraints += [c_grid + c_pv <= pmax]

            constraints += [g == bi + c_grid - d]
            constraints += [d <= bi + c_grid]  # no battery export

            if hard:
                constraints += [g <= th]
                v = None
                obj = cp.Minimize(cp.sum(cp.multiply(pb, g)) + 1e-6 * cp.sum(c_grid + c_pv + d))
            else:
                v = cp.Variable(m, nonneg=True)
                constraints += [g <= th + v]
                penalty = float(np.nan_to_num(pb, nan=0.0).max())
                if penalty <= 0:
                    penalty = 1.0
                viol_penalty = 1e6 * penalty
                obj = cp.Minimize(
                    cp.sum(cp.multiply(pb, g)) +
                    viol_penalty * cp.sum(v) +
                    1e-6 * cp.sum(c_grid + c_pv + d)
                )

            constraints += [socv[1:] == socv[:-1] + c_grid + c_pv - d]

            prob = cp.Problem(obj, constraints)

            try:
                prob.solve(solver=cp.ECOS, verbose=False, max_iters=2000)
            except Exception:
                prob.solve(verbose=False)

            return prob.status, c_grid.value, c_pv.value, d.value, g.value, socv.value, (
                v.value if v is not None else None)

        t = 0
        while t < n:
            t0 = t
            t1 = min(n, t0 + H)

            # 1) try hard
            status, c_grid_v, c_pv_v, d_v, g_v, soc_v, v_v = solve_window(t0, t1, soc, hard=True)

            # 2) fallback soft if not optimal
            if status not in ("optimal", "optimal_inaccurate"):
                status, c_grid_v, c_pv_v, d_v, g_v, soc_v, v_v = solve_window(t0, t1, soc, hard=False)

            if status not in ("optimal", "optimal_inaccurate"):
                raise ValueError(f"Rolling optimization failed. Status={status}")

            # Apply only first day (or remaining horizon)
            L = min(apply_len, t1 - t0)
            cg = np.asarray(c_grid_v).reshape(-1)[:L]
            cpv = np.asarray(c_pv_v).reshape(-1)[:L]
            dd = np.asarray(d_v).reshape(-1)[:L]
            gg = np.asarray(g_v).reshape(-1)[:L]
            soc_path = np.asarray(soc_v).reshape(-1)[:L + 1]
            th_apply = thresh_arr[t0:t0 + L]

            if v_v is None:
                vv = np.zeros(L, dtype=float)
            else:
                vv = np.asarray(v_v).reshape(-1)[:L]

            # write into df_calc by position
            pos = np.arange(t0, t0 + L, dtype=int)

            df_calc.iloc[pos, df_calc.columns.get_loc("pv_to_load_kwh")] = pv_to_load_all[pos]
            df_calc.iloc[pos, df_calc.columns.get_loc("pv_to_battery_kwh")] = cpv
            df_calc.iloc[pos, df_calc.columns.get_loc("grid_to_battery_kwh")] = cg
            df_calc.iloc[pos, df_calc.columns.get_loc("battery_to_load_kwh")] = dd

            # Grid import/export reporting
            pv_to_grid = np.maximum(base_export[pos] - cpv, 0.0)
            df_calc.iloc[pos, df_calc.columns.get_loc("pv_to_grid_kwh")] = pv_to_grid
            df_calc.iloc[pos, df_calc.columns.get_loc("production_grid_kwh")] = pv_to_grid

            df_calc.iloc[pos, df_calc.columns.get_loc("consumption_grid_kwh")] = gg
            df_calc.iloc[pos, df_calc.columns.get_loc("grid_to_load_kwh")] = np.maximum(gg - cg, 0.0)

            df_calc.iloc[pos, df_calc.columns.get_loc("battery_charge_kwh")] = (cg + cpv) - dd
            df_calc.iloc[pos, df_calc.columns.get_loc("capacity_kwh")] = soc_path[1:]

            df_calc.iloc[pos, df_calc.columns.get_loc("peak_violation_kwh")] = np.maximum(gg - th_apply, 0.0)

            # advance soc to end of applied part
            soc = float(soc_path[-1])

            t += L

        # keep compatibility
        df_calc["consumption_pv_kwh"] = pv_to_load_all

        # downstream
        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}

        total_grid_import = float(df_calc["consumption_grid_kwh"].sum())
        total_grid_export = float(df_calc["production_grid_kwh"].sum())
        total_pv_self = float(df_calc["consumption_pv_kwh"].sum())

        max_grid_slot = float(df_calc["consumption_grid_kwh"].max()) * 4
        max_violation = float(df_calc["peak_violation_kwh"].max()) * 4
        sum_violation = float(df_calc["peak_violation_kwh"].sum()) * 4

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_max_kw = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .max()
                * 4  # kWh/15min -> kW
        )

        totals = {
            "Restbezug vom Netz": f"{total_grid_import:.0f} kWh",
            "Überschusseinspeißung aus PV": f"{total_grid_export:.0f} kWh",
            "Direktverbrauch aus PV": f"{total_pv_self:.0f} kWh",
            "Batterie laden aus Netz": f"{float(df_calc['grid_to_battery_kwh'].sum()):.0f} kWh",
            "Batterie laden aus PV": f"{float(df_calc['pv_to_battery_kwh'].sum()):.0f} kWh",
            "Batterie Entladung": f"{float(df_calc['battery_to_load_kwh'].sum()):.0f} kWh",
            "Peak-Thresh Winter (kWh/15min)": f"{peak_thresh_winter:.3f}",
            "Peak-Thresh Summer (kWh/15min)": f"{peak_thresh_summer:.3f}",
            "Max Grid Slot (kW/15min)": f"{max_grid_slot:.3f}",
            "Max Violation (kW/15min)": f"{max_violation:.3f}",
            "Sum Violation (kW)": f"{sum_violation:.3f}",
        }

        df_calc["profit_Verkauf_am_Standort_(GEA)"] = np.nan
        df_calc.iloc[
            0, df_calc.columns.get_loc("profit_Verkauf_am_Standort_(GEA)")] = total_pv_self * self.price_sell_gea

        self.energy_movement_totals["Peak Shaving"] = totals
        self.energy_movement_max[mode] = monthly_max_kw

        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def mode_battery_peak_shaving_infeasable(self, peak_thresh, start_soc: float = 0.0):
        """
        Peak shaving with day-ahead price optimized charging (LP).

        peak_thresh: kWh per 15-min slot (NOT kW). This is the hard upper bound on grid import each slot.
        start_soc: fraction [0..1] or absolute kWh (>1 => treated as kWh)

        Hard constraint (if feasible):
            consumption_grid_kwh[t] <= peak_thresh   for all t

        Model (15-min slots, efficiency 100%):
            base_import = max(cons - prod, 0)
            base_export = max(prod - cons, 0)

            Variables:
            c_grid[t]   >= 0  (kWh)  grid -> battery
            c_pv[t]     >= 0  (kWh)  PV surplus -> battery
            d[t]        >= 0  (kWh)  battery -> load (reduces grid import)
            soc[t]      (kWh)
            g[t]        >= 0  (kWh)  grid import after battery actions

            Constraints:
            g[t] = base_import[t] + c_grid[t] - d[t]
            0 <= g[t] <= peak_thresh
            0 <= c_grid[t] <= Pmax*dt
            0 <= d[t]      <= Pmax*dt
            0 <= c_pv[t]   <= base_export[t]
            c_grid[t] + c_pv[t] <= Pmax*dt   (shared charge power)
            soc[t+1] = soc[t] + c_grid[t] + c_pv[t] - d[t]
            0 <= soc[t] <= bess_capacity

        Objective:
            minimize sum(price_buy[t] * g[t]) + tiny_cycle_penalty*(sum(c_grid+c_pv+d))
            (cycle penalty avoids silly simultaneous charge/discharge degeneracy)
        """

        mode = "mode_battery_peak_shaving"

        # ---------- imports ----------
        try:
            import cvxpy as cp
        except Exception as e:
            raise ImportError(
                "cvxpy is required for hard peak shaving constraint. "
                "Install with: pip install cvxpy"
            ) from e

        # ---------- index (DST-safe) ----------
        idx = self.df_production.index
        df_calc = pd.DataFrame(index=idx)

        if isinstance(idx, pd.MultiIndex):
            times = pd.DatetimeIndex(idx.get_level_values(0))
        else:
            times = pd.DatetimeIndex(idx)

        # ---------- arrays ----------
        prod = self.df_production["production_kwh"].to_numpy(dtype=float)
        cons = self.df_consumption["consumption_kwh"].to_numpy(dtype=float)
        n = len(prod)

        if len(cons) != n:
            raise ValueError(f"Production and consumption length mismatch: {n} vs {len(cons)}")

        base_import = np.maximum(cons - prod, 0.0)  # kWh/slot
        base_export = np.maximum(prod - cons, 0.0)  # kWh/slot

        thresh_kwh = float(peak_thresh)  # already kWh per 15-min
        if thresh_kwh < 0:
            raise ValueError("peak_thresh must be >= 0 (kWh per 15-min slot).")

        # day-ahead prices aligned by position
        da = self.day_ahead_price[["price_buy", "price_sell"]].copy()
        if len(da) < n:
            raise ValueError(f"day_ahead_price shorter than horizon: {len(da)} < {n}")
        if len(da) != n:
            da = da.iloc[:n].copy()

        price_buy = da["price_buy"].to_numpy(dtype=float)

        # battery constraints
        cap_max = float(self.bess_capacity)
        pmax_kwh = float(self.bess_power) / 4.0  # kWh per 15-min slot
        if cap_max <= 0 or pmax_kwh <= 0:
            raise ValueError("Battery capacity and power must be > 0 for peak shaving.")

        # start SOC
        if start_soc <= 1.0:
            soc0 = float(start_soc) * cap_max
        else:
            soc0 = float(start_soc)
        soc0 = min(max(soc0, 0.0), cap_max)

        # ---------- quick feasibility sanity ----------
        # Even with infinite SOC, discharge per slot limited by pmax_kwh
        # Required discharge to cap without charging that slot:
        req_dis = np.maximum(base_import - thresh_kwh, 0.0)
        if np.any(req_dis > pmax_kwh + 1e-9):
            worst = float(req_dis.max())
            raise ValueError(
                "Infeasible peak limit with given battery power.\n"
                f"Required discharge per slot up to {worst:.3f} kWh, but max is {pmax_kwh:.3f} kWh.\n"
                "Increase bess_power or raise peak_thresh."
            )

        # ---------- CVXPY variables ----------
        c_grid = cp.Variable(n, nonneg=True)  # kWh
        c_pv = cp.Variable(n, nonneg=True)  # kWh
        d = cp.Variable(n, nonneg=True)  # kWh
        soc = cp.Variable(n + 1)  # kWh (soc[0]..soc[n])
        g = cp.Variable(n, nonneg=True)  # kWh grid import

        # ---------- constraints ----------
        constraints = []

        # initial SOC
        constraints += [soc[0] == soc0]

        # power / bounds
        constraints += [c_grid <= pmax_kwh]
        constraints += [d <= pmax_kwh]
        constraints += [c_pv <= base_export]  # can only take PV surplus
        constraints += [c_grid + c_pv <= pmax_kwh]  # shared charge power
        constraints += [soc >= 0, soc <= cap_max]

        # grid import definition + hard cap
        constraints += [g == base_import + c_grid - d]
        constraints += [g <= thresh_kwh]

        # SOC dynamics
        constraints += [soc[1:] == soc[:-1] + c_grid + c_pv - d]

        # (optional) Avoid "export from battery" in this mode:
        # Since g >= 0 and defined like above, solver could still choose d > base_import + c_grid
        # which would try to make g negative, but g is constrained nonneg so it won't.
        # Still, to be safe:
        constraints += [d <= base_import + c_grid]  # no discharging beyond serving load+charging

        # ---------- objective ----------
        # minimize energy cost under the hard peak constraint
        cycle_penalty = 1e-6  # tiny, just to avoid degenerate simultaneous charge/discharge
        objective = cp.Minimize(cp.sum(cp.multiply(price_buy, g)) + cycle_penalty * cp.sum(c_grid + c_pv + d))

        prob = cp.Problem(objective, constraints)

        # Solve (OSQP is a good default for QP/LP; ECOS also works for LP)
        try:
            prob.solve(solver=cp.OSQP, verbose=False)
        except Exception:
            prob.solve(verbose=False)

        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise ValueError(
                f"Optimization did not solve to optimality. Status={prob.status}\n"
                "This usually means the peak limit is infeasible with the battery constraints."
            )

        # ---------- extract solution ----------
        c_grid_v = np.asarray(c_grid.value).reshape(-1)
        c_pv_v = np.asarray(c_pv.value).reshape(-1)
        d_v = np.asarray(d.value).reshape(-1)
        soc_v = np.asarray(soc.value).reshape(-1)  # length n+1
        g_v = np.asarray(g.value).reshape(-1)

        # numerical cleanup
        eps = 1e-9
        c_grid_v[c_grid_v < eps] = 0.0
        c_pv_v[c_pv_v < eps] = 0.0
        d_v[d_v < eps] = 0.0
        g_v[g_v < eps] = 0.0

        # ---------- build df_calc flows ----------
        df_calc["production_kwh"] = prod
        df_calc["consumption_kwh"] = cons
        df_calc["consumption_surplus_kwh"] = cons - prod

        # PV to load
        pv_to_load = np.minimum(prod, cons)
        df_calc["pv_to_load_kwh"] = pv_to_load

        # PV to battery + PV to grid (remaining export)
        df_calc["pv_to_battery_kwh"] = c_pv_v
        pv_to_grid = np.maximum(base_export - c_pv_v, 0.0)
        df_calc["pv_to_grid_kwh"] = pv_to_grid

        # grid to battery
        df_calc["grid_to_battery_kwh"] = c_grid_v

        # battery to load (shaving)
        df_calc["battery_to_load_kwh"] = d_v

        # final grid import/export
        df_calc["consumption_grid_kwh"] = g_v
        df_calc["production_grid_kwh"] = pv_to_grid  # here export is only PV leftover (no battery export)

        # grid to load (remaining part of grid import after grid->battery)
        df_calc["grid_to_load_kwh"] = np.maximum(g_v - c_grid_v, 0.0)

        # battery charge sign convention (+charge, -discharge)
        df_calc["battery_charge_kwh"] = (c_grid_v + c_pv_v) - d_v
        df_calc["capacity_kwh"] = soc_v[1:]  # SOC after each slot

        # sanity: hard cap check
        if np.any(df_calc["consumption_grid_kwh"].to_numpy() > thresh_kwh + 1e-6):
            raise RuntimeError("Internal error: peak constraint violated in solution (should not happen).")

        # for summary compatibility
        df_calc["consumption_pv_kwh"] = pv_to_load

        # ---------- downstream costs/fees ----------
        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}

        total_grid_import = float(df_calc["consumption_grid_kwh"].sum())
        total_grid_export = float(df_calc["production_grid_kwh"].sum())
        total_pv_self = float(df_calc["consumption_pv_kwh"].sum())

        totals = {
            "Restbezug vom Netz": f"{total_grid_import:.0f} kWh",
            "Überschusseinspeißung aus PV": f"{total_grid_export:.0f} kWh",
            "Direktverbrauch aus PV": f"{total_pv_self:.0f} kWh",
            "Batterie laden aus Netz": f"{float(df_calc['grid_to_battery_kwh'].sum()):.0f} kWh",
            "Batterie laden aus PV": f"{float(df_calc['pv_to_battery_kwh'].sum()):.0f} kWh",
            "Batterie Entladung (Peak Shaving)": f"{float(df_calc['battery_to_load_kwh'].sum()):.0f} kWh",
            "Peak-Limit (kWh/15min)": f"{thresh_kwh:.3f}",
            "Solver Status": str(prob.status),
        }

        df_calc["profit_Verkauf_am_Standort_(GEA)"] = np.nan
        df_calc.iloc[
            0, df_calc.columns.get_loc("profit_Verkauf_am_Standort_(GEA)")] = total_pv_self * self.price_sell_gea

        self.energy_movement_totals["Peak Shaving"] = totals
        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def mode_battery_peak_shaving_prev(self, peak_thresh, start_soc: float = 0):
        """
        Peak shaving with day-ahead precharge based on yesterday's threshold exceed segments.

        - Threshold is interpreted as kW (peak power). For 15-min steps we convert to kWh/slot: thresh_kwh = peak_thresh/4.
        If your peak_thresh is already kWh per 15-min, replace thresh_kwh = peak_thresh/4 with thresh_kwh = peak_thresh.

        - Uses net grid import baseline WITHOUT battery:
            base_import_kwh = max(consumption_kwh - production_kwh, 0)

        - For each day D (starting from second day):
            Look at day D-1, find contiguous segments where base_import_kwh > thresh_kwh.
            For each segment: energy_above = sum(base_import_kwh - thresh_kwh) within that segment.
            Today (day D): plan to have SOC >= energy_above before the segment starts, by charging in cheapest slots
            before segment start (subject to battery power/capacity).
            Then discharge during the segment to shave peaks (cap grid import at threshold).
        """

        mode = "mode_battery_peak_shaving"

        # ----- index + time access (DST-safe with MultiIndex(time, occ)) -----
        idx = self.df_production.index
        df_calc = pd.DataFrame(index=idx)

        if isinstance(idx, pd.MultiIndex):
            times = pd.DatetimeIndex(idx.get_level_values(0))
        else:
            times = pd.DatetimeIndex(idx)

        # ----- arrays -----
        prod = self.df_production["production_kwh"].to_numpy(dtype=float)
        cons = self.df_consumption["consumption_kwh"].to_numpy(dtype=float)

        if len(prod) != len(cons):
            raise ValueError(f"Production and consumption length mismatch: {len(prod)} vs {len(cons)}")

        # baseline without battery
        base_import = np.maximum(cons - prod, 0.0)  # kWh per 15-min
        base_export = np.maximum(prod - cons, 0.0)  # kWh per 15-min

        # threshold conversion (kW -> kWh per 15min)
        thresh_kwh = float(peak_thresh) / 4.0
        # if peak_thresh already is kWh/slot, use:
        # thresh_kwh = float(peak_thresh)

        # prices (aligned earlier in add_prices; should be same index / same length)
        da = self.day_ahead_price[["price_buy", "price_sell"]]
        if len(da) < len(df_calc):
            raise ValueError(f"day_ahead_price shorter than df_calc: {len(da)} < {len(df_calc)}")
        if len(da) != len(df_calc):
            da = da.iloc[:len(df_calc)].copy()
        price_buy = da["price_buy"].to_numpy(dtype=float)

        # battery constraints
        cap_max = float(self.bess_capacity)
        cap_min = 0.0
        max_chg_kwh = float(self.bess_power) / 4.0  # kWh per 15-min (charge)
        max_dis_kwh = float(self.bess_power) / 4.0  # kWh per 15-min (discharge)

        # outputs (kWh per 15-min)
        df_calc["production_kwh"] = prod
        df_calc["consumption_kwh"] = cons
        df_calc["consumption_surplus_kwh"] = cons - prod

        df_calc["production_grid_kwh"] = 0.0
        df_calc["consumption_grid_kwh"] = 0.0

        df_calc["pv_to_load_kwh"] = 0.0
        df_calc["pv_to_grid_kwh"] = 0.0
        df_calc["grid_to_load_kwh"] = 0.0

        df_calc["pv_to_battery_kwh"] = 0.0
        df_calc["grid_to_battery_kwh"] = 0.0
        df_calc["battery_to_load_kwh"] = 0.0

        df_calc["battery_charge_kwh"] = 0.0  # + charge, - discharge (like in your other modes)
        df_calc["capacity_kwh"] = 0.0

        # helper: get positions for a given local day (based on wall-clock)
        day_arr = times.date
        unique_days = pd.unique(day_arr)

        # helper: find contiguous segments where (base_import > thresh_kwh) on a given day positions
        def segments_from_positions(pos_list, excess_arr):
            """
            pos_list: numpy array of positions belonging to a day (sorted)
            excess_arr: array same length as df_calc with excess_kwh (>=0)
            returns list of (start_pos, end_pos_exclusive, energy_kwh_total)
            """
            segs = []
            in_seg = False
            start = None
            energy = 0.0

            for p in pos_list:
                ex = float(excess_arr[p])
                if ex > 0.0:
                    if not in_seg:
                        in_seg = True
                        start = p
                        energy = 0.0
                    energy += ex
                else:
                    if in_seg:
                        segs.append((start, p, energy))
                        in_seg = False
                        start = None
                        energy = 0.0

            if in_seg and start is not None:
                segs.append((start, pos_list[-1] + 1, energy))

            return segs

        # helper: choose cheapest charging slots in [pos_from, pos_to) to add delta_kwh (kWh),
        # respecting max_chg_kwh and capacity headroom (we'll cap per-slot later during simulation)
        def plan_cheapest_charging(window_positions, needed_kwh, already_planned):
            """
            already_planned: array planned_grid_charge per slot (kWh)
            returns additional_plan array (kWh) for those positions (same global length; sparse filled).
            """
            add_plan = np.zeros(len(df_calc), dtype=float)
            if needed_kwh <= 0.0 or len(window_positions) == 0:
                return add_plan

            # sort by price ascending (stable)
            wp = window_positions
            pr = price_buy[wp]
            order = np.argsort(np.nan_to_num(pr, nan=np.inf), kind="mergesort")
            sorted_pos = wp[order]

            remaining = float(needed_kwh)
            for p in sorted_pos:
                if remaining <= 1e-9:
                    break
                # cannot exceed charger power in this slot (minus what already planned)
                free = max(0.0, max_chg_kwh - float(already_planned[p]))
                if free <= 1e-12:
                    continue
                x = min(free, remaining)
                add_plan[p] += x
                remaining -= x

            # if remaining > 0 => not enough cheap time; will fail later or charge as much as possible
            return add_plan

        # planning arrays
        planned_grid_charge = np.zeros(len(df_calc), dtype=float)

        # simulate over full horizon day-by-day, carrying SOC
        soc = float(start_soc) * cap_max if start_soc <= 1.0 else float(start_soc)
        soc = min(max(soc, cap_min), cap_max)

        # Iterate days in order; start from second day for using yesterday pattern
        for day_idx in range(len(unique_days)):
            d = unique_days[day_idx]

            # positions of today
            pos_today = np.flatnonzero(day_arr == d)
            if len(pos_today) == 0:
                continue

            # For day 0, no "yesterday" pattern; we just do normal shaving without precharge plan
            segs_today = []
            if day_idx >= 1:
                d_prev = unique_days[day_idx - 1]
                pos_prev = np.flatnonzero(day_arr == d_prev)

                # yesterday exceed energy per slot
                excess_prev = np.maximum(base_import - thresh_kwh, 0.0)
                prev_segs = segments_from_positions(pos_prev, excess_prev)

                # convert yesterday segments into today's checkpoints by using time-of-day for start/end
                # (DST-safe: we map by time-of-day within today's positions; occ keeps duplicates but we choose earliest match)
                segs_today = []
                for s_pos, e_pos, e_kwh in prev_segs:
                    start_tod = times[s_pos].time()
                    end_tod = times[e_pos - 1].time()  # last slot time in segment (approx)

                    # find first position today with that start_tod
                    candidates_s = [p for p in pos_today if times[p].time() == start_tod]
                    if not candidates_s:
                        continue
                    s_today = candidates_s[0]

                    # find last position today with that end_tod (we want end exclusive -> take last matching +1)
                    candidates_e = [p for p in pos_today if times[p].time() == end_tod]
                    if candidates_e:
                        e_today_excl = candidates_e[-1] + 1
                    else:
                        # fallback: end at end of day
                        e_today_excl = pos_today[-1] + 1

                    segs_today.append((s_today, e_today_excl, float(e_kwh)))

                # Now plan charging sequentially between segments, cheapest-first
                # We assume discharge equal to segment energy occurs within the segment.
                # Plan: ensure SOC at segment start >= segment_energy.
                cursor = pos_today[0]
                soc_virtual = soc

                for s_today, e_today_excl, e_need in sorted(segs_today, key=lambda x: x[0]):
                    # build charging window [cursor, s_today)
                    if s_today > cursor:
                        window = np.arange(cursor, s_today, dtype=int)
                    else:
                        window = np.array([], dtype=int)

                    # ensure SOC before segment start
                    if soc_virtual < e_need:
                        need = e_need - soc_virtual
                        add_plan = plan_cheapest_charging(window, need, planned_grid_charge)
                        planned_grid_charge += add_plan

                        # update virtual SOC by added energy (capacity will be enforced in real sim)
                        soc_virtual += float(add_plan[window].sum())

                    # discharge expectation over segment (virtual)
                    soc_virtual -= e_need
                    soc_virtual = min(max(soc_virtual, cap_min), cap_max)

                    cursor = max(cursor, e_today_excl)

            # ----- REAL simulation for today (apply planned charging + actual shaving) -----
            for p in pos_today:
                # 1) PV to load first (for reporting)
                pv_to_load = min(prod[p], cons[p])
                df_calc.iat[p, df_calc.columns.get_loc("pv_to_load_kwh")] = pv_to_load

                # baseline after PV: import/export without battery
                import_kwh = base_import[p]
                export_kwh = base_export[p]

                # 2) Charge from PV surplus first (optional but sensible)
                pv_surplus = export_kwh
                can_charge = min(max_chg_kwh, cap_max - soc)
                chg_pv = min(pv_surplus, can_charge)
                if chg_pv > 0:
                    soc += chg_pv
                    df_calc.iat[p, df_calc.columns.get_loc("pv_to_battery_kwh")] = chg_pv
                    df_calc.iat[p, df_calc.columns.get_loc("battery_charge_kwh")] += chg_pv
                    export_kwh -= chg_pv
                    can_charge -= chg_pv

                # 3) Planned grid charge (cheapest slots)
                plan = float(planned_grid_charge[p])
                chg_grid = min(plan, can_charge)
                if chg_grid > 0:
                    soc += chg_grid
                    df_calc.iat[p, df_calc.columns.get_loc("grid_to_battery_kwh")] = chg_grid
                    df_calc.iat[p, df_calc.columns.get_loc("battery_charge_kwh")] += chg_grid
                    # charging increases grid import
                    import_kwh += chg_grid

                # 4) Peak shaving discharge: cap import to thresh_kwh
                #    (only if import above threshold)
                if import_kwh > thresh_kwh + 1e-12:
                    need_dis = import_kwh - thresh_kwh  # kWh we want to cover with battery this slot
                    can_dis = min(max_dis_kwh, soc)
                    dis = min(need_dis, can_dis)
                    if dis > 0:
                        soc -= dis
                        df_calc.iat[p, df_calc.columns.get_loc("battery_to_load_kwh")] = dis
                        df_calc.iat[p, df_calc.columns.get_loc("battery_charge_kwh")] -= dis
                        import_kwh -= dis  # shaved

                # 5) Final grid import/export for reporting
                df_calc.iat[p, df_calc.columns.get_loc("consumption_grid_kwh")] = max(import_kwh, 0.0)
                df_calc.iat[p, df_calc.columns.get_loc("production_grid_kwh")] = max(export_kwh, 0.0)

                # flows
                df_calc.iat[p, df_calc.columns.get_loc("grid_to_load_kwh")] = max(
                    import_kwh - df_calc.iat[p, df_calc.columns.get_loc("grid_to_battery_kwh")], 0.0)
                df_calc.iat[p, df_calc.columns.get_loc("pv_to_grid_kwh")] = max(export_kwh, 0.0)

                df_calc.iat[p, df_calc.columns.get_loc("capacity_kwh")] = soc

        # consumption from PV (for summary like your other modes)
        df_calc["consumption_pv_kwh"] = np.minimum(prod, cons)

        # downstream costs/fees
        self.costs_profits_15min(df_calc)
        df_calc = self.fees_15min(df_calc)
        fees_1m = self.fees_1m(df_calc)
        fees_1y = self.fees_1y(df_calc)

        dict_results = {"15min": df_calc, "1m": fees_1m, "1y": fees_1y}

        total_grid_import = float(df_calc["consumption_grid_kwh"].sum())
        total_grid_export = float(df_calc["production_grid_kwh"].sum())
        total_pv_self = float(df_calc["consumption_pv_kwh"].sum())

        totals = {
            "Restbezug vom Netz": f"{total_grid_import:.0f} kWh",
            "Überschusseinspeißung aus PV": f"{total_grid_export:.0f} kWh",
            "Direktverbrauch aus PV": f"{total_pv_self:.0f} kWh",
            "Batterie laden aus Netz (geplant)": f"{float(df_calc['grid_to_battery_kwh'].sum()):.0f} kWh",
            "Batterie laden aus PV": f"{float(df_calc['pv_to_battery_kwh'].sum()):.0f} kWh",
            "Batterie Entladung (Peak Shaving)": f"{float(df_calc['battery_to_load_kwh'].sum()):.0f} kWh",
        }

        df_calc["profit_Verkauf_am_Standort_(GEA)"] = np.nan
        df_calc.iloc[
            0, df_calc.columns.get_loc("profit_Verkauf_am_Standort_(GEA)")] = total_pv_self * self.price_sell_gea

        self.energy_movement_totals["Peak Shaving"] = totals
        self.results_dict[mode] = dict_results
        self.results_overview[mode] = self.costs_profits_fees_overview(dict_results)

    def costs_profits_fees_overview(self, dict_results):
        overview_dict = {}

        for k in dict_results.keys():
            cols = [c for c in dict_results[k].columns if c.startswith(("cost", "profit", "fee"))]
            sums = dict_results[k][cols].sum()
            overview_dict.update(sums.to_dict())

        return overview_dict

    def costs_profits_15min(self, df_calc):

        df_calc["cost_energy_fixed"] = df_calc["consumption_grid_kwh"] * self.price_fixed_buy
        a = df_calc["consumption_grid_kwh"].to_numpy()
        b = self.day_ahead_price["price_buy"].to_numpy()

        n = min(len(a), len(b))

        df_calc["cost_energy_dayahead"] = a[:n] * b[:n]

        df_calc["profit_energy_fixed"] = df_calc["production_grid_kwh"] * self.price_fixed_sell

        a = df_calc["production_grid_kwh"].to_numpy()
        b = self.day_ahead_price["price_sell"].to_numpy()

        n = min(len(a), len(b))

        df_calc["profit_energy_dayahead"] = a[:n] * b[:n]

    def fees_15min(self, df_calc):
        if isinstance(df_calc.index, pd.MultiIndex):
            times = pd.DatetimeIndex(df_calc.index.get_level_values(0))
        else:
            times = pd.DatetimeIndex(df_calc.index)

        df_calc["period"] = times.map(lambda x: self.get_period(x.month, x.hour))

        split_ts = pd.Timestamp("2026-01-01")
        pre_mask = times < split_ts
        post_mask = ~pre_mask

        # Helper: Gebührenblock für eine Maske berechnen
        def apply_block(mask, ts_for_tariffs):
            if not mask.any():
                return

            nne = {}
            for period in ["SHT", "SNT", "WHT", "WNT"]:
                nne[period] = self.get_grid_costs("Netznutzungsentgelt", self.grid_level, self.location, period=period,
                                                  ts=ts_for_tariffs)

            fnne = {}
            for period in ["SHT", "SNT", "WHT", "WNT"]:
                fnne[period] = self.get_grid_costs("Förderbeitrag-Netznutzungsentgeld", self.grid_level, self.location,
                                                   period=period, ts=ts_for_tariffs)

            nve_bezug = self.get_grid_costs("Netzverlustentgelt-Bezug", self.grid_level, self.location,
                                            ts=ts_for_tariffs)
            fnve_bezug = self.get_grid_costs("Förderbeitrag-Netzverlustentgeld", self.grid_level, self.location,
                                             ts=ts_for_tariffs)
            nve_einspeisen = self.get_grid_costs("Netzverlustentgelt-Einspeisen", self.grid_level, ts=ts_for_tariffs)
            ea = self.get_grid_costs("Elektrizitätsabgabe", self.grid_level, ts=ts_for_tariffs)
            fbn_e = self.get_grid_costs("Förderbeitrag-Netznutzungsentgeld", self.grid_level, ts=ts_for_tariffs)
            fbv_e = self.get_grid_costs("Förderbeitrag-Netzverlustentgeld", self.grid_level, ts=ts_for_tariffs)

            # IMPORTANT: nur auf den Teil anwenden
            part = df_calc.loc[mask]

            df_calc.loc[mask, "fee_bezug_netznutzungsentgelt"] = part.apply(
                lambda x: nne[x["period"]] * x["consumption_grid_kwh"], axis=1
            )
            df_calc.loc[mask, "fee_bezug_förderbeitrag_energie_nutzung"] = part.apply(
                lambda x: fnne[x["period"]] * x["consumption_grid_kwh"], axis=1
            )
            df_calc.loc[mask, "fee_bezug_netzverlustentgelt"] = part["consumption_grid_kwh"] * nve_bezug
            df_calc.loc[mask, "fee_bezug_förderbeitrag_energie_verlust"] = part["consumption_grid_kwh"] * fnve_bezug
            df_calc.loc[mask, "fee_einspeisen_netzverlustentgelt"] = part["production_grid_kwh"] * nve_einspeisen
            df_calc.loc[mask, "fee_bezug_elektrizitätsabgabe"] = part["consumption_grid_kwh"] * ea
            df_calc.loc[mask, "Förderbeitrag_Netznutzungsentgeld_Netzbezug[€/kWh]"] = part[
                                                                                          "consumption_grid_kwh"] * fbn_e
            df_calc.loc[mask, "Förderbeitrag_Netzverlustentgelt_Netzbezug[€/kWh]"] = part[
                                                                                         "consumption_grid_kwh"] * fbv_e

        # Spalten initialisieren (sonst NaNs beim Zusammenfügen)
        fee_cols = [
            "fee_bezug_netznutzungsentgelt",
            "fee_bezug_förderbeitrag_energie_nutzung",
            "fee_bezug_netzverlustentgelt",
            "fee_bezug_förderbeitrag_energie_verlust",
            "fee_einspeisen_netzverlustentgelt",
            "fee_bezug_elektrizitätsabgabe",
            "Förderbeitrag_Netznutzungsentgeld_Netzbezug[€/kWh]",
            "Förderbeitrag_Netzverlustentgelt_Netzbezug[€/kWh]",
        ]
        for c in fee_cols:
            df_calc[c] = 0.0

        # Vor 2026 Block + ab 2026 Block
        apply_block(pre_mask, ts_for_tariffs=pd.Timestamp("2025-12-31"))
        apply_block(post_mask, ts_for_tariffs=pd.Timestamp("2026-01-01"))

        return df_calc

    def fees_15min_only_2025(self, df_calc):
        # Handle both DatetimeIndex and MultiIndex(time, occ)
        if isinstance(df_calc.index, pd.MultiIndex):
            times = pd.DatetimeIndex(df_calc.index.get_level_values(0))
        else:
            times = pd.DatetimeIndex(df_calc.index)

        df_calc["period"] = times.map(lambda x: self.get_period(x.month, x.hour))

        nne = {}
        for period in ["SHT", "SNT", "WHT", "WNT"]:
            nne[period] = self.get_grid_costs("Netznutzungsentgelt", self.grid_level, self.location, period)
        fnne = {}
        for period in ["SHT", "SNT", "WHT", "WNT"]:
            fnne[period] = self.get_grid_costs("Förderbeitrag-Netznutzungsentgeld", self.grid_level, self.location,
                                               period)

        nve_bezug = self.get_grid_costs("Netzverlustentgelt-Bezug", self.grid_level, self.location)
        fnve_bezug = self.get_grid_costs("Förderbeitrag-Netzverlustentgeld", self.grid_level, self.location,
                                         ts=ts_for_tariffs)
        nve_einspeisen = self.get_grid_costs("Netzverlustentgelt-Einspeisen", self.grid_level)
        ea = self.get_grid_costs("Elektrizitätsabgabe", self.grid_level)
        fbn_e = self.get_grid_costs("Förderbeitrag-Netznutzungsentgeld", self.grid_level)
        fbv_e = self.get_grid_costs("Förderbeitrag-Netzverlustentgeld", self.grid_level)

        df_calc["fee_bezug_netznutzungsentgelt"] = df_calc.apply(
            lambda x: nne[x["period"]] * x["consumption_grid_kwh"], axis=1
        )
        df_calc["fee_bezug_förderbeitrag_energie_nutzung"] = df_calc.apply(
            lambda x: fnne[x["period"]] * x["consumption_grid_kwh"], axis=1
        )
        df_calc["fee_bezug_netzverlustentgelt"] = df_calc["consumption_grid_kwh"] * nve_bezug
        df_calc["fee_bezug_förderbeitrag_energie_verlust"] = df_calc["consumption_grid_kwh"] * fnve_bezug
        df_calc["fee_einspeisen_netzverlustentgelt"] = df_calc["production_grid_kwh"] * nve_einspeisen
        df_calc["fee_bezug_elektrizitätsabgabe"] = df_calc["consumption_grid_kwh"] * ea
        df_calc["Förderbeitrag_Netznutzungsentgeld_Netzbezug[€/kWh]"] = df_calc["consumption_grid_kwh"] * fbn_e
        df_calc["Förderbeitrag_Netzverlustentgelt_Netzbezug[€/kWh]"] = df_calc["consumption_grid_kwh"] * fbv_e

        return df_calc

    def fees_15min_prev_version(self, df_calc):
        df_calc["period"] = df_calc.index.map(lambda x: self.get_period(x.month, x.hour))

        nne = {}
        for period in ["SHT", "SNT", "WHT", "WNT"]:
            nne[period] = self.get_grid_costs("Netznutzungsentgelt", self.grid_level, self.location, period)
        fnne = {}
        for period in ["SHT", "SNT", "WHT", "WNT"]:
            fnne[period] = self.get_grid_costs("Förderbeitrag-Netznutzungsentgeld", self.grid_level, self.location,
                                               period)
        nve_bezug = self.get_grid_costs("Netzverlustentgelt-Bezug", self.grid_level, self.location)
        fnve_bezug = self.get_grid_costs("Förderbeitrag-Netzverlustentgeld", self.grid_level, self.location,
                                         ts=ts_for_tariffs)
        nve_einspeisen = self.get_grid_costs("Netzverlustentgelt-Einspeisen", self.grid_level)
        ea = self.get_grid_costs("Elektrizitätsabgabe", self.grid_level)
        fbn_e = self.get_grid_costs("Förderbeitrag-Netznutzungsentgeld", self.grid_level)
        fbv_e = self.get_grid_costs("Förderbeitrag-Netzverlustentgeld", self.grid_level)

        df_calc["fee_bezug_netznutzungsentgelt"] = df_calc.apply(lambda x: nne[x["period"]] * x["consumption_grid_kwh"],
                                                                 axis=1)
        df_calc["fee_bezug_förderbeitrag_energie_nutzung"] = df_calc.apply(
            lambda x: fnne[x["period"]] * x["consumption_grid_kwh"], axis=1)
        df_calc["fee_bezug_netzverlustentgelt"] = df_calc["consumption_grid_kwh"] * nve_bezug
        df_calc["fee_bezug_förderbeitrag_energie_verlust"] = df_calc["consumption_grid_kwh"] * fnve_bezug
        df_calc["fee_einspeisen_netzverlustentgelt"] = df_calc["production_grid_kwh"] * nve_einspeisen
        df_calc["fee_bezug_elektrizitätsabgabe"] = df_calc["consumption_grid_kwh"] * ea
        df_calc["Förderbeitrag_Netznutzungsentgeld_Netzbezug[€/kWh]"] = df_calc["consumption_grid_kwh"] * fbn_e
        df_calc["Förderbeitrag_Netzverlustentgelt_Netzbezug[€/kWh]"] = df_calc["consumption_grid_kwh"] * fbv_e

        return df_calc

    def fees_1m(self, df_calc):
        # --- index -> DatetimeIndex (für Grouper) ---
        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        # --- Monats-Frame (Index = Monatsende) ---
        monthly_avg = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .apply(lambda g: g.nlargest(3).mean())
                .to_frame(name="monthly_peak_power")
                * 4  # kWh/15min -> kW
        )

        monthly_avg["anschlussleistung"] = self.site_power
        month_idx = monthly_avg.index  # MonthEnd timestamps

        # --- Tarife pro Monat ziehen ---
        nnlp_raw = month_idx.map(lambda ts: self.get_grid_costs(
            "Netznutzungsleistungspreis", self.grid_level, self.location, ts=ts
        ))
        fb_raw = month_idx.map(lambda ts: self.get_grid_costs(
            "Förderbeitrag-Leistung", self.grid_level, ts=ts
        ))

        # Robust: erzwinge numerisch + gute Fehlermeldung
        nnlp_m = pd.to_numeric(nnlp_raw, errors="coerce")
        fb_l_m = pd.to_numeric(fb_raw, errors="coerce")

        if nnlp_m.isna().any():
            bad = [(idx, val) for idx, val in zip(month_idx[nnlp_m.isna()], nnlp_raw[nnlp_m.isna()])]
            raise TypeError(
                "get_grid_costs('Netznutzungsleistungspreis', ...) returned non-numeric values. "
                f"Examples: {bad[:5]}"
            )

        if fb_l_m.isna().any():
            bad = [(idx, val) for idx, val in zip(month_idx[fb_l_m.isna()], fb_raw[fb_l_m.isna()])]
            raise TypeError(
                "get_grid_costs('Förderbeitrag-Leistung', ...) returned non-numeric values. "
                f"Examples: {bad[:5]}"
            )

        nnlp_m = nnlp_m.astype(float)
        fb_l_m = fb_l_m.astype(float)

        # default-spalten (damit nix NaN bleibt)
        monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = 0.0
        monthly_avg["fee_bezug_förderbeitrag_leistung"] = 0.0

        # Sonderfall Netzebene 7: Fixwert pro Monat (nicht * timespan, weil monthly_avg bereits pro Monat ist)
        if self.grid_level == 7:
            monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = 48.0 / 12.0
            monthly_avg["fee_bezug_förderbeitrag_leistung"] = 4.695 / 12.0
            return monthly_avg

        # ==========================================================
        # Berechnungsgrundlage 1: Monatsmaximum (kW) * (Preis/12)
        # ==========================================================
        if self.berechnungsgrundlage == 1:
            monthly_max_kw = (
                    df_tmp["consumption_grid_kwh"]
                    .groupby(pd.Grouper(freq="ME"))
                    .max()
                    * 4
            )

            monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = monthly_max_kw * (nnlp_m / 12.0)
            monthly_avg["fee_bezug_förderbeitrag_leistung"] = monthly_max_kw * (fb_l_m / 12.0)
            return monthly_avg

        # ==========================================================
        # Berechnungsgrundlage 2: Jahresleistungsvereinbarung / Obergrenze
        # ==========================================================
        if self.berechnungsgrundlage == 2:
            if self.analysis_mode == "battery_peak_shaving":
                power_kw = float(self.Neue_Leistungsobergrenze) if self.Neue_Leistungsobergrenze != "" else float(
                    self.site_power)
            else:
                power_kw = float(self.Jahresleistungsvereinbarung) if self.Jahresleistungsvereinbarung != "" else float(
                    self.site_power)

            monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = power_kw * (nnlp_m / 12.0)
            monthly_avg["fee_bezug_förderbeitrag_leistung"] = power_kw * (fb_l_m / 12.0)
            return monthly_avg

        # ==========================================================
        # Berechnungsgrundlage 3: Top3-Ø (kW) * (Preis/12)
        # ==========================================================
        if self.berechnungsgrundlage == 3:
            monthly_top3_avg_kw = (
                    df_tmp["consumption_grid_kwh"]
                    .groupby(pd.Grouper(freq="ME"))
                    .apply(lambda g: g.nlargest(3).mean())
                    * 4
            )

            monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = monthly_top3_avg_kw * (nnlp_m / 12.0)
            monthly_avg["fee_bezug_förderbeitrag_leistung"] = monthly_top3_avg_kw * (fb_l_m / 12.0)
            return monthly_avg

        print("Should not happen")
        return monthly_avg

    def fees_1m_only_2025(self, df_calc):
        nnlp = self.get_grid_costs("Netznutzungsleistungspreis", self.grid_level, self.location)
        fb_l = self.get_grid_costs("Förderbeitrag-Leistung", self.grid_level)

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        monthly_avg = (
                df_tmp["consumption_grid_kwh"]
                .groupby(pd.Grouper(freq="ME"))
                .apply(lambda g: g.nlargest(3).mean())
                .to_frame(name="monthly_peak_power")
                * 4  # kWh->kW
        )

        monthly_avg["anschlussleistung"] = self.site_power
        if self.grid_level == 7:
            monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = (48.0 / 12) * self.timespan
            monthly_avg["fee_bezug_förderbeitrag_leistung"] = (4.695 / 12.0) * self.timespan
        elif self.berechnungsgrundlage == 1:
            # Monthly maximum in kW
            monthly_max_kw = (
                    df_tmp["consumption_grid_kwh"]
                    .groupby(pd.Grouper(freq="ME"))
                    .max()
                    * 4  # kWh/15min -> kW
            )
            monthly_fee_eur = monthly_max_kw * (nnlp / 12)  # € per month
            yearly_fee_eur = monthly_fee_eur.sum()  # € per year
            monthly_fee_l = monthly_max_kw * (fb_l / 12)
            yearly_fee_l = monthly_fee_l.sum()

            if self.grid_level == 7:
                monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = (48.0 / 12) * self.timespan
                monthly_avg["fee_bezug_förderbeitrag_leistung"] = (4.695 / 12.0) * self.timespan
            else:
                monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = yearly_fee_eur / 12
            monthly_avg["fee_bezug_förderbeitrag_leistung"] = yearly_fee_l / 12
        elif self.berechnungsgrundlage == 2:
            if self.analysis_mode == "battery_peak_shaving":
                if self.Neue_Leistungsobergrenze != "":
                    # TODO: peak shavin ober grenze als wert nehmen
                    Neue_Leistungsobergrenze = float(self.Neue_Leistungsobergrenze)
                    if self.grid_level == 7:
                        monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = (48.0 / 12) * self.timespan
                        monthly_avg["fee_bezug_förderbeitrag_leistung"] = (4.695 / 12.0) * self.timespan
                    else:
                        monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = Neue_Leistungsobergrenze * (nnlp) / 12
                    monthly_avg["fee_bezug_förderbeitrag_leistung"] = Neue_Leistungsobergrenze * (fb_l / 12)
                else:
                    print("Neue_Leistungsobergrenze ist leer")

                    if self.grid_level == 7:
                        monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = (48.0 / 12) * self.timespan
                        monthly_avg["fee_bezug_förderbeitrag_leistung"] = (4.695 / 12.0) * self.timespan
                    else:
                        monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = self.site_power * (nnlp) / 12
                    monthly_avg["fee_bezug_förderbeitrag_leistung"] = self.site_power * (fb_l / 12)
            else:
                if self.Jahresleistungsvereinbarung != "":
                    jahresleistungsvereinbarung = float(self.Jahresleistungsvereinbarung)
                    if self.grid_level == 7:
                        monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = (48.0 / 12) * self.timespan
                        monthly_avg["fee_bezug_förderbeitrag_leistung"] = (4.695 / 12.0) * self.timespan
                    else:
                        monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = jahresleistungsvereinbarung * (
                            nnlp) / 12
                    monthly_avg["fee_bezug_förderbeitrag_leistung"] = jahresleistungsvereinbarung * (fb_l / 12)
                else:
                    print("Jahresleistungsvereinbarung ist leer")
                    if self.grid_level == 7:
                        monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = (48.0 / 12) * self.timespan
                        monthly_avg["fee_bezug_förderbeitrag_leistung"] = (4.695 / 12.0) * self.timespan
                    else:
                        monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = self.site_power * (nnlp) / 12
                    monthly_avg["fee_bezug_förderbeitrag_leistung"] = self.site_power * (fb_l / 12)
        elif self.berechnungsgrundlage == 3:
            monthly_top3_avg_kw = (
                    df_tmp["consumption_grid_kwh"]
                    .groupby(pd.Grouper(freq="ME"))
                    .apply(lambda g: g.nlargest(3).mean())
                    * 4  # kWh/15min -> kW
            )
            monthly_fee_eur = monthly_top3_avg_kw * (nnlp / 12)  # € per month
            yearly_fee_eur = monthly_fee_eur.sum()  # € per year
            monthly_fee_l = monthly_top3_avg_kw * (fb_l / 12)
            yearly_fee_l = monthly_fee_l.sum()

            if self.grid_level == 7:
                monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = (48.0 / 12) * self.timespan
                monthly_avg["fee_bezug_förderbeitrag_leistung"] = (4.695 / 12.0) * self.timespan
            else:
                monthly_avg["fee_bezug_netznutzungsleistungspreis_fix"] = yearly_fee_eur / 12
            monthly_avg["fee_bezug_förderbeitrag_leistung"] = yearly_fee_l / 12
        else:
            print("Should not happen")
        # monthly_avg["fee_bezug_netznutzungsleistungspreis_peak"] = (monthly_avg["monthly_peak_power"] - self.site_power).clip(lower=0) * (nnlp / 12)

        return monthly_avg

    def fees_1y(self, df_calc):
        # --- index -> DatetimeIndex ---
        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        # Anzahl 15-min intervals pro Jahr im Datensatz
        costs_yearly = df_tmp.groupby(df_tmp.index.year).size().rename("count").to_frame()
        costs_yearly["days"] = costs_yearly.index.map(lambda y: 366 if calendar.isleap(int(y)) else 365)
        costs_yearly["intervals_15min"] = costs_yearly["days"] * 24 * 4
        costs_yearly["ratio"] = costs_yearly["count"] / costs_yearly["intervals_15min"]

        # Förderpauschale je Jahr (Tarifwechsel ab 2026)
        # wir nehmen als Stichtag je Jahr den 01.01.<jahr>
        def fp_for_year(y: int) -> float:
            ts = pd.Timestamp(year=int(y), month=1, day=1)
            return float(self.get_grid_costs("Förderpauschale", self.grid_level, ts=ts))

        costs_yearly["fp"] = costs_yearly.index.map(fp_for_year)
        costs_yearly["fee_bezug_förderpauschale"] = costs_yearly["ratio"] * costs_yearly["fp"]

        # optional: Hilfsspalte fp löschen, wenn du sie nicht sehen willst
        costs_yearly.drop(columns=["fp"], inplace=True)

        return costs_yearly

    def fees_1y_only_2025(self, df_calc):
        fp = self.get_grid_costs("Förderpauschale", self.grid_level)

        if isinstance(df_calc.index, pd.MultiIndex):
            df_tmp = df_calc.copy()
            df_tmp.index = pd.DatetimeIndex(df_tmp.index.get_level_values(0))
        else:
            df_tmp = df_calc

        costs_yearly = df_tmp.groupby(df_tmp.index.year).size().rename("count").to_frame()
        costs_yearly["days"] = costs_yearly.index.map(lambda y: 366 if calendar.isleap(int(y)) else 365)
        costs_yearly["intervals_15min"] = costs_yearly["days"] * 24 * 4
        costs_yearly["ratio"] = costs_yearly["count"] / costs_yearly["intervals_15min"]
        costs_yearly["fee_bezug_förderpauschale"] = costs_yearly["ratio"] * fp
        return costs_yearly

    def fees_1y_prev_version(self, df_calc):
        fp = self.get_grid_costs("Förderpauschale", self.grid_level)

        costs_yearly = df_calc.groupby(df_calc.index.year).size().rename("count").to_frame()
        costs_yearly["days"] = costs_yearly.index.map(lambda y: 366 if calendar.isleap(int(y)) else 365)
        costs_yearly["intervals_15min"] = costs_yearly["days"] * 24 * 4
        costs_yearly["ratio"] = costs_yearly["count"] / costs_yearly["intervals_15min"]
        costs_yearly["fee_bezug_förderpauschale"] = costs_yearly["ratio"] * fp
        return costs_yearly