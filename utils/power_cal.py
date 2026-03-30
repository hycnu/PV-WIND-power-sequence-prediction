import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

class EHenv:
    def __init__(self, pv_data_path='A_Load_profile/max_power_data.csv'):
        """
        EH environment:
        - PV: data-driven interpolation (irradiance -> power)
        - Wind: standard turbine power curve
        """
        self._load_pv_data(pv_data_path)

    # =========================
    # PV model (data-driven)
    # =========================
    def _load_pv_data(self, path):
        try:
            df = pd.read_csv(path, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding='ISO-8859-1')

        data = df.values
        # data[:,0] = irradiance (W/m^2)
        # data[:,1] = PV power (kW)
        self.interp_pv = interp1d(
            data[:, 0],
            data[:, 1],
            kind='cubic',
            fill_value="extrapolate"
        )

    def solar_power(self, irradiance):
        """Irradiance (W/m^2) -> PV power (kW)"""
        irradiance = np.maximum(irradiance, 0.0)
        return self.interp_pv(irradiance)

    # =========================
    # Wind model (power curve)
    # =========================
    def wind_power(self, wind_speed):
        """
        Wind speed (m/s) -> Wind power (kW)
        Standard turbine power curve
        """
        # ---- turbine parameters ----
        P_rated = 25.0      # kW
        V_in = 3.0          # cut-in
        V_rated = 13.0      # rated
        V_out = 25.0        # cut-out

        v = np.asarray(wind_speed)
        P = np.zeros_like(v, dtype=float)

        # cubic region
        mask1 = (v >= V_in) & (v < V_rated)
        P[mask1] = P_rated * ((v[mask1] - V_in) / (V_rated - V_in))**3

        # rated region
        mask2 = (v >= V_rated) & (v < V_out)
        P[mask2] = P_rated

        return P
