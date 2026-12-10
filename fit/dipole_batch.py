"""Adapter for the explicitly selected PR dipole batch solver."""
import hashlib
import json

import numpy as np
import pandas as pd

from dipole_batch_solver import predict

SUPPORTED_SIGNATURE = "95ec9b3e5256575ac55f4230eb11c736684d58a9d5e6390411164fd41a29942b"


def signature(card):
    keys = ("kind", "alpha_r", "parameter_expressions", "rho_limit_parameter")
    return hashlib.sha256(json.dumps({k: card[k] for k in keys}, sort_keys=True).encode()).hexdigest()


class DipoleBatch:
    def __init__(self, fluid, constants, q, cv0):
        self.fluid = fluid
        self.constants = constants
        self.q = q
        self.cv0 = cv0

    def prepare(self, points):
        frame = pd.DataFrame.from_records(points, columns=["T", "p_input", "rho_input", "phase", "property"])
        frame[["p_input", "rho_input"]] = frame[["p_input", "rho_input"]].astype(float)
        frame["tc"], frame["b"], frame["M"], frame["k"] = self.constants
        frame["t"] = frame["T"] / frame["tc"]
        frame["q2"] = self.q**2
        frame["cv0"] = [self.cv0(t, self.fluid) if p in {"cv", "cp", "speed_sound"} else np.nan
                        for t, p in zip(frame["T"], frame["property"])]
        return frame

    @staticmethod
    def values(frame, coefficient, *, capture_pressure=False):
        with np.errstate(all="ignore"):
            return predict(frame, coefficient, capture_pressure=capture_pressure)
