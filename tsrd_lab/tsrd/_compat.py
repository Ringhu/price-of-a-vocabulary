"""numpy compatibility shim. np.trapz was renamed to np.trapezoid in numpy 2.x."""
import numpy as np

if hasattr(np, "trapezoid"):
    _trapz = np.trapezoid
else:                      # numpy < 2.0
    _trapz = np.trapz
