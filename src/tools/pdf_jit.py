"""A collection of probability density functions and the Logarithms of them.
These are simply jitted functions of the PDFs in PDF.py
ToDo: Might be more elegant using some sort of overload.

December 2021
Jan Albrecht
jan.albrecht@uni-potsdam.de
"""

from numba import njit
from . import pdf as pdf


normal = njit(pdf.normal)
normal_log = njit(pdf.normal_log)
gamma = njit(pdf.gamma)
gamma_log = njit(pdf.gamma_log)
exponential = njit(pdf.exponential)
exponential_log = njit(pdf.exponential_log)
exponentialgamma = njit(pdf.exponentialgamma)
exponentialgamma_log = njit(pdf.exponentialgamma_log)
