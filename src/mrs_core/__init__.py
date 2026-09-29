"""mrs-core: vendor-neutral MR spectroscopy recon and LCModel plumbing.

Shared by SpectroSurfer (mrsi-lcmodel-pipeline), bruker-mrs and cpb-mrs. Arrays
in, arrays out -- no scanner file formats, no study logic. Field- and
protocol-dependent parameters are keyword arguments; the defaults are
SpectroSurfer's 3 T values, and other field strengths pass their own.
"""

__version__ = "0.1.0"
