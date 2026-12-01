from __future__ import annotations
import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from Constants import AUTO, OFF, DemosaicAlgorithm, MosaicPattern
    from FrameSource import FrameSource
    from UI import UI

class Object():
    TESTING: bool
    ui: UI
    nThreads: int

    # Load
    # None until a file is opened
    source: FrameSource | None
    mosaicPatternChoice: MosaicPattern | OFF | AUTO
    demosaicAlgorithmChoice: DemosaicAlgorithm | AUTO
    startFrame: int
    endFrame: int
    reference: str | int

    # Align
    normalize: bool
    dilate: bool
    alignChannels: bool
    driftType: int
    driftP1: tuple[float, float]
    driftP2: tuple[float, float]
    areaOfInterestP1: tuple[float, float]
    areaOfInterestP2: tuple[float, float]
    transformation: int

    # Stack
    drizzleFactor: float
    drizzleInterpolation: int
    frameSortMethod: int
    autoCrop: bool
    limit: int

    # Process
    sharpen: list[float]
    radius: list[float]
    denoise: list[float]
    level: list[bool]
    deconvolveCircular: bool
    deconvolveGaussian: bool
    deconvolveLinear: bool
    deconvolveCustom: bool
    deconvolveCircularDiameter: float
    deconvolveCircularAmount: float
    deconvolveGaussianDiameter: float
    deconvolveGaussianAmount: float
    deconvolveGaussianSpread: float
    deconvolveLinearDiameter: float
    deconvolveLinearAmount: float
    deconvolveLinearAngle: float
    deconvolveCustomDiameter: float
    deconvolveCustomAmount: float
    deconvolveCustomFile: np.ndarray | None
    showAdaptive: bool
    showDark: bool
    showBright: bool
    deringAdaptive: float
    deringDark: float
    deringBright: float
    deringSize: int
    deringBlend: int
    gamma: float
    blackLevel: float
    value: float
    redAdjust: float
    greenAdjust: float
    blueAdjust: float
    saturation: float
    stretchFunction: int

    # Set in each process before sharpening a channel's wavelet layers
    coeffs: list
    channel: int

g = Object()

g.TESTING = False
g.ui = None  # ty: ignore[invalid-assignment]

def cloneGlobals():
    ui = g.ui
    # The UI can't be copied to other processes
    g.ui = None  # ty: ignore[invalid-assignment]
    gCopy = copy.deepcopy(g)
    g.ui = ui
    return gCopy


