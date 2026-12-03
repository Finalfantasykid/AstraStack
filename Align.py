import sys
from typing import TYPE_CHECKING
from lazy import lazy
if TYPE_CHECKING:
    import cv2
    import numpy as np
    import pystackreg
else:
    cv2 = lazy("cv2")
    np = lazy("numpy")
    pystackreg = lazy("pystackreg")
import math
from concurrent.futures.process import BrokenProcessPool
from Globals import *
from WorkerPools import FRAME_POOL
from Video import Video
from ProgressBar import *

class Align:

    DRIFT_NONE = 0
    DRIFT_GRAVITY = 1
    DRIFT_DELTA = 2
    DRIFT_MANUAL = 3
    
    TRANSLATION = 2
    RIGID_BODY = 3
    SCALED_ROTATION = 4
    AFFINE = 6

    def __init__(self, frames):
        self.frames = frames
        self.tmats = [] # (frame, M, diff, sharp)
        self.minX = 0
        self.minY = 0
        self.maxX = 0
        self.maxY = 0
        assert g.ui.reference is not None
        self.height, self.width = g.ui.reference.shape[:2]
        
    def run(self) -> None:
        progress = ProgressBar()
        progress.total = len(self.frames)
        
        #Drifting
        totalFrames = len(self.frames)
        
        x1 = g.driftP1[0]
        y1 = g.driftP1[1]
        
        x2 = g.driftP2[0]
        y2 = g.driftP2[1]
        
        dx = x2 - x1
        dy = y2 - y1
        
        fdx, fdy, fdx1, fdy1 = Align.calcDriftDeltas(dx, dy, 1, totalFrames)
        
        # Area of Interest
        aoi1 = g.areaOfInterestP1
        aoi2 = g.areaOfInterestP2
        
        if(aoi1 != (0,0) and aoi2 != (0,0)):
            aoi1, aoi2 = Align.calcAreaOfInterestCoords(aoi1, aoi2, fdx1, fdy1)
            
        if(abs(aoi1[0] - aoi2[0]) < 10 or
           abs(aoi1[1] - aoi2[0]) < 10 or
           aoi1[0] > self.width - abs(dx) - 10 or
           aoi1[1] > self.height - abs(dy) - 10):
            # If the Area of Interest is too small, just skip it
            aoi1 = (0,0)
            aoi2 = (0,0)
        
        if((x1 == 0 and y1 == 0) or
           (x2 == 0 and y2 == 0)):
            # Cancel drift if only one point was specified
            dx = 0
            dy = 0

        # Aligning
        futures = []
        referenceIndex = int(g.reference) - g.startFrame
            
        try:
            progress.setMessage("Aligning Frames")
            # Load Reference
            assert g.ui.video is not None
            ref = g.ui.video.getFrame(g.ui.video.frames[int(g.reference)], fastestDemosaic=True)
            ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
            refOrig = ref
            
            # Dilate 
            if(g.dilate):
                ref = dilateImg(ref)
            
            # Drift
            rfdx, rfdy, rfdx1, rfdy1 = Align.calcDriftDeltas(dx, dy, referenceIndex, totalFrames)   
            ref = ref[int(rfdy1):int(self.height-rfdy), int(rfdx1):int(self.width-rfdx)]
            
            # Center of Mass
            if(g.driftType == Align.DRIFT_GRAVITY):
                (cx, cy) = centerOfMass(ref)
                C = np.array([[1, 0, int(self.width/2) - int(cx)],
                                [0, 1, int(self.height/2) - int(cy)]], dtype=np.float32)

                ref = cv2.warpAffine(ref, C, (self.width, self.height), flags=cv2.INTER_NEAREST)
                refOrig = cv2.warpAffine(refOrig, C, (self.width, self.height), flags=cv2.INTER_NEAREST)
            
            # Frame Deltas
            deltas = []
            if(g.driftType == Align.DRIFT_DELTA):
                for videoIndex, M1 in enumerate(g.ui.video.deltas[g.startFrame:g.endFrame+1]):
                    C = np.identity(3, dtype=np.float64)
                    for i, M in enumerate(g.ui.video.deltas[g.startFrame:g.endFrame+1]):
                        if((i > videoIndex and i <= int(g.reference) - g.startFrame) or
                           (i > int(g.reference) - g.startFrame and i <= videoIndex)):
                            C = C.dot(M)
                    C = np.array([[1, 0, C[0][2]],
                                    [0, 1, C[1][2]]], dtype=np.float32)
                    if(int(g.reference) - g.startFrame > videoIndex):
                        C[0][2] = -C[0][2]
                        C[1][2] = -C[1][2]
                    deltas.append(C)
                
            # Area of Interest
            ref = cropAreaOfInterest(ref, aoi1, aoi2)
            refOrig = cropAreaOfInterest(refOrig, aoi1, aoi2, rfdx1, rfdy1)
                
            h, w = ref.shape[:2]
            scaleFactor = min(1.0, (100/h))
            
            ref = cv2.resize(ref, (int(w*scaleFactor), int(h*scaleFactor)))
            refOrig = cv2.resize(refOrig, (64, 64))
            
            # Normalize
            if(g.normalize):
                ref = normalizeImg(ref)
                refOrig = normalizeImg(refOrig)
            
            gCopy = cloneGlobals()
            for i in range(0, g.nThreads):
                nFrames = math.ceil(len(self.frames)/g.nThreads)
                frames = self.frames[i*nFrames:(i+1)*nFrames]
                futures.append(FRAME_POOL.submit(align, frames, ref, refOrig, self.width, self.height, w, h,
                                                 scaleFactor, totalFrames, i*nFrames, dx, dy, rfdx1, rfdy1, aoi1, aoi2,
                                                 deltas, ProgressCounter(progress.counter(i), g.nThreads), gCopy))
            
            for i in range(0, g.nThreads):
                tmats, minX, minY, maxX, maxY = futures[i].result()
                self.tmats += tmats
                self.minX = math.floor(min(self.minX, minX))
                self.maxX = math.ceil(max(self.maxX, maxX))
                self.minY = math.floor(min(self.minY, minY))
                self.maxY = math.ceil(max(self.maxY, maxY))
        except BrokenProcessPool:
            progress.stop()
            return
        
        self.tmats = np.array(self.tmats, dtype=object)
        self.tmats[:,3] = g.ui.video.sharps[g.startFrame:g.endFrame+1]
        self.tmats = self.tmats[self.tmats[:,2]!=False]
        
        diffs = self.tmats[:,2].astype(np.float64)
        sharps = self.tmats[:,3].astype(np.float64)
        
        if(len(self.tmats) > 1):
            self.tmats[:,2] = cv2.normalize(diffs, diffs, 0, 1, cv2.NORM_MINMAX)
            self.tmats[:,3] = cv2.normalize(sharps, sharps, 0, 1, cv2.NORM_MINMAX)

        progress.stop()
        g.ui.finishedAlign()
        
    # returns a list of the delta values for the drift points
    @staticmethod
    def calcDriftDeltas(dx, dy, i, totalFrames):
        fdx = dx*i/totalFrames
        fdy = dy*i/totalFrames
        
        if(dx > 0):
            fdx = dx - fdx
        if(dy > 0):
            fdy = dy - fdy
        
        fdx1 = abs(dx - fdx)
        fdy1 = abs(dy - fdy)
            
        fdx = abs(fdx)
        fdy = abs(fdy)
        
        return (fdx, fdy, fdx1, fdy1)
        
    # Returns the Area of Interest coordinates after being drifted
    @staticmethod
    def calcAreaOfInterestCoords(aoi1, aoi2, fdx1, fdy1):
        aoic1 = (int(max(0, aoi1[0] - fdx1)), int(max(0, aoi1[1] - fdy1)))
        aoic2 = (int(max(0, aoi2[0] - fdx1)), int(max(0, aoi2[1] - fdy1)))
        
        # Account for when points are not drawn in top-left, bottom right
        aoi1 = (min(aoic1[0], aoic2[0]), min(aoic1[1], aoic2[1]))
        aoi2 = (max(aoic1[0], aoic2[0]), max(aoic1[1], aoic2[1]))
        return (aoi1, aoi2)
    
    # Returns new min/max X/Y shifts
    @staticmethod
    def calcMinMax(M, minX, maxX, minY, maxY):
        if(M[0][2] < 0):
            minX = min(minX, M[0][2])
        else:
            maxX = max(maxX, M[0][2])
        if(M[1][2] < 0):
            minY = min(minY, M[1][2])
        else:
            maxY = max(maxY, M[1][2])
        return (minX, maxX, minY, maxY)

# Multiprocess function to calculation the transform matricies of each image 
def align(frames: list[int],
          ref: np.ndarray,
          refOrig: np.ndarray,
          w1: int,
          h1: int,
          w: int,
          h: int,
          scaleFactor: float,
          totalFrames: int,
          startFrame: int,
          dx: float,
          dy: float,
          rfdx1: float,
          rfdy1: float,
          aoi1: tuple[int, int],
          aoi2: tuple[int, int],
          deltas: list[np.ndarray],
          progress: ProgressCounter,
          gCopy: Object) -> tuple[list[list], float, float, float, float]:
    i = startFrame
    tmats = []
    minX = minY = maxX = maxY = 0
    assert gCopy.source is not None
    video = Video(gCopy.source)
    
    # Calculate specific scaleFactor for width since it is likely *slightly* different than the height
    wScaleFactor = (int(w*scaleFactor))/w

    if(gCopy.transformation != -1):
        sr = pystackreg.StackReg(gCopy.transformation)
    else:
        sr = None
    
    for c, frame in enumerate(frames):
        try:
            # Load Frame
            movOrig = mov = cv2.cvtColor(video.getFrame(frame, fastestDemosaic=True), cv2.COLOR_BGR2GRAY)

            # Dilate
            if(gCopy.dilate):
                mov = dilateImg(mov)

            # Drift
            fdx, fdy, fdx1, fdy1 = Align.calcDriftDeltas(dx, dy, i, totalFrames)   
            mov = mov[int(fdy1):int(h1-fdy), int(fdx1):int(w1-fdx)]
            
            # Center of Mass
            if(gCopy.driftType == Align.DRIFT_GRAVITY):
                (cx, cy) = centerOfMass(mov)
                C = np.array([[1, 0, int(w1/2) - int(cx)],
                                [0, 1, int(h1/2) - int(cy)]], dtype=np.float32)
                mov = cv2.warpAffine(mov, C, (w1, h1), flags=cv2.INTER_NEAREST)
                
            # Frame Deltas
            if(gCopy.driftType == Align.DRIFT_DELTA):
                C = deltas[c + startFrame]
                C = np.array([[1, 0, int(C[0][2])],
                                [0, 1, int(C[1][2])]], dtype=np.float32)
                mov = cv2.warpAffine(mov, C, (w1, h1), flags=cv2.INTER_NEAREST)
            
            # Area of Interest
            mov = cropAreaOfInterest(mov, aoi1, aoi2)

            # Resize
            mov = cv2.resize(mov, (int(w*scaleFactor), int(h*scaleFactor)))
            
            # Normalize
            if(gCopy.normalize):
                mov = normalizeImg(mov)

            # Stack Registration
            if(sr is not None):
                M = sr.register(mov, ref)
            else:
                M = np.identity(3)
            
            # Scale back up
            M[0][2] /= wScaleFactor # X
            M[1][2] /= scaleFactor # Y

            # Only add if the stack registration actually converged
            if(abs(M[0][2]) >= w or abs(M[1][2]) >= h):
                tmats.append([frame, M, False, 0])
                progress.count(c, len(frames))
                continue

            # Shift the matrix origin to the Area of Interest, and then shift back
            M = shiftOrigin(M, aoi1[0], aoi1[1])
            
            # Add center of mass transform
            if(gCopy.driftType == Align.DRIFT_GRAVITY):
                M[0][2] += int(w1/2) - int(cx)
                M[1][2] += int(h1/2) - int(cy)
                M = shiftOrigin(M, -(int(w1/2) - int(cx)), -(int(h1/2) - int(cy)))
                
            # Add frame delta transform
            if(gCopy.driftType == Align.DRIFT_DELTA):
                C = deltas[c + startFrame]
                M[0][2] += int(C[0][2])
                M[1][2] += int(C[1][2])
                M = shiftOrigin(M, -int(C[0][2]), -int(C[1][2]))
                
            # Add drift transform
            M[0][2] -= int(fdx1) - int(rfdx1)
            M[1][2] -= int(fdy1) - int(rfdy1)
            M = shiftOrigin(M, int(fdx1), int(fdy1))
            
            # Apply transformation to small version to check similarity to reference
            M = np.delete(M, 2, 0)
            movOrig = cv2.warpAffine(movOrig, M, (w1, h1), borderMode=cv2.BORDER_REPLICATE)

            if(aoi1 != (0,0) and aoi2 != (0,0)):
                # Area of Interest
                movOrig = cropAreaOfInterest(movOrig, aoi1, aoi2, rfdx1, rfdy1)
                xFactor = None
                yFactor = None
            else:
                xFactor = 64/movOrig.shape[1]
                yFactor = 64/movOrig.shape[0]
            movOrig = cv2.resize(movOrig, (64, 64))
            
            # Normalize
            if(gCopy.normalize): 
                movOrig = normalizeImg(movOrig)
                
            # Similarity
            diff = calculateDiff(refOrig, movOrig, xFactor, yFactor, M, i)

            # Make sure it isn't going to autocrop to point where the image is too small
            if((aoi1 == (0,0) and aoi2 == (0,0) and abs(M[0][2]) < w1/3 and abs(M[1][2]) < h1/3) or 
               (aoi1 != (0,0) and aoi2 != (0,0) and abs(M[0][2]) < min(w1/3, w1/2 - w/2) and abs(M[1][2]) < min(h1/3, h1/2 - h/2))):
                # Used for auto-crop
                minX, maxX, minY, maxY = Align.calcMinMax(M, minX, maxX, minY, maxY)
            
            tmats.append([frame, M, diff, 0])    
        except Exception as e:
            print(e)
        progress.count(c, len(frames))
        i += 1
    progress.countExtra()
    return (tmats, minX, minY, maxX, maxY)

# Pixels at or below this background level are ignored when calculating the
# center of mass. This represents ~11.8% signal value.
CENTER_OF_MASS_BACKGROUND = 15/255

def centerOfMass(img: np.ndarray) -> tuple[float, float]:
    """Calculates the center of mass of a greyscale image.

    Each pixel is weighted by its squared value above CENTER_OF_MASS_BACKGROUND.

    Args:
        img: Greyscale image on the 0-1 scale.

    Returns:
        The (x, y) coordinates of the center of mass.
    """
    y = range(0, img.shape[0])
    x = range(0, img.shape[1])

    (X,Y) = np.meshgrid(x,y)

    img = img.astype(np.float32)
    img -= CENTER_OF_MASS_BACKGROUND
    img[img<0] = 0
    
    img = img**2

    # Avoid dividing by 0 when there is nothing above the background
    imgSum = max(sys.float_info.min, img.sum())

    x_coord = (X*img).sum() / imgSum
    y_coord = (Y*img).sum() / imgSum
    
    return (x_coord, y_coord)

# Crop image for Area of Interest
def cropAreaOfInterest(img, aoi1, aoi2, fdx=0, fdy=0):
    if(aoi1 != (0,0) and aoi2 != (0,0)):
        img = img[int(aoi1[1]+fdy):int(aoi2[1]+fdy),
                  int(aoi1[0]+fdx):int(aoi2[0]+fdx)]
    return img

# Shifts the position of the origin for rotations etc, and then back to where it was initially
def shiftOrigin(M, x, y):
    if(x != 0 or y != 0):
        t1 = np.array([1, 0, -x, 0, 1, -y, 0, 0, 1]).reshape((3,3))
        t2 = np.array([1, 0,  x, 0, 1,  y, 0, 0, 1]).reshape((3,3))
        M = t2.dot(M.dot(t1))
    return M

# Dilates image
def dilateImg(img: np.ndarray, kSize: int = 25, blurSize: int = 5) -> np.ndarray:
    """Median blurs and dilates an image so alignment follows the overall shape rather than fine detail.

    OpenCV's median blur and dilation are several times faster on uint8 than on float32, so a float image is
    stretched from its own minimum-maximum range to 0-255, filtered as uint8, and mapped back.

    Args:
        img: uint8 or float32 grayscale or color image.
        kSize: Diameter of the elliptical dilation kernel.
        blurSize: Aperture of the median blur.

    Returns:
        The filtered image, with the input's dtype and value range.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kSize, kSize))
    if(img.dtype == np.uint8):
        return cv2.dilate(cv2.medianBlur(img, blurSize), kernel)
    low, high = float(img.min()), float(img.max())
    if(high <= low):
        return img.copy()
    scale = 255/(high - low)
    img8 = cv2.convertScaleAbs(img, alpha=scale, beta=-low*scale)
    img8 = cv2.dilate(cv2.medianBlur(img8, blurSize), kernel)
    return img8.astype(np.float32)/np.float32(scale) + np.float32(low)

def normalizeImg(img: np.ndarray) -> np.ndarray:
    """Stretches an image's values to fill the 0-1 range, in place.

    NOTE: This does NOT preserve colors. Avoid using for anything but greyscale images.

    Args:
        img: Floating point image.

    Returns:
        The normalized image.
    """
    return cv2.normalize(img, img, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

# Returns the similarity between the two images
def calculateDiff(ref, mov, xFactor, yFactor, M, i):
    # Simulate smaller auto-crop
    if(xFactor != None and yFactor != None):
        minX, maxX, minY, maxY = Align.calcMinMax(M, 0, 0, 0, 0)
        minX *= xFactor
        maxX *= xFactor
        minY *= yFactor
        maxY *= yFactor
        h, w = ref.shape[:2]

        ref = ref[int(maxY):int((h+minY)), int(maxX):int((w+minX))]
        mov = mov[int(maxY):int((h+minY)), int(maxX):int((w+minX))]
    
    h, w = ref.shape[:2]

    # Modified Means Squared Difference
    try:
        diff = 1 - np.float64(np.sum((cv2.absdiff(mov.astype(np.float32), ref.astype(np.float32))) ** 2))/(h*w)
    except:
        diff = 0
    return diff
