from typing import TYPE_CHECKING
from lazy import lazy
if TYPE_CHECKING:
    import cv2
    import numpy as np
    import pywt
else:
    cv2 = lazy("cv2")
    np = lazy("numpy")
    pywt = lazy("pywt")
import copy
from concurrent.futures import wait
from time import sleep
from deconvolution import *
from Globals import *
from WorkerPools import CHANNEL_POOL, PROCESS_CONTEXT

def colorAdjust(C, adjust):
    C *= (adjust/100)*(g.value/100)
    return C

class Process:

    STRETCH_NONE = 0
    STRETCH_LINEAR = 1
    STRETCH_SQRT = 2
    STRETCH_CBRT = 3
    STRETCH_LOG = 4
    STRETCH_ASINH = 5
    
    LEVEL = 5

    # Side of the square neighbourhood the adaptive dering threshold takes its local mean over
    DERING_ADAPTIVE_BLOCK_SIZE = 15
    
    # This is a crude estimate on how much memory will be used by the sharpening
    # Width * Height * 3Channels * 4bytes * 4coefficients * 5layers * 2(worst case from copying every coefficients layer)
    @staticmethod
    def estimateMemoryUsage(width, height):
        return width*height*3*4*4*Process.LEVEL*2

    def __init__(self, stackedImage: np.ndarray) -> None:
        self.stackedImage = cv2.cvtColor(stackedImage, cv2.COLOR_BGR2RGB)
        self.h, self.w = stackedImage.shape[:2]
        self.mask = None
        self.thresh = None
        self.sharpenedImage = self.stackedImage
        self.debluredImage = self.stackedImage
        self.deringedImage = self.stackedImage
        self.finalImage = self.stackedImage
        self.calculateCoefficients()
        self.processAgain = False
        self.processDeblurAgain = False
        self.processDeringAgain = False
        self.processColorAgain = False
        
    def run(self, processAgain=True, processDeblurAgain=False, processDeringAgain=False, processColorAgain=False):
        self.processAgain = processAgain
        self.processDeblurAgain = processDeblurAgain
        self.processDeringAgain = processDeringAgain
        self.processColorAgain = processColorAgain
        while(self.processAgain or self.processDeblurAgain or self.processDeringAgain or self.processColorAgain):
            if(self.processAgain):
                # Process sharpening, deblur and color
                self.processAgain = False
                self.processDeblurAgain = False
                self.processDeringAgain = False
                self.processColorAgain = False
                self.sharpenLayers()
                self.deblur()
                self.dering()
                self.processColor()
            elif(self.processDeblurAgain):
                # Process deblur and color
                self.processAgain = False
                self.processDeblurAgain = False
                self.processDeringAgain = False
                self.processColorAgain = False
                self.deblur()
                self.dering()
                self.processColor()
            elif(self.processDeringAgain):
                # Only process color
                self.processAgain = False
                self.processDeblurAgain = False
                self.processDeringAgain = False
                self.processColorAgain = False
                self.dering()
                self.processColor()
            else:
                # Only process color
                self.processAgain = False
                self.processDeblurAgain = False
                self.processDeringAgain = False
                self.processColorAgain = False
                self.processColor()
            g.ui.finishedProcessing()
        
    # Calculates the wavelet coefficents for each channel
    def calculateCoefficients(self):
        # Stretch Function
        self.stackedImage = np.clip(self.stackedImage, 0, 1)
        if(g.stretchFunction is not Process.STRETCH_NONE):
            gauss = cv2.resize(self.stackedImage, (100, 100), interpolation=cv2.INTER_LINEAR)
            gauss = cv2.cvtColor(gauss, cv2.COLOR_RGB2HLS)
            (H, V, S) = cv2.split(gauss)
            V = cv2.GaussianBlur(V, (0,0), 2)
            low = V.min()
            self.stackedImage = self.stackedImage - low
            self.stackedImage = np.clip(self.stackedImage, 0, 1)
        if(g.stretchFunction == Process.STRETCH_SQRT):
            self.stackedImage = np.ma.sqrt(self.stackedImage)
        elif(g.stretchFunction == Process.STRETCH_CBRT):
            self.stackedImage = np.cbrt(self.stackedImage)
        elif(g.stretchFunction == Process.STRETCH_LOG):
            # Log and arcsinh aren't scale invariant, and they were originally intended
            # for 0-255 signals but we now use 0-1 signals, so they need to be
            # premultiplied by 255. Bare log(x+1) and arcsinh(x) are more closely related
            # to gamma=1.2 which is near-linear, whereas the original intent is a stretch
            # that resembles gamma=5.
            self.stackedImage = np.log((self.stackedImage*255+1))
        elif(g.stretchFunction == Process.STRETCH_ASINH):
            self.stackedImage = np.arcsinh(self.stackedImage*255)
        if(g.stretchFunction is not Process.STRETCH_NONE):
            # TODO: Stop doing black level normalizations that accidentally shift colors.
            # Either adjust black level somewhere else in the pipeline, or use an
            # alternative black level algorithm that preserves R:G:B ratios.
            # OpenCV's stubs don't allow dst=None, which makes it return a new image.
            self.stackedImage = cv2.normalize(self.stackedImage, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)  # ty: ignore[no-matching-overload]

        (R, G, B) = cv2.split(self.stackedImage)

        with PROCESS_CONTEXT.Manager() as manager:
            num = manager.Value('i', 0)
            lock = manager.Lock()
                
            futures = []
            futures.append(CHANNEL_POOL.submit(calculateChannelCoefficients, R, 'R', num, lock))
            futures.append(CHANNEL_POOL.submit(calculateChannelCoefficients, G, 'G', num, lock))
            futures.append(CHANNEL_POOL.submit(calculateChannelCoefficients, B, 'B', num, lock))
            
            wait(futures)
        
    # Sharpens each channel
    def sharpenLayers(self):
        gCopy = cloneGlobals()

        futures = []
        futures.append(CHANNEL_POOL.submit(sharpenChannelLayers, gCopy))
        futures.append(CHANNEL_POOL.submit(sharpenChannelLayers, gCopy))
        futures.append(CHANNEL_POOL.submit(sharpenChannelLayers, gCopy))
        
        for future in futures:
            result = future.result()
            if(result[0] == 'R'):
                R = result[1]
            elif(result[0] == 'G'):
                G = result[1]
            elif(result[0] == 'B'):
                B = result[1]
                
        self.sharpenedImage = cv2.merge([R, G, B])[:self.h,:self.w]
        
    def deblur(self):
        img = self.sharpenedImage
        # Deconvolve
        if((g.deconvolveCircular and g.deconvolveCircularDiameter > 1) or 
           (g.deconvolveGaussian and g.deconvolveGaussianDiameter > 1) or 
           (g.deconvolveLinear and g.deconvolveLinearDiameter > 1) or
           (g.deconvolveCustom and g.deconvolveCustomFile is not None)):
            # Decompose
            beforeAvg = np.average(img)
            (R, G, B) = cv2.split(img)

            gCopy = cloneGlobals()
            
            futures = []
            futures.append(CHANNEL_POOL.submit(deconvolve, R, gCopy))
            futures.append(CHANNEL_POOL.submit(deconvolve, G, gCopy))
            futures.append(CHANNEL_POOL.submit(deconvolve, B, gCopy))
            
            R = futures[0].result()
            G = futures[1].result()
            B = futures[2].result()
        
            # Recompose
            img = cv2.merge([R, G, B])
            # Brightness tends to darken the image slightly, so adjust the brightness
            try:
                afterAvg = np.average(img)
                factor = beforeAvg / afterAvg
                img *= factor
            except:
                pass
        img[img<0] = 0
        self.debluredImage = img
        
    def dering(self) -> None:
        """Prevent dark halos around bright objects by excluding their dark surroundings from sharpening.

        The dering mask is computed and used to blend together the unsharpened (self.stackedImage) and
        sharpened (self.debluredImage) images.  The final result is stored in self.deringedImage.
        """
        adaptive = g.showAdaptive
        dark = g.showDark and g.deringDark > 0
        bright = g.showBright and g.deringBright > 0
        if(adaptive or dark or bright):
            gray = cv2.cvtColor(self.stackedImage.astype(np.float32), cv2.COLOR_RGB2GRAY)
            thresh = np.zeros((self.h, self.w), dtype=np.float32)
            if(adaptive):
                localMean = cv2.GaussianBlur(
                    src=gray,
                    ksize=(Process.DERING_ADAPTIVE_BLOCK_SIZE, Process.DERING_ADAPTIVE_BLOCK_SIZE),
                    sigmaX=0,
                    borderType=cv2.BORDER_REPLICATE,
                )
                thresh[gray < localMean + g.deringAdaptive] = 1
            if(dark):
                thresh[gray < g.deringDark] = 1
            if(bright):
                thresh[gray > 1 - g.deringBright] = 1
            
            # Dialate the threshold
            if(g.deringSize != 0):
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (abs(g.deringSize)*2+1,abs(g.deringSize)*2+1))
                if(g.deringSize > 0):
                    thresh = cv2.dilate(thresh, kernel)
                else:
                    thresh = cv2.erode(thresh, kernel)
            
            # Blur the thresholds
            if(g.deringBlend > 0):
                thresh = cv2.GaussianBlur(thresh, (0,0), g.deringBlend)
            
            self.thresh = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
            mask = self.thresh
            inv_mask = 1 - mask
            orig = self.stackedImage.astype(np.float32) * mask
            processed = self.debluredImage * inv_mask
            self.deringedImage = orig + processed
        else:
            self.thresh = np.zeros((self.h, self.w, 3), dtype=np.float32)
            self.deringedImage = self.debluredImage
    
    # Apply brightness & color sliders
    def processColor(self):
        img = self.deringedImage
        
        # Black Level
        img = (img - (g.blackLevel/255))*(255/max(1, (255-g.blackLevel)))

        # Decompose
        (R, G, B) = cv2.split(img)
        
        # Color Adjust
        R = colorAdjust(R, g.redAdjust)
        G = colorAdjust(G, g.greenAdjust)
        B = colorAdjust(B, g.blueAdjust)
        
        # Recompose
        img = cv2.merge([R, G, B])
        img = np.clip(img, 0, 1)
        
        # Saturation
        img = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
        (H, V, S) = cv2.split(img)
        S *= g.saturation/100
        img = cv2.merge([H, V, S])
        
        img = cv2.cvtColor(img, cv2.COLOR_HLS2RGB)
        
        # Gamma
        img = np.clip(img, 0, 1)
        img = pow(img, 1/(max(1, g.gamma)/100))
        
        # Clip at 0 and 1
        img = np.clip(img, 0, 1)
        
        self.finalImage = img
        
# Calculates the wavelet coefficents for the specified channel
def calculateChannelCoefficients(C, channel, num, lock):
    # Pad the image so that there is a border large enough so that edge artifacts don't occur
    padding = 2**(Process.LEVEL)
    C = cv2.copyMakeBorder(C, padding, padding, padding, padding, cv2.BORDER_REFLECT)
    
    # Pad so that dimensions are multiples of 2**level
    h, w = C.shape[:2]
    
    hR = (h % 2**Process.LEVEL)
    wR = (w % 2**Process.LEVEL)

    C = cv2.copyMakeBorder(C, 0, (2**Process.LEVEL - hR), 0, (2**Process.LEVEL - wR), cv2.BORDER_REFLECT)
    
    C =  C.astype(np.float32)

    # Compute coefficients
    g.coeffs = list(pywt.swt2(C, 'haar', level=Process.LEVEL, trim_approx=True))
    g.channel = channel
    
    # Make sure that the other processes have completed as well
    with lock:
        num.value += 1
    while(num.value < 3):
        sleep(0.01)
    
# Reconstructs the wavelet using varying intensities of coefficients, 
# as well as unsharp mask for additional sharpening
# and gaussian denoise
def sharpenChannelLayers(gCopy):
    c = g.coeffs
    # Go through each wavelet layer and apply sharpening
    cCopy = []
    for i in range(1, len(c)):
        level = (len(c) - i - 1)
        # Copy the layer if a change is made to the coefficients
        if(gCopy.level[level] and (gCopy.radius[level] > 0 or 
                                   gCopy.sharpen[level] > 0 or 
                                   gCopy.denoise[level] > 0)):
            cCopy.append(copy.deepcopy(c[i]))
        else:
            cCopy.append(None)
            
        # Process Layers
        if(gCopy.level[level]):
            for ci in c[i]:
                # Apply Unsharp Mask
                if(gCopy.radius[level] > 0):
                    unsharp(ci, gCopy.radius[level], 2)
                # Multiply the layer to increase intensity
                if(gCopy.sharpen[level] > 0):
                    factor = (100 - 10*level)
                    cv2.add(ci, ci*gCopy.sharpen[level]*factor, ci)
                # Denoise
                if(gCopy.denoise[level] > 0):
                    unsharp(ci, gCopy.denoise[level], -1)
    
    # Reconstruction
    padding = 2**(Process.LEVEL)
    img=pywt.iswt2(c, 'haar')
    
    # Reset coefficients
    for i in range(1, len(c)):
        if(cCopy[i-1] is not None):
            c[i] = cCopy[i-1]
    
    # Prepare image for saving
    img = img[padding:,padding:]
    
    return (g.channel, img)
    
# Applies an unsharp mask to the specified image
def unsharp(image, radius, strength):
    blur = cv2.GaussianBlur(image, (0,0), radius)
    cv2.addWeighted(
        src1=image,
        alpha=1+strength,
        src2=blur,
        beta=-strength,
        gamma=0,
        dst=image,
    )

