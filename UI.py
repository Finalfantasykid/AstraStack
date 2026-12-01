from __future__ import annotations
from typing import TYPE_CHECKING
from lazy import lazy
if TYPE_CHECKING:
    import cv2
    import numpy as np
    import pystackreg
    import webbrowser
    import psutil
    import json
else:
    cv2 = lazy("cv2")
    np = lazy("numpy")
    pystackreg = lazy("pystackreg")
    webbrowser = lazy("webbrowser")
    psutil = lazy("psutil")
    json = lazy("json")
import subprocess, os, sys
import math
import time
from packaging import version
from threading import Thread

from Preferences import Preferences
from Video import Video, loadPsf
from FrameSource import FrameSource
from Constants import (
    AUTO,
    IMAGE_EXTENSIONS,
    OFF,
    VIDEO_EXTENSIONS,
    DemosaicAlgorithm,
    MosaicPattern,
)
from Align import Align, centerOfMass, dilateImg, normalizeImg
from Stack import Stack, transform
from Process import Process
from Globals import *
from WorkerPools import FRAME_POOL
from deconvolution import *

from gi import require_version
require_version('Gtk', '3.0')
from gi.repository import Gtk, Gdk, GdkPixbuf, GLib

class UI:
    
    LOAD_TAB = 0
    ALIGN_TAB = 1
    STACK_TAB = 2
    PROCESS_TAB = 3
    
    TITLE = "AstraStack"
    VERSION = "2.5.1"
    SNAP_DIR = ""
    HOME_DIR = "~"

    # The options of each demosaic drop-down, in order
    MOSAIC_PATTERN_OPTIONS = (AUTO, OFF, *MosaicPattern)
    DEMOSAIC_ALGORITHM_OPTIONS = (AUTO, *DemosaicAlgorithm)

    # These are None until the user gets to the step that sets them.
    video: Video | None
    align: Align | None
    stack: Stack | None
    process: Process | None
    mousePosition: tuple[int, int] | None
    reference: np.ndarray | None
    
    def __init__(self) -> None:
        self.preferences = Preferences()
        self.newVersionUrl = ""
        self.video = None
        self.updatingDemosaic = False
        self.align = None
        self.stack = None
        self.process = None
        self.mousePosition = None
        self.clickedDriftP1 = False
        self.clickedDriftP2 = False
        self.clickedAreaOfInterest = False
        
        self.builder = Gtk.Builder()
        self.builder.add_from_file(UI.SNAP_DIR + "ui/ui.glade")
        
        if(self.preferences.get('darkTheme')):
            self.builder.get_object("theme2").set_active(True)
            self.changeTheme()
        
        self.window = self.builder.get_object("mainWindow")
        self.saveDialog = self.builder.get_object("saveDialog")
        self.openDialog = self.builder.get_object("openDialog")
        self.preferencesDialog = self.builder.get_object("preferencesDialog")
        self.tabs = self.builder.get_object("tabs")
        self.cpus = self.builder.get_object("cpus")
        self.mosaicPattern = self.builder.get_object("mosaicPattern")
        self.demosaicAlgorithm = self.builder.get_object("demosaicAlgorithm")
        self.progressBox = self.builder.get_object("progressBox")
        self.progress = self.builder.get_object("progress")
        self.processSpinner = self.builder.get_object("processSpinner")
        self.frame = self.builder.get_object("frame")
        self.overlay = self.builder.get_object("overlay")
        self.qualityImage = self.builder.get_object("qualityImage")
        self.psfImage = self.builder.get_object("psfImage")
        self.histImage = self.builder.get_object("histImage")
        self.frameSlider = self.builder.get_object("frameSlider")
        self.frameScale = self.builder.get_object("frameScale")
        self.startFrame = self.builder.get_object("startFrame")
        self.endFrame = self.builder.get_object("endFrame")
        self.normalize = self.builder.get_object("normalize")
        self.dilate = self.builder.get_object("dilate")
        self.alignChannels = self.builder.get_object("alignChannels")
        self.autoCrop = self.builder.get_object("autoCrop")
        self.driftType = self.builder.get_object("driftType")
        self.transformation = self.builder.get_object("transformation")
        self.bitDepth = self.builder.get_object("bitDepth")
        self.drizzleFactor = self.builder.get_object("drizzleFactor")
        self.drizzleInterpolation = self.builder.get_object("drizzleInterpolation")
        self.frameSort = self.builder.get_object("frameSort")
        self.limit = self.builder.get_object("limit")
        self.limitPercent = self.builder.get_object("limitPercent")
        self.averageRadio = self.builder.get_object("averageRadio")
        self.medianRadio = self.builder.get_object("medianRadio")
        self.showMask = self.builder.get_object("showMask")
        self.reference = None
        
        # GTK 3's patterns are case-sensitive, so each extension is matched in lower and upper case
        for filterName, extensions in [
            ("imageFilter", IMAGE_EXTENSIONS),
            ("supportedInputsFilter", IMAGE_EXTENSIONS | VIDEO_EXTENSIONS),
        ]:
            fileFilter = self.builder.get_object(filterName)
            for extension in sorted(extensions):
                fileFilter.add_pattern("*" + extension)
                fileFilter.add_pattern("*" + extension.upper())

        for combo in (self.mosaicPattern, self.demosaicAlgorithm):
            # Each item's text, and whether the loaded video supports it, which greys it out if not
            combo.set_model(Gtk.ListStore(str, bool))
            cell = Gtk.CellRendererText()
            combo.pack_start(cell, True)
            combo.add_attribute(cell, "text", 0)
            combo.add_attribute(cell, "sensitive", 1)

        self.openDialog.set_preview_widget(Gtk.Image())
        self.saveDialog.set_preview_widget(Gtk.Image())
        
        self.builder.get_object("alignTab").set_sensitive(False)
        self.builder.get_object("stackTab").set_sensitive(False)
        self.builder.get_object("processTab").set_sensitive(False)
        
        self.builder.get_object("deconvolveCircularDiameterWidget").add_mark(1, Gtk.PositionType.TOP, None)
        self.builder.get_object("deconvolveCircularAmountWidget").add_mark(25, Gtk.PositionType.TOP, None)
        self.builder.get_object("deconvolveGaussianDiameterWidget").add_mark(1, Gtk.PositionType.TOP, None)
        self.builder.get_object("deconvolveGaussianAmountWidget").add_mark(25, Gtk.PositionType.TOP, None)
        self.builder.get_object("deconvolveLinearDiameterWidget").add_mark(1, Gtk.PositionType.TOP, None)
        self.builder.get_object("deconvolveLinearAmountWidget").add_mark(25, Gtk.PositionType.TOP, None)
        self.builder.get_object("deconvolveLinearAngleWidget").add_mark(0, Gtk.PositionType.TOP, None)
        self.builder.get_object("deconvolveCustomAmountWidget").add_mark(25, Gtk.PositionType.TOP, None)
        self.builder.get_object("deringAdaptive").add_mark(0, Gtk.PositionType.TOP, None)
        self.builder.get_object("deringDark").add_mark(0, Gtk.PositionType.TOP, None)
        self.builder.get_object("deringBright").add_mark(0, Gtk.PositionType.TOP, None)
        self.builder.get_object("deringSize").add_mark(0, Gtk.PositionType.TOP, None)
        self.builder.get_object("deringBlend").add_mark(1, Gtk.PositionType.TOP, None)
        self.builder.get_object("blackLevel").add_mark(0, Gtk.PositionType.TOP, None)
        self.builder.get_object("gamma").add_mark(100, Gtk.PositionType.TOP, None)
        self.builder.get_object("value").add_mark(100, Gtk.PositionType.TOP, None)
        self.builder.get_object("red").add_mark(100, Gtk.PositionType.TOP, None)
        self.builder.get_object("green").add_mark(100, Gtk.PositionType.TOP, None)
        self.builder.get_object("blue").add_mark(100, Gtk.PositionType.TOP, None)
        self.builder.get_object("saturation").add_mark(100, Gtk.PositionType.TOP, None)

        self.disableScroll()
        
        self.cpus.set_upper(min(61, os.cpu_count() or 1)) # 61 is the maximum that Windows allows
        self.cpus.set_value(min(61, math.ceil(self.preferences.get("cpus", (os.cpu_count() or 1)/2))))

        self.processThread = None
        
        self.builder.connect_signals(self)
        
        # Needed so it can be temporarily removed
        self.limitPercentSignal = self.limitPercent.connect("value-changed", self.setLimitPercent)
        
        # Default Open/Save Dialog buttons
        self.openDialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
        self.openDialog.add_button("Open", Gtk.ResponseType.OK)
        self.saveDialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
        self.saveDialog.add_button("Save", Gtk.ResponseType.OK)
        
        g.driftP1 = (0, 0)
        g.driftP2 = (0, 0)
        
        g.areaOfInterestP1 = (0, 0)
        g.areaOfInterestP2 = (0, 0)
        
        g.mosaicPatternChoice = AUTO
        g.demosaicAlgorithmChoice = AUTO
        
        g.limit = 0
        
        g.sharpen = [0.0]*5
        g.radius  = [0.0]*5
        g.denoise = [0.0]*5
        g.level   = [False]*5
        
        g.stretchFunction = Process.STRETCH_NONE

        self.window.show_all()
        self.loadOpenCV()
        self.setThreads()
        self.checkNewVersion()
        self.setProgress()
        self.updateDemosaicChoices()
        self.setNormalize()
        self.setDilate()
        self.setAlignChannels()
        self.setDriftType()
        self.setTransformation()
        self.setDrizzleFactor()
        self.setDrizzleInterpolation()
        self.setFrameSortMethod()
        self.setAutoCrop()
        self.frameScale.set_sensitive(False)
        
        g.source = None
        g.reference = "0"
        g.deconvolveCustomFile = None
        
    # Cancels scroll event for widget
    def propagateScroll(self, widget, event):
        Gtk.propagate_event(widget.get_parent(), event)
        
    # Disables the scroll event from some fields
    def disableScroll(self):
        mask = Gdk.EventMask.BUTTON_MOTION_MASK | Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.BUTTON_RELEASE_MASK | Gdk.EventMask.KEY_RELEASE_MASK | Gdk.EventMask.TOUCH_MASK
        self.builder.get_object("denoiseWidget1").set_events(mask)
        self.builder.get_object("denoiseWidget2").set_events(mask)
        self.builder.get_object("denoiseWidget3").set_events(mask)
        self.builder.get_object("denoiseWidget4").set_events(mask)
        self.builder.get_object("denoiseWidget5").set_events(mask)
        
        self.builder.get_object("radiusWidget1").set_events(mask)
        self.builder.get_object("radiusWidget2").set_events(mask)
        self.builder.get_object("radiusWidget3").set_events(mask)
        self.builder.get_object("radiusWidget4").set_events(mask)
        self.builder.get_object("radiusWidget5").set_events(mask)
    
    # Shows the error dialog with the given title and message
    def showErrorDialog(self, message):
        dialog = self.builder.get_object("errorDialog")
        dialog.format_secondary_text(message)
        response = dialog.run()
        dialog.hide()
        return response
        
    # Shows the warning dialog with the given title and message
    def showWarningDialog(self, message):
        dialog = self.builder.get_object("warningDialog")
        dialog.format_secondary_text(message)
        response = dialog.run()
        dialog.hide()
        return response
        
    # Opens the About dialog
    def showAbout(self, *args):
        dialog = self.builder.get_object("about")
        dialog.set_program_name(UI.TITLE)
        dialog.set_version(UI.VERSION)
        dialog.run()
        dialog.hide()
        
    # Resets the env to a 'clean' version not tainted by pyinstaller
    def cleanseEnv(self):
        env = dict(os.environ)  # make a copy of the environment
        lp_key = 'LD_LIBRARY_PATH'  # for GNU/Linux and *BSD.
        lp_orig = env.get(lp_key + '_ORIG')
        if lp_orig is not None:
            env[lp_key] = lp_orig  # restore the original, unmodified value
        else:
            # This happens when LD_LIBRARY_PATH was not set.
            # Remove the env var as a last resort:
            env.pop(lp_key, None)
        # 'Clean' some other variables so they aren't using astrastack paths
        env.pop("GTK_PATH", None)
        env.pop("GTK_DATA_PREFIX", None)
        env.pop("XDG_DATA_DIRS", None)
        env.pop("GIO_MODULE_DIR", None)
        env.pop("PANGO_LIBDIR", None)
        env.pop("GDK_PIXBUF_MODULE_FILE", None)
        env.pop("GI_TYPELIB_PATH", None)
        return env
    
    # When a link in the about dialog is clicked
    def clickAboutLink(self, dialog, url):
        if os.name == 'posix': # For Linux
            subprocess.Popen(('xdg-open', url), env=self.cleanseEnv())
            return True
        else:
            webbrowser.open(url)
            return True
        return False
        
    # Opens the user manual in the default pdf application
    def showManual(self, *args):
        print(sys.platform)
        if sys.platform.startswith('darwin'):
            subprocess.call(('open', "manual/Manual.pdf"))
        elif os.name == 'nt': # For Windows
            os.startfile("manual\\Manual.pdf")
        elif os.name == 'posix': # For Linux
            # Now open the file
            subprocess.Popen(('xdg-open', UI.SNAP_DIR + "manual/Manual.pdf"), env=self.cleanseEnv())
        
    # Disable inputs
    def disableUI(self):
        self.builder.get_object("tabs").set_sensitive(False)
        self.builder.get_object("toolbar").set_sensitive(False)
        
    # Enable inputs
    def enableUI(self):
        self.builder.get_object("tabs").set_sensitive(True)
        self.builder.get_object("toolbar").set_sensitive(True)
        
    # The following is needed to forcibly refresh the value spacing of the slider
    def fixFrameSliderBug(self):
        self.frameScale.set_value_pos(Gtk.PositionType.RIGHT)
        self.frameScale.set_value_pos(Gtk.PositionType.LEFT)
        
    # Loads opencv asynchronously
    def loadOpenCV(self):
        def load():
            time.sleep(0.5)
            import cv2  # noqa: F401
            return
        thread = Thread(target=load, args=())
        thread.start()
        
    # Sets the number of threads to use
    def setThreads(self, *args):
        g.nThreads = int(self.cpus.get_value())
        self.preferences.set("cpus", g.nThreads)
        # The next job creates a pool of the new size
        FRAME_POOL.drop()
            
    # Change the theme of the application
    def changeTheme(self, *args):
        theme1 = self.builder.get_object("theme1")
        theme2 = self.builder.get_object("theme2")
        settings = Gtk.Settings.get_default()
        if(theme1.get_active()):
            settings.set_property("gtk-application-prefer-dark-theme", False)
            self.preferences.set("darkTheme", False)
        elif(theme2.get_active()):
            settings.set_property("gtk-application-prefer-dark-theme", True)
            self.preferences.set("darkTheme", True)
        
    # Checks github to see if there is a new version available
    def checkNewVersion(self):
        def callUrl():
            import ssl
            import urllib.request
            ssl._create_default_https_context = ssl._create_unverified_context  # ty: ignore[invalid-assignment]
            try:
                if(not g.TESTING):
                    contents = urllib.request.urlopen("https://api.github.com/repos/Finalfantasykid/AstraStack/releases/latest").read()
                    obj = json.loads(contents)
                    if(version.parse(obj['name']) > version.parse(UI.VERSION)):
                        self.newVersionUrl = "https://astrastack.ca/?page=download"
                        button.show()
            except:
                return
        button = self.builder.get_object("newVersion")
        button.hide()
        if('SNAP' not in os.environ):
            thread = Thread(target=callUrl, args=())
            thread.start()
        
    # Opens the GitHub releases page in a browser
    def clickNewVersion(self, *args):
        if os.name == 'posix': # For Linux
            # Now open the file
            subprocess.Popen(('xdg-open', self.newVersionUrl), env=self.cleanseEnv())
        else:
            webbrowser.open(self.newVersionUrl)
    
    # Checks to see if there will be enough memory to process the image
    def checkMemory(self, w=0, h=0):
        if(Process.estimateMemoryUsage(w, h) > psutil.virtual_memory().available):
            response = self.showWarningDialog("Your system may not have enough memory to process this file, are you sure you want to continue?")
            return (response == Gtk.ResponseType.YES)
        return True
    
    # Returns a new GdkPixbuf from the given image
    def createPixbuf(self, img):
        z = img.tobytes()
        Z = GLib.Bytes.new(z)
        height, width = img.shape[:2]
        return GdkPixbuf.Pixbuf.new_from_bytes(Z, GdkPixbuf.Colorspace.RGB, False, 8, width, height, width*3)
    
    def updatePreview(self, dialog: Gtk.FileChooser) -> None:
        """Shows a thumbnail of the file selected in the file chooser, or hides the preview.

        Args:
            dialog: The file chooser.
        """
        path = dialog.get_preview_filename()
        pixbuf = None
        if(path != None and os.path.isfile(path)):
            try:
                source = FrameSource.open(path)
                try:
                    img = source.thumbnail()
                finally:
                    source.close()
                pixbuf = self.createPixbuf(img)
            except Exception:
                pass
        if(pixbuf is not None):
            # Valid pixbuf
            maxwidth, maxheight = 250, 250
            width, height = pixbuf.get_width(), pixbuf.get_height()
            scale= min(maxwidth/width, maxheight/height)
            if(scale<1):
                width, height= int(width*scale), int(height*scale)
                pixbuf= pixbuf.scale_simple(width, height, GdkPixbuf.InterpType.BILINEAR)

            dialog.get_preview_widget().set_size_request(width + 10, height + 10)
            dialog.get_preview_widget().set_from_pixbuf(pixbuf.copy())
            dialog.set_preview_widget_active(True)
        else:
            dialog.set_preview_widget_active(False)

    def openFile(self, *args: object) -> None:
        """Opens the file chooser and loads the chosen video, image or image sequence.

        Args:
            *args: The signal's arguments, unused.
        """
        self.openDialog.set_filter(self.builder.get_object("supportedInputsFilter"))
        self.openDialog.set_current_folder(os.path.expanduser(UI.HOME_DIR))
        self.openDialog.set_select_multiple(True)
        response = self.openDialog.run()
        self.openDialog.hide()
        chosenPaths = self.openDialog.get_filenames()
        if(response == Gtk.ResponseType.OK):
            self.disableUI()
            thread = Thread(target=self.openSource, args=(chosenPaths,))
            thread.start()

    def openSource(self, paths: list[str]) -> None:
        """Opens the chosen files as a source and counts its frames, then loads it on the GTK thread.

        Runs in its own thread, since opening a source and counting its frames can be slow.

        Args:
            paths: The chosen files.
        """
        try:
            source = FrameSource.open(paths[0] if len(paths) == 1 else paths)
        except ValueError as error:
            message = str(error)
            def showError() -> None:
                """Shows why the files couldn't be opened and loads nothing."""
                self.showErrorDialog(message)
                self.enableUI()
            GLib.idle_add(showError)
            return
        frameCount = source.frameCount()
        # pre-cache the supportedMosaicPatterns.
        try:
            source.supportedMosaicPatterns()
        except Exception:
            # Tolerate a corrupt first frame that supportedMosaicPatterns() may try to read.
            pass
        def load() -> None:
            """Loads the source: one frame goes straight to Process, more go through Align and Stack."""
            if(frameCount == 1):
                self.loadSingleFrame(source)
            else:
                self.loadFrames(source)
        GLib.idle_add(load)

    def loadFrames(self, source: FrameSource) -> None:
        """Starts loading a source of several frames to align and stack. finishedVideo is called when it's done.

        Args:
            source: The source.
        """
        try:
            g.source = source
            self.video = Video(source)
            self.updateDemosaicChoices()
            self.video.checkMemory()
            thread = Thread(target=self.video.run, args=())
            thread.start()
        except MemoryError:
            self.enableUI()

    def loadSingleFrame(self, source: FrameSource) -> None:
        """Loads a source of one frame straight into the Process tab.

        Args:
            source: The source.
        """
        g.source = source
        try:
            self.video = Video(source)
            self.updateDemosaicChoices()
            self.video.checkMemory()

            self.window.set_title(self.sourceTitle() + " - " + UI.TITLE)
            self.saveDialog.set_current_name("")

            self.stack = None
            self.process = Process(self.video.getFrame(index=0))
            # Release what the source holds, as Video.run does; Process has its own copy of the frame
            source.close()
            self.builder.get_object("alignTab").set_sensitive(False)
            self.builder.get_object("stackTab").set_sensitive(False)
            self.builder.get_object("processTab").set_sensitive(True)
            self.tabs.set_current_page(UI.PROCESS_TAB)

            img = cv2.cvtColor(
                self.video.getFrame(
                    index=0,
                    toDtype=np.uint8,
                ),
                cv2.COLOR_BGR2RGB,
            )
            pixbuf = self.createPixbuf(img)
            self.frame.set_from_pixbuf(pixbuf.copy())
        except MemoryError:
            pass
        except Exception as error: # Open Failed
            print(error)
            self.showErrorDialog("There was an error opening the image, make sure it is a valid image.")
        self.enableUI()

    def sourceTitle(self) -> str:
        """Returns the name of the loaded source for the window title.

        Returns:
            The file's name, or the first and last file names of an image sequence.
        """
        assert g.source is not None
        paths = g.source.filePaths()
        if(len(paths) > 1):
            return os.path.basename(paths[0]) + " ... " + os.path.basename(paths[-1])
        return os.path.basename(paths[0])

    # Opens the file chooser to save the final image
    def saveFileDialog(self, *args: object) -> None:
        from pathlib import Path
        self.saveDialog.set_current_folder(os.path.expanduser(UI.HOME_DIR))
        if(self.saveDialog.get_current_name() == ""):
            # Set default file to save if empty
            assert g.source is not None
            paths = g.source.filePaths()
            if(len(paths) > 1):
                self.saveDialog.set_current_name(Path(paths[0]).stem + "_" + Path(paths[-1]).stem + ".png")
            else:
                self.saveDialog.set_current_name(Path(paths[0]).stem + ".png")
        def start():
            response = self.saveDialog.run()
            if(response == Gtk.ResponseType.OK):
                fileName = self.saveDialog.get_filename()
                try:
                    while(self.processThread != None and self.processThread.is_alive()):
                        time.sleep(0.1) # Make sure the file isn't still being processed
                    bitDepth = self.bitDepth.get_active_text()
                    assert self.process is not None
                    if(bitDepth == "8-bit"):
                        cv2.imwrite(fileName, cv2.cvtColor(np.around(self.process.finalImage*255).astype('uint8'), cv2.COLOR_RGB2BGR))
                    elif(bitDepth == "16-bit"):
                        if(fileName.endswith(".png") or fileName.endswith(".tif") or fileName.endswith(".tiff")):
                            cv2.imwrite(fileName, cv2.cvtColor(np.around(self.process.finalImage*65535).astype('uint16'), cv2.COLOR_RGB2BGR))
                        else:
                            self.showErrorDialog("Only .png and .tif are supported for 16-bit images")
                            start()
                except: # Save Failed
                    self.showErrorDialog("There was an error saving the image, make sure it is a valid file extension.")
        start()
        self.saveDialog.hide()
        
    def finishedVideo(self) -> None:
        """Handler for when the frames finish loading; prepares and moves on to the Align tab."""
        def update():
            assert self.video is not None
            self.tabs.next_page()
           
            self.frameScale.set_sensitive(True)
           
            self.startFrame.set_lower(0)
            self.startFrame.set_upper(len(self.video.frames)-1)
            self.startFrame.set_value(0)
            
            self.endFrame.set_upper(len(self.video.frames)-1)
            self.endFrame.set_lower(0)
            self.endFrame.set_value(len(self.video.frames)-1)
            
            g.driftP1 = (0, 0)
            g.driftP2 = (0, 0)
            g.areaOfInterestP1 = (0, 0)
            g.areaOfInterestP2 = (0, 0)
            g.reference = self.video.sharpest
            self.frameSlider.set_value(self.video.sharpest)

            self.setReference()
            self.setStartFrame()
            self.setEndFrame()
            self.setDriftPoint()
            self.enableUI()
            if self.video.skippedCount() > 0:
                self.showErrorDialog(
                    "Not all images were added to the stack.  "
                    "Make sure they are all the same dimensions."
                )
            self.window.set_title(self.sourceTitle() + " - " + UI.TITLE)
            self.saveDialog.set_current_name("")

            self.builder.get_object("alignTab").set_sensitive(True)
            self.builder.get_object("stackTab").set_sensitive(False)
            self.builder.get_object("processTab").set_sensitive(False)
            self.stack = None
        GLib.idle_add(update)
        
    def openPSF(self, *args: object) -> None:
        """Opens the file chooser and loads the chosen image as the custom PSF.

        Args:
            *args: The signal's arguments, unused.
        """
        self.openDialog.set_current_folder(os.path.expanduser(UI.HOME_DIR))
        self.openDialog.set_select_multiple(False)
        self.openDialog.set_filter(self.builder.get_object("imageFilter"))
        response = self.openDialog.run()
        self.openDialog.hide()
        if(response == Gtk.ResponseType.OK):
            try:
                g.deconvolveCustomFile = loadPsf(self.openDialog.get_filename())
            except Exception:
                self.showErrorDialog("There was an error opening the PSF, make sure it is a valid image.  The PSF should be no larger than 100x100.")
            self.processImage(self.builder.get_object("deconvolveCustomFile"))
       
    def updateDemosaicChoices(self) -> None:
        """Resolves the demosaic choice for the loaded video, and shows it in the two drop-downs.

        Every option is listed. Before a video is loaded every option is offered; after, the ones the video doesn't
        support are greyed out, a choice of one reverts to Auto, and each Auto item says what it resolved to.
        """
        source = None if self.video is None else self.video.source
        if(source is not None):
            g.mosaicPatternChoice, g.demosaicAlgorithmChoice = source.dropUnsupportedDemosaicChoices(
                pattern=g.mosaicPatternChoice,
                algorithm=g.demosaicAlgorithmChoice,
            )
            # Transfer the demosaic choices to the FrameSource state.
            source.setDemosaicChoices(
                pattern=g.mosaicPatternChoice,
                algorithm=g.demosaicAlgorithmChoice,
                rememberedPattern=self.rememberedPattern(),
            )
            if(self.stack is None):
                # Process holds the frame as read with the old choices; processImage reads it again
                self.process = None
        self.showDemosaicChoices(source)

    def showDemosaicChoices(self, source: FrameSource | None) -> None:
        """Shows the demosaic choices in the two drop-downs, greying out the options the source doesn't support.

        The Algorithm drop-down is hidden unless the frames are demosaiced, so it never shows beside Pattern as a
        second, look-alike Auto.

        Args:
            source: The loaded source, which has resolved the choices; or None before one is loaded, when every
                option is offered.
        """
        if(source is None):
            demosaiced = isinstance(g.mosaicPatternChoice, MosaicPattern)
        else:
            demosaiced = source.demosaicParams is not None
        supportedPatterns = [OFF, *MosaicPattern]
        supportedAlgorithms = list(DemosaicAlgorithm)
        patternAutoText = algorithmAutoText = "Auto"
        if(source is not None):
            supportedPatterns = source.supportedMosaicPatterns()
            supportedAlgorithms = source.supportedDemosaicAlgorithms()
            # An Auto item says what it resolved to only when chosen, never what Auto would pick instead
            pattern, algorithm = source.demosaicParamsDisplayNames()
            if(g.mosaicPatternChoice is AUTO):
                patternAutoText = f"Auto ({pattern})"
            if(g.demosaicAlgorithmChoice is AUTO):
                algorithmAutoText = f"Auto ({algorithm})"
        self.updatingDemosaic = True
        try:
            # Pattern drop-down, its unsupported options greyed out
            model = self.mosaicPattern.get_model()
            model.clear()
            model.append([patternAutoText, True])
            for option in UI.MOSAIC_PATTERN_OPTIONS[1:]:
                model.append([str(option), option in supportedPatterns])
            self.mosaicPattern.set_active(UI.MOSAIC_PATTERN_OPTIONS.index(g.mosaicPatternChoice))
            # Algorithm drop-down, its unsupported options greyed out
            model = self.demosaicAlgorithm.get_model()
            model.clear()
            model.append([algorithmAutoText, True])
            for option in UI.DEMOSAIC_ALGORITHM_OPTIONS[1:]:
                model.append([str(option), option in supportedAlgorithms])
            self.demosaicAlgorithm.set_active(UI.DEMOSAIC_ALGORITHM_OPTIONS.index(g.demosaicAlgorithmChoice))
        finally:
            self.updatingDemosaic = False
        self.demosaicAlgorithm.set_visible(demosaiced)

    def rememberedPattern(self) -> MosaicPattern | None:
        """Returns the pattern the user last picked, which setMosaicPattern stores as a preference."""
        try:
            return MosaicPattern(self.preferences.get("lastMosaicPattern"))
        except ValueError:
            return None

    def setMosaicPattern(self, *args: object) -> None:
        """Handler for the Pattern drop-down: uses the choice, remembers an explicit one and updates the preview.

        Args:
            *args: The signal's arguments, unused.
        """
        if(not self.updatingDemosaic):
            g.mosaicPatternChoice = UI.MOSAIC_PATTERN_OPTIONS[self.mosaicPattern.get_active()]
            if(isinstance(g.mosaicPatternChoice, MosaicPattern)):
                self.preferences.set("lastMosaicPattern", str(g.mosaicPatternChoice))
            self.updateDemosaicChoices()
            self.updateImage()

    def setDemosaicAlgorithm(self, *args: object) -> None:
        """Handler for the Algorithm drop-down: uses the choice and updates the preview.

        Args:
            *args: The signal's arguments, unused.
        """
        if(not self.updatingDemosaic):
            g.demosaicAlgorithmChoice = UI.DEMOSAIC_ALGORITHM_OPTIONS[self.demosaicAlgorithm.get_active()]
            self.updateDemosaicChoices()
            self.updateImage()

    # Called when the tab is changed.  Updates parts of the UI based on the tab
    def changeTab(self, notebook, page, page_num, user_data=None):
        # Process works on an image that is already demosaiced, so the choices are made on the other tabs
        self.builder.get_object("demosaicBox").set_sensitive(page_num != UI.PROCESS_TAB)
        if((page_num == UI.LOAD_TAB or page_num == UI.ALIGN_TAB) and self.video is not None):
            self.setStartFrame()
            self.setEndFrame()
            if(len(self.video.frames) > 0):
                self.frameScale.show()
            self.updateImage(None, page_num)
        elif(page_num == UI.STACK_TAB and self.stack is not None):
            self.frameSlider.set_lower(0)
            self.frameSlider.set_upper(max(0,len(self.stack.tmats)-1))
            self.frameSlider.set_value(0)
            assert self.video is not None
            if(len(self.video.frames) > 0):
                self.frameScale.show()
            self.updateImage(None, page_num)
        elif(page_num == UI.PROCESS_TAB and self.process is not None):
            self.frameScale.hide()
            self.processImage()
        self.fixFrameSliderBug()
    
    def updateImage(self, adjustment: Gtk.Adjustment | None = None, page_num: int | None = None) -> None:
        """Shows the frame at the frame slider's position, as the tab shows it.

        Args:
            adjustment: The frame slider's adjustment, when called by its signal; unused.
            page_num: The tab to show the frame for; the current tab if None.
        """
        if(self.video is None):
            return
        if(page_num is None):
            page_num = self.tabs.get_current_page()
        if(page_num == UI.LOAD_TAB or page_num == UI.ALIGN_TAB):
            videoIndex = int(self.frameSlider.get_value())
            if(len(self.video.frames) == 0):
                # Single Image
                img = cv2.cvtColor(self.video.getFrame(index=0), cv2.COLOR_BGR2RGB)
            else:
                # Video/Sequence
                videoIndex = min(videoIndex, len(self.video.frames)-1)
                img = cv2.cvtColor(self.video.getFrame(self.video.frames[videoIndex]), cv2.COLOR_BGR2RGB)
                
            height, width = img.shape[:2]
            
            # Dilate
            if(g.dilate):
                img = dilateImg(img)
            # Normalize
            if(g.normalize):
                # TODO: Change this to a better alternative that actually preserves colors.
                # normalizeImage() performs a naive subtraction which alters the R:G:B ratios.
                img = normalizeImg(img)
            # Center of Gravity
            if(g.driftType == Align.DRIFT_GRAVITY):
                (cx, cy) = centerOfMass(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
                C = np.array([[1, 0, int(width/2) - int(cx)],
                                [0, 1, int(height/2) - int(cy)]], dtype=np.float32)

                img = cv2.warpAffine(img, C, (width, height), flags=cv2.INTER_NEAREST)
            # Frame Deltas
            if(g.driftType == Align.DRIFT_DELTA):
                C = np.identity(3, dtype=np.float64)
                for i, M in enumerate(self.video.deltas):
                    if((i > videoIndex and i <= int(g.reference)) or
                       (i > int(g.reference) and i <= videoIndex)):
                        C = C.dot(M)
                C = np.array([[1, 0, C[0][2]],
                                [0, 1, C[1][2]]], dtype=np.float32)
                if(int(g.reference) > videoIndex):
                    C[0][2] = -C[0][2]
                    C[1][2] = -C[1][2]
                img = cv2.warpAffine(img, C, (width, height), flags=cv2.INTER_NEAREST)

            pixbuf = self.createPixbuf((img*255).astype(np.uint8))
            self.frame.set_from_pixbuf(pixbuf.copy())
        elif(page_num == UI.STACK_TAB and self.stack is not None):
            if(int(self.frameSlider.get_value()) >= len(self.stack.tmats)):
                return
            tmat = self.stack.tmats[int(self.frameSlider.get_value())]
            videoIndex = tmat[0]
            M = tmat[1]
            img = self.video.getFrame(
                index=videoIndex,
                toDtype=np.uint8,
            )
            if(g.autoCrop):
                ref = (self.stack.refBG*255).astype(np.uint8)
            else:
                ref = None
            assert self.align is not None
            img = transform(img, ref, M, self.align.minX, self.align.maxX, self.align.minY, self.align.maxY, g)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            pixbuf = self.createPixbuf(img)
            self.frame.set_from_pixbuf(pixbuf.copy())
            self.updateQualityImage()
            
    # Draws a rectangle where the area of interest is
    def drawOverlay(self, widget, cr):
        width = widget.get_allocated_width()
        height = widget.get_allocated_height()
        
        def drawPoint(cr, x, y):
            cr.new_sub_path()
            cr.set_line_width(2)
            cr.set_source_rgb(1, 1, 1)

            cr.arc(x, y, 2, 0, 2*math.pi)
            cr.stroke_preserve()
            
            cr.set_source_rgb(1, 0, 0)
            cr.fill()
            
        def drawRect(cr, x1, y1, x2, y2):
            cr.rectangle(0, 0, x1, y1)
            cr.rectangle(0, y1, x1, (y2-y1))
            cr.rectangle(0, y1, x1, height*2)
            cr.rectangle(x1, y2, (x2-x1), height*2)
            cr.rectangle(x2, y2, width*2, height*2)
            cr.rectangle(x2, y1, width*2, (y2-y1))
            cr.rectangle(x2, 0, width*2, y1)
            cr.rectangle(x1, 0, (x2-x1), y1)
            
            cr.set_source_rgba(0, 0, 0, 0.25)
            cr.fill()
            
            cr.set_line_width(1)
            cr.set_source_rgb(1, 0, 0)
            
            cr.rectangle(x1, y1, (x2-x1), (y2-y1))
            cr.stroke()
            
        if(self.tabs.get_current_page() == UI.ALIGN_TAB):
            current = self.frameSlider.get_value()
            
            # Area of Interest
            px1 = min(g.areaOfInterestP1[0], g.areaOfInterestP2[0])
            py1 = min(g.areaOfInterestP1[1], g.areaOfInterestP2[1])
            
            px2 = max(g.areaOfInterestP1[0], g.areaOfInterestP2[0])
            py2 = max(g.areaOfInterestP1[1], g.areaOfInterestP2[1])
            
            # Drift Points
            dx1 = g.driftP1[0]
            dy1 = g.driftP1[1]
            
            dx2 = g.driftP2[0]
            dy2 = g.driftP2[1]
            
            dx = 0
            dy = 0
            
            if(dx1 != 0 and dy1 != 0 and
               dx2 != 0 and dy2 != 0):
                dx = dx2 - dx1
                dy = dy2 - dy1
            
            if(px1 != 0 and py1 != 0 and
               px2 != 0 and py2 != 0):
                # Draw Area of Interest Rectangle
                drawRect(cr, px1 + (dx/max(1, g.endFrame - g.startFrame))*(current-g.startFrame), 
                             py1 + (dy/max(1, g.endFrame - g.startFrame))*(current-g.startFrame), 
                             px2 + (dx/max(1, g.endFrame - g.startFrame))*(current-g.startFrame), 
                             py2 + (dy/max(1, g.endFrame - g.startFrame))*(current-g.startFrame))
                
            if(dx1 != 0 and dy1 != 0 and current == g.startFrame):
                # Draw point on first frame
                drawPoint(cr, dx1, dy1)
                
            if(dx1 != 0 and dy1 != 0 and current != g.startFrame and
               dx2 != 0 and dy2 != 0 and current != g.endFrame):
                # Draw interpolated point
                drawPoint(cr, dx1 + (dx/(g.endFrame - g.startFrame))*(current-g.startFrame), 
                              dy1 + (dy/(g.endFrame - g.startFrame))*(current-g.startFrame))
                
            if(dx2 != 0 and dy2 != 0 and current == g.endFrame):
                # Draw point on last frame
                drawPoint(cr, dx2, dy2)
        
    # Updates the Quality Graph of the aligned images    
    def updateQualityImage(self):
        assert self.stack is not None
        data = []
        if(g.frameSortMethod == Stack.SORT_DIFF):
            data = self.stack.tmats[:,2]
        elif(g.frameSortMethod == Stack.SORT_QUALITY):
            data = self.stack.tmats[:,3]
        elif(g.frameSortMethod == Stack.SORT_BOTH):
            data = self.stack.tmats[:,2] + self.stack.tmats[:,3]
        lenData = len(data)
        
        if(lenData > 1):
            self.qualityImage.show()
            allocation = self.builder.get_object("stackTab").get_allocation()
            
            width = max(250, allocation.width-1)
            padding = 5
            qualityImage = np.full((100+padding*2,width+padding*2, 3), 225, np.uint8)
            bins = np.arange(lenData).reshape(lenData, 1)

            # Draw Axis
            cv2.line(qualityImage, (padding,24+padding), (width+padding,24+padding), (200,200,200))
            cv2.line(qualityImage, (padding,49+padding), (width+padding,49+padding), (200,200,200))
            cv2.line(qualityImage, (padding,74+padding), (width+padding,74+padding), (200,200,200))
            framePercent = (self.frameSlider.get_value())/(lenData-1)
            cv2.line(qualityImage, (math.floor((width-1)*framePercent) + padding, padding), (math.floor((width-1)*framePercent)+padding, 100+padding), (163,163,163), lineType=cv2.LINE_AA)
            
            # Create data points
            data = np.array(data, dtype=np.float32)
            smoothen = math.ceil(lenData*0.01)
            data = np.pad(data, (smoothen//2, smoothen-smoothen//2), 'reflect')
            data = np.cumsum(data[smoothen:] - data[:-smoothen])
            cv2.normalize(data, data, 0, 99, cv2.NORM_MINMAX)
            data.sort()
            data = np.around(np.flip(99 - data)).astype(np.int32)
            
            pts = np.column_stack((bins/((lenData-1)/(width-1)) + padding,data+padding)).astype(np.int32)

            # Make sure there are no duplicate x-coordinates, and then the y-coordinates
            last = pts[-1]
            ptsx, idx = np.unique(pts[:,0], return_index=True)
            pts = pts[idx]
            ptsy, idx = np.unique(pts[:,1], return_index=True)
            pts = pts[idx]
            if(pts[-1].all() != last.all()):
                pts[-1] = last
            
            # Draw the data point lines
            cv2.polylines(qualityImage, [pts], False, (127,127,127), lineType=cv2.LINE_AA)
            
            # Draw Limit line
            limitPercent = (g.limit-1)/(lenData-1)
            cv2.line(qualityImage, (math.floor((width-1)*limitPercent)+padding,padding), (math.floor((width-1)*limitPercent) + padding, 100+padding), (255,0,0), lineType=cv2.LINE_AA)

            qualityImage = qualityImage[padding:-padding,padding:-padding]

            pixbuf = self.createPixbuf(qualityImage)
            self.qualityImage.set_from_pixbuf(pixbuf.copy())
        else:
            self.qualityImage.hide()
        
    # Updates the PSF Image to the current configuration for deblurring        
    def updatePSFImage(self, *args):
        sz = 110
        psf = np.zeros((sz,sz), np.float32)
        count = 0
        if(g.deconvolveCircular and g.deconvolveCircularDiameter > 1):
            # Circular
            psf += defocus_kernel(int(g.deconvolveCircularDiameter), sz)
            count += 1
        if(g.deconvolveGaussian and g.deconvolveGaussianDiameter > 1):
            # Gaussian
            kern = gaussian_kernel(int(g.deconvolveGaussianDiameter), int(g.deconvolveGaussianSpread), sz)
            psf += cv2.normalize(kern, kern, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
            count += 1
        if(g.deconvolveLinear and g.deconvolveLinearDiameter > 1):
            # Stretch&Rotate the Gaussian/Circular
            psf = stretchPSF(psf, (g.deconvolveLinearDiameter/max(g.deconvolveGaussianDiameter,g.deconvolveCircularDiameter)), g.deconvolveLinearAngle)
        if(count == 0 and g.deconvolveLinear and g.deconvolveLinearDiameter > 1):
            # Linear
            psf += motion_kernel(int(g.deconvolveLinearAngle), int(g.deconvolveLinearDiameter), sz)
            count += 1
        if(g.deconvolveCustom and g.deconvolveCustomFile is not None):
            # Custom
            kern = g.deconvolveCustomFile
            h, w = kern.shape[:2]
            kern = cv2.copyMakeBorder(kern, math.ceil((sz-h)/2), math.floor((sz-h)/2), math.ceil((sz-w)/2), math.floor((sz-w)/2), cv2.BORDER_CONSTANT)
            psf += kern
            count += 1
            
        if(count > 0):
            psf /= count
        else:
            psf[int(sz/2)][int(sz/2)] = 1
        
        psf = cv2.normalize(psf, psf, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)    
        psf = (psf*255).astype(np.uint8)
        
        psf = cv2.cvtColor(psf, cv2.COLOR_GRAY2RGB)
        
        pixbuf = self.createPixbuf(psf)
        self.psfImage.set_from_pixbuf(pixbuf.copy())
    
    # Updates the RGB histogram of the final image    
    def updateHistogram(self):
        allocation = self.builder.get_object("processTab").get_allocation()
        width = max(250, allocation.width-1)
        padding = 5
        histImage = np.full((100+padding*2,width+padding*2, 3), 225, np.uint8)
        bins = np.arange(256).reshape(256, 1)
        
        color = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
        assert self.process is not None
        for i, col in enumerate(color):
            hist = np.log(cv2.calcHist([np.around(self.process.finalImage*255).astype('uint8')],[i],None,[256],[0,256]) + 1)
            cv2.normalize(hist, hist, 0, 99, cv2.NORM_MINMAX)
            hist = 99 - hist
            hist = np.around(hist).astype(np.int32)
            pts = np.column_stack(((bins/(256/width))+padding,hist+padding)).astype(np.int32)
            cv2.polylines(histImage, [pts], False, col, lineType=cv2.LINE_AA)
            
        histImage = histImage[padding:-padding,padding:-padding]
            
        pixbuf = self.createPixbuf(histImage)
        self.histImage.set_from_pixbuf(pixbuf.copy())
        
    # Sets the reference frame to the current visible frame
    def setReference(self, *args: object) -> None:
        g.reference = str(int(self.frameSlider.get_value()))
        assert self.video is not None
        self.reference = self.video.getFrame(self.video.frames[int(g.reference)])
        self.builder.get_object("referenceLabel").set_text(g.reference)
        self.builder.get_object("alignButton").set_sensitive(True)
        if(self.tabs.get_current_page() == UI.ALIGN_TAB):
            self.updateImage()
        
    # Updates the progress bar
    def setProgress(self, i=0, total=0, text=""):
        def update():
            if(total == 0):
                self.progressBox.hide()
            else:
                self.progressBox.show()
                self.progress.set_fraction(i/total)
                self.progress.set_text(text + " " + str(round((i/total)*100)) + "%")
        GLib.idle_add(update)
        
    # Sets the start frame for trimming
    def setStartFrame(self, *args: object) -> None:
        g.startFrame = int(self.startFrame.get_value())
        self.endFrame.set_lower(g.startFrame+1)
        self.frameSlider.set_lower(g.startFrame)
        self.frameSlider.set_value(max(g.startFrame, self.frameSlider.get_value()))
        if(int(g.startFrame) > int(g.reference)):
            # Reference is outside of the range, fix it
            g.reference = str(int(g.startFrame))
            self.builder.get_object("referenceLabel").set_text(g.reference)
            assert self.video is not None
            self.reference = self.video.getFrame(self.video.frames[int(g.reference)])
        self.fixFrameSliderBug()
        if(self.tabs.get_current_page() == UI.ALIGN_TAB):
            self.updateImage()
        
    # Sets the end frame for trimming
    def setEndFrame(self, *args: object) -> None:
        g.endFrame = int(self.endFrame.get_value())
        self.startFrame.set_upper(g.endFrame-1)
        self.frameSlider.set_upper(g.endFrame)
        self.frameSlider.set_value(min(g.endFrame, self.frameSlider.get_value()))
        if(int(g.endFrame) < int(g.reference)):
            # Reference is outside of the range, fix it
            g.reference = str(int(g.endFrame))
            self.builder.get_object("referenceLabel").set_text(g.reference)
            assert self.video is not None
            self.reference = self.video.getFrame(self.video.frames[int(g.reference)])
        self.fixFrameSliderBug()
        if(self.tabs.get_current_page() == UI.ALIGN_TAB):
            self.updateImage()
        
    # Drift Point 1 Button Clicked
    def clickDriftP1(self, *args):
        self.clickedDriftP1 = False
        self.clickedDriftP2 = False
        self.clickedAreaOfInterest = False
        self.setDriftPoint()
        self.frameSlider.set_value(g.startFrame)
        self.clickedDriftP1 = True
        self.window.get_window().set_cursor(Gdk.Cursor(Gdk.CursorType.CROSSHAIR))
        
    # Drift Point 2 Button Clicked
    def clickDriftP2(self, *args):
        self.clickedDriftP1 = False
        self.clickedDriftP2 = False
        self.clickedAreaOfInterest = False
        self.setDriftPoint()
        self.frameSlider.set_value(g.endFrame)
        self.clickedDriftP2 = True
        self.window.get_window().set_cursor(Gdk.Cursor(Gdk.CursorType.CROSSHAIR))
        
    # Reset Drift Point 1 to (0, 0)
    def resetDriftP1(self, widget, event):
        if(event.button == 3): # Right Click
            g.driftP1 = (0, 0)
            self.clickedDriftP1 = False
            self.clickedDriftP2 = False
            self.clickedAreaOfInterest = False
            self.window.get_window().set_cursor(Gdk.Cursor(Gdk.CursorType.LEFT_PTR))
            self.overlay.queue_draw()
            
    # Reset Drift Point 2 to (0, 0)
    def resetDriftP2(self, widget, event):
        if(event.button == 3): # Right Click
            g.driftP2 = (0, 0)
            self.clickedDriftP1 = False
            self.clickedDriftP2 = False
            self.clickedAreaOfInterest = False
            self.window.get_window().set_cursor(Gdk.Cursor(Gdk.CursorType.LEFT_PTR))
            self.overlay.queue_draw()
    
    # Updates the drift point
    def setDriftPoint(self, *args):
        if(self.clickedDriftP1 or self.clickedDriftP2):
            assert self.mousePosition is not None
            if(self.clickedDriftP1):
                g.driftP1 = self.mousePosition
            elif(self.clickedDriftP2):
                g.driftP2 = self.mousePosition
            self.clickedDriftP1 = False
            self.clickedDriftP2 = False
            self.window.get_window().set_cursor(Gdk.Cursor(Gdk.CursorType.LEFT_PTR))
            self.overlay.queue_draw()
        
    # Area of Interest button clicked
    def clickAreaOfInterest(self, *args):
        g.areaOfInterestP1 = (0, 0)
        g.areaOfInterestP2 = (0, 0)
        self.clickedDriftP1 = False
        self.clickedDriftP2 = False
        self.clickedAreaOfInterest = True
        self.frameSlider.set_value(g.startFrame)
        self.window.get_window().set_cursor(Gdk.Cursor(Gdk.CursorType.CROSSHAIR))
        self.overlay.queue_draw()
        
    # Reset Area of Interest to (0, 0)
    def resetAreaOfInterest(self, widget, event):
        if(event.button == 3): # Right Click
            g.areaOfInterestP1 = (0, 0)
            g.areaOfInterestP2 = (0, 0)
            self.clickedDriftP1 = False
            self.clickedDriftP2 = False
            self.clickedAreaOfInterest = False
            self.window.get_window().set_cursor(Gdk.Cursor(Gdk.CursorType.LEFT_PTR))
            self.overlay.queue_draw()
        
    # First point int the Area of Interest clicked, drag started
    def dragBegin(self, *args):
        if(self.clickedAreaOfInterest):
            assert self.mousePosition is not None
            g.areaOfInterestP1 = self.mousePosition
        
    # Mouse released after dragging Area of Interest
    def dragEnd(self, *args):
        if(self.clickedAreaOfInterest):
            assert self.mousePosition is not None
            g.areaOfInterestP2 = self.mousePosition
            self.clickedAreaOfInterest = False
            self.window.get_window().set_cursor(Gdk.Cursor(Gdk.CursorType.LEFT_PTR))
    
    # Called when the mouse moves over the frame
    def updateMousePosition(self, *args):
        pointer = self.frame.get_pointer()
        self.mousePosition = (min(max(0, pointer.x), self.frame.get_allocation().width), min(max(0, pointer.y), self.frame.get_allocation().height))
        if(self.clickedAreaOfInterest):
            if(g.areaOfInterestP1 != (0, 0)):
                g.areaOfInterestP2 = self.mousePosition
            self.overlay.queue_draw()
    
    # Sets whether or not to normalize the frames during alignment
    def setNormalize(self, *args):
        g.normalize = self.normalize.get_active()
        self.updateImage()
        
    # Sets whether or not to dilate the frames during alignment
    def setDilate(self, *args):
        g.dilate = self.dilate.get_active()
        self.updateImage()
        
    # Sets whether or not to align channels separately
    def setAlignChannels(self, *args):
        g.alignChannels = self.alignChannels.get_active()
    
    def setDriftType(self, *args):
        g.driftType = self.driftType.get_active()
        if(g.driftType == Align.DRIFT_MANUAL):
            self.builder.get_object("selectDriftPoint1").show()
            self.builder.get_object("selectDriftPoint2").show()
        else:
            g.driftP1 = (0, 0)
            g.driftP2 = (0, 0)
            self.builder.get_object("selectDriftPoint1").hide()
            self.builder.get_object("selectDriftPoint2").hide()
        self.updateImage()
    
    # Sets the type of transformation
    def setTransformation(self, *args):
        text = self.transformation.get_active_text()
        if(text == "None"):
            g.transformation = -1
        elif(text == "Translation"):
            g.transformation = Align.TRANSLATION
        elif(text == "Rigid Body"):
            g.transformation = Align.RIGID_BODY
        elif(text == "Scaled Rotation"):
            g.transformation = Align.SCALED_ROTATION
        elif(text == "Affine"):
            g.transformation = Align.AFFINE
            
    # Sets the drizzle scaling factor
    def setDrizzleFactor(self, *args):
        text = self.drizzleFactor.get_active_text()
        if(text == "0.25X"):
            g.drizzleFactor = 0.25
        elif(text == "0.50X"):
            g.drizzleFactor = 0.50
        elif(text == "0.75X"):
            g.drizzleFactor = 0.75
        elif(text == "1.0X"):
            g.drizzleFactor = 1.0
        elif(text == "1.5X"):
            g.drizzleFactor = 1.5
        elif(text == "2.0X"):
            g.drizzleFactor = 2.0
        elif(text == "2.5X"):
            g.drizzleFactor = 2.5
        elif(text == "3.0X"):
            g.drizzleFactor = 3.0
        if(self.stack is not None):
            self.stack.generateRefBG()
        self.updateImage()
            
    # Sets the drizzle scaling factor
    def setDrizzleInterpolation(self, *args):
        text = self.drizzleInterpolation.get_active_text()
        if(text == "Nearest Neighbor"):
            g.drizzleInterpolation = 0 # cv2.INTER_NEAREST
        elif(text == "Bilinear"):
            g.drizzleInterpolation = 1 # cv2.INTER_LINEAR
        elif(text == "Bicubic"):
            g.drizzleInterpolation = 2 # cv2.INTER_CUBIC
        elif(text == "Lanczos"):
            g.drizzleInterpolation = 4 # cv2.INTER_LANCZOS4
        if(self.stack is not None):
            self.stack.generateRefBG()
        self.updateImage()
        
    # Sets the frame sort method
    def setFrameSortMethod(self, *args):
        g.frameSortMethod = self.frameSort.get_active()
        if(self.stack is not None):
            self.stack.sortTmats()
            self.updateImage()
        
    # Sets whether or not to auto crop
    def setAutoCrop(self, *args):
        g.autoCrop = not self.autoCrop.get_active()
        self.updateImage()
            
    # Runs the Alignment step
    def clickAlign(self, *args):
        assert self.video is not None
        self.align = Align(self.video.frames[g.startFrame:g.endFrame+1])
        thread = Thread(target=self.align.run, args=())
        thread.start()
        self.disableUI()
        
    # Stops the current action being performed
    def stopProcessing(self, *args):
        FRAME_POOL.kill()
        self.setProgress()
        self.enableUI()
        
    # Called when the Alignment is complete
    def finishedAlign(self):
        def update():
            assert self.align is not None
            self.stack = Stack(self.align.tmats)
            self.tabs.next_page()
            self.enableUI()
            self.builder.get_object("alignTab").set_sensitive(True)
            self.builder.get_object("stackTab").set_sensitive(True)
            self.builder.get_object("processTab").set_sensitive(False)
            self.limit.set_upper(len(self.stack.tmats))
            self.limit.set_value(int(len(self.stack.tmats)/2))
            self.limitPercent.set_value(round(self.limit.get_value()/len(self.stack.tmats)*100))
            self.setLimit()
            self.setLimitPercent()
        GLib.idle_add(update)
        
    # Sets the number of frames to use in the Stack
    def setLimit(self, *args):
        self.limitPercent.disconnect(self.limitPercentSignal)
        assert self.stack is not None
        self.limit.set_upper(len(self.stack.tmats))
        g.limit = int(self.limit.get_value())
        self.limitPercent.set_value(round(g.limit/len(self.stack.tmats)*100))
        self.limitPercentSignal = self.limitPercent.connect("value-changed", self.setLimitPercent)
        self.updateQualityImage()
        
    # Sets the number of frames to use in the Stack
    def setLimitPercent(self, *args):
        limitPercent = self.limitPercent.get_value()/100
        assert self.stack is not None
        self.limit.set_value(round(limitPercent*len(self.stack.tmats)))
            
    # Stack Button clicked
    def clickStack(self, *args):
        assert self.stack is not None
        try:
            self.stack.checkMemory()
            thread = Thread(target=self.stack.run, args=())
            thread.start()
            self.disableUI()
        except MemoryError:
            self.enableUI()
        
    # Called when the stack is complete
    def finishedStack(self):
        def update():
            assert self.stack is not None
            self.process = Process(self.stack.stackedImage)
            self.tabs.next_page()
            self.enableUI()
            self.builder.get_object("alignTab").set_sensitive(True)
            self.builder.get_object("stackTab").set_sensitive(True)
            self.builder.get_object("processTab").set_sensitive(True)
        GLib.idle_add(update)
        
    # Processes the final Stacked image
    def processImage(self, *args: object) -> None:
        if(g.source is None):
            return
        self.processSpinner.start()
        self.processSpinner.show()

        for i in range(0,5):
            g.sharpen[i] = (self.builder.get_object("sharpen" + str(i+1)).get_value())
            g.radius[i] = (self.builder.get_object("radius" + str(i+1)).get_value())
            g.denoise[i] = (self.builder.get_object("denoise" + str(i+1)).get_value())
            g.level[i] = (self.builder.get_object("level" + str(i+1)).get_active())
        
        g.deconvolveCircular = self.builder.get_object("deconvolveCircular").get_active()
        g.deconvolveGaussian = self.builder.get_object("deconvolveGaussian").get_active()
        g.deconvolveLinear = self.builder.get_object("deconvolveLinear").get_active()
        g.deconvolveCustom = self.builder.get_object("deconvolveCustom").get_active()
        
        g.deconvolveCircularDiameter = self.builder.get_object("deconvolveCircularDiameter").get_value()
        g.deconvolveCircularAmount = self.builder.get_object("deconvolveCircularAmount").get_value()
        g.deconvolveGaussianDiameter = self.builder.get_object("deconvolveGaussianDiameter").get_value()
        g.deconvolveGaussianAmount = self.builder.get_object("deconvolveGaussianAmount").get_value()
        g.deconvolveGaussianSpread = self.builder.get_object("deconvolveGaussianSpread").get_value()
        g.deconvolveLinearDiameter = self.builder.get_object("deconvolveLinearDiameter").get_value()
        g.deconvolveLinearAmount = self.builder.get_object("deconvolveLinearAmount").get_value()
        g.deconvolveLinearAngle = self.builder.get_object("deconvolveLinearAngle").get_value()
        g.deconvolveCustomAmount = self.builder.get_object("deconvolveCustomAmount").get_value()
        
        g.showAdaptive = self.builder.get_object("showAdaptive").get_active()
        g.showDark = self.builder.get_object("showDark").get_active()
        g.showBright = self.builder.get_object("showBright").get_active()
        g.deringAdaptive = self.builder.get_object("deringAdaptiveAdjust").get_value()
        g.deringDark = self.builder.get_object("deringDarkAdjust").get_value()
        g.deringBright = self.builder.get_object("deringBrightAdjust").get_value()
        g.deringSize = int(self.builder.get_object("deringSizeAdjust").get_value())
        g.deringBlend = int(self.builder.get_object("deringBlendAdjust").get_value())
        
        g.gamma = self.builder.get_object("gammaAdjust").get_value()
        g.blackLevel = self.builder.get_object("blackLevelAdjust").get_value()
        g.value = self.builder.get_object("valueAdjust").get_value()
        
        g.redAdjust = self.builder.get_object("redAdjust").get_value()
        g.greenAdjust = self.builder.get_object("greenAdjust").get_value()
        g.blueAdjust = self.builder.get_object("blueAdjust").get_value()
        g.saturation = self.builder.get_object("saturationAdjust").get_value()
        
        g.stretchFunction = self.builder.get_object("stretchFunction").get_active()
        
        if(len(args) > 0 and (self.builder.get_object("stretchFunction") == args[0])):
            self.process = None
        
        if(len(args) > 0 and (self.builder.get_object("gammaAdjust") == args[0] or
                              self.builder.get_object("blackLevelAdjust") == args[0] or
                              self.builder.get_object("redAdjust") == args[0] or
                              self.builder.get_object("greenAdjust") == args[0] or
                              self.builder.get_object("blueAdjust") == args[0] or
                              self.builder.get_object("saturationAdjust") == args[0] or
                              self.builder.get_object("valueAdjust") == args[0])):
            assert self.process is not None
            processAgain = self.process.processAgain
            processDeblur = self.process.processDeblurAgain
            processDering = self.process.processDeringAgain
            processColor = True
        elif(len(args) > 0 and (self.builder.get_object("deringAdaptiveAdjust") == args[0] or
                                self.builder.get_object("deringDarkAdjust") == args[0] or
                                self.builder.get_object("deringBrightAdjust") == args[0] or
                                self.builder.get_object("deringSizeAdjust") == args[0] or
                                self.builder.get_object("deringBlendAdjust") == args[0] or
                                self.builder.get_object("showAdaptive") == args[0] or
                                self.builder.get_object("showDark") == args[0] or
                                self.builder.get_object("showBright") == args[0])):
            assert self.process is not None
            processAgain = self.process.processAgain
            processDeblur = self.process.processDeblurAgain
            processDering = True
            processColor = False
        elif(len(args) > 0 and (self.builder.get_object("deconvolveCircular") == args[0] or
                                self.builder.get_object("deconvolveGaussian") == args[0] or
                                self.builder.get_object("deconvolveLinear") == args[0] or
                                self.builder.get_object("deconvolveCustom") == args[0] or
                                self.builder.get_object("deconvolveCircularDiameter") == args[0] or
                                self.builder.get_object("deconvolveCircularAmount") == args[0] or
                                self.builder.get_object("deconvolveGaussianDiameter") == args[0] or
                                self.builder.get_object("deconvolveGaussianAmount") == args[0] or
                                self.builder.get_object("deconvolveGaussianSpread") == args[0] or
                                self.builder.get_object("deconvolveLinearDiameter") == args[0] or
                                self.builder.get_object("deconvolveLinearAmount") == args[0] or
                                self.builder.get_object("deconvolveLinearAngle") == args[0] or
                                self.builder.get_object("deconvolveCustomFile") == args[0] or
                                self.builder.get_object("deconvolveCustomAmount") == args[0])):
            assert self.process is not None
            processAgain = self.process.processAgain
            processDeblur = True
            processDering = False
            processColor = False
        else:
            processAgain = True
            processDeblur = False
            processDering = False
            processColor = False
        
        if(self.process is None):
            if(self.stack is not None):
                self.process = Process(self.stack.stackedImage)
            else:
                assert self.video is not None
                self.process = Process(self.video.getFrame(index=0))
            # A thread still running is processing the replaced image, so the new one needs its own
            self.processThread = None
        if(self.processThread != None and self.processThread.is_alive()):
            self.process.processAgain = processAgain
            self.process.processDeblurAgain = processDeblur
            self.process.processDeringAgain = processDering
            self.process.processColorAgain = processColor
        else:
            self.processThread = Thread(target=self.process.run, args=(processAgain, processDeblur, processDering, processColor))
            self.processThread.start()
        self.updatePSFImage(args)
    
    # Called when processing is complete
    def finishedProcessing(self, *args):
        def update():
            if(self.process is None):
                # The image was dropped while it was processed
                return
            if(self.showMask.get_active() and self.process.thresh is not None):
                pixbuf = self.createPixbuf(np.around(self.process.thresh*255).astype('uint8'))
            else:
                pixbuf = self.createPixbuf(np.around(self.process.finalImage*255).astype('uint8'))
            self.frame.set_from_pixbuf(pixbuf.copy())
            self.updateHistogram()
            self.processSpinner.stop()
            self.processSpinner.hide()
        GLib.idle_add(update)

    # Opens the preferences dialog
    def openPreferences(self, *args):
        self.preferencesDialog.run()
        self.preferencesDialog.hide()

    # Closes the application
    def close(self, *args):
        FRAME_POOL.kill()
        Gtk.main_quit()

def run():
    if('SNAP' in os.environ):
        UI.SNAP_DIR = os.environ['SNAP'] + '/'
        UI.HOME_DIR = os.environ['SNAP_REAL_HOME']
        os.environ['HOME'] = UI.HOME_DIR # This might be bad, but it works
    else:
        # Newer versions of Adwaita scalable icons don't work well with older librsvg.
        # This can be removed when no longer being built with an older librsvg
        Gtk.IconTheme.get_default().prepend_search_path('share_override/icons')
    
    g.ui = UI()

    Gtk.main()
