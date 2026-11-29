Feature: Video

    Scenario: Check Best Frame
        Given I am on tab "Load"
        And I async press "openFile"
        And I choose input file "Jupiter.mp4" from "openDialog"
        And I wait until active tab is "Align"
        And I wait "100"
        Then "frameSlider" should equal "45.0"
        And "referenceLabel" should equal "45"
        And "reference" should equal "45"

    Scenario: Stacking Video
        Given I am on tab "Load"
        And I async press "openFile"
        And I choose input file "Jupiter.mp4" from "openDialog"
        And I wait until active tab is "Align"
        And I select "Affine" from "transformation"
        And I press "alignButton"
        And I wait until active tab is "Stack"
        And I press "stackButton"
        And I wait until active tab is "Process"
        And I async press "saveButton"
        And I choose output file "jupiter.png" from "saveDialog"
        Then output "jupiter.png" and reference "jupiter.png" should be equal
        
    Scenario: Stacking Video with drift points
        Given I am on tab "Load"
        And I async press "openFile"
        And I choose input file "Jupiter.mp4" from "openDialog"
        And I wait until active tab is "Align"
        And I select "Manual" from "driftType"
        And I set point "driftP1" to "271,309"
        And I set point "driftP2" to "268,334"
        And I set point "areaOfInterestP1" to "110,32"
        And I set point "areaOfInterestP2" to "505,387"
        And I select "Affine" from "transformation"
        And I press "alignButton"
        And I wait until active tab is "Stack"
        And I press "stackButton"
        And I wait until active tab is "Process"
        And I async press "saveButton"
        And I choose output file "jupiter2.png" from "saveDialog"
        Then output "jupiter2.png" and reference "jupiter2.png" should be equal
        
    Scenario: Stacking Video with center of gravity
        Given I am on tab "Load"
        And I async press "openFile"
        And I choose input file "Jupiter.mp4" from "openDialog"
        And I wait until active tab is "Align"
        And I select "Center of Gravity" from "driftType"
        And I select "Affine" from "transformation"
        And I press "alignButton"
        And I wait until active tab is "Stack"
        And I uncheck "autoCrop"
        And I press "stackButton"
        And I wait until active tab is "Process"
        And I async press "saveButton"
        And I choose output file "jupiter4.png" from "saveDialog"
        Then output "jupiter4.png" and reference "jupiter4.png" should be equal
        
    Scenario: Stacking Video with frame deltas
        Given I am on tab "Load"
        And I async press "openFile"
        And I choose input file "Jupiter.mp4" from "openDialog"
        And I wait until active tab is "Align"
        And I select "Frame Delta" from "driftType"
        And I select "Affine" from "transformation"
        And I press "alignButton"
        And I wait until active tab is "Stack"
        And I uncheck "autoCrop"
        And I press "stackButton"
        And I wait until active tab is "Process"
        And I async press "saveButton"
        And I choose output file "jupiter5.png" from "saveDialog"
        Then output "jupiter5.png" and reference "jupiter5.png" should be equal
        
    Scenario: Stacking Video with drift points and trim
        Given I am on tab "Load"
        And I async press "openFile"
        And I choose input file "Jupiter.mp4" from "openDialog"
        And I wait until active tab is "Align"
        And I set "startFrame" to "10"
        And I set "endFrame" to "50"
        And I select "Manual" from "driftType"
        And I set point "driftP1" to "279,318"
        And I set point "driftP2" to "269,330"
        And I set point "areaOfInterestP1" to "120,44"
        And I set point "areaOfInterestP2" to "519,384"
        And I check "normalize"
        And I select "Affine" from "transformation"
        And I press "alignButton"
        And I wait until active tab is "Stack"
        And I press "stackButton"
        And I wait until active tab is "Process"
        And I async press "saveButton"
        And I choose output file "jupiter3.png" from "saveDialog"
        Then output "jupiter3.png" and reference "jupiter3.png" should be equal
        
    Scenario: 2X Upscaling
        Given I am on tab "Load"
        And I async press "openFile"
        And I choose input file "Jupiter.mp4" from "openDialog"
        And I wait until active tab is "Align"
        And I select "Affine" from "transformation"
        And I press "alignButton"
        And I wait until active tab is "Stack"
        And I select "2.0X" from "drizzleFactor"
        And I select "Lanczos" from "drizzleInterpolation"
        And I press "stackButton"
        And I wait until active tab is "Process"
        And I async press "saveButton"
        And I choose output file "Jupiter2X.png" from "saveDialog"
        Then output "Jupiter2X.png" and reference "Jupiter2X.png" should be equal
        
    Scenario: 2X Upscaling (test with 1 cpu for rounding bug)
        Given I am on tab "Load"
        And I set "cpus" to "1"
        And I async press "openFile"
        And I choose input file "Jupiter.mp4" from "openDialog"
        And I wait until active tab is "Align"
        And I select "Affine" from "transformation"
        And I press "alignButton"
        And I wait until active tab is "Stack"
        And I select "2.0X" from "drizzleFactor"
        And I select "Lanczos" from "drizzleInterpolation"
        And I press "stackButton"
        And I wait until active tab is "Process"
        And I async press "saveButton"
        And I choose output file "Jupiter2X_1cpu.png" from "saveDialog"
        Then output "Jupiter2X_1cpu.png" and reference "Jupiter2X.png" should be equal
        
    Scenario: 0.50X Downscaling
        Given I am on tab "Load"
        And I async press "openFile"
        And I choose input file "Jupiter.mp4" from "openDialog"
        And I wait until active tab is "Align"
        And I select "Affine" from "transformation"
        And I press "alignButton"
        And I wait until active tab is "Stack"
        And I select "0.50X" from "drizzleFactor"
        And I select "Lanczos" from "drizzleInterpolation"
        And I press "stackButton"
        And I wait until active tab is "Process"
        And I async press "saveButton"
        And I choose output file "Jupiter0.5X.png" from "saveDialog"
        Then output "Jupiter0.5X.png" and reference "Jupiter0.5X.png" should be equal

    Scenario: Stacking an 8-bit Bayer RGGB AVI video
        Given I am on tab "Load"
        # 8+ CPUs easily hangs loading this short video due to a loadFramesVideo limitation, so set a conservatively small count
        And I set "cpus" to "2"
        And I async press "openFile"
        And I choose input file "avi8_rggb.avi" from "openDialog"
        And I wait until active tab is "Align"
        And I am on tab "Load"
        And I select "RGGB" from "mosaicPattern"
        And I am on tab "Align"
        And I press "alignButton"
        And I wait until active tab is "Stack"
        And I press "stackButton"
        And I wait until active tab is "Process"
        And I async press "saveButton"
        And I choose output file "avi8_rggb.png" from "saveDialog"
        Then output "avi8_rggb.png" and reference "avi8_rggb.png" should be equal

    Scenario: Stacking a bottom-up uncompressed AVI video
        # At the time of writing, OpenCV 4.13+ segfaults decoding uncompressed
        # AVI frames stored bottom-up (a positive height in the bitmap header).
        # This test helps prevent regressions for those bottom-up encoded AVIs.
        Given I am on tab "Load"
        And I async press "openFile"
        And I choose input file "avi8_bottom_up.avi" from "openDialog"
        And I wait until active tab is "Align"
        And I press "alignButton"
        And I wait until active tab is "Stack"
        And I press "stackButton"
        And I wait until active tab is "Process"
        And I async press "saveButton"
        And I choose output file "avi8_bottom_up.png" from "saveDialog"
        Then output "avi8_bottom_up.png" and reference "avi8_bottom_up.png" should be equal
