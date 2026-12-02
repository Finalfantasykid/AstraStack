#!/bin/bash

if [[ "$OSTYPE" == "linux-gnu" ]]; then
    # Get location of libxcb.so.1 so it can be included
    LIBXCB=`ldconfig -p | grep libxcb.so.1 | grep x86-64 | sed 's/^.*=> //'`

    rm -fr dist
    EXCLUDE_SSL=""
    if [[ "$1" == "snap" ]]; then
        EXCLUDE_SSL="ssl"
    fi
    python3 -m PyInstaller --additional-hooks-dir="scripts/pyinstaller_hooks" \
                           --add-binary "$LIBXCB:." \
                           --hidden-import "cairo" \
                           --hidden-import "numpy" \
                           --hidden-import "cv2" \
                           --hidden-import "pystackreg" \
                           --hidden-import "pywt" \
                           --hidden-import "webbrowser" \
                           --hidden-import "psutil" \
                           --hidden-import "importlib" \
                           --hidden-import "rawpy" \
                           --hidden-import "av" \
                           --exclude-module "gi.repository.Gst" \
                           --exclude-module "$EXCLUDE_SSL" \
                           --strip \
                           AstraStack.py
    
    rm -fr dist/AstraStack/_internal/libicuuc.*                 
    rm -fr dist/AstraStack/_internal/libicudata.*
    rm -fr dist/AstraStack/_internal/*.dist-info
    rm -fr dist/AstraStack/_internal/share/
    rm -fr dist/AstraStack/_internal/astropy_iers_data
    find dist/AstraStack/_internal/astropy/ -maxdepth 1 -type d -not -name 'io' -not -name 'astropy' -not -name 'units' -exec rm -fr {} +
    cp -r ui dist/AstraStack/
    cp -r manual dist/AstraStack/
    rm dist/AstraStack/ui/logo.xcf
    rm dist/AstraStack/ui/logo.ico
    rm dist/AstraStack/manual/Manual.odt
    cp scripts/astrastack dist/AstraStack/
    cp scripts/astrastack.desktop dist/AstraStack
    
    if [[ "$1" != "snap" ]]; then
        # Normal Linux build
        mkdir -p dist/AstraStack/share_override/icons/Adwaita/
        cp -r share_override/icons/Adwaita dist/AstraStack/share_override/icons/
        cp scripts/install.sh dist/
        cd dist
        echo "Compressing..."
        tar cf - . -P | pv -s $(du -sb . | awk '{print $1}') | xz > ../AstraStack.tar.xz
    else
        # Snap build
        cp scripts/astrastack.snap.desktop dist/AstraStack/ui/AstraStack.desktop
    fi
elif [[ "$OSTYPE" == "msys" ]]; then
    rm -fr dist
    pyinstaller --windowed \
                --icon "ui/logo.ico" \
                --additional-hooks-dir="scripts/pyinstaller_hooks" \
                --hidden-import "packaging.requirements" \
                --hidden-import "pkg_resources.py2_warn" \
                --hidden-import "cairo" \
                --hidden-import "numpy" \
                --hidden-import "cv2" \
                --hidden-import "pystackreg" \
                --hidden-import "pywt" \
                --hidden-import "webbrowser" \
                --hidden-import "psutil" \
                --hidden-import "importlib" \
                --hidden-import "rawpy" \
                --hidden-import "av" \
                --exclude-module "FixTk" \
                --exclude-module "tcl" \
                --exclude-module "tk" \
                --exclude-module "_tkinter" \
                --exclude-module "tkinter" \
                --exclude-module "Tkinter" \
                AstraStack.py
    rm -fr dist/AstraStack/*.dist-info
    rm -fr dist/AstraStack/share/locale/
    rm -fr dist/AstraStack/site-packages/
	rm -fr dist/AstraStack/astropy_iers_data
    find dist/AstraStack/_internal/astropy/ -maxdepth 1 -type d -not -name 'io' -not -name 'astropy' -not -name 'units' -exec rm -fr {} +
    cp -r ui dist/AstraStack/
    cp -r manual dist/AstraStack/
    rm dist/AstraStack/ui/logo.xcf
    rm dist/AstraStack/ui/logo.ico
    rm dist/AstraStack/manual/Manual.odt
    C:/'Program Files (x86)'/'Inno Setup 6'/ISCC.exe scripts/inno.iss
fi
