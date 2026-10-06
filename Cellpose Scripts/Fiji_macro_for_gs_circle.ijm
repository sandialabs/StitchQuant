// Draw centered 250 µm diameter circle

diameter_um = 150;

// Get image dimensions in pixels
width = getWidth();
height = getHeight();

// Get pixel calibration
getPixelSize(unit, pixelWidth, pixelHeight);

// Convert diameter from µm to pixels
diameter_px = diameter_um / pixelWidth;

// Center position
x = width / 2 - diameter_px / 2;
y = height / 2 - diameter_px / 2;

// Make circular ROI
makeOval(x, y, diameter_px, diameter_px);

// Optional: add to ROI Manager
roiManager("Add");

// Optional: draw circle onto image
run("Draw");