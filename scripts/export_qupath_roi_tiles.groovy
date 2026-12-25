// In QuPath, select a rectangular annotation and run this script once.
import qupath.fx.dialogs.FileChoosers
import qupath.lib.regions.RegionRequest
import static qupath.lib.gui.scripting.QPEx.*

List<Integer> tileStarts(int start, int end, int size, int overlap) {
    List<Integer> starts = [start]
    int lastStart = end - size
    int stride = size - overlap
    while (starts.last() < lastStart) {
        starts.add(Math.min(starts.last() + stride, lastStart))
    }
    return starts
}

def imageData = getCurrentImageData()
def selected = getSelectedObject()
if (imageData == null || selected == null || !selected.isAnnotation() || !selected.getROI().isArea()) {
    throw new IllegalStateException('Select the rectangular tissue annotation in an open WSI first.')
}

def server = imageData.getServer()
def roi = selected.getROI()
// The request uses the bounding box of the annotation at Level 0.
def bounds = RegionRequest.createInstance(server.getPath(), 1.0, roi)
int x0 = Math.max(0, bounds.getX())
int y0 = Math.max(0, bounds.getY())
int x1 = Math.min(server.getWidth(), bounds.getMaxX())
int y1 = Math.min(server.getHeight(), bounds.getMaxY())
if (x1 <= x0 || y1 <= y0) {
    throw new IllegalStateException('The selected region is empty or outside the image.')
}

// Set this environment variable for unattended export, or choose a folder interactively.
def outputPath = System.getenv('CTG_PAM_TILE_OUTPUT')?.trim()
def outputRoot = outputPath ? new File(outputPath) :
    FileChoosers.promptForDirectory(null, 'Choose a folder for the exported tiles', null)
if (outputRoot == null) {
    println 'Export cancelled.'
    return
}

int tileWidth = Math.min(1600, x1 - x0)
int tileHeight = Math.min(1200, y1 - y0)
int overlap = 128
def xs = tileStarts(x0, x1, tileWidth, overlap)
def ys = tileStarts(y0, y1, tileHeight, overlap)
def imageName = server.getMetadata().getName().replaceAll(/(?i)\.svs$/, '').replaceAll(/[^a-zA-Z0-9._-]/, '_')
def runName = "${imageName}_x${x0}_y${y0}_${System.currentTimeMillis()}"
def runDir = new File(outputRoot, runName)
if (!runDir.mkdirs()) {
    throw new IOException("Could not create output directory: ${runDir}")
}

def calibration = server.getPixelCalibration()
def mppX = calibration.hasPixelSizeMicrons() ? calibration.getPixelWidthMicrons() : ''
def mppY = calibration.hasPixelSizeMicrons() ? calibration.getPixelHeightMicrons() : ''
int total = xs.size() * ys.size()
println "Exporting ${total} tiles at downsample 1 to ${runDir}"
int index = 0
new File(runDir, 'tiles.csv').withWriter('UTF-8') { writer ->
    writer.writeLine('tile,x_level0,y_level0,width_px,height_px,z,t,downsample,mpp_x,mpp_y')
    for (int y in ys) {
        for (int x in xs) {
            index++
            def tileId = String.format('tile_%03d', index)
            def tileDir = new File(runDir, tileId)
            if (!tileDir.mkdir()) {
                throw new IOException("Could not create tile directory: ${tileDir}")
            }
            def request = RegionRequest.createInstance(
                server.getPath(), 1.0, x, y, tileWidth, tileHeight, roi.getZ(), roi.getT()
            )
            def tileFile = new File(tileDir, 'img.png')
            writeImageRegion(server, request, tileFile.getAbsolutePath())
            if (!tileFile.isFile() || tileFile.length() == 0) {
                throw new IOException("PNG export failed: ${tileFile}")
            }
            writer.writeLine("${tileId},${x},${y},${tileWidth},${tileHeight},${roi.getZ()},${roi.getT()},1,${mppX},${mppY}")
            if (index % 10 == 0 || index == total) {
                println "Exported ${index}/${total} tiles"
            }
        }
    }
}
println "Done. Tiles and tiles.csv are in ${runDir}"
