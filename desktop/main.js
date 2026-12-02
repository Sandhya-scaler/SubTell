const path = require("path");
const { app, BrowserWindow, clipboard, ipcMain, screen } = require("electron");

const isMac = process.platform === "darwin";

// The window is a fixed width; its height follows the pill (compact, nudge, or summary drawer).
const HUD_WIDTH = 500;
const HUD_MIN_HEIGHT = 64;
const TOP_MARGIN = 8;

let win = null;

function createFloatingHUD() {
  // workArea excludes the macOS menu bar (and the notch area on MacBooks),
  // so positioning relative to it keeps the pill fully clickable.
  const { x: areaX, y: areaY, width: areaWidth } = screen.getPrimaryDisplay().workArea;

  win = new BrowserWindow({
    width: HUD_WIDTH,
    height: HUD_MIN_HEIGHT,
    x: areaX + Math.round((areaWidth - HUD_WIDTH) / 2),
    y: areaY + TOP_MARGIN,
    // On macOS a "panel" (NSPanel, non-activating) can float above full-screen
    // apps and accepts clicks without stealing focus from Zoom/Meet.
    ...(isMac ? { type: "panel" } : {}),
    frame: false,
    transparent: true,
    hasShadow: false,
    resizable: false,
    fullscreenable: false,
    alwaysOnTop: true,
    focusable: true,
    acceptFirstMouse: true, // first click on an inactive HUD hits the button instead of only focusing it
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      // The renderer only uses fetch/WebSocket plus the small preload bridge.
      nodeIntegration: false,
      contextIsolation: true,
    },
  });

  // Never ignore mouse events: the pill must always receive clicks.
  win.setIgnoreMouseEvents(false);
  // "screen-saver" level sits above full-screen apps; "floating" does not reliably.
  win.setAlwaysOnTop(true, "screen-saver");
  win.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });

  win.loadURL("http://localhost:5173");
  win.on("closed", () => {
    win = null;
  });
}

// The renderer reports the pill's real height; grow/shrink the window to match so the
// summary drawer is never clipped and no invisible area blocks clicks underneath.
ipcMain.on("hud:resize", (_event, requestedHeight) => {
  if (!win || win.isDestroyed()) return;
  const display = screen.getDisplayMatching(win.getBounds());
  const maxHeight = display.workArea.height - TOP_MARGIN * 2;
  const height = Math.max(HUD_MIN_HEIGHT, Math.min(Math.ceil(Number(requestedHeight) || 0), maxHeight));

  const bounds = win.getBounds();
  if (bounds.height !== height) {
    // Keep x/y (the user may have dragged the pill); only the height changes.
    win.setBounds({ x: bounds.x, y: bounds.y, width: HUD_WIDTH, height });
  }
});

ipcMain.handle("hud:copy", (_event, text) => {
  clipboard.writeText(String(text ?? ""));
  return true;
});

app.whenReady().then(createFloatingHUD);

app.on("window-all-closed", () => {
  if (!isMac) app.quit();
});
