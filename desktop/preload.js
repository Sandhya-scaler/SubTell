const { contextBridge, ipcRenderer } = require("electron");

// The only two things the HUD page is allowed to ask the main process for.
contextBridge.exposeInMainWorld("subtell", {
  // Tell Electron how tall the pill currently is, so the window fits it exactly.
  resizeHUD: (height) => ipcRenderer.send("hud:resize", height),
  // Copy text using Electron's clipboard (works even when the HUD panel isn't focused).
  copyText: (text) => ipcRenderer.invoke("hud:copy", text),
});
