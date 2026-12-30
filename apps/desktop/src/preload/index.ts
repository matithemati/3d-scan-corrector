import { contextBridge, ipcRenderer } from "electron";
import type { Bridge } from "../shared";

const bridge: Bridge = {
  engine: () => ipcRenderer.invoke("scan:engine"),
  setLanguage: (language) => ipcRenderer.invoke("scan:set-language", language),
  chooseStl: (role) => ipcRenderer.invoke("scan:choose-stl", role),
  choosePhotos: () => ipcRenderer.invoke("scan:choose-photos"),
  chooseNewProject: () => ipcRenderer.invoke("scan:choose-new-project"),
  chooseProject: () => ipcRenderer.invoke("scan:choose-project"),
  chooseExport: (name, format) => ipcRenderer.invoke("scan:choose-export", name, format),
  showFile: (path) => ipcRenderer.invoke("scan:show-file", path),
};
contextBridge.exposeInMainWorld("scan", bridge);
