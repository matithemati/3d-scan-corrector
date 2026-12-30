import { Menu, type MenuItemConstructorOptions } from "electron";
import { t } from "../i18n";

/** Electron's own menu is always in English. Its keys, such as the one for pasting, are needed on macOS. */
export function setMenu(app: string): void {
  const line: MenuItemConstructorOptions = { type: "separator" };
  const first: MenuItemConstructorOptions = {
    label: app,
    submenu: [
      { role: "about", label: t("About {app}", { app }) },
      line,
      { role: "hide", label: t("Hide {app}", { app }) },
      { role: "hideOthers", label: t("Hide others") },
      { role: "unhide", label: t("Show all") },
      line,
      { role: "quit", label: t("Quit {app}", { app }) },
    ],
  };
  Menu.setApplicationMenu(
    Menu.buildFromTemplate([
      ...(process.platform === "darwin" ? [first] : []),
      {
        label: t("Edit"),
        submenu: [
          { role: "undo", label: t("Undo") },
          { role: "redo", label: t("Redo") },
          line,
          { role: "cut", label: t("Cut") },
          { role: "copy", label: t("Copy") },
          { role: "paste", label: t("Paste") },
          { role: "selectAll", label: t("Select all") },
        ],
      },
      {
        label: t("View|menu"),
        submenu: [
          { role: "resetZoom", label: t("Actual size") },
          { role: "zoomIn", label: t("Zoom in") },
          { role: "zoomOut", label: t("Zoom out") },
          line,
          { role: "togglefullscreen", label: t("Full screen") },
        ],
      },
      {
        label: t("Window"),
        submenu: [
          { role: "minimize", label: t("Minimise") },
          { role: "close", label: t("Close") },
        ],
      },
    ]),
  );
}
