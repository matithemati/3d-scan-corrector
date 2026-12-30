// Prints docs/instrukcja/instrukcja.html to a PDF. From the repository root: npx electron scripts/build_manual.mjs
import { app, BrowserWindow } from "electron";
import { writeFileSync } from "node:fs";
import { join } from "node:path";

const docs = join(import.meta.dirname, "../docs");
const footer = `<div style="font:7.5pt Helvetica,Arial;color:#8a9098;width:100%;padding:0 18mm;display:flex;justify-content:space-between">
  <span>3D Scan Corrector – instrukcja obsługi</span><span class="pageNumber"></span></div>`;

// Not awaited at the top level: Electron only gets ready once this file has finished loading.
async function print() {
  const win = new BrowserWindow({ show: false });
  await win.loadFile(join(docs, "instrukcja/instrukcja.html"));
  const pdf = await win.webContents.printToPDF({
    preferCSSPageSize: true,
    printBackground: true,
    displayHeaderFooter: true,
    headerTemplate: "<span></span>",
    footerTemplate: footer,
    generateDocumentOutline: true,
    generateTaggedPDF: true,
  });
  writeFileSync(join(docs, "Instrukcja-obslugi.pdf"), pdf);
  app.quit();
}
void app.whenReady().then(print);
