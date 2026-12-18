import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const p=await PresentationFile.importPptx(await FileBlob.load('C:/chem_kineticks/output/presentations/Batcher_Snegirev_final.pptx'));
const b=await p.export({slide:p.slides.items[7],format:'png',scale:1});
await fs.writeFile('C:/chem_kineticks/output/batcher_work/reference_pptx_16/final-slide-8.png',new Uint8Array(await b.arrayBuffer()));
console.log('Imported final PowerPoint:',p.slides.items.length,'slides.');
