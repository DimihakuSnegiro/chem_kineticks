import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const p=await PresentationFile.importPptx(await FileBlob.load('C:/chem_kineticks/output/presentations/Batcher_Snegirev_16slides.pptx'));
for(const n of [2,9,15]){
 const s=p.slides.items[n];
 console.log('slide',n+1,'shapes',s.shapes.items.map(sh=>({name:sh.name,id:sh.id,pos:sh.position})));
 console.log('tables',s.tables.items.map(t=>t.toSnapshot()));
}
