import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const ROOT='C:/chem_kineticks',B=ROOT+'/output/batcher_work/consolidated';
await fs.mkdir(B+'/renders',{recursive:true});
const p=await PresentationFile.importPptx(await FileBlob.load(ROOT+'/output/presentations/Batcher_Snegirev_16slides.pptx'));
const old=[...p.slides.items];
function add(s,t,x=72,y=170,w=1136,h=100,size=29,bold=false,font='Arial',color='#151515'){
 const sh=s.shapes.add({geometry:'textbox',name:t.split('\n')[0].slice(0,70),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 sh.text=t;sh.text.style={typeface:font,fontSize:size,bold,color,insets:0,wrap:'square',autoFit:'none'};return sh;
}
function clear(s){
 for(const t of [...s.tables.items])p.delete(t.toSnapshot().aid);
 for(const sh of [...s.shapes.items])sh.delete();
}
function title(s,t){add(s,t,72,48,1136,90,42,true);}
function table(s,values,{y=315,h=300,widths=[500,636],size=28}={}){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:72,top:y,width:1136,height:h,columnWidths:widths,values});
 t.borders.assign({fill:'#CFCFCF',width:1,style:'solid'});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const v=t.getCell(r,c);v.fill=r===0?'#F2F2F2':'#FFFFFF';v.text.style={typeface:'Arial',fontSize:size,bold:r===0,color:'#151515',verticalAlignment:'middle',insets:12};
 }return t;
}
// Use one restrained text style throughout. Keep charts and their measured data.
for(const s of old){
 s.background.fill='#FFFFFF';
 for(const sh of s.shapes.items){
  sh.text.color='#151515';
  if(sh.position.top===48&&sh.position.left===72)sh.text.style={typeface:'Arial',fontSize:42,bold:true,color:'#151515'};
 }
 for(const t of s.tables.items){
  const snap=t.toSnapshot();
  for(let r=0;r<snap.rows;r++)for(let c=0;c<snap.cols;c++){
   const v=t.getCell(r,c);v.fill=r===0?'#F2F2F2':'#FFFFFF';v.text.color='#151515';
  }
 }
}
// Single title slide with the subject and author together.
clear(old[0]);
add(old[0],'Московский авиационный институт',72,68,1136,42,27,false,'Arial','#555555');
add(old[0],'Чётно-нечётное\nслияние Бэтчера',72,212,1136,145,56,true);
add(old[0],'Сортировка массива по возрастанию чисел',72,399,1136,62,32);
add(old[0],'Снегирёв Дмитрий Андреевич\nГруппа М8О-102СВ',72,548,1136,86,29);
add(old[0],'Архитектура суперкомпьютеров и вычислительных кластеров',72,663,1136,30,22,false,'Arial','#555555');

// Explain the algorithm before giving its worked example.
clear(old[2]);title(old[2],'Как работает алгоритм');
add(old[2],'1. Рекурсивно отсортировать две половины массива.',72,185,1136,92,31);
add(old[2],'2. Слить элементы на чётных и нечётных позициях\n    в две отдельные последовательности.',72,298,1136,110,31);
add(old[2],'3. Чередовать результаты и сравнить соседние пары.',72,450,1136,90,31);
add(old[2],'Чётность относится к индексам элементов, начиная с нуля.',72,591,1136,56,28);
old[2].speakerNotes.text='Рекурсивная сортировка Бэтчера. Сначала сортируются две половины, затем oddEvenMerge выполняет слияние чётных и нечётных позиций и завершающие сравнения соседей. Источник: R. Sedgewick, Data Movement in Odd-Even Merging (1978).';

// Use the former generic conclusion page for the concrete merge example.
clear(old[15]);title(old[15],'Пример слияния');
add(old[15],'Две отсортированные половины:',72,169,1136,48,29);
add(old[15],'A = [1, 4, 7, 8]       B = [2, 3, 5, 6]',72,231,1136,58,34,true);
table(old[15],[['Шаг','Результат'],['Слияние чётных позиций','[1, 2, 5, 7]'],['Слияние нечётных позиций','[3, 4, 6, 8]'],['Чередование','[1, 3, 2, 4, 5, 6, 7, 8]'],['Сравнение соседних пар','[1, 2, 3, 4, 5, 6, 7, 8]']],{y:327,h:270,widths:[530,606],size:27});
add(old[15],'Проверяются пары индексов (1, 2), (3, 4), (5, 6).',72,626,1136,44,27);
old[15].speakerNotes.text='Нумерация с нуля. Чётные подпоследовательности [1,7] и [2,5] сливаются в [1,2,5,7], нечётные [4,8] и [3,6] в [3,4,6,8]. После чередования меняются местами значения 3 и 2. Мультимножество исходных значений сохраняется.';

// Replace the repeated MPI glossary with the actual input distribution rule.
clear(old[9]);title(old[9],'Разбиение массива на блоки');
add(old[9],'Каждый процесс получает одинаковое число элементов b.\nb — наименьшая степень двойки, не меньшая ⌈n / p⌉.',72,169,1136,110,29);
add(old[9],'Пример: n = 10, p = 3, b = 4',72,309,1136,52,32,true);
table(old[9],[['Процесс','Полученный блок'],['0','[7, −2, 7, 0]'],['1','[3, 9, 1, 8]'],['2','[5, 4, INT_MAX, INT_MAX]']],{y:391,h:208,widths:[240,896],size:28});
add(old[9],'INT_MAX дополняет неполный блок.\nПосле сортировки выводятся первые n значений.',72,620,1136,70,27);
old[9].speakerNotes.text='Правило взято из main предоставленного исходника. Для массива [7,-2,7,0,3,9,1,8,5,4] и трёх процессов ceil(10/3)=4, поэтому каждый блок имеет длину 4. Физическая длина равна 12, добавляются два INT_MAX.';

// End with the measured result and the practical conclusion together.
const conclusion=old[14];
const header=conclusion.shapes.items.find(sh=>sh.position.top===48&&sh.position.left===72);
header.text='Результаты и выводы';
const desc=conclusion.shapes.items.find(sh=>sh.position.top===464);
desc.text='На 1024 элементах восемь процессов медленнее одного.\nНа 4,2 млн элементов время сократилось с 3,20 до 0,23 секунды.\nКорректность подтверждена 6192 тестами при p от 1 до 8.';
desc.text.style={fontSize:28,color:'#151515'};
add(conclusion,'Источники: исходный код, R. Sedgewick (1978), стандарт MPI 4.1.',72,653,1136,27,20,false,'Arial','#555555');

// The measured charts retain their original relative order and numeric data.
const order=[0,1,2,15,3,4,9,5,6,7,8,10,11,12,13,14];
const inspected=await p.inspect({select:'$.slides[*]',include:['id']});
p.slides.reorder(order.map(i=>inspected.records[i].id));
for(let i=0;i<p.slides.items.length;i++){
 const s=p.slides.items[i];
 const folio=s.shapes.items.find(sh=>sh.position.left===1160&&sh.position.top===664);
 if(folio)folio.text=String(i+1);
 else if(i>0)add(s,String(i+1),1160,664,48,26,20,false,'Arial','#555555');
 // Keep source code legible without changing its operations.
 for(const sh of s.shapes.items){
  if(sh.name?.startsWith('void oddEvenMerge')){
   sh.text=sh.text.toString().replace(/\r/g,'');
  }
 }
}
await fs.writeFile(B+'/deck.proto.json',JSON.stringify(p.toProto()));
await(await PresentationFile.exportPptx(p)).save(B+'/edited.pptx');
for(let i=0;i<p.slides.items.length;i++){
 const im=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(`${B}/renders/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await im.arrayBuffer()));
}
console.log('Edited and rendered',p.slides.items.length,'slides.');
