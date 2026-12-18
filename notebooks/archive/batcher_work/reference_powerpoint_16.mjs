import fs from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const ROOT='C:/chem_kineticks',B=ROOT+'/output/batcher_work/reference_pptx_16';
const D=ROOT+'/output/batcher_beamer/data',S=ROOT+'/output/batcher_compact/src';
const SKILL='C:/Users/sneg2/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations';
const PY='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe';
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(SKILL+'/container_tools/artifact_tool_utils.mjs').href);
await fs.mkdir(B+'/renders',{recursive:true});
const W=842*4/3,H=595*4/3;
const P=Presentation.create({slideSize:{width:W,height:H}});
const src='Код из последнего вложения пользователя. Он совпадает с исходником выполненных MPI-измерений.';
const alg='R. Sedgewick. Data Movement in Odd-Even Merging, 1978. https://sedgewick.io/wp-content/themes/sedgewick/papers/1978Batcher.pdf';
const mpi='MPI Forum. MPI 4.1. https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report.pdf';
const raw=(await fs.readFile(D+'/aggregate.csv','utf8')).trim().split(/\r?\n/),heads=raw.shift().split(',');
const rows=raw.map(l=>Object.fromEntries(l.split(',').map((v,i)=>[heads[i],Number(v)])));
const value=(n,p)=>Number(rows.find(r=>r.n===n&&r.p===p).ms.toPrecision(12));
const powers=[1,2,4,8],sizes=[1024,4096,16384,65536,262144,1048576,4194304];
const local=(await fs.readFile(S+'/batcherSort.cpp','utf8')).trim();
const merge=(await fs.readFile(S+'/oddEvenMerge.cpp','utf8')).trim();
function text(s,t,x,y,w,h,size=24,bold=false,font='Calibri',align='left',color='#000000'){
 const a=s.shapes.add({geometry:'textbox',name:t.split('\n')[0].slice(0,70),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 a.text=t;a.text.style={typeface:font,fontSize:size,bold,alignment:align,color,insets:0,wrap:'square',autoFit:'none'};return a;
}
function slide(notes=''){const s=P.slides.add();s.background.fill='#FFFFFF';s.speakerNotes.text=notes;return s;}
function heading(s,t,size=48,bold=true){return text(s,t,70,57,W-140,93,size,bold,'Trebuchet MS','center');}
function prose(s,t,y,h=105,size=24){return text(s,t,104,y,W-208,h,size);}
function lex(line){
 const re=/("(?:\\.|[^"\\])*"|\/\/.*$|\b(?:void|int|if|else|for|while|return|struct|nullptr|new|delete)\b|\bMPI_\w+\b|\b(?:batcherSortMPI|batcherSort|oddEvenMergeMPI|oddEvenMerge|compareBlocks|compareSwap)\b|\b\d+\b)/g;
 const a=[];let i=0;
 for(const m of line.matchAll(re)){
  if(m.index>i)a.push({run:line.slice(i,m.index),style:{color:'#D4D4D4'}});
  const t=m[0];const c=t.startsWith('//')?'#6A9955':t.startsWith('"')?'#CE9178':t.startsWith('MPI_')?'#DCDCAA':/^\d+$/.test(t)?'#B5CEA8':/^(batcher|oddEven|compare)/.test(t)?'#DCDCAA':'#569CD6';
  a.push({run:t,style:{color:c}});i=m.index+t.length;
 }
 if(i<line.length)a.push({run:line.slice(i),style:{color:'#D4D4D4'}});
 return {runs:a.length?a:[' ']};
}
function code(s,t,{x=166,y=136,w=792,h=440,size=21}={}){
 const a=s.shapes.add({geometry:'textbox',name:'Фрагмент кода',position:{left:x,top:y,width:w,height:h},fill:'#1E1E1E',line:{fill:'none',width:0}});
 a.text=t.replace(/\r/g,'').split('\n').map(lex);a.text.style={typeface:'Consolas',fontSize:size,insets:16,autoFit:'none',wrap:'none'};return a;
}
function caption(s,t,y=648){return text(s,t,166,y,792,104,24);}
function table(s,values,{x=104,y=177,w=W-208,h=360,widths,size=24}={}){
 const tb=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});
 tb.borders.assign({style:'solid',fill:'#BFBFBF',width:.6});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const cell=tb.getCell(r,c);cell.fill='#FFFFFF';
  cell.text.style={typeface:'Calibri',fontSize:size,bold:r===0,color:'#000000',insets:10,verticalAlignment:'middle'};
 }return tb;
}
// 1: reproduce reference cover composition and typography.
{
 const s=slide('Снегирёв Дмитрий Андреевич, М8О-102СВ. Образец оформления: предоставленный PDF Ягфарова Т.И. и Савельева А.С.');
 text(s,'Отчет по дисциплине:\n«Архитектура суперкомпьютеров и\nвычислительных кластеров»',74,85,W-148,212,48,true,'Trebuchet MS','center');
 text(s,'Работу выполнил: Снегирёв Дмитрий Андреевич\nГруппа: М8О-102СВ',130,575,W-260,111,34.667,false,'Trebuchet MS','left','#595959');
}
// 2: large subject slide, matching reference page 2.
{
 const s=slide(src);
 text(s,'Сортировка элементов массива\nпо возрастанию чисел',82,110,W-164,165,48,true,'Trebuchet MS','center');
 text(s,'Чётно-нечётное\nслияние Бэтчера',82,350,W-164,156,48,true,'Trebuchet MS','center');
 text(s,'Параллельная реализация с использованием MPI',82,601,W-164,85,33,true,'Trebuchet MS','center');
}
// 3
{
 const s=slide(src+'\nВходной файл содержит целые числа без предварительно заданного n. Все исходные значения и их кратности сохраняются.');
 text(s,'Постановка задачи',104,62,W-208,42,25,true,'Trebuchet MS');
 prose(s,'Дан массив из n целых чисел. Требуется переставить элементы так,\nчтобы они располагались в неубывающем порядке.',145,95);
 text(s,'a′[0] ≤ a′[1] ≤ … ≤ a′[n−1]',104,292,W-208,86,39,false,'Calibri','center');
 prose(s,'Базовая операция — сравнение и обмен двух элементов:',424,66);
 code(s,'void compareSwap(int* vec, int i, int j) {\n    if (vec[i] > vec[j]) {\n        swap(vec, i, j);\n    }\n}',{x:230,y:520,w:660,h:187,size:22});
}
// 4
{
 const s=slide(src+'\n'+alg+'\nЧётность относится к индексам, начиная с нуля. После чередования сравниваются пары (1,2), (3,4), (5,6).');
 heading(s,'ЧЁТНО-НЕЧЁТНОЕ СЛИЯНИЕ',44);
 prose(s,'Отсортированные половины объединяются отдельно по чётным\nи нечётным позициям. Результаты чередуются, затем алгоритм\nсравнивает соседние пары.',173,132);
 text(s,'A = [1, 4, 7, 8]     B = [2, 3, 5, 6]',104,347,W-208,58,30,false,'Calibri','center');
 prose(s,'Чётные позиции:  1, 2, 5, 7\nНечётные позиции:  3, 4, 6, 8',447,104,27);
 prose(s,'После чередования:  1, 3, 2, 4, 5, 6, 7, 8\nПосле сравнения пар:  1, 2, 3, 4, 5, 6, 7, 8',601,111,27);
}
// 5
{
 const s=slide(alg+'\nДля n=2^k. Слияние требует Θ(n log n) сравнений, полная последовательная сортировка Θ(n log²n). Идеальная глубина сети Θ(log²n) не включает затраты MPI.');
 heading(s,'СЛОЖНОСТЬ АЛГОРИТМА',47);
 prose(s,'Слияние двух половин требует Θ(n log₂ n) сравнений.\nДля сортировки массива длины n = 2ᵏ получаем:',174,104,26);
 text(s,'T(n) = 2T(n/2) + Θ(n log₂ n)',104,338,W-208,75,34,false,'Calibri','center');
 text(s,'T(n) = Θ(n · (log₂ n)²)',104,465,W-208,75,38,false,'Calibri','center');
 prose(s,'Независимые сравнения можно выполнять одновременно.\nГлубина сети составляет Θ((log₂ n)²) параллельных слоёв.',633,102,26);
}
// 6
{
 const s=slide(src+'\nДля p=4 порядок сравнений блоков: (0,1), (2,3), (0,2), (1,3), (1,2).');
 heading(s,'АЛГОРИТМ',53.333);
 prose(s,'1) Чтение массива и распределение блоков\n\n2) Локальная сортировка каждого блока\n\n3) Обмены блоками по сети Бэтчера\n\n4) Сбор блоков и вывод результата',177,313,26);
 prose(s,'Для четырёх процессов пары по слоям:\n(0,1) и (2,3);  (0,2) и (1,3);  (1,2).',530,96,25);
 prose(s,'Основные MPI-функции: MPI_Bcast, MPI_Scatter,\nMPI_Sendrecv, MPI_Gather.',670,82,24);
}
// 7
{
 const s=slide(src+'\nПолная функция batcherSort.');
 heading(s,'ОСНОВНЫЕ ФРАГМЕНТЫ КОДА',44);
 code(s,local,{y:184,h:366,size:22});
 caption(s,'Локальная сортировка блока.\nФункция oddEvenMerge объединяет отсортированные половины.',602);
}
// 8
{
 const s=slide(src+'\nПолная функция oddEvenMerge. Локальная длина округляется до степени двойки.');
 code(s,merge.replace('i + step < left + length; i += doubleStep)', 'i + step < left + length;\n             i += doubleStep)'),{x:138,y:108,w:848,h:478,size:19.5});
 caption(s,'Чётно-нечётное слияние.\nРекурсивные вызовы удваивают шаг, последний цикл\nсравнивает оставшиеся соседние пары.',632);
}
// 9
{
 const s=slide(src+'\n'+mpi+'\nМеньший ранг выбирает b минимальных значений, больший b максимальных. Размер блока и его внутренняя сортировка сохраняются.');
 code(s,'MPI_Sendrecv(\n    data.vec, data.blockSize, MPI_INT, partner, 0,\n    data.other, data.blockSize, MPI_INT, partner, 0,\n    MPI_COMM_WORLD, MPI_STATUS_IGNORE\n);',{y:140,h:205,size:22});
 caption(s,'Обмен блоками между парой процессов.\nИспользуемая MPI-функция: MPI_Sendrecv.',393);
 prose(s,'Меньший ранг оставляет наименьшие значения.\nБольший ранг оставляет наибольшие значения.',542,110,27);
 prose(s,'Пример: [1, 4, 7, 8] и [2, 3, 5, 6]\nРезультат: [1, 2, 3, 4] и [5, 6, 7, 8]',664,90,26);
}
// 10
{
 const s=slide(src+'\nФрагмент main. Пропуск между вызовами обозначает инициализацию networkSize, буферов и MPIData.');
 code(s,'MPI_Scatter(\n    vec, blockSize, MPI_INT,\n    local, blockSize, MPI_INT,\n    0, MPI_COMM_WORLD\n);\nbatcherSort(local, 0, blockSize);\n// ...\nbatcherSortMPI(data, 0, networkSize);\nMPI_Gather(\n    local, blockSize, MPI_INT,\n    vec, blockSize, MPI_INT,\n    0, MPI_COMM_WORLD\n);',{y:115,h:430,size:22});
 caption(s,'Основные этапы параллельной программы.\nИспользуемые MPI-функции: MPI_Scatter, MPI_Gather.',590);
 caption(s,'Недостающие элементы заполняются INT_MAX.\nПроцесс 0 выводит первые n значений.',685);
}
// 11
{
 const s=slide(src+'\nФактический вывод MPI-запуска исходной программы.');
 heading(s,'ПРИМЕР РАБОТЫ',53.333);
 prose(s,'Сборка и запуск в Linux с MPI:',171,48,26);
 text(s,'mpic++ -O2 -std=c++11 batcher.cpp -o batcher\nmpirun -np 4 ./batcher input.txt',104,243,W-208,101,23,false,'Consolas');
 prose(s,'Входной файл:',398,45,26);
 text(s,'9 -3 7 1 8 2 2 -1 6 0 5 4 3 -2 10 1',104,459,W-208,55,26,false,'Consolas');
 prose(s,'Результат:',563,45,26);
 text(s,'-3 -2 -1 0 1 1 2 2 3 4 5 6 7 8 9 10',104,627,W-208,55,26,false,'Consolas');
}
// 12
{
 const s=slide('Измерения 25.11.2026. Функции сортировки не изменялись, таймеры добавлены в отдельную программу. Среда и сырые результаты сохранены в output/batcher_beamer/data.');
 heading(s,'УСЛОВИЯ ЭКСПЕРИМЕНТА',47);
 table(s,[['Параметр','Значение'],['Процессор','Ryzen 5 7500F, 6 ядер / 12 потоков'],['Среда','Ubuntu 24.04.3, WSL2'],['MPI / компилятор','Open MPI 4.1.6 / GCC 13.3.0'],['Сборка','-O2 -std=c++11'],['Число процессов','1, 2, 4, 8'],['Размеры массивов','От 1024 до 4 194 304 элементов'],['Повторы','Один прогревочный и семь измеряемых']],{y:170,h:401,widths:[326,W-534],size:23});
 prose(s,'Измеряются распределение, сортировка, обмены и сбор.\nЧтение файла и печать исключены. На графиках — медианы\nсеми повторов.',630,118,24);
}
function chart(s,series,{xTitle,yTitle,xMin,xMax,xUnit,yMax,yUnit,xFormat='0',legend=true}={}){
 const ch=s.charts.add('scatter',{position:{left:155,top:170,width:800,height:450},series,hasLegend:legend,
  scatterOptions:{style:'lineWithMarkers'},legend:{position:'top',overlay:false,textStyle:{typeface:'Calibri',fontSize:18}},
  xAxis:{title:{text:xTitle,textStyle:{typeface:'Calibri',fontSize:21}},min:xMin,max:xMax,majorUnit:xUnit,numberFormatCode:xFormat,textStyle:{typeface:'Calibri',fontSize:18},majorGridlines:{fill:'#E5E5E5',width:.6}},
  yAxis:{title:{text:yTitle,textStyle:{typeface:'Calibri',fontSize:21}},min:0,max:yMax,majorUnit:yUnit,numberFormatCode:'0',textStyle:{typeface:'Calibri',fontSize:18},majorGridlines:{fill:'#D9D9D9',width:.7}},
  chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',plotAreaLine:{fill:'#000000',width:.6}});
 applyPresentationChartFont(ch,{fontFamily:'Calibri'});return ch;
}
// 13
{
 const s=slide('Медианы фактических MPI-замеров. Линейные оси. X: миллионы исходных элементов. Y: миллисекунды вычислительного интервала.');
 heading(s,'ВРЕМЯ ВЫПОЛНЕНИЯ',48);
 const colors=['#4472C4','#70AD47','#A5A5A5','#ED7D31'];
 chart(s,powers.map((p,i)=>({name:`p = ${p}`,xValues:sizes,values:sizes.map(n=>value(n,p)),fill:colors[i],line:{fill:colors[i],width:2.2},marker:{symbol:['circle','square','triangle','diamond'][i],size:5,fill:colors[i]}})),{xTitle:'Размер массива, млн элементов',yTitle:'Время, мс',xMin:0,xMax:4200000,xUnit:1000000,yMax:3500,yUnit:500,xFormat:'0.0,,'});
 caption(s,'На больших массивах разделение работы\nуменьшает время выполнения.',675);
}
// 14: one orange speedup curve like the reference.
{
 const s=slide('S(p)=T1/Tp. Показаны измерения для n=4194304. При p>1 часть скалярных сравнений заменяется слияниями блоков, поэтому объём работы меняется. Это допускает S>p.');
 heading(s,'SPEEDUP',53.333,false);
 chart(s,[{name:'Speedup',xValues:powers,values:powers.map(p=>Number((value(4194304,1)/value(4194304,p)).toPrecision(12))),fill:'#ED7D31',line:{fill:'#ED7D31',width:3},marker:{symbol:'none'}}],{xTitle:'Количество процессов',yTitle:'Speed Up',xMin:1,xMax:8,xUnit:1,yMax:16,yUnit:2,legend:false});
 caption(s,'S(p) = T₁ / Tₚ. Размер массива: 4 194 304 элемента.',656);
 caption(s,'При p > 1 используются слияния блоков,\nпоэтому объём работы отличается от p = 1.',705);
}
// 15
{
 const s=slide('Тесты сравнивают результат с std::sort. Всего 6192 теста: 129 размеров, 6 типов данных, p=1..8. Время и ускорение — по медианам реальных MPI-запусков.');
 heading(s,'РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ',44);
 const ns=[1024,65536,4194304];
 table(s,[['Размер n','T₁, мс','T₈, мс','S(8)'],...ns.map(n=>[n.toLocaleString('ru-RU'),value(n,1).toFixed(3),value(n,8).toFixed(3),(value(n,1)/value(n,8)).toFixed(2)])],{y:190,h:226,widths:[270,225,225,W-928],size:25});
 prose(s,'На малом массиве расходы на обмены превышают выигрыш.\nНа 4,2 млн элементов время сократилось с 3,20 до 0,23 секунды.',487,120,25);
 prose(s,'Пройдено 6192 теста сравнением с std::sort\nпри числе процессов от 1 до 8.',655,90,25);
}
// 16
{
 const s=slide(src+'\n'+alg+'\n'+mpi);
 heading(s,'ВЫВОДЫ',53.333);
 prose(s,'Реализована сортировка массива по возрастанию\nметодом Бэтчера на C++ с MPI.',185,115,28);
 prose(s,'Каждый процесс сортирует локальный блок,\nзатем участвует в обменах по сети сравнений.',367,115,28);
 prose(s,'На больших массивах получен выигрыш во времени.\nНа малых задачах заметны накладные расходы MPI.',562,115,28);
}
await fs.writeFile(B+'/deck.proto.json',JSON.stringify(P.toProto()));
for(let i=0;i<P.slides.items.length;i++){
 const blob=await P.export({slide:P.slides.items[i],format:'png',scale:1});
 await fs.writeFile(`${B}/renders/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await blob.arrayBuffer()));
 console.log('Rendered',i+1);
}
const candidate=B+'/candidate.pptx';await(await PresentationFile.exportPptx(P)).save(candidate);
const owners=[12,15];
const r=await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath:ROOT+'/output/presentations/Batcher_Snegirev_final.pptx',pythonExecutable:PY,
 integrityValidatorPath:SKILL+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:SKILL+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','10693400,7556500','--validate-heading-fit',...owners.flatMap(n=>['--require-native-table-slide',String(n)])],
 explicitTotalSlideCount:16,requiredNativeTableOwnerSlides:owners,requiredNativeChartOwnerSlides:[13,14],materializeLiteralChartWorkbooks:true,
 fontPolicy:{basis:'design',families:['Trebuchet MS','Calibri','Consolas']},verifyArtifactToolImport:true,receiptPath:B+'/final_validation.json'});
console.log(JSON.stringify({finalPath:r.finalPath,slides:r.presentationLayout.slide_count,layout:r.presentationLayout.finding_count,charts:r.nativeChartValidation}));
