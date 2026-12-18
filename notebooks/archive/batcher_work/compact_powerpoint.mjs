import fs from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {Presentation,PresentationFile} from '@oai/artifact-tool';

const ROOT='C:/chem_kineticks';
const B=ROOT+'/output/batcher_work/compact_pptx';
const DATA=ROOT+'/output/batcher_beamer/data';
const SOURCE=ROOT+'/output/batcher_compact/src';
const SKILL='C:/Users/sneg2/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations';
const PY='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe';
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(SKILL+'/container_tools/artifact_tool_utils.mjs').href);
await fs.mkdir(B+'/renders',{recursive:true});
const P=Presentation.create({slideSize:{width:1280,height:720}});
const C={blue:'#173F84',ink:'#17263B',gray:'#536173',light:'#F1F4F8',border:'#CCD4DF'};
function text(s,t,x=72,y=170,w=1136,h=100,size=29,bold=false,color=C.ink,font='Arial'){
 const a=s.shapes.add({geometry:'textbox',name:t.split('\n')[0].slice(0,60),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 a.text=t;a.text.style={typeface:font,fontSize:size,bold,color,insets:0,autoFit:'none',wrap:'square'};return a;
}
function slide(title,notes=''){
 const s=P.slides.add();s.background.fill='#FFFFFF';
 text(s,title,72,48,1136,90,44,true,C.blue);
 text(s,String(P.slides.items.length),1160,664,48,26,20,false,C.gray);
 s.speakerNotes.text=notes;return s;
}
function code(s,t,{x=72,y=173,w=1136,h=370,size=25}={}){return text(s,t,x,y,w,h,size,false,C.ink,'Consolas');}
function table(s,values,{x=72,y=170,w=1136,h=380,widths,size=27}={}){
 const tb=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});
 tb.borders.assign({style:'solid',fill:C.border,width:1});
 for(let r=0;r<values.length;r++)for(let col=0;col<values[0].length;col++){
  const cell=tb.getCell(r,col);cell.fill=r===0?C.light:'#FFFFFF';
  cell.text.style={typeface:'Arial',fontSize:size,color:C.ink,bold:r===0,verticalAlignment:'middle',insets:12};
 }
 return tb;
}
const src='Код из последнего вложения пользователя. Содержимое совпадает с кодом, на котором выполнены сохранённые MPI-измерения.';
const alg='R. Sedgewick. Data Movement in Odd-Even Merging, 1978. https://sedgewick.io/wp-content/themes/sedgewick/papers/1978Batcher.pdf';
const mpi='MPI Forum. MPI 4.1. https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report.pdf';
const raw=(await fs.readFile(DATA+'/aggregate.csv','utf8')).trim().split(/\r?\n/);
const heads=raw.shift().split(',');
const rows=raw.map(l=>Object.fromEntries(l.split(',').map((v,i)=>[heads[i],Number(v)])));
const value=(n,p)=>Number(rows.find(r=>r.n===n&&r.p===p).ms.toPrecision(12));
const powers=[1,2,4,8];
const sizes=[1024,4096,16384,65536,262144,1048576,4194304];
const codeLocal=(await fs.readFile(SOURCE+'/batcherSort.cpp','utf8')).trim();
const codeMerge=(await fs.readFile(SOURCE+'/oddEvenMerge.cpp','utf8')).trim();

// 1
{
 const s=P.slides.add();s.background.fill='#FFFFFF';
 text(s,'Московский авиационный институт',72,54,1136,44,28,false,C.gray);
 text(s,'Сортировка массива\nпо возрастанию чисел',72,198,1136,150,56,true,C.blue);
 text(s,'Чётно-нечётное слияние Бэтчера',72,375,1136,62,35);
 text(s,'Снегирёв Дмитрий Андреевич\nГруппа М8О-102СВ',72,544,1030,88,29);
 text(s,'Архитектура суперкомпьютеров и вычислительных кластеров',72,660,1136,30,22,false,C.gray);
 s.speakerNotes.text='Сортировка целочисленного массива по возрастанию. Реализация на C++ с MPI. Автор: Снегирёв Дмитрий Андреевич, группа М8О-102СВ.';
}
// 2
{
 const s=slide('Постановка задачи',src);
 text(s,'Входные данные',72,174,1136,48,31,true,C.blue);
 text(s,'Массив из n целых чисел в текстовом файле.',72,239,1136,60,31);
 text(s,'Результат',72,346,1136,48,31,true,C.blue);
 text(s,'Те же элементы в неубывающем порядке.',72,411,1136,60,31);
 text(s,'a′[0] ≤ a′[1] ≤ … ≤ a′[n−1]',72,510,1136,72,43,true,C.blue);
 text(s,'Пример:  [7, −2, 7, 0, 3]     Ответ:  [−2, 0, 3, 7, 7]',72,616,1136,42,28);
}
// 3
{
 const s=slide('Идея алгоритма Бэтчера',src+'\n'+alg+'\nЧётность относится к индексам, начиная с нуля.');
 text(s,'1. Отсортировать две половины массива.\n2. Слить отдельно чётные и нечётные позиции.\n3. Чередовать результаты и сравнить соседние пары.',72,163,1136,150,29);
 text(s,'Пример: [1, 4, 7, 8] и [2, 3, 5, 6]',72,337,1136,48,30,true);
 table(s,[['Действие','Результат'],['Слияние чётных позиций','1, 2, 5, 7'],['Слияние нечётных позиций','3, 4, 6, 8'],['Чередование','1, 3, 2, 4, 5, 6, 7, 8'],['Сравнение соседних пар','1, 2, 3, 4, 5, 6, 7, 8']],{y:408,h:225,widths:[550,586],size:25});
}
// 4
{
 const s=slide('Сложность алгоритма',alg+'\nДля n=2^k. Слияние требует Θ(n log n) сравнений. Глубина относится к идеальной сети с достаточным числом исполнителей.');
 text(s,'Слияние двух половин: Θ(n log₂ n) сравнений.',72,177,1136,66,31);
 text(s,'T(n) = 2T(n/2) + Θ(n log₂ n)',72,283,1136,68,41,true,C.blue);
 text(s,'Последовательная сортировка: Θ(n · (log₂ n)²)',72,391,1136,66,35,true);
 text(s,'Независимые сравнения выполняются одновременно.\nГлубина сети: Θ((log₂ n)²) параллельных слоёв.',72,504,1136,105,30);
}
// 5
{
 const s=slide('Распараллеливание с помощью MPI',src+'\nПары для p=4: (0,1), (2,3), (0,2), (1,3), (1,2). Внутри каждого логического слоя пары независимы.');
 text(s,'1. Процесс 0 читает и распределяет массив.\n2. Каждый процесс сортирует свой блок.\n3. Процессы обмениваются блоками.\n4. Процесс 0 собирает и выводит результат.',72,175,1136,210,30);
 table(s,[['Слой сети','Пары для четырёх процессов'],['1','(0, 1) и (2, 3)'],['2','(0, 2) и (1, 3)'],['3','(1, 2)']],{y:425,h:208,widths:[290,846],size:28});
}
// 6
{
 const s=slide('Локальная сортировка',src+'\nПолная функция batcherSort из исходника.');
 code(s,codeLocal,{y:171,h:340,size:26});
 text(s,'batcherSort сортирует две половины блока,\noddEvenMerge объединяет их.',72,548,1136,88,30);
}
// 7
{
 const s=slide('Чётно-нечётное слияние',src+'\nПолная функция oddEvenMerge из исходника.');
 code(s,codeMerge,{y:157,h:425,size:24});
 text(s,'Рекурсивные вызовы удваивают шаг. Последний цикл\nсравнивает оставшиеся соседние пары.',72,607,1136,66,27);
}
// 8
{
 const s=slide('Обмен блоками между процессами',src+'\n'+mpi+'\nМеньший ранг выбирает b минимальных значений двух блоков, больший — b максимальных.');
 code(s,'MPI_Sendrecv(\n    data.vec, data.blockSize, MPI_INT, partner, 0,\n    data.other, data.blockSize, MPI_INT, partner, 0,\n    MPI_COMM_WORLD, MPI_STATUS_IGNORE\n);',{y:172,h:195,size:25});
 text(s,'Меньший ранг оставляет наименьшие значения.\nБольший ранг оставляет наибольшие значения.\nРазмер и отсортированность блоков сохраняются.',72,411,1136,137,30);
 text(s,'[1, 4, 7, 8] и [2, 3, 5, 6]\nРезультат: [1, 2, 3, 4] и [5, 6, 7, 8]',72,584,1136,72,28);
}
// 9
{
 const s=slide('Параллельная часть программы',src+'\nВыдержка из main. Многоточие пропускает инициализацию сетевого размера и структуры MPIData.');
 code(s,'MPI_Scatter(\n    vec, blockSize, MPI_INT,\n    local, blockSize, MPI_INT,\n    0, MPI_COMM_WORLD\n);\nbatcherSort(local, 0, blockSize);\n// ...\nbatcherSortMPI(data, 0, networkSize);\nMPI_Gather(\n    local, blockSize, MPI_INT,\n    vec, blockSize, MPI_INT,\n    0, MPI_COMM_WORLD\n);',{y:163,h:385,size:25});
 text(s,'Недостающие элементы заполняются INT_MAX.\nПроцесс 0 выводит первые n значений.',72,594,1136,76,28);
}
// 10
{
 const s=slide('Используемые функции MPI',src+'\n'+mpi);
 table(s,[['Функция','Назначение'],['MPI_Init / MPI_Finalize','Начало и завершение работы'],['MPI_Comm_rank\nMPI_Comm_size','Ранг и число процессов'],['MPI_Bcast','Рассылка размера и признака открытия файла'],['MPI_Scatter','Распределение блоков'],['MPI_Sendrecv','Обмен блоками между парой процессов'],['MPI_Gather','Сбор результата на процессе 0']],{y:170,h:446,widths:[500,636],size:26});
}
// 11
{
 const s=slide('Пример запуска и результат',src+'\nФактический вывод сохранённого MPI-запуска. Последний предоставленный исходник идентичен выполненному.');
 code(s,'mpic++ -O2 -std=c++11 batcher.cpp -o batcher\nmpirun -np 4 ./batcher input.txt',{y:176,h:100,size:26});
 text(s,'Файл input.txt',72,325,1136,44,29,true,C.blue);
 code(s,'9 -3 7 1 8 2 2 -1 6 0 5 4 3 -2 10 1',{y:391,h:55,size:30});
 text(s,'Вывод программы',72,496,1136,44,29,true,C.blue);
 code(s,'-3 -2 -1 0 1 1 2 2 3 4 5 6 7 8 9 10',{y:562,h:55,size:30});
}
// 12
{
 const s=slide('Условия эксперимента','Фактические сведения: output/batcher_beamer/data/environment.txt. Данные mt19937, seed=20261125. Измерения выполнены 25.11.2026. Использована отдельная программа с неизменёнными функциями сортировки из пользовательского кода.');
 table(s,[['Параметр','Значение'],['Процессор','Ryzen 5 7500F, 6 ядер / 12 потоков'],['Среда','Ubuntu 24.04.3, WSL2'],['MPI / компилятор','Open MPI 4.1.6 / GCC 13.3.0'],['Сборка','-O2 -std=c++11'],['Число процессов','1, 2, 4, 8'],['Размеры массивов','От 1024 до 4 194 304 элементов'],['Повторы','Один прогревочный и семь измеряемых']],{y:158,h:400,widths:[415,721],size:25});
 text(s,'Измеряются распределение, сортировка, обмены и сбор.\nЧтение файла и печать исключены. На графиках — медианы.',72,593,1136,76,27);
}
// Native chart helper.
function chart(s,series,{xTitle,yTitle,xMin,xMax,xUnit,yMax,yUnit,xFormat='0',legendPosition='top'}={}){
 const ch=s.charts.add('scatter',{position:{left:72,top:151,width:1136,height:445},series,hasLegend:true,
  scatterOptions:{style:'lineWithMarkers'},legend:{position:legendPosition,overlay:false,textStyle:{typeface:'Arial',fontSize:21}},
  xAxis:{title:{text:xTitle,textStyle:{typeface:'Arial',fontSize:24}},min:xMin,max:xMax,majorUnit:xUnit,numberFormatCode:xFormat,textStyle:{typeface:'Arial',fontSize:20},majorGridlines:{fill:'#E4E8EF',width:1}},
  yAxis:{title:{text:yTitle,textStyle:{typeface:'Arial',fontSize:24}},min:0,max:yMax,majorUnit:yUnit,numberFormatCode:'0',textStyle:{typeface:'Arial',fontSize:20},majorGridlines:{fill:'#E4E8EF',width:1}},
  chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF'});
 applyPresentationChartFont(ch,{fontFamily:'Arial'});return ch;
}
// 13
{
 const s=slide('Время выполнения','Реальные MPI-замеры: data/timing_p1.csv, timing_p2.csv, timing_p4.csv, timing_p8.csv. Для каждого n показана медиана семи повторов. Оси линейные, x выражен в миллионах элементов, y в миллисекундах. Числовые xValues содержат исходные размеры массивов.');
 const colors=['#C63833','#245DB6','#087F74','#17263B'];
 chart(s,powers.map((p,i)=>({name:`p = ${p}`,xValues:sizes,values:sizes.map(n=>value(n,p)),fill:colors[i],line:{fill:colors[i],width:2.5},marker:{symbol:['circle','square','triangle','diamond'][i],size:6,fill:colors[i]}})),
 {xTitle:'Размер массива, млн элементов',yTitle:'Время, мс',xMin:0,xMax:4200000,xUnit:500000,yMax:3500,yUnit:500,xFormat:'0.0,,'});
 text(s,'На больших массивах разделение работы уменьшает время.',72,629,1136,40,27);
}
// 14
{
 const s=slide('Ускорение параллельной программы','S(p)=T1/Tp, рассчитано по медианам измерений. При p>1 часть скалярных сравнений заменена слиянием блоков, поэтому объём работы отличается от p=1. Этим и возможными эффектами памяти объясняется допустимость S>p; вклад кэша отдельно не профилировался.');
 const ns=[65536,1048576,4194304], colors=['#245DB6','#087F74','#C63833'];
 const series=ns.map((n,i)=>({name:`n = ${['65 536','1 048 576','4 194 304'][i]}`,xValues:powers,values:powers.map(p=>Number((value(n,1)/value(n,p)).toPrecision(12))),fill:colors[i],line:{fill:colors[i],width:2.5},marker:{symbol:['circle','square','diamond'][i],size:6,fill:colors[i]}}));
 series.push({name:'Ориентир S = p',xValues:powers,values:powers,fill:'#88909C',line:{fill:'#88909C',width:1.5,style:'dashed'},marker:{symbol:'none'}});
 chart(s,series,{xTitle:'Число процессов p',yTitle:'Ускорение S = T₁ / Tₚ',xMin:1,xMax:8,xUnit:1,yMax:16,yUnit:4});
 text(s,'При p > 1 используются слияния блоков. Объём работы меняется,\nпоэтому ускорение может превышать число процессов.',72,619,1136,67,25);
}
// 15
{
 const s=slide('Результаты тестирования','Сравнение результата с std::sort. 129 размеров × 6 категорий × 8 значений p = 6192 теста. В измеряемом интервале проверка не выполняется. Числа таблицы рассчитаны по медианам реальных сохранённых MPI-измерений.');
 const ns=[1024,65536,4194304];
 table(s,[['Размер n','T₁, мс','T₈, мс','S(8)'],...ns.map(n=>[n.toLocaleString('ru-RU'),value(n,1).toFixed(3),value(n,8).toFixed(3),(value(n,1)/value(n,8)).toFixed(2)])],{y:175,h:230,widths:[330,270,270,266],size:28});
 text(s,'На малом массиве расходы на обмены превышают выигрыш.\nНа 4,2 млн элементов время сократилось с 3,20 до 0,23 секунды.\nПройдено 6192 теста сравнением с std::sort при p от 1 до 8.',72,464,1136,150,29);
}
// 16
{
 const s=slide('Выводы',src+'\n'+alg+'\n'+mpi);
 text(s,'Реализована сортировка массива по возрастанию\nметодом Бэтчера на C++ с MPI.',72,175,1136,104,32);
 text(s,'Каждый процесс сортирует локальный блок,\nзатем участвует в обменах по сети сравнений.',72,323,1136,104,32);
 text(s,'На больших массивах получен выигрыш во времени.\nНа малых задачах заметны накладные расходы MPI.',72,471,1136,104,32);
 text(s,'Источники: исходный код, R. Sedgewick (1978), стандарт MPI 4.1.',72,636,1136,30,21,false,C.gray);
}
await fs.writeFile(B+'/deck.proto.json',JSON.stringify(P.toProto()));
for(let i=0;i<P.slides.items.length;i++){
 const blob=await P.export({slide:P.slides.items[i],format:'png',scale:1});
 await fs.writeFile(`${B}/renders/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await blob.arrayBuffer()));
 console.log('Rendered',i+1);
}
const candidate=B+'/candidate.pptx';await(await PresentationFile.exportPptx(P)).save(candidate);
const tableOwners=[3,5,10,12,15],chartOwners=[13,14];
const result=await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath:ROOT+'/output/presentations/Batcher_Snegirev_16slides.pptx',pythonExecutable:PY,
 integrityValidatorPath:SKILL+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:SKILL+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...tableOwners.flatMap(n=>['--require-native-table-slide',String(n)])],
 explicitTotalSlideCount:16,requiredNativeTableOwnerSlides:tableOwners,requiredNativeChartOwnerSlides:chartOwners,
 materializeLiteralChartWorkbooks:true,
 fontPolicy:{basis:'design',families:['Arial','Consolas']},verifyArtifactToolImport:true,receiptPath:B+'/validation.json'});
console.log(JSON.stringify({finalPath:result.finalPath,slides:result.presentationLayout.slide_count,findings:result.presentationLayout.finding_count,chartValidation:result.nativeChartValidation}));
