import fs from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {Presentation, PresentationFile} from '@oai/artifact-tool';
const ROOT='C:/chem_kineticks', B=ROOT+'/output/batcher_work', O=ROOT+'/output/presentations';
const SKILL='C:/Users/sneg2/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations';
const PY='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe';
const SRC='Источник: предоставленный код C++ с MPI («Вставленный текст.txt»).';
const ALG='https://sedgewick.io/wp-content/themes/sedgewick/papers/1978Batcher.pdf';
const MPI='https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report.pdf';
const W=842*4/3,H=595*4/3;
const p=Presentation.create({slideSize:{width:W,height:H}});
await fs.mkdir(B+'/reference_renders',{recursive:true});
function txt(s,t,x,y,w,h,size=24,bold=false,font='Calibri',align='left',color='#000000'){
 const a=s.shapes.add({geometry:'textbox',name:t.split('\n')[0].slice(0,80),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 a.text=t;a.text.style={typeface:font,fontSize:size,bold,color,alignment:align,insets:0,wrap:'square',autoFit:'none'};return a;
}
function slide(notes){const s=p.slides.add();s.background.fill='#FFFFFF';s.speakerNotes.text=notes;return s;}
function heading(s,t,size=48){txt(s,t,70,57,W-140,91,size,true,'Trebuchet MS','center');}
function prose(s,t,y,h=110,size=24){return txt(s,t,104,y,W-208,h,size);}
function lex(line){
 const re=/("(?:\\.|[^"\\])*"|\/\/.*$|\b(?:void|int|if|else|for|while|return|struct|nullptr|new|delete|sizeof)\b|\bMPI_\w+\b|\b(?:batcherSortMPI|batcherSort|oddEvenMergeMPI|oddEvenMerge|compareBlocks|compareSwap)\b|\b\d+\b)/g;
 let a=[],i=0;
 for(const m of line.matchAll(re)){
  if(m.index>i)a.push({run:line.slice(i,m.index),style:{color:'#D4D4D4'}});
  const t=m[0];let c=t.startsWith('//')?'#6A9955':t.startsWith('"')?'#CE9178':t.startsWith('MPI_')?'#DCDCAA':/^\d+$/.test(t)?'#B5CEA8':/^(batcher|oddEven|compare)/.test(t)?'#DCDCAA':'#569CD6';
  a.push({run:t,style:{color:c}});i=m.index+t.length;
 }
 if(i<line.length)a.push({run:line.slice(i),style:{color:'#D4D4D4'}});return {runs:a.length?a:[' ']};
}
function code(s,t,{x=166,y=136,w=792,h=440,size=21}={}){
 const a=s.shapes.add({geometry:'textbox',name:'Фрагмент исходного кода',position:{left:x,top:y,width:w,height:h},fill:'#1E1E1E',line:{fill:'none',width:0}});
 a.text=t.split('\n').map(lex);a.text.style={typeface:'Consolas',fontSize:size,insets:16,autoFit:'none',wrap:'none'};return a;
}
function caption(s,t,y=648){return txt(s,t,166,y,792,100,24);}

{
 const s=slide('Снегирёв Дмитрий Андреевич, группа М8О-102СВ. Отчёт по дисциплине «Архитектура суперкомпьютеров и вычислительных кластеров». Оформление по предоставленному образцу Ягфарова Т.И. и Савельева А.С.');
 txt(s,'Отчет по дисциплине:\n«Архитектура суперкомпьютеров и\nвычислительных кластеров»',74,85,W-148,212,48,true,'Trebuchet MS','center');
 txt(s,'Работу выполнил: Снегирёв Дмитрий Андреевич\nГруппа: М8О-102СВ',130,575,W-260,111,34.667,false,'Trebuchet MS','left','#595959');
}
{
 const s=slide(`${SRC}\nТема работы: сортировка элементов массива по возрастанию чисел, чётно-нечётное слияние Бэтчера. Реализация на C++ использует MPI для обмена блоками между процессами.`);
 txt(s,'Сортировка элементов массива\nпо возрастанию чисел',82,110,W-164,165,48,true,'Trebuchet MS','center');
 txt(s,'Чётно-нечётное\nслияние Бэтчера',82,350,W-164,156,48,true,'Trebuchet MS','center');
 txt(s,'Параллельная реализация с использованием MPI',82,601,W-164,85,33,true,'Trebuchet MS','center');
}
{
 const s=slide(`${SRC}\nВходной файл содержит целые числа, разделённые пробелами или переводами строк. Число n программа определяет самостоятельно. На выходе требуется перестановка исходных элементов в неубывающем порядке. Повторяющиеся значения сохраняются. На слайде приведена функция compareSwap из исходного кода. Она является базовым компаратором локальной сети.`);
 prose(s,'Постановка задачи',62,40,25).text.bold=true;
 prose(s,'Дан массив из n целых чисел. Требуется переставить элементы так,\nчтобы они располагались в неубывающем порядке.',145,95);
 txt(s,'a′[0] ≤ a′[1] ≤ … ≤ a′[n−1]',104,292,W-208,86,39,false,'Calibri','center');
 prose(s,'Базовая операция алгоритма — сравнение и обмен двух элементов:',424,66);
 code(s,'void compareSwap(int* vec, int i, int j) {\n    if (vec[i] > vec[j]) {\n        swap(vec, i, j);\n    }\n}',{x:230,y:520,w:660,h:187,size:22});
}
{
 const s=slide(`${SRC}\nЧётно-нечётное слияние объединяет две отсортированные половины. Оно рекурсивно сливает элементы чётных позиций и элементы нечётных позиций. Затем чередует две последовательности и выполняет сравнения пар (1,2), (3,4), (5,6) при нумерации с нуля. Для примера: A=[1,4,7,8], B=[2,3,5,6]. Чётные позиции дают [1,2,5,7], нечётные [3,4,6,8]. После чередования получаем [1,3,2,4,5,6,7,8], после сравнений соседей [1,2,3,4,5,6,7,8]. Чётность относится к индексам, а не к значениям.\nТеория: Robert Sedgewick, Data Movement in Odd-Even Merging, 1978. ${ALG}`);
 heading(s,'ЧЁТНО-НЕЧЁТНОЕ СЛИЯНИЕ',44);
 prose(s,'Две отсортированные половины отдельно объединяются\nпо чётным и нечётным позициям. Затем выполняется\nчередование результатов и сравнение соседних пар.',172,132);
 txt(s,'A = [1, 4, 7, 8]     B = [2, 3, 5, 6]',104,347,W-208,58,30,false,'Calibri','center');
 prose(s,'Чётные позиции:  1, 2, 5, 7\nНечётные позиции:  3, 4, 6, 8',447,104,27);
 prose(s,'После чередования:  1, 3, 2, 4, 5, 6, 7, 8\nПосле сравнения пар:  1, 2, 3, 4, 5, 6, 7, 8',601,111,27);
}
{
 const s=slide(`${SRC}\nПрограмма читает данные только на ранге 0, рассылает ok и n через MPI_Bcast, дополняет общий массив значениями INT_MAX и распределяет равные блоки через MPI_Scatter. Каждый процесс выполняет batcherSort, затем batcherSortMPI. Пары процессов обмениваются блоками с помощью MPI_Sendrecv. MPI_Gather собирает отсортированные блоки по рангам. Процесс 0 выводит первые n значений.\nОпределения MPI: ${MPI}`);
 heading(s,'АЛГОРИТМ',53.333);
 prose(s,'1) Чтение массива и выделение памяти\n\n2) Дополнение массива значениями INT_MAX\n\n3) Распределение блоков между процессами\n\n4) Локальная сортировка каждого блока\n\n5) Обмены по сети Бэтчера\n\n6) Сбор блоков и вывод результата',174,415,26);
 prose(s,'Используемые функции MPI: MPI_Init, MPI_Comm_rank,\nMPI_Comm_size, MPI_Bcast, MPI_Scatter, MPI_Sendrecv,\nMPI_Gather, MPI_Finalize.',636,116,24);
}
{
 const s=slide(`${SRC}\nФункция batcherSort приведена полностью. Она делит локальный блок пополам, рекурсивно сортирует половины и вызывает oddEvenMerge. Параметр length должен быть степенью двойки. В oddEvenMerge рекурсивные вызовы удваивают шаг и разделяют позиции по чётности, а заключительный цикл выполняет оставшиеся компараторы. Порядок сравнений зависит только от размера массива.`);
 heading(s,'ОСНОВНЫЕ ФРАГМЕНТЫ КОДА',44);
 code(s,'void batcherSort(int* vec, int left, int length) {\n    if (length > 1) {\n        int half = length / 2;\n\n        batcherSort(vec, left, half);\n        batcherSort(vec, left + half, half);\n\n        oddEvenMerge(vec, left, length, 1);\n    }\n}',{y:184,h:366,size:22});
 caption(s,'Локальная сортировка блока.\nФункция oddEvenMerge объединяет отсортированные половины.',602);
}
{
 const s=slide(`${SRC}\nФрагменты взяты из main. Размер blockSize получается округлением ceil(n/processCount) вверх до степени двойки. Между показанным вычислением и MPI_Scatter в полном коде выделяются массивы и выполняется дополнение INT_MAX. При n=10,p=3 блок содержит четыре элемента, физический массив имеет длину 12. После сортировки выводятся первые 10 значений. Пропущенные в выдержке строки отмечены многоточием в комментарии.\nMPI_Scatter: ${MPI}`);
 code(s,'int blockSize = n / processCount;\nif (n % processCount != 0) {\n    ++blockSize;\n}\nint size = 1;\nwhile (size < blockSize) {\n    size *= 2;\n}\nblockSize = size;\n\n// ...\nMPI_Scatter(\n    vec, blockSize, MPI_INT,\n    local, blockSize, MPI_INT,\n    0, MPI_COMM_WORLD\n);',{y:105,h:493,size:21});
 caption(s,'Распределение данных между процессами.\nИспользуемая MPI-функция: MPI_Scatter.\nРазмер блока округляется вверх до степени двойки.',637);
}
{
 const s=slide(`${SRC}\nФрагмент из compareBlocks показывает обмен локального блока с партнёром. В полном коде partner равен second на ранге first и first на ранге second. Не участвующие в паре процессы сразу возвращаются. После MPI_Sendrecv оба процесса имеют два отсортированных блока. Меньший ранг выбирает b минимальных значений слиянием с начала, больший b максимальных слиянием с конца. Новый блок каждого участника сохраняет внутреннюю сортировку.\nMPI_Sendrecv: ${MPI}`);
 code(s,'MPI_Sendrecv(\n    data.vec, data.blockSize, MPI_INT, partner, 0,\n    data.other, data.blockSize, MPI_INT, partner, 0,\n    MPI_COMM_WORLD, MPI_STATUS_IGNORE\n);',{y:140,h:205,size:22});
 caption(s,'Обмен блоками между парой процессов.\nИспользуемая MPI-функция: MPI_Sendrecv.',393);
 prose(s,'Меньший ранг оставляет b наименьших элементов.\nБольший ранг оставляет b наибольших элементов.',542,113,27);
 prose(s,'Например: [1, 4, 7, 8] и [2, 3, 5, 6]\nРезультат: [1, 2, 3, 4] и [5, 6, 7, 8]',664,90,26);
}
{
 const s=slide(`${SRC}\nДля четырёх процессов исходная рекурсивная сеть вызывает сравнения (0,1), (2,3), (0,2), (1,3), (1,2). Их можно сгруппировать в три слоя зависимостей. Пары внутри слоя не используют общих процессов. В исходнике нет барьеров между слоями. Идентичный порядок вызовов на всех рангах и MPI_Sendrecv согласуют соответствующие обмены. Сравнение заменено слиянием и разделением двух блоков. Для произвольного p сеть дополняется справа до q=2^ceil(log₂p), а сравнения с отсутствующими рангами пропускаются. Это эквивалентно размещению максимальных значений на дополнительных позициях.\nТеория сети: ${ALG}`);
 heading(s,'ПАРАЛЛЕЛИЗАЦИЯ АЛГОРИТМА',44);
 prose(s,'Для четырёх процессов сеть содержит пять сравнений блоков.\nНезависимые пары объединяются в три слоя.',173,97,26);
 txt(s,'1-й слой:  (0, 1) и (2, 3)\n\n2-й слой:  (0, 2) и (1, 3)\n\n3-й слой:  (1, 2)',167,338,792,238,31);
 prose(s,'В одном слое каждый процесс участвует только в одной паре.\nВсе процессы выполняют одинаковый порядок вызовов сети.',654,95,25);
}
{
 const s=slide(`${SRC}\nФрагменты взяты из main. MPI_Gather собирает блоки в массив vec на ранге 0, располагая их по номеру процесса. После межпроцессной сортировки каждый блок отсортирован, а все значения более раннего блока не превосходят значения следующего. Поэтому дополнительное последовательное слияние на ранге 0 не требуется. Цикл вывода в полном коде вставляет пробел перед каждым элементом, кроме первого, и перевод строки после массива. На слайде пропуски обозначают именно эти строки форматирования. Вывод первых n значений удаляет лишние INT_MAX.\nMPI_Gather: ${MPI}`);
 code(s,'MPI_Gather(\n    local, blockSize, MPI_INT,\n    vec, blockSize, MPI_INT,\n    0, MPI_COMM_WORLD\n);\n\nif (rank == 0) {\n    for (int i = 0; i < n; ++i) {\n        // ...\n        std::cout << vec[i];\n    }\n    // ...\n}',{y:119,h:420,size:22});
 caption(s,'Сбор данных в конечный результат.\nИспользуемая MPI-функция: MPI_Gather.\nПроцесс 0 выводит первые n элементов.',591);
}
{
 const s=slide(`${SRC}\nЭто выдержка из main с сохранением порядка основных вызовов. Между приведёнными строками исходник создаёт и заполняет массивы, рассчитывает networkSize и формирует MPIData. Эти пропуски обозначены комментариями. Выдержка показывает полный порядок вычислительных стадий: распределение, локальная сортировка, сетевые обмены, сбор. Инициализация и финализация MPI окружают всю работу программы.\nMPI: ${MPI}`);
 code(s,'MPI_Init(&argc, &argv);\nMPI_Comm_rank(MPI_COMM_WORLD, &rank);\nMPI_Comm_size(MPI_COMM_WORLD, &processCount);\n// ...\nMPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);\nMPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);\n// ...\nMPI_Scatter(vec, blockSize, MPI_INT,\n    local, blockSize, MPI_INT, 0, MPI_COMM_WORLD);\nbatcherSort(local, 0, blockSize);\n// ...\nbatcherSortMPI(data, 0, networkSize);\nMPI_Gather(local, blockSize, MPI_INT,\n    vec, blockSize, MPI_INT, 0, MPI_COMM_WORLD);\n// ...\nMPI_Finalize();',{y:105,h:509,size:20});
 caption(s,'Объединение основных этапов алгоритма в main.\nПоказаны фрагменты исходного кода в порядке выполнения.',653);
}
{
 const s=slide(`${SRC}\nПоказан ожидаемый результат, а не журнал реального запуска MPI. Инструкция предназначена для окружения Linux с установленным MPI и компилятором. Имя batcher.cpp предполагает сохранение предоставленного исходника под этим именем. Файл input.txt содержит только числа, без n. Ожидаемый результат проверен поведенческой моделью алгоритма и эталонной сортировкой. Реальные замеры времени не выполнялись, поэтому график ускорения из работы-образца не переносится.`);
 heading(s,'ПРИМЕР РАБОТЫ',53.333);
 prose(s,'Сборка и запуск в Linux с MPI:',171,48,26);
 txt(s,'mpic++ -O2 -std=c++11 batcher.cpp -o batcher\nmpirun -np 4 ./batcher input.txt',104,243,W-208,101,23,false,'Consolas');
 prose(s,'Входной файл:',398,45,26);
 txt(s,'9 -3 7 1 8 2 2 -1 6 0 5 4 3 -2 10 1',104,459,W-208,55,26,false,'Consolas');
 prose(s,'Ожидаемый результат:',563,45,26);
 txt(s,'-3 -2 -1 0 1 1 2 2 3 4 5 6 7 8 9 10',104,627,W-208,55,26,false,'Consolas');
}
{
 const s=slide(`${SRC}\nЛокальный блок имеет длину b, межпроцессная сеть q позиций. Для m=2^k скалярная сеть Бэтчера имеет m*k*(k-1)/4+m-1 компараторов и k*(k+1)/2 слоёв. Локальная сортировка требует O(b log²b) операций. Сравнение блоков использует линейное слияние и обмен b целыми в каждую сторону. На каждом ранге выделены local, other, buffer, то есть 3b целых, а на ранге 0 дополнительно vec длины p*b. Каждый ранг также проходит полное дерево рекурсивной сети, добавляя O(q log²q) проверок. Сетевая глубина сама по себе не является временем всей программы. Практическое ускорение требует замеров на одинаковых данных, например при p=1,2,4,8. В исходнике нет MPI_Wtime и измерений времени.\nТеория сети: ${ALG}\nБлочное сравнение: Christine Rüb, On the Average Running Time of Odd-Even Merge Sort, 1995, https://pure.mpg.de/pubman/item/item_1833350_5/component/file_2060439/MPI-I-95-1-010.pdf\nИзмерение времени MPI: https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node262.htm`);
 heading(s,'ВЫВОДЫ',53.333);
 prose(s,'Локальная сортировка блока из b элементов требует\nO(b log²b) операций. Межпроцессная сеть имеет O(log²q) слоёв,\nгде q — ближайшая сверху степень двойки для числа процессов.',174,143,26);
 prose(s,'Каждое сравнение двух блоков требует O(b) работы\nи обмена b целыми числами в каждую сторону.',371,105,26);
 prose(s,'Порядок сравнений задаётся заранее. Для ускорения важны\nразмер блоков и затраты на связь между процессами.',531,105,26);
 prose(s,'Реальное ускорение необходимо проверить замерами.',694,55,26);
}

await fs.writeFile(B+'/reference_deck.proto.json',JSON.stringify(p.toProto()));
for(let i=0;i<p.slides.items.length;i++){
 const b=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(`${B}/reference_renders/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await b.arrayBuffer()));
 console.log('Rendered',i+1);
}
const candidate=B+'/reference_candidate.pptx';
await(await PresentationFile.exportPptx(p)).save(candidate);
const {finalizePresentation}=await import(pathToFileURL(SKILL+'/container_tools/artifact_tool_utils.mjs').href);
const result=await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath:O+'/Batcher_Snegirev_M8O-102SV_reference.pptx',pythonExecutable:PY,
 integrityValidatorPath:SKILL+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:SKILL+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','10693400,7556500','--validate-heading-fit'],explicitTotalSlideCount:13,
 requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],fontPolicy:{basis:'design',families:['Trebuchet MS','Calibri','Consolas']},
 verifyArtifactToolImport:true,receiptPath:B+'/reference_validation.json'});
console.log(JSON.stringify({finalPath:result.finalPath,sha256:result.finalSha256,slides:result.presentationLayout.slide_count,findings:result.presentationLayout.finding_count}));
