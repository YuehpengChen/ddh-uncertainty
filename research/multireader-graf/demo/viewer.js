'use strict';


const get = id => document.getElementById(id);
const picker = get('example');
const table = get('drawings');
const scan = get('scan');
const chart = get('angles');
const degree = value => value.toFixed(2) + '°';
let current = null;
let selection = 'none';

function svg(tag, attrs = {}, text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function showDrawing(id) {
  selection = String(id);
  for (const input of document.querySelectorAll('input[name="drawing"]')) {
    input.checked = input.value === selection;
    input.closest('tr')?.classList.toggle('selected', input.checked);
  }
  renderScan();
  for (const mark of chart.querySelectorAll('.candidate')) {
    const active = mark.dataset.drawing === selection;
    mark.classList.toggle('selected', active);
    mark.setAttribute('aria-pressed', String(active));
  }
}

function renderTable() {
  table.replaceChildren();
  for (const drawing of current.drawings) {
    const row = table.insertRow();
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'radio';
    input.name = 'drawing';
    input.value = String(drawing.id);
    label.append(input, 'Drawing ' + drawing.id);
    row.insertCell().append(label);
    row.insertCell().textContent = degree(drawing.alpha);
    row.insertCell().textContent = (drawing.weight * 100).toFixed(1) + '%';
    row.addEventListener('click', event => {
      if (!event.target.closest('label')) {
        input.focus();
        showDrawing(input.value);
      }
    });
  }
}

function renderScan() {
  scan.replaceChildren();
  if (!current) {scan.setAttribute('aria-label', 'No image selected');return;}
  scan.setAttribute('viewBox', [-0.5, -0.5, current.width, current.height].join(' '));
  scan.setAttribute('aria-label', current.label + ', ' + (selection === 'all' ? 'all five drawings' : selection === 'none' ? 'original scan' : 'drawing ' + selection));
  scan.append(svg('image', {href: current.image, x: -0.5, y: -0.5, width: current.width, height: current.height}));
  if (selection === 'none' || !current.drawings) return;
  const scale = Math.min(current.width, current.height)/256;
  for (const drawing of current.drawings) {
    if (selection !== 'all' && String(drawing.id) !== selection) continue;
    const layer = svg('g', {'data-drawing': drawing.id});
    const points = drawing.points;
    const single = selection !== 'all';
    const weight = single ? 1.05 : 0.70;
    for (const [i, j, dash] of [[0, 1, ''], [3, 2, '4 2.3'], [3, 4, '1 2.2']]) {
      const [x1,y1] = points[i], [x2,y2] = points[j];
      const geometry = {x1,y1,x2,y2,'stroke-linecap':'round'};
      layer.append(svg('line', {...geometry,stroke:'#151515','stroke-width':(weight + 1.3)*scale,opacity:0.8}));
      const ink = svg('line', {...geometry,stroke:'white','stroke-width':weight*scale});
      if (dash) ink.setAttribute('stroke-dasharray', dash.split(' ').map(n => Number(n)*scale).join(' '));
      layer.append(ink);
    }
    for (const [i,[x,y]] of points.entries()) {
      layer.append(svg('circle', {cx:x,cy:y,r:(single?1.5:0.94)*scale,fill:'white',stroke:'#141414','stroke-width':0.44*scale}));
      if (!single) continue;
      const offsets = [[-2.8,-2],[3,1],[3.2,4],[-2.4,6],[2.8,-2.8]];
      const [offset,dy] = offsets[i];
      const dx = x < 12*scale ? Math.abs(offset) : x > current.width - 12*scale ? -Math.abs(offset) : offset;
      layer.append(svg('text',{x:x+dx*scale,y:y+dy*scale,'text-anchor':dx<0?'end':'start',fill:'white',stroke:'#111','stroke-width':0.8*scale,
        'paint-order':'stroke','stroke-linejoin':'round','font-family':'Arial, sans-serif','font-size':6.1*scale}, 'P'+(i+1)));
    }
    scan.append(layer);
  }
}

function renderChart() {
  const width = chart.clientWidth;
  if (!width || !current?.drawings) return;
  const values = [...current.interval, current.center, ...current.drawings.map(d => d.alpha), 60];
  const tick = Math.max(5, 5*Math.ceil((Math.max(...values)-Math.min(...values))/(width<480?25:50)));
  const axisMin = tick*Math.floor((Math.min(...values)-1)/tick);
  const axisMax = tick*Math.ceil((Math.max(...values)+1)/tick);
  const left = width < 480 ? 88 : 116;
  const right = width - 18;
  const x = angle => left + (right-left)*(angle-axisMin)/(axisMax-axisMin);
  const mid = [53,101];
  chart.replaceChildren();
  chart.setAttribute('viewBox', '0 0 '+width+' 134');
  chart.setAttribute('height',134);
  for (let angle=axisMin; angle<=axisMax; angle+=tick) {
    const position = x(angle);
    chart.append(svg('line',{x1:position,x2:position,y1:20,y2:115,stroke:angle===60?'#555':'#e7e7e7','stroke-dasharray':angle===60?'3 3':''}));
    chart.append(svg('text',{x:position,y:132,'text-anchor':'middle',fill:'#444'},angle+'°'));
  }
  if (60%tick) chart.append(svg('line',{x1:x(60),x2:x(60),y1:20,y2:115,stroke:'#555','stroke-dasharray':'3 3'}));
  chart.append(svg('text',{x:x(60),y:14,'text-anchor':'middle',fill:'#444'},'60°'));
  for (const [i,name] of ['Drawings 1–5','Interval'].entries()) {
    chart.append(svg('text',{x:0,y:mid[i]+4,fill:'#333'},name));
  }
  // A fixed vertical offset distinguishes coincident angles; only x encodes the magnitude.
  for (const [i,drawing] of current.drawings.entries()) {
    const position=x(drawing.alpha), height=mid[0]+(i-2)*9;
    const active=String(drawing.id)===selection;
    const group=svg('g',{'data-drawing':drawing.id,class:'candidate'+(active?' selected':''),role:'button',tabindex:'0','aria-pressed':active,
      'aria-label':'Show drawing '+drawing.id+', '+degree(drawing.alpha)});
    group.append(svg('title',{},'Drawing '+drawing.id+': '+degree(drawing.alpha)));
    group.append(svg('circle',{class:'hit',cx:position,cy:height,r:8,fill:'transparent'}));
    group.append(svg('path',{class:'mark',d:'M '+position+' '+(height-4.5)+' l 4.5 4.5 -4.5 4.5 -4.5 -4.5 z',fill:'white',stroke:'#222','stroke-width':1.4}));
    group.addEventListener('click',()=>showDrawing(drawing.id));
    group.addEventListener('keydown',event=>{
      if (event.key==='Enter' || event.key===' ') {event.preventDefault();showDrawing(drawing.id);}
    });
    chart.append(group);
  }
  const [lower,upper]=current.interval.map(x);
  chart.append(svg('line',{x1:lower,x2:upper,y1:mid[1],y2:mid[1],stroke:'#222','stroke-width':2.3}));
  for (const point of [lower,upper]) chart.append(svg('line',{x1:point,x2:point,y1:mid[1]-5,y2:mid[1]+5,stroke:'#222','stroke-width':2}));
  const center=svg('circle',{cx:x(current.center),cy:mid[1],r:3.8,fill:'#222'});
  center.append(svg('title',{},'Interval center: '+degree(current.center)));
  chart.append(center);
}

const fileInput = get('file');
const runButton = get('run');
const MAX_BYTES = 8*1024*1024;
let version = 0;
let request = null;
let liveCanvas = null;
let decoding = null;
let previewURL = null;
const supported = typeof Worker === 'function' && typeof WebAssembly === 'object';
const unavailable = 'This browser cannot run the CPU model. Use a current browser with WebAssembly and Web Workers enabled.';

function ready(message) {
  get('status').textContent = supported ? message : unavailable;
  runButton.disabled = !supported || !current || Boolean(request);
}

function discardPixels() {
  if (liveCanvas) {
    liveCanvas.width=0;
    liveCanvas.height=0;
    liveCanvas=null;
  }
  if (decoding) {
    decoding.removeAttribute('src');
    decoding=null;
  }
  if (previewURL) {
    URL.revokeObjectURL(previewURL);
    previewURL=null;
  }
}
function clearResults() {
  for (const id of ['legend', 'drawings-panel', 'angle-panel']) get(id).hidden = true;
  get('summary').textContent = '';
  table.replaceChildren();
  chart.replaceChildren();
  if (current) delete current.drawings;
  showDrawing('none');
}

function clearImage() {
  version++;
  if (request) {
    request.worker?.terminate();
    request=null;
  }
  discardPixels();
  const previous=current;
  current=null;
  clearResults();
  if (previous?.local) URL.revokeObjectURL(previous.image);
}

function clearTab() {
  clearImage();
  fileInput.value='';
  fileInput.hidden=true;
  picker.value='';
  ready('Select a scan to begin.');
}

function chooseExample() {
  clearImage();
  fileInput.value = '';
  fileInput.hidden = picker.value !== 'upload';
  if (!picker.value) {ready('Select a scan to begin.');return;}
  if (picker.value === 'upload') {
    ready('Choose a de-identified PNG or JPEG cropped to the hip, oriented like the examples (up to 8 MiB).');
    return;
  }
  current = {image: 'cases/'+picker.value+'.png', label: picker.selectedOptions[0].text, width: 256, height: 256};
  renderScan();
  ready('Image ready.');
}

async function prepareUpload() {
  clearImage();
  const entry = version;
  const file = fileInput.files[0];
  if (!file) {ready('Select a PNG or JPEG image.');return;}
  if (file.size > MAX_BYTES) {ready('The image exceeds the 8 MiB limit.');return;}
  ready('Preparing image…');
  try {
    const header = new Uint8Array(await file.slice(0,8).arrayBuffer());
    if (entry !== version) return;
    const png = [137,80,78,71,13,10,26,10].every((n,i) => header[i] === n);
    const jpeg = header[0] === 255 && header[1] === 216 && header[2] === 255;
    if (!png && !jpeg) throw new Error('Choose an image in PNG or JPEG format.');
    previewURL = URL.createObjectURL(file);
    const image = new Image();
    decoding = image;
    image.src = previewURL;
    await image.decode();
    if (entry !== version) return;
    const width=image.naturalWidth, height=image.naturalHeight;
    if (!width || !height || Math.max(width,height)>4096 || width*height>12000000)
      throw new Error('Choose an image up to 4096 pixels per side and 12 megapixels in total.');
    current={image:previewURL, local:true, label:'Selected image', width, height};
    previewURL=null;
    discardPixels();
    renderScan();
    ready('Image ready.');
  } catch (error) {
    if (entry === version) {
      discardPixels();
      fileInput.value='';
      ready(error.name === 'EncodingError' ? 'The browser could not read this image.' : error.message || 'The image could not be prepared.');
    }
  }
}

function validatePrediction(result, input) {
  const finitePair = x => Array.isArray(x) && x.length===2 && x.every(Number.isFinite);
  if (!result || result.width!==input.width || result.height!==input.height ||
      !Array.isArray(result.drawings) || result.drawings.length!==5 ||
      !finitePair(result.interval) || result.interval[0]>result.interval[1] ||
      ![result.center,result.predictedMean,result.predictedSD].every(Number.isFinite) || result.predictedSD<0) return false;
  const ids = new Set();
  let probability = 0;
  for (const drawing of result.drawings) {
    if (!drawing || !Number.isInteger(drawing.id) || drawing.id<1 || drawing.id>5 || ids.has(drawing.id) ||
        !Number.isFinite(drawing.alpha) || drawing.alpha<0 || drawing.alpha>180 ||
        !Number.isFinite(drawing.weight) || drawing.weight<0 || drawing.weight>1 ||
        !Array.isArray(drawing.points) || drawing.points.length!==5 || !drawing.points.every(finitePair)) return false;
    ids.add(drawing.id);
    probability += drawing.weight;
  }
  return Math.abs(probability-1)<0.01;
}

function finish(action, message) {
  if (request !== action) return;
  action.worker?.terminate();
  discardPixels();
  request=null;
  ready(message);
}

function presentPrediction(result) {
  const {drawings,interval,center,predictedMean,predictedSD} = result;
  Object.assign(current,{drawings,interval,center,predictedMean,predictedSD});
  for (const id of ['legend','drawings-panel','angle-panel']) get(id).hidden=false;
  renderTable();
  renderChart();
  showDrawing('1');
  get('summary').textContent='Weighted mean '+degree(predictedMean)+', standard deviation '+degree(predictedSD)+'. Study-calibrated interval '+degree(interval[0])+' to '+degree(interval[1])+' (center '+degree(center)+').';
}

async function runModel() {
  if (!current || request || !supported) return;
  const input=current;
  const action={id:++version, worker:null};
  request=action;
  clearResults();
  ready('Preparing image for local inference…');
  try {
    const source=new Image();
    decoding=source;
    source.src=input.image;
    await source.decode();
    if (request!==action) return;
    liveCanvas=document.createElement('canvas');
    liveCanvas.width=input.width;
    liveCanvas.height=input.height;
    const context=liveCanvas.getContext('2d',{willReadFrequently:true});
    if (!context) throw new Error('This browser could not read the image pixels.');
    context.drawImage(source,0,0);
    const rgba=context.getImageData(0,0,input.width,input.height).data.buffer;
    discardPixels();
    const worker = new Worker('./model-worker.mjs',{type:'module'});
    action.worker=worker;
    worker.onmessage=event=>{
      const reply=event.data;
      if (!reply || request!==action || reply.id!==action.id) return;
      if (reply.type==='progress') {
        ready(typeof reply.message==='string' ? reply.message : 'Running on this device…');
      } else if (reply.type==='error') {
        finish(action,typeof reply.message==='string' ? reply.message : 'The browser could not run the model.');
      } else if (reply.type==='result') {
        if (!validatePrediction(reply.result,input)) {
          finish(action,'The local model returned an incomplete prediction.');
          return;
        }
        presentPrediction(reply.result);
        finish(action,'Prediction completed on this device.');
      }
    };
    worker.onerror=event=>{
      event.preventDefault();
      finish(action,'The CPU model could not start. Check that model files are available and your browser supports WebAssembly.');
    };
    worker.onmessageerror=()=>finish(action,'The browser could not read the model output.');
    ready('Loading the CPU model and running inference on this device…');
    worker.postMessage({type:'predict',id:action.id,width:input.width,height:input.height,rgba},[rgba]);
  } catch (error) {
    finish(action, error.name==='EncodingError' ? 'The browser could not read the selected image.' : error.message || 'Could not run the local model.');
  }
}

picker.addEventListener('change',chooseExample);
fileInput.addEventListener('change',prepareUpload);
runButton.addEventListener('click',runModel);
get('clear').addEventListener('click',clearTab);
document.addEventListener('change',event=>{
  if (event.target.matches('input[name="drawing"]') && current?.drawings) showDrawing(event.target.value);
});
window.addEventListener('pagehide',clearTab);
window.addEventListener('pageshow',event=>{if(event.persisted) clearTab();});
if (typeof ResizeObserver==='function') new ResizeObserver(renderChart).observe(chart);
else window.addEventListener('resize',renderChart);
chooseExample();
