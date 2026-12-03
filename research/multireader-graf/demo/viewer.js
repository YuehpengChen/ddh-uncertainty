'use strict';

const cases = window.grafExamples.cases;
const get = id => document.getElementById(id);
const picker = get('example');
const table = get('drawings');
const scan = get('scan');
const chart = get('angles');
const degree = value => value.toFixed(2) + '°';
let current = cases.find(example => example.id === 'threshold') || cases[0];
let selection = '1';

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
  scan.setAttribute('viewBox', current.viewBox.join(' '));
  scan.setAttribute('aria-label', current.label + ', ' + (selection === 'all' ? 'all five drawings' : 'drawing ' + selection));
  scan.append(svg('image', {href: current.image, width: current.width, height: current.height}));
  for (const drawing of current.drawings) {
    if (selection !== 'all' && String(drawing.id) !== selection) continue;
    const layer = svg('g', {'data-drawing': drawing.id});
    const points = drawing.points;
    const single = selection !== 'all';
    const weight = single ? 0.65 : 0.42;
    for (const [i, j, dash] of [[0, 1, ''], [3, 2, '3 1.6'], [3, 4, '0.7 1.5']]) {
      const [x1,y1] = points[i], [x2,y2] = points[j];
      const geometry = {x1,y1,x2,y2,'stroke-linecap':'round'};
      layer.append(svg('line', {...geometry,stroke:'#151515','stroke-width':weight + 0.8,opacity:0.8}));
      const ink = svg('line', {...geometry,stroke:'white','stroke-width':weight});
      if (dash) ink.setAttribute('stroke-dasharray',dash);
      layer.append(ink);
    }
    for (const [i,[x,y]] of points.entries()) {
      layer.append(svg('circle', {cx:x,cy:y,r:single?0.95:0.58,fill:'white',stroke:'#141414','stroke-width':0.44}));
      if (!single) continue;
      const offsets = [[-2,0],[2.4,1.0],[2,-1.6],[-1.3,4.8],[-2.4,-1.4]];
      const [dx,dy] = offsets[i];
      layer.append(svg('text',{x:x+dx,y:y+dy,'text-anchor':dx<0?'end':'start',fill:'white',stroke:'#111','stroke-width':0.8,
        'paint-order':'stroke','stroke-linejoin':'round','font-family':'Arial, sans-serif','font-size':3.8}, 'P'+(i+1)));
    }
    scan.append(layer);
  }
}

const values = cases.flatMap(c => [...c.interval, c.center, ...c.readers.map(r => r.alpha), ...c.drawings.map(d => d.alpha), 60]);
const axisMin = 5*Math.floor((Math.min(...values)-1)/5);
const axisMax = 5*Math.ceil((Math.max(...values)+1)/5);

function renderChart() {
  const width = chart.clientWidth;
  if (!width) return;
  const left = width < 480 ? 88 : 116;
  const right = width - 18;
  const x = angle => left + (right-left)*(angle-axisMin)/(axisMax-axisMin);
  const mid = [41,82,121];
  chart.replaceChildren();
  chart.setAttribute('viewBox', '0 0 '+width+' 154');
  chart.setAttribute('height',154);
  for (let angle=axisMin; angle<=axisMax; angle+=5) {
    const position = x(angle);
    chart.append(svg('line',{x1:position,x2:position,y1:20,y2:133,stroke:angle===60?'#555':'#e7e7e7','stroke-dasharray':angle===60?'3 3':''}));
    chart.append(svg('text',{x:position,y:151,'text-anchor':'middle',fill:'#444'},angle+'°'));
  }
  chart.append(svg('text',{x:x(60),y:14,'text-anchor':'middle',fill:'#444'},'60°'));
  for (const [i,name] of ['Readers A–E','Drawings 1–5','Interval'].entries()) {
    chart.append(svg('text',{x:0,y:mid[i]+4,fill:'#333'},name));
  }
  // A fixed vertical offset distinguishes coincident angles; only x encodes the magnitude.
  for (const [i,reader] of current.readers.entries()) {
    const mark=svg('circle',{cx:x(reader.alpha),cy:mid[0]+(i-2)*5,r:3.6,fill:'#666'});
    mark.append(svg('title',{},'Reader '+reader.id+': '+degree(reader.alpha)));
    chart.append(mark);
  }
  for (const [i,drawing] of current.drawings.entries()) {
    const position=x(drawing.alpha), height=mid[1]+(i-2)*5;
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
  chart.append(svg('line',{x1:lower,x2:upper,y1:mid[2],y2:mid[2],stroke:'#222','stroke-width':2.3}));
  for (const point of [lower,upper]) chart.append(svg('line',{x1:point,x2:point,y1:mid[2]-5,y2:mid[2]+5,stroke:'#222','stroke-width':2}));
  const center=svg('circle',{cx:x(current.center),cy:mid[2],r:3.8,fill:'#222'});
  center.append(svg('title',{},'Interval center: '+degree(current.center)));
  chart.append(center);
}

function showCase() {
  renderTable();
  renderChart();
  showDrawing('1');
  get('summary').textContent='Five simulated readers: mean '+degree(current.readerMean)+', standard deviation '+degree(current.readerSD)+
    '. Model drawings: weighted standard deviation '+degree(current.predictedSD)+'. Calibrated interval: '+degree(current.interval[0])+' to '+degree(current.interval[1])+' (center '+degree(current.center)+').';
}
for (const example of cases) picker.add(new Option(example.label,example.id));
picker.value=current.id;
picker.addEventListener('change',()=>{current=cases.find(example=>example.id===picker.value);showCase();});
document.addEventListener('change',event=>{if(event.target.matches('input[name="drawing"]')) showDrawing(event.target.value);});
new ResizeObserver(renderChart).observe(chart);
showCase();
