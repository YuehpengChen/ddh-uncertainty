// Inference for the five-reader study model. Input pixels remain on this device.
const WIDTH = 617;
const HEIGHT = 563;
const DEG = 180 / Math.PI;
const F = Math.fround;
const clip = (x, low, high) => Math.min(high, Math.max(low, x));
const times = (n, fn) => Array.from({length:n}, (_, i) => fn(i));
const dot = (a,b) => a.reduce((s,v,i) => s + v*b[i],0);
const diff = (a,b) => [a[0]-b[0],a[1]-b[1]];
const signWrap = (x,period) => ((x+period/2)%period+period)%period-period/2;
const angle = v => Math.atan2(v[1],v[0])*DEG;
const unit = degrees => [Math.cos(degrees/DEG),Math.sin(degrees/DEG)];
const lines = points => [diff(points[1],points[0]),diff(points[2],points[3])];
const directions = points => lines(points).map(angle);
const alpha = points => { const [base,roof]=lines(points); return Math.atan2(Math.abs(base[0]*roof[1]-base[1]*roof[0]),dot(base,roof))*DEG; };
const addWeighted = (seq,p) => seq.reduce((s,val,i) => s+p[i]*val,0);

// PIL's 8-bit grayscale conversion ignores alpha. Reject transparent input because
// browser canvas decoders can discard the underlying RGB of transparent PNGs.
export function grayscaleFromRgba(rgba,width,height) {
  if(rgba.length!==width*height*4) throw new Error('Invalid decoded image dimensions.');
  const gray=new Uint8Array(width*height);
  for(let i=0;i<gray.length;i++) {
    const j=4*i;
    if(rgba[j+3]!==255) throw new Error('Use an opaque grayscale or RGB ultrasound image.');
    gray[i]=(19595*rgba[j]+38470*rgba[j+1]+7471*rgba[j+2]+32768)>>16;
  }
  return gray;
}

function roundEven(x) {
  const low=Math.floor(x);
  return x-low===.5 ? low + (low%2) : Math.round(x);
}

// Separable, antialiased PIL bilinear filter. Round to uint8 after each axis.
function filterAxis(input,output) {
  const ratio=input/output, support=Math.max(1,ratio), scale=2**22;
  return times(output,i=>{
    const center=(i+.5)*ratio;
    const start=Math.max(0,Math.trunc(center-support+.5));
    const end=Math.min(input,Math.trunc(center+support+.5));
    const ws=times(end-start,j=>Math.max(0,1-Math.abs((start+j+.5-center)/support)));
    const total=ws.reduce((a,b)=>a+b,0);
    return {start,weights:Int32Array.from(ws,w=>Math.floor(.5+w/total*scale))};
  });
}

export function resizeGray(src,iw,ih,ow,oh) {
  let intermediate=src;
  const scale=2**22;
  if(iw!==ow) {
    intermediate=new Uint8Array(ow*ih);
    const kernels=filterAxis(iw,ow);
    for(let y=0;y<ih;y++) for(let x=0;x<ow;x++) {
      const {start,weights}=kernels[x];
      let s=scale/2;
      for(let k=0;k<weights.length;k++) s+=src[y*iw+start+k]*weights[k];
      intermediate[y*ow+x]=clip(Math.floor(s/scale),0,255);
    }
  }
  if(ih===oh) return intermediate;
  const output=new Uint8Array(ow*oh), kernels=filterAxis(ih,oh);
  for(let y=0;y<oh;y++) for(let x=0;x<ow;x++) {
    const {start,weights}=kernels[y];
    let s=scale/2;
    for(let k=0;k<weights.length;k++) s+=intermediate[(start+k)*ow+x]*weights[k];
    output[y*ow+x]=clip(Math.floor(s/scale),0,255);
  }
  return output;
}

export function prepareFrame(gray,width,height) {
  if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1||width*height>32e6||gray.length!==width*height) throw new Error('Invalid grayscale image dimensions.');
  const fit=Math.min(WIDTH/width,HEIGHT/height);
  const w=Math.max(1,roundEven(width*fit)),h=Math.max(1,roundEven(height*fit));
  const left=Math.floor((WIDTH-w)/2), top=Math.floor((HEIGHT-h)/2);
  const pixels=resizeGray(gray,width,height,w,h);
  const frame=new Uint8Array(WIDTH*HEIGHT);
  for(let y=0;y<h;y++) frame.set(pixels.subarray(y*w,(y+1)*w),(top+y)*WIDTH+left);
  const small=Float32Array.from(resizeGray(frame,WIDTH,HEIGHT,176,160),v=>v/255);
  return {frame,small,left,top,w,h};
}

function bilinear(frame,x,y) {
  x=clip(x,0,WIDTH-1); y=clip(y,0,HEIGHT-1);
  const ix=Math.floor(x),iy=Math.floor(y),jx=Math.min(ix+1,WIDTH-1),jy=Math.min(iy+1,HEIGHT-1);
  const u=x-ix,v=y-iy;
  return (1-u)*(1-v)*frame[iy*WIDTH+ix]+u*(1-v)*frame[iy*WIDTH+jx]+(1-u)*v*frame[jy*WIDTH+ix]+u*v*frame[jy*WIDTH+jx];
}

function extents(points) {
  return times(2,i=>[Math.min(...points.map(p=>p[i])),Math.max(...points.map(p=>p[i]))]);
}
const asPoints = (a,offset=0) => times(5,i=>[a[offset+2*i],a[offset+2*i+1]]);

export function patchInputs(frame,priors) {
  const side=64,area=side*side;
  const x=new Float32Array(3*8*area),plog=new Float32Array(3*5*area);
  const lo=new Float32Array(6), span=new Float32Array(6);
  for(let f=0;f<3;f++) {
    const points=asPoints(priors,f*10);
    const bounds=extents(points);
    for(let axis=0;axis<2;axis++) {
      const [min,max]=bounds[axis];
      const lower=F(min-35),upper=F(max+35);
      span[f*2+axis]=Math.max(100,F(upper-lower));
      lo[f*2+axis]=F(F(upper+lower)-span[f*2+axis])*.5;
    }
    const edge=[[points[0],points[1]],[points[3],points[2]]].map(([a,b])=>{const v=diff(b,a);return {a,v,norm:Math.max(1e-8,dot(v,v))};});
    const base=f*8*area;
    let mean=0;
    for(let row=0;row<side;row++) for(let col=0;col<side;col++) {
      const j=row*side+col;
      const sx=F(lo[f*2]+F(F(col/63)*span[f*2]));
      const sy=F(lo[f*2+1]+F(F(row/63)*span[f*2+1]));
      x[base+j]=bilinear(frame,sx,sy); mean+=x[base+j];
      for(let p=0;p<5;p++) {
        const d2=(sx-points[p][0])**2+(sy-points[p][1])**2;
        plog[(f*5+p)*area+j]=-d2/162;
        x[base+(p+1)*area+j]=Math.exp(-d2/128);
      }
      for(let p=0;p<2;p++) {
        const {a,v,norm}=edge[p],dx=sx-a[0],dy=sy-a[1];
        const t=clip((dx*v[0]+dy*v[1])/norm,0,1);
        x[base+(p+6)*area+j]=Math.exp(-((dx-t*v[0])**2+(dy-t*v[1])**2)/50);
      }
    }
    mean=F(mean/area);
    let variance=0;
    for(let j=0;j<area;j++) variance+=(x[base+j]-mean)**2;
    const sd=Math.max(8,Math.sqrt(variance/area));
    for(let j=0;j<area;j++) x[base+j]=(x[base+j]-mean)/sd;
  }
  return {x,plog,lo,span};
}

export function cropInputs(frame,anchor) {
  const side=160, bounds=extents(anchor);
  const origin=Float32Array.from(bounds,([lo,hi])=>F(lo+hi)*.5);
  const half=F(Math.max(...bounds.map(([lo,hi])=>F(hi-lo)))*.5+56);
  const scaled_anchor=Float32Array.from(anchor.flat(),(v,i)=>F(v-origin[i%2])/half);
  const image=new Float32Array(side*side);
  let sum=0;
  for(let j=0;j<side;j++) for(let i=0;i<side;i++) {
    const x=F(origin[0]+F(half*F(-1+i*2/(side-1)))),y=F(origin[1]+F(half*F(-1+j*2/(side-1))));
    const value=x<0||y<0||x>WIDTH-1||y>HEIGHT-1 ? 0 : Math.floor(.5+bilinear(frame,x,y));
    image[j*side+i]=value/255; sum+=image[j*side+i];
  }
  const mean=F(sum/image.length);
  const sd=Math.max(.05,Math.sqrt(image.reduce((s,v)=>s+(v-mean)**2,0)/image.length));
  for(let i=0;i<image.length;i++) image[i]=clip((image[i]-mean)/sd,-5,5);
  return {image,scaled_anchor,origin,span:new Float32Array([half])};
}

function centerDescriptors(anchor,codebook) {
  const reference=directions(anchor);
  const t=unit(reference[0]), sign=signWrap(reference[1]-reference[0],360)<0 ? -1:1;
  const n=[-t[1]*sign,t[0]*sign];
  const centers=[anchor[0],anchor[3]].flatMap((point,j)=>{
    const dir=unit(reference[j]),length=dot(diff(anchor[4],point),dir);
    return [(point[0]+length*dir[0])/WIDTH,(point[1]+length*dir[1])/HEIGHT];
  });
  const referenceGeom=[...centers,...reference.flatMap(unit)];
  const descriptors=new Float32Array(64*12),alphas=[];
  for(const geom of codebook.g) {
    const poses=anchor.map((point,i)=>point.map((v,k)=>v+geom[i][0]*t[k]+geom[i][1]*n[k]));
    const d=directions(poses), chirality=signWrap(d[1]-d[0],360)<0 ? -1:1;
    for(const m of codebook.m) {
      const pair=d.map((v,j)=>signWrap(v+chirality*m[j],360));
      descriptors.set([...referenceGeom,...pair.flatMap((v,j)=>unit(v-reference[j]))],12*alphas.length);
      alphas.push(Math.abs(signWrap(pair[1]-pair[0],360)));
    }
  }
  return {descriptors,alphas};
}

function rotationContext(poses,p,origAlpha,contrast) {
  const ds=poses.map(directions),ref=ds[0];
  const basis=ds.map(d=>{const [a,b]=d.map((v,j)=>signWrap(v-ref[j],180));return [.5*(a+b),b-a];});
  const means=times(2,k=>addWeighted(basis.map(b=>b[k]),p));
  const axes=basis.map(row=>row.map((v,j)=>v-means[j]));
  const logSD=times(2,k=>Math.log(Math.sqrt(addWeighted(axes.map(row=>row[k]**2),p)+.01)));
  return {axes,context:[...logSD,...contrast,addWeighted(origAlpha,p)/15]};
}

function applyRotation(raw,refined,p,contrast,rotation) {
  const originalAlpha=raw.map(alpha);
  const {context,axes}=rotationContext(refined,p,originalAlpha,contrast);
  const z=[1,...context.map((v,j)=>clip((v-rotation.loc[j])/rotation.scale[j],-2,2))];
  const gains=rotation.matrix.map(row=>row.map(coef=>dot(coef,z)));
  const limits=[5,9];
  const shifts=axes.map(row=>gains.map((coef,j)=>limits[j]*Math.tanh(dot(coef,row)/limits[j])));
  const means=times(2,j=>addWeighted(shifts.map(row=>row[j]),p));
  const final=refined.map((pose,i)=>{
    const [c,d]=shifts[i].map((v,k)=>rotation.strength*(v-means[k]));
    const result=pose.map(row=>row.slice());
    [[0,1,c-d*.5],[3,2,c+d*.5]].forEach(([lo,hi,degrees])=>{
      const [u,v]=diff(pose[hi],pose[lo]).map(h=>h*.5);
      const [cos,sin]=unit(degrees), edge=[u*cos-v*sin,u*sin+v*cos];
      for(let j=0;j<2;j++) {
        const middle=.5*(pose[hi][j]+pose[lo][j]);
        result[lo][j]=middle-edge[j]; result[hi][j]=middle+edge[j];
      }
    });
    return result;
  });
  return {final,rawContext:rotationContext(raw,p,originalAlpha,contrast).context};
}

function calibratedBounds(final,p,mu,raw,rawContext,interval) {
  const angles=final.map(alpha), mean=addWeighted(angles,p);
  const sd=Math.sqrt(Math.max(.25,addWeighted(angles.map(a=>(a-mean)**2),p)));
  const mass=addWeighted(raw.map(s=>Number(alpha(s)<60)),p);
  const v=[Math.log(sd),mu,...rawContext.slice(0,2),mass,...rawContext.slice(2,4)];
  const w=interval.width_model;
  const z=v.map((val,i)=>clip((val-w.center[i])/w.scale[i],-2,2));
  const gain=Math.log(1.6)*Math.tanh(dot(z,w.coef));
  const width=Math.max(.5,sd*Math.exp(w.strength*(gain-w.mean_gain)));
  const upper=clip(mu+width*(interval.shape[1]+interval.upper),1e-6,180);
  return [clip(mu+width*(interval.shape[0]+interval.lower),0,upper-1e-6),upper];
}

async function evaluate(ort,session,spec) {
  const tensors=Object.fromEntries(Object.entries(spec).map(([key,[values,dims]])=>[key,new ort.Tensor('float32',values,dims)]));
  let output;
  try {
    output=await session.run(tensors);
    return Object.fromEntries(Object.entries(output).map(([key,tensor])=>[key,tensor.data.slice()]));
  } finally {
    for(const tensor of Object.values(tensors)) tensor.dispose?.();
    for(const tensor of Object.values(output??{})) tensor.dispose?.();
  }
}

export async function predictGraf(ort,sessions,constants,{gray,width,height}) {
  const normalized=prepareFrame(gray,width,height);
  const {frame,small,left,top,w,h}=normalized;
  const primary=await evaluate(ort,sessions.locators,{small:[small,[1,1,160,176]]});
  const patch=patchInputs(frame,primary.priors);
  const corrected=await evaluate(ort,sessions.patches,{
    x:[patch.x,[3,8,64,64]],plog:[patch.plog,[3,5,64,64]],lo:[patch.lo,[3,2]],span:[patch.span,[3,2]],
  });
  const anchor=asPoints(corrected.anchor), crop=cropInputs(frame,anchor);
  const evidence=await evaluate(ort,sessions.drawings,{
    image:[crop.image,[1,1,160,160]],scaled_anchor:[crop.scaled_anchor,[1,5,2]],origin:[crop.origin,[1,2]],span:[crop.span,[1]],
  });
  const {descriptors,alphas}=centerDescriptors(anchor,constants);
  const center=await evaluate(ort,sessions.center,{descriptors:[descriptors,[1,64,12]]});
  const centerProb=Array.from(center.probabilities);
  const mu=dot(centerProb,alphas)/centerProb.reduce((a,b)=>a+b,0);
  const raw=times(5,i=>asPoints(evidence.native,10*i)), refined=times(5,i=>asPoints(evidence.refined,10*i));
  const weightSum=evidence.weights.reduce((a,b)=>a+b,0),p=Array.from(evidence.weights,w=>w/weightSum);
  const {final,rawContext}=applyRotation(raw,refined,p,evidence.contrast,constants.rotation);
  const interval=calibratedBounds(final,p,mu,raw,rawContext,constants.interval);
  const poses=final.map(pose=>pose.map(([x,y])=>[(x-left+.5)*width/w-.5,(y-top+.5)*height/h-.5]));
  const angles=poses.map(alpha),mean=dot(angles,p),sd=Math.sqrt(addWeighted(angles.map(a=>(a-mean)**2),p));
  const drawings=poses.map((points,i)=>({id:i+1,points,alpha:angles[i],weight:p[i]}));
  if(![mu,mean,sd,...interval,...angles,...p,...poses.flat(2)].every(Number.isFinite)) throw new Error('Model produced a non-finite measurement.');
  return {width,height,viewBox:[0,0,width,height],center:mu,interval,predictedMean:mean,predictedSD:sd,drawings};
}
