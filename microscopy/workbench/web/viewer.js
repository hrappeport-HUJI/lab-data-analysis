'use strict';
const $=id=>document.getElementById(id);
const labels={divided:'Division observed',unresolved:'Unresolved / tracking endpoint',excluded:'Initial outline excluded',not_grown:'Full-window not-grown'};
const S={token:'',records:[],revision:0,cfg:null,id:null,frame:0,shownFrame:null,shownId:null,playing:false,drafts:new Map(),request:0,abort:null,url:null,viewMeta:null,latest:null,job:null,excluded:{}};
const status=(text,error=false)=>{$('globalStatus').textContent=text;$('globalStatus').className='status'+(error?' error':'');};
async function api(path,body){const h={'X-Review-Token':S.token};if(body!==undefined)h['Content-Type']='application/json';const r=await fetch(path,{method:body===undefined?'GET':'POST',headers:h,body:body===undefined?undefined:JSON.stringify(body)});const x=await r.json();if(!r.ok)throw new Error(x.error||r.statusText);return x;}
const current=()=>S.records.find(r=>r.id===S.id);
const effective=()=>({...current(),...(S.drafts.get(S.id)||{})});
// Frame counts and times are per field: takes and positions differ.
const field=()=>S.cfg.fields[current().position];
const lastFrame=()=>current().frame_count-1;
function clock(seconds){if(seconds==null)return 'time unknown';const minutes=Math.round(seconds/60);return `${Math.floor(minutes/60)}:${(minutes%60).toString().padStart(2,'0')}`;}
function time(frame){return clock(field().times_s[frame]);}
function viewChoice(){const [mode,channel]=$('mode').value.split(':');return {mode,channel:channel||''};}
function paintTimeline(){const n=current().frame_count,bad=S.excluded[current().position]||[];if(!bad.length||n<2){$('frameSlider').style.background='';return;}const stops=bad.map(f=>{const a=(f-.5)/(n-1)*100,b=(f+.5)/(n-1)*100;return `transparent ${a}%,#d9822b ${a}%,#d9822b ${b}%,transparent ${b}%`;});$('frameSlider').style.background=`linear-gradient(to right,${stops.join(',')})`;}
function filtered(){const q=$('search').value.toLowerCase().trim().split(/\s+/).filter(Boolean);const set=(S.sets||[]).find(x=>x.name===$('setFilter').value);return S.records.filter(r=>(!set||set.positions.includes(String(r.position)))&&(!$('conditionFilter').value||r.condition===$('conditionFilter').value)&&(!$('decisionFilter').value||r.decision===$('decisionFilter').value)&&(!$('reviewFilter').value||r.reviewed===($('reviewFilter').value==='reviewed'))&&q.every(v=>/^\d+:\d+$/.test(v)?`${r.position}:${r.founder_id}`===v:`${r.id} ${r.position}:${r.founder_id} position ${r.position} founder ${r.founder_id} ${r.condition}`.toLowerCase().includes(v)));}
function renderList(){const rs=filtered();$('founderCount').textContent=`(${rs.length})`;$('founderList').replaceChildren();for(const r of rs){const b=document.createElement('button');b.className=`founderItem ${r.decision}`+(r.id===S.id?' active':'');b.dataset.id=r.id;const t=document.createElement('strong');t.textContent=`P${r.position} / ${r.founder_id} · ${r.condition}`;const small=document.createElement('small');small.textContent=`${r.reviewed?'✓ ':''}${labels[r.decision]} · f${r.event_frame}${S.drafts.has(r.id)?' · draft':''}`;b.append(t,small);b.onclick=()=>select(r.id);$('founderList').append(b);} $('saveAll').textContent=`Save all drafts${S.drafts.size?' ('+S.drafts.size+')':''}`;}
function editor(){const r=effective();$('founderTitle').textContent=`Position ${r.position} / founder ${r.founder_id}`;const base=Object.entries(r.baseline||{}).map(([k,v])=>`baseline ${k} ${Number(v).toFixed(1)}`).join(' · ')||'baseline fluorescence unavailable';$('founderDetail').textContent=`${r.condition} · ${base} (net ADU/pixel) · ${r.id}${r.excluded_reason?' · excluded: '+r.excluded_reason:''}`;$('decisionBadge').textContent=labels[r.decision];$('decision').value=r.decision;$('lastSingle').value=r.last_single_frame??'';$('firstDivision').value=r.division_frame??'';$('lastValid').value=r.last_valid_frame??'';$('eventFrame').value=r.event_frame??'';$('wholeWindow').checked=!!r.full_window_reviewed;$('confidence').value=r.confidence||'medium';$('reviewer').value=r.reviewer||localStorage.getItem('founder-review-name')||'';$('notes').value=r.note||'';
 $('divisionFields').hidden=r.decision!=='divided';$('wholeWindowLabel').hidden=r.decision!=='not_grown';$('excludeReasonLabel').hidden=r.decision!=='excluded';$('excludeReason').value=r.exclude_reason||'';$('draftState').textContent=S.drafts.has(S.id)?'Unsaved draft - not included in regenerated plots':(r.reviewed?(r.saved_by_viewer?'Reviewed and saved':'Saved earlier by the analysis agent, not by you'):'Original source call - not reviewed');$('draftState').className='draftState'+(S.drafts.has(S.id)?' dirty':'');const o=r.original;$('originalSummary').textContent=`${labels[o.decision]} · call f${o.event_frame} · last tracking f${o.last_valid_frame}${o.division_frame!=null?' · first division f'+o.division_frame:''}`;$('originalNote').textContent=o.note||'';$('eventMarker').style.left=`${r.event_frame/Math.max(1,lastFrame())*100}%`;
 for(const id of ['lastSingle','firstDivision','lastValid','eventFrame','frameSlider','frameNumber'])$(id).max=lastFrame();paintTimeline();
}
function edit(patch){S.drafts.set(S.id,{...(S.drafts.get(S.id)||{}),...patch});editor();renderList();status(`Unsaved drafts: ${S.drafts.size}. Save them before regenerating plots.`);}
function readFields(){const number=id=>$(id).value===''?null:Number($(id).value);return {decision:$('decision').value,last_single_frame:number('lastSingle'),division_frame:number('firstDivision'),last_valid_frame:number('lastValid'),event_frame:number('eventFrame'),full_window_reviewed:$('wholeWindow').checked,confidence:$('confidence').value,reviewer:$('reviewer').value,note:$('notes').value,exclude_reason:$('excludeReason').value};}
function stop(){S.playing=false;$('play').textContent='Play';}
function select(id){stop();S.id=id;const r=effective();S.frame=r.event_frame;const u=new URL(location);u.searchParams.set('founder',id);u.searchParams.set('project',S.cfg.project_id);history.replaceState(null,'',u);$('full').checked=false;$('width').value='auto';editor();renderList();const active=$('founderList').querySelector('.active');if(active)$('founderList').scrollTop=Math.max(0,active.offsetTop-$('founderList').offsetTop-80);loadFrame(S.frame);}
// One request at a time per view: a newer request aborts the older one, and the image,
// caption, frame number and editing target only change together, once pixels arrive.
async function loadFrame(frame){if(!S.id)return;frame=Math.max(0,Math.min(lastFrame(),Number(frame)||0));S.frame=frame;$('frameSlider').value=frame;$('frameNumber').value=frame;$('imageLoading').textContent=`Loading frame ${frame}...`;$('imageLoading').hidden=false;const serial=++S.request;if(S.abort)S.abort.abort();const ctrl=new AbortController();S.abort=ctrl;const r=effective(),id=S.id,view=viewChoice();const params=new URLSearchParams({id,frame:String(frame),mode:view.mode,channel:view.channel,width:$('width').value,gain:$('gain').value,full:$('full').checked?'1':'0',outlines:$('outlines').checked?'1':'0',contrast:$('autoContrast').checked?'auto':'fixed'});
 if(r.review_anchor_x!=null){params.set('anchor_x',r.review_anchor_x);params.set('anchor_y',r.review_anchor_y);params.set('anchor_frame',r.review_anchor_frame);}try{const response=await fetch('/api/frame?'+params,{headers:{'X-Review-Token':S.token},signal:ctrl.signal});if(!response.ok){const e=await response.json();throw new Error(e.error);}const meta=JSON.parse(response.headers.get('X-Frame-Meta'));const blob=await response.blob();if(serial!==S.request)return;const url=URL.createObjectURL(blob);await new Promise((resolve,reject)=>{const im=$('frameImage');im.onload=resolve;im.onerror=reject;im.src=url;});if(serial!==S.request){URL.revokeObjectURL(url);return;}if(S.url)URL.revokeObjectURL(S.url);S.url=url;S.viewMeta=meta;S.shownFrame=frame;S.shownId=id;
 const context=(r.decision==='unresolved'&&frame>r.last_valid_frame)||(frame>(r.tracker_endpoint_frame??r.last_valid_frame)&&!r.reviewed);const parts=[`Frame ${frame} · ${clock(meta.time_s)} elapsed`,`${Math.round(meta.width)} raw-pixel window`];
 parts.push(meta.has_outline?`${meta.outline_count} tracked outline(s) ${$('outlines').checked?'shown':'hidden'}`:'no tracked outline at this frame');
 if(meta.fluorescence_missing)parts.push(`${meta.channel_label} not acquired at this frame`);
 if(!meta.structure_usable)parts.push(`FRAME EXCLUDED${meta.quality_reason?' ('+meta.quality_reason+')':''}: tracking does not use it`);
 if(context)parts.push('CONTEXT ONLY: beyond the saved tracking endpoint');
 $('frameCaption').textContent=parts.join(' · ');$('frameCaption').className='caption'+(context||!meta.structure_usable?' warning':'');
 }catch(e){if(serial===S.request&&e.name!=='AbortError'){status('Image could not be loaded: '+e.message,true);stop();}}finally{if(serial===S.request)$('imageLoading').hidden=true;}}
// "Here" buttons refer to the frame whose pixels are on screen, never a pending request.
function shownFrameOrWarn(){if(S.shownId!==S.id||S.shownFrame!==S.frame||!$('imageLoading').hidden){status(`Wait for frame ${S.frame} to finish loading before marking it.`,true);return null;}return S.shownFrame;}
let slideTimer=null;function slideTo(v){stop();S.frame=Number(v);$('frameNumber').value=v;clearTimeout(slideTimer);slideTimer=setTimeout(()=>loadFrame(v),40);}
async function playLoop(){if(!S.playing)return;const started=performance.now();await loadFrame(S.frame);if(!S.playing)return;if(S.frame>=lastFrame()){stop();return;}const wait=Math.max(0,1000/Number($('speed').value)-(performance.now()-started));setTimeout(()=>{if(S.playing){S.frame++;playLoop();}},wait);}
async function applyReviewResult(id, submitted, result, revert=false){
  S.revision=result.revision;
  const ix=S.records.findIndex(r=>r.id===id);
  if(ix<0 || result.record.id!==id)throw new Error('Review response does not match the founder.');
  S.records[ix]=result.record;
  // Each edit replaces the draft object. Only discard the version sent with this request.
  const unchanged=S.drafts.get(id)===submitted;
  if(unchanged)S.drafts.delete(id);
  $('revisionBadge').textContent='Revision '+S.revision;
  renderList();
  updateResultMessage();
  if(id===S.id && unchanged){
    editor();
    await loadFrame(revert?effective().event_frame:S.frame);
  }
}
async function saveOne(id){
  const submitted=S.drafts.get(id);
  const changes=submitted || (id===S.id?readFields():null);
  if(!changes)return;
  const result=await api('/api/review',{id,changes,expected_revision:S.revision});
  await applyReviewResult(id,submitted,result);
  localStorage.setItem('founder-review-name',changes.reviewer||'');
  status(`Saved ${id}. Review revision ${S.revision}.`);
}
async function revertCurrent(){
  const id=S.id, submitted=S.drafts.get(id);
  try{
    const result=await api('/api/revert',{id,expected_revision:S.revision});
    await applyReviewResult(id,submitted,result,true);
    status('Original call restored; the previous review remains in the history.');
  }catch(e){status(e.message,true);}
}
async function saveCurrent(){try{if(!S.drafts.has(S.id))S.drafts.set(S.id,readFields());await saveOne(S.id);}catch(e){status(e.message+(e.message.includes('revision')?' Reload to retrieve changes saved by another tab.':''),true);}}
function updateResultMessage(){const p=S.latest;$('resultRevision').textContent=p?`Current plots use revision ${p.review_revision}${p.reviewed_only?' (reviewed calls only)':''}${p.condition_grouping_label?' · '+p.condition_grouping_label:''}.${p.review_revision!==S.revision?' Saved decisions have changed; regenerate to update the plots.':''}`:'No generated results yet.';}
function updatePlotScales(){
 const m=S.plotScales;if(!m)return;
 const pi=$('piPlotScale').value,lag=$('lagPlotScale').value,root='/artifacts/'+S.latest.relative_dir+'/';
 for(const [id,file] of [['lagResult',m.lag[lag]],['scatterResult',m.scatter[pi+'_'+lag]],['piResult',m.pi[pi]]])$(id).src=root+file;
 if(m.violins){$('piViolinResult').src=root+m.violins.pi[pi];$('lagViolinResult').src=root+m.violins.lag[lag];}
 const notes=['Display only: measurements, reviews and statistical tests are unchanged. Histogram bins follow the selected scale.'];
 if(pi==='log')notes.push('PI uses symmetric log, linear within ±2 ADU, retaining zero and negative values.');
 if(lag==='log')notes.push('Lag uses log spacing, linear within ±5 minutes.');
 $('plotScaleNote').textContent=notes.join(' ');
 try{localStorage.setItem('founder-plot-scales',JSON.stringify({pi,lag}));}catch(e){}
}
async function showResults(pointer){
 S.latest=pointer;S.plotScales=null;updateResultMessage();$('plotScaleControls').hidden=true;$('plotScaleNote').hidden=true;if(!pointer)return;
 const root='/artifacts/'+pointer.relative_dir+'/',container=$('results');container.replaceChildren();
 const counts=document.createElement('p');counts.textContent='Counts in this result: '+Object.entries(pointer.counts||{}).map(([k,v])=>`${k.replace('_',' ')} ${v}`).join(' · ');container.append(counts);
 for(const plot of pointer.plots||[]){const fig=document.createElement('figure');const im=document.createElement('img');im.src=root+plot.file;im.alt=plot.metric;im.loading='lazy';const cap=document.createElement('figcaption');cap.textContent=plot.metric;fig.append(im,cap);container.append(fig);}
 const links=document.createElement('p');for(const [file,title] of [['founders.csv','Founders'],['founder_metrics.csv','Founder metrics'],['measurements.csv','Measurements'],['summaries.csv','Summaries'],['correlations.csv','Correlations'],['comparisons.csv','Comparisons'],['summary.json','Analysis record']]){const a=document.createElement('a');a.href=root+file;a.textContent=title;a.target='_blank';links.append(a,document.createTextNode(' · '));}container.append(links);
}

async function job(kind){try{if(S.drafts.size){status('Save your drafts first; regeneration uses saved decisions only.',true);return;}const j=await api('/api/jobs',{kind,reviewed_only:$('reviewedOnly').checked,resamples:Number($('analysisSpeed').value)});S.job=j.id;$('regenerate').disabled=true;$('regeneratePDF').disabled=true;pollJob(j.id);}catch(e){status(e.message,true);}}
async function pollJob(id){try{const j=await api('/api/jobs/'+id);$('jobStatus').textContent=`Revision ${j.revision}: ${j.progress||j.status}`;if(j.status==='running'){setTimeout(()=>pollJob(id),800);return;}$('regenerate').disabled=false;$('regeneratePDF').disabled=false;if(j.status==='failed'){status('Regeneration failed: '+j.error,true);return;}if(j.results)await showResults(j.results);if(j.pdf){$('pdfLink').hidden=false;$('pdfLink').href='/artifacts/'+j.pdf.path;}status(`Regeneration complete for revision ${j.revision}.`);}catch(e){$('regenerate').disabled=false;$('regeneratePDF').disabled=false;status(e.message,true);}}
async function download(path,name){try{const r=await fetch(path,{headers:{'X-Review-Token':S.token}});if(!r.ok)throw new Error('Export failed');const url=URL.createObjectURL(await r.blob());const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){status(e.message,true);}}
function wire(){
 try{const saved=JSON.parse(localStorage.getItem('founder-plot-scales')||'{}');if(['linear','log'].includes(saved.pi))$('piPlotScale').value=saved.pi;if(['linear','log'].includes(saved.lag))$('lagPlotScale').value=saved.lag;}catch(e){}
 $('piPlotScale').onchange=updatePlotScales;$('lagPlotScale').onchange=updatePlotScales;
for(const id of ['search','setFilter','conditionFilter','decisionFilter','reviewFilter'])$(id).addEventListener(id==='search'?'input':'change',renderList);
 for(const id of ['mode','width','gain','full','outlines','autoContrast'])$(id).onchange=()=>loadFrame(S.frame);
 $('frameSlider').oninput=e=>slideTo(e.target.value);$('frameNumber').onchange=e=>{stop();loadFrame(e.target.value);};$('backFrame').onclick=()=>{stop();loadFrame(S.frame-1);};$('forwardFrame').onclick=()=>{stop();loadFrame(S.frame+1);};$('play').onclick=()=>{if(S.playing)stop();else{S.playing=true;$('play').textContent='Pause';playLoop();}};
 $('jumpBaseline').onclick=()=>{stop();loadFrame(current().baseline_frame);};$('jumpEvent').onclick=()=>{stop();loadFrame(effective().event_frame);};$('jumpOriginal').onclick=()=>{stop();loadFrame(current().original.event_frame);};$('jumpTracker').onclick=()=>{stop();loadFrame(current().tracker_endpoint_frame??current().last_valid_frame);};$('jumpEnd').onclick=()=>{stop();loadFrame(lastFrame());};
 $('prevFounder').onclick=()=>navigate(-1);$('nextFounder').onclick=()=>navigate(1);
 $('decision').onchange=()=>{const decision=$('decision').value;const patch={decision};if(decision==='divided'){const f=Math.max(current().baseline_frame+1,S.shownFrame??S.frame);patch.division_frame=f;patch.last_single_frame=f-1;patch.event_frame=f;patch.last_valid_frame=Math.max(effective().last_valid_frame||0,f);}if(decision==='excluded')patch.event_frame=current().baseline_frame;if(decision==='not_grown'){patch.last_valid_frame=lastFrame();patch.event_frame=lastFrame();patch.full_window_reviewed=false;}edit(patch);};
 for(const id of ['lastSingle','firstDivision','lastValid','eventFrame','wholeWindow','confidence','reviewer','notes','excludeReason'])$(id).onchange=()=>{const fields=readFields();if(fields.decision==='divided'){fields.event_frame=fields.division_frame;fields.last_valid_frame=Math.max(fields.last_valid_frame||0,fields.division_frame||0);}edit(fields);};
 // Record typing before blur, without moving the caret by re-rendering the editor.
 for(const id of ['notes','reviewer','excludeReason','lastSingle','firstDivision','lastValid','eventFrame']){
   $(id).oninput=()=>{S.drafts.set(S.id,readFields());renderList();};
 }
 $('divisionHere').onclick=()=>{const f=shownFrameOrWarn();if(f==null)return;if(f<=current().baseline_frame){status('Division needs a frame after baseline.',true);return;}edit({decision:'divided',division_frame:f,last_single_frame:f-1,event_frame:f,last_valid_frame:Math.max(effective().last_valid_frame||0,f)});};
 $('lossHere').onclick=()=>{const f=shownFrameOrWarn();if(f==null)return;if(f<=current().baseline_frame){status('Loss needs a frame after baseline.',true);return;}edit({decision:'unresolved',last_valid_frame:f-1,event_frame:f,full_window_reviewed:false});};
 $('saveReview').onclick=saveCurrent;$('saveAll').onclick=async()=>{try{for(const id of [...S.drafts.keys()])await saveOne(id);}catch(e){status(e.message,true);}};
 $('revert').onclick=revertCurrent;
 $('regenerate').onclick=()=>job('plots');$('regeneratePDF').onclick=()=>job('pdf');$('exportJSON').onclick=()=>download('/api/export/json',S.cfg.project_id+'_reviews.json');$('exportCSV').onclick=()=>download('/api/export/csv',S.cfg.project_id+'_reviewed_decisions.csv');
 $('importFile').onchange=async e=>{try{if(S.drafts.size)throw new Error('Save or revert drafts before importing reviews.');const file=e.target.files[0];if(!file)return;const reviews=JSON.parse(await file.text());const x=await api('/api/import',{reviews,expected_revision:S.revision});S.records=x.founders;S.revision=x.revision;$('revisionBadge').textContent='Revision '+S.revision;editor();renderList();status('Review file imported as a new revision.');updateResultMessage();}catch(err){status(err.message,true);}finally{e.target.value='';}};
 $('frameImage').onclick=e=>{if(!S.viewMeta)return;const box=e.target.getBoundingClientRect();const x=S.viewMeta.center[0]+((e.clientX-box.left)/box.width-.5)*S.viewMeta.width;const y=S.viewMeta.center[1]+((e.clientY-box.top)/box.height-.5)*S.viewMeta.width;const width=effective().review_crop_width||Math.min(effective().crop_width||256,512);edit({review_anchor_x:Math.max(1,Math.min(S.cfg.image_width,x)),review_anchor_y:Math.max(1,Math.min(S.cfg.image_height,y)),review_anchor_frame:S.frame,review_crop_width:width});$('full').checked=false;loadFrame(S.frame);};
 document.addEventListener('keydown',e=>{if(['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;if(e.key==='ArrowRight'){e.preventDefault();stop();loadFrame(S.frame+1);}if(e.key==='ArrowLeft'){e.preventDefault();stop();loadFrame(S.frame-1);}if(e.code==='Space'){e.preventDefault();$('play').click();}const k=e.key.toLowerCase();if(e.metaKey||e.ctrlKey||e.altKey)return;if(k==='e')$('jumpEvent').click();if(k==='d')$('divisionHere').click();if(k==='l')$('lossHere').click();if(k==='s'&&!$('saveReview').disabled){e.preventDefault();$('saveReview').click();}if(k==='n')navigate(1);if(k==='p')navigate(-1);});
 window.addEventListener('beforeunload',e=>{if(S.drafts.size){e.preventDefault();e.returnValue='';}});
}
function navigate(step){const rs=filtered(),i=rs.findIndex(r=>r.id===S.id);if(rs.length)select(rs[Math.max(0,Math.min(rs.length-1,i+step))].id);}
function setupViews(){const sel=$('mode');sel.replaceChildren();const add=(value,text)=>{const o=document.createElement('option');o.value=value;o.textContent=text;sel.append(o);};const chans=S.cfg.channels;if(chans.length)add('overlay:'+chans[0].id,'Phase + '+chans[0].label);add('phase','Phase');for(const c of chans)add('fluor:'+c.id,c.label+' only');for(const c of chans.slice(1))add('overlay:'+c.id,'Phase + '+c.label);$('gain').previousSibling.textContent='Fluorescence display';}
function setupReadOnly(){const later='Not available in this version yet.';for(const id of ['regenerate','regeneratePDF','drawOutline','restoreOutline','startSplit']){$(id).disabled=true;$(id).title=later;}$('maskTools').querySelector('summary').textContent='Correct outlines / initial pair (not available yet)';if(!S.cfg.read_only)return;document.body.classList.add('readOnly');const note='Read-only viewer: saving is off.';for(const id of ['saveReview','saveAll','revert']){$(id).disabled=true;$(id).title=note;}$('importFile').disabled=true;$('importFile').parentElement.classList.add('disabled');$('readOnlyBanner').hidden=false;}
// Network mode: the link carries ?key=. Remember it for this address, then take it out of the address bar and history.
function accessKey(){const p=new URLSearchParams(location.search);let key=p.get('key');const slot='review-access-key';if(key){try{localStorage.setItem(slot,key);}catch(e){}p.delete('key');const q=p.toString();history.replaceState(null,'',location.pathname+(q?'?'+q:'')+location.hash);}else{try{key=localStorage.getItem(slot);}catch(e){}}return key;}
async function init(){try{const key=accessKey();const sr=await fetch('/api/session'+(key?'?key='+encodeURIComponent(key):''));const session=await sr.json();if(!sr.ok)throw new Error(session.error||'Not allowed');S.token=session.token;const d=await api('/api/project');S.cfg=d.config;S.records=d.founders;S.revision=d.revision;S.excluded=d.excluded_frames||{};const asked=new URLSearchParams(location.search).get('project');if(asked&&asked!==S.cfg.project_id)throw new Error('This local player is serving a different project. Open the address printed by the correct project launcher.');$('projectTitle').textContent=S.cfg.title;$('projectSubtitle').textContent=`${S.records.length} founders · ${Object.keys(S.cfg.fields).length} fields · run ${S.cfg.run_id} · source images read only`;$('revisionBadge').textContent='Revision '+S.revision;for(const c of [...new Set(S.records.map(r=>r.condition))].sort()){const o=document.createElement('option');o.value=c;o.textContent=c;$('conditionFilter').append(o);}S.sets=d.tagging_sets||[];for(const x of S.sets){const o=document.createElement('option');o.value=x.name;o.textContent=`${x.name} (positions ${x.positions.join(', ')})`;$('setFilter').append(o);}if(S.sets.length){$('setFilter').hidden=false;$('setFilter').value=S.sets[0].name;}setupViews();setupReadOnly();wire();await showResults(d.latest_results);if(d.warnings&&d.warnings.length)status(d.warnings.join(' '),true);const first=new URLSearchParams(location.search).get('founder');const pool=filtered().length?filtered():S.records;select(S.records.some(r=>r.id===first)?first:pool[0].id);if(!d.warnings?.length)status(S.cfg.read_only?'Ready. Read-only viewer: nothing is saved.':'Ready. Keys: arrows step, Space plays, D division here, L loss here, S save, N next founder.');}catch(e){status(e.message+' Start this viewer with python -m microscopy.workbench; it cannot read raw TIFFs when opened as a file.',true);}}
init();
