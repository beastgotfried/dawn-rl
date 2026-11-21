/* Read-only rendering of actual, versioned model snapshots. No training API. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const els = Object.fromEntries([...document.querySelectorAll('[id]')].map(el => [el.id, el]));
  const state = { snapshot: null, connected: false, selectedId: null, kind: 'activation', graphMode: 'overview',
    graph: {nodes: [], edges: []}, transform: {x: 0, y: 0, scale: 1}, graphSize: {w: 1, h: 1},
    tensorKey: null, tensor: null, offset: 0, channel: 0, unit: 0, tensorRequest: 0,
    tensorAbort: null, tensorColumns: 1, tensorRows: 1, graphPointer: null, pollBusy: false,
    metric: '', fetchAt: null, lastError: null, pageSize: 1024,
    connections: null, connectionOffset: 0, connectionSelected: 0, connectionRequest: 0,
    connectionAbort: null, connectionDots: [], connectionPageSize: 128 };
  const colors = {scene: '#8ed6b6', fuel: '#d5bd82', rpm: '#8cb9d5', shared: '#c9d4d0', edge: '#456054', residual: '#aa9063'};
  const fmt = n => Number.isFinite(n) ? new Intl.NumberFormat('en-US').format(n) : '—';
  const numeric = v => typeof v === 'number' && Number.isFinite(v);
  const valueText = (n, precision = 5) => !numeric(n) ? '—' : n === 0 ? '0' : Math.abs(n) < .0001 || Math.abs(n) >= 100000 ? n.toExponential(3) : Number(n.toPrecision(precision)).toString();
  const shapeText = s => Array.isArray(s) ? s.join(' × ') : '—';
  const text = (id, value) => { if (els[id]) els[id].textContent = value; };
  const human = s => String(s || '').replaceAll('_', ' ').replaceAll('.', ' / ');
  const nodeById = id => state.snapshot?.graph?.nodes?.find(n => n.id === id);
  const nodeColor = node => colors[branchKey(node.branch || node.id)] || colors.shared;
  function branchKey(value) {
    const key = String(value).toLowerCase();
    if (key.includes('fuel')) return 'fuel';
    if (key.includes('rpm')) return 'rpm';
    if (key.includes('scene') || key.includes('screen') || key.startsWith('encoder') || key.startsWith('embedding')) return 'scene';
    return 'shared';
  }
  function announce(message) { els.announcer.textContent = message; }
  function notice(message) { els.notice.textContent = message || ''; els.notice.hidden = !message; }
  function boundedInteger(value, min, max) {
    const parsed = Number(value);
    return Math.max(min, Math.min(max, Number.isFinite(parsed) ? Math.trunc(parsed) : min));
  }
  async function getJSON(url, signal) {
    const response = await fetch(url, {cache: 'no-store', signal});
    if (!response.ok) {
      const error = new Error(`Observer returned HTTP ${response.status}`);
      error.status = response.status;
      throw error;
    }
    return response.json();
  }
  function validateSnapshot(s) {
    if (!s || s.schema_version !== 1 || typeof s.snapshot_id !== 'string' || !Array.isArray(s.graph?.nodes) || !Array.isArray(s.graph?.edges) || !s.tensors || !s.model) {
      throw new Error('The observer supplied an unsupported snapshot. Last valid data is retained.');
    }
    const ids = new Set(s.graph.nodes.map(n => n.id));
    if (ids.size !== s.graph.nodes.length || s.graph.nodes.some(n => typeof n.id !== 'string') || s.graph.edges.some(e => !ids.has(e.source) || !ids.has(e.target))) {
      throw new Error('The snapshot graph is inconsistent. Last valid data is retained.');
    }
  }
  async function poll() {
    if (state.pollBusy) return;
    state.pollBusy = true;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 6000);
    try {
      const data = await getJSON('/api/state', controller.signal);
      state.connected = true;
      state.fetchAt = Date.now();
      state.lastError = null;
      if (data.status === 'waiting') {
        if (!state.snapshot) {
          notice(null);
          text('runDescription', data.message || 'Waiting for model telemetry. This page never starts training.');
        } else {
          notice('The producer has no current snapshot. The last received data remains visible.');
          state.lastError = 'Waiting for producer';
        }
      } else {
        validateSnapshot(data);
        if (data.snapshot_id !== state.snapshot?.snapshot_id) renderSnapshot(data);
        notice(null);
      }
    } catch (error) {
      state.connected = false;
      state.lastError = error.name === 'AbortError' ? 'Observer request timed out' : error.message;
      notice(`${state.lastError}. ${state.snapshot ? 'Showing the last valid snapshot; values are not live.' : 'Waiting for the local observer.'}`);
    } finally {
      clearTimeout(timer);
      state.pollBusy = false;
      renderStatus();
      setTimeout(poll, 1000);
    }
  }
  function ageLabel(seconds) {
    if (!Number.isFinite(seconds)) return 'unknown age';
    if (seconds < 0) return 'timestamp ahead of browser clock';
    if (seconds < 60) return `${Math.floor(seconds)}s old`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s old`;
    return `${Math.floor(seconds / 3600)}h ${Math.floor(seconds / 60) % 60}m old`;
  }
  function renderStatus() {
    const s = state.snapshot;
    const age = s ? (Date.now() - Date.parse(s.created_at_utc)) / 1000 : null;
    let label = 'WAITING FOR DATA', style = 'waiting';
    if (!state.connected && state.lastError) { label = 'DISCONNECTED'; style = 'error'; }
    else if (s) {
      if (s.mode === 'offline') { label = 'OFFLINE SNAPSHOT'; style = 'offline'; }
      else if (state.lastError || !Number.isFinite(age) || age > 10 || age < -2) { label = 'STALE SNAPSHOT'; style = 'stale'; }
      else { label = s.mode === 'training' ? 'TRAINING TELEMETRY' : 'EVALUATION TELEMETRY'; style = 'live'; }
    }
    text('statusBadge', label); els.statusBadge.className = `status-badge ${style}`;
    text('connectionDetail', `${state.connected ? 'Observer connected' : 'Observer unavailable'}${s ? ` · ${ageLabel(age)}` : ''}`);
    text('lastFetch', state.fetchAt ? `Last observer response ${new Date(state.fetchAt).toLocaleTimeString()}` : 'No snapshot received');
  }
  function renderSnapshot(snapshot) {
    state.snapshot = snapshot;
    text('runDescription', snapshot.sample?.description || 'Actual model tensors captured from one representative observation.');
    text('parameterCount', fmt(snapshot.model.parameter_count));
    text('activationCount', fmt(snapshot.model.activation_value_count));
    text('operationCount', fmt(snapshot.graph.nodes.length));
    text('policyVersion', fmt(snapshot.metrics?.policy_version));
    text('updateCount', fmt(snapshot.metrics?.total_optimizer_steps ?? snapshot.metrics?.optimizer_steps));
    text('weightsStatus', snapshot.sample?.weights_status || 'Unspecified');
    text('layerTotal', snapshot.graph.nodes.length);
    buildGraph(!state.selectedId);
    renderLayers(); renderInputs(); renderPolicy(); renderRecord(); renderMetrics();
    els.graphEmpty.hidden = snapshot.graph.nodes.length > 0;
    if (!nodeById(state.selectedId)) {
      const preferred = snapshot.graph.nodes.find(n => /policy_head/.test(n.id)) || snapshot.graph.nodes.find(n => /mlp/.test(n.id)) || snapshot.graph.nodes[0];
      state.selectedId = preferred?.id || null;
    }
    if (state.selectedId) selectNode(state.selectedId, false, true);
    renderStatus();
  }
  function graphLabel(group, members) {
    const compact = {'scene-input':'Scene input','scene-stage-0':'CNN stage 1','scene-stage-1':'CNN stage 2','scene-stage-2':'CNN stage 3','scene-projection':'Visual features','fuel-input':'Fuel input','fuel-encoder':'Fuel CNN','rpm-input':'RPM input','rpm-encoder':'RPM CNN','fusion':'Fuse features','decision':'Shared MLP','actor':'Action head','value':'Value head'};
    if (state.graphMode === 'overview' && compact[group]) return compact[group];
    if (members.length === 1) return members[0].label || members[0].id;
    return human(group).replace(/stage\s*(\d+)/i, (_, n) => `stage ${Number(n) + 1}`);
  }
  function buildGraph(refit = false) {
    const source = state.snapshot?.graph;
    if (!source) return;
    const groups = new Map(), membership = new Map();
    source.nodes.forEach((node, index) => {
      const id = state.graphMode === 'overview' ? String(node.group || node.id) : node.id;
      if (!groups.has(id)) groups.set(id, {id, members: [], index});
      groups.get(id).members.push(node); membership.set(node.id, id);
    });
    const nodes = [...groups.values()].map(group => {
      const last = group.members[group.members.length - 1];
      return {...group, label: graphLabel(group.id, group.members), branch: last.branch || last.id,
        op: group.members.length > 1 ? `${group.members.length} operations` : last.op,
        shape: last.shape, representative: last.id,
        parameter_count: group.members.reduce((sum, n) => sum + (n.parameter_count || 0), 0),
        activation_count: group.members.reduce((sum, n) => sum + (n.activation_count || 0), 0)};
    });
    const edges = [], seen = new Set();
    source.edges.forEach(edge => {
      const a = membership.get(edge.source), b = membership.get(edge.target);
      if (!a || !b || a === b) return;
      const key = `${a}\u0000${b}\u0000${edge.kind}`;
      if (!seen.has(key)) { edges.push({source:a, target:b, kind:edge.kind}); seen.add(key); }
    });
    const lookup = new Map(nodes.map(n => [n.id, n]));
    const indegrees = new Map(nodes.map(n => [n.id, 0])), levels = new Map(nodes.map(n => [n.id, 0]));
    const outgoing = new Map(nodes.map(n => [n.id, []]));
    edges.forEach(e => { indegrees.set(e.target, indegrees.get(e.target) + 1); outgoing.get(e.source).push(e.target); });
    const queue = nodes.filter(n => indegrees.get(n.id) === 0).map(n => n.id);
    let visited = 0;
    while (queue.length) {
      const id = queue.shift(); visited++;
      for (const target of outgoing.get(id)) {
        levels.set(target, Math.max(levels.get(target), levels.get(id) + 1));
        indegrees.set(target, indegrees.get(target) - 1);
        if (indegrees.get(target) === 0) queue.push(target);
      }
    }
    // A grouping that forms a cycle is expanded automatically. No edge is hidden.
    if (visited !== nodes.length && state.graphMode === 'overview') {
      state.graphMode = 'operations'; updateGraphModeButtons(); buildGraph(true); return;
    }
    const lanes = {scene: 0, fuel: 1, rpm: 2, shared: 1};
    const occupied = new Map();
    nodes.forEach(node => {
      const level = levels.get(node.id) || 0;
      let lane = lanes[branchKey(node.branch)] ?? 1;
      const used = occupied.get(level) || new Set();
      while (used.has(lane)) lane++;
      used.add(lane); occupied.set(level, used);
      node.x = 34 + level * 192; node.y = 34 + lane * 128; node.w = 154; node.h = 80;
    });
    state.graph = {nodes, edges, lookup, membership,
      width: Math.max(300, ...nodes.map(n => n.x + n.w + 34)), height: Math.max(260, ...nodes.map(n => n.y + n.h + 34))};
    text('graphDescription', state.graphMode === 'overview' ? `${source.nodes.length} operations in ${nodes.length} groups · select a group to inspect its output` : `${nodes.length} operations · all data and residual edges`);
    if (refit) fitGraph(); else drawGraph();
  }
  function canvasContext(canvas, width, height) {
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(width)), h = Math.max(1, Math.round(height));
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, w, h);
    return ctx;
  }
  function fitGraph() {
    const bounds = els.graphViewport.getBoundingClientRect();
    state.graphSize = {w: bounds.width, h: bounds.height};
    const scale = Math.min(1.3, Math.max(.08, Math.min((bounds.width - 28) / (state.graph.width || 300), (bounds.height - 64) / (state.graph.height || 260))));
    state.transform = {scale, x: (bounds.width - (state.graph.width || 300) * scale) / 2, y: (bounds.height - 30 - (state.graph.height || 260) * scale) / 2};
    drawGraph();
  }
  function zoomGraph(factor, cx = state.graphSize.w / 2, cy = state.graphSize.h / 2) {
    const t = state.transform, next = Math.max(.06, Math.min(4, t.scale * factor));
    t.x = cx - (cx - t.x) * next / t.scale; t.y = cy - (cy - t.y) * next / t.scale; t.scale = next;
    drawGraph();
  }
  function roundedRect(ctx, x, y, w, h, radius = 5) {
    ctx.beginPath(); ctx.roundRect(x, y, w, h, radius);
  }
  function fitText(ctx, str, width) {
    let value = String(str || '');
    if (ctx.measureText(value).width <= width) return value;
    while (value.length && ctx.measureText(value + '…').width > width) value = value.slice(0, -1);
    return value + '…';
  }
  function drawGraph() {
    const bounds = els.graphViewport.getBoundingClientRect();
    state.graphSize = {w: bounds.width, h: bounds.height};
    const ctx = canvasContext(els.graphCanvas, bounds.width, bounds.height);
    const t = state.transform;
    text('zoomLevel', `${Math.round(t.scale * 100)}%`);
    ctx.fillStyle = '#24372f';
    const spacing = 24 * Math.max(.5, t.scale);
    for (let x = ((t.x % spacing) + spacing) % spacing; x < bounds.width; x += spacing) {
      for (let y = ((t.y % spacing) + spacing) % spacing; y < bounds.height; y += spacing) ctx.fillRect(x, y, .8, .8);
    }
    ctx.save(); ctx.translate(t.x, t.y); ctx.scale(t.scale, t.scale);
    const selectedGroup = state.graph.membership?.get(state.selectedId);
    state.graph.edges.forEach(edge => {
      const a = state.graph.lookup?.get(edge.source), b = state.graph.lookup?.get(edge.target);
      if (!a || !b) return;
      const active = edge.source === selectedGroup || edge.target === selectedGroup;
      const x1 = a.x + a.w, y1 = a.y + a.h / 2, x2 = b.x, y2 = b.y + b.h / 2;
      const bend = Math.max(18, (x2 - x1) * .48);
      ctx.strokeStyle = edge.kind === 'residual' ? colors.residual : active ? '#9ce2c3' : '#3e574d';
      ctx.globalAlpha = active ? .95 : .65; ctx.lineWidth = active ? 1.7 : 1.1;
      ctx.setLineDash(edge.kind === 'residual' ? [5,4] : []);
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.bezierCurveTo(x1+bend,y1,x2-bend,y2,x2-6,y2); ctx.stroke();
      ctx.setLineDash([]); ctx.beginPath(); ctx.moveTo(x2-11,y2-3); ctx.lineTo(x2-6,y2); ctx.lineTo(x2-11,y2+3); ctx.stroke(); ctx.globalAlpha=1;
    });
    state.graph.nodes.forEach(node => {
      const selected = node.id === selectedGroup, color = nodeColor(node);
      roundedRect(ctx,node.x,node.y,node.w,node.h);
      ctx.fillStyle = selected ? '#23372f' : '#172120'; ctx.fill(); ctx.strokeStyle = selected ? '#b2ebcf' : '#3a4c45'; ctx.lineWidth = selected ? 1.7 : 1; ctx.stroke();
      ctx.fillStyle=color; ctx.fillRect(node.x,node.y+12,2,node.h-24);
      const overview = state.graphMode === 'overview';
      const titleSize = overview ? Math.max(11,10/t.scale) : 11;
      const detailSize = overview ? Math.max(9,9/t.scale) : 9;
      ctx.font=`${titleSize}px ui-monospace, SFMono-Regular, monospace`; ctx.fillStyle='#e0eae4';
      ctx.fillText(fitText(ctx,node.label,node.w-20),node.x+10,node.y+23);
      ctx.font=`${detailSize}px ui-monospace, SFMono-Regular, monospace`; ctx.fillStyle='#8caaa0';
      const operation = overview && node.members.length>1 ? `${node.members.length} ops` : node.op;
      ctx.fillText(fitText(ctx,operation,node.w-20),node.x+10,node.y+42);
      const shape = overview && node.shape?.[0]===1 && node.shape.length>1 ? node.shape.slice(1).join('×') : shapeText(node.shape);
      ctx.fillStyle='#afc3b9'; ctx.fillText(fitText(ctx,shape,node.w-20),node.x+10,node.y+63);
      if (selected) {ctx.fillStyle='#b2ebcf';ctx.beginPath();ctx.arc(node.x+node.w-10,node.y+node.h-10,2.2,0,Math.PI*2);ctx.fill();}
    });
    ctx.restore();
  }
  function graphHit(event) {
    const rect = els.graphCanvas.getBoundingClientRect(), t = state.transform;
    const x = (event.clientX-rect.left-t.x)/t.scale, y = (event.clientY-rect.top-t.y)/t.scale;
    return [...state.graph.nodes].reverse().find(n => x>=n.x&&x<=n.x+n.w&&y>=n.y&&y<=n.y+n.h);
  }
  function focusNode(id) {
    const group = state.graph.lookup?.get(state.graph.membership?.get(id));
    if (!group) return;
    const scale = Math.max(.85,state.transform.scale);
    state.transform = {scale, x:state.graphSize.w/2-(group.x+group.w/2)*scale, y:state.graphSize.h/2-(group.y+group.h/2)*scale};
    drawGraph();
  }
  function updateGraphModeButtons() {
    els.overviewView.setAttribute('aria-pressed',String(state.graphMode==='overview'));
    els.operationsView.setAttribute('aria-pressed',String(state.graphMode==='operations'));
  }
  function renderLayers() {
    const search = els.layerSearch.value.trim().toLowerCase();
    const nodes=(state.snapshot?.graph?.nodes||[]).filter(n=>`${n.id} ${n.label} ${n.op} ${n.branch}`.toLowerCase().includes(search));
    els.layerList.replaceChildren();
    for (const node of nodes) {
      const row=document.createElement('button');row.type='button';row.className='layer-row';row.setAttribute('aria-pressed',String(node.id===state.selectedId));
      const name=document.createElement('span');name.className='layer-name';name.textContent=node.label||node.id;
      const detail=document.createElement('span');detail.className='layer-detail';detail.textContent=`${node.op} · ${shapeText(node.shape)}`;
      row.append(name,detail);row.addEventListener('click',()=>{selectNode(node.id,true);toggleLayers(false);});els.layerList.append(row);
    }
    els.layerEmpty.hidden=nodes.length>0;
  }
  function toggleLayers(open) {els.layerDrawer.hidden=!open;els.layerToggle.setAttribute('aria-expanded',String(open));if(open)els.layerSearch.focus();}
  function selectNode(id, focus=false, preserve=false, unit=null) {
    const node=nodeById(id);if(!node)return;
    const changed=id!==state.selectedId;state.selectedId=id;
    if(!preserve||changed){state.channel=0;state.offset=0;state.unit=0;state.connectionOffset=0;}
    if(unit!==null){state.kind='activation';els.tensorKind.value='activation';state.unit=unit;const key=node.tensors?.activation,meta=state.snapshot?.tensors?.[key];if(meta){const layout=tensorLayout(meta);if(layout.spatial)state.channel=Math.floor(unit/layout.plane);else state.offset=Math.floor(unit/state.pageSize)*state.pageSize;}}
    els.inspectorEmpty.hidden=true;els.inspectorContent.hidden=false;
    text('inspectorTitle',node.label||node.id);text('selectedId',node.id);text('selectedBranch',node.branch||'shared');
    text('selectedOp',node.op||'Operation');text('selectedParams',`${fmt(node.parameter_count||0)} parameters`);
    els.selectedBranch.style.color=nodeColor(node);
    renderLayers();drawGraph();if(focus)focusNode(id);
    loadTensor();
  }
  function tensorLayout(meta) {
    const shape=meta.shape||[];
    const isSpatial=state.kind==='activation'&&shape.length>=3;
    if(isSpatial){const rows=shape[shape.length-2],cols=shape[shape.length-1],plane=rows*cols;return{spatial:true,rows,cols,plane,channels:Math.max(1,Math.floor(meta.count/plane))};}
    return{spatial:false,rows:0,cols:32,plane:0,channels:0};
  }
  async function loadTensor() {
    const node=nodeById(state.selectedId),s=state.snapshot;if(!node||!s)return;
    state.tensorAbort?.abort();const request=++state.tensorRequest;
    const key=node.tensors?.[state.kind];state.tensorKey=key||null;
    const meta=key?s.tensors[key]:null;
    els.tensorMissing.hidden=!!meta;els.tensorContent.hidden=!meta;state.tensor=null;
    if(!meta){
      text('tensorMissing',state.kind.includes('gradient')?'No parameter gradients were captured for this operation. Gradients appear after a recorded PPO update; offline inference does not create them.':state.kind==='activation'?'No activation tensor was captured for this operation.':'This operation has no '+(state.kind==='bias'?'bias':'weight')+' tensor. Select a convolution or linear layer.');
      loadConnections();return;
    }
    text('tensorShape',shapeText(meta.shape));text('tensorDtype',meta.dtype||'');text('tensorCount',fmt(meta.count));
    text('tensorMean',valueText(meta.mean));text('tensorStd',valueText(meta.std));text('tensorZeros',numeric(meta.zero_fraction)?`${(meta.zero_fraction*100).toFixed(1)}%`:'—');
    text('nonfiniteCount',meta.nonfinite_count?`${fmt(meta.nonfinite_count)} nonfinite`:'');
    const layout=tensorLayout(meta);state.channel=boundedInteger(state.channel,0,layout.channels-1);
    if(layout.spatial){state.offset=state.channel*layout.plane;}
    else state.offset=boundedInteger(Math.floor(state.offset/state.pageSize)*state.pageSize,0,Math.max(0,Math.floor((meta.count-1)/state.pageSize)*state.pageSize));
    const limit=Math.min(65536,layout.spatial?layout.plane:state.pageSize,Math.max(1,meta.count-state.offset));
    els.channelControls.hidden=!layout.spatial;els.pageControls.hidden=layout.spatial&&layout.plane<=65536;
    els.channelIndex.value=state.channel;els.channelIndex.max=Math.max(0,layout.channels-1);text('channelCount',`/ ${Math.max(0,layout.channels-1)}`);
    els.prevChannel.disabled=state.channel<=0;els.nextChannel.disabled=state.channel>=layout.channels-1;
    els.prevPage.disabled=state.offset<=0;els.nextPage.disabled=state.offset+limit>=meta.count;
    text('pageRange',`${fmt(state.offset)}–${fmt(Math.min(meta.count-1,state.offset+limit-1))} of ${fmt(meta.count)}`);
    els.unitIndex.max=Math.max(0,meta.count-1);
    state.unit=boundedInteger(state.unit,state.offset,Math.max(state.offset,state.offset+limit-1));els.unitIndex.value=state.unit;
    text('tensorProvenance',state.kind.includes('gradient')?'Parameter gradients from the last minibatch before the update, after clipping. They are not per-activation gradients.':state.kind==='activation'?'Exact values for one representative observation. CNN units are channel × row × column; no units are invented or sampled away.':'All parameters are accessible in row-major pages. These shared weights are distinct from spatial activation units.');
    drawHistogram(meta);els.tensorLoading.hidden=false;
    const controller=new AbortController();state.tensorAbort=controller;
    try{
      const query=new URLSearchParams({snapshot:s.snapshot_id,key,offset:String(state.offset),limit:String(limit)});
      const data=await getJSON(`/api/tensor?${query}`,controller.signal);
      if(request!==state.tensorRequest||s.snapshot_id!==state.snapshot?.snapshot_id)return;
      if(data.snapshot_id!==s.snapshot_id||data.key!==key||!Array.isArray(data.values)||data.offset!==state.offset)throw new Error('Tensor response does not match the selected snapshot.');
      state.tensor=data;state.tensorColumns=layout.spatial?layout.cols:Math.min(32,Math.max(1,Math.ceil(Math.sqrt(data.values.length))));state.tensorRows=Math.ceil(data.values.length/state.tensorColumns);
      drawTensor();renderUnit();loadConnections();
    }catch(error){
      if(request!==state.tensorRequest||error.name==='AbortError')return;
      if(error.status===409){text('tensorMissing','This snapshot has expired. Waiting for the next observer response…');state.selectedId=idSafe(node);state.tensorKey=null;}
      else text('tensorMissing',`Unable to read tensor: ${error.message}.`);
      els.tensorMissing.hidden=false;els.tensorContent.hidden=true;
    }finally{if(request===state.tensorRequest)els.tensorLoading.hidden=true;}
  }
  function idSafe(node){return node?.id||null;}
  function tensorScale(meta){const lo=numeric(meta.min)?meta.min:0,hi=numeric(meta.max)?meta.max:0;if(lo<0){const span=Math.max(Math.abs(lo),Math.abs(hi),1e-12);return{lo:-span,hi:span,signed:true};}return{lo:0,hi:Math.max(hi,1e-12),signed:false};}
  function mix(a,b,t){return a.map((n,i)=>Math.round(n+(b[i]-n)*Math.max(0,Math.min(1,t))));}
  function cellColor(value,scale){if(!numeric(value))return[230,100,100];if(scale.signed){const t=Math.abs(value)/scale.hi;return mix([18,28,29],value<0?[107,151,195]:[231,181,121],Math.sqrt(t));}return mix([12,21,22],[156,226,195],Math.sqrt(Math.max(0,value)/scale.hi));}
  function drawTensor(){
    const data=state.tensor,meta=state.snapshot?.tensors?.[state.tensorKey];if(!data||!meta)return;
    const canvas=els.tensorCanvas,width=canvas.parentElement.clientWidth;
    const height=Math.max(120,Math.min(286,width*state.tensorRows/state.tensorColumns));canvas.style.height=`${height}px`;
    const ctx=canvasContext(canvas,width,height),scale=tensorScale(meta);
    const bitmap=document.createElement('canvas');bitmap.width=state.tensorColumns;bitmap.height=state.tensorRows;
    const bitmapContext=bitmap.getContext('2d'),pixels=bitmapContext.createImageData(bitmap.width,bitmap.height);
    for(let i=0;i<bitmap.width*bitmap.height;i++){const rgb=i<data.values.length?cellColor(data.values[i],scale):[12,17,18];pixels.data.set([...rgb,255],i*4);}
    bitmapContext.putImageData(pixels,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(bitmap,0,0,width,height);
    const local=state.unit-data.offset;
    if(local>=0&&local<data.values.length){const x=local%state.tensorColumns,y=Math.floor(local/state.tensorColumns),cw=width/state.tensorColumns,ch=height/state.tensorRows;ctx.strokeStyle='#ffffff';ctx.lineWidth=1.5;ctx.strokeRect(x*cw+.5,y*ch+.5,Math.max(1,cw-1),Math.max(1,ch-1));ctx.strokeStyle='#12221a';ctx.lineWidth=.7;ctx.strokeRect(x*cw-1,y*ch-1,cw+2,ch+2);}
    text('scaleMin',valueText(scale.lo));text('scaleMax',valueText(scale.hi));text('scaleLabel',scale.signed?'Signed · zero centred':'Nonnegative');
    els.colorRamp.style.background=scale.signed?'linear-gradient(90deg,#6b97c3,#121c1d,#e7b579)':'linear-gradient(90deg,#0c1516,#9ce2c3)';
  }
  function coordinates(index,shape){const result=[];for(let i=shape.length-1;i>=0;i--){result.unshift(index%shape[i]);index=Math.floor(index/shape[i]);}return result;}
  function renderUnit(){const data=state.tensor,meta=state.snapshot?.tensors?.[state.tensorKey];if(!data||!meta)return;els.unitIndex.value=state.unit;text('unitCoordinates',`[${coordinates(state.unit,meta.shape).join(', ')}]`);const value=data.values[state.unit-data.offset];text('unitValue',value===null?'nonfinite':numeric(value)?value.toPrecision(7):'—');}
  function selectUnit(index){const meta=state.snapshot?.tensors?.[state.tensorKey];if(!meta)return;state.unit=boundedInteger(index,0,meta.count-1);state.connectionOffset=0;const layout=tensorLayout(meta);if(layout.spatial){const channel=Math.floor(state.unit/layout.plane);if(channel!==state.channel){state.channel=channel;loadTensor();return;}}else{const offset=Math.floor(state.unit/state.pageSize)*state.pageSize;if(offset!==state.offset){state.offset=offset;loadTensor();return;}}renderUnit();drawTensor();loadConnections();}
  async function loadConnections(){
    state.connectionAbort?.abort();const request=++state.connectionRequest,s=state.snapshot,node=nodeById(state.selectedId);
    state.connections=null;state.connectionDots=[];els.connectionInspector.hidden=true;els.connectionsEmpty.hidden=false;els.prevConnections.disabled=true;els.nextConnections.disabled=true;
    drawConnections();
    if(!s||!node||state.kind!=='activation'){text('connectionsDescription','Trace a selected activation back to its inputs');els.connectionsEmpty.textContent='Choose Activations / neurons in the inspector to trace connections.';return;}
    text('connectionsDescription',`${node.id} · unit ${fmt(state.unit)}`);els.connectionsEmpty.textContent='Reading real incoming connections…';
    const controller=new AbortController();state.connectionAbort=controller;
    try{
      const query=new URLSearchParams({snapshot:s.snapshot_id,node:node.id,index:String(state.unit),offset:String(state.connectionOffset),limit:String(state.connectionPageSize)});
      const data=await getJSON(`/api/neuron?${query}`,controller.signal);
      if(request!==state.connectionRequest||s.snapshot_id!==state.snapshot?.snapshot_id)return;
      if(data.supported===false){els.connectionsEmpty.textContent=data.reason||'Scalar connections for this operation are not provided. Its complete tensor is available in the inspector.';return;}
      if(!Array.isArray(data.connections))throw new Error('Unsupported neuron response');
      state.connections=data;state.connectionSelected=boundedInteger(state.connectionSelected,0,Math.max(0,data.connections.length-1));
      els.connectionsEmpty.hidden=data.connections.length>0;els.connectionsEmpty.textContent=data.reason||'This source input is a leaf with no incoming connections.';els.connectionInspector.hidden=data.connections.length===0;
      const learned=data.coefficient_kind!=='operator_coefficient';
      text('coefficientLabel',learned?'Weight':'Operator coefficient');
      text('contributionLabel',learned?'Input × weight':'Contribution');
      text('positiveCoefficientLabel',learned?'Positive weight':'Positive coefficient');
      text('negativeCoefficientLabel',learned?'Negative weight':'Negative coefficient');
      text('coefficientSemantics',learned?'Real connectivity; not a feature-importance score.':'Fixed operator or activation gate; not a trainable weight, gradient or feature-importance score.');
      text('connectionsDescription',`${node.id} [${(data.coordinates||[]).join(', ')}] · ${fmt(data.offset+1)}–${fmt(data.offset+data.connections.length)} / ${fmt(data.total_connections)} inputs`);
      els.prevConnections.disabled=data.offset<=0;els.nextConnections.disabled=!data.has_more;
      els.connectionSelect.replaceChildren();data.connections.forEach((connection,index)=>{const option=document.createElement('option');option.value=String(index);option.textContent=`${fmt(data.offset+index)} · ${connection.padding?'zero padding':`source [${(connection.coordinates||[]).join(', ')}]`}`;els.connectionSelect.append(option);});
      showConnection(state.connectionSelected);drawConnections();
    }catch(error){if(request!==state.connectionRequest||error.name==='AbortError')return;els.connectionsEmpty.textContent=error.status===409?'Snapshot expired; waiting for updated telemetry.':`Connection data unavailable: ${error.message}.`;}
  }
  function showConnection(index){
    const data=state.connections;if(!data||!data.connections.length)return;
    state.connectionSelected=boundedInteger(index,0,data.connections.length-1);const selected=data.connections[state.connectionSelected];
    els.connectionSelect.value=String(state.connectionSelected);
    text('connectionSource',selected.padding?'Zero padding outside the source feature map':`${selected.source_node} · flat index ${fmt(selected.source_index)} · [${(selected.coordinates||[]).join(', ')}]`);
    text('connectionValue',valueText(selected.value,7));text('connectionWeight',valueText(selected.weight,7));text('connectionContribution',valueText(selected.contribution,7));text('connectionBias',valueText(data.bias,7));
    els.followConnection.disabled=selected.padding||!nodeById(selected.source_node)||!numeric(selected.source_index);drawConnections();
  }
  function drawConnections(){
    const canvas=els.connectionsCanvas,w=canvas.parentElement.clientWidth||500,h=262,ctx=canvasContext(canvas,w,h),data=state.connections;
    state.connectionDots=[];if(!data?.connections?.length)return;
    const connections=data.connections,columns=Math.min(8,Math.max(1,Math.ceil(Math.sqrt(connections.length/2)))),rows=Math.ceil(connections.length/columns);
    const left=24,right=Math.max(left+36,w*.36),top=35,bottom=h-34;
    const ox=w*.78,oy=h*.51,maxWeight=Math.max(1e-12,...connections.map(c=>numeric(c.weight)?Math.abs(c.weight):0));
    connections.forEach((connection,index)=>{const column=index%columns,row=Math.floor(index/columns);state.connectionDots.push({index,x:columns>1?left+column*(right-left)/(columns-1):(left+right)/2,y:rows>1?top+row*(bottom-top)/(rows-1):h/2});});
    const drawEdge=(dot,selected)=>{const connection=connections[dot.index],positive=(connection.weight||0)>=0;ctx.strokeStyle=positive?'#9ce2c3':'#dfad77';ctx.lineWidth=selected?1.8:.4+Math.abs(connection.weight||0)/maxWeight*.65;ctx.globalAlpha=selected?.95:.12+Math.abs(connection.weight||0)/maxWeight*.14;ctx.beginPath();ctx.moveTo(dot.x,dot.y);ctx.lineTo(ox-16,oy);ctx.stroke();};
    state.connectionDots.forEach(dot=>{if(dot.index!==state.connectionSelected)drawEdge(dot,false);});const selected=state.connectionDots[state.connectionSelected];if(selected)drawEdge(selected,true);ctx.globalAlpha=1;
    state.connectionDots.forEach(dot=>{const connection=connections[dot.index];ctx.fillStyle=dot.index===state.connectionSelected?'#e8f7ee':connection.padding?'#64736c':(connection.weight||0)>=0?'#7ab59b':'#b8936b';ctx.beginPath();ctx.arc(dot.x,dot.y,dot.index===state.connectionSelected?4.1:2.4,0,Math.PI*2);ctx.fill();if(dot.index===state.connectionSelected){ctx.strokeStyle='#e8f7ee';ctx.lineWidth=1;ctx.beginPath();ctx.arc(dot.x,dot.y,6.5,0,Math.PI*2);ctx.stroke();}});
    ctx.fillStyle='#233b30';ctx.strokeStyle='#b2ebcf';ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(ox,oy,16,0,Math.PI*2);ctx.fill();ctx.stroke();ctx.fillStyle='#b2ebcf';ctx.beginPath();ctx.arc(ox,oy,4,0,Math.PI*2);ctx.fill();
    ctx.font='9px ui-monospace,monospace';ctx.fillStyle='#91aa9e';ctx.textAlign='left';ctx.fillText('SOURCE UNITS',left,17);ctx.textAlign='center';ctx.fillText('SELECTED NEURON',ox,oy-30);ctx.fillStyle='#e0ece5';ctx.font='12px ui-monospace,monospace';ctx.fillText(valueText(data.value,6),ox,oy+40);ctx.fillStyle='#738b7e';ctx.font='8px ui-monospace,monospace';ctx.fillText(`unit ${fmt(data.index)}`,ox,oy+57);ctx.textAlign='left';
    canvas.setAttribute('aria-label',`${connections.length} of ${data.total_connections} real incoming connections to neuron ${data.index}. Selected connection ${data.offset+state.connectionSelected}. Use the incoming connection selector for exact values.`);
  }
  function drawHistogram(meta){
    const canvas=els.histogramCanvas,w=canvas.clientWidth||280,h=58,ctx=canvasContext(canvas,w,h);
    const counts=meta.histogram?.counts||[];if(!counts.length){ctx.fillStyle='#7a9087';ctx.font='10px sans-serif';ctx.fillText('No distribution available',0,25);return;}
    const max=Math.max(1,...counts.filter(numeric)),barWidth=w/counts.length;
    ctx.strokeStyle='#293b32';ctx.beginPath();ctx.moveTo(0,h-11);ctx.lineTo(w,h-11);ctx.stroke();
    counts.forEach((count,i)=>{if(!numeric(count))return;const height=(h-16)*count/max;ctx.fillStyle='#78af96';ctx.fillRect(i*barWidth,h-11-height,Math.max(1,barWidth-1),height);});
    ctx.font='8px ui-monospace,monospace';ctx.fillStyle='#839a90';ctx.fillText(valueText(meta.min,3),0,h-1);const maxText=valueText(meta.max,3);ctx.fillText(maxText,w-ctx.measureText(maxText).width,h-1);
  }
  function renderInputs(){
    const s=state.snapshot,images=s?.images||{};const valid=name=>typeof images[name]==='string'&&images[name].startsWith('data:image/png;base64,');
    const have=valid('screen');els.inputEmpty.hidden=have;els.inputImages.hidden=!have;
    for(const name of ['screen','fuel','rpm']){const image=els[`${name}Image`];if(valid(name)){image.src=images[name];image.hidden=false;}else{image.removeAttribute('src');image.hidden=true;}}
    const frames=s?.sample?.history_valid_frames; text('inputDescription',numeric(frames)?`${frames} genuine history frame${frames===1?'':'s'}${frames<4?' · remaining slots padded':''}`:'History validity not reported');
  }
  function renderPolicy(){
    const s=state.snapshot,policy=s?.policy;const valid=Array.isArray(policy?.probabilities)&&policy.probabilities.length===3&&policy.probabilities.every(numeric);
    els.policyEmpty.hidden=valid;els.policyOutput.hidden=!valid;if(!valid)return;
    els.actionBars.replaceChildren();
    policy.probabilities.forEach((probability,index)=>{
      const row=document.createElement('div'),label=document.createElement('div');label.className='action-label';
      const name=document.createElement('span');name.textContent=human(policy.action_names?.[index]||`Action ${index}`);
      const p=document.createElement('span');p.className='probability';p.textContent=`${(probability*100).toFixed(2)}%`;label.append(name,p);
      const track=document.createElement('div');track.className='action-track';track.setAttribute('role','meter');track.setAttribute('aria-label',name.textContent+' probability');track.setAttribute('aria-valuemin','0');track.setAttribute('aria-valuemax','1');track.setAttribute('aria-valuenow',String(probability));
      const fill=document.createElement('div');fill.className='action-fill';fill.style.width=`${Math.max(0,Math.min(1,probability))*100}%`;track.append(fill);
      const logit=document.createElement('div');logit.className='action-logit';logit.textContent=`logit ${valueText(policy.logits?.[index],6)}`;row.append(label,track,logit);els.actionBars.append(row);
    });
    text('criticValue',valueText(policy.value,6));
    text('policyNote',s.mode==='offline'?'Offline forward pass. These probabilities are not calibrated driving confidence. No action is sent by this page.':'Distribution from the captured observation, not necessarily the action sampled during the rollout. This page sends no controls.');
  }
  function renderRecord(){
    const s=state.snapshot;const date=new Date(s.created_at_utc);text('snapshotTime',Number.isFinite(date.getTime())?date.toLocaleString():s.created_at_utc||'Unknown');
    text('snapshotSource',s.sample?.source||'Not reported');text('snapshotId',s.snapshot_id);
    els.downloadArrays.href=`/api/arrays?${new URLSearchParams({snapshot:s.snapshot_id})}`;els.downloadArrays.setAttribute('aria-disabled','false');els.downloadManifest.disabled=false;
    els.snapshotNotes.replaceChildren();for(const note of (s.notes||[])){const li=document.createElement('li');li.textContent=String(note);els.snapshotNotes.append(li);}
  }
  function metricKeys(){const keys=new Set();for(const row of state.snapshot?.history||[])for(const [key,value]of Object.entries(row))if(key!=='created_at_utc'&&numeric(value))keys.add(key);return [...keys].sort();}
  function renderMetrics(){
    const keys=metricKeys(),previous=state.metric;
    els.metricSelect.replaceChildren();
    if(!keys.length){const option=document.createElement('option');option.value='';option.textContent='Awaiting training data';els.metricSelect.append(option);state.metric='';}
    else{
      const preferred=['loss','episode_return','policy_loss','entropy','distance_m','frame_age_p95_ms'];state.metric=keys.includes(previous)?previous:preferred.find(k=>keys.includes(k))||keys[0];
      keys.forEach(key=>{const option=document.createElement('option');option.value=key;option.textContent=human(key);option.selected=key===state.metric;els.metricSelect.append(option);});
    }
    drawMetrics();
  }
  function drawMetrics(){
    const canvas=els.metricsCanvas,w=canvas.clientWidth||500,h=220,ctx=canvasContext(canvas,w,h);
    const rows=(state.snapshot?.history||[]).filter(r=>numeric(r[state.metric]));
    els.metricsEmpty.hidden=rows.length>0;
    const padding={l:60,r:20,t:22,b:32},pw=Math.max(1,w-padding.l-padding.r),ph=h-padding.t-padding.b;
    ctx.strokeStyle='#24352d';ctx.lineWidth=1;
    for(let i=0;i<4;i++){const y=padding.t+i*ph/3;ctx.beginPath();ctx.moveTo(padding.l,y);ctx.lineTo(w-padding.r,y);ctx.stroke();}
    if(!rows.length){text('metricsDescription','Only measured history is plotted');els.metricsSummary.replaceChildren();return;}
    const values=rows.map(r=>r[state.metric]),lo=Math.min(...values),hi=Math.max(...values),span=hi-lo||Math.max(Math.abs(hi)*.1,1e-6);
    const yMin=lo-span*.12,yMax=hi+span*.12;
    const rawTimes=rows.map(r=>Date.parse(r.created_at_utc));
    const chronological=rawTimes.every((t,i)=>Number.isFinite(t)&&(i===0||t>=rawTimes[i-1]));
    const hasTime=chronological&&rawTimes[rawTimes.length-1]>rawTimes[0];
    const xValues=hasTime?rawTimes:rows.map((_,i)=>i),x0=xValues[0],xSpan=xValues[xValues.length-1]-x0||1;
    const point=i=>({x:padding.l+(xValues[i]-x0)/xSpan*pw,y:padding.t+(yMax-values[i])/(yMax-yMin)*ph});
    ctx.fillStyle='#7f978c';ctx.font='9px ui-monospace,monospace';ctx.textAlign='right';
    for(let i=0;i<4;i++){const value=yMax-i*(yMax-yMin)/3;ctx.fillText(valueText(value,4),padding.l-10,padding.t+i*ph/3+3);}
    ctx.textAlign='left';ctx.fillText(hasTime?new Date(x0).toLocaleTimeString():'Snapshot 1',padding.l,h-10);
    const endLabel=hasTime?new Date(xValues[xValues.length-1]).toLocaleTimeString():`Snapshot ${rows.length}`;ctx.textAlign='right';ctx.fillText(endLabel,w-padding.r,h-10);ctx.textAlign='left';
    ctx.strokeStyle='#9ce2c3';ctx.lineWidth=1.8;ctx.beginPath();rows.forEach((_,i)=>{const p=point(i);if(i===0)ctx.moveTo(p.x,p.y);else ctx.lineTo(p.x,p.y);});ctx.stroke();
    ctx.fillStyle='#9ce2c3';const last=point(rows.length-1);ctx.beginPath();ctx.arc(last.x,last.y,3,0,Math.PI*2);ctx.fill();
    if(rows.length===1){ctx.fillStyle='#7f978c';ctx.font='10px sans-serif';ctx.fillText('One measured sample; no trend yet',padding.l+12,padding.t+18);}
    text('metricsDescription',`${rows.length} measured sample${rows.length===1?'':'s'} · ${human(state.metric)}`);
    els.metricsSummary.replaceChildren();for(const [label,value]of [['Latest',values[values.length-1]],['Min',lo],['Max',hi]]){const item=document.createElement('span');item.textContent=`${label} ${valueText(value,6)}`;els.metricsSummary.append(item);}
    canvas.setAttribute('aria-label',`${human(state.metric)}: ${rows.length} measured samples, latest ${values[values.length-1]}, minimum ${lo}, maximum ${hi}.`);
  }

  // Explicit local inspection controls. No endpoint accepts model mutations.
  els.helpButton.addEventListener('click',()=>els.helpDialog.showModal());
  els.helpDialog.addEventListener('click',event=>{if(event.target===els.helpDialog){const r=els.helpDialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)els.helpDialog.close();}});
  els.layerToggle.addEventListener('click',()=>toggleLayers(els.layerDrawer.hidden));els.closeLayers.addEventListener('click',()=>toggleLayers(false));els.layerSearch.addEventListener('input',renderLayers);
  els.layerDrawer.addEventListener('keydown',event=>{if(event.key==='Escape'){toggleLayers(false);els.layerToggle.focus();}});
  els.overviewView.addEventListener('click',()=>{state.graphMode='overview';updateGraphModeButtons();buildGraph(true);});
  els.operationsView.addEventListener('click',()=>{state.graphMode='operations';updateGraphModeButtons();buildGraph(true);});
  els.zoomIn.addEventListener('click',()=>zoomGraph(1.25));els.zoomOut.addEventListener('click',()=>zoomGraph(.8));els.fitGraph.addEventListener('click',fitGraph);
  els.graphCanvas.addEventListener('wheel',event=>{event.preventDefault();const r=els.graphCanvas.getBoundingClientRect();if(event.shiftKey){state.transform.x-=event.deltaY;drawGraph();}else zoomGraph(Math.exp(-event.deltaY*.0015),event.clientX-r.left,event.clientY-r.top);},{passive:false});
  els.graphCanvas.addEventListener('pointerdown',event=>{if(event.button!==0)return;state.graphPointer={id:event.pointerId,x:event.clientX,y:event.clientY,startX:event.clientX,startY:event.clientY,moved:false};els.graphCanvas.setPointerCapture(event.pointerId);els.graphCanvas.classList.add('dragging');els.graphTooltip.hidden=true;});
  els.graphCanvas.addEventListener('pointermove',event=>{
    const pointer=state.graphPointer;
    if(pointer&&pointer.id===event.pointerId){const dx=event.clientX-pointer.x,dy=event.clientY-pointer.y;pointer.moved=pointer.moved||Math.hypot(event.clientX-pointer.startX,event.clientY-pointer.startY)>4;state.transform.x+=dx;state.transform.y+=dy;pointer.x=event.clientX;pointer.y=event.clientY;drawGraph();return;}
    const node=graphHit(event);els.graphTooltip.hidden=!node;if(node){const rect=els.graphViewport.getBoundingClientRect();els.graphTooltip.textContent=`${node.label}\n${node.op} · [${shapeText(node.shape)}]\n${fmt(node.parameter_count)} parameters${node.members.length>1?` · ${node.members.length} mapped operations`:''}`;els.graphTooltip.style.left=`${Math.max(8,Math.min(rect.width-290,event.clientX-rect.left+12))}px`;els.graphTooltip.style.top=`${Math.max(8,Math.min(rect.height-90,event.clientY-rect.top+12))}px`;}
  });
  function endGraphPointer(event){const pointer=state.graphPointer;if(!pointer||pointer.id!==event.pointerId)return;state.graphPointer=null;els.graphCanvas.classList.remove('dragging');if(!pointer.moved&&event.type==='pointerup'){const node=graphHit(event);if(node){selectNode(node.representative);announce(`Selected ${node.label}. Inspect its tensor values.`);}}}
  els.graphCanvas.addEventListener('pointerup',endGraphPointer);els.graphCanvas.addEventListener('pointercancel',endGraphPointer);els.graphCanvas.addEventListener('pointerleave',()=>{els.graphTooltip.hidden=true;});
  els.graphCanvas.addEventListener('keydown',event=>{const moves={ArrowLeft:[35,0],ArrowRight:[-35,0],ArrowUp:[0,35],ArrowDown:[0,-35]};if(moves[event.key]){event.preventDefault();state.transform.x+=moves[event.key][0];state.transform.y+=moves[event.key][1];drawGraph();}else if(['+','=','-','0'].includes(event.key)){event.preventDefault();if(event.key==='0')fitGraph();else zoomGraph(event.key==='-'?.8:1.25);}});
  els.tensorKind.addEventListener('change',()=>{state.kind=els.tensorKind.value;state.offset=0;state.channel=0;state.unit=0;state.connectionOffset=0;loadTensor();});
  function setChannel(value){const meta=state.snapshot?.tensors?.[state.tensorKey];if(!meta)return;const layout=tensorLayout(meta);state.channel=boundedInteger(value,0,layout.channels-1);state.unit=state.channel*layout.plane;loadTensor();}
  els.channelIndex.addEventListener('change',()=>setChannel(els.channelIndex.value));els.prevChannel.addEventListener('click',()=>setChannel(state.channel-1));els.nextChannel.addEventListener('click',()=>setChannel(state.channel+1));
  els.prevPage.addEventListener('click',()=>{state.offset=Math.max(0,state.offset-state.pageSize);state.unit=state.offset;loadTensor();});els.nextPage.addEventListener('click',()=>{state.offset+=state.pageSize;state.unit=state.offset;loadTensor();});
  els.unitIndex.addEventListener('change',()=>selectUnit(els.unitIndex.value));
  els.tensorCanvas.addEventListener('click',event=>{if(!state.tensor)return;const r=els.tensorCanvas.getBoundingClientRect();const col=boundedInteger((event.clientX-r.left)/r.width*state.tensorColumns,0,state.tensorColumns-1),row=boundedInteger((event.clientY-r.top)/r.height*state.tensorRows,0,state.tensorRows-1);const index=row*state.tensorColumns+col;if(index<state.tensor.values.length)selectUnit(state.tensor.offset+index);});
  els.tensorCanvas.addEventListener('keydown',event=>{const delta={ArrowLeft:-1,ArrowRight:1,ArrowUp:-state.tensorColumns,ArrowDown:state.tensorColumns}[event.key];if(delta!==undefined){event.preventDefault();selectUnit(state.unit+delta);}});
  els.prevConnections.addEventListener('click',()=>{state.connectionOffset=Math.max(0,state.connectionOffset-state.connectionPageSize);state.connectionSelected=0;loadConnections();});
  els.nextConnections.addEventListener('click',()=>{state.connectionOffset+=state.connectionPageSize;state.connectionSelected=0;loadConnections();});
  els.connectionSelect.addEventListener('change',()=>showConnection(Number(els.connectionSelect.value)));
  els.connectionsCanvas.addEventListener('click',event=>{const rect=els.connectionsCanvas.getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top;const dot=state.connectionDots.reduce((best,item)=>{const distance=Math.hypot(item.x-x,item.y-y);return distance<(best?.distance??12)?{...item,distance}:best;},null);if(dot)showConnection(dot.index);});
  els.connectionsCanvas.addEventListener('keydown',event=>{if(['ArrowLeft','ArrowUp','ArrowRight','ArrowDown'].includes(event.key)){event.preventDefault();showConnection(state.connectionSelected+(['ArrowLeft','ArrowUp'].includes(event.key)?-1:1));}});
  els.followConnection.addEventListener('click',()=>{const connection=state.connections?.connections?.[state.connectionSelected];if(connection&&!connection.padding&&numeric(connection.source_index))selectNode(connection.source_node,true,false,connection.source_index);});
  els.metricSelect.addEventListener('change',()=>{state.metric=els.metricSelect.value;drawMetrics();});
  els.downloadManifest.addEventListener('click',()=>{if(!state.snapshot)return;const blob=new Blob([JSON.stringify(state.snapshot,null,2)+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download=`dawn-snapshot-${state.snapshot.snapshot_id}.json`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
  new ResizeObserver(()=>{drawGraph();drawTensor();drawConnections();const meta=state.snapshot?.tensors?.[state.tensorKey];if(meta)drawHistogram(meta);drawMetrics();}).observe(document.querySelector('.network-workspace'));
  window.addEventListener('resize',()=>{drawMetrics();});
  drawGraph();drawMetrics();poll();
})();
