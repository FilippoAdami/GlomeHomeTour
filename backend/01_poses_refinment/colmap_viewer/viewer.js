import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// Colors required by user specification
const COLOR_SELECTED_BLUE = 0x3b82f6;
const COLOR_NEIGHBOR_GREEN = 0x22c55e;
const COLOR_NEIGHBOR_RED = 0xef4444;
const COLOR_HIGHLIGHT_YELLOW = 0xffe600;
const COLOR_PATH_REG = 0x67e8f9;
const COLOR_PATH_UNREG = 0xf87171;

const viewportEl = document.getElementById('viewport');
const loadingEl = document.getElementById('loadingOverlay');
const scanSelectEl = document.getElementById('scanSelect');
const badgesEl = document.getElementById('summaryBadges');
const frameListEl = document.getElementById('frameList');
const listCountEl = document.getElementById('listCount');
const pointSizeSlider = document.getElementById('pointSizeSlider');
const coneSizeSlider = document.getElementById('coneSizeSlider');
const clipOutliersCheck = document.getElementById('clipOutliersCheck');
const focusBtn = document.getElementById('focusBtn');
const resetBtn = document.getElementById('resetBtn');

const selectedNameEl = document.getElementById('selectedName');
const selectedSeqEl = document.getElementById('selectedSeq');
const selectedStatusEl = document.getElementById('selectedStatus');
const selectedImgEl = document.getElementById('selectedImg');
const overlayCanvas = document.getElementById('overlayCanvas');
const overlay2dCheck = document.getElementById('overlay2dCheck');
const diagObsEl = document.getElementById('diagObs');
const diagMotionEl = document.getElementById('diagMotion');
const diagNeighborsEl = document.getElementById('diagNeighbors');
const diagPeersEl = document.getElementById('diagPeers');

// Circular soft sprite texture for sharp point rendering
function makeCircleTexture() {
  const size = 64;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  ctx.beginPath();
  ctx.arc(size / 2, size / 2, size * 0.46, 0, Math.PI * 2);
  ctx.fillStyle = '#ffffff';
  ctx.fill();
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

const circleSprite = makeCircleTexture();

// Three.js scene setup
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f14);

const camera = new THREE.PerspectiveCamera(55, 1, 0.02, 500);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
viewportEl.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

const gridHelper = new THREE.GridHelper(12, 24, 0x334155, 0x1e293b);
scene.add(gridHelper);
const axesHelper = new THREE.AxesHelper(0.4);
scene.add(axesHelper);

const rootGroup = new THREE.Group();
scene.add(rootGroup);

function handleResize() {
  const rect = viewportEl.getBoundingClientRect();
  const w = Math.max(rect.width, 1);
  const h = Math.max(rect.height, 1);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  draw2DOverlay();
}
window.addEventListener('resize', handleResize);
handleResize();

// State
let currentScanData = null;
let pointsXYZ = null;   // Float32Array (M * 3)
let pointsRGB = null;   // Uint8Array (M * 3)
let pointsErr = null;   // Float32Array (M)
let obsOffsets = null;  // Uint32Array (N + 1)
let obsPointIdx = null; // Uint32Array (total_obs)
let obsUV = null;       // Float32Array (total_obs * 2)

let baseCloudObj = null;
let baseCloudMat = null;
let clippedCloudObj = null;
let highlightCloudObj = null;
let highlightMat = null;
let pathGroup = new THREE.Group();
let coneGroup = new THREE.Group();
rootGroup.add(pathGroup);
rootGroup.add(coneGroup);

let activeFilter = 'all';
let visibleFrameIndices = [];
let rowElementsByIndex = new Map();
let selectedIndex = 0;

/**
 * Compute backward and forward neighbor indices reaching the nearest registered frame in each direction.
 * Walks outward past unregistered frames until a registered frame is included (or sequence bounds).
 */
export function computeNeighborIndices(registeredFlags, index) {
  const n = registeredFlags.length;
  if (n === 0 || index < 0 || index >= n) return { backward: [], forward: [] };

  const backward = [];
  for (let j = index - 1; j >= 0; j--) {
    backward.push(j);
    if (registeredFlags[j]) break;
  }

  const forward = [];
  for (let j = index + 1; j < n; j++) {
    forward.push(j);
    if (registeredFlags[j]) break;
  }

  return { backward, forward };
}

function matrixFromRowMajorPose(p) {
  return new THREE.Matrix4().set(
    p[0], p[1], p[2], p[3],
    p[4], p[5], p[6], p[7],
    p[8], p[9], p[10], p[11],
    0, 0, 0, 1
  );
}

/**
 * Build a camera frustum cone in OpenCV local frame (+X right, +Y down, +Z forward).
 */
function buildCameraCone(camIntrinsics, poseFlat, colorHex, coneScale, fillOpacity) {
  const group = new THREE.Group();
  const poseMat = matrixFromRowMajorPose(poseFlat);
  group.position.set(poseFlat[3], poseFlat[7], poseFlat[11]);
  const rotMat = poseMat.clone().setPosition(0, 0, 0);
  group.quaternion.setFromRotationMatrix(rotMat);
  group.scale.setScalar(coneScale);

  const fx = camIntrinsics.fx || 1000;
  const fy = camIntrinsics.fy || 1000;
  const cx = camIntrinsics.cx || 540;
  const cy = camIntrinsics.cy || 960;
  const w = camIntrinsics.width || 1080;
  const h = camIntrinsics.height || 1920;

  // Compute exact frustum corners at Z = +1 (OpenCV forward)
  const tl = [(0 - cx) / fx, (0 - cy) / fy, 1.0];
  const tr = [(w - cx) / fx, (0 - cy) / fy, 1.0];
  const br = [(w - cx) / fx, (h - cy) / fy, 1.0];
  const bl = [(0 - cx) / fx, (h - cy) / fy, 1.0];

  // Upward indicator fin above top edge (-Y direction in OpenCV)
  const midTopX = (tl[0] + tr[0]) * 0.5;
  const topY = tl[1];
  const finPeak = [midTopX, topY - 0.16, 1.0];
  const finLeft = [midTopX - 0.10, topY, 1.0];
  const finRight = [midTopX + 0.10, topY, 1.0];

  const lineCoords = new Float32Array([
    0, 0, 0, ...tl,
    0, 0, 0, ...tr,
    0, 0, 0, ...br,
    0, 0, 0, ...bl,
    ...tl, ...tr,
    ...tr, ...br,
    ...br, ...bl,
    ...bl, ...tl,
    ...finLeft, ...finPeak,
    ...finPeak, ...finRight,
  ]);

  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute('position', new THREE.BufferAttribute(lineCoords, 3));
  const lineMat = new THREE.LineBasicMaterial({ color: colorHex });
  const lines = new THREE.LineSegments(lineGeo, lineMat);
  group.add(lines);

  // Pyramid translucent faces
  const faceCoords = new Float32Array([
    0, 0, 0, ...tl, ...tr,
    0, 0, 0, ...tr, ...br,
    0, 0, 0, ...br, ...bl,
    0, 0, 0, ...bl, ...tl,
    ...finLeft, ...finPeak, ...finRight,
  ]);
  const faceGeo = new THREE.BufferGeometry();
  faceGeo.setAttribute('position', new THREE.BufferAttribute(faceCoords, 3));
  const faceMat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: fillOpacity,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const faces = new THREE.Mesh(faceGeo, faceMat);
  group.add(faces);

  return group;
}

function disposeGroup(group) {
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    child.traverse(obj => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) obj.material.dispose();
    });
  }
}

function parsePointsBin(buffer) {
  const view = new DataView(buffer);
  const count = view.getUint32(0, true);
  const xyzOffset = 4;
  const errOffset = xyzOffset + count * 12;
  const rgbOffset = errOffset + count * 4;
  const xyz = new Float32Array(buffer, xyzOffset, count * 3);
  const err = new Float32Array(buffer, errOffset, count);
  const rgb = new Uint8Array(buffer, rgbOffset, count * 3);
  return { count, xyz, err, rgb };
}

function parseObsBin(buffer) {
  const view = new DataView(buffer);
  const nFrames = view.getUint32(0, true);
  const offsetsOffset = 4;
  const offsets = new Uint32Array(buffer, offsetsOffset, nFrames + 1);
  const totalObs = offsets[nFrames];
  const pidxOffset = offsetsOffset + (nFrames + 1) * 4;
  const uvOffset = pidxOffset + totalObs * 4;
  const pointIdx = new Uint32Array(buffer, pidxOffset, totalObs);
  const uv = new Float32Array(buffer, uvOffset, totalObs * 2);
  return { nFrames, offsets, pointIdx, uv };
}

function rebuildPointClouds() {
  if (baseCloudObj) {
    rootGroup.remove(baseCloudObj);
    baseCloudObj.geometry.dispose();
    baseCloudObj = null;
  }
  if (!pointsXYZ || !currentScanData) return;

  const total = pointsXYZ.length / 3;
  const ptSize = parseFloat(pointSizeSlider.value);
  const clipEnabled = clipOutliersCheck.checked;
  const p2 = currentScanData.bounds.p2;
  const p98 = currentScanData.bounds.p98;
  const pad = Math.max(currentScanData.bounds.radius * 0.8, 1.5);
  const minB = [p2[0] - pad, p2[1] - pad, p2[2] - pad];
  const maxB = [p98[0] + pad, p98[1] + pad, p98[2] + pad];

  const posList = [];
  const colList = [];
  for (let i = 0; i < total; i++) {
    const x = pointsXYZ[i * 3];
    const y = pointsXYZ[i * 3 + 1];
    const z = pointsXYZ[i * 3 + 2];
    if (clipEnabled) {
      if (x < minB[0] || x > maxB[0] || y < minB[1] || y > maxB[1] || z < minB[2] || z > maxB[2]) {
        continue;
      }
    }
    posList.push(x, y, z);
    colList.push(pointsRGB[i * 3] / 255.0, pointsRGB[i * 3 + 1] / 255.0, pointsRGB[i * 3 + 2] / 255.0);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(posList, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colList, 3));
  baseCloudMat = new THREE.PointsMaterial({
    size: ptSize,
    map: circleSprite,
    alphaTest: 0.45,
    vertexColors: true,
    transparent: true,
    opacity: 0.85,
  });
  baseCloudObj = new THREE.Points(geo, baseCloudMat);
  baseCloudObj.renderOrder = 1;
  rootGroup.add(baseCloudObj);
}

function rebuildCameraPath() {
  disposeGroup(pathGroup);
  if (!currentScanData || currentScanData.frames.length < 2) return;
  const frames = currentScanData.frames;

  const regCoords = [];
  const unregCoords = [];
  for (let i = 0; i < frames.length - 1; i++) {
    const a = frames[i];
    const b = frames[i + 1];
    const target = (a.registered && b.registered) ? regCoords : unregCoords;
    target.push(
      a.pose_c2w[3], a.pose_c2w[7], a.pose_c2w[11],
      b.pose_c2w[3], b.pose_c2w[7], b.pose_c2w[11]
    );
  }

  if (regCoords.length > 0) {
    const gReg = new THREE.BufferGeometry();
    gReg.setAttribute('position', new THREE.Float32BufferAttribute(regCoords, 3));
    const mReg = new THREE.LineBasicMaterial({ color: COLOR_PATH_REG, transparent: true, opacity: 0.85 });
    pathGroup.add(new THREE.LineSegments(gReg, mReg));
  }
  if (unregCoords.length > 0) {
    const gUnreg = new THREE.BufferGeometry();
    gUnreg.setAttribute('position', new THREE.Float32BufferAttribute(unregCoords, 3));
    const mUnreg = new THREE.LineDashedMaterial({
      color: COLOR_PATH_UNREG,
      dashSize: 0.08,
      gapSize: 0.05,
    });
    const linesUnreg = new THREE.LineSegments(gUnreg, mUnreg);
    linesUnreg.computeLineDistances();
    pathGroup.add(linesUnreg);
  }
}

function updateSelectedHighlights() {
  if (highlightCloudObj) {
    rootGroup.remove(highlightCloudObj);
    highlightCloudObj.geometry.dispose();
    highlightCloudObj = null;
  }
  disposeGroup(coneGroup);

  if (!currentScanData || !currentScanData.frames.length) return;
  const frames = currentScanData.frames;
  const selFrame = frames[selectedIndex];
  const cam = currentScanData.camera;
  const coneScale = parseFloat(coneSizeSlider.value);

  // 1. Selected camera cone in BLUE
  const selCone = buildCameraCone(cam, selFrame.pose_c2w, COLOR_SELECTED_BLUE, coneScale, 0.22);
  coneGroup.add(selCone);

  // 2. Neighbor camera cones walking outward until reaching first registered frame in each direction
  const regFlags = frames.map(f => f.registered);
  const { backward, forward } = computeNeighborIndices(regFlags, selectedIndex);

  for (const idx of [...backward, ...forward]) {
    const nf = frames[idx];
    const color = nf.registered ? COLOR_NEIGHBOR_GREEN : COLOR_NEIGHBOR_RED;
    const cone = buildCameraCone(cam, nf.pose_c2w, color, coneScale * 0.92, 0.16);
    coneGroup.add(cone);
  }

  // 3. Yellow thicker highlighted registered 3D feature points for selected frame
  if (obsOffsets && obsPointIdx && pointsXYZ && selFrame.registered) {
    const start = obsOffsets[selectedIndex];
    const end = obsOffsets[selectedIndex + 1];
    const count = end - start;
    if (count > 0) {
      const hPos = new Float32Array(count * 3);
      for (let k = 0; k < count; k++) {
        const pidx = obsPointIdx[start + k];
        hPos[k * 3] = pointsXYZ[pidx * 3];
        hPos[k * 3 + 1] = pointsXYZ[pidx * 3 + 1];
        hPos[k * 3 + 2] = pointsXYZ[pidx * 3 + 2];
      }
      const hGeo = new THREE.BufferGeometry();
      hGeo.setAttribute('position', new THREE.BufferAttribute(hPos, 3));
      const baseSize = parseFloat(pointSizeSlider.value);
      highlightMat = new THREE.PointsMaterial({
        size: baseSize * 3.5,
        color: COLOR_HIGHLIGHT_YELLOW,
        map: circleSprite,
        alphaTest: 0.45,
        transparent: true,
        opacity: 1.0,
      });
      highlightCloudObj = new THREE.Points(hGeo, highlightMat);
      highlightCloudObj.renderOrder = 3;
      rootGroup.add(highlightCloudObj);
    }
  }

  renderNeighborDiagnostics(backward, forward);
}

function draw2DOverlay() {
  const rect = selectedImgEl.parentElement.getBoundingClientRect();
  const cw = Math.max(1, Math.round(rect.width));
  const ch = Math.max(1, Math.round(rect.height));
  if (overlayCanvas.width !== cw || overlayCanvas.height !== ch) {
    overlayCanvas.width = cw;
    overlayCanvas.height = ch;
  }
  const ctx = overlayCanvas.getContext('2d');
  ctx.clearRect(0, 0, cw, ch);

  if (!overlay2dCheck.checked || !currentScanData || !obsOffsets || !obsUV) return;
  const selFrame = currentScanData.frames[selectedIndex];
  if (!selFrame || !selFrame.registered) return;

  const imgRect = selectedImgEl.getBoundingClientRect();
  const stageRect = selectedImgEl.parentElement.getBoundingClientRect();
  if (imgRect.width < 2 || imgRect.height < 2) return;

  const ox = imgRect.left - stageRect.left;
  const oy = imgRect.top - stageRect.top;
  const camW = currentScanData.camera.width || 1080;
  const camH = currentScanData.camera.height || 1920;
  const sx = imgRect.width / camW;
  const sy = imgRect.height / camH;

  const start = obsOffsets[selectedIndex];
  const end = obsOffsets[selectedIndex + 1];
  ctx.fillStyle = 'rgba(255, 230, 0, 0.9)';
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.7)';
  ctx.lineWidth = 1;
  for (let k = start; k < end; k++) {
    const px = ox + obsUV[k * 2] * sx;
    const py = oy + obsUV[k * 2 + 1] * sy;
    ctx.beginPath();
    ctx.arc(px, py, 2.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}

function renderNeighborDiagnostics(backward, forward) {
  const frames = currentScanData.frames;
  const items = [
    ...backward.map(idx => ({ dir: 'PREV', idx, frame: frames[idx] })),
    ...forward.map(idx => ({ dir: 'NEXT', idx, frame: frames[idx] })),
  ];
  if (items.length === 0) {
    diagNeighborsEl.innerHTML = '<div class="muted">No neighboring frames</div>';
    return;
  }
  diagNeighborsEl.innerHTML = '';
  for (const item of items) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'neighbor-item';
    const pillCls = item.frame.registered ? 'reg' : 'unreg';
    const pillTxt = item.frame.registered ? 'GREEN (REG)' : 'RED (UNREG)';
    btn.innerHTML = `<span><strong>${item.dir}</strong> #${item.idx} · ${item.frame.name}</span><span class="row-pill ${pillCls}">${pillTxt}</span>`;
    btn.onclick = () => selectFrame(item.idx);
    diagNeighborsEl.appendChild(btn);
  }
}

function renderSelectedDetails() {
  const f = currentScanData.frames[selectedIndex];
  if (!f) return;

  selectedNameEl.textContent = f.name;
  selectedSeqEl.textContent = `Frame #${f.index + 1} / ${currentScanData.total_frames} · Chunk ${f.chunk_id}`;
  selectedStatusEl.textContent = f.registered ? 'REGISTERED' : 'UNREGISTERED';
  selectedStatusEl.className = `status-pill ${f.registered ? 'reg' : 'unreg'}`;

  const ctx = overlayCanvas.getContext('2d');
  if (ctx) ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

  selectedImgEl.src = `/api/image/${encodeURIComponent(currentScanData.scan)}/${encodeURIComponent(f.name)}`;
  if (selectedImgEl.complete && selectedImgEl.naturalWidth > 0) {
    draw2DOverlay();
  }

  const p = f.pose_c2w;
  const xyzStr = `${p[3].toFixed(2)}, ${p[7].toFixed(2)}, ${p[11].toFixed(2)}`;
  const errStr = f.median_reproj_err_px !== null ? `${f.median_reproj_err_px.toFixed(2)} px` : '—';
  const obsClass = f.registered && f.obs_count < 50 ? 'bad' : '';
  diagObsEl.innerHTML = `
    <div class="diag-kv"><div class="k">3D Observations</div><div class="v ${obsClass}">${f.obs_count}</div></div>
    <div class="diag-kv"><div class="k">Med Reproj Err</div><div class="v">${errStr}</div></div>
    <div class="diag-kv"><div class="k">Pose Source</div><div class="v">${f.pose_source}</div></div>
    <div class="diag-kv"><div class="k">Center (X,Y,Z)</div><div class="v">${xyzStr}</div></div>
    <div class="diag-kv"><div class="k">Verified Pairs</div><div class="v">${f.verified_pair_count} / ${f.raw_pair_count} raw</div></div>
    <div class="diag-kv"><div class="k">Status / Reason</div><div class="v ${f.reason ? 'bad' : ''}">${f.reason || 'ok'}</div></div>
  `;

  const stepColStr = f.step_colmap_m !== null ? `${f.step_colmap_m.toFixed(3)} m` : '—';
  const stepArcStr = f.step_arcore_m !== null ? `${f.step_arcore_m.toFixed(3)} m` : '—';
  const ratioStr = f.step_ratio !== null ? `${f.step_ratio.toFixed(2)}x` : '—';
  const rotStr = f.rot_diff_prev_deg !== null ? `${f.rot_diff_prev_deg.toFixed(1)}°` : '—';
  const ratioCls = (f.step_ratio !== null && (f.step_ratio < 0.35 || f.step_ratio > 2.8)) ? 'warn' : '';
  const rotCls = (f.rot_diff_prev_deg !== null && f.rot_diff_prev_deg > 20.0) ? 'bad' : '';
  diagMotionEl.innerHTML = `
    <div class="diag-kv"><div class="k">COLMAP Step</div><div class="v">${stepColStr}</div></div>
    <div class="diag-kv"><div class="k">ARCore Step</div><div class="v">${stepArcStr}</div></div>
    <div class="diag-kv"><div class="k">Step Ratio</div><div class="v ${ratioCls}">${ratioStr}</div></div>
    <div class="diag-kv"><div class="k">Rot Diff vs VIO</div><div class="v ${rotCls}">${rotStr}</div></div>
  `;

  diagPeersEl.innerHTML = '';
  if (!f.top_peers || f.top_peers.length === 0) {
    diagPeersEl.innerHTML = '<span style="color:var(--muted);font-size:11px">No verified match peers recorded</span>';
  } else {
    const idxByName = new Map(currentScanData.frames.map(fr => [fr.name, fr.index]));
    for (const peer of f.top_peers) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'peer-chip';
      btn.textContent = `${peer.image.replace('frame_', '').replace('.jpg', '')} (${peer.inliers})`;
      btn.title = `Jump to ${peer.image} (${peer.inliers} verified matches)`;
      btn.onclick = () => {
        const targetIdx = idxByName.get(peer.image);
        if (targetIdx !== undefined) selectFrame(targetIdx);
      };
      diagPeersEl.appendChild(btn);
    }
  }
}

function renderFrameList() {
  if (!currentScanData) return;
  const frames = currentScanData.frames;
  visibleFrameIndices = [];
  for (const f of frames) {
    if (activeFilter === 'registered' && !f.registered) continue;
    if (activeFilter === 'unregistered' && f.registered) continue;
    if (activeFilter === 'anomalies' && !f.is_anomaly) continue;
    visibleFrameIndices.push(f.index);
  }

  listCountEl.textContent = `${visibleFrameIndices.length} of ${frames.length} frames`;
  frameListEl.innerHTML = '';
  rowElementsByIndex.clear();

  const frag = document.createDocumentFragment();
  for (const idx of visibleFrameIndices) {
    const f = frames[idx];
    const row = document.createElement('div');
    row.className = 'frame-row' + (idx === selectedIndex ? ' selected' : '');
    row.dataset.index = String(idx);

    const pillCls = f.registered ? 'reg' : 'unreg';
    const pillTxt = f.registered ? `REG ${f.obs_count}` : 'UNREG';
    const anomHtml = f.is_anomaly ? `<span class="anom-dot" title="${f.anomaly_reasons.join(', ')}"></span>` : '';

    row.innerHTML = `
      <div class="frame-row-left">
        <span class="frame-idx">#${f.index + 1}</span>
        ${anomHtml}
        <span class="frame-name">${f.name}</span>
      </div>
      <span class="row-pill ${pillCls}">${pillTxt}</span>
    `;
    row.onclick = () => selectFrame(idx);
    frag.appendChild(row);
    rowElementsByIndex.set(idx, row);
  }
  frameListEl.appendChild(frag);
}

export function selectFrame(index, scrollIntoView = true) {
  if (!currentScanData || index < 0 || index >= currentScanData.frames.length) return;

  const prevRow = rowElementsByIndex.get(selectedIndex);
  if (prevRow) prevRow.classList.remove('selected');

  selectedIndex = index;
  const curRow = rowElementsByIndex.get(selectedIndex);
  if (curRow) {
    curRow.classList.add('selected');
    if (scrollIntoView) {
      curRow.scrollIntoView({ block: 'nearest' });
    }
  }

  updateSelectedHighlights();
  renderSelectedDetails();
}

function focusSelectedCamera() {
  if (!currentScanData) return;
  const f = currentScanData.frames[selectedIndex];
  if (!f) return;
  const p = f.pose_c2w;
  const camPos = new THREE.Vector3(p[3], p[7], p[11]);
  // Look slightly ahead along camera +Z axis in OpenCV frame
  const fwd = new THREE.Vector3(p[2], p[6], p[10]).normalize();
  controls.target.copy(camPos).addScaledVector(fwd, 0.9);
  camera.position.copy(camPos).add(new THREE.Vector3(0.7, 0.8, 1.1));
  controls.update();
}

function resetSceneView() {
  if (!currentScanData) return;
  const b = currentScanData.bounds;
  const center = new THREE.Vector3(...b.center);
  const radius = Math.max(b.radius || 2.0, 0.5);
  controls.target.copy(center);
  camera.position.copy(center).add(new THREE.Vector3(radius * 0.9, radius * 0.85, radius * 1.15));
  gridHelper.position.set(center.x, b.p2[1], center.z);
  axesHelper.position.set(center.x, b.p2[1], center.z);
  controls.update();
}

async function loadScan(scanName) {
  loadingEl.classList.remove('hidden');
  try {
    const [metaRes, ptsRes, obsRes] = await Promise.all([
      fetch(`/api/scan/${encodeURIComponent(scanName)}`),
      fetch(`/api/scan/${encodeURIComponent(scanName)}/points.bin`),
      fetch(`/api/scan/${encodeURIComponent(scanName)}/obs.bin`),
    ]);
    if (!metaRes.ok || !ptsRes.ok || !obsRes.ok) {
      throw new Error(`Failed loading scan ${scanName}`);
    }
    const [meta, ptsBuf, obsBuf] = await Promise.all([
      metaRes.json(),
      ptsRes.arrayBuffer(),
      obsRes.arrayBuffer(),
    ]);

    currentScanData = meta;
    const ptsParsed = parsePointsBin(ptsBuf);
    pointsXYZ = ptsParsed.xyz;
    pointsRGB = ptsParsed.rgb;
    pointsErr = ptsParsed.err;

    const obsParsed = parseObsBin(obsBuf);
    obsOffsets = obsParsed.offsets;
    obsPointIdx = obsParsed.pointIdx;
    obsUV = obsParsed.uv;

    const regPct = ((meta.registered_count / Math.max(1, meta.total_frames)) * 100).toFixed(1);
    badgesEl.innerHTML = `
      <span class="badge ok">${meta.registered_count} / ${meta.total_frames} reg (${regPct}%)</span>
      <span class="badge ${meta.unregistered_count > 0 ? 'warn' : ''}">${meta.unregistered_count} unreg</span>
      <span class="badge">${meta.points3d_count.toLocaleString()} sparse pts</span>
      <span class="badge">${meta.coordinate_units}</span>
    `;

    // Auto-scale default point & cone size cleanly relative to room radius
    const defaultPt = Math.min(0.05, Math.max(0.008, meta.bounds.radius * 0.006));
    pointSizeSlider.value = String(defaultPt.toFixed(3));
    const defaultCone = Math.min(0.45, Math.max(0.08, (meta.bounds.median_step || 0.2) * 0.7));
    coneSizeSlider.value = String(defaultCone.toFixed(2));

    selectedIndex = 0;
    rebuildPointClouds();
    rebuildCameraPath();
    renderFrameList();
    selectFrame(0, false);
    resetSceneView();

    const url = new URL(window.location.href);
    url.searchParams.set('scan', scanName);
    window.history.replaceState({}, '', url);
  } finally {
    loadingEl.classList.add('hidden');
  }
}

function stepSelection(delta) {
  if (!currentScanData) return;
  if (visibleFrameIndices.length === 0) return;
  const posInList = visibleFrameIndices.indexOf(selectedIndex);
  if (posInList === -1) {
    const target = delta > 0 ? visibleFrameIndices[0] : visibleFrameIndices[visibleFrameIndices.length - 1];
    selectFrame(target);
    return;
  }
  const nextPos = Math.max(0, Math.min(visibleFrameIndices.length - 1, posInList + delta));
  selectFrame(visibleFrameIndices[nextPos]);
}

// Event bindings
selectedImgEl.addEventListener('load', draw2DOverlay);

pointSizeSlider.addEventListener('input', () => {
  const s = parseFloat(pointSizeSlider.value);
  if (baseCloudMat) baseCloudMat.size = s;
  if (highlightMat) highlightMat.size = s * 3.5;
});

coneSizeSlider.addEventListener('input', () => {
  updateSelectedHighlights();
});

pointSizeSlider.addEventListener('change', () => pointSizeSlider.blur());
coneSizeSlider.addEventListener('change', () => coneSizeSlider.blur());
clipOutliersCheck.addEventListener('change', () => {
  clipOutliersCheck.blur();
  rebuildPointClouds();
});
overlay2dCheck.addEventListener('change', () => {
  overlay2dCheck.blur();
  draw2DOverlay();
});

focusBtn.addEventListener('click', () => {
  focusBtn.blur();
  focusSelectedCamera();
});
resetBtn.addEventListener('click', () => {
  resetBtn.blur();
  resetSceneView();
});

document.querySelectorAll('.filter-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    activeFilter = btn.dataset.filter || 'all';
    renderFrameList();
    if (visibleFrameIndices.length > 0 && !visibleFrameIndices.includes(selectedIndex)) {
      selectFrame(visibleFrameIndices[0]);
    }
  });
});

scanSelectEl.addEventListener('change', () => {
  scanSelectEl.blur();
  loadScan(scanSelectEl.value);
});

window.addEventListener('keydown', e => {
  const tag = document.activeElement?.tagName;
  if (tag === 'INPUT' && document.activeElement.type !== 'range' && document.activeElement.type !== 'checkbox') {
    return;
  }
  if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
    e.preventDefault();
    stepSelection(1);
  } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
    e.preventDefault();
    stepSelection(-1);
  } else if (e.key === 'PageDown') {
    e.preventDefault();
    stepSelection(10);
  } else if (e.key === 'PageUp') {
    e.preventDefault();
    stepSelection(-10);
  } else if (e.key === 'Home') {
    e.preventDefault();
    if (visibleFrameIndices.length > 0) selectFrame(visibleFrameIndices[0]);
  } else if (e.key === 'End') {
    e.preventDefault();
    if (visibleFrameIndices.length > 0) selectFrame(visibleFrameIndices[visibleFrameIndices.length - 1]);
  } else if (e.key === 'f' || e.key === 'F') {
    e.preventDefault();
    focusSelectedCamera();
  } else if (e.key === 'r' || e.key === 'R') {
    e.preventDefault();
    resetSceneView();
  }
});

// Initialize
async function init() {
  const res = await fetch('/api/scans');
  const payload = await res.json();
  const scans = payload.scans || [];

  scanSelectEl.innerHTML = '';
  for (const s of scans) {
    const opt = document.createElement('option');
    opt.value = s.name;
    opt.textContent = `${s.name} (${s.registered_count}/${s.total_frames})`;
    scanSelectEl.appendChild(opt);
  }

  const params = new URLSearchParams(window.location.search);
  const requested = params.get('scan');
  const hasScan1 = scans.some(s => s.name === 'scan_1');
  const initialScan = (requested && scans.some(s => s.name === requested))
    ? requested
    : (hasScan1 ? 'scan_1' : (scans[0]?.name || ''));

  if (initialScan) {
    scanSelectEl.value = initialScan;
    await loadScan(initialScan);
  }
}

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}

init();
animate();
