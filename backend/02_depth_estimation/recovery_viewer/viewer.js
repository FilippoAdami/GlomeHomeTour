import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';

const root='/backend/current_scene/scan_1/depth/recovery_inspector/';
const scene=new THREE.Scene();scene.background=new THREE.Color(0x111820);
const camera=new THREE.PerspectiveCamera(55,1,.01,10000);camera.position.set(2,2,3);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(devicePixelRatio);document.querySelector('main').appendChild(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;
scene.add(new THREE.GridHelper(10,20,0x405363,0x263743));
const resize=()=>{const r=renderer.domElement.parentElement.getBoundingClientRect();camera.aspect=r.width/r.height;camera.updateProjectionMatrix();renderer.setSize(r.width,r.height)};addEventListener('resize',resize);resize();
const loader=new PLYLoader(),depthGroup=new THREE.Group(),cameraGroup=new THREE.Group();scene.add(depthGroup,cameraGroup);
const data=await(await fetch(root+'data.json')).json();
let selectedIndex=0;
document.querySelector('#status').textContent=`${data.scan} · ${data.accepted_cameras.length} accepted COLMAP cameras · ${data.frames.length} excluded frames`;
const matrixFromPose=p=>new THREE.Matrix4().set(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],0,0,0,1);
const pointCloud=(file,material)=>new Promise((resolve,reject)=>loader.load(file,g=>resolve(new THREE.Points(g,material)),undefined,reject));
const acceptedIconRows=[];
loader.load('/backend/current_scene/scan_1/depth/points3D_depth.ply',g=>{
 const cloud=new THREE.Points(g,new THREE.PointsMaterial({size:.012,vertexColors:g.hasAttribute('color')}));scene.add(cloud);g.computeBoundingSphere();
 const radius=Math.max(g.boundingSphere?.radius||1,.1);controls.target.copy(g.boundingSphere.center);camera.position.copy(controls.target).add(new THREE.Vector3(radius*.8,radius*.7,radius));controls.update();
 const glyphScale=radius/3;
 for(const row of data.accepted_cameras){const icon=makeCamera(row.pose,0x8194a3,glyphScale);cameraGroup.add(icon.group);acceptedIconRows.push({...row,...icon})}
 for(const [i,f] of data.frames.entries()){
  const color=new THREE.Color(f.color);let points=null;
  f.pointSize=Math.max(radius/250,.012);
  pointCloud(root+f.cloud,new THREE.PointsMaterial({color,size:f.pointSize,transparent:true,opacity:.82})).then(p=>{points=p;depthGroup.add(p);points.visible=true;f.cloudObject=points;selectFrame(selectedIndex)});
  const icon=makeCamera(f.pose,color,glyphScale);cameraGroup.add(icon.group);f.icon=icon;
  const row=document.createElement('div');row.className='frame';
  row.innerHTML=`<label><input type="checkbox" checked> <span>${f.image_name}</span></label><div class="meta">${f.status}<br>${f.alignment}</div><img src="/backend/current_scene/scan_1/images/${encodeURIComponent(f.image_name)}" alt="${f.image_name}">`;
  const input=row.querySelector('input'),img=row.querySelector('img');
  input.onchange=()=>{if(f.cloudObject)f.cloudObject.visible=input.checked};
  img.onclick=()=>{input.checked=true;if(f.cloudObject)f.cloudObject.visible=true;selectFrame(i)};
  row.querySelector('label').onclick=()=>selectFrame(i);f.row=row;document.querySelector('#frames').append(row);
 }
 selectFrame(0);
});

function makeCamera(pose,color,scale){
 const group=new THREE.Group();group.position.set(pose[3],pose[7],pose[11]);
 const rot=matrixFromPose(pose);rot.setPosition(0,0,0);group.quaternion.setFromRotationMatrix(rot);
 const material=new THREE.MeshBasicMaterial({color});
 const body=new THREE.Mesh(new THREE.BoxGeometry(.075,.052,.038),material);group.add(body);
 const lens=new THREE.Mesh(new THREE.CylinderGeometry(.018,.018,.035,10),material);lens.rotation.x=Math.PI/2;lens.position.z=.034;group.add(lens);
 const coords=new Float32Array([-.025,-.018,.045,-.075,-.052,.14, .025,-.018,.045,.075,-.052,.14, .025,.018,.045,.075,.052,.14, -.025,.018,.045,-.075,.052,.14, -.075,-.052,.14,.075,-.052,.14, .075,-.052,.14,.075,.052,.14, .075,.052,.14,-.075,.052,.14, -.075,.052,.14,-.075,-.052,.14]);
 const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(coords,3));
 const lines=new THREE.LineSegments(geometry,material);group.add(lines);group.scale.setScalar(scale);
 return {group,material,setColor(value){material.color.set(value)}};
}

function selectFrame(index){
 const selected=data.frames[index];if(!selected)return;
 selectedIndex=index;
 document.querySelectorAll('.frame').forEach((row,i)=>row.classList.toggle('selected',i===index));
 document.querySelector('#status').textContent=`${selected.image_name} · ${selected.status} · ${selected.anchors.length} closest registered anchors`;
 const left=acceptedIconRows.filter(x=>x.sequence_index<selected.sequence_index).sort((a,b)=>b.sequence_index-a.sequence_index).slice(0,3);
 const right=acceptedIconRows.filter(x=>x.sequence_index>selected.sequence_index).sort((a,b)=>a.sequence_index-b.sequence_index).slice(0,3);
 const neighbors=[...left,...right];
 const fill=acceptedIconRows.filter(x=>!neighbors.includes(x)).sort((a,b)=>Math.abs(a.sequence_index-selected.sequence_index)-Math.abs(b.sequence_index-selected.sequence_index));
 neighbors.push(...fill.slice(0,Math.max(0,6-neighbors.length)));
 const span=neighbors.length?[Math.min(selected.sequence_index,...neighbors.map(x=>x.sequence_index)),Math.max(selected.sequence_index,...neighbors.map(x=>x.sequence_index))]:[selected.sequence_index,selected.sequence_index];
 for(const x of acceptedIconRows){const related=neighbors.includes(x);x.group.visible=related;x.setColor(related?0x32e875:0x778793)}
 for(const f of data.frames){
  const isSelected=f===selected,between=f.sequence_index>=span[0]&&f.sequence_index<=span[1];
  f.icon.group.visible=isSelected||between;
  f.icon.setColor(isSelected?0xffcf4a:(between?0xff443d:0x9a5960));
  if(f.cloudObject){if(isSelected)f.cloudObject.material.color.set(0x20ff69);else f.cloudObject.material.color.setRGB(...f.color);f.cloudObject.material.opacity=isSelected?1:.35;f.cloudObject.material.size=isSelected?f.pointSize*1.7:f.pointSize}
 }
}
function tick(){requestAnimationFrame(tick);controls.update();renderer.render(scene,camera)}tick();
