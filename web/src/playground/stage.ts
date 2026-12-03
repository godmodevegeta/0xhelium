import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { decodeFloat32, decodeInt32, type ModelPayload } from "../api";
import { PALETTE } from "../theme";
import type { PlaygroundSimulation } from "./engine";

type Poses = ReturnType<PlaygroundSimulation["getPoses"]>;
export type ShoveDirection = readonly [number, number];

const CAMERA_OFFSET = new THREE.Vector3(-1.35, 0.9, 0.62);

export function mountPlaygroundStage(
  mount: HTMLDivElement,
  model: ModelPayload,
  onShove: (direction: ShoveDirection) => void,
) {
  const geometries = Object.fromEntries(Object.entries(model.meshes).map(([name, mesh]) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(decodeFloat32(mesh.vertices), 3));
    geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(decodeInt32(mesh.faces)), 1));
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    return [name, geometry];
  }));
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  const canvas = renderer.domElement;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  mount.prepend(canvas);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(PALETTE.stageBg);
  scene.fog = new THREE.Fog(PALETTE.stageBg, 6, 16);
  const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 100);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.minDistance = 0.65;
  controls.maxDistance = 5;
  controls.maxPolarAngle = Math.PI / 2 - 0.03;
  const resetView = () => {
    controls.target.set(0, 0, 0.25);
    camera.position.copy(controls.target).add(CAMERA_OFFSET);
    controls.update();
  };
  resetView();

  scene.add(new THREE.HemisphereLight(0xffffff, 0x1a1a1a, 1.7));
  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(2, -3, 5);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xb9bdff, 0.7);
  rim.position.set(-3, 3, 2);
  scene.add(rim);

  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(36, 36),
    new THREE.MeshStandardMaterial({ color: PALETTE.ground, roughness: 1 }),
  );
  ground.position.z = -0.003;
  scene.add(ground);
  const grid = new THREE.GridHelper(36, 72, PALETTE.gridMajor, PALETTE.gridMinor);
  grid.rotation.x = Math.PI / 2;
  scene.add(grid);

  const material = new THREE.MeshStandardMaterial({ color: PALETTE.robot, metalness: 0.15, roughness: 0.55 });
  const meshes = model.geoms.map(({ mesh }) => new THREE.Mesh(geometries[mesh], material));
  scene.add(...meshes);

  const pushVector = new THREE.Vector3();
  const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.48, PALETTE.accent, 0.14, 0.09);
  arrow.visible = false;
  scene.add(arrow);
  let arrowUntil = -1;
  const target = new THREE.Vector3();

  const render = () => renderer.render(scene, camera);
  controls.addEventListener("change", render);
  const resize = () => {
    if (!mount.clientWidth || !mount.clientHeight) return;
    renderer.setSize(mount.clientWidth, mount.clientHeight);
    camera.aspect = mount.clientWidth / mount.clientHeight;
    camera.updateProjectionMatrix();
    render();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(mount);
  resize();

  const ray = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const screenRight = new THREE.Vector3();
  const screenUp = new THREE.Vector3();
  let drag: { id: number; x: number; y: number } | null = null;

  const grab = (event: PointerEvent) => {
    if (!event.isPrimary || event.button !== 0) return;
    const bounds = canvas.getBoundingClientRect();
    pointer.set(
      (event.clientX - bounds.left) / bounds.width * 2 - 1,
      1 - (event.clientY - bounds.top) / bounds.height * 2,
    );
    ray.setFromCamera(pointer, camera);
    if (ray.intersectObjects(meshes, false).length === 0) return;
    event.stopImmediatePropagation();
    canvas.setPointerCapture(event.pointerId);
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
  };

  const release = (event: PointerEvent) => {
    if (!drag || event.pointerId !== drag.id) return;
    event.stopImmediatePropagation();
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    drag = null;
    if (event.type !== "pointerup" || Math.hypot(dx, dy) < 10) return;
    // Project the gesture from camera screen-space onto the horizontal simulation plane.
    screenRight.setFromMatrixColumn(camera.matrixWorld, 0).multiplyScalar(dx);
    screenUp.setFromMatrixColumn(camera.matrixWorld, 1);
    screenRight.addScaledVector(screenUp, -dy);
    const length = Math.hypot(screenRight.x, screenRight.y);
    if (length > 0) onShove([screenRight.x / length, screenRight.y / length]);
  };

  const dragEvents = ["pointerup", "pointercancel", "lostpointercapture"] as const;
  canvas.addEventListener("pointerdown", grab, true);
  dragEvents.forEach((name) => canvas.addEventListener(name, release, true));

  return {
    draw(poses: Poses, time: number) {
      const { pos, quat, trunk } = poses;
      meshes.forEach((mesh, j) => {
        const p = j * 3;
        const q = j * 4;
        mesh.position.set(pos[p], pos[p + 1], pos[p + 2]);
        mesh.quaternion.set(quat[q + 1], quat[q + 2], quat[q + 3], quat[q]);
      });
      target.set(trunk[0], trunk[1], 0.25);
      camera.position.sub(controls.target).add(target);
      controls.target.copy(target);
      camera.lookAt(target);
      ground.position.x = target.x;
      ground.position.y = target.y;
      grid.position.x = Math.round(target.x);
      grid.position.y = Math.round(target.y);
      arrow.visible = time < arrowUntil;
      if (arrow.visible) {
        arrow.position.set(trunk[0], trunk[1], trunk[2]);
        arrow.position.addScaledVector(pushVector, -0.49);
      }
      render();
    },
    showShove(direction: ShoveDirection, time: number, duration: number) {
      pushVector.set(direction[0], direction[1], 0).normalize();
      arrow.setDirection(pushVector);
      arrowUntil = time + duration;
    },
    reset() {
      arrowUntil = -1;
      resetView();
    },
    dispose() {
      observer.disconnect();
      canvas.removeEventListener("pointerdown", grab, true);
      dragEvents.forEach((name) => canvas.removeEventListener(name, release, true));
      controls.removeEventListener("change", render);
      controls.dispose();
      arrow.dispose();
      grid.dispose();
      ground.geometry.dispose();
      ground.material.dispose();
      material.dispose();
      Object.values(geometries).forEach((geometry) => geometry.dispose());
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
}
