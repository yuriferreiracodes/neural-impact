import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import type { Body, Vector3Tuple } from "./messages";

const HUMAN_PREFIX = /^human\d_/;
/** Joints, hands, and feet use a darker shade of the same color. */
const DARK_SHADE = 0.3;
const BOX_ROUNDNESS = 0.38;
const UP = new THREE.Vector3(0, 1, 0);

type Points = Map<string, THREE.Vector3>;

export function isHuman(name: string): boolean {
  return HUMAN_PREFIX.test(name);
}

/** A rounded limb. The radius changes from start to end. Depth below 1 makes it flat. */
function limbGeometry(
  from: THREE.Vector3,
  to: THREE.Vector3,
  fromRadius: number,
  toRadius: number,
  depth = 1,
): THREE.BufferGeometry {
  const way = to.clone().sub(from);
  const length = way.length();
  const profile: THREE.Vector2[] = [];
  const steps = 10;
  for (let i = 0; i <= steps; i++) {
    const angle = (i / steps - 1) * (Math.PI / 2);
    profile.push(new THREE.Vector2(Math.cos(angle) * fromRadius, Math.sin(angle) * fromRadius));
  }
  for (let i = 0; i <= steps; i++) {
    const angle = (i / steps) * (Math.PI / 2);
    profile.push(new THREE.Vector2(Math.cos(angle) * toRadius, length + Math.sin(angle) * toRadius));
  }
  return new THREE.LatheGeometry(profile, 32)
    .applyQuaternion(new THREE.Quaternion().setFromUnitVectors(UP, way.normalize()))
    .scale(1, 1, depth)
    .translate(from.x, from.y, from.z);
}

function addMesh(parent: THREE.Object3D, geometry: THREE.BufferGeometry, color: string): void {
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color, roughness: 0.65 }));
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
}

/**
 * Adds the mannequin parts to the physics bodies: thick round limbs, a body
 * made of stacked rolls, and darker balls at the joints. It is only visual.
 */
export function addMannequin(bodies: Body[], groups: THREE.Object3D[], color: string): void {
  const dark = `#${new THREE.Color(color).multiplyScalar(DARK_SHADE).getHexString()}`;
  const names = bodies.map(({ name }) => name.replace(HUMAN_PREFIX, ""));
  const starts: Points = new Map(
    bodies.map(({ start }, index) => [names[index] ?? "", new THREE.Vector3(...start)] as const),
  );
  const start = (name: string): THREE.Vector3 => {
    const point = starts.get(name);
    if (!point) throw new Error(`The human has no body part ${name}`);
    return point;
  };
  const group = (name: string): THREE.Object3D => {
    const found = groups[names.indexOf(name)];
    if (!found) throw new Error(`The human has no body part ${name}`);
    return found;
  };

  // Points are relative to the body part.
  const ball = (name: string, radius: number, [x, y, z]: Vector3Tuple = [0, 0, 0]): void =>
    addMesh(group(name), new THREE.SphereGeometry(radius, 32, 24).translate(x, y, z), dark);
  const box = (name: string, [w, h, d]: Vector3Tuple, [x, y, z]: Vector3Tuple): void =>
    addMesh(
      group(name),
      new RoundedBoxGeometry(w, h, d, 5, Math.min(w, h, d) * BOX_ROUNDNESS).translate(x, y, z),
      dark,
    );
  const part = (
    name: string,
    from: Vector3Tuple,
    to: Vector3Tuple,
    radii: [number, number],
    depth = 1,
    partColor = color,
  ): void => {
    const [a, b] = [new THREE.Vector3(...from), new THREE.Vector3(...to)];
    addMesh(group(name), limbGeometry(a, b, ...radii, depth), partColor);
  };
  /** A roll that lies from left to right. The body is a stack of rolls. */
  const roll = (
    name: string,
    height: number,
    halfWidth: number,
    radius: number,
    depth: number,
    rollColor = color,
  ): void =>
    part(name, [-halfWidth, height, 0], [halfWidth, height, 0], [radius, radius], depth, rollColor);
  /** A limb from one joint to the next one. It leaves space for the joint balls. */
  const limb = (name: string, next: string, radii: [number, number], gaps: [number, number]): void => {
    const way = start(next).clone().sub(start(name));
    const [from, to] = gaps.map((gap) => way.clone().multiplyScalar(gap).toArray());
    if (from && to) part(name, from, to, radii);
  };

  roll("Pelvis", -0.03, 0.06, 0.097, 0.97);
  roll("Pelvis", 0.06, 0.066, 0.076, 1.18, dark);
  roll("Torso", 0.04, 0.072, 0.08, 1.16);
  roll("Spine", -0.005, 0.072, 0.08, 1.18, dark);
  roll("Chest", 0.085, 0.078, 0.117, 0.95);
  part("Neck", [0, -0.02, 0], [0, 0.06, 0.04], [0.054, 0.052], 1, dark);
  part("Head", [0, 0.055, 0.01], [0, 0.128, 0], [0.074, 0.091], 1.02);
  for (const x of [-0.034, 0.034]) ball("Head", 0.016, [x, 0.112, 0.083]);

  for (const side of ["L", "R"]) {
    const out = side === "L" ? 1 : -1;
    ball(`${side}_Shoulder`, 0.072);
    limb(`${side}_Shoulder`, `${side}_Elbow`, [0.06, 0.049], [0.24, 0.84]);
    ball(`${side}_Elbow`, 0.051);
    limb(`${side}_Elbow`, `${side}_Wrist`, [0.051, 0.039], [0.22, 0.88]);
    ball(`${side}_Wrist`, 0.036);
    box(`${side}_Wrist`, [0.165, 0.046, 0.08], [0.105 * out, -0.005, -0.01]);
    ball(`${side}_Hip`, 0.084);
    limb(`${side}_Hip`, `${side}_Knee`, [0.084, 0.066], [0.2, 0.84]);
    ball(`${side}_Knee`, 0.067);
    limb(`${side}_Knee`, `${side}_Ankle`, [0.067, 0.048], [0.18, 0.88]);
    ball(`${side}_Ankle`, 0.047);
    box(`${side}_Ankle`, [0.098, 0.084, 0.175], [0.02 * out, -0.026, 0.022]);
    box(`${side}_Toe`, [0.098, 0.05, 0.11], [0, 0.007, 0.022]);
  }
}
