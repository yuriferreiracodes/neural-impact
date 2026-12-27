import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import type { RotationTuple, ScenarioId, Shape } from "./messages";

const PROP_COLOR = "#d9a441";
const TERRAIN_COLOR = "#cfd3d8";
const CORNER_RADIUS = 0.015;

export function toQuaternion([w, x, y, z]: RotationTuple): THREE.Quaternion {
  return new THREE.Quaternion(x, y, z, w);
}

function createGeometry({ shape, size: [x, y, z] }: Shape): THREE.BufferGeometry {
  switch (shape) {
    case "box":
      return new RoundedBoxGeometry(2 * x, 2 * y, 2 * z, 4, CORNER_RADIUS);
    case "sphere":
      return new THREE.SphereGeometry(x, 32, 24);
    case "capsule":
      // Three.js capsules follow Y. MuJoCo capsules follow Z.
      return new THREE.CapsuleGeometry(x, 2 * y, 8, 24).rotateX(Math.PI / 2);
  }
}

export function createMesh(shape: Shape): THREE.Mesh {
  const material = new THREE.MeshStandardMaterial({
    color: shape.name === "prop" ? PROP_COLOR : TERRAIN_COLOR,
    roughness: 0.6,
  });
  const mesh = new THREE.Mesh(createGeometry(shape), material);
  mesh.position.set(...shape.position);
  mesh.quaternion.copy(toQuaternion(shape.rotation));
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/** Shows where the push comes from. Positions use the MuJoCo axes. */
export function createPushArrow(scenario: ScenarioId): THREE.ArrowHelper {
  const direction = new THREE.Vector3(0, scenario === "stair_fall" ? -1 : 1, 0);
  return new THREE.ArrowHelper(direction, new THREE.Vector3(), 0.7, "#111418", 0.2, 0.14);
}
