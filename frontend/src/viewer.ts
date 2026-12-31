import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { Body, BodyTransform, FrameMessage, SceneMessage } from "./messages";
import { addMannequin, isHuman } from "./mannequin";
import { createMesh, createPushArrow, toQuaternion } from "./shapes";

const BACKGROUND = "#eceef1";
const CAMERA_START = new THREE.Vector3(4.6, 2.3, 3.6);
/** From the side: the humans walk to each other, one from the left and one from the right. */
const SIDE_CAMERA_START = new THREE.Vector3(6.2, 2.2, 0.9);
const TARGET_START = new THREE.Vector3(0, 0.9, 0);
const HUMAN_COLORS = ["#4a6fdc", "#d8403a"];
const PELVIS = "_Pelvis";
const CHEST = "human0_Chest";
const FOLLOW_SPEED = 3;
const MIN_FRAME_GAP_MS = 1;
const MAX_FRAME_GAP_MS = 200;

interface MovingBody {
  group: THREE.Group;
  fromPosition: THREE.Vector3;
  toPosition: THREE.Vector3;
  fromRotation: THREE.Quaternion;
  toRotation: THREE.Quaternion;
}

/** Draws the simulation with Three.js. It has no physics. */
export class Viewer {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(42, 1, 0.1, 80);
  private readonly controls: OrbitControls;
  private readonly sun = new THREE.DirectionalLight("#ffffff", 1.9);
  /** MuJoCo uses Z as up and Three.js uses Y as up. This group is the only conversion. */
  private readonly world = new THREE.Group();
  private readonly resizeObserver: ResizeObserver;
  private bodies: MovingBody[] = [];
  private pelvisIndexes: number[] = [];
  private chestIndex = 0;
  private arrow: THREE.ArrowHelper | null = null;
  private hasFrame = false;
  private lastFrameAt = 0;
  private frameGap = 16;
  private lastDrawAt = 0;

  constructor(private readonly container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    container.append(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 14;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.03;

    this.world.rotation.x = -Math.PI / 2;
    this.scene.add(this.world);
    this.addEnvironment();
    this.resetCamera();

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.renderer.setAnimationLoop((now) => this.draw(now));
  }

  loadScene({ bodies, shapes, scenario }: SceneMessage): void {
    this.clearWorld();
    this.bodies = bodies.map(() => this.createBody());
    this.pelvisIndexes = bodies.flatMap(({ name }, index) => (name.endsWith(PELVIS) ? [index] : []));
    this.chestIndex = bodies.findIndex(({ name }) => name === CHEST);
    for (const shape of shapes) {
      if (isHuman(shape.name)) continue; // The mannequin covers the human shapes.
      const parent = this.bodies[shape.body]?.group ?? this.world;
      parent.add(createMesh(shape));
    }
    this.addMannequins(bodies);
    this.arrow = createPushArrow(scenario);
    this.arrow.visible = false;
    this.world.add(this.arrow);
    this.hasFrame = false;
    this.resetCamera(scenario === "human_collision" ? SIDE_CAMERA_START : CAMERA_START);
  }

  showFrame({ bodies, pushing }: FrameMessage): void {
    const now = performance.now();
    // Two frames can arrive together. A gap of 0 would break the division in draw().
    this.frameGap = THREE.MathUtils.clamp(
      now - this.lastFrameAt,
      MIN_FRAME_GAP_MS,
      MAX_FRAME_GAP_MS,
    );
    this.lastFrameAt = now;
    bodies.forEach((transform, index) => {
      const body = this.bodies[index];
      if (body) this.moveBody(body, transform);
    });
    this.hasFrame = true;
    if (this.arrow) this.arrow.visible = pushing;
  }

  dispose(): void {
    this.renderer.setAnimationLoop(null);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.clearWorld();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  private addMannequins(bodies: Body[]): void {
    this.pelvisIndexes.forEach((first, human) => {
      const parts = bodies.filter(({ name }) => name.startsWith(`human${human}_`));
      const groups = this.bodies.slice(first, first + parts.length).map(({ group }) => group);
      addMannequin(parts, groups, HUMAN_COLORS[human] ?? "#888888");
    });
  }

  private createBody(): MovingBody {
    const group = new THREE.Group();
    this.world.add(group);
    return {
      group,
      fromPosition: new THREE.Vector3(),
      toPosition: new THREE.Vector3(),
      fromRotation: new THREE.Quaternion(),
      toRotation: new THREE.Quaternion(),
    };
  }

  private moveBody(body: MovingBody, [x, y, z, ...rotation]: BodyTransform): void {
    body.toPosition.set(x, y, z);
    body.toRotation.copy(toQuaternion(rotation));
    if (this.hasFrame) {
      body.fromPosition.copy(body.group.position);
      body.fromRotation.copy(body.group.quaternion);
    } else {
      body.fromPosition.copy(body.toPosition);
      body.fromRotation.copy(body.toRotation);
    }
  }

  private draw(now: number): void {
    const seconds = Math.min((now - this.lastDrawAt) / 1000, 0.1);
    this.lastDrawAt = now;
    // Go smoothly from the last drawn state to the newest physics state.
    const progress = Math.min((performance.now() - this.lastFrameAt) / this.frameGap, 1);
    for (const body of this.bodies) {
      body.group.position.lerpVectors(body.fromPosition, body.toPosition, progress);
      body.group.quaternion.slerpQuaternions(body.fromRotation, body.toRotation, progress);
    }
    if (this.hasFrame) {
      this.followHumans(seconds);
      this.placeArrow();
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  /** Move the camera with the humans. The user still controls the rotation. */
  private followHumans(seconds: number): void {
    const center = new THREE.Vector3();
    for (const index of this.pelvisIndexes) {
      const body = this.bodies[index];
      if (body) center.add(body.group.getWorldPosition(new THREE.Vector3()));
    }
    center.divideScalar(Math.max(this.pelvisIndexes.length, 1));
    center.y = Math.max(center.y, TARGET_START.y);
    const step = center.sub(this.controls.target).multiplyScalar(Math.min(FOLLOW_SPEED * seconds, 1));
    this.controls.target.add(step);
    this.camera.position.add(step);
    this.sun.target.position.copy(this.controls.target);
    this.sun.position.copy(this.controls.target).add(new THREE.Vector3(3, 7, 4));
  }

  private placeArrow(): void {
    const chest = this.bodies[this.chestIndex]?.group;
    if (!this.arrow?.visible || !chest) return;
    const direction = new THREE.Vector3(0, 1, 0).applyQuaternion(this.arrow.quaternion);
    this.arrow.position.copy(chest.position).addScaledVector(direction, -0.9);
  }

  private addEnvironment(): void {
    this.scene.background = new THREE.Color(BACKGROUND);
    this.scene.fog = new THREE.Fog(BACKGROUND, 14, 40);
    this.scene.add(new THREE.HemisphereLight("#ffffff", "#c4c8ce", 1.3));

    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.normalBias = 0.02;
    const area = this.sun.shadow.camera;
    [area.left, area.right, area.top, area.bottom] = [-6, 6, 6, -6];
    this.scene.add(this.sun, this.sun.target);

    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(200, 200),
      new THREE.MeshStandardMaterial({ color: "#d5d9de", roughness: 0.95 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    const grid = new THREE.GridHelper(80, 80, "#8f969f", "#a3a9b1");
    grid.position.y = 0.01;
    this.scene.add(floor, grid);
  }

  private resetCamera(position = CAMERA_START): void {
    this.camera.position.copy(position);
    this.controls.target.copy(TARGET_START);
  }

  private resize(): void {
    const { clientWidth, clientHeight } = this.container;
    if (clientWidth === 0 || clientHeight === 0) return;
    this.camera.aspect = clientWidth / clientHeight;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(clientWidth, clientHeight);
  }

  private clearWorld(): void {
    this.world.traverse((item) => {
      if (item instanceof THREE.Mesh) {
        item.geometry.dispose();
        item.material.dispose();
      }
    });
    this.arrow?.dispose();
    this.world.clear();
  }
}
