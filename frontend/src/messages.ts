export type ScenarioId =
  | "falling_box"
  | "human_collision"
  | "push"
  | "stair_fall"
  | "ball_impact"
  | "wrecking_ball"
  | "rolling_log";

export type ModelName = "S-1" | "M-1";

export type Vector3Tuple = [number, number, number];
/** MuJoCo order: w, x, y, z. */
export type RotationTuple = [number, number, number, number];
/** x, y, z and then the rotation w, x, y, z. */
export type BodyTransform = [...Vector3Tuple, ...RotationTuple];

export interface Shape {
  name: string;
  /** Index in the frame bodies. -1 means a fixed shape. */
  body: number;
  shape: "box" | "capsule" | "sphere";
  size: Vector3Tuple;
  position: Vector3Tuple;
  rotation: RotationTuple;
}

export interface Body {
  name: string;
  /** Position in the first pose (T-pose), relative to the human. */
  start: Vector3Tuple;
}

export interface HumanState {
  status: string;
  /** Muscle strength from 0 to 1. A hard hit makes it low. */
  strength: number;
}

export interface SceneMessage {
  type: "scene";
  scenario: ScenarioId;
  bodies: Body[];
  shapes: Shape[];
}

export interface FrameMessage {
  type: "frame";
  time: number;
  bodies: BodyTransform[];
  humans: HumanState[];
  pushing: boolean;
}

/** How well one model did in one scenario. */
export interface ResultMessage {
  type: "result";
  model: ModelName;
  scenario: ScenarioId;
  /** From 0 to 1. */
  force: number;
  fell: boolean;
  recovered: boolean;
  recovery_seconds: number;
  shake: number;
}

export interface ErrorMessage {
  type: "error";
  message: string;
}

export type ServerMessage = SceneMessage | FrameMessage | ResultMessage | ErrorMessage;

export type ClientMessage =
  | { type: "run"; model: ModelName; scenario: ScenarioId; force: number }
  | { type: "reset"; force: number }
  | { type: "slow_motion"; enabled: boolean };
