import { useCallback, useEffect, useRef, useState } from "react";
import type {
  ClientMessage,
  HumanState,
  ResultMessage,
  ScenarioId,
  ServerMessage,
  Test,
} from "./messages";
import type { Viewer } from "./viewer";

const RECONNECT_DELAY_MS = 1500;

export type Connection = "connecting" | "open" | "closed";

interface StartedTest extends Test {
  isRunning: boolean;
}

function socketUrl(): string {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  return `${protocol}://${location.host}/ws`;
}

function sameHumans(a: HumanState[], b: HumanState[]): boolean {
  return (
    a.length === b.length &&
    a.every((human, i) => human.status === b[i]?.status && human.strength === b[i]?.strength)
  );
}

function isSameTest(a: Test, b: Test): boolean {
  return a.model === b.model && a.scenario === b.scenario && a.force === b.force;
}

/** The test after we send a message. A reset does nothing on the server before the first run. */
function nextTest(old: StartedTest | null, message: ClientMessage): StartedTest | null {
  switch (message.type) {
    case "run":
      return { ...message, isRunning: true };
    case "reset":
      return old && { ...old, force: message.force, isRunning: true };
    case "slow_motion":
      return old;
  }
}

/** Connects to the backend. Frames go to the viewer and labels go to React. */
export function useSimulation(viewer: Viewer | null) {
  const socketRef = useRef<WebSocket | null>(null);
  const [connection, setConnection] = useState<Connection>("connecting");
  const [scenario, setScenario] = useState<ScenarioId | null>(null);
  const [humans, setHumans] = useState<HumanState[]>([]);
  const [results, setResults] = useState<ResultMessage[]>([]);
  /** The last test of this connection. */
  const [test, setTest] = useState<StartedTest | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!viewer) return;
    let reconnectTimer: number | undefined;
    let active = true;

    const handleMessage = (message: ServerMessage) => {
      switch (message.type) {
        case "scene":
          viewer.loadScene(message);
          setScenario(message.scenario);
          break;
        case "frame":
          viewer.showFrame(message);
          setHumans((old) => (sameHumans(old, message.humans) ? old : message.humans));
          break;
        case "result":
          setResults((old) => [...old.filter((result) => !isSameTest(result, message)), message]);
          setTest((old) => (old && isSameTest(old, message) ? { ...old, isRunning: false } : old));
          break;
        case "error":
          setError(message.message);
          setTest(null);
          break;
      }
    };

    const connect = () => {
      const socket = new WebSocket(socketUrl());
      socketRef.current = socket;
      setConnection("connecting");
      socket.onopen = () => {
        setConnection("open");
        setError(null);
      };
      socket.onmessage = (event: MessageEvent<string>) => {
        if (active) handleMessage(JSON.parse(event.data) as ServerMessage);
      };
      socket.onclose = (event) => {
        if (!active) return;
        setConnection("closed");
        setTest(null);
        if (event.reason) setError(event.reason);
        reconnectTimer = window.setTimeout(connect, RECONNECT_DELAY_MS);
      };
    };

    connect();
    return () => {
      active = false;
      window.clearTimeout(reconnectTimer);
      socketRef.current?.close();
    };
  }, [viewer]);

  const send = useCallback((message: ClientMessage) => {
    if (socketRef.current?.readyState !== WebSocket.OPEN) return;
    socketRef.current.send(JSON.stringify(message));
    setTest((old) => nextTest(old, message));
  }, []);

  return { connection, scenario, humans, results, test, error, send };
}
