import { useCallback, useEffect, useRef, useState } from "react";
import type { ClientMessage, HumanState, ResultMessage, ScenarioId, ServerMessage } from "./messages";
import type { Viewer } from "./viewer";

const RECONNECT_DELAY_MS = 1500;

export type Connection = "connecting" | "open" | "closed";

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

function isSameTest(a: ResultMessage, b: ResultMessage): boolean {
  return a.model === b.model && a.scenario === b.scenario && a.force === b.force;
}

/** Connects to the backend. Frames go to the viewer and labels go to React. */
export function useSimulation(viewer: Viewer | null) {
  const socketRef = useRef<WebSocket | null>(null);
  const [connection, setConnection] = useState<Connection>("connecting");
  const [scenario, setScenario] = useState<ScenarioId | null>(null);
  const [humans, setHumans] = useState<HumanState[]>([]);
  const [results, setResults] = useState<ResultMessage[]>([]);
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
          break;
        case "error":
          setError(message.message);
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
    if (socketRef.current?.readyState === WebSocket.OPEN) {
      socketRef.current.send(JSON.stringify(message));
    }
  }, []);

  return { connection, scenario, humans, results, error, send };
}
