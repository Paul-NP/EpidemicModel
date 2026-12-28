import { v4 as uuidv4 } from 'uuid';

// Генерация уникальных ID узлов
export function generateStageId(): string {
  return `stage_${uuidv4().slice(0, 8)}`;
}

export function generateFlowId(): string {
  return `flow_${uuidv4().slice(0, 8)}`;
}

// Размещение узлов в сетке
export function getNextStagePosition(existingNodes: any[]): { x: number; y: number } {
  const count = existingNodes.filter((n: any) => n.type === 'stage').length;
  return {
    x: 100 + (count % 3) * 300,
    y: 100 + Math.floor(count / 3) * 200,
  };
}

export function getNextFlowPosition(existingNodes: any[]): { x: number; y: number } {
  const count = existingNodes.filter((n: any) => n.type === 'flow').length;
  return {
    x: 100 + (count % 3) * 300,
    y: 400 + Math.floor(count / 3) * 250,
  };
}
